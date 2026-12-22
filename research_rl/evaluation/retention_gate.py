"""Three-state retention verdict: certified, regressed or inconclusive, per probe and for the whole model.

``CapabilityRetention.degraded`` compares point estimates, so with small probes it is decided by chance and
"no drop detected" reads as "capability retained". This gate tests instead. For a probe with paired changes
``X_i = after_i - base_i`` in ``[-1, 1]`` and a tolerance ``eps > 0`` fixed in advance:

* ``certified``: ``E[X] <= -eps`` (an unacceptable drop) is rejected at level ``alpha``;
* ``regressed``: ``E[X] >= -eps`` is rejected (mirrored test, Holm-adjusted over the probes);
* ``inconclusive``: neither, which is the usual outcome with a few dozen items.

Sources
-------
* arXiv 2609.13714v1 (2026-09-12, Zhang, Wu & Qian, "Certifying Model Upgrades with Slice-Wise
  Non-Regression and Incumbent Fallback"). Paper: the non-inferiority direction (eq. 6-8), the
  intersection-union rule "certify only if ``max_s p_s <= alpha``" without a correction for the number of
  probes (eq. 9, Theorem 1), ``alpha / J`` for ``J`` frozen candidates (Theorem 2) and the Hoeffding test
  (eq. 10, 17).
* arXiv 2612.17256v1 (2026-12-10, Bielakova, "Anytime-Valid LLM Evaluation with Cost-Aware Adaptive
  Generation Depth"). Paper: the betting e-process (eq. 2), the aGRAPA bet (eq. 3) and validity by Ville's
  inequality (Prop. 2). ``test="agrapa"`` is that process with one draw per item; the zero bet on the first
  two items is ours.
* OURS (in neither paper): the default ``"mixture"`` test, a textbook construction that averages the
  e-processes of eight fixed bets; the ``"t"`` gate; the mirrored harm test, its Holm adjustment and the
  resolution of contradictory rejections; the confidence bound; the recipe-level gate.

Assumptions: the items (or clusters) are iid draws from the population the claim is about, scores lie in
``[0, 1]``, and tolerance, test, order seed and probe set were fixed before looking at the scores. With
clusters the tested quantity is the mean over CLUSTERS; a certificate also needs the plain mean over items to
stay within the tolerance, but that second condition is a point estimate, not a test. A single trained run
supports a claim about THAT checkpoint only; a claim about the training recipe needs seeds as units
(:func:`recipe_gate`, whose level relies on roughly normal seed effects). Tolerances add up over successive
updates, so keep comparing with one fixed base.

NOT_TESTED: real LLM probes (all evidence here is simulation; 2609.13714 has no LLM experiment and its real
proposals all fell back to the incumbent for lack of data), probes whose items are dependent in ways the
``cluster_ids`` do not capture, and the seed-effect distribution of any real training recipe. Known NOT to hold
the level: :func:`recipe_gate` when a loss occurs in a few training runs only (see there).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import numpy as np

from research_rl.evaluation.capability_retention import RetentionReport
from research_rl.evaluation.inference import (
    ItemOutcomes,
    crossed_paired_test,
    holm_adjust,
    student_t_cdf,
    student_t_ppf,
)

State = Literal["certified", "regressed", "inconclusive", "no_tolerance_declared"]
TestName = Literal["mixture", "agrapa", "t", "hoeffding"]
Tolerance = float | Mapping[str, float]
Scores = Sequence[float] | np.ndarray  # one value in [0, 1] per item, in the same item order for both models

SCOPE_CHECKPOINT = (
    "this trained checkpoint on the item population of each probe (cluster population, every cluster weighing "
    "the same, where cluster_ids are given)"
)
SCOPE_RECIPE = "the training recipe: new training seeds and new items/clusters"

# Bets as fractions of the largest one that keeps every factor positive. Fixed: tuning them on the scores
# would invalidate the test.
BET_FRACTIONS = (0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 0.95)
# The t-test is anti-conservative when rare large losses hide among unchanged or barely changed units. It is
# therefore limited to unit changes in {-1, 0, 1}, where the discordance is the second moment; graded scores and
# cluster means can be discordant everywhere through tiny changes.
T_MIN_UNITS = 300
T_MIN_DISCORDANCE = 0.10


# ----------------------------------------------------------------- p-values for H: E[X] <= bound, X in [-1, 1]
def _mixture_log_e(x: np.ndarray, bound: float) -> np.ndarray:
    """``log E_G`` along the last axis for ``E_G = mean_c prod_{g<=G} (1 + c (x_g - bound) / (1 + bound))``.

    Every factor is at least ``1 - c > 0`` and has mean at most 1 under H, so each product, and hence the
    average, is a nonnegative supermartingale started at 1.
    """
    total = np.full(x.shape, -np.inf)
    for c in BET_FRACTIONS:
        total = np.logaddexp(total, np.cumsum(np.log1p(c * (x - bound) / (1.0 + bound)), axis=-1))
    return total - math.log(len(BET_FRACTIONS))


def _agrapa_bets(x: np.ndarray, bound: float) -> np.ndarray:
    """Bets of 2612.17256 eq. (3) at one draw per item; bet ``g`` uses items before ``g`` only."""
    bets = np.zeros(x.shape)
    done = np.arange(2, x.shape[-1])  # completed items before each update from the third on
    mean = np.cumsum(x, axis=-1)[..., 1:-1] / done
    square = np.cumsum(x * x, axis=-1)[..., 1:-1]
    variance = np.maximum((square - done * mean**2) / (done - 1), 1e-10)
    delta = np.maximum(mean - bound, 0.0)
    regularizer = 0.05 / np.sqrt(done + 1.0)
    bets[..., 2:] = np.minimum(delta / (variance + delta**2 + regularizer), (1.0 - 0.001) / (1.0 + bound))
    return bets


def _ville_p(log_e: np.ndarray) -> Any:
    """``min(1, 1 / max_G E_G)``: a valid p-value for a nonnegative supermartingale started at 1."""
    return np.exp(-np.maximum(log_e.max(axis=-1), 0.0))


def _p_mixture(x: np.ndarray, bound: float) -> Any:
    return _ville_p(_mixture_log_e(x, bound))


def _p_agrapa(x: np.ndarray, bound: float) -> Any:
    return _ville_p(np.cumsum(np.log1p(_agrapa_bets(x, bound) * (x - bound)), axis=-1))


def _p_hoeffding(x: np.ndarray, bound: float) -> Any:
    """2609.13714 eq. (17) with range width ``W = 2``."""
    return np.exp(-x.shape[-1] * np.maximum(x.mean(axis=-1) - bound, 0.0) ** 2 / 2.0)


def _p_t(x: np.ndarray, bound: float) -> float:
    """One-sided one-sample t-test (approximate); the caller guarantees a positive standard deviation."""
    se = float(x.std(ddof=1)) / math.sqrt(x.size)
    return student_t_cdf(-(float(x.mean()) - bound) / se, x.size - 1)


_TESTS: dict[TestName, Callable[[np.ndarray, float], Any]] = {
    "mixture": _p_mixture,
    "agrapa": _p_agrapa,
    "hoeffding": _p_hoeffding,
    "t": _p_t,
}


def _lower_bound(test: TestName, x: np.ndarray, alpha: float) -> float | None:
    """Lower ``1 - alpha`` confidence bound for ``E[X]``: the largest ``bound`` whose null is rejected.

    The p-value increases with ``bound`` except for aGRAPA, whose bets change with it (``None`` there).
    """
    if test == "agrapa":
        return None
    p_value = _TESTS[test]
    low, high = -1.0, 1.0  # invariant: `low` is rejected (or the trivial bound), `high` is not
    for _ in range(30):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if p_value(x, mid) <= alpha else (low, mid)
    return low


# ------------------------------------------------------------------------------------------------ verdicts
@dataclass(frozen=True)
class ProbeVerdict:
    """Verdict on one probe. Changes are ``after - base``: negative means worse.

    ``p_noninferior`` tests "the drop is at least the tolerance"; ``p_regressed`` tests "the drop is at most
    the tolerance" and ``p_regressed_holm`` adjusts it over the probes. ``change_lower_bound`` is a one-sided
    bound at the level used for this checkpoint. ``mean_change`` averages over the tested units, so with
    clusters every cluster weighs the same; ``item_mean_change`` averages over items, like the report's
    ``absolute_drop``. When only the latter exceeds the tolerance the probe is not certified. A probe with
    ``base_mean <= tolerance`` cannot show an unacceptable drop and is never certified. ``n_units`` counts items
    or clusters, for :func:`recipe_gate` training seeds. ``None`` marks an undefined quantity.
    """

    name: str
    tolerance: float
    n_items: int
    n_units: int
    base_mean: float
    mean_change: float
    item_mean_change: float
    discordance: float | None  # fraction of units whose score changed
    change_lower_bound: float | None
    p_noninferior: float | None
    p_regressed: float | None
    test_used: str
    note: str = ""
    # Both are set jointly over all probes.
    p_regressed_holm: float | None = None
    state: State = "inconclusive"


@dataclass(frozen=True)
class RetentionVerdict:
    """Whole-model verdict. ``certified`` requires every probe to be certified; one regressed probe suffices
    for ``regressed``. ``p_value`` is the largest per-probe ``p_noninferior``, compared with ``level``.
    """

    state: State
    scope: str
    p_value: float | None
    alpha: float
    num_screened: int  # checkpoints screened on these probes
    level: float  # alpha / num_screened
    order_seed: int | None  # seed of the item order the betting tests used
    probes: dict[str, ProbeVerdict]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _level(alpha: float, num_screened: int) -> float:
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    if isinstance(num_screened, bool) or not isinstance(num_screened, int) or num_screened < 1:
        raise ValueError(f"num_screened must be an integer >= 1, got {num_screened!r}")
    return alpha / num_screened


def _tolerances(tolerance: Tolerance, names: Sequence[str]) -> dict[str, float]:
    if isinstance(tolerance, Mapping):
        if set(tolerance) != set(names):
            raise ValueError(f"tolerances for {sorted(tolerance)} but probes are {sorted(names)}")
        out = {n: float(tolerance[n]) for n in names}
    else:
        out = {n: float(tolerance) for n in names}
    for name, eps in out.items():
        if not 0.0 <= eps < 1.0:
            raise ValueError(f"{name}: tolerance must be in [0, 1), got {eps}")
    return out


def _unit_scores(
    name: str, base: Scores, after: Scores, clusters: Sequence[Hashable] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Base and after scores per item, or their means per cluster (in order of first appearance)."""
    b, a = np.asarray(base, dtype=np.float64), np.asarray(after, dtype=np.float64)
    if b.ndim != 1 or b.size == 0 or a.shape != b.shape:
        raise ValueError(
            f"{name}: need two equally long, non-empty 1D score vectors, got {b.shape}, {a.shape}"
        )
    for scores in (b, a):
        if not np.all((scores >= 0.0) & (scores <= 1.0)):  # also False for NaN
            raise ValueError(f"{name}: scores must lie in [0, 1]; the tests rely on that bound")
    if clusters is None:
        return b, a
    if len(clusters) != b.size:
        raise ValueError(f"{name}: {len(clusters)} cluster ids for {b.size} items")
    position = {c: k for k, c in enumerate(dict.fromkeys(clusters))}
    index = np.array([position[c] for c in clusters])
    sizes = np.bincount(index)
    return np.bincount(index, weights=b) / sizes, np.bincount(index, weights=a) / sizes


def _test_probe(
    name: str,
    units: tuple[np.ndarray, np.ndarray],
    n_items: int,
    item_mean_change: float,
    eps: float,
    test: TestName,
    level: float,
    seed: int,
) -> ProbeVerdict:
    base, after = units
    x = after - base
    discordance = float(np.mean(x != 0.0))
    note = ""
    used = test
    t_allowed = (
        x.size >= T_MIN_UNITS
        and discordance >= T_MIN_DISCORDANCE
        and bool(np.isin(x, (-1.0, 0.0, 1.0)).all())
        and np.ptp(x) > 0.0  # otherwise the standard error is 0
    )
    if test == "t" and not t_allowed:
        used = "mixture"
        note = (
            f"t-test needs >= {T_MIN_UNITS} units that change by -1, 0 or 1 (not all alike) and discordance >= "
            f"{T_MIN_DISCORDANCE}; got {x.size} units, discordance {discordance:.3f}: the mixture test was used"
        )
    elif test == "t":
        note = "approximate: the t-test has no finite-sample guarantee"
    # A shuffle fixed in advance, so that a probe sorted by topic or difficulty does not steer the bets.
    x = x[np.random.default_rng(seed).permutation(x.size)]
    p_value = _TESTS[used]
    return ProbeVerdict(
        name=name,
        tolerance=eps,
        n_items=n_items,
        n_units=x.size,
        base_mean=float(base.mean()),
        mean_change=float(x.mean()),
        item_mean_change=item_mean_change,
        discordance=discordance,
        change_lower_bound=_lower_bound(used, x, level),
        p_noninferior=float(p_value(x, -eps)) if eps > 0.0 else None,
        p_regressed=float(p_value(-x, eps)) if eps > 0.0 else None,
        test_used=used,
        note=note,
    )


def _decide(
    tested: Sequence[ProbeVerdict], alpha: float, num_screened: int, scope: str, seed: int | None
) -> RetentionVerdict:
    """Assign the per-probe states and combine them; the inputs carry p-values only."""
    level = _level(alpha, num_screened)
    probes: dict[str, ProbeVerdict] = {}
    for p, p_holm in zip(tested, holm_adjust([p.p_regressed for p in tested])):
        safe = p.p_noninferior is not None and p.p_noninferior <= level
        harmed = p_holm is not None and p_holm <= level
        state: State = "certified" if safe else "regressed" if harmed else "inconclusive"
        note = p.note
        if p.tolerance == 0.0:
            # With eps = 0 "certified" would mean "strictly better": an unchanged model never passes.
            state, note = "no_tolerance_declared", "declare a tolerance > 0 before evaluating"
        elif safe and harmed:
            # Possible for a betting test when the changes drift along the order: evidence against iid items.
            state, note = "inconclusive", "both one-sided tests reject: the items do not look iid"
        elif safe and p.base_mean <= p.tolerance:
            state, note = "inconclusive", "floor effect: the base score does not exceed the tolerance"
        elif safe and p.item_mean_change < -p.tolerance <= p.mean_change:
            # Large clusters lost more than small ones: cluster size matters, the cluster mean hides the drop.
            state = "inconclusive"
            note = f"the mean over items changed by {p.item_mean_change:.4f}, beyond the tolerance"
        probes[p.name] = replace(p, state=state, note=note, p_regressed_holm=p_holm)

    states = {p.state for p in probes.values()}
    overall: State = "inconclusive"
    if "regressed" in states:
        overall = "regressed"
    elif "no_tolerance_declared" in states:
        overall = "no_tolerance_declared"
    elif states == {"certified"}:
        overall = "certified"
    p_values = [p.p_noninferior for p in probes.values() if p.p_noninferior is not None]
    return RetentionVerdict(
        state=overall,
        scope=scope,
        p_value=max(p_values) if len(p_values) == len(probes) else None,
        alpha=alpha,
        num_screened=num_screened,
        level=level,
        order_seed=seed,
        probes=probes,
    )


def _check_probes(base: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    if not base or set(base) != set(after):
        raise ValueError(f"need the same non-empty probe set, got {sorted(base)} and {sorted(after)}")
    return list(base)


def retention_gate(
    base: Mapping[str, Scores],
    after: Mapping[str, Scores],
    *,
    tolerance: Tolerance,
    cluster_ids: Mapping[str, Sequence[Hashable]] | None = None,
    alpha: float = 0.05,
    test: TestName = "mixture",
    num_screened: int = 1,
    order_seed: int = 0,
) -> RetentionVerdict:
    """Gate one checkpoint on per-item scores ``{probe: [score of item i]}`` of both models.

    ``tolerance`` is the largest acceptable drop of the mean score, one number or one per probe; 0 yields
    ``no_tolerance_declared``. ``cluster_ids`` groups dependent items of a probe; the mean is then taken over the
    cluster means, and a probe whose plain item mean dropped by more than the tolerance is not certified.

    ``test``: ``"mixture"`` and ``"agrapa"`` are valid at any size but depend on the item order, which is
    shuffled with ``order_seed`` (fix it in advance; trying seeds is a search). ``"hoeffding"`` is valid and
    very weak. ``"t"`` is approximate (simulated error up to 6.5% at a nominal 5%, worst when the tolerance is as
    large as the discordance) and is for 0/1 scores: it falls back to the mixture below ``T_MIN_UNITS`` units,
    below ``T_MIN_DISCORDANCE`` discordance, or when a unit changed by a fraction, as graded scores and cluster
    means do; ``test_used`` shows what ran.

    ``num_screened`` is the number of checkpoints evaluated on these items, INCLUDING the ones discarded;
    each is tested at ``alpha / num_screened``. Use 1 only for a checkpoint chosen on other data.
    """
    names = _check_probes(base, after)
    if test not in _TESTS:
        raise ValueError(f"unknown test {test!r}; choose from {sorted(_TESTS)}")
    clusters = cluster_ids or {}
    if not set(clusters) <= set(names):
        raise ValueError(f"cluster_ids for unknown probes {sorted(set(clusters) - set(names))}")
    level = _level(alpha, num_screened)
    eps = _tolerances(tolerance, names)
    tested = []
    for n in names:
        units = _unit_scores(n, base[n], after[n], clusters.get(n))
        change = float(
            np.mean(np.asarray(after[n], dtype=np.float64) - np.asarray(base[n], dtype=np.float64))
        )
        tested.append(_test_probe(n, units, len(base[n]), change, eps[n], test, level, order_seed))
    return _decide(tested, alpha, num_screened, SCOPE_CHECKPOINT, order_seed)


def gate_report(
    report: RetentionReport,
    *,
    stage: Literal["after_training", "after_recovery"] = "after_training",
    tolerance: Tolerance | None = None,
    **options: Any,
) -> RetentionVerdict:
    """:func:`retention_gate` on a report of ``RetentionSuite.report``, against its base model.

    ``tolerance`` defaults to the report's ``drop_tolerance``, whose own default 0 gives
    ``no_tolerance_declared``. ``options`` are passed on (``alpha``, ``test``, ``num_screened``, ...). Raises
    when the stage shares its parameters with the base model: it would be certified by construction.
    """
    if stage in report.aliased_stages:
        raise ValueError(f"the {stage} model shares its parameters with the base model: nothing to test")
    scores = report.per_example_scores or {}
    if "base" not in scores or stage not in scores:
        raise ValueError(f"the report holds no per-example scores for 'base' and {stage!r}")
    return retention_gate(
        scores["base"],
        scores[stage],
        tolerance=report.drop_tolerance if tolerance is None else tolerance,
        cluster_ids=report.cluster_ids,
        **options,
    )


def screen_checkpoints(
    base: Mapping[str, Scores],
    candidates: Mapping[str, Mapping[str, Scores]],
    *,
    num_screened: int | None = None,
    **options: Any,
) -> dict[str, RetentionVerdict]:
    """Gate ``J`` checkpoints on the same items at ``alpha / J`` each (2609.13714, Theorem 2.1).

    The probability of certifying ANY checkpoint with an unacceptable drop is then at most ``alpha``, so any
    certified one may be selected. ``num_screened`` (default: the number of ``candidates``) must also count
    checkpoints that were evaluated on these items and dropped. ``options`` go to :func:`retention_gate`.
    """
    count = len(candidates) if num_screened is None else num_screened
    if count < len(candidates):
        raise ValueError(f"num_screened={count} is below the {len(candidates)} candidates given")
    return {
        name: retention_gate(base, scores, num_screened=count, **options)
        for name, scores in candidates.items()
    }


def recipe_gate(
    base: Mapping[str, ItemOutcomes],
    after: Mapping[str, ItemOutcomes],
    *,
    tolerance: Tolerance,
    alpha: float = 0.05,
    num_screened: int = 1,
) -> RetentionVerdict:
    """The same verdicts for a claim about the training recipe, from several training seeds per probe.

    Uses the crossed seed x item standard error of :func:`~research_rl.evaluation.inference.crossed_paired_test`
    with the null shifted to ``-tolerance`` and ``min(seeds, effective clusters) - 1`` df; items, not clusters,
    weigh the same. Needs at least two seeds (three give 2 df and little power). A single pretrained base model
    is entered by repeating its scores for every seed. A zero or undefined standard error is ``inconclusive``.

    The level relies on roughly normal seed effects. ``S`` seeds miss a failure that hits a fraction ``q`` of the
    training runs with probability ``(1 - q)^S``, and the runs that did not fail then agree closely, so the test
    passes. In simulation (one run in six loses 30 points, mean drop 5.8 points, tolerance 5) the false
    certification rate is about 58%, 34% and 16% with 3, 6 and 10 seeds instead of 5%. If runs lose 0 or 10
    points at equal odds, 3 seeds claim ``regressed`` in about 12%. No test on the observed seeds can repair
    this; every verdict carries a note with the failure rate its seeds cannot exclude.
    NOT_TESTED: bimodal seed effects other than these two; do not rely on fewer than 6 seeds.
    """
    names = _check_probes(base, after)
    level = _level(alpha, num_screened)
    tested = []
    for name, eps in _tolerances(tolerance, names).items():
        result = crossed_paired_test(after[name], base[name])
        row = result.crossed
        p_ni = p_harm = lower = None
        if row.status == "ok" and row.se is not None and row.df is not None:
            lower = row.estimate + student_t_ppf(level, row.df) * row.se
            if eps > 0.0:
                t = (row.estimate + eps) / row.se
                p_ni, p_harm = student_t_cdf(-t, row.df), student_t_cdf(t, row.df)
            unseen = 1.0 - level ** (1.0 / result.n_seeds)
            note = (
                f"{row.note}; assumes roughly normal seed effects: {result.n_seeds} seeds cannot exclude "
                f"a failure that hits up to {unseen:.0%} of training runs"
            )
        else:
            note = f"standard error {row.status}: {row.note}"
        tested.append(
            ProbeVerdict(
                name=name,
                tolerance=eps,
                n_items=result.n_items,
                n_units=result.n_seeds,
                base_mean=float(base[name].scores.mean()),
                mean_change=row.estimate,
                item_mean_change=row.estimate,
                discordance=None,
                change_lower_bound=lower,
                p_noninferior=p_ni,
                p_regressed=p_harm,
                test_used="crossed_t",
                note=note,
            )
        )
    return _decide(tested, alpha, num_screened, SCOPE_RECIPE, None)


# ------------------------------------------------------------------------------------------------ planning
def required_units(
    *,
    tolerance: float,
    discordance: float,
    change: float = 0.0,
    power: float = 0.8,
    alpha: float = 0.05,
    max_units: int = 5000,
    replications: int = 2000,
    seed: int = 0,
) -> int | None:
    """Items (or clusters) one probe needs to be certified by the mixture test, by simulation.

    Assumes 0/1 scores, a fraction ``discordance`` of items that flip and a true mean ``change``: returns the
    ``power`` quantile of the first item at which the test rejects, or ``None`` beyond ``max_units``. The
    probability that ALL probes pass is lower than ``power``. For the t-test the usual formula
    ``(z_{1-alpha} + z_{power})^2 (discordance - change^2) / (tolerance + change)^2`` gives a smaller number.
    """
    if not 0.0 < tolerance < 1.0 or not 0.0 < power < 1.0 or max_units < 1 or replications < 1:
        raise ValueError("need tolerance and power in (0, 1), max_units >= 1 and replications >= 1")
    if not abs(change) <= discordance <= 1.0:
        raise ValueError("need |change| <= discordance <= 1")
    log_threshold = -math.log(_level(alpha, 1))
    rng = np.random.default_rng(seed)
    first = np.full(replications, math.inf)
    for k in range(replications):
        u = rng.random(max_units)
        gained, lost = (discordance + change) / 2.0, (discordance - change) / 2.0
        x = (u < gained).astype(np.float64) - (u >= 1.0 - lost)
        crossed = _mixture_log_e(x, -tolerance) >= log_threshold
        if crossed.any():
            first[k] = int(crossed.argmax()) + 1
    needed = float(np.sort(first)[math.ceil(power * replications) - 1])
    return int(needed) if math.isfinite(needed) else None
