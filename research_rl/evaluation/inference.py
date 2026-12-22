"""Statistical inference for seed x item evaluations: crossed tests, Holm, TOST and run counts.

New comparisons of arms must take p-values, Holm adjustments and equivalence tests from here. The older McNemar
helpers in ``c1_advisor_baselines.stats_ci`` and ``opd_rl_fusion.stats_eval`` are still in place; applied to
pooled seeds x items they must not support a claim about a method. (``evaluation.leakage`` computes its own
permutation p-value, which answers another question.)

Evaluating ``S`` training seeds on the SAME ``I`` items gives ``S*I`` dependent cells; pooling them into
one McNemar / Wilson / iid-bootstrap analysis rejects a true null far too often.

Sources
-------
* arXiv 2506.20749v2 (2026-02-18, Davezies, D'Haultfoeuille & Guyonvarch, "Analytic inference with two-way
  clustering"). Paper: ``Vu = V1 + V2 - V12`` and ``se = max(se1, se2, se_u)`` (eq. 1-2), asymptotically
  valid when both dimensions grow (Theorem 1). OUR finite-sample adaptation: degrees-of-freedom factors,
  a double-centred ``V12``, ``V12`` as an extra floor inside the maximum (can only raise ``se``), a t
  reference with ``min(S, C) - 1`` df instead of the normal quantile (common two-way-clustering practice,
  arXiv 2205.03285), and ``p = None`` at ``se = 0`` where the paper rejects.
* Clusters of unequal size: arXiv 2205.03285v1 (2022-05-06, MacKinnon, Nielsen & Webb, "Cluster-robust
  inference"). Paper: one dominant cluster makes t(C - 1) tests reject far too often (Section 4.3.1), and the
  cluster jackknife variance (CV3), used here for ``V2``, is the most reliable of the usual ones. OURS, a
  heuristic checked by simulation only: ``C_eff = I^2 / sum_c n_c^2`` in place of ``C`` in every df, and no
  item-level or crossed test below ``C_eff = 2`` (e.g. one cluster with over 71% of the items). With equal
  sizes both reduce to the plain formulas.
* arXiv 2610.23700v1 (2026-10-16, Knopov & Shvai, "Equivalence testing and run-count design for stochastic
  machine-learning experiments"). Paper: Welch TOST (eq. 6-7), CI duality (Prop. 3), shifted-t power
  (eq. 11), a floor of five runs (Remark 3), the exact pooled-model power integral (Shieh 2016) and the upper
  80% bound for a pilot variance (Browne 1995). OURS: run counts for seed-matched arms (``SE = s_d/sqrt(n)``,
  ``n - 1`` df), TOST on the crossed standard error, and the four verdict labels.
* Holm (1979) step-down adjustment.

Assumptions: complete seed x item arrays (every seed on every item); seeds exchangeable; clusters independent
of each other and cluster size unrelated to the effect; approximately normal run-level means. A rare
collapsed-run mode breaks the last one and can yield false equivalence.
Uniform validity needs extra conditions (Theorem 2): for weak seed and item effects plus an interaction of
matching size the paper reports an asymptotic level peaking near 11% instead of 5% (Section 2.5); in our
simulation of that construction the default test rejected about 4% at 3 x 3, 8% at 10 x 10 and 9-10% at
20 x 20 and 40 x 40.

NOT_TESTED: size guarantees at 2-3 seeds beyond the simulations in ``tests/research_rl/test_inference.py``
(the paper's own simulations use 10+ clusters per dimension); any real RL fine-tuning seed distribution.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal

import numpy as np

SCOPE_CROSSED = "method claim: new training seeds and new items/clusters"
SCOPE_SEED = "conditional on this test set"
SCOPE_ITEM = "conditional on these checkpoints"

MIN_RUNS = 5  # arXiv 2610.23700v1, Remark 3
_REL_TOL = 1e-12  # a standard error below this fraction of the score scale is rounding noise, i.e. zero

Status = Literal["ok", "degenerate", "not_estimable"]
Design = Literal["paired", "independent"]


# ---------------------------------------------------------------------------------- distributions
def _beta_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 100_000):
        for num in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def _t_two_sided(t: float, df: float) -> float:
    """``P(|T_df| >= |t|)``, accurate in the far tail."""
    if not df > 0 or math.isinf(df) or math.isnan(t):
        raise ValueError(f"need finite df > 0 and a non-NaN t, got df={df}, t={t}")
    if t == 0.0:
        return 1.0
    if math.isinf(t):
        return 0.0
    # I_x(df/2, 1/2) with x = df/(df+t^2); y = 1-x is formed without cancellation.
    ratio = t / math.sqrt(df)
    y = ratio * ratio / (1.0 + ratio * ratio)
    x = 1.0 / (1.0 + ratio * ratio)
    a, b = df / 2.0, 0.5
    log_y = 2.0 * math.log(abs(ratio)) - math.log1p(ratio * ratio)
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) - a * math.log1p(ratio * ratio) + b * log_y
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, front * _beta_fraction(a, b, x) / a)
    return max(0.0, 1.0 - front * _beta_fraction(b, a, y) / b)


def student_t_cdf(t: float, df: float) -> float:
    """CDF of Student's t with real ``df > 0``."""
    tail = 0.5 * _t_two_sided(t, df)
    return tail if t < 0 else 1.0 - tail


def _bisect_decreasing(f: Callable[[float], float], target: float) -> float:
    """Root ``x >= 0`` of the decreasing function ``f(x) = target``, to floating-point resolution."""
    lo, hi = 0.0, 1.0
    while f(hi) > target:
        lo, hi = hi, hi * 2.0
    while True:
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            return mid
        if f(mid) > target:
            lo = mid
        else:
            hi = mid


@lru_cache(maxsize=4096)
def student_t_ppf(q: float, df: float) -> float:
    """Quantile of Student's t with real ``df > 0``."""
    if not 0.0 < q < 1.0:
        raise ValueError(f"q must be in (0, 1), got {q}")
    if q == 0.5:
        return 0.0
    x = _bisect_decreasing(lambda t: 0.5 * _t_two_sided(t, df), min(q, 1.0 - q))
    return x if q > 0.5 else -x


def _chi2_sf(x: float, df: float) -> float:
    """Upper tail of chi-square: power series for small ``x``, continued fraction otherwise."""
    if x <= 0.0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    front = math.exp(a * math.log(z) - z - math.lgamma(a))
    if z < a + 1.0:
        term = total = 1.0 / a
        k = a
        while term > total * 1e-17:
            k += 1.0
            term *= z / k
            total += term
        return max(0.0, 1.0 - front * total)
    b = z + 1.0 - a
    c, d = 1e300, 1.0 / b
    h = d
    for i in range(1, 100_000):
        num = -i * (i - a)
        b += 2.0
        d = 1.0 / (num * d + b)
        c = b + num / c
        h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            return front * h
    raise ArithmeticError("incomplete gamma continued fraction did not converge")


# ---------------------------------------------------------------------------------- outcomes
def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real | np.bool_)


@dataclass(frozen=True, eq=False)
class ItemOutcomes:
    """Per-item scores of ONE arm: ``scores[s, i]`` is ``seeds[s]`` evaluated on ``item_ids[i]``.

    The array must be complete and finite. Average repeated draws of a cell before building this object:
    duplicate cells raise. ``cluster_ids`` (one per item, e.g. a template or passage id) marks items that are
    not independent. Masked and non-numeric arrays raise. ``truncated`` optionally flags completions cut at the
    token limit. On disk it is JSONL with one record ``{arm, seed, item_id, cluster_id, score[, truncated]}`` per cell.
    """

    arm: str
    seeds: tuple[int, ...]
    item_ids: tuple[str, ...]
    scores: np.ndarray
    cluster_ids: tuple[str, ...] | None = None
    truncated: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.arm, str) or not self.arm:
            raise ValueError("arm must be a non-empty string")
        seeds = tuple(self.seeds)
        if any(isinstance(s, bool) or not isinstance(s, numbers.Integral) for s in seeds):
            raise ValueError("seeds must be integers")
        seeds = tuple(int(s) for s in seeds)
        items = tuple(self.item_ids)
        clusters = None if self.cluster_ids is None else tuple(self.cluster_ids)
        for name, ids in (("item_ids", items), ("cluster_ids", clusters or ())):
            if any(not isinstance(x, str) or not x for x in ids):
                raise ValueError(f"{name} must be non-empty strings")
        if not seeds or not items:
            raise ValueError("at least one seed and one item are required")
        if len(set(seeds)) != len(seeds) or len(set(items)) != len(items):
            raise ValueError("duplicate seeds or item_ids")
        if clusters is not None and len(clusters) != len(items):
            raise ValueError(f"{len(clusters)} cluster_ids for {len(items)} items")
        shape = (len(seeds), len(items))
        if any(isinstance(x, np.ma.MaskedArray) for x in (self.scores, self.truncated)):
            raise ValueError("masked arrays are rejected: a missing cell is an error")
        raw = np.asarray(self.scores)
        if raw.dtype.kind not in "biuf":
            raise ValueError(f"scores must be numeric, got dtype {raw.dtype}")
        scores = np.array(raw, dtype=np.float64)
        if scores.shape != shape:
            raise ValueError(f"scores have shape {scores.shape}, expected (seeds, items) = {shape}")
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores must be finite; a missing cell is an error, not a NaN")
        scores.setflags(write=False)
        truncated = None
        if self.truncated is not None:
            truncated = np.array(self.truncated)
            if truncated.shape != shape or truncated.dtype != np.bool_:
                raise ValueError(f"truncated must be a boolean array of shape {shape}")
            truncated.setflags(write=False)
        for name, value in (
            ("seeds", seeds),
            ("item_ids", items),
            ("scores", scores),
            ("cluster_ids", clusters),
            ("truncated", truncated),
        ):
            object.__setattr__(self, name, value)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> ItemOutcomes:
        """Build from one mapping per cell; raise on duplicate, missing or inconsistent cells."""
        required = {"arm", "seed", "item_id", "score"}
        allowed = required | {"cluster_id", "truncated"}
        cells: dict[tuple[int, str], tuple[float, bool | None]] = {}
        clusters: dict[str, str | None] = {}
        arms: set[Any] = set()
        for n, rec in enumerate(records):
            if required - rec.keys() or rec.keys() - allowed:
                raise ValueError(
                    f"record {n}: missing {sorted(required - rec.keys())}, unknown {sorted(rec.keys() - allowed)}"
                )
            arms.add(rec["arm"])
            if len(arms) > 1:
                raise ValueError(f"record {n}: several arms in one container: {sorted(map(str, arms))}")
            seed, item, score = rec["seed"], rec["item_id"], rec["score"]
            if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
                raise ValueError(f"record {n}: seed must be an integer, got {seed!r}")
            if not isinstance(item, str):
                raise ValueError(f"record {n}: item_id must be a string, got {item!r}")
            if not _is_number(score):
                raise ValueError(f"record {n}: score must be a number, got {score!r}")
            flag = rec.get("truncated")
            if flag is not None and not isinstance(flag, bool | np.bool_):
                raise ValueError(f"record {n}: truncated must be a boolean, got {flag!r}")
            key = (int(seed), item)
            if key in cells:
                raise ValueError(f"record {n}: duplicate cell seed={seed}, item_id={item!r}")
            cluster = rec.get("cluster_id")
            if cluster is not None and not isinstance(cluster, str):
                raise ValueError(f"record {n}: cluster_id must be a string or null, got {cluster!r}")
            if clusters.setdefault(item, cluster) != cluster:
                raise ValueError(f"record {n}: item {item!r} has two cluster_ids")
            cells[key] = (float(score), None if flag is None else bool(flag))
        if not cells:
            raise ValueError("no records")
        seeds = sorted({s for s, _ in cells})
        missing = [(s, i) for s in seeds for i in clusters if (s, i) not in cells]
        if missing:
            raise ValueError(f"{len(missing)} missing (seed, item_id) cells, e.g. {missing[:5]}")
        flags = [[cells[s, i][1] for i in clusters] for s in seeds]
        for name, values in (
            ("cluster_id", list(clusters.values())),
            ("truncated", [f for row in flags for f in row]),
        ):
            if any(v is None for v in values) and any(v is not None for v in values):
                raise ValueError(f"{name} must be given for every cell or for none")
        return cls(
            arm=arms.pop(),
            seeds=tuple(seeds),
            item_ids=tuple(clusters),
            scores=np.array([[cells[s, i][0] for i in clusters] for s in seeds]),
            cluster_ids=None
            if None in clusters.values()
            else tuple(c for c in clusters.values() if c is not None),
            truncated=None if flags[0][0] is None else np.array(flags, dtype=np.bool_),
        )

    def to_records(self) -> list[dict[str, Any]]:
        records = []
        for s, seed in enumerate(self.seeds):
            for i, item in enumerate(self.item_ids):
                rec: dict[str, Any] = {
                    "arm": self.arm,
                    "seed": seed,
                    "item_id": item,
                    "cluster_id": None if self.cluster_ids is None else self.cluster_ids[i],
                    "score": float(self.scores[s, i]),
                }
                if self.truncated is not None:
                    rec["truncated"] = bool(self.truncated[s, i])
                records.append(rec)
        return records

    def save_jsonl(self, path: str | Path) -> None:
        text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in self.to_records())
        Path(path).write_text(text, encoding="utf-8")

    @classmethod
    def load_jsonl(cls, path: str | Path) -> ItemOutcomes:
        with Path(path).open(encoding="utf-8") as handle:
            return cls.from_records(json.loads(line) for line in handle if line.strip())


# ---------------------------------------------------------------------------------- crossed inference
@dataclass(frozen=True)
class InferenceRow:
    """One estimate with its standard error, t reference and the population it speaks about (``scope``).

    ``status``: ``ok``; ``degenerate`` (zero standard error: no p-value); ``not_estimable`` (one seed, or fewer
    than two effective clusters). ``p_value`` is two-sided for "the estimate is 0" and is ``None`` for single-arm means.
    """

    scope: str
    estimate: float
    se: float | None
    df: float | None
    p_value: float | None
    ci_low: float | None
    ci_high: float | None
    alpha: float
    status: Status
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CrossedResult:
    """The three rows that must be read together, plus the variance components behind them.

    Only ``crossed`` supports a claim about the training method. ``seed_level`` holds the test set fixed;
    ``item_level`` holds the trained checkpoints fixed. ``v_union`` is ``V1 + V2 - V12`` and may be negative.
    ``n_clusters_effective`` is ``I^2 / sum_c n_c^2``: ``n_clusters`` for equal sizes, near 1 when one cluster
    dominates.
    """

    label: str
    n_seeds: int
    n_items: int
    n_clusters: int
    n_clusters_effective: float
    crossed: InferenceRow
    seed_level: InferenceRow
    item_level: InferenceRow
    v_seed: float | None
    v_item: float | None
    v_interaction: float | None
    v_union: float | None

    @property
    def rows(self) -> tuple[InferenceRow, InferenceRow, InferenceRow]:
        return (self.crossed, self.seed_level, self.item_level)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_alpha(alpha: float, upper: float = 1.0) -> None:
    if not 0.0 < alpha < upper:
        raise ValueError(f"alpha must be in (0, {upper}), got {alpha}")


def _row(
    scope: str,
    estimate: float,
    se: float | None,
    df: float,
    alpha: float,
    scale: float,
    *,
    test: bool = True,
    note: str = "",
) -> InferenceRow:
    if se is None:
        return InferenceRow(scope, estimate, None, None, None, None, None, alpha, "not_estimable", note)
    if se <= _REL_TOL * scale:
        note = "zero estimated standard error: no p-value and no interval"
        return InferenceRow(scope, estimate, 0.0, df, None, None, None, alpha, "degenerate", note)
    half = student_t_ppf(1.0 - alpha / 2.0, df) * se
    p = _t_two_sided(estimate / se, df) if test else None
    return InferenceRow(scope, estimate, se, df, p, estimate - half, estimate + half, alpha, "ok", note)


def _cluster_index(outcomes: ItemOutcomes) -> np.ndarray:
    if outcomes.cluster_ids is None:
        return np.arange(len(outcomes.item_ids))
    return np.unique(np.array(outcomes.cluster_ids), return_inverse=True)[1].reshape(-1)


def _crossed(
    x: np.ndarray, cluster: np.ndarray, alpha: float, df_method: str, scale: float, label: str, test: bool
) -> CrossedResult:
    """Two-way variance of ``mean(x)`` for seeds (rows) crossed with item clusters (columns).

    One item per cluster reduces ``V1, V2, V12`` to the ANOVA mean squares over ``N``, and then ``Vu`` is the
    unbiased crossed random-effects variance. ``V12`` sums the item residual within clusters; double-centring
    the cluster sums instead would leak seed effects into ``V12`` when cluster sizes differ. A cluster with
    share ``h`` of the items pulls ``m`` towards itself, which shrinks its own sum by about ``1 - h``; ``V2``
    undoes that (jackknife). ``V12`` keeps the plain factor: a smaller ``V12`` can only raise ``Vu``.
    """
    _check_alpha(alpha)
    if df_method not in ("min", "satterthwaite"):
        raise ValueError(f"df_method must be 'min' or 'satterthwaite', got {df_method!r}")
    s, i = x.shape
    c = int(cluster.max()) + 1
    n = s * i
    sizes = np.bincount(cluster, minlength=c)
    c_eff = i**2 / int((sizes**2).sum())  # exactly c for equal sizes
    m = float(x.mean())
    row_dev = x.mean(axis=1) - m
    col_dev = x.mean(axis=0) - m
    v1 = v2 = v12 = vu = None
    if s > 1:
        v1 = float((row_dev**2).sum()) / ((s - 1) * s)
    if c > 1:
        by_cluster = np.bincount(cluster, weights=col_dev, minlength=c)
        v2 = (c - 1) / c * float(((by_cluster / (1.0 - sizes / i)) ** 2).sum()) / i**2
    item_note = "" if c_eff == c else f"{c} unequal clusters count as {c_eff:.1f}: df = {c_eff - 1.0:.1f}"
    if c_eff < 2.0:
        item_note = f"needs at least two effective items/clusters, got {c_eff:.2f} from {c}"
    se_crossed, df = None, 0.0
    note = "needs at least two seeds" if s < 2 else item_note
    if v1 is not None and v2 is not None:
        resid = x - m - row_dev[:, None] - col_dev[None, :]
        w = np.stack([np.bincount(cluster, weights=r, minlength=c) for r in resid])
        df12 = (s - 1) * (c - 1)
        v12 = s * c / df12 * float((w**2).sum()) / n**2
        vu = v1 + v2 - v12
        largest = max(v1, v2, v12, vu)
        if c_eff >= 2.0:
            se_crossed = math.sqrt(largest)
            df, note = min(float(s), c_eff) - 1.0, "df = min(seeds, effective clusters) - 1"
            if df_method == "satterthwaite" and largest > 0.0:
                note = "approximate: Satterthwaite df (can be slightly liberal at few seeds)"
                df_vu = (s - 1) * (c_eff - 1.0)
                if largest == vu:
                    df = vu**2 / (v1**2 / (s - 1) + v2**2 / (c_eff - 1.0) + v12**2 / df_vu)
                else:
                    df = s - 1.0 if largest == v1 else c_eff - 1.0 if largest == v2 else df_vu
    return CrossedResult(
        label=label,
        n_seeds=s,
        n_items=i,
        n_clusters=c,
        n_clusters_effective=c_eff,
        crossed=_row(SCOPE_CROSSED, m, se_crossed, df, alpha, scale, test=test, note=note),
        seed_level=_row(
            SCOPE_SEED,
            m,
            None if v1 is None else math.sqrt(v1),
            s - 1,
            alpha,
            scale,
            test=test,
            note="" if s > 1 else "needs at least two seeds",
        ),
        item_level=_row(
            SCOPE_ITEM,
            m,
            None if v2 is None or c_eff < 2.0 else math.sqrt(v2),
            c_eff - 1.0,
            alpha,
            scale,
            test=test,
            note=item_note,
        ),
        v_seed=v1,
        v_item=v2,
        v_interaction=v12,
        v_union=vu,
    )


def crossed_paired_test(
    a: ItemOutcomes,
    b: ItemOutcomes,
    *,
    alpha: float = 0.05,
    df_method: Literal["min", "satterthwaite"] = "min",
) -> CrossedResult:
    """Paired test of ``mean(score_a - score_b)`` over crossed seeds and item clusters.

    Both arms must hold the same seeds, items and cluster assignment (any order; matched by id), otherwise
    this raises. With one seed only the item-level row is estimable, so no method-level p-value exists. Feed
    ``result.crossed.p_value`` of the declared contrasts, and nothing else, to :class:`PrimaryFamily`.

    Items of a dominant cluster are few independent pieces of evidence: below two effective clusters (see the
    module docstring) the crossed and item-level rows are ``not_estimable``.

    ``df_method="min"`` is more conservative than ``"satterthwaite"`` (labelled approximate in the row's note),
    but it is not a guarantee: see the rejection rates of up to 10% in the module docstring.
    Expect low power at 3 seeds (2 df): that is a property of the design, not of the test.
    """
    for name, ids_a, ids_b in (("seeds", a.seeds, b.seeds), ("item_ids", a.item_ids, b.item_ids)):
        if set(ids_a) != set(ids_b):
            diff = sorted(set(ids_a) ^ set(ids_b))  # type: ignore[type-var]
            raise ValueError(f"arms {a.arm!r} and {b.arm!r} have different {name}, e.g. {diff[:5]}")
    seed_pos = {s: k for k, s in enumerate(b.seeds)}
    item_pos = {x: k for k, x in enumerate(b.item_ids)}
    items = [item_pos[x] for x in a.item_ids]
    b_clusters = None if b.cluster_ids is None else tuple(b.cluster_ids[k] for k in items)
    if a.cluster_ids != b_clusters:
        raise ValueError(f"arms {a.arm!r} and {b.arm!r} assign items to different clusters")
    b_scores = b.scores[np.ix_([seed_pos[s] for s in a.seeds], items)]
    scale = max(float(np.abs(a.scores).max()), float(np.abs(b_scores).max()))
    label = f"{a.arm} - {b.arm}"
    return _crossed(a.scores - b_scores, _cluster_index(a), alpha, df_method, scale, label, True)


def crossed_mean_ci(
    outcomes: ItemOutcomes,
    *,
    alpha: float = 0.05,
    df_method: Literal["min", "satterthwaite"] = "min",
    bounds: tuple[float, float] | None = (0.0, 1.0),
) -> CrossedResult:
    """Confidence intervals for one arm's mean score, with the same three rows and no p-values.

    Intervals are clipped to ``bounds`` (``None`` for an unbounded metric; scores outside them raise). When
    every cell equals a bound, the item-level row holds the Clopper-Pearson interval with one trial per
    effective cluster instead of a zero-width interval; the other rows stay ``degenerate``.
    """
    x = outcomes.scores
    if bounds is not None and (x.min() < bounds[0] or x.max() > bounds[1]):
        raise ValueError(f"scores lie outside bounds {bounds}; pass the metric's bounds or None")
    scale = float(np.abs(x).max())
    result = _crossed(x, _cluster_index(outcomes), alpha, df_method, scale, outcomes.arm, False)
    if bounds is None:
        return result
    lo, hi = bounds
    rows = []
    for row in result.rows:
        changes: dict[str, Any] = {}
        if row.ci_low is not None and row.ci_high is not None:
            changes = {"ci_low": max(lo, row.ci_low), "ci_high": min(hi, row.ci_high)}
        elif (
            row is result.item_level
            and row.status == "degenerate"
            and x.min() == x.max()
            and x.min() in bounds
        ):
            miss = (1.0 - (alpha / 2.0) ** (1.0 / result.n_clusters_effective)) * (hi - lo)
            at_top = x.min() == hi
            changes = {
                "ci_low": hi - miss if at_top else lo,
                "ci_high": hi if at_top else lo + miss,
                "note": "every cell is at the bound: Clopper-Pearson, one trial per effective cluster",
            }
        rows.append(InferenceRow(**{**row.to_dict(), **changes}))
    return CrossedResult(**{**vars(result), "crossed": rows[0], "seed_level": rows[1], "item_level": rows[2]})


def _run_metrics(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 2:
        raise ValueError(f"{name} needs a 1D sequence of at least two runs, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be finite")
    return x


def paired_seed_test(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray, *, alpha: float = 0.05
) -> InferenceRow:
    """Paired t-test on one metric per seed (``a[k]`` and ``b[k]`` share a seed), given this test set.

    For results whose per-item outcomes were not saved. It equals the seed-level row of the crossed test.
    """
    _check_alpha(alpha)
    x, y = _run_metrics(a, "a"), _run_metrics(b, "b")
    if x.size != y.size:
        raise ValueError(f"paired arms need equal run counts, got {x.size} and {y.size}")
    d = x - y
    se = float(d.std(ddof=1)) / math.sqrt(d.size)
    scale = max(float(np.abs(x).max()), float(np.abs(y).max()))
    return _row(SCOPE_SEED, float(d.mean()), se, d.size - 1, alpha, scale)


def welch_seed_test(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray, *, alpha: float = 0.05
) -> InferenceRow:
    """Welch t-test on one metric per run for arms trained with unrelated seeds, given this test set."""
    _check_alpha(alpha)
    x, y = _run_metrics(a, "a"), _run_metrics(b, "b")
    va, vb = float(x.var(ddof=1)) / x.size, float(y.var(ddof=1)) / y.size
    denominator = va**2 / (x.size - 1) + vb**2 / (y.size - 1)
    df = (va + vb) ** 2 / denominator if denominator > 0.0 else float(x.size + y.size - 2)
    scale = max(float(np.abs(x).max()), float(np.abs(y).max()))
    return _row(SCOPE_SEED, float(x.mean() - y.mean()), math.sqrt(va + vb), df, alpha, scale)


# ---------------------------------------------------------------------------------- multiplicity
def holm_adjust(pvalues: Sequence[float | None]) -> list[float | None]:
    """Holm step-down adjusted p-values, in input order; controls the family-wise error rate.

    ``None`` (a degenerate or non-estimable test) stays ``None`` but still counts in the family size. Pass
    raw p-values only: adjusting already adjusted values is wrong.
    """
    for p in pvalues:
        if p is not None and (not _is_number(p) or not 0.0 <= p <= 1.0):
            raise ValueError(f"p-values must be numbers in [0, 1] or None, got {p!r}")
    adjusted: list[float | None] = [None] * len(pvalues)
    running = 0.0
    ranked = sorted((float(p), k) for k, p in enumerate(pvalues) if p is not None)
    for rank, (p, k) in enumerate(ranked):
        running = max(running, min(1.0, (len(pvalues) - rank) * p))
        adjusted[k] = running
    return adjusted


@dataclass(frozen=True)
class FamilyDecision:
    p_raw: float | None
    p_holm: float | None
    reject: bool


@dataclass(frozen=True)
class PrimaryFamily:
    """The confirmatory contrasts, declared by name BEFORE results exist (store ``to_dict()`` in the config).

    ``decide`` accepts exactly the declared names, so a contrast can be neither dropped nor added after
    looking. Keep it small: with 3 seeds (2 df) the smallest p needs ``|t| > 9.9`` for 5 contrasts. Everything
    outside the family is exploratory and carries no significance flag.
    """

    contrasts: tuple[str, ...]
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if isinstance(self.contrasts, str):
            raise ValueError("contrasts must be a sequence of names, not one string")
        object.__setattr__(self, "contrasts", tuple(self.contrasts))
        _check_alpha(self.alpha)
        if not self.contrasts or len(set(self.contrasts)) != len(self.contrasts):
            raise ValueError("contrasts must be non-empty and unique")

    def decide(self, raw_pvalues: Mapping[str, float | None]) -> dict[str, FamilyDecision]:
        if set(raw_pvalues) != set(self.contrasts):
            diff = sorted(set(raw_pvalues) ^ set(self.contrasts))
            raise ValueError(f"p-values must match the declared family exactly; mismatch: {diff}")
        raw = [raw_pvalues[name] for name in self.contrasts]
        return {
            name: FamilyDecision(p, adj, adj is not None and adj <= self.alpha)
            for name, p, adj in zip(self.contrasts, raw, holm_adjust(raw))
        }

    def to_dict(self) -> dict[str, Any]:
        return {"contrasts": list(self.contrasts), "alpha": self.alpha, "method": "holm"}


# ---------------------------------------------------------------------------------- equivalence
Verdict = Literal["different", "equivalent", "different_within_margin", "inconclusive", "degenerate"]


@dataclass(frozen=True)
class TostResult:
    """Two one-sided tests of ``|difference| >= margin`` combined with the two-sided difference test.

    ``verdict`` compares the ``1 - alpha`` interval of ``row`` with 0 and the ``1 - 2 alpha`` interval
    ``(ci_low, ci_high)`` with the margin. "No significant difference" alone is ``inconclusive``. The claim
    is limited to ``row.scope``.
    """

    row: InferenceRow
    margin: float
    alpha: float
    p_value: float | None
    ci_low: float | None
    ci_high: float | None
    verdict: Verdict

    @property
    def equivalent(self) -> bool:
        return self.p_value is not None and self.p_value < self.alpha

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "equivalent": self.equivalent}


def _check_margin(margin: float) -> None:
    if not (margin > 0.0 and math.isfinite(margin)):
        raise ValueError(f"margin must be positive and finite, got {margin}")


def tost(row: InferenceRow, margin: float) -> TostResult:
    """TOST at level ``row.alpha`` on any row; fix ``margin`` before the run.

    On ``CrossedResult.crossed`` the claim covers new seeds and items; on a seed-level row it is conditional
    on this test set, where a method x item interaction stays invisible (arXiv 2610.23700v1, Prop. 2). A zero
    standard error is ``degenerate`` and never certifies; a non-estimable or untested row raises.
    """
    _check_margin(margin)
    _check_alpha(row.alpha, 0.5)
    if row.status == "degenerate":
        return TostResult(row, margin, row.alpha, None, None, None, "degenerate")
    if row.se is None or row.df is None or row.p_value is None:
        raise ValueError(
            "equivalence needs an estimable difference (at least two runs), not a single-arm mean"
        )
    p = max(
        student_t_cdf(-(row.estimate + margin) / row.se, row.df),
        student_t_cdf((row.estimate - margin) / row.se, row.df),
    )
    half = student_t_ppf(1.0 - row.alpha, row.df) * row.se
    differs = row.p_value < row.alpha
    verdict: Verdict
    if p < row.alpha:
        verdict = "different_within_margin" if differs else "equivalent"
    else:
        verdict = "different" if differs else "inconclusive"
    return TostResult(row, margin, row.alpha, p, row.estimate - half, row.estimate + half, verdict)


def tost_paired(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray, *, margin: float, alpha: float = 0.05
) -> TostResult:
    """Equivalence of seed-matched arms from one metric per seed (``n - 1`` df)."""
    return tost(paired_seed_test(a, b, alpha=alpha), margin)


def tost_welch(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray, *, margin: float, alpha: float = 0.05
) -> TostResult:
    """Equivalence of independently seeded arms from one metric per run (Welch-Satterthwaite df)."""
    return tost(welch_seed_test(a, b, alpha=alpha), margin)


@lru_cache(maxsize=1)
def _gauss_nodes() -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(200)


def _se_df(n: int, sd: float, design: Design) -> tuple[float, int]:
    if design == "paired":
        return sd / math.sqrt(n), n - 1
    if design == "independent":
        return sd * math.sqrt(2.0 / n), 2 * (n - 1)
    raise ValueError(f"design must be 'paired' or 'independent', got {design!r}")


def _power_heuristic(n: int, sd: float, margin: float, delta: float, alpha: float, design: Design) -> float:
    se, df = _se_df(n, sd, design)
    q = student_t_ppf(1.0 - alpha, df)
    upper = student_t_cdf((margin - delta) / se - q, df)
    return max(0.0, upper + student_t_cdf((margin + delta) / se - q, df) - 1.0)


def _power_exact(n: int, sd: float, margin: float, delta: float, alpha: float, design: Design) -> float:
    """Integrate over ``v = s/sigma`` (scaled chi with ``df``); given ``v`` the estimate is normal.

    Equals the bivariate noncentral-t probability with a common denominator (Shieh 2016).
    """
    se, df = _se_df(n, sd, design)
    q = student_t_ppf(1.0 - alpha, df)
    spread = 10.0 / math.sqrt(2.0 * df)  # the scaled chi has SD below 1/sqrt(2 df)
    lo, hi = max(0.0, 1.0 - spread), min(1.0 + spread, margin / (q * se))
    if hi <= lo:
        return 0.0
    nodes, weights = _gauss_nodes()
    v = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
    log_norm = math.log(2.0) + 0.5 * df * math.log(0.5 * df) - math.lgamma(0.5 * df)
    density = np.exp(log_norm + (df - 1) * np.log(v) - 0.5 * df * v * v)
    phi = NormalDist().cdf
    inside = [phi((margin - delta) / se - q * x) - phi((-margin - delta) / se + q * x) for x in v.tolist()]
    return min(1.0, 0.5 * (hi - lo) * float(np.sum(weights * density * np.array(inside))))


@dataclass(frozen=True)
class TostPower:
    """Probability of certifying equivalence with ``n`` runs per arm; ``exact`` is the one to quote.

    ``heuristic`` is the paper's shifted-t design formula (eq. 11). At 2-3 runs it is often 0 while the exact
    power is well above 0 (up to about 0.6 for two seed-matched runs), so never quote it alone.
    """

    n: int
    sd: float
    margin: float
    difference: float
    alpha: float
    design: Design
    exact: float
    heuristic: float

    @property
    def statement(self) -> str:
        truth = "even if the methods are identical" if self.difference == 0 else "at the assumed difference"
        return f"with {self.n} runs per arm the probability of certifying +/-{self.margin:g} is {self.exact:.3g} {truth}"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "statement": self.statement}


@dataclass(frozen=True)
class RunCount:
    """Runs per arm for a target power; plan with ``n_recommended`` (heuristic count, at least five)."""

    n_recommended: int
    n_heuristic: int
    n_exact: int
    target_power: float
    at_recommended: TostPower

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "at_recommended": self.at_recommended.to_dict()}


def _check_power_args(sd: float, margin: float, difference: float, alpha: float) -> None:
    _check_margin(margin)
    _check_alpha(alpha, 0.5)
    if not (sd > 0.0 and math.isfinite(sd)) or not math.isfinite(difference):
        raise ValueError(f"need finite sd > 0 and a finite difference, got sd={sd}, difference={difference}")


def tost_power(
    n: int,
    *,
    sd: float,
    margin: float,
    difference: float = 0.0,
    alpha: float = 0.05,
    design: Design = "paired",
) -> TostPower:
    """Exact (normal run metrics) and heuristic TOST power for ``n`` runs per arm.

    ``sd`` is the SD of within-seed differences for ``design="paired"`` and the common per-run SD of one arm
    for ``"independent"``. Do not add an item-level ``p(1-p)/m`` term on a shared test set: the observed
    run-to-run SD already contains it. The independent case is exact for the pooled test; Welch has slightly
    less power (by up to 0.027 at n = 5 in the paper, more at 2-3 runs).
    """
    _check_power_args(sd, margin, difference, alpha)
    if n < 2:
        raise ValueError(f"at least two runs per arm are required, got {n}")
    args = (n, sd, margin, difference, alpha, design)
    return TostPower(*args, exact=_power_exact(*args), heuristic=_power_heuristic(*args))


def tost_required_runs(
    *,
    sd: float,
    margin: float,
    power: float = 0.8,
    difference: float = 0.0,
    alpha: float = 0.05,
    design: Design = "paired",
    max_runs: int = 100_000,
) -> RunCount:
    """Smallest number of runs per arm that certifies ``margin`` with probability ``power``.

    Size on :func:`pilot_sd_upper_bound`, not on a pilot's point estimate, and exclude pilot runs from the
    confirmatory test. ``difference = 0`` is the most favourable truth, hence the smallest count. A design whose
    heuristic count exceeds ``max_runs`` raises.
    """
    _check_power_args(sd, margin, difference, alpha)
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")
    if abs(difference) >= margin:
        raise ValueError("no run count certifies a true difference at or beyond the margin")
    if max_runs < 2:
        raise ValueError(f"max_runs must be at least 2, got {max_runs}")
    args = (sd, margin, difference, alpha, design)
    lo, hi = 1, 2
    while _power_heuristic(hi, *args) < power:
        if hi == max_runs:
            raise ValueError(
                f"more than {max_runs} runs per arm needed: the margin is out of reach at this sd"
            )
        lo, hi = hi, min(hi * 2, max_runs)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if _power_heuristic(mid, *args) >= power else (mid, hi)
    exact = hi
    while _power_exact(exact, *args) < power:
        exact += 1
    while exact > 2 and _power_exact(exact - 1, *args) >= power:
        exact -= 1
    n = max(MIN_RUNS, hi)
    at_n = tost_power(n, sd=sd, margin=margin, difference=difference, alpha=alpha, design=design)
    return RunCount(n, hi, exact, power, at_n)


def pilot_sd_upper_bound(sd: float, df: int, *, confidence: float = 0.8) -> float:
    """Upper confidence bound ``sd * sqrt(df / chi2_{1-confidence, df})`` for a normal pilot sample.

    In the paper, sizing on a five-run pilot's point estimate reached 0.60-0.66 power instead of 0.80; this
    bound reached 0.78-0.80 at about 1.5 times the runs (one real seed collection, two margins).
    """
    if not (sd > 0.0 and math.isfinite(sd)) or df < 1:
        raise ValueError(f"need finite sd > 0 and df >= 1, got sd={sd}, df={df}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return sd * math.sqrt(df / _bisect_decreasing(lambda x: _chi2_sf(x, df), confidence))


__all__ = [
    "MIN_RUNS",
    "SCOPE_CROSSED",
    "SCOPE_ITEM",
    "SCOPE_SEED",
    "CrossedResult",
    "FamilyDecision",
    "InferenceRow",
    "ItemOutcomes",
    "PrimaryFamily",
    "RunCount",
    "TostPower",
    "TostResult",
    "crossed_mean_ci",
    "crossed_paired_test",
    "holm_adjust",
    "paired_seed_test",
    "pilot_sd_upper_bound",
    "student_t_cdf",
    "student_t_ppf",
    "tost",
    "tost_paired",
    "tost_power",
    "tost_required_runs",
    "tost_welch",
    "welch_seed_test",
]
