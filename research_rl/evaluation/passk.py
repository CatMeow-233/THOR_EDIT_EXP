"""Paired pass@k difference curve: simultaneous band, dominance test and crossover certificate.

"Method A keeps coverage" or "RL falls behind at large k" is a joint claim about a whole curve. Adjacent
``k`` reuse the same generations, so separate pointwise error bars cannot support it.

Sources
-------
* arXiv 2609.22547v3 (2026-11-03, Yang, "When Pass@k Crossovers Are Real - and Why"). Paper: the studentised
  minimum test of "never worse" with ONE normal multiplier per prompt shared by all ``k`` (Theorem 1), the
  two-sided sup-t band, the crossover rule and the first-loss interval (Proposition 1).
* OURS, not in the paper: clusters of prompts as sampling units (one multiplier per cluster), averaging over
  several checkpoints per arm, the ``+1`` finite-bootstrap p-value from which every decision is taken (the
  critical value is the matching order statistic), ``crossover_p`` (the band inverted in ``alpha``, so that
  Holm applies to it), and the warning below 200 EFFECTIVE units, ``m^2 / sum_g n_g^2`` for ``m`` prompts in
  clusters of size ``n_g`` (the number of clusters if they are equal; same quantity as in ``inference``).

What is conditional: the prompts (or clusters) are an i.i.d. sample from a population; the CHECKPOINTS, the
token limit and the generation counts are fixed. The band says nothing about new training seeds; for that use
``PromptCounts.outcomes_at(k)`` at one pre-declared ``k`` with ``inference.crossed_paired_test``. It is also
not a statement about exactly these prompts: on the same DeepScaleR counts where the paper certifies a loss
for ``k >= 61``, the fixed-benchmark band of arXiv 2612.28138v1 (2026-12-17) certifies none.

Assumptions: i.i.d. generations within a prompt and model; independent units; ``k_max``, ``alpha`` and the
model pairs fixed before looking at the counts. Validity is asymptotic in the number of units: in the
simulations of ``tests/research_rl/test_passk_band.py`` the nominal 95% band covers the whole curve in about
95% of runs with 400 prompts and 92% with 100 clusters of 4 (66% if the clusters are ignored). Uneven clusters
are NOT repaired, only warned about: 5 clusters of 40 plus 195 single prompts (19 effective units) cover the
curve in only about 62% of runs, worse than 19 independent prompts (about 88%). Truncated generations count as
wrong, so unequal truncation can create or hide a crossover.

NOT_TESTED: ``k`` above the number of generations (raises; no extrapolation), adaptive choice of prompts or
``k_max``, a variance or critical value corrected for few or uneven units, any checkpoint of this framework.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from research_rl.evaluation.inference import ItemOutcomes
from research_rl.evaluation.metrics import pass_at_k

ESTIMAND = "prompt population, fixed checkpoints, fixed token limit"
MIN_UNITS = 200  # effective units; below this the band visibly under-covers in simulation
_ZERO = 1e-12  # pass@k lies in [0, 1]; a smaller standard error is rounding noise


@lru_cache(maxsize=65_536)
def _curve(n: int, c: int, k_max: int) -> tuple[float, ...]:
    return tuple(pass_at_k(n, c, k) for k in range(1, k_max + 1))


@dataclass(frozen=True, eq=False)
class PromptCounts:
    """Generation counts of ONE arm: checkpoint ``seeds[s]`` solved ``correct[s, i]`` of ``samples[s, i]``.

    ``truncated[s, i]`` counts the generations cut at ``token_limit``. ``cluster_ids`` (one per prompt) marks
    prompts that are not independent, e.g. variants of one template. Seeds are checkpoints, never prompts.
    """

    arm: str
    seeds: tuple[int, ...]
    prompt_ids: tuple[str, ...]
    samples: np.ndarray
    correct: np.ndarray
    cluster_ids: tuple[str, ...] | None = None
    truncated: np.ndarray | None = None
    token_limit: int | None = None

    def __post_init__(self) -> None:
        shape = (len(self.seeds), len(self.prompt_ids))
        for name in ("samples", "correct", "truncated"):
            value = getattr(self, name)
            if value is None:
                continue
            rows = value if isinstance(value, (list, tuple)) else ()
            if any(isinstance(x, np.ma.MaskedArray) for x in (value, *rows)):
                raise ValueError(f"{name}: masked arrays are rejected: a missing cell is an error")
            x = np.array(value)
            if x.shape != shape or not np.issubdtype(x.dtype, np.integer):
                raise ValueError(f"{name} must be an integer array of shape (seeds, prompts) = {shape}")
            x = x.astype(np.int64)
            x.setflags(write=False)
            object.__setattr__(self, name, x)
        # ItemOutcomes validates names, seeds, ids (unique, non-empty strings) and cluster ids.
        if np.any(self.samples < 1):
            raise ValueError("every prompt needs at least one sample")
        checked = self.outcomes_at(1)
        object.__setattr__(self, "seeds", checked.seeds)
        object.__setattr__(self, "prompt_ids", checked.item_ids)
        object.__setattr__(self, "cluster_ids", checked.cluster_ids)
        if self.truncated is not None and np.any((self.truncated < 0) | (self.truncated > self.samples)):
            raise ValueError("truncated must lie in [0, samples]")
        if self.token_limit is not None and self.token_limit < 1:
            raise ValueError("token_limit must be positive")

    @property
    def truncation_rate(self) -> float | None:
        return None if self.truncated is None else float(self.truncated.sum() / self.samples.sum())

    def outcomes_at(self, k: int) -> ItemOutcomes:
        """Unbiased pass@k per checkpoint and prompt, for the crossed seed x item test at ONE declared ``k``."""
        cells = zip(self.samples.ravel().tolist(), self.correct.ravel().tolist())
        scores = np.array([pass_at_k(n, c, k) for n, c in cells]).reshape(self.samples.shape)
        return ItemOutcomes(self.arm, self.seeds, self.prompt_ids, scores, self.cluster_ids)


@dataclass(frozen=True)
class PassKBand:
    """``difference[k-1] = pass@k(new) - pass@k(ref)`` with a simultaneous ``1 - alpha`` band over all ``k``.

    Three separate levels of evidence: ``visible_crossover`` (may be pure noise), ``dominance_rejected`` (new
    is worse at some ``k``; also true for a model that is worse everywhere) and ``crossover_certified`` (an
    early gain AND a later loss). A missing certificate is not evidence of no crossover: power is usually low.
    For several model pairs pass ``dominance_p`` or ``crossover_p`` to ``inference.PrimaryFamily``.

    ``first_loss`` bounds the first ``k`` with a negative difference; an upper end of ``None`` means no loss
    was certified. Budgets in ``unsupported_k`` have zero sample variance: they get the trivial bounds
    [-1, 1], enter no test and certify nothing. ``ref_by_seed``/``new_by_seed`` are the pass@k curves of each
    checkpoint; their spread is not part of the band. ``n_units_effective`` is below ``n_units`` when clusters
    differ in size and is the number to judge the band by.
    """

    ref: str
    new: str
    estimand: str
    n_prompts: int
    n_units: int
    n_units_effective: float
    alpha: float
    n_boot: int
    seed: int
    difference: tuple[float, ...]
    se: tuple[float, ...]
    ci_low: tuple[float, ...]
    ci_high: tuple[float, ...]
    critical_value: float | None
    unsupported_k: tuple[int, ...]
    dominance_p: float | None
    crossover_p: float | None
    first_loss: tuple[int, int | None]
    ref_by_seed: tuple[tuple[float, ...], ...]
    new_by_seed: tuple[tuple[float, ...], ...]
    ref_truncation: float | None
    new_truncation: float | None
    token_limit: int | None
    notes: tuple[str, ...]

    @property
    def k_max(self) -> int:
        return len(self.difference)

    @property
    def visible_crossover(self) -> bool:
        gain = next((k for k, d in enumerate(self.difference) if d > _ZERO), self.k_max)
        return any(d < -_ZERO for d in self.difference[gain:])

    @property
    def dominance_rejected(self) -> bool:
        return self.dominance_p is not None and self.dominance_p <= self.alpha

    @property
    def crossover_certified(self) -> bool:
        return self.crossover_p is not None and self.crossover_p <= self.alpha

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "k_max": self.k_max,
            "visible_crossover": self.visible_crossover,
            "dominance_rejected": self.dominance_rejected,
            "crossover_certified": self.crossover_certified,
        }


def _multiplier_process(unit_scores: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Studentised bootstrap curves ``[n_boot, k]``: one N(0, 1) multiplier per unit, shared by all ``k``."""
    rng = np.random.default_rng(seed)
    units = unit_scores.shape[0]
    step = max(1, 4_194_304 // units)  # bounds memory; the random stream does not depend on it
    return np.concatenate(
        [
            rng.standard_normal((min(step, n_boot - start), units)) @ unit_scores
            for start in range(0, n_boot, step)
        ]
    )


def _aligned(counts: PromptCounts, order: list[str], k_max: int) -> np.ndarray:
    """Per-prompt curves ``[seeds, prompts, k]`` with prompts in ``order``."""
    position = {x: i for i, x in enumerate(counts.prompt_ids)}
    index = [position[x] for x in order]
    pairs = np.stack([counts.samples[:, index].ravel(), counts.correct[:, index].ravel()], axis=1)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    table = np.array([_curve(n, c, k_max) for n, c in unique.tolist()])
    return table[inverse.reshape(-1)].reshape(len(counts.seeds), len(order), k_max)


def paired_passk_band(
    ref: PromptCounts,
    new: PromptCounts,
    *,
    k_max: int | None = None,
    alpha: float = 0.05,
    n_boot: int = 4000,
    seed: int = 0,
) -> PassKBand:
    """Compare ``new`` with ``ref`` on the same prompts for every ``k = 1..k_max``.

    Prompts are matched by id; different prompt sets, cluster assignments or token limits raise. ``k_max``
    defaults to, and may not exceed, the smallest generation count of any cell. Several checkpoints per arm
    are averaged within each prompt. With clusters the variance is
    ``G/(G-1) * sum_g X_g(k)^2 / m^2``, where ``X_g`` sums the centred prompt differences of cluster ``g``; one
    prompt per cluster gives the paper's estimator. Results do not depend on the input order of the prompts.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if set(ref.prompt_ids) != set(new.prompt_ids):
        extra = sorted(set(ref.prompt_ids) ^ set(new.prompt_ids))
        raise ValueError(f"arms {ref.arm!r} and {new.arm!r} have different prompts, e.g. {extra[:5]}")
    clusters = [None if x.cluster_ids is None else dict(zip(x.prompt_ids, x.cluster_ids)) for x in (ref, new)]
    if clusters[0] != clusters[1]:
        raise ValueError(f"arms {ref.arm!r} and {new.arm!r} assign prompts to different clusters")
    if None not in (ref.token_limit, new.token_limit) and ref.token_limit != new.token_limit:
        raise ValueError(f"token limits differ ({ref.token_limit} vs {new.token_limit}): not one estimand")
    smallest = int(min(ref.samples.min(), new.samples.min()))
    k_max = smallest if k_max is None else k_max
    if not 1 <= k_max <= smallest:
        raise ValueError(f"k_max must be in [1, {smallest}] (the smallest sample count), got {k_max}")
    # Number of bootstrap values allowed at or beyond the statistic, itself included, for p <= alpha.
    rank = int(np.sum(np.arange(1, n_boot + 2) / (n_boot + 1) <= alpha))
    if n_boot < 1 or rank < 1:
        raise ValueError(f"n_boot={n_boot} cannot give a p-value of alpha={alpha}")

    order = sorted(ref.prompt_ids)
    m = len(order)
    ref_curves, new_curves = _aligned(ref, order, k_max), _aligned(new, order, k_max)
    psi = new_curves.mean(axis=0) - ref_curves.mean(axis=0)
    diff = psi.mean(axis=0)
    sums, sizes = psi - diff, np.ones(m, dtype=np.int64)
    if clusters[0] is not None:
        labels = np.array([clusters[0][x] for x in order])
        unit = np.unique(labels, return_inverse=True)[1].reshape(-1)
        grouped = np.zeros((int(unit.max()) + 1, k_max))
        np.add.at(grouped, unit, sums)
        sums, sizes = grouped, np.bincount(unit)
    units = sums.shape[0]
    effective = m**2 / float((sizes**2).sum())
    if effective < 2:
        raise ValueError(
            f"at least two effective independent prompts/clusters are required, got {effective:.2f} from {units}"
        )
    se = np.sqrt(units / (units - 1) * (sums**2).sum(axis=0)) / m

    ok = se > _ZERO
    t = np.divide(diff, se, out=np.zeros(k_max), where=ok)
    low, high = np.full(k_max, -1.0), np.full(k_max, 1.0)
    critical = dominance_p = crossover_p = None
    if ok.any():
        z = _multiplier_process(sums[:, ok] / (m * se[ok]), n_boot, seed)
        largest = np.sort(np.abs(z).max(axis=1))
        critical = float(largest[n_boot - rank])
        low[ok], high[ok] = diff[ok] - critical * se[ok], diff[ok] + critical * se[ok]
        dominance_p = float(1 + np.sum(z.min(axis=1) <= t[ok].min())) / (n_boot + 1)
        # Largest critical value at which some gain and some later loss are both still outside the band.
        gain = np.maximum.accumulate(t)[:-1]
        strength = float(np.minimum(gain, -t[1:]).max(initial=0.0))
        crossover_p = float(1 + np.sum(largest >= strength)) / (n_boot + 1)
    not_gain, loss = np.flatnonzero(low <= 0), np.flatnonzero(high < 0)
    first_loss = (
        int(not_gain[0]) + 1 if not_gain.size else k_max + 1,
        int(loss[0]) + 1 if loss.size else None,
    )

    notes = []
    if effective < MIN_UNITS:
        size = f"{units}" if effective == units else f"{effective:.1f} effective (of {units})"
        notes.append(f"only {size} independent units (< {MIN_UNITS}): the band covers less than 1 - alpha")
        warnings.warn(notes[0], stacklevel=2)
    if len(ref.seeds) > 1 or len(new.seeds) > 1:
        notes.append("checkpoints averaged within prompts: conditional on them, not a claim about new seeds")
    if not ok.all():
        notes.append("some k have zero sample variance: trivial bounds, excluded from every test")
    if ref.truncated is None or new.truncated is None:
        notes.append("truncation not reported: unequal truncation can create or hide a crossover")
    if ref.token_limit is None or new.token_limit is None:
        notes.append("token limit not reported: it is part of the estimand")
    return PassKBand(
        ref=ref.arm,
        new=new.arm,
        estimand=ESTIMAND,
        n_prompts=m,
        n_units=units,
        n_units_effective=effective,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        difference=tuple(diff.tolist()),
        se=tuple(se.tolist()),
        ci_low=tuple(low.tolist()),
        ci_high=tuple(high.tolist()),
        critical_value=critical,
        unsupported_k=tuple((np.flatnonzero(~ok) + 1).tolist()),
        dominance_p=dominance_p,
        crossover_p=crossover_p,
        first_loss=first_loss,
        ref_by_seed=tuple(tuple(row) for row in ref_curves.mean(axis=1).tolist()),
        new_by_seed=tuple(tuple(row) for row in new_curves.mean(axis=1).tolist()),
        ref_truncation=ref.truncation_rate,
        new_truncation=new.truncation_rate,
        token_limit=ref.token_limit if ref.token_limit is not None else new.token_limit,
        notes=tuple(notes),
    )
