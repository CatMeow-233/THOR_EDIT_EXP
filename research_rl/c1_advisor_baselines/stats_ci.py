"""Statistical confidence intervals and paired hypothesis testing for N=400 C1 evaluation.

Implements:
  - Exact 95% Wilson score interval for binomial proportions.
  - Seeded 95% percentile Bootstrap CI (default 2,000 resamples).
  - Paired difference Bootstrap 95% CI (default 2,000 resamples).
  - Paired two-sided exact McNemar test p-value (+ continuity-corrected chi-square statistic).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import binomtest

Z_95 = 1.959963984540054


def wilson_ci(successes: int, total: int, *, z: float = Z_95) -> tuple[float, float]:
    """Compute exact two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not (0 <= successes <= total):
        raise ValueError(f"successes ({successes}) must be in [0, {total}]")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    lo = 0.0 if successes == 0 else max(0.0, center - margin)
    hi = 1.0 if successes == total else min(1.0, center + margin)
    return (lo, hi)


def bootstrap_ci(
    values: Sequence[float | int | bool],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute seeded percentile bootstrap confidence interval for the mean of 1D observations."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a nonempty 1D sequence")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    rng = np.random.default_rng(seed)
    n = arr.size
    # Vectorized chunked sampling to stay fast and low-memory
    indices = rng.integers(0, n, size=(n_resamples, n))
    means = arr[indices].mean(axis=1)
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (low, high)


def paired_diff_bootstrap_ci(
    outcomes_a: Sequence[float | int | bool],
    outcomes_b: Sequence[float | int | bool],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Compute paired mean difference (A - B) and its 95% paired Bootstrap CI."""
    a = np.asarray(outcomes_a, dtype=np.float64)
    b = np.asarray(outcomes_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size or a.size == 0:
        raise ValueError("outcomes_a and outcomes_b must be nonempty 1D sequences of equal length")
    diff = a - b
    mean_diff = float(diff.mean())
    ci = bootstrap_ci(diff, n_resamples=n_resamples, alpha=alpha, seed=seed)
    return mean_diff, ci


def mcnemar_test(
    outcomes_a: Sequence[int | bool],
    outcomes_b: Sequence[int | bool],
) -> dict[str, float | int | bool]:
    """Compute exact two-sided McNemar test on paired binary outcomes (1=correct/event, 0=incorrect/none).

    n10: A == 1 and B == 0 (A succeeds where B fails)
    n01: A == 0 and B == 1 (B succeeds where A fails)
    Exact two-sided p-value is BinomTest(k=min(n10, n01), n=n10+n01, p=0.5).
    """
    a = np.asarray(outcomes_a, dtype=np.int64)
    b = np.asarray(outcomes_b, dtype=np.int64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size or a.size == 0:
        raise ValueError("McNemar test requires nonempty equal-length binary sequences")
    if not (np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()):
        raise ValueError("McNemar inputs must be binary (0 or 1)")

    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n00 = int(np.sum((a == 0) & (b == 0)))
    discordant = n10 + n01
    if discordant == 0:
        exact_p = 1.0
        chi2_cc = 0.0
    else:
        exact_p = float(binomtest(min(n10, n01), discordant, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = float((max(0.0, abs(n10 - n01) - 1.0) ** 2) / discordant)

    return {
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "discordant": discordant,
        "chi2_cc": chi2_cc,
        "exact_p": exact_p,
        "significant_p05": bool(exact_p < 0.05),
        "significant_p01": bool(exact_p < 0.01),
    }


def summarize_binary_metric(
    per_seed_outcomes: Sequence[Sequence[int | bool]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Summarize a binary metric across seeds with mean/std, Wilson 95% CI, and Bootstrap 95% CI."""
    if not per_seed_outcomes:
        raise ValueError("per_seed_outcomes must be nonempty")
    seed_rates: list[float] = []
    pooled: list[int] = []
    for row in per_seed_outcomes:
        arr = [int(bool(x)) for x in row]
        if not arr:
            raise ValueError("each seed outcome sequence must be nonempty")
        seed_rates.append(float(sum(arr) / len(arr)))
        pooled.extend(arr)
    successes = int(sum(pooled))
    total = int(len(pooled))
    mean_val = float(np.mean(seed_rates))
    std_val = float(np.std(seed_rates, ddof=1)) if len(seed_rates) > 1 else 0.0
    w_lo, w_hi = wilson_ci(successes, total)
    b_lo, b_hi = bootstrap_ci(pooled, n_resamples=n_resamples, seed=seed)
    return {
        "mean": mean_val,
        "std": std_val,
        "per_seed": seed_rates,
        "pooled_count": successes,
        "pooled_total": total,
        "wilson_95_ci": [w_lo, w_hi],
        "bootstrap_95_ci": [b_lo, b_hi],
        "n_bootstrap_resamples": n_resamples,
    }


def paired_comparison_summary(
    name_a: str,
    outcomes_a: Sequence[int | bool],
    name_b: str,
    outcomes_b: Sequence[int | bool],
    *,
    higher_is_better: bool = True,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Full paired comparison (diff, 95% Bootstrap CI, exact McNemar p-value, honest winner)."""
    a = [int(bool(x)) for x in outcomes_a]
    b = [int(bool(x)) for x in outcomes_b]
    diff, (ci_lo, ci_hi) = paired_diff_bootstrap_ci(a, b, n_resamples=n_resamples, seed=seed)
    mcn = mcnemar_test(a, b)
    if abs(diff) < 1e-12:
        winner = "tie"
    elif higher_is_better:
        winner = name_a if diff > 0 else name_b
    else:
        winner = name_a if diff < 0 else name_b
    return {
        "method_a": name_a,
        "method_b": name_b,
        "rate_a": float(sum(a) / len(a)),
        "rate_b": float(sum(b) / len(b)),
        "diff_a_minus_b": diff,
        "diff_bootstrap_95_ci": [ci_lo, ci_hi],
        "n_pairs": len(a),
        "n_bootstrap_resamples": n_resamples,
        "mcnemar": mcn,
        "mcnemar_exact_p": mcn["exact_p"],
        "significant_p05": mcn["significant_p05"],
        "higher_is_better": higher_is_better,
        "winner": winner,
    }


__all__ = [
    "Z_95",
    "bootstrap_ci",
    "mcnemar_test",
    "paired_comparison_summary",
    "paired_diff_bootstrap_ci",
    "summarize_binary_metric",
    "wilson_ci",
]
