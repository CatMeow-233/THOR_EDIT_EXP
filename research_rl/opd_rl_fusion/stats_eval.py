"""Statistical evaluation utilities: Wilson 95% CI, Bootstrap 95% CI (2,000 resamples), and Paired McNemar tests."""

from __future__ import annotations

import math
import random
from typing import Sequence

_Z_95 = 1.959963984540054


def wilson_ci_95(successes: int, total: int, *, z: float = _Z_95) -> dict[str, float | int]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    n = int(total)
    k = int(successes)
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: successes={k}, total={n}")
    if n == 0:
        return {"proportion": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "successes": 0, "total": 0}
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / float(n)) + (z2 / (4.0 * n * n)))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {
        "proportion": round(p, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "successes": k,
        "total": n,
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def bootstrap_ci_95(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, float | int]:
    """Compute deterministic percentile 95% Bootstrap CI over item-level observations."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": 0, "n_resamples": int(n_resamples)}
    point = sum(xs) / float(n)
    if n == 1:
        return {
            "mean": round(point, 6),
            "ci95_low": round(point, 6),
            "ci95_high": round(point, 6),
            "n": 1,
            "n_resamples": int(n_resamples),
        }
    rng = random.Random(int(seed))
    means: list[float] = []
    inv_n = 1.0 / float(n)
    for _ in range(int(n_resamples)):
        s = 0.0
        for _j in range(n):
            s += xs[rng.randrange(n)]
        means.append(s * inv_n)
    means.sort()
    return {
        "mean": round(point, 6),
        "ci95_low": round(_percentile(means, 0.025), 6),
        "ci95_high": round(_percentile(means, 0.975), 6),
        "n": n,
        "n_resamples": int(n_resamples),
    }


def paired_mcnemar_test(
    outcomes_a: Sequence[int | bool],
    outcomes_b: Sequence[int | bool],
) -> dict[str, float | int | bool]:
    """Exact two-sided paired McNemar test on matched binary outcomes `(outcomes_a, outcomes_b)`.

    Counts discordant pairs:
      - `a_only` (b): A correct, B wrong
      - `b_only` (c): A wrong, B correct
    Computes exact two-sided binomial p-value for `n_disc = b + c` (falling back to continuity-corrected
    chi-square normal approximation only when `n_disc > 1000`).
    """
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(f"Paired outcome lengths disagree: {len(outcomes_a)} vs {len(outcomes_b)}")
    n = len(outcomes_a)
    both_ok = 0
    both_fail = 0
    a_only = 0
    b_only = 0
    for a, b in zip(outcomes_a, outcomes_b, strict=True):
        ba, bb = bool(a), bool(b)
        if ba and bb:
            both_ok += 1
        elif (not ba) and (not bb):
            both_fail += 1
        elif ba and (not bb):
            a_only += 1
        else:
            b_only += 1

    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
        chi2 = 0.0
    else:
        chi2 = ((max(0.0, abs(a_only - b_only) - 1.0)) ** 2) / float(n_disc)
        if n_disc <= 1000:
            k_min = min(a_only, b_only)
            # Exact two-sided binomial probability 2 * sum_{i=0}^{k_min} C(n_disc, i) * 0.5^n_disc.
            log_half_n = -n_disc * math.log(2.0)
            tail = 0.0
            for i in range(k_min + 1):
                tail += math.exp(math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half_n)
            p_val = min(1.0, 2.0 * tail)
        else:
            p_val = math.erfc(math.sqrt(chi2 / 2.0))

    return {
        "n_paired": n,
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_correct": both_ok,
        "both_wrong": both_fail,
        "discordant_pairs": n_disc,
        "chi2_cc": round(chi2, 6),
        "p_value": round(p_val, 6),
        "significant_at_005": bool(p_val < 0.05),
    }


def paired_bootstrap_diff_ci_95(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, float | int | bool]:
    """Paired bootstrap 95% CI of mean difference `mean(A - B)` and two-sided empirical p-value."""
    if len(values_a) != len(values_b):
        raise ValueError(f"Paired series lengths disagree: {len(values_a)} vs {len(values_b)}")
    diffs = [float(a) - float(b) for a, b in zip(values_a, values_b, strict=True)]
    n = len(diffs)
    if n == 0:
        return {
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_value_two_sided": 1.0,
            "ci_excludes_zero": False,
            "n": 0,
            "n_resamples": int(n_resamples),
        }
    point = sum(diffs) / float(n)
    rng = random.Random(int(seed))
    boot: list[float] = []
    inv_n = 1.0 / float(n)
    le_zero = 0
    ge_zero = 0
    for _ in range(int(n_resamples)):
        s = 0.0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        m = s * inv_n
        boot.append(m)
        if m <= 0.0:
            le_zero += 1
        if m >= 0.0:
            ge_zero += 1
    boot.sort()
    lo = _percentile(boot, 0.025)
    hi = _percentile(boot, 0.975)
    p_two = min(1.0, 2.0 * min(le_zero, ge_zero) / float(max(n_resamples, 1)))
    return {
        "mean_diff": round(point, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "p_value_two_sided": round(p_two, 6),
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "n": n,
        "n_resamples": int(n_resamples),
    }
