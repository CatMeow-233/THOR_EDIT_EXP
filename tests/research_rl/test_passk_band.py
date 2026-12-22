"""Paired pass@k band against brute force, a published analysis of real counts, and simulation."""

from __future__ import annotations

import base64
import json
import math
import zlib
from fractions import Fraction

import numpy as np
import pytest

from research_rl.evaluation import passk
from research_rl.evaluation.inference import PrimaryFamily, crossed_paired_test
from research_rl.evaluation.passk import PassKBand, PromptCounts, paired_passk_band

# Success counts (base, RL) out of 128 on 1,060 prompts, DeepSeek-R1-Distill-Qwen-1.5B vs DeepScaleR-1.5B at
# 32k tokens, sorted by value; source examples/deepscaler32k of github.com/cafferychen777/passk-inference,
# MIT License, Copyright (c) 2026 passk-inference contributors.
DEEPSCALER_32K = (
    "eNrtzulT6lYYwGHClovIogUtbngRRRFUQPGqaFE2vbigArIKAsqqCQQSkpwk50/vQW3HdrzTL+10ptPf8+XMmTPveWWy/1jYnygQ"
    "pQzHZH9B/k6J4ZgG02F6bAqbl8v+APtglEKulKvkakQj144+UigRtQJXaBRaRKcwKkwKkxItoESDlei5UqWSIZhKrkJHlRrRqpbU"
    "sleYelxtUJuQHVyJq3AcH8NNuBm3aTCNVmPSTGmmx9Rj21ql1qy1a73a/XH/eEAn043rbDqfHtOr9F/0Gv2Cfl3v1qcMGsOEwWKY"
    "NdiMmFFp1BgtxiNjeOLLhGZCN3E0OYssTW5Mhn5aN5lMO6ZjU9iUMJvN91OqKetUYnpiev3nBYvTcmJJzOAzk8j0jAuJz+Kz1lnX"
    "nHzOPrc5V5irz1vmV+Yd85GFxYX9hZrVbl237lqj1uvFm8Xs11GrX2M2u+1yybJkW/Is3dj3lreWL5arK9srlysJh8vhdngcAUfG"
    "0XR0VnWrZ6uV1faacy2wdrWWXcs5z5wXzpQTrF+7Jl0eV9xVc++4I+6cu+Aub+xtxDaoDWpzZtO/Gd6yb0W3mls9T9xT8rQ8tNfv"
    "3fcmvNdewtvzUj6978FX9z37uO3SNrOzu1PxF/2P/vpu+tvet9y3yl5y737/cr94sHOQOsgfsAFzoIr0Dm8PU4cZhDiKHZFH3C/h"
    "YCB4GGwG28FOkDiuHgsnkZNCyBe6CLVCvRAXPg3Hw7dhEClE6AiIgOh19C5ajbajz7GrWDaWP/1+Wj/rf4/Hc3EyTsWZODivnXfP"
    "2Yuji8YFd8leHV4NrsREO0HckDf92/Qtn3xKdpJ0kkkOk+wrPlVKMelsOp9m0vCOumMyCxkiw2QL2Wq2h4CskOvkyBydv84X8i95"
    "Jg8Kd4VGoVMgC8MCKJaKzSJRHBbZIryv3tfv2yWqJJSJ8qA8LLNloSw+gAdQaVZalW5lUGEqXEWsSBWpSla71UGVroIqqPVqVG1Q"
    "o2vDGlfjH7lH/lF6op/4J1gn67ARbzCNYYNriA3YrDX5ptTqtZgW14Jt0JY6gw7TYTscAjqwA58fnp+eu8/cy+CFeQEvAiISFNEn"
    "aIInREIiIEmTDMmSHMmTgBRHuv2u0BW7Uhe+6WV6zR77ClIcJVAiIlGQgn2qz/fFvtSHIwMwEAbiQBrAEZqmWZqjeRrQAi0i0geQ"
    "ERDpFWTgkBuCoTAUh9I7+IYFrPQB/IjjOcCJiMTB3/BdvscLPPwMYAEPRom/kz6APyYAQRBEQXoHf0R8S/oU/DugRQU07C347/r8"
    "8v/+iX4FXxeouw=="
)
# k: (difference, standard error) from expected.json of the same directory (the paper author's own code).
PUBLISHED = {
    1: (0.07595813679245284, 0.004103778183680334),
    2: (0.05236835629921262, 0.003958598146210025),
    10: (0.010554006889041647, 0.003661842077579254),
    22: (-8.7042800015886e-05, 0.004007844686544126),
    61: (-0.012393483111493872, 0.004836309383431604),
    128: (-0.01981132075471698, 0.0063021453965514665),
}


def counts(correct, n=16, arm="a", ids=None, clusters=None, seeds=None, **kwargs) -> PromptCounts:
    c = np.atleast_2d(np.asarray(correct))
    samples = np.broadcast_to(np.asarray(n), c.shape)
    ids = tuple(f"p{i:05d}" for i in range(c.shape[1])) if ids is None else tuple(ids)
    seeds = tuple(range(c.shape[0])) if seeds is None else seeds
    clusters = None if clusters is None else tuple(f"g{g:05d}" for g in clusters)
    return PromptCounts(arm, seeds, ids, samples, c, clusters, **kwargs)


def band(ref, new, n=16, clusters=None, **kwargs) -> PassKBand:
    return paired_passk_band(
        counts(ref, n, "ref", clusters=clusters), counts(new, n, "new", clusters=clusters), **kwargs
    )


def brute(n: int, c: int, k: int) -> Fraction:
    return 1 - Fraction(math.comb(n - c, k), math.comb(n, k))


# ---------------------------------------------------------------------------------- estimates
@pytest.mark.parametrize("clustered", [False, True])
def test_difference_and_standard_error_match_exact_fractions(clustered):
    rng = np.random.default_rng(1)
    m, k_max = 12, 4
    n = rng.integers(4, 9, size=(2, m))  # unequal sample counts
    c = np.array([[rng.integers(0, x + 1) for x in row] for row in n])
    groups = [i // 3 for i in range(m)] if clustered else list(range(m))
    ref, new = (counts(c[a], n[a], str(a), clusters=groups if clustered else None) for a in (0, 1))
    r = paired_passk_band(ref, new, k_max=k_max, n_boot=200)
    for k in range(1, k_max + 1):
        psi = [brute(int(n[1, i]), int(c[1, i]), k) - brute(int(n[0, i]), int(c[0, i]), k) for i in range(m)]
        mean = sum(psi) / m
        g = len(set(groups))
        sums = [sum(p - mean for p, h in zip(psi, groups) if h == u) for u in sorted(set(groups))]
        var = Fraction(g, g - 1) * sum(x * x for x in sums) / m**2
        assert r.difference[k - 1] == pytest.approx(float(mean), abs=1e-14)
        assert r.se[k - 1] == pytest.approx(math.sqrt(var), rel=1e-12)
    assert (r.n_prompts, r.n_units, r.k_max) == (m, len(set(groups)), k_max)


def test_replays_the_published_deepscaler_analysis():
    pairs = np.frombuffer(zlib.decompress(base64.b64decode(DEEPSCALER_32K)), dtype=np.uint8).reshape(-1, 2)
    assert pairs.shape == (1060, 2)
    r = band(pairs[:, 0].astype(int), pairs[:, 1].astype(int), n=128, n_boot=20_000)
    for k, (diff, se) in PUBLISHED.items():
        assert r.difference[k - 1] == pytest.approx(diff, abs=1e-12)
        assert r.se[k - 1] == pytest.approx(se, rel=1e-10)
    # arXiv 2609.22547v3, Appendix C.3 and Table 9 (B = 4000, another random stream).
    assert r.critical_value == pytest.approx(2.546, abs=0.03)
    assert r.dominance_p == pytest.approx(0.0027, abs=0.0015)
    assert r.first_loss[0] == 11 and r.first_loss[1] in (60, 61, 62)
    assert r.crossover_certified and r.dominance_rejected and r.visible_crossover
    for k, low, high in ((1, 0.0655, 0.0864), (16, -0.0060, 0.0136), (128, -0.0359, -0.0037)):
        assert (r.ci_low[k - 1], r.ci_high[k - 1]) == pytest.approx((low, high), abs=4e-4)


# ---------------------------------------------------------------------------------- bootstrap process
def correlation_error(unit_scores) -> float:
    z = passk._multiplier_process(unit_scores, 20_000, 3)
    reference = unit_scores.T @ unit_scores
    return float(np.abs(np.corrcoef(z.T) - reference).max())


def random_scores(m=60, k_max=8):
    c = np.random.default_rng(5).integers(0, 17, size=(2, m))
    psi = np.array(
        [[float(brute(16, int(b), k) - brute(16, int(a), k)) for k in range(1, 9)] for a, b in c.T]
    )
    centred = psi[:, :k_max] - psi[:, :k_max].mean(axis=0)
    return c, centred / np.sqrt((centred**2).sum(axis=0))


def test_multipliers_are_shared_across_k(monkeypatch):
    _, scores = random_scores()
    assert correlation_error(scores) < 0.03

    def independent_per_k(unit_scores, n_boot, seed):  # planted violation
        g = np.random.default_rng(seed).standard_normal((n_boot, *unit_scores.shape))
        return np.einsum("buk,uk->bk", g, unit_scores)

    monkeypatch.setattr(passk, "_multiplier_process", independent_per_k)
    assert correlation_error(scores) > 0.5


def test_memory_chunks_do_not_change_the_stream():
    scores = np.random.default_rng(0).standard_normal((5000, 2))
    whole = np.random.default_rng(9).standard_normal((2000, 5000)) @ scores  # two chunks inside
    assert np.allclose(passk._multiplier_process(scores, 2000, 9), whole, rtol=0, atol=1e-9)


def test_critical_value_and_dominance_p_match_a_gaussian_reference():
    c, scores = random_scores()
    r = band(c[0], c[1], k_max=8, n_boot=40_000)
    # Same law, other route: factor the empirical correlation and draw the K-dimensional normal directly.
    value, vector = np.linalg.eigh(scores.T @ scores)
    draws = np.random.default_rng(77).standard_normal((200_000, 8)) * np.sqrt(np.clip(value, 0, None))
    z = draws @ vector.T * math.sqrt(59 / 60)  # Var of the multiplier process is (m - 1) / m
    assert r.critical_value == pytest.approx(np.quantile(np.abs(z).max(axis=1), 0.95), abs=0.04)
    t = np.array(r.difference) / np.array(r.se)
    assert r.dominance_p == pytest.approx(np.mean(z.min(axis=1) <= t.min()), abs=0.015)


# ---------------------------------------------------------------------------------- simulation
K = 16


def population(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """200 equally likely (p_ref, p_new) atoms, so that the true curve D(k) is an exact finite sum."""
    p = np.random.default_rng(0).beta(0.5, 1.0, size=200)
    if kind == "null":
        return p, p
    q = np.clip(1.4 * p, 0, 0.98)
    q[::8] = 0.0  # a locked minority: early gain, later loss
    return p, q


def simulate(kind: str, sizes: list[int], reps: int, use_clusters: bool = True):
    """Joint coverage, coverage of pointwise bars, dominance rate, 'any pointwise z < -1.645' rate."""
    p, q = population(kind)
    budgets = np.arange(1, K + 1)[:, None]
    truth = ((1 - p) ** budgets - (1 - q) ** budgets).mean(axis=1)
    rng = np.random.default_rng(11)
    group = np.repeat(np.arange(len(sizes)), sizes)
    out = np.zeros((reps, 4))
    for rep in range(reps):
        atom = rng.integers(0, 200, size=len(sizes))[group]
        clusters = group if use_clusters else None
        r = band(rng.binomial(K, p[atom]), rng.binomial(K, q[atom]), clusters=clusters, n_boot=499, seed=rep)
        diff, se = np.array(r.difference), np.array(r.se)
        out[rep] = (
            np.all((np.array(r.ci_low) <= truth) & (truth <= np.array(r.ci_high))),
            np.all(np.abs(diff - truth) <= 1.959964 * se),
            r.dominance_rejected,
            np.any(diff < -1.644854 * se),
        )
    return out.mean(axis=0)


def test_size_and_joint_coverage_where_pointwise_bars_fail():
    joint, pointwise, size, naive = simulate("null", [1] * 400, 400)
    assert 0.91 <= joint <= 0.97 and pointwise < 0.91
    assert 0.025 <= size <= 0.08 and naive > 0.09
    joint, pointwise, power, _ = simulate("crossover", [1] * 400, 400)
    assert 0.91 <= joint <= 0.97 and pointwise < 0.91
    assert power > 0.5


def test_ignoring_clusters_destroys_coverage():
    assert simulate("crossover", [4] * 100, 250)[0] >= 0.88
    assert simulate("crossover", [4] * 100, 250, use_clusters=False)[0] < 0.80


UNEVEN = [40] * 5 + [1] * 195


def test_uneven_clusters_undercover_and_are_warned_about():
    rng = np.random.default_rng(12)
    c = rng.integers(0, 17, size=(2, 400))
    equal = band(c[0], c[1], clusters=np.repeat(np.arange(200), 2))  # null case
    assert (equal.n_units, equal.n_units_effective) == (200, 200.0)
    assert not any("independent units" in x for x in equal.notes)
    with pytest.warns(UserWarning, match=r"only 19\.0 effective \(of 200\) independent units"):
        uneven = band(c[0, :395], c[1, :395], clusters=np.repeat(np.arange(200), UNEVEN))
    assert uneven.n_units == 200 and uneven.n_units_effective == pytest.approx(395**2 / 8195, rel=1e-12)
    assert any("effective" in x for x in uneven.notes)
    # Why the warning exists: a nominal 95% band, far below even 19 independent prompts.
    assert simulate("crossover", UNEVEN, 200)[0] < 0.75 < simulate("crossover", [1] * 19, 200)[0]


# ---------------------------------------------------------------------------------- invariances
def curves(r: PassKBand) -> np.ndarray:
    return np.array([r.difference, r.se, r.ci_low, r.ci_high])


def test_duplicated_prompts_add_no_information_when_clustered():
    c, _ = random_scores()
    base = band(c[0], c[1])
    clusters = np.repeat(np.arange(60), 4)
    copied = band(np.repeat(c[0], 4), np.repeat(c[1], 4), clusters=clusters)
    assert np.allclose(curves(copied), curves(base), atol=1e-12)
    assert (copied.n_prompts, copied.n_units, copied.n_units_effective) == (240, 60, 60.0)
    assert any("only 60 independent units" in x for x in copied.notes)  # clusters count, not the 240 prompts
    ignored = band(np.repeat(c[0], 4), np.repeat(c[1], 4))
    assert np.allclose(np.array(base.se) / np.array(ignored.se), 2.0, rtol=0.01)


def test_swapping_arms_mirrors_the_band_and_input_order_is_irrelevant():
    c, _ = random_scores()
    r, swapped = band(c[0], c[1]), band(c[1], c[0])
    assert np.allclose(swapped.difference, -np.array(r.difference), atol=1e-14)
    assert np.allclose(swapped.ci_low, -np.array(r.ci_high), atol=1e-14)
    perm = np.random.default_rng(2).permutation(60)
    ids = [f"p{i:05d}" for i in perm]
    ref, new = (counts(c[a], arm=name) for a, name in enumerate(("ref", "new")))
    ref_moved, new_moved = (counts(c[a][perm], arm=name, ids=ids) for a, name in enumerate(("ref", "new")))
    # Matched by id, whichever arm is stored in another order; even the bootstrap draws agree.
    assert paired_passk_band(ref, new_moved) == r == paired_passk_band(ref_moved, new)
    by_position = band(c[0], c[1][perm])
    assert not np.allclose(by_position.se, r.se, rtol=1e-3)
    # Cluster labels travel with the prompt ids too. The counts are constant within a cluster, so labels
    # attached by position would break up the clusters and shrink the standard error.
    groups = np.repeat(np.arange(15), 4)
    c = c[:, groups]
    ref, new = (counts(c[a], arm=name, clusters=groups) for a, name in enumerate(("ref", "new")))
    r = paired_passk_band(ref, new)
    ref_moved, new_moved = (
        counts(c[a][perm], arm=name, ids=ids, clusters=groups[perm]) for a, name in enumerate(("ref", "new"))
    )
    assert paired_passk_band(ref_moved, new_moved) == r == paired_passk_band(ref_moved, new)
    assert np.allclose(np.array(r.se) / np.array(band(c[0], c[1]).se), 2.0, rtol=0.05)


# ---------------------------------------------------------------------------------- decisions
def test_levels_of_evidence_are_separate():
    n = 16
    # 40 prompts improve from 2/16 to 12/16, 20 prompts are lost (6/16 -> 0/16), 340 never change.
    cross = band([2] * 40 + [6] * 20 + [16] * 340, [12] * 40 + [0] * 20 + [16] * 340, n)
    assert cross.visible_crossover and cross.dominance_rejected and cross.crossover_certified
    low, high = cross.first_loss
    first = next(k for k, d in enumerate(cross.difference, 1) if d < 0)
    assert high is not None and 1 < low <= first <= high <= n
    # Worse everywhere: dominance is rejected, but there is no gain to cross from.
    worse = band([8] * 100 + [4] * 300, [2] * 100 + [4] * 300, n)
    assert worse.dominance_rejected and worse.first_loss == (1, 1)
    assert worse.dominance_p == pytest.approx(1 / 4001, rel=1e-12)  # beyond every draw, yet never zero
    assert not worse.visible_crossover and not worse.crossover_certified and worse.crossover_p == 1.0
    # Better everywhere.
    better = band([2] * 100 + [4] * 300, [8] * 100 + [4] * 300, n, k_max=12)
    assert not better.dominance_rejected and better.first_loss == (13, None)
    # The same shape as the first case from 2 + 1 prompts is visible, and supports nothing.
    noise = band([2] * 2 + [6] + [16] * 397, [12] * 2 + [0] + [16] * 397, n)
    assert noise.visible_crossover
    assert not noise.dominance_rejected and not noise.crossover_certified
    # A loss followed by a gain is not the claimed crossover.
    reverse = band([12] * 40 + [0] * 20 + [16] * 340, [2] * 40 + [6] * 20 + [16] * 340, n)
    assert not reverse.visible_crossover and not reverse.crossover_certified


def test_rounding_residue_is_not_a_visible_crossover():
    residue = 0
    for rep in range(20):
        c = np.random.default_rng(rep).integers(0, 17, size=(3, 200))
        r = band(c, c[[2, 0, 1]], n_boot=99)  # the same checkpoints in another order: D(k) = 0 exactly
        residue += min(r.difference) < 0 < max(r.difference)
        assert not r.visible_crossover
    assert residue > 10  # the raw signs do cross


def test_p_values_and_band_give_one_decision():
    rng = np.random.default_rng(4)
    p, q = population("crossover")
    seen = {(name, x): 0 for name in ("dominance", "crossover") for x in (False, True)}
    for rep in range(60):
        atom = rng.integers(0, 200, size=250)
        c = rng.binomial(K, p[atom]), rng.binomial(K, q[atom])
        for alpha in (0.01, 0.05, 0.3):
            r = band(*c, n_boot=299, alpha=alpha, seed=rep)
            low, high = np.array(r.ci_low), np.array(r.ci_high)
            certified = any(low[j] > 0 and high[i] < 0 for j in range(K) for i in range(j + 1, K))
            assert r.crossover_certified == certified
            # A two-sided loss at level alpha is always a one-sided dominance rejection at level alpha.
            assert r.dominance_rejected or not np.any(high < 0)
            seen["dominance", r.dominance_rejected] += 1
            seen["crossover", certified] += 1
    assert min(seen.values()) > 10  # both outcomes were exercised


def test_holm_across_model_pairs_uses_the_p_values():
    cross = band([2] * 40 + [6] * 20 + [16] * 340, [12] * 40 + [0] * 20 + [16] * 340)
    noise = band([2] * 2 + [6] + [16] * 397, [12] * 2 + [0] + [16] * 397)
    decisions = PrimaryFamily(("x", "y")).decide({"x": cross.crossover_p, "y": noise.crossover_p})
    assert decisions["x"].reject and not decisions["y"].reject


def test_zero_variance_budgets_certify_nothing():
    # From k = 9 on every prompt is solved with certainty by both arms: difference and variance are 0.
    r = band([8, 12] * 150, [12, 8] * 100 + [12, 12] * 50, 16)
    assert r.unsupported_k == tuple(range(9, 17))
    assert r.ci_low[8:] == (-1.0,) * 8 and r.ci_high[8:] == (1.0,) * 8
    assert any("zero sample variance" in x for x in r.notes)
    # They enter no test: dropping them changes neither the critical value nor any p-value.
    cut = band([8, 12] * 150, [12, 8] * 100 + [12, 12] * 50, 16, k_max=8)
    assert min(cut.difference) > 0 and cut.unsupported_k == ()
    assert (cut.critical_value, cut.dominance_p) == pytest.approx((r.critical_value, r.dominance_p), rel=1e-9)
    # A constant loss on every prompt has no variance at any k: huge difference, still no claim.
    constant = band([12] * 300, [2] * 300, 16, k_max=4)
    assert constant.unsupported_k == (1, 2, 3, 4)
    assert constant.difference[0] == pytest.approx(-0.625)
    assert constant.dominance_p is None and constant.crossover_p is None and constant.critical_value is None
    assert not constant.dominance_rejected and constant.first_loss == (1, None)
    json.dumps(constant.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------------- checkpoints
def test_seeds_are_averaged_within_prompts_and_never_added_as_prompts():
    rng = np.random.default_rng(8)
    ref, new = rng.integers(0, 17, size=300), rng.integers(0, 17, size=(3, 300))
    one = band(ref, new[0])
    assert curves(band(ref, np.stack([new[0]] * 3))) == pytest.approx(curves(one), abs=1e-14)
    r = band(ref, new)
    assert r.n_units == 300 and any("not a claim about new seeds" in x for x in r.notes)
    for s in range(3):
        assert r.new_by_seed[s] == pytest.approx(band(ref, new[s]).new_by_seed[0], abs=1e-14)
    assert r.difference == pytest.approx(
        np.mean(r.new_by_seed, axis=0) - np.array(r.ref_by_seed[0]), abs=1e-14
    )


def test_outcomes_at_feeds_the_crossed_test_at_one_k():
    rng = np.random.default_rng(3)
    c = rng.integers(0, 9, size=(2, 4, 30))
    a, b = (counts(c[x], 8, str(x), clusters=[i // 2 for i in range(30)]) for x in (0, 1))
    scores = a.outcomes_at(3).scores
    assert scores[2, 7] == pytest.approx(float(brute(8, int(c[0, 2, 7]), 3)), abs=1e-14)
    result = crossed_paired_test(b.outcomes_at(3), a.outcomes_at(3))
    r = paired_passk_band(a, b, n_boot=200)
    # Same item-level variance as the independently tested inference module.
    assert result.n_clusters == r.n_units == 15
    assert result.item_level.estimate == pytest.approx(r.difference[2], abs=1e-14)
    assert result.item_level.se == pytest.approx(r.se[2], rel=1e-12)


# ---------------------------------------------------------------------------------- reporting and errors
def test_estimand_units_and_truncation_are_reported():
    ones = np.ones(200, dtype=int)
    c = np.arange(200) % 17
    ref = counts(c, arm="ref", truncated=[4 * ones], token_limit=512)
    new = counts(c[::-1], arm="new", truncated=[ones], token_limit=512)
    r = paired_passk_band(ref, new)
    assert (r.ref_truncation, r.new_truncation, r.token_limit) == (0.25, 0.0625, 512)
    assert r.estimand == "prompt population, fixed checkpoints, fixed token limit"
    assert r.notes == ()  # null case: 200 units, one checkpoint each, everything reported
    assert json.loads(json.dumps(r.to_dict(), allow_nan=False))["n_units"] == 200
    with pytest.warns(UserWarning, match="only 199 independent units"):
        small = band(c[:199], c[:199][::-1])
    assert any("199" in x for x in small.notes)
    # One silent arm is enough for the note, whichever arm it is.
    for pair in ((counts(c, arm="ref"), new), (ref, counts(c, arm="new"))):
        notes = paired_passk_band(*pair).notes
        assert any("truncation not reported" in x for x in notes)
        assert any("token limit not reported" in x for x in notes)
    # Pooled over generations (4 of 20), not the mean of the per-prompt rates (0.5).
    assert counts([0, 0], n=[4, 16], truncated=[[4, 0]]).truncation_rate == 0.2


def test_invalid_input_raises():
    ok = counts([1, 2, 3])
    paired_passk_band(ok, ok)  # null case
    for bad, message in (
        (counts([1, 2, 3], ids=("p00000", "p00001", "x")), "different prompts"),
        (counts([1, 2, 3], clusters=[0, 0, 1]), "different clusters"),
    ):
        with pytest.raises(ValueError, match=message):
            paired_passk_band(ok, bad)
    with pytest.raises(ValueError, match="token limits differ"):
        paired_passk_band(counts([1, 2], token_limit=8), counts([1, 2], token_limit=16))
    with pytest.raises(ValueError, match=r"k_max must be in \[1, 5\]"):
        paired_passk_band(ok, counts([1, 2, 3], n=[16, 5, 16]), k_max=6)
    with pytest.raises(ValueError, match="cannot give a p-value"):
        band([1, 2], [2, 3], alpha=0.05, n_boot=18)
    band([1, 2], [2, 5], alpha=0.05, n_boot=19)  # null case: 1/20 is reachable
    with pytest.raises(ValueError, match="at least two effective"):
        band([1, 2], [2, 3], clusters=[0, 0])
    with pytest.raises(ValueError, match=r"got 1\.10 from 2"):  # 19 + 1 prompts: one cluster decides all
        band([1, 2] * 10, [2, 3] * 10, clusters=[0] * 19 + [1])
    with pytest.raises(ValueError, match="alpha"):
        band([1, 2], [2, 3], alpha=0.0)
    masked = np.ma.MaskedArray([[0, 16]], mask=[[False, True]])
    with pytest.raises(ValueError, match="correct: masked arrays"):
        PromptCounts("a", (0,), ("x", "y"), np.full((1, 2), 16), masked)
    with pytest.raises(ValueError, match="samples: masked arrays"):
        PromptCounts("a", (0,), ("x", "y"), masked, np.zeros((1, 2), dtype=int))
    PromptCounts("a", (0,), ("x", "y"), np.full((1, 2), 16), masked.data)  # null case
    for kwargs, message in (
        ({"correct": [1.0, 2.0]}, "integer array"),
        ({"correct": [True, False]}, "integer array"),
        ({"correct": [1, 17]}, "0 <= c <= n"),
        ({"correct": [0, 0], "n": 0}, "at least one sample"),
        ({"correct": [1, 2], "ids": ("a", "a")}, "duplicate"),
        ({"correct": [1, 2], "truncated": [[0, 17]]}, "truncated must lie"),
        ({"correct": [1, 2], "token_limit": 0}, "token_limit"),
        ({"correct": [1, 2], "truncated": masked}, "truncated: masked arrays"),
        ({"correct": [1, 2], "truncated": [masked[0]]}, "truncated: masked arrays"),
    ):
        with pytest.raises(ValueError, match=message):
            counts(**kwargs)
