"""Crossed inference, Holm and TOST against brute force, simulation, scipy and published values."""

from __future__ import annotations

import itertools
import json
import math
from typing import Any

import numpy as np
import pytest

from research_rl.evaluation import inference as inf
from research_rl.evaluation.inference import (
    ItemOutcomes,
    PrimaryFamily,
    crossed_mean_ci,
    crossed_paired_test,
    holm_adjust,
    paired_seed_test,
    pilot_sd_upper_bound,
    student_t_cdf,
    student_t_ppf,
    tost,
    tost_paired,
    tost_power,
    tost_required_runs,
    tost_welch,
)

PAPER_SD = math.sqrt(6.34e-5)  # arXiv 2610.23700v1, Section 6


def make(scores, arm="a", clusters=None, seeds=None, truncated=None) -> ItemOutcomes:
    x = np.asarray(scores, dtype=float)
    return ItemOutcomes(
        arm=arm,
        seeds=tuple(range(x.shape[0])) if seeds is None else seeds,
        item_ids=tuple(f"i{k}" for k in range(x.shape[1])),
        scores=x,
        cluster_ids=None if clusters is None else tuple(f"c{c}" for c in clusters),
        truncated=truncated,
    )


def diff_test(d, clusters=None, **kwargs) -> Any:
    """Test the difference matrix ``d`` itself (second arm all zero)."""
    d = np.asarray(d, dtype=float)
    return crossed_paired_test(make(d, "a", clusters), make(np.zeros_like(d), "b", clusters), **kwargs)


def mcnemar_exact(a, b) -> float:
    """Independent reference: exact two-sided McNemar on pooled binary cells."""
    n10, n01 = int(np.sum(a > b)), int(np.sum(a < b))
    n = n10 + n01
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(n10, n01) + 1))
    return min(1.0, 2 * tail / 2**n)


# ------------------------------------------------------------------------------------ distributions
@pytest.mark.parametrize(
    ("q", "df", "value"),
    [  # 30-digit mpmath root of the incomplete beta function
        (0.975, 1, 12.706204736174705),
        (0.975, 2, 4.302652729749464),
        (0.95, 4, 2.131846786326650),
        (0.995, 10, 3.169272672616951),
        (0.975, 399, 1.965927295920882),
    ],
)
def test_t_quantiles_match_high_precision_values(q, df, value):
    assert student_t_ppf(q, df) == pytest.approx(value, rel=1e-12)
    assert student_t_ppf(1 - q, df) == pytest.approx(-value, rel=1e-12)
    assert student_t_cdf(value, df) == pytest.approx(q, abs=1e-12)


@pytest.mark.parametrize("t", [-30.0, -2.0, -0.1, 0.0, 0.7, 5.0])
def test_t_cdf_matches_closed_forms(t):
    assert student_t_cdf(t, 1) == pytest.approx(0.5 + math.atan(t) / math.pi, abs=1e-14)
    assert student_t_cdf(t, 2) == pytest.approx(0.5 + t / (2 * math.sqrt(2 + t * t)), abs=1e-14)


def test_distributions_match_scipy():
    stats = pytest.importorskip("scipy.stats")
    for df in (0.7, 1.21, 2, 3.7, 57, 399, 12345):
        for t in (1e-6, 0.3, 2.5, 30.0):
            assert student_t_cdf(-t, df) == pytest.approx(stats.t.cdf(-t, df), rel=1e-9)
        for q in (1e-6, 0.05, 0.6, 0.999):
            assert student_t_ppf(q, df) == pytest.approx(stats.t.ppf(q, df), rel=1e-9)
    for df in (1, 4, 8, 30, 500):
        for conf in (0.5, 0.8, 0.95):
            expected = math.sqrt(df / stats.chi2.ppf(1 - conf, df))
            assert pilot_sd_upper_bound(1.0, df, confidence=conf) == pytest.approx(expected, rel=1e-9)


def test_invalid_distribution_arguments_raise():
    for bad in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="q must"):
            student_t_ppf(bad, 3)
    with pytest.raises(ValueError, match="df"):
        student_t_cdf(1.0, 0)


# ------------------------------------------------------------------------------------ container
def records(clusters=True, truncated=True):
    out = []
    for s, i in itertools.product((7, 3), range(4)):
        rec = {"arm": "grpo", "seed": s, "item_id": f"q{i}", "score": s * 0.1 + i / 3}
        if clusters:
            rec["cluster_id"] = f"t{i // 2}"
        if truncated:
            rec["truncated"] = i == s
        out.append(rec)
    return out


@pytest.mark.parametrize(("clusters", "truncated"), itertools.product((True, False), repeat=2))
def test_jsonl_round_trip_is_exact(tmp_path, clusters, truncated):
    recs = records(clusters, truncated)
    path = tmp_path / "o.jsonl"
    ItemOutcomes.from_records(recs).save_jsonl(path)
    back = ItemOutcomes.load_jsonl(path)
    assert back.arm == "grpo" and back.seeds == (3, 7) and back.item_ids == ("q0", "q1", "q2", "q3")
    assert back.cluster_ids == (("t0", "t0", "t1", "t1") if clusters else None)
    for rec in recs:
        s, i = back.seeds.index(rec["seed"]), back.item_ids.index(rec["item_id"])
        assert back.scores[s, i] == rec["score"]
        if truncated:
            assert back.truncated is not None and back.truncated[s, i] == rec["truncated"]
    assert (back.truncated is None) == (not truncated)
    assert len(path.read_text().splitlines()) == 8


def _set(k, **kw):
    def change(recs):
        recs[k].update(kw)

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.append(dict(r[0])), "duplicate cell"),
        (lambda r: r.pop(5), "missing"),
        (_set(2, arm="other"), "several arms"),
        (_set(2, cluster_id="zzz"), "two cluster_ids"),
        (_set(2, score="1.0"), "score must be a number"),
        (_set(2, score=float("nan")), "finite"),
        (_set(2, seed=True), "seed must be"),
        (_set(2, item_id=2), "item_id must be"),
        (_set(2, truncated=1), "truncated must be"),
        (_set(2, cluster_id=1), "cluster_id must be"),
        (_set(2, extra=1), "unknown"),
        (lambda r: r[2].pop("score"), "missing"),
        (lambda r: r[2].pop("truncated"), "every cell or for none"),
        (lambda r: [x.pop("cluster_id") for x in r if x["item_id"] == "q0"], "every cell or for none"),
        (lambda r: r.clear(), "no records"),
    ],
)
def test_container_rejects_planted_defects(change, message):
    recs = records()
    ItemOutcomes.from_records(recs)  # null case: the unmodified records are accepted
    change(recs)
    with pytest.raises(ValueError, match=message):
        ItemOutcomes.from_records(recs)


def test_container_is_read_only_and_checks_shapes():
    src = np.zeros((2, 3))
    o = make(src)
    src[0, 0] = 5
    assert o.scores[0, 0] == 0
    with pytest.raises(ValueError, match="read-only"):
        o.scores[0, 0] = 1
    with pytest.raises(ValueError, match="shape"):
        ItemOutcomes("a", (0,), ("x",), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="duplicate"):
        ItemOutcomes("a", (0, 0), ("x",), np.zeros((2, 1)))


def test_container_rejects_masked_and_non_numeric_arrays():
    x = np.array([[0.0, 5.0]])

    def build(scores: Any, truncated: Any = None) -> ItemOutcomes:
        return ItemOutcomes("a", (0,), ("x", "y"), scores, truncated=truncated)

    for null in (x, x.astype(int), x > 0, x.tolist()):
        assert build(null).scores.dtype == np.float64
    assert build(x, x > 0).truncated is not None
    with pytest.raises(ValueError, match="masked"):  # the mask would vanish and 5.0 would become a score
        build(np.ma.masked_equal(x, 5.0))
    with pytest.raises(ValueError, match="masked"):
        build(x, np.ma.masked_array(x > 0, mask=x > 0))
    for bad in ([["0.0", "5.0"]], [[None, 5.0]], x.astype(complex)):
        with pytest.raises(ValueError, match="numeric"):
            build(bad)


# ------------------------------------------------------------------------------------ crossed test
def brute_force_components(d, clusters):
    """Loop-only card formulas; V2 is the literal jackknife: drop one cluster at a time and recompute the mean."""
    s_n, i_n = len(d), len(d[0])
    names = sorted(set(clusters))
    c_n, n = len(names), s_n * i_n
    m = sum(map(sum, d)) / n
    r = [sum(row) / i_n - m for row in d]
    q = [sum(d[s][i] for s in range(s_n)) / s_n - m for i in range(i_n)]
    v1 = i_n * sum(x * x for x in r) / ((s_n - 1) * n)
    v2 = v12 = 0.0
    for c in names:
        members = [i for i in range(i_n) if clusters[i] == c]
        kept = [d[s][i] for s in range(s_n) for i in range(i_n) if i not in members]
        v2 += (sum(kept) / len(kept) - m) ** 2
        for s in range(s_n):
            v12 += sum(d[s][i] - m - r[s] - q[i] for i in members) ** 2
    v2 *= (c_n - 1) / c_n
    v12 *= s_n * c_n / ((s_n - 1) * (c_n - 1)) / n**2
    return m, v1, v2, v12


def test_components_match_brute_force_and_rows_are_consistent():
    rng = np.random.default_rng(0)
    # The effective cluster counts are 9 and 81 / (16 + 1 + 4 + 4) = 3.24; there are 4 seeds.
    for clusters, df in ((list(range(9)), 3), ([0, 0, 0, 0, 1, 2, 2, 3, 3], 2.24)):
        for _ in range(20):
            d = rng.normal(size=(4, 9)) + rng.normal(size=(4, 1)) * rng.choice([0, 1])
            res = diff_test(d, clusters)
            m, v1, v2, v12 = brute_force_components(d.tolist(), clusters)
            assert (res.v_seed, res.v_item, res.v_interaction) == pytest.approx((v1, v2, v12), rel=1e-10)
            assert res.v_union == pytest.approx(v1 + v2 - v12, abs=1e-14)
            assert res.crossed.estimate == pytest.approx(m)
            assert res.crossed.se**2 == pytest.approx(max(v1, v2, v12, v1 + v2 - v12))
            assert res.crossed.df == pytest.approx(df)
            assert res.item_level.df == pytest.approx(8 if df == 3 else 2.24)
            for row in res.rows:
                inside = row.ci_low <= 0 <= row.ci_high
                assert inside == (row.p_value >= 0.05)


def test_marginal_rows_match_scipy_t_tests():
    stats = pytest.importorskip("scipy.stats")
    d = np.random.default_rng(1).normal(0.3, 1, size=(5, 12))
    res = diff_test(d)
    assert res.seed_level.p_value == pytest.approx(stats.ttest_1samp(d.mean(1), 0).pvalue, rel=1e-9)
    assert res.item_level.p_value == pytest.approx(stats.ttest_1samp(d.mean(0), 0).pvalue, rel=1e-9)
    ci = stats.ttest_1samp(d.mean(0), 0).confidence_interval(0.95)
    assert (res.item_level.ci_low, res.item_level.ci_high) == pytest.approx(tuple(ci))


def test_union_variance_is_unbiased_under_crossed_random_effects():
    rng = np.random.default_rng(2)
    s, i, sd_s, sd_i, sd_e = 3, 8, 0.7, 1.1, 0.9
    draws = [
        diff_test(rng.normal(0, sd_s, (s, 1)) + rng.normal(0, sd_i, (1, i)) + rng.normal(0, sd_e, (s, i)))
        for _ in range(4000)
    ]
    vu = np.array([r.v_union for r in draws])
    truth = sd_s**2 / s + sd_i**2 / i + sd_e**2 / (s * i)
    assert abs(vu.mean() - truth) < 4 * vu.std() / math.sqrt(len(vu))
    means = np.array([r.crossed.estimate for r in draws])
    assert means.var() == pytest.approx(truth, rel=0.1)


def test_duplicated_seeds_add_no_item_information():
    """Three copies of one checkpoint: pooled McNemar gains 'evidence', the crossed SE does not change."""
    a = np.array([[1] * 8 + [0] * 1 + [1] * 11])
    b = np.array([[0] * 8 + [1] * 1 + [1] * 11])
    single = crossed_paired_test(make(a), make(b, "b"))
    triple = crossed_paired_test(make(np.repeat(a, 3, 0)), make(np.repeat(b, 3, 0), "b"))
    assert triple.crossed.se == pytest.approx(single.item_level.se, rel=1e-12)
    assert mcnemar_exact(a, b) == pytest.approx(0.0390625)
    assert mcnemar_exact(np.repeat(a, 3, 0), np.repeat(b, 3, 0)) < 1e-4
    assert triple.seed_level.status == "degenerate" and triple.seed_level.p_value is None


def test_interaction_only_matrix_keeps_a_positive_se():
    u, v = np.array([-1.0, 0.0, 1.0]), np.array([1.0, -1.0, 2.0, -2.0])
    res = diff_test(np.outer(u, v))
    assert res.v_seed == pytest.approx(0, abs=1e-30) and res.v_item == pytest.approx(0, abs=1e-30)
    assert res.v_union < 0  # the usual two-way variance is negative, and eq. (2) alone would give se = 0
    assert res.crossed.se == pytest.approx(math.sqrt(res.v_interaction)) and res.crossed.se > 0


def test_pure_seed_shift_with_unequal_clusters_has_no_interaction():
    clusters = np.array([0] * 6 + [1] * 2 + [2])
    d = np.array([[0.4], [-0.1], [0.9]]) * np.ones((3, 9))
    assert diff_test(d, clusters).v_interaction == pytest.approx(0, abs=1e-28)
    # The rejected variant (double-centring cluster sums) does leak the seed shift on this input.
    u = np.stack([[(row - d.mean())[clusters == c].sum() for c in range(3)] for row in d])
    w = u - u.mean(0) - u.mean(1, keepdims=True) + u.mean()
    assert (w**2).sum() > 0.1


def test_clustering_widens_the_interval_for_duplicated_items():
    d = np.random.default_rng(3).normal(size=(3, 10))
    dup, clusters = np.repeat(d, 5, axis=1), np.repeat(np.arange(10), 5)
    base, naive, clustered = diff_test(d), diff_test(dup), diff_test(dup, clusters)
    assert clustered.item_level.se == pytest.approx(base.item_level.se)
    assert clustered.crossed.se == pytest.approx(base.crossed.se)
    assert naive.item_level.se < 0.5 * base.item_level.se
    assert (clustered.n_items, clustered.n_clusters) == (50, 10)


def _logistic_null(rng, seeds=3, items=400, seed_sd=0.2, item_sd=0.5, effect=0.0):
    item = rng.normal(0, item_sd, (1, items))
    arms = []
    for shift in (effect, 0.0):
        p = 1 / (1 + np.exp(-(item + shift + rng.normal(0, seed_sd, (seeds, 1)))))
        arms.append((rng.random((seeds, items)) < p).astype(float))
    return arms


def test_false_positive_rate_crossed_versus_pooled_mcnemar():
    """True difference 0 with seed noise: pooling seeds x items rejects ~50%, the crossed test at most ~5%."""
    rng = np.random.default_rng(20250625)
    reps = 1000
    pooled = crossed = satterthwaite = seed = 0
    for _ in range(reps):
        a, b = _logistic_null(rng)
        pooled += mcnemar_exact(a, b) < 0.05
        res: Any = crossed_paired_test(make(a), make(b, "b"))
        crossed += res.crossed.p_value < 0.05
        seed += res.seed_level.p_value < 0.05
        approx: Any = crossed_paired_test(make(a), make(b, "b"), df_method="satterthwaite").crossed
        satterthwaite += approx.p_value < 0.05
    assert pooled / reps > 0.35
    assert crossed / reps <= 0.06
    assert 0.03 <= seed / reps <= 0.08
    assert satterthwaite / reps <= 0.11  # labelled approximate for this reason
    assert crossed <= satterthwaite


def test_fewer_clusters_than_seeds_limit_the_degrees_of_freedom():
    rng = np.random.default_rng(23)
    res = diff_test(rng.normal(size=(6, 9)), np.arange(9) // 3)
    assert (res.crossed.df, res.seed_level.df, res.item_level.df) == (2, 5, 2)
    assert res.crossed.ci_high - res.crossed.estimate == pytest.approx(4.302652729749464 * res.crossed.se)
    rejected = wrong_df = 0
    for _ in range(1500):  # item noise dominates: 10 seeds carry the evidence of 4 items
        row: Any = diff_test(rng.normal(size=(1, 4)) + rng.normal(0, 0.1, (10, 4))).crossed
        rejected += row.p_value < 0.05
        wrong_df += abs(row.estimate) > 2.262157162798205 * row.se  # t quantile with seeds - 1 = 9 df
    assert 0.03 <= rejected / 1500 <= 0.07
    assert wrong_df / 1500 > 0.09


def _cluster_level_null(rng, sizes, seeds):
    """Binary arms whose difference has a symmetric template-level effect: the true mean difference is 0."""
    cluster = np.repeat(np.arange(len(sizes)), sizes)
    effect = rng.normal(0, 0.8, len(sizes))[cluster]
    arms = []
    for sign, name in ((0.5, "a"), (-0.5, "b")):
        p = 1 / (1 + np.exp(-(sign * effect + rng.normal(0, 0.1, (seeds, 1)))))
        arms.append(make((rng.random((seeds, len(cluster))) < p).astype(float), name, cluster))
    return arms


@pytest.mark.parametrize(
    ("sizes", "plain_critical_value"),  # t quantile with clusters - 1 df
    [
        ([10] * 10, 2.262157162798205),
        ([40, 30, 20, 10, 10, 5, 5, 5], 2.364624251592784),
        ([64, 32, 16, 8, 4, 2, 1], 2.446911851144979),
        ([100] + [5] * 20, 2.085963447265864),
    ],
)
def test_size_with_equal_and_dominant_clusters(sizes, plain_critical_value):
    """One large template must not manufacture significance; the plain cluster formula is the planted fault."""
    rng = np.random.default_rng(24)
    reps, c, n = 1000, len(sizes), sum(sizes)
    crossed = item = plain = 0
    for _ in range(reps):
        a, b = _cluster_level_null(rng, sizes, seeds=10)
        res: Any = crossed_paired_test(a, b)
        crossed += res.crossed.p_value < 0.05
        item += res.item_level.p_value < 0.05
        column = (a.scores - b.scores).mean(axis=0)
        parts = np.split(column - column.mean(), np.cumsum(sizes)[:-1])
        se = math.sqrt(c / (c - 1) * sum(part.sum() ** 2 for part in parts)) / n
        plain += abs(column.mean()) > plain_critical_value * se
    assert crossed / reps <= 0.08 and item / reps <= 0.08
    if len(set(sizes)) == 1:
        assert item == plain and item / reps >= 0.03
    else:
        assert plain / reps > (0.13 if sizes[0] >= 0.5 * n else 0.09)


def test_one_overwhelming_cluster_gives_no_test():
    a, b = _cluster_level_null(np.random.default_rng(25), [80] + [1] * 20, seeds=10)
    res = crossed_paired_test(a, b)
    assert res.n_clusters == 21 and res.n_clusters_effective == pytest.approx(100**2 / (80**2 + 20))
    for row in (res.crossed, res.item_level):
        assert row.status == "not_estimable" and row.p_value is None and row.ci_low is None
        assert "effective" in row.note
    assert res.seed_level.status == "ok" and res.v_item is not None
    single = crossed_mean_ci(make(np.ones((3, 100)), clusters=[0] * 80 + list(range(1, 21))))
    assert single.item_level.ci_low is None  # no Clopper-Pearson interval from 1.6 clusters either
    # Null cases: 65% in one cluster is still tested (with a visible note), equal pairs of clusters too.
    a, b = _cluster_level_null(np.random.default_rng(25), [65] + [5] * 7, seeds=10)
    res = crossed_paired_test(a, b)
    assert res.item_level.status == res.crossed.status == "ok" and "unequal" in res.item_level.note
    two = diff_test(np.random.default_rng(26).normal(size=(3, 6)), [0, 0, 0, 1, 1, 1])
    assert two.n_clusters_effective == 2 and two.crossed.status == "ok" and two.crossed.df == 1


def test_documented_over_rejection_in_the_papers_own_construction():
    """arXiv 2506.20749v2, Section 2.5: neither df method holds 5% here; the docstring says so."""
    rng = np.random.default_rng(27)
    n, reps = 20, 2000
    hits = {"min": 0, "satterthwaite": 0}
    for _ in range(reps):
        u, v = rng.normal(size=(n, 1)), rng.normal(size=(1, n))
        d = (u + v) / math.sqrt(n) + 0.65 * u * v
        for method in hits:
            row: Any = diff_test(d, df_method=method).crossed
            hits[method] += row.p_value < 0.05
    assert 0.06 < hits["min"] / reps < 0.115
    assert hits["min"] <= hits["satterthwaite"] < 0.13 * reps


def test_crossed_test_has_power_when_the_effect_is_real():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(200):
        a, b = _logistic_null(rng, seeds=6, effect=1.0)
        row: Any = crossed_paired_test(make(a), make(b, "b")).crossed
        hits += row.p_value < 0.05
    assert hits / 200 > 0.9


def test_multiplicative_null_keeps_size_where_the_usual_variance_is_negative():
    rng = np.random.default_rng(6)
    res = [diff_test(np.outer(rng.normal(size=3), rng.normal(size=400))) for _ in range(1500)]
    assert 0.2 < np.mean([r.v_union < 0 for r in res]) < 0.5
    assert np.mean([r.crossed.p_value < 0.05 for r in res]) <= 0.06


def test_satterthwaite_df_formula_and_fallbacks():
    d = np.random.default_rng(8).normal(size=(4, 7)) + np.arange(7) + np.arange(4)[:, None]
    r = diff_test(d, df_method="satterthwaite")
    _, v1, v2, v12 = brute_force_components(d.tolist(), list(range(7)))
    vu = v1 + v2 - v12
    assert vu > max(v1, v2, v12)
    assert r.crossed.df == pytest.approx(vu**2 / (v1**2 / 3 + v2**2 / 6 + v12**2 / 18))
    assert "approximate" in r.crossed.note
    clusters = [0, 0, 0, 1, 1, 2, 2]  # effective count 49 / (9 + 4 + 4)
    r = diff_test(d, clusters, df_method="satterthwaite")
    _, v1, v2, v12 = brute_force_components(d.tolist(), clusters)
    vu, k = v1 + v2 - v12, 49 / 17 - 1
    assert vu > max(v1, v2, v12)
    assert r.crossed.df == pytest.approx(vu**2 / (v1**2 / 3 + v2**2 / k + v12**2 / (3 * k)))
    pure = np.outer([1, -1, 1, -1], [1, 1, 1, -1, -1, -0.5, -0.5])
    assert diff_test(pure, clusters, df_method="satterthwaite").crossed.df == pytest.approx(3 * k)
    u, v = np.array([-1.0, 0.0, 1.0]), np.array([1.0, -1.0, 2.0, -2.0])
    assert diff_test(np.outer(u, v), df_method="satterthwaite").crossed.df == 6  # V12 attains the maximum
    # A shift along one dimension plus a small pure interaction: V1 (or V2) is the largest component.
    noise = 0.01 * np.outer([1, -1, 1, -1], [1, -1, 1, -1, 1, -1, 0])
    seed_shift = diff_test(np.arange(4)[:, None] + noise, df_method="satterthwaite")
    assert max(seed_shift.v_item, seed_shift.v_union) < seed_shift.v_seed and seed_shift.crossed.df == 3
    item_shift = diff_test(np.arange(7)[None, :] + noise, df_method="satterthwaite")
    assert max(item_shift.v_seed, item_shift.v_union) < item_shift.v_item and item_shift.crossed.df == 6


@pytest.mark.parametrize(
    ("alpha", "t2", "t4"),  # 1 - alpha/2 quantiles with 2 and 4 df
    [
        (0.01, 9.924843200918287, 4.604094871349992),
        (0.05, 4.302652729749464, 2.7764451051977987),
        (0.1, 2.9199855803537251, 2.1318467863266499),
    ],
)
def test_row_intervals_use_the_requested_alpha(alpha, t2, t4):
    d = np.random.default_rng(28).normal(0.4, 1, size=(3, 5))
    for res in (diff_test(d, alpha=alpha), crossed_mean_ci(make(d), alpha=alpha, bounds=None)):
        rows: Any = res.rows
        for row, t in zip(rows, (t2, t2, t4)):
            assert row.alpha == alpha
            assert row.ci_high - row.estimate == pytest.approx(t * row.se, rel=1e-10)
            assert row.estimate - row.ci_low == pytest.approx(t * row.se, rel=1e-10)
    seed: Any = paired_seed_test(d[:, 0], d[:, 1], alpha=alpha)
    assert seed.ci_high - seed.estimate == pytest.approx(t2 * seed.se, rel=1e-10)


def test_single_seed_gives_no_method_level_p_value():
    d = np.random.default_rng(9).normal(1, 1, size=(1, 30))
    res = diff_test(d)
    assert res.crossed.status == res.seed_level.status == "not_estimable"
    assert res.crossed.p_value is None and res.crossed.ci_low is None
    assert res.item_level.status == "ok" and res.item_level.p_value < 0.01
    assert res.item_level.scope == inf.SCOPE_ITEM
    one_cluster = diff_test(np.random.default_rng(9).normal(1, 1, size=(3, 5)), [0] * 5)
    assert one_cluster.crossed.status == one_cluster.item_level.status == "not_estimable"
    assert one_cluster.seed_level.status == "ok"


def test_constant_difference_is_degenerate_even_with_rounding_noise():
    """0.3 - 0.1 leaves rounding residue; without a tolerance it would become an absurdly small p."""
    a = np.array([[0.1 * k + 0.2 for k in range(7)]] * 3)
    b = np.array([[0.1 * k for k in range(7)]] * 3)
    assert np.ptp(a - b) > 0
    res = crossed_paired_test(make(a), make(b, "b"))
    for row in res.rows:
        assert row.status == "degenerate" and row.p_value is None and row.ci_low is None
    # The tolerance must look at both arms: here only the second one has a non-zero scale.
    zero, flat = np.zeros((3, 7)), np.full((3, 7), 0.1)
    assert np.mean(flat) != 0.1
    for arms in ((zero, flat), (flat, zero)):
        res = crossed_paired_test(make(arms[0]), make(arms[1], "b"))
        assert {row.status for row in res.rows} == {"degenerate"}
    a[0, 0] += 1e-6  # null case: a real, tiny variation is not swallowed
    assert crossed_paired_test(make(a), make(b, "b")).crossed.status == "ok"


def test_arms_are_matched_by_id_not_by_position():
    rng = np.random.default_rng(10)
    a, b = make(rng.normal(size=(3, 6)), clusters=[0, 0, 1, 1, 2, 2]), rng.normal(size=(3, 6))
    ordered = crossed_paired_test(a, make(b, "b", [0, 0, 1, 1, 2, 2]))
    sp, ip = [2, 0, 1], [5, 3, 1, 0, 4, 2]
    shuffled = ItemOutcomes(
        "b",
        tuple(sp),
        tuple(f"i{k}" for k in ip),
        b[np.ix_(sp, ip)],
        tuple(f"c{k // 2}" for k in ip),
    )
    assert crossed_paired_test(a, shuffled) == ordered


def test_misaligned_arms_raise():
    x = np.random.default_rng(11).normal(size=(2, 4))
    a = make(x, clusters=[0, 0, 1, 1])
    with pytest.raises(ValueError, match="different seeds"):
        crossed_paired_test(a, make(x, "b", [0, 0, 1, 1], seeds=(0, 5)))
    with pytest.raises(ValueError, match="different item_ids"):
        crossed_paired_test(a, make(x[:, :3], "b", [0, 0, 1]))
    with pytest.raises(ValueError, match="different clusters"):
        crossed_paired_test(a, make(x, "b", [0, 1, 1, 1]))
    with pytest.raises(ValueError, match="different clusters"):
        crossed_paired_test(a, make(x, "b"))
    with pytest.raises(ValueError, match="alpha"):
        crossed_paired_test(a, a, alpha=5)
    with pytest.raises(ValueError, match="df_method"):
        crossed_paired_test(a, a, df_method="z")  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------ single arm
def test_single_arm_interval_equals_the_shifted_paired_interval_and_is_clipped():
    x = (np.random.default_rng(12).random((3, 40)) < 0.93).astype(float)
    free: Any
    clipped: Any
    free, clipped, paired = crossed_mean_ci(make(x), bounds=None), crossed_mean_ci(make(x)), diff_test(x)
    for f, c, p in zip(free.rows, clipped.rows, paired.rows):
        assert f.p_value is None and (f.ci_low, f.ci_high) == (p.ci_low, p.ci_high)
        assert (c.ci_low, c.ci_high) == (max(0, f.ci_low), min(1, f.ci_high))
    assert free.crossed.ci_high > 1  # the clip did something
    with pytest.raises(ValueError, match="bounds"):
        crossed_mean_ci(make(x * 2))


def test_single_arm_coverage_beats_pooled_wald():
    rng = np.random.default_rng(13)
    truth = np.mean(1 / (1 + np.exp(-rng.normal(0, math.hypot(0.2, 0.5), 400_000))))
    crossed = pooled = 0.0
    for _ in range(600):
        x = _logistic_null(rng)[0]
        row: Any = crossed_mean_ci(make(x)).crossed
        crossed += row.ci_low <= truth <= row.ci_high
        pooled += abs(x.mean() - truth) <= 1.96 * math.sqrt(x.mean() * (1 - x.mean()) / x.size)
    assert crossed / 600 >= 0.94
    assert pooled / 600 < 0.85


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("bounds", [(0.0, 1.0), (0.0, 100.0), (-1.0, 3.0)])
@pytest.mark.parametrize("top", [False, True])
def test_ceiling_arm_gets_clopper_pearson_per_cluster(top, bounds, alpha):
    lo, hi = bounds
    x = np.full((3, 20), hi if top else lo)
    kw: dict[str, Any] = {"alpha": alpha, "bounds": bounds}
    res = crossed_mean_ci(make(x, clusters=[k // 2 for k in range(20)]), **kw)
    row: Any = res.item_level
    assert res.crossed.status == res.seed_level.status == "degenerate" and res.crossed.ci_low is None
    # Defining equation: at the finite limit, 10 out of 10 clusters at the bound has probability alpha/2.
    p = (row.ci_low - lo if top else hi - row.ci_high) / (hi - lo)
    assert p**10 == pytest.approx(alpha / 2)
    assert (row.ci_high == hi) if top else (row.ci_low == lo)
    assert "Clopper-Pearson" in row.note
    row = crossed_mean_ci(make(x, clusters=[0] * 10 + list(range(1, 11))), **kw).item_level
    p = (row.ci_low - lo if top else hi - row.ci_high) / (hi - lo)
    assert p ** (400 / 110) == pytest.approx(alpha / 2)  # the effective count, not 11
    assert crossed_mean_ci(make(np.full((3, 20), (lo + hi) / 2)), **kw).item_level.ci_low is None
    assert crossed_mean_ci(make(x[:, :1]), **kw).item_level.ci_low is None


# ------------------------------------------------------------------------------------ Holm
def holm_by_closed_testing(p):
    """Reference: Holm is the closed testing procedure with Bonferroni local tests."""
    n = len(p)
    out = [0.0] * n
    for size in range(1, n + 1):
        for subset in itertools.combinations(range(n), size):
            local = min(1.0, size * min(p[k] for k in subset))
            for k in subset:
                out[k] = max(out[k], local)
    return out


def test_holm_matches_closed_testing():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    rng = np.random.default_rng(14)
    for _ in range(50):
        p = (rng.random(5) ** 2).round(2).tolist()
        assert holm_adjust(p) == pytest.approx(holm_by_closed_testing(p))
    assert holm_adjust([]) == []


def test_holm_counts_undefined_tests_and_rejects_bad_input():
    assert holm_adjust([0.02, None, 0.01]) == [0.04, None, 0.03]
    for bad in (-0.1, 1.1, float("nan"), "0.1"):
        with pytest.raises(ValueError, match="p-values"):
            holm_adjust([bad])  # type: ignore[list-item]


def test_primary_family_controls_fwer_and_enforces_the_declaration():
    family = PrimaryFamily(("a", "b", "c", "d"))
    p = np.random.default_rng(15).random((4000, 4))
    fwer = np.mean([any(d.reject for d in family.decide(dict(zip("abcd", row))).values()) for row in p])
    assert fwer <= 0.06 and np.mean((p < 0.05).any(axis=1)) > 0.15
    out = family.decide({"d": 0.001, "a": None, "b": 0.03, "c": 0.9})
    assert out["d"].reject and out["d"].p_holm == pytest.approx(0.004)
    assert not out["a"].reject and out["a"].p_holm is None and not out["b"].reject
    for wrong in ({"a": 0.1, "b": 0.1, "c": 0.1}, dict.fromkeys("abcde", 0.1)):
        with pytest.raises(ValueError, match="declared family"):
            family.decide(wrong)
    with pytest.raises(ValueError, match="p-values"):  # decisions cannot be adjusted a second time
        family.decide(out)  # type: ignore[arg-type]
    for names in ((), ("a", "a"), "ab"):
        with pytest.raises(ValueError, match="contrasts"):
            PrimaryFamily(names)  # type: ignore[arg-type]
    assert json.loads(json.dumps(family.to_dict()))["contrasts"] == list("abcd")


# ------------------------------------------------------------------------------------ TOST
def test_tost_reproduces_the_published_case_study():
    """arXiv 2610.23700v1, Table 1 and Section 6 (macro-5 AUROC, two runs per method)."""
    pc, sgld = [0.7003, 0.7155], [0.6998, 0.7047]
    r = tost_welch(pc, sgld, margin=0.01)
    assert r.row.estimate == pytest.approx(0.0056, abs=1e-4)
    assert r.row.se == pytest.approx(0.0080, abs=5e-5)
    assert r.row.df == pytest.approx(1.21, abs=0.01)
    assert r.p_value == pytest.approx(0.334, abs=1e-3)
    assert (r.ci_low, r.ci_high) == pytest.approx((-0.032, 0.043), abs=1e-3)
    assert r.verdict == "inconclusive" and not r.equivalent
    assert tost_paired(pc, sgld, margin=0.01).p_value == pytest.approx(0.28, abs=5e-3)


def test_seed_level_test_on_committed_c1_differences():
    """Per-seed differences 0 / 0.055 / 0.035: p = 0.20 (the pooled analysis had printed 4e-7)."""
    row = paired_seed_test([0.0, 0.055, 0.035], [0, 0, 0])
    assert row.p_value == pytest.approx(0.2029, abs=1e-4) and row.scope == inf.SCOPE_SEED


def test_tost_matches_scipy_one_sided_tests():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(16)
    for _ in range(20):
        a, b = rng.normal(0.01, 0.02, 6), rng.normal(0, 0.05, 9)
        kw = {"equal_var": False}
        expected = max(
            stats.ttest_ind(a + 0.03, b, alternative="greater", **kw).pvalue,
            stats.ttest_ind(a - 0.03, b, alternative="less", **kw).pvalue,
        )
        assert tost_welch(a, b, margin=0.03).p_value == pytest.approx(expected, rel=1e-8)
        d = a - b[:6]
        expected = max(
            stats.ttest_1samp(d, -0.03, alternative="greater").pvalue,
            stats.ttest_1samp(d, 0.03, alternative="less").pvalue,
        )
        assert tost_paired(a, b[:6], margin=0.03).p_value == pytest.approx(expected, rel=1e-8)


def test_verdicts_follow_the_two_intervals():
    rng = np.random.default_rng(17)
    seen = set()
    for _ in range(3000):
        shift, sd = rng.choice([0, 0.01, 0.03]), rng.choice([0.002, 0.02])
        alpha = float(rng.choice([0.01, 0.05, 0.1]))
        r: Any = tost_paired(rng.normal(shift, sd, 6), np.zeros(6), margin=0.02, alpha=alpha)
        inside = r.ci_low > -0.02 and r.ci_high < 0.02
        excludes_zero = r.row.ci_low > 0 or r.row.ci_high < 0
        assert r.equivalent == inside
        expected = {
            (True, True): "different_within_margin",
            (True, False): "equivalent",
            (False, True): "different",
            (False, False): "inconclusive",
        }[inside, excludes_zero]
        assert r.verdict == expected
        seen.add((alpha, r.verdict))
    assert len(seen) == 12


@pytest.mark.parametrize(
    ("alpha", "one_sided"), [(0.01, 4.540702858568132), (0.1, 1.637744353696209), (0.2, 0.9784723123633042)]
)
def test_tost_uses_the_requested_alpha(alpha, one_sided):
    """Four runs (3 df): the 1 - 2 alpha interval is est +/- t_{1-alpha} se; a margin just outside certifies."""
    a = np.array([0.52, 0.49, 0.55, 0.50])
    b = np.array([0.50, 0.50, 0.50, 0.50])
    se = float((a - b).std(ddof=1)) / 2
    edge = float((a - b).mean()) + one_sided * se
    r: Any = tost_paired(a, b, margin=edge * 1.0001, alpha=alpha)
    assert r.equivalent and r.ci_high == pytest.approx(edge) and r.alpha == alpha
    assert not tost_paired(a, b, margin=edge * 0.9999, alpha=alpha).equivalent
    assert not tost_welch(a, [*b[:2], 0, 0.01], margin=0.001, alpha=alpha).equivalent


def test_tost_rejects_an_alpha_without_an_interval():
    tost(paired_seed_test([0.1, 0.2, 0.4], [0, 0, 0], alpha=0.49), 0.1)
    with pytest.raises(ValueError, match="alpha"):  # the 1 - 2 alpha interval is empty
        tost(paired_seed_test([0.1, 0.2, 0.4], [0, 0, 0], alpha=0.5), 0.1)
    with pytest.raises(ValueError, match="alpha"):
        tost_power(5, sd=0.1, margin=0.1, alpha=0.5)


def test_tost_size_at_the_margin_and_the_nonsignificance_fallacy():
    """At |difference| = margin TOST certifies <= 5%; reading p > 0.05 as equality 'certifies' most runs."""
    d = np.random.default_rng(18).normal(0.01, 0.0136, size=(3000, 8))
    results: list[Any] = [tost_paired(x, np.zeros(8), margin=0.01) for x in d]
    assert np.mean([r.equivalent for r in results]) <= 0.06
    assert np.mean([r.row.p_value > 0.05 for r in results]) > 0.4


def test_tost_on_crossed_row_is_stricter_than_seed_level():
    rng = np.random.default_rng(19)
    item = rng.normal(0, 0.6, (1, 30))
    res = diff_test(item - item.mean() + rng.normal(0, 0.05, (6, 30)))
    seed, crossed = tost(res.seed_level, 0.05), tost(res.crossed, 0.05)
    assert seed.verdict == "equivalent"  # on this test set the item noise is a constant
    assert crossed.verdict == "inconclusive"  # for new items it is not
    assert crossed.p_value == pytest.approx(
        student_t_cdf((abs(res.crossed.estimate) - 0.05) / res.crossed.se, res.crossed.df)
    )
    assert crossed.row.scope == inf.SCOPE_CROSSED


def test_tost_degenerate_and_invalid_inputs():
    r = tost_paired([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], margin=0.01)
    assert r.verdict == "degenerate" and r.p_value is None and not r.equivalent
    assert tost_welch([0.5, 0.5], [0.5, 0.5], margin=0.01).verdict == "degenerate"
    with pytest.raises(ValueError, match="at least two runs"):
        tost_paired([0.5], [0.4], margin=0.01)
    with pytest.raises(ValueError, match="equal run counts"):
        tost_paired([0.5, 0.4], [0.4, 0.3, 0.2], margin=0.01)
    with pytest.raises(ValueError, match="margin"):
        tost_paired([0.5, 0.4], [0.4, 0.2], margin=0)
    with pytest.raises(ValueError, match="estimable"):
        tost(diff_test(np.eye(4)[:1]).crossed, 0.1)
    with pytest.raises(ValueError, match="estimable"):
        tost(crossed_mean_ci(make(np.eye(4))).crossed, 0.1)


# ------------------------------------------------------------------------------------ power
def test_exact_power_matches_published_values():
    kw: dict[str, Any] = {"sd": PAPER_SD, "margin": 0.01, "design": "independent"}
    p2 = tost_power(2, **kw)
    assert p2.exact == pytest.approx(0.054, abs=5e-4) and p2.heuristic == 0
    assert tost_power(2, difference=0.0056, **kw).exact == pytest.approx(0.044, abs=5e-4)
    assert tost_power(12, **kw).heuristic == pytest.approx(0.812, abs=1e-3)
    assert tost_power(12, difference=0.0056, **kw).heuristic == pytest.approx(0.36, abs=5e-3)
    p3 = tost_power(3, sd=0.02, margin=0.01, design="independent")
    assert p3.heuristic == 0 and p3.exact == pytest.approx(0.0012, abs=5e-5)
    assert "even if the methods are identical" in p3.statement


@pytest.mark.parametrize("design", ["paired", "independent"])
@pytest.mark.parametrize(("n", "diff"), [(3, 0.0), (6, 0.004), (12, -0.006), (8, 0.01)])
def test_exact_power_matches_simulation_of_the_test_itself(design, n, diff):
    rng = np.random.default_rng(20)
    reps, sd, margin = 40_000, 0.0136 if design == "paired" else 0.0096, 0.01
    if design == "paired":
        d = rng.normal(diff, sd, (reps, n))
        est, se, df = d.mean(1), d.std(1, ddof=1) / math.sqrt(n), n - 1
    else:  # pooled two-sample test
        a, b = rng.normal(diff, sd, (reps, n)), rng.normal(0, sd, (reps, n))
        est, df = a.mean(1) - b.mean(1), 2 * (n - 1)
        se = np.sqrt((a.var(1, ddof=1) + b.var(1, ddof=1)) / n)
    rate = np.mean(np.abs(est) + student_t_ppf(0.95, df) * se < margin)
    exact = tost_power(n, sd=sd, margin=margin, difference=diff, design=design).exact
    assert exact == pytest.approx(rate, abs=4 * math.sqrt(0.25 / reps))
    if abs(diff) == margin:
        assert exact <= 0.05


@pytest.mark.parametrize(("alpha", "q"), [(0.01, 2.9979515668685282), (0.1, 1.4149239276505086)])
def test_power_uses_the_requested_alpha(alpha, q):
    """Eight seed-matched runs, 7 df; ``q`` is the hard-coded 1 - alpha quantile."""
    rng = np.random.default_rng(29)
    n, reps, diff, margin = 8, 40_000, 0.2, 1.1
    d = rng.normal(diff, 1.0, (reps, n))
    rate = np.mean(np.abs(d.mean(1)) + q * d.std(1, ddof=1) / math.sqrt(n) < margin)
    power = tost_power(n, sd=1.0, margin=margin, difference=diff, alpha=alpha)
    assert power.exact == pytest.approx(rate, abs=0.01)
    t, root = rng.standard_t(7, reps), math.sqrt(n)
    shifted = np.mean(t < (margin - diff) * root - q) + np.mean(t < (margin + diff) * root - q) - 1
    assert power.heuristic == pytest.approx(shifted, abs=0.015) and 0.02 < shifted < 0.95
    plan = tost_required_runs(sd=1.0, margin=margin, difference=diff, alpha=alpha)
    assert plan.at_recommended.alpha == alpha
    # The planned count really reaches the target when the test is run at this alpha.
    m = plan.n_recommended
    d = rng.normal(diff, 1.0, (4000, m))
    results = [tost_paired(x, np.zeros(m), margin=margin, alpha=alpha).equivalent for x in d]
    assert np.mean(results) > 0.78


def test_exact_power_quadrature_is_converged():
    """Many runs and a wide margin: power is 1 up to 4e-14, which a coarse rule misses by 6e-4."""
    kw: dict[str, Any] = {"sd": 1.0, "margin": 1.0, "alpha": 0.1, "design": "independent"}
    assert tost_power(200, **kw).exact == pytest.approx(1.0, abs=1e-10)


def test_the_heuristic_can_be_zero_while_the_exact_power_is_large():
    p = tost_power(2, sd=1.0, margin=4.46)
    assert p.heuristic == 0 and p.exact == pytest.approx(0.615, abs=5e-4)
    # Same design by simulation: two runs, 1 df, t quantile 6.3138.
    d = np.random.default_rng(30).normal(size=(40_000, 2))
    half = 6.313751514675 * np.abs(d[:, 0] - d[:, 1]) / 2
    assert np.mean(np.abs(d.mean(1)) + half < 4.46) == pytest.approx(p.exact, abs=0.01)


def test_run_counts_reproduce_the_published_table():
    """arXiv 2610.23700v1, Table 2: (formula, exact) counts at 80% and 90% power."""
    table = {
        0.005: ((45, 45), (56, 56)),
        0.0075: ((21, 21), (26, 26)),
        0.01: ((12, 12), (15, 15)),
        0.015: ((6, 6), (8, 7)),
        0.02: ((4, 4), (5, 5)),
    }
    for margin, cells in table.items():
        for power, expected in zip((0.8, 0.9), cells):
            r = tost_required_runs(sd=PAPER_SD, margin=margin, power=power, design="independent")
            assert (r.n_heuristic, r.n_exact) == expected
            assert r.n_recommended == max(5, expected[0]) == r.at_recommended.n
    assert tost_required_runs(sd=0.0136, margin=0.01, design="independent").n_heuristic == 33
    with_gap = tost_required_runs(sd=PAPER_SD, margin=0.01, difference=0.0056, design="independent")
    assert with_gap.n_heuristic == pytest.approx(42, abs=1)


@pytest.mark.parametrize("difference", [0.0, 0.004, -0.008])
def test_run_count_is_the_first_n_of_a_linear_scan(difference):
    kw: dict[str, Any] = {"sd": 0.012, "margin": 0.01, "difference": difference, "design": "paired"}
    r = tost_required_runs(power=0.7, **kw)
    scan = [tost_power(n, **kw) for n in range(2, r.n_heuristic + 1)]
    assert next(p.n for p in scan if p.heuristic >= 0.7) == r.n_heuristic
    assert next(p.n for p in scan if p.exact >= 0.7) == r.n_exact


@pytest.mark.parametrize("margin", [0.12, 0.3, 0.8, 5.0])
def test_max_runs_is_exactly_the_largest_accepted_count(margin):
    n = tost_required_runs(sd=1.0, margin=margin).n_heuristic
    assert n == {0.12: 597, 0.3: 97, 0.8: 16, 5.0: 3}[margin]
    for limit in (n, n + 1, 2 * n):
        assert tost_required_runs(sd=1.0, margin=margin, max_runs=limit).n_heuristic == n
    with pytest.raises(ValueError, match=r"more than|max_runs"):
        tost_required_runs(sd=1.0, margin=margin, max_runs=n - 1)


def test_impossible_designs_raise():
    with pytest.raises(ValueError, match="at or beyond the margin"):
        tost_required_runs(sd=0.01, margin=0.01, difference=0.01)
    with pytest.raises(ValueError, match="out of reach"):
        tost_required_runs(sd=1.0, margin=0.001, max_runs=1000)
    with pytest.raises(ValueError, match="two runs"):
        tost_power(1, sd=0.1, margin=0.1)


def test_pilot_bound_covers_the_true_sd_at_its_nominal_rate():
    assert pilot_sd_upper_bound(1.0, 4) == pytest.approx(
        math.sqrt(4 / 1.648776618065969), rel=1e-12
    )  # mpmath
    sds = np.random.default_rng(21).normal(size=(20_000, 5)).std(1, ddof=1)
    factor = pilot_sd_upper_bound(1.0, 4)
    assert np.mean(sds * factor >= 1) == pytest.approx(0.8, abs=0.012)
    assert np.mean(sds >= 1) < 0.5  # the point estimate undersizes most of the time


def test_results_are_json_serialisable():
    x = np.random.default_rng(22).normal(size=(3, 5))
    payload = {
        "ok": diff_test(x).to_dict(),
        "one_seed": diff_test(x[:1]).to_dict(),
        "flat": diff_test(np.zeros((3, 5))).to_dict(),
        "tost": tost(diff_test(x).crossed, 0.1).to_dict(),
        "runs": tost_required_runs(sd=0.01, margin=0.01).to_dict(),
    }
    back = json.loads(json.dumps(payload, allow_nan=False))
    assert back["ok"]["crossed"]["scope"] == inf.SCOPE_CROSSED
    assert back["ok"]["seed_level"]["scope"] == "conditional on this test set"
    assert back["ok"]["item_level"]["scope"] == "conditional on these checkpoints"
    assert back["flat"]["crossed"]["p_value"] is None and back["tost"]["equivalent"] is False
