"""Retention gate and the capability_retention fixes, checked against enumeration, simulation and loops."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from research_rl.evaluation import retention_gate as rg
from research_rl.evaluation.capability_retention import (
    ProbeTask,
    RetentionReport,
    RetentionSuite,
    greedy_generate,
    logit_kl,
    prefix_match_scorer,
)
from research_rl.evaluation.inference import ItemOutcomes, crossed_paired_test
from research_rl.evaluation.retention_gate import (
    gate_report,
    recipe_gate,
    required_units,
    retention_gate,
    screen_checkpoints,
)
from research_rl.models.tiny import build_char_tokenizer, build_tiny_llama

ORDER_TESTS = ("mixture", "agrapa", "hoeffding")


def draw(rng, mean, discordance, shape):
    """Paired changes in {-1, 0, 1} with the given mean and P(X != 0) = discordance."""
    u = rng.random(shape)
    return (u < (discordance + mean) / 2) * 1.0 - (u >= 1 - (discordance - mean) / 2)


def scores_of(x):
    """0/1 score pairs (base, after) with ``after - base == x``; unchanged items are correct twice."""
    x = np.asarray(x)
    return np.where(x > 0, 0.0, 1.0), np.where(x < 0, 0.0, 1.0)


def gate_changes(x, **kw):
    base, after = scores_of(x)
    return retention_gate({"p": base}, {"p": after}, **{"tolerance": 0.05, **kw})


# ---------------------------------------------------------------------------------- the test processes
def loop_mixture_p(x, bound):
    wealth, best = [1.0] * 8, 1.0
    for v in x:
        for j, c in enumerate((0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 0.95)):
            wealth[j] *= 1 + c / (1 + bound) * (v - bound)
        best = max(best, sum(wealth) / 8)
    return 1 / best


def loop_agrapa_p(x, bound):
    wealth, best = 1.0, 1.0
    for g, v in enumerate(x, start=1):
        bet = 0.0
        if g >= 3:
            past = x[: g - 1]
            delta = max(np.mean(past) - bound, 0.0)
            bet = delta / (max(np.var(past, ddof=1), 1e-10) + delta**2 + 0.05 / math.sqrt(g))
            bet = min(bet, 0.999 / (1 + bound))
        wealth *= 1 + bet * (v - bound)
        best = max(best, wealth)
    return 1 / best


@pytest.mark.parametrize("bound", [-0.05, 0.05, -0.4])
def test_e_processes_match_a_plain_loop(bound):
    rng = np.random.default_rng(3)
    for n in (1, 2, 3, 60):
        x = rng.uniform(-1, 1, n)
        assert rg._p_mixture(x, bound) == pytest.approx(loop_mixture_p(x, bound), rel=1e-10)
        assert rg._p_agrapa(x, bound) == pytest.approx(loop_agrapa_p(x, bound), rel=1e-8)


@pytest.mark.parametrize("name", ORDER_TESTS)
@pytest.mark.parametrize("harm", [False, True])
def test_exact_size_by_enumeration_of_every_outcome(name, harm):
    """All 3^8 sequences at the boundary null E[X] = -eps: P(p <= t) <= t for every attainable t."""
    eps, n = 0.4, 8
    probs = {-1.0: 0.6, 0.0: 0.2, 1.0: 0.2}  # mean -0.4
    x = np.array(list(itertools.product(probs, repeat=n)))
    weight = np.prod(np.vectorize(probs.get)(x), axis=1)
    assert weight.sum() == pytest.approx(1.0)

    def worst_excess(p):
        order = np.argsort(p, kind="stable")
        cdf = np.cumsum(weight[order])
        last = np.append(np.diff(p[order]) > 1e-15, True)  # evaluate the CDF after ties
        return float((cdf[last] - p[order][last]).max())

    p = rg._TESTS[name](-x, eps) if harm else rg._TESTS[name](x, -eps)
    assert worst_excess(p) <= 1e-12
    # Planted violation: testing against a bound that is off by 0.5 breaks validity and is noticed.
    wrong = rg._TESTS[name](-x, eps - 0.5) if harm else rg._TESTS[name](x, -eps - 0.5)
    assert worst_excess(wrong) > 0.01


def test_agrapa_bets_use_the_past_only():
    x = np.random.default_rng(0).choice([-1.0, 0.0, 1.0], 40)
    bets = rg._agrapa_bets(x, -0.05)
    assert bets[:2].tolist() == [0.0, 0.0] and bets.max() > 0
    for k in (5, 39):
        y = x.copy()
        y[k] = 1.0 if x[k] < 1 else -1.0
        changed = rg._agrapa_bets(y, -0.05) != bets
        assert not changed[: k + 1].any()
        assert k == 39 or changed[k + 1 :].any()  # the past does matter


@pytest.mark.parametrize("discordance", [0.06, 0.10])
def test_boundary_null_the_gate_holds_its_level_and_the_point_rule_does_not(discordance):
    x = draw(np.random.default_rng(1), -0.05, discordance, (3000, 300))
    point_rule = np.mean(x.mean(axis=1) >= -0.05)
    assert 0.45 < point_rule < 0.65  # "not degraded" is a coin flip at an unacceptable drop
    limit = 0.05 + 3 * math.sqrt(0.05 * 0.95 / 3000)
    for name in ORDER_TESTS:
        assert np.mean(rg._TESTS[name](x, -0.05) <= 0.05) <= limit
        assert np.mean(rg._TESTS[name](-x, 0.05) <= 0.05) <= limit
    assert point_rule > limit


def test_the_default_has_power_where_the_alternatives_do_not():
    x = draw(np.random.default_rng(2), 0.0, 0.10, (1500, 600))
    power = {name: np.mean(rg._TESTS[name](x, -0.05) <= 0.05) for name in ORDER_TESTS}
    assert 0.82 < power["mixture"] < 0.92
    assert power["agrapa"] < 0.5 and power["hoeffding"] < 0.01
    drop = draw(np.random.default_rng(3), -0.15, 0.20, (1500, 600))
    assert np.mean(rg._p_mixture(-drop, 0.05) <= 0.05) > 0.9


# ----------------------------------------------------------------------------------------- probe states
def test_unchanged_model_needs_enough_items():
    small, large = gate_changes(np.zeros(20)), gate_changes(np.zeros(100))
    assert (small.state, large.state) == ("inconclusive", "certified")
    assert small.p_value == pytest.approx(0.6079115514840, rel=1e-9)
    assert large.p_value == pytest.approx(0.0337915052558, rel=1e-9)
    # A naive t-test has zero variance here; asking for it must not turn 20 identical items into a certificate.
    t = gate_changes(np.zeros(20), test="t")
    assert t.state == "inconclusive" and t.probes["p"].test_used == "mixture"


@pytest.mark.parametrize("name", [*ORDER_TESTS, "t"])
def test_three_states_for_clear_cases(name):
    rng = np.random.default_rng(5)
    n = 4000
    assert gate_changes(draw(rng, 0.03, 0.12, n), test=name).state == "certified"
    harmed = gate_changes(draw(rng, -0.20, 0.30, n), test=name)
    assert harmed.state == "regressed" and harmed.probes["p"].p_noninferior > 0.5
    assert gate_changes(draw(rng, -0.05, 0.12, n), test=name).state == "inconclusive"


def test_zero_tolerance_never_certifies():
    v = gate_changes(np.zeros(5000), tolerance=0.0)
    assert v.state == "no_tolerance_declared" and v.p_value is None
    assert v.probes["p"].p_noninferior is None and v.probes["p"].p_regressed is None
    assert gate_changes(np.zeros(5000), tolerance=0.01).state == "certified"


@pytest.mark.parametrize("gate", ["checkpoint", "recipe"])
@pytest.mark.parametrize(("base_mean", "state"), [(0.05, "inconclusive"), (0.06, "certified")])
def test_floor_threshold_is_the_tolerance(gate, base_mean, state):
    """The model improves clearly, but a base score of 0.05 leaves no room for a drop beyond 0.05."""
    base = np.zeros((6, 400))
    base[:, : round(400 * base_mean)] = 1.0
    after = base.copy()
    for s in range(6):
        after[s, 200 + s : 300 + 2 * s] = 1.0
    if gate == "checkpoint":
        v = retention_gate({"p": base[0]}, {"p": after[0]}, tolerance=0.05)
    else:
        v = recipe_gate({"p": outcomes("b", base)}, {"p": outcomes("a", after)}, tolerance=0.05)
    assert v.p_value < 1e-3 and v.probes["p"].base_mean == pytest.approx(base_mean)
    assert v.state == state and ("floor" in v.probes["p"].note) == (state == "inconclusive")


def test_floor_probe_is_not_certified():
    """A base model that scores 0 cannot lose anything, so 'retained' would be vacuous."""
    zeros, ones = np.zeros(500), np.ones(500)
    floor = retention_gate({"p": zeros}, {"p": zeros}, tolerance=0.05)
    assert floor.state == "inconclusive" and "floor" in floor.probes["p"].note
    assert floor.p_value < 0.05  # the p-value alone would have certified it
    assert retention_gate({"p": ones}, {"p": ones}, tolerance=0.05).state == "certified"


def test_contradictory_rejections_are_inconclusive(monkeypatch):
    """Changes that drift along the order can trip both e-processes; neither claim is then reported."""
    x = np.concatenate([np.ones(60), -np.ones(400)])
    assert rg._p_mixture(x, -0.05) <= 0.05 and rg._p_mixture(-x, 0.05) <= 0.05
    assert gate_changes(x).state == "regressed"  # the shuffle removes the drift

    class NoShuffle:
        def permutation(self, n):
            return np.arange(n)

    monkeypatch.setattr(rg.np.random, "default_rng", lambda seed: NoShuffle())
    v = gate_changes(x)
    assert v.state == "inconclusive" and "both" in v.probes["p"].note


def test_t_option_matches_reference_and_is_gated():
    x = np.zeros(400)
    x[:18], x[18:42] = 1.0, -1.0  # discordance 0.105, mean -0.015
    v = gate_changes(x, test="t").probes["p"]
    # Reference: t = (mean + eps) / (sd / 20) with var = (42 - 36/400) / 399; scipy.stats.t.sf(t, 399).
    t = 0.035 / math.sqrt((42 - 36 / 400) / 399 / 400)
    assert v.test_used == "t" and "approximate" in v.note
    assert t == pytest.approx(2.1598602780971583, rel=1e-12)
    assert v.p_noninferior == pytest.approx(0.015689260105319045, rel=1e-9)
    stats = pytest.importorskip("scipy.stats")
    ref = stats.ttest_1samp(x, -0.05, alternative="greater")
    assert v.p_noninferior == pytest.approx(ref.pvalue, rel=1e-9)
    assert v.p_regressed == pytest.approx(1 - ref.pvalue, rel=1e-9)
    ci = stats.ttest_1samp(x, 0, alternative="greater").confidence_interval(0.95)
    assert v.change_lower_bound == pytest.approx(ci.low, abs=1e-8)


def test_t_option_falls_back_below_its_limits():
    few_units, few_changes = np.zeros(299), np.zeros(400)
    few_units[:40] = 1.0
    few_changes[:39] = 1.0  # discordance 0.0975
    for x in (few_units, few_changes):
        got, ref = gate_changes(x, test="t").probes["p"], gate_changes(x).probes["p"]
        assert got.test_used == "mixture" and "mixture" in got.note
        assert got.p_noninferior == ref.p_noninferior
    # Every unit changed by the same amount: the only variance left is floating-point rounding.
    constant = np.tile([0.1, 0.7], 200)
    v = retention_gate({"p": constant}, {"p": constant + 0.2}, tolerance=0.05, test="t")
    assert v.probes["p"].test_used == "mixture"


def test_t_discordance_limit_is_exactly_a_tenth():
    for flips, used in ((200, "t"), (199, "mixture")):  # 0.1000 and 0.0995 of 2000 items
        x = np.zeros(2000)
        x[: flips // 2], x[flips // 2 : flips] = 1.0, -1.0
        assert gate_changes(x, test="t").probes["p"].test_used == used
    # Every item lost: discordance 1 but no variance, which a t statistic cannot handle.
    lost = gate_changes(-np.ones(400), test="t")
    assert lost.state == "regressed" and lost.probes["p"].test_used == "mixture"


@pytest.mark.parametrize("case", ["jitter", "clusters"])
def test_t_option_is_not_unlocked_by_tiny_changes(case):
    """Rare total losses at the boundary null, hidden among units that nearly all change a little."""
    rng, eps, trials = np.random.default_rng(14), 0.01, 400
    naive = certified = 0
    ids = {"p": np.repeat(np.arange(300), 10).tolist()} if case == "clusters" else None
    for _ in range(trials):
        lost = rng.random(300) < eps / (0.99 if case == "jitter" else 1.0)
        if case == "jitter":
            base = np.full(300, 0.99)
            after = np.where(lost, 0.0, base + rng.uniform(-0.001, 0.001, 300))
            x = after - base
        else:  # 2% of the items flip in either direction; a lost cluster drops by 1 on average
            u = rng.random((300, 10))
            base, after = 1.0 - (u < 0.02), 1.0 - (u > 0.98)
            base[lost], after[lost] = 1.0, 0.0
            x = (after - base).mean(axis=1)
            assert np.mean(after != base) < rg.T_MIN_DISCORDANCE
        assert np.mean(x != 0) > rg.T_MIN_DISCORDANCE  # the discordance of the units does not reveal it
        naive += rg._p_t(x, -eps) <= 0.05
        v = retention_gate(
            {"p": base.ravel()}, {"p": after.ravel()}, tolerance=eps, test="t", cluster_ids=ids
        )
        assert v.probes["p"].test_used == "mixture"
        certified += v.state == "certified"
    limit = 0.05 + 3 * math.sqrt(0.05 * 0.95 / trials)
    assert naive / trials > limit >= certified / trials
    # Clusters that change as a whole are 0/1 units, for which the t-test stays available.
    whole = np.repeat([1.0, -1.0, 0.0], [200, 200, 2600])
    ids = {"p": np.repeat(np.arange(300), 10).tolist()}
    assert gate_changes(whole, test="t", cluster_ids=ids).probes["p"].test_used == "t"


def test_hoeffding_bound_by_hand():
    # L = 0 - 2 sqrt(log(1/0.05) / 2000)
    v = gate_changes(np.zeros(1000), test="hoeffding", tolerance=0.0775)
    assert v.probes["p"].change_lower_bound == pytest.approx(-0.07740455120409899, abs=1e-8)
    assert v.state == "certified"
    assert gate_changes(np.zeros(1000), test="hoeffding", tolerance=0.0773).state == "inconclusive"


@pytest.mark.parametrize("name", ["mixture", "hoeffding", "t"])
def test_lower_bound_is_the_smallest_certifiable_tolerance(name):
    x = draw(np.random.default_rng(8), -0.01, 0.15, 900)
    low = gate_changes(x, test=name).probes["p"].change_lower_bound
    assert -1 < low < x.mean()
    assert gate_changes(x, test=name, tolerance=-low + 1e-6).state == "certified"
    assert gate_changes(x, test=name, tolerance=-low - 1e-6).state == "inconclusive"
    assert gate_changes(x, test="agrapa").probes["p"].change_lower_bound is None


def test_order_seed_is_recorded_and_reproducible():
    x = np.repeat([1.0, 0.0, -1.0], [30, 340, 30])
    a, b, c = (gate_changes(x, order_seed=s) for s in (0, 0, 1))
    assert a == b and a.order_seed == 0 and c.order_seed == 1
    assert a.p_value != c.p_value
    raw = rg._p_mixture(x, -0.05)  # sorted input: all gains first
    assert a.p_value != raw


# --------------------------------------------------------------------------------------------- clusters
def test_clusters_are_the_units():
    """20 templates x 30 copies: pooled items look like n = 600, but there are 20 independent units."""
    rng = np.random.default_rng(9)
    ids = [f"t{k // 30}" for k in range(600)]
    trials, naive, clustered = 150, 0, 0
    for _ in range(trials):
        x = np.repeat(draw(rng, -0.05, 0.10, 20), 30)
        naive += gate_changes(x).state == "certified"
        v = gate_changes(x, cluster_ids={"p": ids})
        clustered += v.state == "certified"
        assert (v.probes["p"].n_units, v.probes["p"].n_items) == (20, 600)
    assert naive / trials > 0.2  # what ignoring the clusters would do
    assert clustered == 0


def test_cluster_means_by_hand():
    base, after = [1, 1, 1, 0.5], [0, 1, 1, 1]
    v = retention_gate({"p": base}, {"p": after}, tolerance=0.1, cluster_ids={"p": ["a", "b", "a", "b"]})
    p = v.probes["p"]
    assert p.mean_change == pytest.approx((-0.5 + 0.25) / 2) and p.base_mean == pytest.approx((1 + 0.75) / 2)
    assert p.discordance == 1.0


def test_a_drop_hidden_by_equal_cluster_weights_is_not_certified():
    """One passage with 300 questions is lost, 700 single questions are kept."""
    base, ids = np.ones(1000), [0] * 300 + list(range(1, 701))

    def gate(lost):
        after = np.repeat([0.0, 1.0], [lost, 1000 - lost])
        scores = {"base": {"p": base.tolist()}, "after_training": {"p": after.tolist()}}
        report = RetentionReport.from_scores(
            {"p": 1.0},
            {"p": 1 - lost / 1000},
            drop_tolerance=0.05,
            per_example_scores=scores,
            cluster_ids={"p": tuple(map(str, ids))},
        )
        return report.capabilities["p"], gate_report(report)

    cap, v = gate(300)
    p = v.probes["p"]
    assert cap.degraded and v.state == "inconclusive" and "items changed by -0.3000" in p.note
    assert p.mean_change == pytest.approx(-1 / 701) and p.item_mean_change == pytest.approx(-0.3)
    assert p.p_noninferior < 1e-6  # the test alone would have certified it
    cap, v = gate(40)  # item drop 0.04: both weightings are within the tolerance
    assert not cap.degraded and v.state == "certified" and v.probes["p"].note == ""


def test_item_and_unit_changes_agree_without_clusters():
    p = gate_changes(draw(np.random.default_rng(4), -0.02, 0.2, 500)).probes["p"]
    assert p.item_mean_change == pytest.approx(p.mean_change, abs=1e-12)


# ------------------------------------------------------------------------------------------ whole model
def test_whole_model_takes_the_worst_probe():
    good, unsure, bad = np.zeros(400), np.zeros(20), np.repeat([-1.0, 0.0], [120, 280])
    sets = {"good": scores_of(good), "unsure": scores_of(unsure), "bad": scores_of(bad)}

    def gate(*names, **kw):
        return retention_gate(
            {n: sets[n][0] for n in names}, {n: sets[n][1] for n in names}, **{"tolerance": 0.05, **kw}
        )

    assert gate("good").state == "certified"
    v = gate("good", "unsure")
    assert v.state == "inconclusive" and v.probes["good"].state == "certified"
    assert v.p_value == max(gate("good").p_value, gate("unsure").p_value)
    assert gate("good", "unsure", "bad").state == "regressed"
    mixed = gate("good", "unsure", tolerance={"good": 0.05, "unsure": 0.0})
    assert mixed.state == "no_tolerance_declared" and mixed.p_value is None
    json.dumps(v.to_dict(), allow_nan=False)


def test_max_p_rule_controls_false_release_without_a_probe_correction():
    """One harmful probe among four: 'any probe passes' or 'no harm detected' would release it."""
    rng = np.random.default_rng(10)
    released = undetected = 0
    trials = 200
    for _ in range(trials):
        x = {f"s{k}": draw(rng, -0.05 if k == 0 else 0.05, 0.10, 400) for k in range(4)}
        pairs = {n: scores_of(v) for n, v in x.items()}
        v = retention_gate(
            {n: p[0] for n, p in pairs.items()}, {n: p[1] for n, p in pairs.items()}, tolerance=0.05
        )
        released += v.state == "certified"
        undetected += v.state != "regressed"
        assert all(v.probes[f"s{k}"].p_noninferior < 0.05 for k in range(1, 4)) or v.state != "certified"
    assert released / trials <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / trials)
    assert undetected / trials > 0.9


def test_harm_claims_are_holm_adjusted():
    # One probe with a raw harm p-value between alpha/2 and alpha: a claim alone, not next to another probe.
    n_bad = next(
        k for k in range(20, 200) if 0.026 < gate_changes(np.repeat([-1.0, 0.0], [k, 200 - k])).probes["p"].p_regressed < 0.049
    )  # fmt: skip
    bad, same = scores_of(np.repeat([-1.0, 0.0], [n_bad, 200 - n_bad])), scores_of(np.zeros(200))
    alone = retention_gate({"a": bad[0]}, {"a": bad[1]}, tolerance=0.05)
    both = retention_gate({"a": bad[0], "b": same[0]}, {"a": bad[1], "b": same[1]}, tolerance=0.05)
    assert alone.probes["a"].state == "regressed" and both.probes["a"].state == "inconclusive"
    assert both.probes["a"].p_regressed_holm == pytest.approx(2 * alone.probes["a"].p_regressed)


# -------------------------------------------------------------------------------------------- screening
def test_screening_many_harmful_checkpoints_controls_any_false_certificate():
    rng = np.random.default_rng(11)
    trials, uncorrected, corrected = 40, 0, 0
    base = {"p": np.ones(300)}
    for _ in range(trials):
        flips = rng.random((20, 300)) < 0.05  # every candidate loses exactly the tolerance
        cands = {f"c{k}": {"p": 1.0 - f} for k, f in enumerate(flips)}
        uncorrected += any(
            retention_gate(base, c, tolerance=0.05).state == "certified" for c in cands.values()
        )
        verdicts = screen_checkpoints(base, cands, tolerance=0.05)
        corrected += any(v.state == "certified" for v in verdicts.values())
        assert {v.level for v in verdicts.values()} == {0.05 / 20}
    assert uncorrected / trials > 0.3
    assert corrected / trials <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / trials)


def test_screening_counts_discarded_checkpoints():
    base, cands = {"p": np.ones(100)}, {"a": {"p": np.ones(100)}, "b": {"p": np.ones(100)}}
    assert retention_gate(base, cands["a"], tolerance=0.05).state == "certified"
    v = screen_checkpoints(base, cands, tolerance=0.05, num_screened=10)
    assert v["a"].num_screened == 10 and v["a"].state == "inconclusive"
    with pytest.raises(ValueError, match="below the 2 candidates"):
        screen_checkpoints(base, cands, tolerance=0.05, num_screened=1)


def test_harm_claims_and_bounds_use_the_screening_level():
    x = np.repeat([-1.0, 0.0], [22, 178])
    one, ten = gate_changes(x), gate_changes(x, num_screened=10)
    p = ten.probes["p"]
    assert 0.05 / 10 < p.p_regressed_holm < 0.05
    assert (one.state, ten.state) == ("regressed", "inconclusive")
    assert ten.level == pytest.approx(0.005)
    # The bound of a screened checkpoint is the unscreened bound at alpha / J, and lies lower.
    assert p.change_lower_bound == gate_changes(x, alpha=0.05 / 10).probes["p"].change_lower_bound
    assert p.change_lower_bound < one.probes["p"].change_lower_bound - 0.01


# ---------------------------------------------------------------------------------------- recipe claims
def outcomes(arm, scores):
    s, i = scores.shape
    return ItemOutcomes(arm, tuple(range(s)), tuple(f"q{k}" for k in range(i)), scores)


def test_recipe_gate_shifts_the_crossed_test():
    rng = np.random.default_rng(12)
    base = np.tile((rng.random(200) < 0.7).astype(float), (6, 1))
    after = np.where(rng.random((6, 200)) < 0.05, 1 - base, base)
    v = recipe_gate({"p": outcomes("b", base)}, {"p": outcomes("a", after)}, tolerance=0.1)
    # Reference: the ordinary two-sided test applied to scores whose base is lowered by the tolerance.
    ref = crossed_paired_test(outcomes("a", after), outcomes("b", base - 0.1)).crossed
    p = v.probes["p"]
    assert ref.estimate > 0
    assert p.p_noninferior == pytest.approx(ref.p_value / 2, rel=1e-6)
    assert p.p_regressed == pytest.approx(1 - ref.p_value / 2, rel=1e-6)
    low = crossed_paired_test(outcomes("a", after), outcomes("b", base), alpha=0.10).crossed.ci_low
    assert p.change_lower_bound == pytest.approx(low, abs=1e-10)
    assert v.state == "certified" and v.scope == rg.SCOPE_RECIPE and p.n_units == 6


@pytest.mark.parametrize(("shift", "clear"), [(0.0, "certified"), (-0.1, "regressed")])
def test_recipe_gate_corrects_for_screening(shift, clear):
    """Six seeds whose p-value lies between alpha / 20 and alpha, for safety and for harm."""
    noise = np.random.default_rng(15).normal(0, 0.02, (6, 60))
    seed_effect = 0.035 * np.array([-1.2, -0.8, -0.3, 0.3, 0.8, 1.2])[:, None]
    base = np.full((6, 60), 0.6)
    after = base + shift + seed_effect + noise - noise.mean()
    arms = {"p": outcomes("b", base)}, {"p": outcomes("a", after)}
    one, many = (recipe_gate(*arms, tolerance=0.05, num_screened=j) for j in (1, 20))
    p = many.probes["p"]
    assert 0.05 / 20 < min(p.p_noninferior, p.p_regressed) < 0.05
    assert (one.state, many.state) == (clear, "inconclusive")
    # Reference: a one-sided bound at level a is the lower end of the two-sided interval at 2a.
    for v, level in ((one, 0.05), (many, 0.05 / 20)):
        ci = crossed_paired_test(arms[1]["p"], arms[0]["p"], alpha=2 * level).crossed
        assert v.probes["p"].change_lower_bound == pytest.approx(ci.ci_low, abs=1e-10)


def test_known_limit_recipe_gate_misses_failures_of_a_few_seeds():
    """Documents a limit: one run in six loses 30 points, so the mean drop is at the tolerance or beyond."""
    rng = np.random.default_rng(16)
    trials, false_certificates, all_kept = 300, 0, 0
    for _ in range(trials):
        fails = rng.random(3) < 1 / 6
        after = (rng.random((3, 100)) >= np.where(fails, 0.30, 0.01)[:, None]).astype(float)
        v = recipe_gate({"p": outcomes("b", np.ones((3, 100)))}, {"p": outcomes("a", after)}, tolerance=0.05)
        false_certificates += v.state == "certified"
        all_kept += not fails.any()
        assert v.state != "certified" or not fails.any()
        if v.p_value is not None:  # 1 - 0.05^(1/3) = 0.63
            assert "3 seeds cannot exclude a failure that hits up to 63%" in v.probes["p"].note
    assert all_kept / trials == pytest.approx((5 / 6) ** 3, abs=0.09)
    assert false_certificates / trials > 0.4  # nominal 0.05: the docstring's warning is needed


def test_recipe_claim_fails_where_single_checkpoints_pass():
    """Four seeds keep the skill, two lose it: most checkpoints certify, the recipe does not."""
    base = np.ones((6, 300))
    after = base.copy()
    after[4:, :90] = 0.0
    single = [retention_gate({"p": base[s]}, {"p": after[s]}, tolerance=0.05).state for s in range(6)]
    assert single == ["certified"] * 4 + ["regressed"] * 2
    assert (
        recipe_gate({"p": outcomes("b", base)}, {"p": outcomes("a", after)}, tolerance=0.05).state
        != "certified"
    )


def test_recipe_gate_without_a_standard_error_is_inconclusive():
    ones = np.ones((3, 50))
    same = recipe_gate({"p": outcomes("b", ones)}, {"p": outcomes("a", ones)}, tolerance=0.05)
    one_seed = recipe_gate({"p": outcomes("b", ones[:1])}, {"p": outcomes("a", ones[:1])}, tolerance=0.05)
    for v in (same, one_seed):
        assert v.state == "inconclusive" and v.p_value is None and v.probes["p"].note


def test_recipe_gate_size_at_the_boundary():
    rng = np.random.default_rng(13)
    trials, certified = 600, 0
    for _ in range(trials):
        d = -0.05 + rng.normal(0, 0.04, (6, 1)) + rng.normal(0, 0.1, (1, 40)) + rng.normal(0, 0.1, (6, 40))
        base = np.full((6, 40), 0.5)
        v = recipe_gate({"p": outcomes("b", base)}, {"p": outcomes("a", base + d)}, tolerance=0.05)
        certified += v.state == "certified"
    assert certified / trials <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / trials)


# --------------------------------------------------------------------------------------------- planning
def test_required_units_agrees_with_fresh_simulation():
    n = required_units(tolerance=0.05, discordance=0.10)
    assert n is not None and 450 <= n <= 600  # the t-test formula says 247
    x = draw(np.random.default_rng(99), 0.0, 0.10, (4000, n))
    assert np.mean(rg._p_mixture(x, -0.05) <= 0.05) == pytest.approx(0.8, abs=0.04)
    # Nothing ever changes: deterministic, first n with p <= 0.05 from the loop reference.
    exact = next(k for k in range(1, 200) if loop_mixture_p([0.0] * k, -0.05) <= 0.05)
    assert required_units(tolerance=0.05, discordance=0.0, replications=3) == exact
    assert (
        required_units(tolerance=0.05, discordance=0.10, change=-0.05, max_units=300, replications=200)
        is None
    )


# ------------------------------------------------------------------------------------------- validation
def test_invalid_inputs_raise():
    ok = {"p": [1.0, 0.0]}
    for kw, match in (
        ({"after": {"q": [1.0, 0.0]}}, "same non-empty probe set"),
        ({"after": {"p": [1.0]}}, "equally long"),
        ({"after": {"p": [1.0, 1.5]}}, r"\[0, 1\]"),
        ({"after": {"p": [1.0, math.nan]}}, r"\[0, 1\]"),
        ({"tolerance": -0.1}, "tolerance"),
        ({"tolerance": 1.0}, "tolerance"),
        ({"tolerance": math.nan}, "tolerance"),
        ({"tolerance": {"q": 0.1}}, "tolerances for"),
        ({"alpha": 0.0}, "alpha"),
        ({"num_screened": 0}, "num_screened"),
        ({"test": "wilcoxon"}, "unknown test"),
        ({"cluster_ids": {"p": ["a"]}}, "cluster ids"),
        ({"cluster_ids": {"q": ["a", "b"]}}, "unknown probes"),
    ):
        args = {"base": ok, "after": ok, "tolerance": 0.05, **kw}
        with pytest.raises(ValueError, match=match):
            retention_gate(args.pop("base"), args.pop("after"), **args)
    assert retention_gate(ok, ok, tolerance=0.05).state == "inconclusive"


# ------------------------------------------------------------------------- capability_retention: report
def make_report(tokenizer, trained_seed, **kw):
    suite = RetentionSuite(
        [
            ProbeTask(
                "len", tuple((f"{k}+1=", "x") for k in range(5)), scorer=lambda p, a: float(len(p) > 0)
            ),
            ProbeTask(
                "char",
                (("1+1=", "a"), ("2+2=", "b")),
                scorer=lambda p, a: float(p < a),
                cluster_ids=("t", "t"),
            ),
        ],
        max_new_tokens=3,
    )
    vocab = len(tokenizer)
    base, trained = build_tiny_llama(vocab, seed=0), build_tiny_llama(vocab, seed=trained_seed)
    return suite, base, trained, suite.report(base, trained, tokenizer, build_tiny_llama(vocab, seed=2), **kw)


def test_report_keeps_the_scores_behind_its_means(tokenizer):
    suite, base, trained, report = make_report(tokenizer, 1, with_kl=False)
    stages = {
        "base": base,
        "after_training": trained,
        "after_recovery": build_tiny_llama(len(tokenizer), seed=2),
    }
    assert report.per_example_scores == {
        s: suite.evaluate(m, tokenizer).per_example_scores for s, m in stages.items()
    }
    for name, cap in report.capabilities.items():
        for stage in stages:
            values = report.per_example_scores[stage][name]
            assert getattr(cap, stage) == pytest.approx(sum(values) / len(values))
    assert report.cluster_ids == {"char": ("t", "t")} and report.aliased_stages == ()
    # The default dictionary (what log_to stores) is unchanged; the scores are opt-in.
    full = report.to_dict(include_per_example=True)
    extra = {"per_example_scores", "cluster_ids", "aliased_stages"}
    assert {k: v for k, v in full.items() if k not in extra} == report.to_dict() and extra <= set(full)
    assert json.loads(json.dumps(full))["per_example_scores"] == report.per_example_scores


def test_gate_report_reads_stage_tolerance_and_clusters(tokenizer):
    *_, report = make_report(tokenizer, 1, with_kl=False)
    assert gate_report(report).state == "no_tolerance_declared"  # drop_tolerance defaults to 0
    for stage in ("after_training", "after_recovery"):
        scores = report.per_example_scores
        assert gate_report(report, stage=stage, tolerance=0.1, num_screened=2) == retention_gate(
            scores["base"], scores[stage], tolerance=0.1, num_screened=2, cluster_ids=report.cluster_ids
        )
    assert gate_report(report, tolerance=0.1).probes["char"].n_units == 1
    *_, declared = make_report(tokenizer, 1, with_kl=False, drop_tolerance=0.2)
    assert gate_report(declared).probes["len"].tolerance == 0.2


def test_gate_report_refuses_vacuous_or_missing_data():
    with pytest.raises(ValueError, match="no per-example scores"):
        gate_report(RetentionReport.from_scores({"a": 1.0}, {"a": 1.0}), tolerance=0.1)
    scores = {"base": {"a": [1.0] * 200}, "after_training": {"a": [1.0] * 200}}
    fine = RetentionReport.from_scores({"a": 1.0}, {"a": 1.0}, per_example_scores=scores)
    assert gate_report(fine, tolerance=0.05).state == "certified"
    aliased = RetentionReport.from_scores(
        {"a": 1.0}, {"a": 1.0}, per_example_scores=scores, aliased_stages=("after_training",)
    )
    with pytest.raises(ValueError, match="shares its parameters"):
        gate_report(aliased, tolerance=0.05)


def test_report_marks_a_model_that_is_the_base(tokenizer, tiny_model):
    suite = RetentionSuite([ProbeTask("p", (("1+1=", "2"),))], max_new_tokens=1)
    with pytest.warns(UserWarning, match="vacuous"):
        report = suite.report(tiny_model, tiny_model, tokenizer, with_kl=False)
    assert report.aliased_stages == ("after_training",)


def test_probe_task_checks_cluster_ids():
    with pytest.raises(ValueError, match="1 cluster_ids for 2 examples"):
        ProbeTask("p", (("a", "b"), ("c", "d")), cluster_ids=("x",))


# --------------------------------------------------------------- capability_retention: the three defects
@pytest.mark.parametrize(
    ("pred", "ref", "score"),
    [
        ("Answer: B", "A", 0.0),
        ("Because", "B", 0.0),
        ("cats", "cat", 0.0),
        ("x1", "x", 0.0),
        ("éa", "é", 0.0),
        ("दिल्ली", "दिल", 0.0),  # the next character is a vowel sign, which \w does not match
        ("दिल्लीवाला", "दिल्ली", 0.0),  # the answer itself ends in one
        ("दिल्ली में", "दिल्ली", 1.0),
        ("cafe\u0301", "cafe", 0.0),
        ("B1a", "B1", 0.0),
        ("B12", "B1", 0.0),
        ("B1.", "B1", 1.0),
        ("B1是", "B1", 1.0),
        ("x = 12cm", "x = 12", 1.0),
        ("1e5km", "1e5", 1.0),
        ("答案12km", "答案12", 1.0),
        ("1\ufe0f\u20e3", "1", 1.0),  # keycap emoji
        ("A", "A", 1.0),
        ("A.", "A", 1.0),
        ("A) since", "A", 1.0),
        ("A\nQ:", "A", 1.0),
        ("(A)x", "(A)", 1.0),
        ("New York City", "New York", 1.0),
        ("A是正确的", "A", 1.0),
        ("巴黎是法国首都", "巴黎", 1.0),
        ("파리는 수도", "파리", 1.0),
        ("12km", "12", 1.0),  # numeric answers keep their own rule
    ],
)
def test_prefix_scorer_word_boundary(pred, ref, score):
    assert prefix_match_scorer(pred, ref) == score


def test_greedy_generate_stops_at_every_declared_eos():
    model, tok = build_tiny_llama(len(build_char_tokenizer()), seed=0), build_char_tokenizer()
    full = greedy_generate(model, tok, ["12+3="], max_new_tokens=8)[0]
    assert len(full) == 8
    pos = next(i for i in range(2, 8) if full[i] not in full[:i])
    extra = tok.convert_tokens_to_ids(full[pos])
    calls = []
    forward = model.forward
    model.forward = lambda *a, **k: calls.append(1) or forward(*a, **k)
    model.generation_config.eos_token_id = [2, extra]
    for batch_size in (1, 2):
        out = greedy_generate(model, tok, ["12+3=", "12+3="], max_new_tokens=8, batch_size=batch_size)
        assert out == [full[:pos]] * 2
    assert len(calls) == 3 * (pos + 1)  # generation really stopped, it was not only cut afterwards
    assert model.generation_config.eos_token_id == [2, extra]
    # HF's own greedy generate, which honours the model's list, agrees.
    ids = torch.tensor([tok("12+3=", add_special_tokens=False)["input_ids"]])
    hf = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=8, do_sample=False)
    assert tok.decode(hf[0, ids.shape[1] :]) == full[: pos + 1]


class Dropped(nn.Module):
    """A model wrapper whose frozen submodule is deliberately kept in eval mode while training."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.train_calls = []

    def train(self, mode=True):
        self.train_calls.append(mode)
        return super().train(mode)

    def forward(self, input_ids):
        assert not self.inner.model.layers[1].training and not self.training
        return self.inner(input_ids=input_ids)


@pytest.mark.parametrize("root_training", [True, False])
def test_every_module_mode_is_restored(tokenizer, tiny_model, root_training):
    tiny_model.train(root_training)
    tiny_model.model.layers[0].train(not root_training)
    tiny_model.model.layers[1].mlp.train(not root_training)
    before = {n: m.training for n, m in tiny_model.named_modules()}
    assert len(set(before.values())) == 2
    greedy_generate(tiny_model, tokenizer, ["1+1="], max_new_tokens=2)
    assert {n: m.training for n, m in tiny_model.named_modules()} == before
    with pytest.raises(ValueError, match="empty prompt"):
        greedy_generate(tiny_model, tokenizer, [""], max_new_tokens=2)
    assert {n: m.training for n, m in tiny_model.named_modules()} == before

    wrapped = Dropped(tiny_model)  # shares every submodule with the other argument
    wrapped.training = root_training
    logit_kl(tiny_model, wrapped, tokenizer, ["1+1="])
    assert {n: m.training for n, m in tiny_model.named_modules()} == before
    assert wrapped.training is root_training
    assert wrapped.train_calls == [False, root_training]  # custom train() hooks still run
