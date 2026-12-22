"""Implied-objective audit: exact weights, gradient mass, refusals.

References are independent of the implementation: closed forms and tables printed in the papers, exact
enumeration and Monte-Carlo gradients of a small softmax policy, TRL's own advantages and TRL's own loss.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("trl")
pytest.importorskip("datasets")
from datasets import Dataset

from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, TrainerSpec
from research_rl.frontier.objective_audit import (
    DIFFICULTY_BINS,
    NotAScalarObjectiveError,
    ShaperRule,
    TRLRule,
    audit_rule,
    audit_trainer,
    implied_level_weights,
)
from research_rl.models.tiny import build_tiny_llama
from research_rl.trainers import build_run
from research_rl.trainers.rl_common import AdvantageShaper, RewardTransform, ShapedAdvantages

P = np.array([0.02, 0.05, 0.3, 0.5, 0.8, 0.95])
TRL_G = TRLRule(loss_type="dr_grpo")  # group std, exact normaliser


# ---- plain rules on (groups, G) rewards ---------------------------------------------------------
def centred(r):
    return r - r.mean(dim=1, keepdim=True)


def fixed_baseline(r):
    return r - 0.3


def sign(r):
    return 2 * r - 1


def population_std(r):
    """arXiv:2607.00152: divide by the population std, 0 for unanimous groups."""
    return torch.nan_to_num(centred(r) / r.std(dim=1, keepdim=True, unbiased=False))


def sign_balance(r):
    """Per-class force balancing (arXiv:2609.04063): +1 per success, -n+/n- per failure, 0 if unanimous."""
    good = r.sum(dim=1, keepdim=True)
    bad = r.shape[1] - good
    mixed = (good > 0) & (bad > 0)
    return torch.where(mixed, torch.where(r == 1, 1.0, -good / bad.clamp(min=1)), 0.0).to(r)


def sign_balance_keep(r):
    """The same, but all-correct groups keep +1."""
    return torch.where(r.min(dim=1, keepdim=True).values == 1, torch.ones_like(r), sign_balance(r))


def pass_at_3(r):
    """Depends on the order: only rollout 0 counts, if rollouts 1 and 2 failed. Weight 3 (1 - p)^2."""
    out = torch.zeros_like(r)
    out[:, 0] = 3 * r[:, 0] * (1 - r[:, 1]) * (1 - r[:, 2])
    return out


def in_batch_mean(r):
    return r - r.mean()


# Couplings that only one probe can see.
def previous_group(r):
    """A group is influenced by the group before it, never by the one after it."""
    out = centred(r)
    out[1:] *= 1 + r[:-1].mean(dim=1, keepdim=True)
    return out


def other_groups(kind):
    """A group is influenced only by *other* groups that are mixed / all correct / all wrong."""

    def rule(r):
        share = r.mean(dim=1, keepdim=True)
        hit = {"mixed": (share > 0) & (share < 1), "correct": share == 1, "wrong": share == 0}[kind].to(r)
        return centred(r) * (1 + ((hit.sum() - hit) > 0))

    return rule


# ---- shapers --------------------------------------------------------------------------------------
class Shaper(AdvantageShaper):
    name = "test_shaper"

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, output, trainer):
        return ShapedAdvantages(self.fn(output, trainer))


class RunningBaseline(AdvantageShaper):
    """``r - running mean``: ``w = G`` if the state is frozen before every group."""

    name = "running_baseline"
    role = "baseline"

    def __init__(self):
        self.mean, self.calls = 0.4, 0

    def __call__(self, output, trainer):
        ctx = trainer.shaper_context
        advantages = (ctx.rewards[ctx.local_slice] - self.mean).to(output["advantages"].dtype)
        self.mean = 0.9 * self.mean + 0.1 * float(ctx.rewards.mean())
        self.calls += 1
        trainer._rr_log(ctx.mode, "running_baseline", self.mean)
        return ShapedAdvantages(advantages)


class HalveSignal(AdvantageShaper):
    """Halves rows with a learning signal: reads ``trl_advantage_signal`` and the group size."""

    name = "halve_signal"

    def __call__(self, output, trainer):
        signal = trainer.trl_advantage_signal
        assert signal.shape == output["advantages"].shape and len(signal) % trainer.num_generations == 0
        return ShapedAdvantages(torch.where(signal, 0.5, 7.0) * output["advantages"], signal=signal)


class PrivateNoise(AdvantageShaper):
    """Multiplies by noise with mean 1 from its own generator (nested in a container)."""

    name = "private_noise"

    def __init__(self, generator, size=1.0):
        self.holder, self.size = {"rng": [generator]}, size

    def __call__(self, output, trainer):
        rng = self.holder["rng"][0]
        draw = float(torch.rand((), generator=rng)) if isinstance(rng, torch.Generator) else rng.random()
        return ShapedAdvantages(output["advantages"] * (1 + self.size * (draw - 0.5)))


def lengths(output):
    return output["completion_mask"].sum(1).to(output["advantages"].dtype)


# ---- a softmax policy over a few answers -----------------------------------------------------------
def tabular(rewards, seed=0):
    """Logits and the per-answer reward tensor of a random softmax policy."""
    rng = torch.Generator().manual_seed(seed)
    logits = torch.randn(len(rewards), dtype=torch.float64, generator=rng).requires_grad_()
    return logits, torch.tensor(rewards, dtype=torch.float64)


def exact_update(rule, logits, reward, size):
    """``E[sum_i c_i grad log pi(answer_i)]`` over all answer tuples, by autograd."""
    logp = torch.log_softmax(logits, dim=0)
    total = torch.zeros((), dtype=torch.float64)
    for answers in itertools.product(range(len(reward)), repeat=size):
        idx = torch.tensor(answers)
        chance = logp[idx].sum().exp().detach()
        total = total + chance * (rule(reward[idx].unsqueeze(0))[0].detach() * logp[idx]).sum()
    return torch.autograd.grad(total, logits)[0]


def grad_p(logits, reward):
    p = (torch.softmax(logits, dim=0) * reward).sum()
    return float(p.detach()), torch.autograd.grad(p, logits)[0]


# ================================================================================== exact weights
@pytest.mark.parametrize("size", [2, 5, 8, 16])
def test_closed_forms(size):
    """Table of arXiv:2612.14065 App. G.7: baseline G, group mean G - 1; RLOO G; sign 2G."""
    exact: dict[Any, int] = {centred: size - 1, fixed_baseline: size, sign: 2 * size, TRLRule("rloo"): size}
    exact[TRLRule(scale_rewards="none", loss_type="dr_grpo")] = size - 1
    for rule, w in exact.items():
        audit = audit_rule(rule, size)
        np.testing.assert_allclose(audit.weight(P), w, rtol=1e-11)
        np.testing.assert_allclose(audit.objective(P), w * P, rtol=1e-11)
        assert not audit.objective_differs()


def test_published_group_size_table():
    """arXiv:2607.00152 Table 2: smallest G with E[g] / sqrt(p q) >= target, and 0.54 at G=8, p=0.05."""

    def fidelity(size, p):
        return float(audit_rule(population_std, size).weight(p)) * math.sqrt(p * (1 - p)) / size

    for p, target, size in [(0.5, 0.9, 7), (0.5, 0.95, 11), (0.3, 0.9, 9), (0.3, 0.95, 14), (0.05, 0.9, 42)]:
        assert fidelity(size - 1, p) < target <= fidelity(size, p)
    assert fidelity(8, 0.05) == pytest.approx(0.54, abs=0.005)


def test_trl_rule_reference_values():
    """Enumerated independently by the two reviewers of the method card (ddof=1, eps=1e-4)."""
    audit = audit_rule(TRL_G, 8)
    np.testing.assert_allclose(
        audit.weight([0.02, 0.1, 0.5, 0.8]), [19.251, 17.414, 13.884, 15.762], atol=6e-4
    )

    # The population std gives other numbers: the check can tell the two apart.
    def biased(r):
        return centred(r) / (r.std(dim=1, keepdim=True, unbiased=False) + 1e-4)

    np.testing.assert_allclose(
        audit_rule(biased, 8).weight([0.02, 0.1, 0.5, 0.8]),
        [20.579, 18.616, 14.842, 16.850],
        atol=6e-4,
    )


def test_unanimous_group_convention_is_read_from_the_code():
    """All-correct groups with +1 instead of 0 change the weight a lot at p = 0.95."""
    p, size = np.array([0.05, 0.5, 0.95]), 8
    zero, keep = audit_rule(sign_balance, size), audit_rule(sign_balance_keep, size)
    np.testing.assert_allclose(zero.weight(p) / size, (1 - p**7) / (1 - p), rtol=1e-12)
    np.testing.assert_allclose(keep.weight(p) / size, [1.053, 1.992, 6.732], atol=6e-4)
    assert zero.unanimous_advantage == (0.0, 0.0) and zero.refill_keeps_weights
    assert keep.unanimous_advantage == (0.0, 1.0) and not keep.refill_keeps_weights
    mirrored = audit_rule(lambda r: -sign_balance_keep(1 - r), size)  # all-failed groups keep -1
    assert mirrored.unanimous_advantage == (-1.0, 0.0) and not mirrored.refill_keeps_weights
    np.testing.assert_allclose(mirrored.weight(1 - p), keep.weight(p), rtol=1e-12)
    np.testing.assert_allclose(zero.silent_rate(p), p**8 + (1 - p) ** 8, rtol=1e-12)
    np.testing.assert_allclose(keep.silent_rate(p), (1 - p) ** 8, rtol=1e-12)


def test_refill_claim_against_simulation():
    """Discard-and-refill divides every weight by one constant iff ``refill_keeps_weights``."""
    size, rates = 4, np.array([0.1, 0.5, 0.9])
    for rule in (sign_balance, fixed_baseline):
        audit, kept = audit_rule(rule, size), []
        for p in rates:  # exact weight of the rule restricted to mixed groups
            total = 0.0
            for r in itertools.product((0.0, 1.0), repeat=size):
                if 0 < sum(r) < size:
                    c = rule(torch.tensor([r], dtype=torch.float64))[0].tolist()
                    total += p ** sum(r) * (1 - p) ** (size - sum(r)) * sum(a * (x - p) for a, x in zip(c, r))
            kept.append(total / (p * (1 - p)))
        ratio = np.array(kept) / audit.weight(rates)
        assert (np.ptp(ratio) < 1e-12) == audit.refill_keeps_weights == (rule is sign_balance)


def test_descending_rule_is_flagged():
    """A sign error leaves the weight constant, but lowers every pass rate."""
    negated = audit_rule(lambda r: -centred(r), 4)
    assert negated.weight_ratio == pytest.approx(1.0) and float(negated.weight(0.5)) == pytest.approx(-3.0)
    assert negated.descends_pass_rate and negated.objective_differs()
    assert "DESCENDS the mean pass rate" in negated.summary() and negated.to_dict()["descends_pass_rate"]
    assert negated.gradient_mass([0.5]).gradient_scale == pytest.approx(-3 / 4)
    plain = audit_rule(centred, 4)
    assert not plain.descends_pass_rate and not plain.objective_differs()
    assert "is proportional to the mean pass rate" in plain.summary()


def test_objective_flag_tolerance():
    """Mixtures of a flat rule and TRL's std scaling (ratio 1.058 at G = 4) on both sides of the default 1 %."""

    def mixture(share):
        return audit_rule(lambda r: share * TRL_G(r) + (1 - share) * centred(r), 4)

    below, above = mixture(0.05), mixture(0.4)
    assert 1.001 < below.weight_ratio < 1.01 < above.weight_ratio < 1.05
    assert (below.objective_differs(), above.objective_differs()) == (False, True)
    assert audit_rule(TRL_G, 4).objective_differs(0.05) and not audit_rule(TRL_G, 4).objective_differs(0.06)


def test_objective_flag():
    """Std normalisation is flat for G = 2, 3 (all mixed groups share one std) and is not from G = 4 on."""
    ratios = {g: audit_rule(TRL_G, g).weight_ratio for g in (2, 3, 4, 6, 8, 16)}
    expected = {2: 1.0, 3: 1.0, 4: 1.058, 6: 1.201, 8: 1.333, 16: 1.689}
    assert ratios == pytest.approx(expected, abs=6e-4)
    assert [audit_rule(TRL_G, g).objective_differs() for g in (2, 3, 4, 8)] == [False, False, True, True]
    assert audit_rule(sign_balance, 8).objective_differs()
    # A weight that changes sign has no finite ratio: reward the minority class.
    crossing = audit_rule(lambda r: centred(r) * torch.sign(0.5 - r.mean(dim=1, keepdim=True)), 5)
    assert crossing.weight(0.1) > 0 > crossing.weight(0.9)
    assert crossing.objective_differs() and not crossing.descends_pass_rate
    assert crossing.weight_ratio == math.inf and crossing.to_dict()["weight_ratio"] is None


@pytest.mark.parametrize("size", [4, 5, 7, 8])
def test_objective_is_the_integral_of_the_weight(size):
    audit = audit_rule(TRL_G, size)
    h = 1e-5
    slope = (audit.objective(P + h) - audit.objective(P - h)) / (2 * h)
    np.testing.assert_allclose(slope, audit.weight(P), rtol=1e-7)
    assert audit.objective(0.0) == 0.0
    # A weight of the highest possible degree, G - 1: w = G (1 + p + ... + p^(G-1)).
    powers = np.arange(1, size + 1)
    exact = size * (P[:, None] ** powers / powers).sum(axis=1)
    np.testing.assert_allclose(audit_rule(sign_balance_keep, size).objective(P), exact, rtol=1e-11)


def test_order_dependent_rules():
    """Full enumeration handles them; one vector per success count would not, so large G is refused."""
    np.testing.assert_allclose(audit_rule(pass_at_3, 6).weight(P), 3 * (1 - P) ** 2, rtol=1e-11)
    with pytest.raises(NotAScalarObjectiveError, match="order of the rollouts"):
        audit_rule(pass_at_3, 16)


def test_both_enumerations_agree(monkeypatch):
    full = audit_rule(TRL_G, 8)
    monkeypatch.setattr("research_rl.frontier.objective_audit.MAX_ENUMERATED", 1)
    np.testing.assert_allclose(audit_rule(TRL_G, 8).weight(P), full.weight(P), rtol=1e-12)


# ================================================================================== gradients
@pytest.mark.parametrize(
    "rule",
    [
        TRL_G,
        TRLRule("rloo"),
        sign_balance,
        pass_at_3,
        ShaperRule([RunningBaseline(), HalveSignal()], TRL_G),
    ],
)
def test_exact_gradient_of_a_softmax_policy(rule):
    """Four answers, two correct: the enumerated update is ``w(p) grad p`` in every coordinate."""
    logits, reward = tabular([1.0, 0.0, 1.0, 0.0])
    p, dp = grad_p(logits, reward)
    update = exact_update(rule, logits, reward, 4)
    torch.testing.assert_close(update, float(audit_rule(rule, 4).weight(p)) * dp, rtol=1e-6, atol=1e-9)


def test_monte_carlo_gradient():
    """Sampled groups of 8: the audited weight fits every coordinate, the weight of another rule does not."""
    logits, reward = tabular([1.0, 0.0, 0.0, 1.0, 0.0], seed=3)
    p, dp = grad_p(logits, reward)
    probs = torch.softmax(logits.detach(), dim=0)
    rng = torch.Generator().manual_seed(0)
    answers = torch.multinomial(probs, 8 * 60_000, replacement=True, generator=rng).view(-1, 8)
    scores = torch.eye(len(probs), dtype=torch.float64)[answers] - probs  # grad log pi of a softmax

    def worst_z(rule, weight):
        g = (rule(reward[answers]).unsqueeze(-1) * scores).sum(dim=1)
        error = g.std(dim=0) / math.sqrt(len(g))
        return float(((g.mean(dim=0) - weight * dp) / error).abs().max())

    for rule in (TRL_G, TRLRule("rloo"), sign_balance):
        w = float(audit_rule(rule, 8).weight(p))
        assert worst_z(rule, w) < 4.5
        assert worst_z(rule, 0.95 * w) > 8


def test_level_weights():
    """Three reward levels: ``sum_l W_l grad log P_l``; with two levels it is the scalar form again."""
    logits, reward = tabular([0.0, 0.5, 1.0, 0.5], seed=1)
    levels = [0.0, 0.5, 1.0]
    probs = torch.softmax(logits, dim=0)
    level_probs = torch.stack([probs[reward == v].sum() for v in levels])
    weights = implied_level_weights(TRL_G, 4, levels, level_probs.tolist())
    potential = (torch.tensor(weights) * level_probs.log()).sum()
    torch.testing.assert_close(
        torch.autograd.grad(potential, logits, retain_graph=True)[0], exact_update(TRL_G, logits, reward, 4)
    )
    p = 0.3
    fail, success = implied_level_weights(TRL_G, 6, (0.0, 1.0), (1 - p, p))
    assert success / p - fail / (1 - p) == pytest.approx(float(audit_rule(TRL_G, 6).weight(p)))
    with pytest.raises(NotAScalarObjectiveError, match="batch-coupled"):
        implied_level_weights(in_batch_mean, 3, levels, [0.2, 0.3, 0.5])
    with pytest.raises(ValueError, match="sum to 1"):
        implied_level_weights(TRL_G, 3, levels, [0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="exceed the limit"):
        implied_level_weights(TRL_G, 8, levels, [0.2, 0.3, 0.5])


# ================================================================================== gradient mass
def test_gradient_mass_on_a_pass_rate_histogram():
    """Against a direct sum over prompts, bins of arXiv:2607.00152 (extreme: below 0.1 or above 0.9)."""
    k = np.random.default_rng(0).binomial(64, np.random.default_rng(1).beta(0.5, 0.5, size=400))
    rates = np.concatenate([k / 64, [0.0, 1.0, 0.1, 0.4, 0.6, 0.9]])
    size = 8
    mass = audit_rule(population_std, size).gradient_mass(rates)

    def expected_grad(p):  # Proposition 2 of the paper, times G for the sum form
        return sum(
            math.comb(size, j) * p**j * (1 - p) ** (size - j) * math.sqrt(j * (size - j))
            for j in range(size + 1)
        )

    own, rloo = [expected_grad(p) for p in rates], [p * (1 - p) for p in rates]
    tests = [
        lambda p: p < 0.1,
        lambda p: 0.1 <= p < 0.4,
        lambda p: 0.4 <= p <= 0.6,
        lambda p: 0.6 < p <= 0.9,
        lambda p: p > 0.9,
    ]
    for shares, per_prompt in [
        (mass.mass_share, own),
        (mass.rloo_mass_share, rloo),
        (mass.prompt_share, [1.0] * len(rates)),
    ]:
        direct = [sum(m for m, p in zip(per_prompt, rates) if t(p)) / sum(per_prompt) for t in tests]
        np.testing.assert_allclose(shares, direct, rtol=1e-10)
    assert mass.num_prompts == 406 and len(DIFFICULTY_BINS) == len(tests)
    assert mass.gradient_scale == pytest.approx(sum(own) / (size * sum(rloo)))
    assert mass.silent_fraction == pytest.approx(np.mean(rates**size + (1 - rates) ** size))
    # Std normalisation moves mass to the extreme prompts; at matched rules nothing moves.
    assert mass.mass_share[0] + mass.mass_share[4] > mass.rloo_mass_share[0] + mass.rloo_mass_share[4]
    same = audit_rule(TRLRule("rloo"), size).gradient_mass(rates)
    np.testing.assert_allclose(same.mass_share, same.rloo_mass_share, rtol=1e-10)
    assert same.gradient_scale == pytest.approx(1.0)


def test_mass_of_a_rule_that_changes_sign():
    """Shares use the size of each prompt's mass, the scale keeps the sign (opposite prompts cancel)."""
    rule = audit_rule(lambda r: centred(r) * torch.sign(0.5 - r.mean(dim=1, keepdim=True)), 5)
    up, down = float(rule.mass(0.2)), float(rule.mass(0.7))
    assert up > 0 > down
    mass = rule.gradient_mass([0.2, 0.7])
    np.testing.assert_allclose(mass.mass_share, [0, up / (up - down), 0, -down / (up - down), 0], atol=1e-12)
    assert mass.gradient_scale == pytest.approx((up + down) / (5 * (0.16 + 0.21)))


def test_round_off_counts_as_silent():
    """0.1 is not exact in binary: the mean of equal rewards differs from them in the last bits."""
    values = (0.0, 0.1)
    assert bool((TRL_G(torch.full((1, 6), 0.1, dtype=torch.float64)) != 0).any())
    seen: set[float] = set()

    def watching(r):
        seen.update(r.view(-1).tolist())
        return centred(r)

    audit_rule(watching, 6, values=values)
    assert seen == set(values)  # the rule gets the float64 values, not their float32 roundings
    assert audit_rule(TRL_G, 6, values=values).silent == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def test_mass_rejects_unusable_pass_rates():
    audit = audit_rule(TRL_G, 4)
    for bad, message in [([], "zero"), ([0.0, 1.0], "zero"), ([0.5, 1.2], "0, 1"), ([math.nan], "0, 1")]:
        with pytest.raises(ValueError, match=message):
            audit.gradient_mass(bad)
    with pytest.raises(ValueError, match="0 < p < 1"):
        audit.weight([0.0, 0.5])
    assert audit.mass(0.0) == audit.mass(1.0) == 0.0


def test_report():
    report = audit_rule(TRLRule(), 8).to_dict([0.1, 0.5, 0.5])
    assert json.loads(json.dumps(report)) == report
    assert report["scope"].startswith("approximate") and report["objective_differs"] is True
    assert report["relative_weight"][report["p"].index(0.5)] == pytest.approx(1.0)
    text = audit_rule(TRLRule("rloo"), 8).summary()
    assert "relative to RLOO: 1.000" in text and "DIFFERS" not in text and "exact" in text
    assert "DIFFERS" in audit_rule(TRLRule(), 8).summary()
    # A rule whose weight vanishes at 1/2 is reported, not divided by zero.
    assert "w(0.5) = 0" in audit_rule(lambda r: r * (1 - 2 * r.flip(1)), 2).summary()


def test_other_reward_values():
    """The levels are what the rule sees: -1/+1 doubles a centred rule and leaves std scaling alone."""
    w = audit_rule(TRLRule("rloo"), 6, values=(-1.0, 1.0)).weight(P)
    np.testing.assert_allclose(w, 12.0, rtol=1e-11)
    for bad in [(1.0, 1.0), (0.0, math.inf)]:
        with pytest.raises(ValueError, match="two different finite"):
            audit_rule(TRL_G, 4, values=bad)


# ================================================================================== refusals
def drifting():
    calls = itertools.count()
    return lambda r: centred(r) * (1 + 0.1 * next(calls))


def catches_key_error(output):
    try:
        return output["tool_mask"].sum()
    except KeyError:
        return 1.0


@pytest.mark.parametrize(
    "rule, message",
    [
        (TRLRule(scale_rewards="batch"), "batch-coupled"),
        (TRLRule("rloo", normalize_advantages=True), "batch-coupled"),
        (in_batch_mean, "batch-coupled"),
        (lambda r: centred(r) + 1e-3 * (r.mean() - 0.5), "batch-coupled"),
        (previous_group, "batch-coupled"),
        (other_groups("mixed"), "batch-coupled"),
        (other_groups("correct"), "batch-coupled"),
        (other_groups("wrong"), "batch-coupled"),
        (lambda r: centred(r) * (1 + torch.rand_like(r)), "different advantages for the same"),
        (drifting(), "different advantages for the same"),
        (TRLRule(loss_type="grpo"), "its own length"),
        (TRLRule(loss_type="sapo"), "its own length"),
        (Shaper(lambda o, t: o["advantages"] * (o["advantages"].std() + 1)), "batch-coupled"),
        (Shaper(lambda o, t: o["advantages"] - 0.01 * lengths(o)), "completion length"),
        (Shaper(lambda o, t: o["advantages"] * (lengths(o) < 1000)), "completion length"),
        (Shaper(lambda o, t: o["advantages"] * (1 + 1e-3 * (lengths(o) < 1000))), "completion length"),
        (Shaper(lambda o, t: o["advantages"] * o["completion_ids"][:, 0]), "token ids"),
        (
            Shaper(lambda o, t: o["advantages"][:, None] * o["completion_mask"].cumsum(1)),
            "tokens of one rollout",
        ),
        (Shaper(lambda o, t: o["advantages"] + o["old_per_token_logps"].sum(1)), "old_per_token_logps"),
        (Shaper(lambda o, t: o["advantages"] * t.args.learning_rate), "trainer.args.*pass trainer="),
        (Shaper(lambda o, t: o["advantages"] * getattr(t, "gain", 1.0)), "looked for trainer.gain"),
        (Shaper(lambda o, t: o["advantages"] * getattr(t.model, "gain", 1.0)), "trainer.model.gain"),
        (Shaper(lambda o, t: o["advantages"] * hasattr(t.accelerator, "scaler")), "accelerator.scaler"),
        (Shaper(lambda o, t: o["advantages"] * (1 if o.get("tool_mask") is None else 9)), "'tool_mask'"),
        (Shaper(lambda o, t: o["advantages"] * (9 if "tool_mask" in o else 1)), "'tool_mask'"),
        (Shaper(lambda o, t: o["advantages"] * catches_key_error(o)), "'tool_mask'"),
        (Shaper(lambda o, t: o["advantages"] * o["num_items_in_batch"]), "completion length"),
        (PrivateNoise(torch.Generator().manual_seed(0)), "reseeded"),
        (PrivateNoise(np.random.default_rng(0)), "reseeded"),
        (PrivateNoise(np.random.RandomState(0)), "reseeded"),
        (PrivateNoise(random.Random(0)), "reseeded"),
    ],
)
def test_refuses_rules_outside_the_identity(rule, message):
    if isinstance(rule, AdvantageShaper):
        rule = ShaperRule([rule], TRL_G)
    with pytest.raises(NotAScalarObjectiveError, match=message):
        audit_rule(rule, 4)


def test_refusals_are_not_vacuous():
    """The nearest legal neighbours of the refused rules pass and give the weight of the base rule."""
    reference = audit_rule(TRL_G, 4).weight(P)
    legal = [
        Shaper(lambda o, t: o["advantages"] * (o["advantages"].std() * 0 + 1)),
        Shaper(lambda o, t: o["advantages"] * (lengths(o) > 0)),
        Shaper(lambda o, t: o["advantages"][:, None] * o["completion_mask"]),  # one value per rollout
        Shaper(lambda o, t: o["advantages"] * t.num_generations / 4),
        Shaper(lambda o, t: o["advantages"] * ("num_items_in_batch" in o)),  # TRL always provides it
        Shaper(lambda o, t: o["advantages"] * (o.get("advantages") is not None)),
        PrivateNoise(torch.Generator().manual_seed(0), size=0.0),  # owns a generator, but is not random
        PrivateNoise(np.random.default_rng(0), size=0.0),
    ]
    for shaper in legal:
        np.testing.assert_allclose(audit_rule(ShaperRule([shaper], TRL_G), 4).weight(P), reference, rtol=1e-6)


def test_invalid_rules_raise():
    for rule, message in [
        (lambda r: r[:, :1], "must map"),
        (lambda r: r / r.sum(dim=1, keepdim=True), "non-finite"),
        (torch.zeros_like, "zero advantages"),
    ]:
        with pytest.raises(ValueError, match=message):
            audit_rule(rule, 4)
    with pytest.raises(ValueError, match="at least 2"):
        audit_rule(centred, 1)
    with pytest.raises(ValueError, match="scale_rewards"):
        TRLRule(scale_rewards="global")
    with pytest.raises(ValueError, match="RLOO only"):
        TRLRule(reward_clip_range=(0.0, 1.0))
    with pytest.raises(ValueError, match="loss normaliser"):
        TRLRule(loss_type="other")
    wide = Shaper(lambda o, t: o["advantages"][:, None] * o["completion_mask"])
    with pytest.raises(ValueError, match="returned shape"):  # RLOO's loss takes one value per row
        audit_rule(ShaperRule([wide], TRLRule("rloo")), 4)


def test_audit_leaves_rng_and_shaper_state_alone():
    shaper = RunningBaseline()
    torch.manual_seed(5)
    before = torch.random.get_rng_state()
    with pytest.raises(NotAScalarObjectiveError):
        audit_rule(lambda r: centred(r) * torch.rand(1).item(), 4)
    audit = audit_rule(ShaperRule([shaper]), 6)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert (shaper.mean, shaper.calls) == (0.4, 0)
    np.testing.assert_allclose(audit.weight(P), 6.0, rtol=1e-6)  # a predictable baseline: w = G


# ================================================================================== real TRL trainers
@pytest.fixture(autouse=True)
def _single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def make_trainer(tokenizer, tmp_path, *, algorithm="grpo", rewards=None, **kw):
    extra = {k: kw.pop(k) for k in ("reward_transforms", "advantage_shapers") if k in kw}
    args = {
        "per_device_train_batch_size": 4,
        "num_generations": 4,
        "max_completion_length": 4,
        "max_steps": 1,
        **({"beta": 0.0} if algorithm == "rloo" else {"loss_type": "dr_grpo"}),
        **kw,
    }
    exp = ExperimentConfig(
        study_id="objective_audit_test",
        model=ModelSpec(name_or_path="tiny-llama-in-memory"),
        data=DataSpec(name="synthetic"),
        trainer=TrainerSpec(algorithm=algorithm, args=args),
        seed=0,
        output_dir=str(tmp_path),
        run_name="run",
    )
    return build_run(
        exp,
        train_dataset=Dataset.from_list([{"prompt": f"{a}+{a}="} for a in range(8)]),
        model=build_tiny_llama(len(tokenizer), seed=0),
        processing_class=tokenizer,
        reward_funcs=rewards or (lambda completions, **k: [1.0] * len(completions)),
        **extra,
    ).trainer


ROWS = torch.tensor(
    [[1, 0, 0, 0], [1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 0]], dtype=torch.float64
)


def real_advantages(trainer):
    """TRL's own generation and scoring on ``ROWS`` (planted through the reward function)."""
    trainer.model.train()
    prompts = [{"prompt": f"{g}+1="} for g in range(len(ROWS)) for _ in range(ROWS.shape[1])]
    return trainer._generate_and_score_completions(prompts)["advantages"].view(ROWS.shape)


def planted(completions, **kwargs):
    return ROWS.reshape(-1).tolist()


@pytest.mark.parametrize("weight", [1.0, 0.3])
@pytest.mark.parametrize(
    "rule, args",
    [
        (TRLRule(), {"scale_rewards": "group"}),
        (TRLRule(scale_rewards="batch"), {"scale_rewards": "batch"}),
        (TRLRule(scale_rewards="none"), {"scale_rewards": "none"}),
        (TRLRule("rloo"), {"algorithm": "rloo"}),
        (TRLRule("rloo", normalize_advantages=True), {"algorithm": "rloo", "normalize_advantages": True}),
    ],
)
def test_trl_rule_is_bit_identical_to_trl(tokenizer, tmp_path, rule, args, weight):
    trainer = make_trainer(tokenizer, tmp_path, rewards=planted, reward_weights=[weight], **args)
    assert torch.equal(replace(rule, reward_weight=weight)(ROWS.float()), real_advantages(trainer))


def test_clipped_rule_is_bit_identical_to_trl(tokenizer, tmp_path):
    clip = {"reward_weights": [0.5], "reward_clip_range": (0.1, 0.3)}
    trainer = make_trainer(tokenizer, tmp_path, algorithm="rloo", rewards=planted, **clip)
    rule = TRLRule("rloo", reward_weight=0.5, reward_clip_range=(0.1, 0.3))
    assert torch.equal(rule(ROWS.float()), real_advantages(trainer))
    np.testing.assert_allclose(audit_trainer(trainer).weight(P), 0.2 * 4, rtol=1e-11)


@pytest.mark.parametrize("algorithm", ["grpo", "rloo"])
def test_shapers_behave_as_in_a_real_trainer(tokenizer, tmp_path, algorithm):
    """The stand-in trainer gives a stateful baseline plus a modifier the same inputs as the real one."""
    baseline = RunningBaseline()
    shapers = [baseline, HalveSignal()]
    trainer = make_trainer(
        tokenizer, tmp_path, algorithm=algorithm, rewards=planted, advantage_shapers=shapers
    )
    rule = ShaperRule(shapers, TRLRule(algorithm, loss_type="dr_grpo"))
    predicted = rule(ROWS)
    audit = audit_trainer(trainer)
    assert baseline.calls == 0 and dict(trainer._metrics["train"]) == {}
    real = real_advantages(trainer)
    assert baseline.calls == 1
    torch.testing.assert_close(predicted, real)
    assert not torch.allclose(real, TRLRule(algorithm)(ROWS).to(real))  # the shapers did something
    np.testing.assert_allclose(audit.weight(P), audit_rule(rule, 4).weight(P), rtol=1e-12)
    # 0.5 (r - 0.4) on every row: w = G / 2.
    np.testing.assert_allclose(audit.weight(P), 2.0, rtol=1e-6)


class ReadsEverything(AdvantageShaper):
    """Its advantages encode every input: raw and final reward, first signal, settings, single-process ops."""

    name = "reads_everything"

    def __call__(self, output, trainer):
        ctx = trainer.shaper_context
        raw = (ctx.rewards_per_func * trainer.reward_weights).sum(1)[ctx.local_slice]
        final, one = ctx.rewards[ctx.local_slice], torch.ones(())
        settings = (
            100.0 * ["group", "none", None].index(ctx.scale_rewards)
            + 1000.0 * ["constant", "batch_tokens"].index(ctx.loss_reduction)
            + 10000.0 * [None, "sum_then_normalize"].index(ctx.aggregation)
            + 7.0 * (ctx.algorithm == "grpo" and "num_items_in_batch" in output)
        )
        gain = trainer.accelerator.reduce(one, reduction="sum") + trainer.accelerator.gather_for_metrics(one)
        value = gain * (raw + 3 * final) + 10.0 * trainer.trl_advantage_signal
        return ShapedAdvantages((value * (1 + settings)).to(output["advantages"].dtype))


@pytest.mark.parametrize(
    "args, base, weight",
    [
        ({"reward_weights": [0.5]}, TRLRule(loss_type="dr_grpo"), 0.5),
        ({"scale_rewards": "none", "loss_type": "dapo"}, TRLRule(scale_rewards="none"), 1.0),
        ({"algorithm": "rloo", "reward_clip_range": (-1.0, 0.25)}, TRLRule("rloo"), 1.0),
    ],
)
def test_context_fields_match_a_real_trainer(tokenizer, tmp_path, args, base, weight):
    """Raw rewards stay raw in ``rewards_per_func``; settings and the first signal are the trainer's."""
    shapers = [ReadsEverything()]
    trainer = make_trainer(tokenizer, tmp_path, rewards=planted, advantage_shapers=shapers, **args)
    clip = args.get("reward_clip_range")
    base = replace(base, reward_weight=weight, reward_clip_range=clip)
    rule = ShaperRule(shapers, base, trainer=trainer)
    real = real_advantages(trainer)
    torch.testing.assert_close(rule(ROWS), real, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(audit_trainer(trainer).weight(P), audit_rule(rule, 4).weight(P), rtol=1e-12)


def test_weight_of_a_shaper_that_reads_raw_rewards(tokenizer, tmp_path):
    """``weight * raw - constant`` is a fixed baseline, so ``w = weight * G``."""
    fixed = Shaper(lambda o, t: (t.shaper_context.rewards_per_func * t.reward_weights).sum(1) - 0.1)
    trainer = make_trainer(tokenizer, tmp_path, reward_weights=[0.5], advantage_shapers=[fixed])
    np.testing.assert_allclose(audit_trainer(trainer).weight(P), 0.5 * 4, rtol=1e-6)


def test_gradient_scale_is_a_learning_rate_factor_for_sgd_only(tokenizer, tmp_path):
    """Four times the advantages: four times the SGD step, and practically the same AdamW step."""
    steps = {}
    for optim, factor in itertools.product(("sgd", "adamw_torch"), (1.0, 4.0)):
        trainer = make_trainer(
            tokenizer,
            tmp_path / f"{optim}{factor}",
            rewards=lambda completions, **k: [float(i % 2) for i in range(len(completions))],
            advantage_shapers=[Shaper(lambda o, t, f=factor: o["advantages"] * f)],
            optim=optim,
            learning_rate=1e-3,
            max_grad_norm=0.0,
        )
        scale = audit_trainer(trainer).gradient_mass([0.5]).gradient_scale
        before = torch.cat([p.detach().flatten().clone() for p in trainer.model.parameters()])
        trainer.train()
        after = torch.cat([p.detach().flatten() for p in trainer.model.parameters()])
        steps[optim, factor] = scale, float((after - before).norm())
    for optim, expected in (("sgd", 4.0), ("adamw_torch", 1.0)):
        (small, short), (large, long) = steps[optim, 1.0], steps[optim, 4.0]
        assert large / small == pytest.approx(4.0) and short > 0
        assert long / short == pytest.approx(expected, rel=0.01)


def test_audit_trainer_reads_the_configuration(tokenizer, tmp_path):
    trainer = make_trainer(tokenizer, tmp_path, scale_rewards="none", reward_weights=[0.5], loss_type="dapo")
    audit = audit_trainer(trainer)
    np.testing.assert_allclose(audit.weight(P), 0.5 * 3, rtol=1e-11)
    assert audit.scope.startswith("approximate")
    clipped = make_trainer(tokenizer, tmp_path, algorithm="rloo", reward_clip_range=(-1.0, 0.25))
    np.testing.assert_allclose(audit_trainer(clipped).weight(P), 0.25 * 4, rtol=1e-11)
    # A shaper may read settings from the trainer it will run in.
    scaled = Shaper(lambda o, t: o["advantages"] * t.args.num_generations)
    trainer = make_trainer(tokenizer, tmp_path, scale_rewards="none", advantage_shapers=[scaled])
    np.testing.assert_allclose(audit_trainer(trainer).weight(P), 4 * 3, rtol=1e-6)
    with pytest.raises(TypeError, match="ResearchRL"):
        audit_trainer(object())


class Identity(RewardTransform):
    def __call__(self, rewards_per_func, ctx):
        return rewards_per_func


@pytest.mark.parametrize(
    "args, message",
    [
        ({"scale_rewards": "batch"}, "batch-coupled"),
        ({"algorithm": "rloo", "normalize_advantages": True}, "batch-coupled"),
        ({"multi_objective_aggregation": "normalize_then_sum"}, "normalize_then_sum"),
        ({"loss_type": "grpo"}, "its own length"),
        ({"entropy_coef": 0.01}, "entropy bonus"),
        ({"rewards": [planted, planted]}, "2 reward functions"),
        ({"reward_transforms": [Identity()]}, "reward_transforms"),
        ({"mask_truncated_completions": True}, "mask_truncated_completions"),
        ({"num_iterations": 2}, "more than one update"),
        ({"steps_per_generation": 2}, "more than one update"),
        ({"steps_per_generation": 2, "gradient_accumulation_steps": 3}, "more than one update"),
        ({"top_p": 0.9}, "top_p"),
        ({"top_k": 50}, "top_p"),
        ({"min_p": 0.1}, "top_p"),
        ({"top_k": None}, "'top_k': 50"),  # transformers' default takes over
        ({"repetition_penalty": 1.1}, "repetition_penalty"),
        ({"generation_kwargs": {"no_repeat_ngram_size": 3}}, "generation_kwargs"),
        ({"top_entropy_quantile": 0.2}, "top_entropy_quantile"),
    ],
)
def test_audit_trainer_refuses_settings(tokenizer, tmp_path, args, message):
    with pytest.raises(NotAScalarObjectiveError, match=message):
        audit_trainer(make_trainer(tokenizer, tmp_path, **args))


def used_processors(trainer):
    """Names of the logits processors that transformers applies while TRL generates."""
    seen: set[str] = set()
    build = trainer.model._get_logits_processor

    def spy(*args, **kwargs):
        processors = build(*args, **kwargs)
        seen.update(type(p).__name__ for p in processors)
        return processors

    trainer.model._get_logits_processor = spy
    trainer._generate_and_score_completions([{"prompt": "1+1="}] * 4)
    return seen


@pytest.mark.parametrize(
    "name, value, processor",
    [
        ("min_p", 0.5, "MinPLogitsWarper"),
        ("typical_p", 0.5, "TypicalLogitsWarper"),
        ("no_repeat_ngram_size", 1, "NoRepeatNGramLogitsProcessor"),
        ("suppress_tokens", [5], "SuppressTokensLogitsProcessor"),
        ("top_p", 0.5, None),  # TRL sets these itself: the model's values are not used
        ("top_k", 3, None),
        ("repetition_penalty", 2.0, None),
    ],
)
def test_sampler_settings_of_the_model(tokenizer, tmp_path, name, value, processor):
    """Refused exactly when transformers' own list of logits processors is not empty."""
    trainer = make_trainer(tokenizer, tmp_path)
    setattr(trainer.model.generation_config, name, value)
    assert used_processors(trainer) == ({processor} if processor else set())
    if processor is None:
        audit_trainer(trainer)
        return
    with pytest.raises(NotAScalarObjectiveError, match=f"generation_config.*'{name}'"):
        audit_trainer(trainer)
    trainer.rollout_func = lambda *args: None  # generates outside transformers
    audit_trainer(trainer)


def test_top_k_none_means_fifty(tokenizer, tmp_path):
    assert used_processors(make_trainer(tokenizer, tmp_path, top_k=None)) == {"TopKLogitsWarper"}
    assert used_processors(make_trainer(tokenizer, tmp_path)) == set()


def test_audit_trainer_accepts_the_neighbouring_settings(tokenizer, tmp_path):
    """Accumulating whole generation batches into one update is on-policy; temperature is in the loss."""
    for accumulate in (2, 4):
        trainer = make_trainer(
            tokenizer,
            tmp_path / str(accumulate),
            steps_per_generation=2,
            gradient_accumulation_steps=accumulate,
            temperature=0.7,
        )
        assert audit_trainer(trainer).objective_differs()
    # Settings that need a reference model or vLLM to construct: planted on the finished trainer.
    trainer.beta = 0.1
    with pytest.raises(NotAScalarObjectiveError, match="KL"):
        audit_trainer(trainer)
    trainer.beta, trainer.use_vllm, trainer.vllm_importance_sampling_correction = 0.0, True, True
    with pytest.raises(NotAScalarObjectiveError, match="importance"):
        audit_trainer(trainer)
    rloo = make_trainer(tokenizer, tmp_path, algorithm="rloo")
    assert not audit_trainer(rloo).objective_differs()
    rloo.beta = 0.05
    with pytest.raises(NotAScalarObjectiveError, match="log-probabilities into the reward"):
        audit_trainer(rloo)


@pytest.mark.parametrize("algorithm, loss_type", [("rloo", None), ("grpo", "dr_grpo"), ("grpo", "luspo"),
                                                  ("grpo", "dapo"), ("grpo", "grpo")])  # fmt: skip
def test_scope_against_trls_own_loss(tokenizer, tmp_path, algorithm, loss_type):
    """Expected gradient of TRL's real loss for a policy with answers of 1, 3 and 2 tokens.

    It is ``w(p) grad p`` up to the constant normaliser where the audit says "exact", and has another direction
    where it says "approximate" (one group only) or refuses.
    """
    # luspo sums tokens when the importance ratio is per sequence, as TRL recommends for it.
    level = {"importance_sampling_level": "sequence"} if loss_type == "luspo" else {}
    trainer = make_trainer(
        tokenizer, tmp_path, algorithm=algorithm, **({"loss_type": loss_type} if loss_type else {}), **level
    )
    trainer.model.train()
    trainer.current_gradient_accumulation_steps = 1
    rule = TRLRule(algorithm, loss_type=loss_type or "dapo")
    logits, reward = tabular([1.0, 1.0, 0.0])
    size, answer_length = 4, torch.tensor([1, 3, 2])
    logp = torch.log_softmax(logits, dim=0)
    total = torch.zeros(3, dtype=torch.float64)
    for answers in itertools.product(range(3), repeat=size):
        idx = torch.tensor(answers)
        mask = (torch.arange(4) < answer_length[idx].unsqueeze(1)).long()
        # The first token chooses the answer, the rest is deterministic.
        token_logps = torch.cat([logp[idx].unsqueeze(1), torch.zeros(size, 3)], dim=1)
        trainer._get_per_token_logps_and_entropies = lambda *a, lp=token_logps, **k: (lp, lp.detach(), None)
        ids = torch.ones(size, 4, dtype=torch.long)
        inputs = {
            "prompt_ids": ids,
            "prompt_mask": ids,
            "completion_ids": ids,
            "completion_mask": mask,
            "advantages": rule(reward[idx].unsqueeze(0))[0],
            "num_items_in_batch": mask.sum(),
            "old_logps": (token_logps * mask).sum(1).detach(),
        }
        loss = trainer._compute_loss(trainer.model, inputs)
        chance = logp[idx].sum().exp().detach()
        total -= chance * torch.autograd.grad(loss, logits, retain_graph=True)[0]
    p, dp = grad_p(logits, reward)
    cosine = float(torch.cosine_similarity(total, dp, dim=0))
    if loss_type == "grpo":
        assert cosine < 0.999
        with pytest.raises(NotAScalarObjectiveError):
            audit_rule(rule, size)
        return
    audit = audit_rule(rule, size)
    assert (cosine > 1 - 1e-9) == audit.scope.startswith("exact")
    if audit.scope.startswith("exact"):
        normaliser = size * (trainer.max_completion_length if loss_type == "dr_grpo" else 1)
        torch.testing.assert_close(total * normaliser, float(audit.weight(p)) * dp, rtol=1e-9, atol=1e-12)
