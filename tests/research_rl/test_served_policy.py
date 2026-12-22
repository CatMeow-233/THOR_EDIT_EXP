"""Served bf16 policy: lag diagnostics, draw-once dither (2611.39082) and hashed export.

References are independent of the implementation: the real CPU bf16 autocast, exhaustive
enumeration of bf16 bit patterns, exact cell probabilities, TRL runs. Nothing here says anything
about model quality.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import math
import warnings
from fractions import Fraction

import pytest
import torch
from datasets import Dataset
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    LlamaForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

from research_rl.frontier import served_policy
from research_rl.frontier.served_policy import (
    DITHER_KEY,
    EXPORT_MANIFEST,
    ServedDitherCallback,
    ServedLagCallback,
    ServedLagProbe,
    dither,
    dither_linear_parameters,
    dither_record,
    export_served,
    hidden_ratio_stats,
    linear_parameters,
    realised_share,
    served_change_frac,
    served_state_dict,
    unclassified_parameters,
    verify_export,
)
from research_rl.models.model_interface import snapshot
from research_rl.models.parameter_mask import MaskError, ParameterMask
from research_rl.models.tiny import build_tiny_llama, tiny_llama_config
from research_rl.optim import (
    HookedOptimizer,
    MaskRule,
    P2PriorRule,
    TaskVector,
    optimizer_wrapper,
)
from research_rl.trainers.base import research_trainer_class

BF16 = torch.bfloat16
IDS = torch.arange(4, 20).reshape(2, 8)


def grid_llama(vocab=40, seed=0, **overrides):
    """Tiny fp32 Llama whose parameters lie on the bf16 grid, like a released bf16 checkpoint."""
    model = build_tiny_llama(vocab, seed=seed, **overrides)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(BF16))
    return model


def autocast_logits(model):
    with torch.autocast("cpu", dtype=BF16):
        return model(IDS).logits


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# ----------------------------------------------------------------------------- which parameters
def tiny_gpt2():
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=32, n_layer=2, n_head=4)).eval()


def tiny_mixtral():
    torch.manual_seed(0)
    config = MixtralConfig(
        vocab_size=40,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
    )
    return MixtralForCausalLM(config).eval()


@torch.no_grad()
def rounded_by_autocast(model) -> set[str]:
    """Brute force: autocast rounds p if and only if rounding p beforehand does not change the logits."""
    for p in model.parameters():
        if p.ndim == 1:  # biases and norms start on the bf16 grid
            p.add_(torch.randn(p.shape, generator=gen(1)) * 0.1)
    reference, names = autocast_logits(model), set()
    for n, p in model.named_parameters():
        saved = p.clone()
        p.copy_(p.to(BF16))
        assert not torch.equal(p, saved), n
        if torch.equal(autocast_logits(model), reference):
            names.add(n)
        p.copy_(saved)
    return names


def test_linear_parameters_are_exactly_what_autocast_rounds():
    config = tiny_llama_config(40)
    config.attention_bias = True
    torch.manual_seed(0)
    llama = LlamaForCausalLM(config)  # off the bf16 grid, Linear biases included
    rounded = rounded_by_autocast(llama)
    assert rounded == set(linear_parameters(llama)) and not unclassified_parameters(llama)
    assert any(n.endswith("bias") for n in rounded) and len(rounded) < len(list(llama.parameters()))

    gpt2 = tiny_gpt2()  # Conv1D weights and biases; the tied wte/lm_head is also read by the embedding
    assert rounded_by_autocast(gpt2) == set(linear_parameters(gpt2)) - {"transformer.wte.weight"}
    assert "transformer.h.0.attn.c_attn.weight" in linear_parameters(gpt2) and not unclassified_parameters(
        gpt2
    )


def test_rounded_weights_outside_linear_modules_are_reported():
    model = tiny_mixtral()
    missed = rounded_by_autocast(model) - set(linear_parameters(model))
    assert "model.layers.0.mlp.gate.weight" in missed  # the router: F.linear on a raw parameter
    assert missed <= set(unclassified_parameters(model))
    with pytest.warns(UserWarning, match="are not dithered.*mlp.gate.weight"):
        record = dither_linear_parameters(model)
    assert record["unclassified"] == list(unclassified_parameters(model))
    with pytest.warns(UserWarning, match="are not probed.*mlp.gate.weight"):
        probe = ServedLagProbe(model)
    count = sum(p.numel() for p in unclassified_parameters(model).values())
    assert probe.unclassified_frac == pytest.approx(count / sum(p.numel() for p in model.parameters()))
    with warnings.catch_warnings():  # null cases: nothing is left out
        warnings.simplefilter("error")
        assert ServedLagProbe(model, scope="all").unclassified_frac == 0
        assert dither_linear_parameters(grid_llama())["unclassified"] == []
        assert ServedLagProbe(grid_llama()).unclassified_frac == 0
        for n, p in model.named_parameters():
            p.requires_grad_("q_proj" in n)  # frozen weights do not lag
        assert unclassified_parameters(model) == {}


def test_sharded_linear_weights_are_refused():
    model = nn.Sequential(nn.Linear(4, 4))
    assert set(linear_parameters(model)) == {"0.weight", "0.bias"}
    model[0].weight = nn.Parameter(torch.empty(0))  # what ZeRO-3 leaves behind
    with pytest.raises(ValueError, match="sharded"):
        linear_parameters(model)
    linear = nn.Linear(4, 4)
    vars(linear.weight)["placements"] = ()  # an FSDP2 DTensor has this attribute and the full shape
    with pytest.raises(ValueError, match="sharded"):
        linear_parameters(linear)


# -------------------------------------------------------------------------------------- dither
def all_bf16_values() -> torch.Tensor:
    return torch.arange(-(1 << 15), 1 << 15, dtype=torch.int32).to(torch.int16).view(BF16).float()


def changed_after_rounding(offset_rule) -> int:
    w = all_bf16_values()
    w = w[torch.isfinite(w)]
    return sum(int((offset_rule(w, gen(s)).to(BF16).float() != w).sum()) for s in range(8))


def test_first_served_value_is_the_checkpoint_for_every_bf16_number():
    assert changed_after_rounding(dither) == 0

    def paper_formula_without_power_of_two_rule(w, g):
        s = torch.exp2(torch.floor(torch.log2(w.abs())) - 7)
        return torch.where(w == 0, w, w + (torch.rand(w.shape, generator=g) - 0.5) * s)

    assert changed_after_rounding(paper_formula_without_power_of_two_rule) > 100  # the check can fail


def test_rounding_ties_are_never_drawn():
    """The extreme offsets, not just typical ones: odd and even mantissas, ordinary and power of two."""
    for value in (1.0, 1.0078125, -1.0078125, 1.015625, 2.0**-126):
        w = torch.full((1 << 21,), value)
        out = dither(w, gen(3))
        offsets = (out.view(torch.int32) - w.view(torch.int32)).unique()
        assert offsets.min() == -32767 and offsets.max() == 32767
        assert torch.equal(out.to(BF16).float(), w)


def test_dither_keeps_zeros_specials_and_sub_bf16_values_bit_exact():
    specials = torch.tensor([0.0, -0.0, math.inf, -math.inf, math.nan, 1e-42, -1e-42, 0.5])
    out = dither(specials, gen(0))
    same = out.view(torch.int32) == specials.view(torch.int32)
    assert same.tolist() == [True] * 7 + [False]
    many = torch.tensor([1e-42, -1e-42, 9.1e-41]).repeat(1000)  # below the smallest bf16 number, 9.2e-41
    assert torch.equal(dither(many, gen(0)), many)
    biggest = torch.full((1000,), torch.finfo(torch.float32).max)
    assert torch.isfinite(dither(biggest, gen(0))).all()
    with pytest.raises(ValueError, match="float32"):
        dither(specials.to(BF16))


@pytest.mark.parametrize("w", [1.5, -0.328125, 1.0, -0.25])  # the last two are powers of two
@pytest.mark.parametrize("towards_zero", [False, True])
@pytest.mark.parametrize("cells", [Fraction(1, 100), Fraction(3, 8)])
def test_served_value_has_the_stochastic_rounding_law(w, towards_zero, cells):
    """P(served value moved to the neighbour) = |d| / gap for a fixed update d, both ways."""
    n = 1 << 20
    bits = torch.tensor(w, dtype=BF16).view(torch.int16) + (-1 if towards_zero else 1)
    neighbour = bits.to(torch.int16).view(BF16).float()
    d = (float(neighbour) - w) * float(cells)
    served = (dither(torch.full((n,), w), gen(5)) + d).to(BF16).float()
    assert set(served.unique().tolist()) == {w, float(neighbour)}
    p, freq = float(cells), float((served == neighbour).double().mean())
    assert abs(freq - p) < 5 * math.sqrt(p * (1 - p) / n)
    assert abs(float((served.double() - w).mean()) - d) < 5 * abs(float(neighbour) - w) / math.sqrt(n)
    nearest = (torch.tensor(w) + d).to(BF16).float()
    assert nearest == w  # round-to-nearest hides the same update completely


@pytest.mark.parametrize("w", [1.5, 1.0, -0.25, 1.0078125, -1.5078125])
@pytest.mark.parametrize("k", [1, 2, 10, 655, 30000])
def test_exact_probability_over_all_offsets(monkeypatch, w, k):
    """The documented law, with every possible offset once instead of random draws."""
    everything = torch.arange(-32767, 32768, dtype=torch.int32)
    monkeypatch.setattr(torch, "randint", lambda *a, **kw: everything)
    dithered = dither(torch.full((65535,), w))
    monkeypatch.undo()
    assert dithered.unique().numel() == 65535
    even = int(torch.tensor(w, dtype=BF16).view(torch.int16)) % 2 == 0
    for direction in (1, -1):  # an update of k lattice units away from zero and toward zero
        served = (dithered.view(torch.int32) + direction * k).view(torch.float32).to(BF16).float()
        assert int((served != w).sum()) == (k - 1 if even else k)


def test_realised_share_after_small_adamw_steps():
    def run(prepare):
        w = (torch.randn(300, 300, generator=gen(0)) * 0.05).to(BF16).float()
        model = nn.Linear(300, 300, bias=False)
        model.weight.data = w.clone()
        prepare(model)
        assert torch.equal(model.weight.to(BF16).float(), w)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.0)
        probe, m0 = ServedLagProbe(model), model.weight.detach().clone()
        for _ in range(20):
            model.weight.grad = torch.ones_like(w)
            opt.step()
        m = model.weight.detach()
        by_hand = (
            ((m.to(BF16).double() - w) * (m.double() - m0)).sum() / (m.double() - m0).pow(2).sum()
        ).item()
        measured = probe.measure()["realised_share"]
        assert measured == pytest.approx(by_hand, rel=1e-12)
        return measured

    assert run(lambda model: None) < 0.5
    assert 0.9 < run(lambda model: dither_linear_parameters(model, seed=1)) < 1.1


def test_autocast_forward_and_gradient_are_those_of_the_served_copy():
    model = grid_llama()
    base = autocast_logits(model)
    dither_linear_parameters(model, seed=2)
    assert torch.equal(autocast_logits(model), base)  # q_0 is the checkpoint
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1e-4 * torch.randn(p.shape, generator=gen(9)))
    served = copy.deepcopy(model)
    with torch.no_grad():
        for p in linear_parameters(served).values():
            p.copy_(p.to(BF16))

    def loss_and_grads(m, autocast=True):
        m.zero_grad()
        with torch.autocast("cpu", dtype=BF16, enabled=autocast):
            loss = m(IDS, labels=IDS).loss
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters()}

    loss_m, grads_m = loss_and_grads(model)
    loss_q, grads_q = loss_and_grads(served)
    assert torch.equal(loss_m, loss_q) and all(torch.equal(g, grads_q[n]) for n, g in grads_m.items())
    # Without autocast the two weight sets are different models, so the equality above is not trivial.
    assert not torch.equal(loss_and_grads(model, False)[0], loss_and_grads(served, False)[0])


def test_dither_skips_non_linear_frozen_masked_and_zero_elements():
    model = grid_llama()
    params = dict(model.named_parameters())
    q_proj, k_proj = "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight"
    gate = "model.layers.0.mlp.gate_proj.weight"
    params[k_proj].requires_grad_(False)
    with torch.no_grad():
        params[q_proj][0] = 0.0
    m = torch.ones_like(params[gate], dtype=torch.bool)
    m[8:] = False
    before = snapshot(model)
    record = dither_linear_parameters(model, seed=0, mask=ParameterMask({gate: m}))
    changed = {n: p.detach() != before[n] for n, p in params.items()}
    touched = {n for n, c in changed.items() if c.any()}
    assert touched == set(linear_parameters(model)) and k_proj not in touched
    assert not any("norm" in n or "embed" in n for n in touched)
    assert not changed[q_proj][0].any() and changed[q_proj][1:].double().mean() > 0.99
    assert not changed[gate][8:].any() and changed[gate][:8].double().mean() > 0.99
    assert record["elements"] == sum(int(c.sum()) for c in changed.values())
    assert record["served_changed"] == 0 and record["parameters"] == len(touched)
    json.dumps(record)


def test_wrong_masks_and_models_without_targets_are_refused_before_any_write():
    model = grid_llama()
    before = snapshot(model)
    for bad in (
        {"nope": torch.ones(2, dtype=torch.bool)},
        {"lm_head.weight": torch.ones(2, dtype=torch.bool)},
    ):
        with pytest.raises(MaskError):
            dither_linear_parameters(model, mask=ParameterMask(bad))
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert dither_record(model) is None
    with pytest.raises(ValueError, match="nothing to dither"):
        dither_linear_parameters(grid_llama().to(BF16))


def test_seed_and_position_determine_the_draw_and_global_rng_is_untouched():
    a, b, c = grid_llama(), grid_llama(), grid_llama()
    dict(c.named_parameters())["model.layers.0.self_attn.q_proj.weight"].requires_grad_(False)
    state = torch.get_rng_state()
    ra, rb = dither_linear_parameters(a, 0), dither_linear_parameters(b, 1)
    assert torch.equal(torch.get_rng_state(), state)
    dither_linear_parameters(c, 0)
    assert ra["sha256"] != rb["sha256"]
    # Freezing one parameter does not shift the draws of the others.
    assert torch.equal(a.lm_head.weight, c.lm_head.weight) and not torch.equal(
        a.lm_head.weight, b.lm_head.weight
    )


def test_draws_of_different_parameters_are_independent(monkeypatch):
    def worst_correlation():
        model = grid_llama()
        before = snapshot(model)
        dither_linear_parameters(model)
        noise = [  # integer offsets: a float difference would also carry the random sign of the weight
            (p.detach().view(torch.int32) - before[n].view(torch.int32)).flatten()[:2000].double()
            for n, p in linear_parameters(model).items()
            if p.numel() >= 2000
        ]
        assert len(noise) >= 4
        return float((torch.corrcoef(torch.stack(noise)) - torch.eye(len(noise))).abs().max())

    limit = 5 / math.sqrt(2000)
    assert worst_correlation() < limit
    monkeypatch.setattr(served_policy, "rounding_generator", lambda seed, step, index: gen(seed))
    assert worst_correlation() > limit  # planted: one stream for all parameters


def test_dither_export_and_optimizer_steps_use_disjoint_streams(monkeypatch):
    streams: dict[str, set] = {"dither": set(), "export": set(), "optimizer": set()}
    current = "dither"
    original = optimizer_wrapper.rounding_generator

    def spy(seed, step, index, *args, **kwargs):
        streams[current].add((seed, step, index))
        return original(seed, step, index, *args, **kwargs)

    monkeypatch.setattr(served_policy, "rounding_generator", spy)
    monkeypatch.setattr(optimizer_wrapper, "rounding_generator", spy)
    dither_linear_parameters(grid_llama(), 0)
    current = "optimizer"
    model = grid_llama().to(BF16)
    opt = HookedOptimizer(
        torch.optim.AdamW(model.parameters(), lr=1e-5),
        model.named_parameters(),
        master_weights=True,
        write_rounding="stochastic",
    )
    for _ in range(3):
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
    current = "export"
    served_state_dict(model, "stochastic", optimizer=opt)
    assert all(len(s) > 5 for s in streams.values())
    assert {seed for s in streams.values() for seed, _, _ in s} == {0}  # the seeds do not separate them
    assert len(set.union(*streams.values())) == sum(len(s) for s in streams.values())


def test_tied_weight_is_dithered_once_and_reported():
    torch.manual_seed(0)
    config = tiny_llama_config(40)
    config.tie_word_embeddings = True
    model = LlamaForCausalLM(config)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(BF16))
    base = model.lm_head.weight.detach().clone()
    record = dither_linear_parameters(model)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert record["tied_outside_linear"] == ["model.embed_tokens.weight"]
    assert torch.equal(model.lm_head.weight.to(BF16).float(), base)  # two offsets would leave the cell
    assert dither_linear_parameters(grid_llama())["tied_outside_linear"] == []


def test_second_dither_is_refused_also_after_save_and_reload(tmp_path):
    model = grid_llama()
    assert dither_record(model) is None
    record = dither_linear_parameters(model, seed=4)
    with pytest.raises(RuntimeError, match="already dithered"):
        dither_linear_parameters(model, seed=4)
    model.save_pretrained(tmp_path / "m")
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path / "m")
    assert dither_record(reloaded) == record
    with pytest.raises(RuntimeError, match="already dithered"):
        dither_linear_parameters(reloaded)
    plain = nn.Sequential(nn.Linear(3, 3))  # no config: the flag sits on the module
    dither_linear_parameters(plain)
    with pytest.raises(RuntimeError, match="already dithered"):
        dither_linear_parameters(copy.deepcopy(plain))
    odd = nn.Sequential(nn.Linear(3, 3))
    vars(odd)["config"] = {"a": 1}  # not an HF config: the flag sits on the module, too
    dither_linear_parameters(odd)
    with pytest.raises(RuntimeError, match="already dithered"):
        dither_linear_parameters(odd)


def test_an_interrupted_dither_leaves_the_flag(monkeypatch):
    model, calls = grid_llama(), []

    def fail_on_the_second(w, generator):
        calls.append(w)
        if len(calls) == 2:
            raise MemoryError
        return dither(w, generator)

    before = snapshot(model)
    monkeypatch.setattr(served_policy, "dither", fail_on_the_second)
    with pytest.raises(MemoryError):
        dither_linear_parameters(model)
    monkeypatch.undo()
    assert any(not torch.equal(p, before[n]) for n, p in model.named_parameters())
    with pytest.raises(RuntimeError, match="already dithered"):
        dither_linear_parameters(model)


def test_bf16_parameters_are_skipped_and_listed():
    model = grid_llama()
    model.model.layers[0].mlp.to(BF16)
    before = snapshot(model)
    record = dither_linear_parameters(model)
    skipped = [f"model.layers.0.mlp.{k}_proj.weight" for k in ("down", "gate", "up")]
    assert record["skipped_low_precision"] == skipped
    assert all(torch.equal(model.get_parameter(n), before[n]) for n in skipped)
    assert record["parameters"] == len(linear_parameters(model)) - 3


def test_task_vectors_and_priors_need_the_undithered_base():
    base, expert = grid_llama(), grid_llama()
    name = "model.layers.0.self_attn.q_proj.weight"
    with torch.no_grad():
        expert.get_parameter(name).add_(1e-6)  # an RL-sized movement
    base_state = {n: p.detach().clone() for n, p in base.named_parameters()}
    tau = TaskVector.from_models(expert, base, names=[name])
    rule = P2PriorRule([tau], modules=[name], init=1.0)
    rule.materialize(base, base_state)
    merged = base.get_parameter(name).detach().clone()
    dither_linear_parameters(base)
    assert not torch.equal(base.get_parameter(name), merged)
    contaminated = TaskVector.from_models(expert, base, names=[name])
    assert (contaminated[name] - tau[name]).norm() > 5 * tau.norm()
    # Parameters that were on the grid give the base back; the documented recovery.
    for n, p in base.named_parameters():
        assert n == name or torch.equal(p.to(BF16).float(), base_state[n])
    rule.materialize(base, base_state)  # the documented hazard: materialising afterwards erases the dither
    assert torch.equal(base.get_parameter(name), merged)


# --------------------------------------------------------------------------------- diagnostics
def test_probe_matches_brute_force_over_all_parameters():
    model = grid_llama()
    params = {"linear": linear_parameters(model), "all": dict(model.named_parameters())}
    total = {k: sum(p.numel() for p in v.values()) for k, v in params.items()}
    probes = {k: ServedLagProbe(model, scope=k, num_elements=10**9) for k in params}
    small = ServedLagProbe(model, num_elements=3000, seed=1)
    assert probes["linear"].num_elements == total["linear"] < total["all"] == probes["all"].num_elements
    assert 2500 < small.num_elements <= 3000
    flat = {
        k: lambda v=v: torch.cat([p.detach().flatten().clone() for p in v.values()])
        for k, v in params.items()
    }
    m0 = {k: f() for k, f in flat.items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(p.abs() * 2e-3 * torch.randn(p.shape, generator=gen(3)) + 1e-5)
    results = {}
    for k, probe in probes.items():
        m = flat[k]()
        q, q0 = m.to(BF16).double(), m0[k].to(BF16).double()
        results[k] = probe.measure()
        assert results[k]["served_change_frac"] == pytest.approx(int((q != q0).sum()) / total[k])
        dm = m.double() - m0[k].double()
        assert results[k]["realised_share"] == pytest.approx(float((q - q0) @ dm / (dm @ dm)), rel=1e-9)
        assert probe.measure()["served_change_frac"] == 0.0  # nothing moved since the last measurement
    p = results["linear"]["served_change_frac"]
    got = small.measure()["served_change_frac"]
    assert 0 < p < 1 and abs(got - p) < 5 * math.sqrt(p * (1 - p) / small.num_elements)


def test_probe_subset_is_random_and_ignores_frozen_parameters():
    model = grid_llama()
    sizes = [p.numel() for p in linear_parameters(model).values()]

    def hits(seed):
        """Which elements a small probe reads: mark every element with its own index."""
        marked = copy.deepcopy(model)
        start = 0
        with torch.no_grad():
            for p in linear_parameters(marked).values():
                p.copy_(torch.arange(start, start + p.numel()).view_as(p))
                start += p.numel()
        return ServedLagProbe(marked, num_elements=1500, seed=seed).m0.long()

    a, b = hits(0), hits(1)
    assert torch.equal(a, hits(0)) and not torch.equal(a, b)
    total, edges = sum(sizes), torch.tensor([0, *sizes]).cumsum(0)
    counts = torch.histc(a.double(), 10, 0, total)  # uniform over the model
    assert ((counts - len(a) / 10).abs() < 5 * math.sqrt(len(a) / 10)).all()
    assert all(((a >= lo) & (a < hi)).any() for lo, hi in itertools.pairwise(edges))

    model.lm_head.weight.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert ServedLagProbe(model, scope="all", num_elements=10**9).num_elements == trainable


def test_probe_reads_masters_of_bf16_parameters_and_refuses_without_them():
    def setup(rounding):
        model = grid_llama().to(BF16)
        opt = HookedOptimizer(
            torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.0),
            model.named_parameters(),
            master_weights=True,
            write_rounding=rounding,
        )
        probe = ServedLagProbe(model, optimizer=opt)
        for _ in range(20):
            for p in model.parameters():
                p.grad = torch.ones_like(p)
            opt.step()
        return probe.measure()["realised_share"]

    assert setup("nearest") < 0.5
    assert 0.8 < setup("stochastic") < 1.2
    with pytest.raises(ValueError, match="without fp32 masters"):
        ServedLagProbe(grid_llama().to(BF16))
    with pytest.raises(ValueError, match="scope"):
        ServedLagProbe(grid_llama(), scope="most")


def test_share_and_change_fraction_on_hand_made_values():
    m0 = torch.tensor([1.0, 2.0, 3.0])
    m = m0 + torch.tensor([1.0, 0.0, 2.0])
    assert realised_share(m, m0, m, m0) == 1.0
    assert realised_share(m0, m0, m, m0) == 0.0
    assert realised_share(torch.tensor([2.0, 2.0, 3.0]), m0, m, m0) == pytest.approx(1 / 5)
    assert math.isnan(realised_share(m0, m0, m0, m0))
    assert served_change_frac(m, m0) == pytest.approx(2 / 3)
    nan = torch.tensor([math.nan, 1.0, 2.0])
    assert served_change_frac(nan, nan) == 0.0 and served_change_frac(nan, m0) == 1.0
    assert math.isnan(realised_share(nan, m0, nan, m0))


def test_hidden_ratio_stats_match_the_direct_formula():
    a, b = -torch.rand(4, 25, generator=gen(0)) * 3, -torch.rand(4, 25, generator=gen(1)) * 3
    mask = torch.rand(4, 25, generator=gen(2)) > 0.4
    rho = [math.exp(x - y) for x, y in zip(a[mask].tolist(), b[mask].tolist())]
    got = hidden_ratio_stats(a, b, mask)
    assert got["ess_per_token"] == pytest.approx(
        sum(rho) ** 2 / (len(rho) * sum(r * r for r in rho)), rel=1e-6
    )
    assert got["mean_abs_log_ratio"] == pytest.approx(sum(abs(math.log(r)) for r in rho) / len(rho), rel=1e-6)
    assert hidden_ratio_stats(a, a) == pytest.approx({"mean_abs_log_ratio": 0.0, "ess_per_token": 1.0})
    # a common factor on rho moves the mean log ratio, not the ESS; exp(800) would overflow directly
    shifted = hidden_ratio_stats(a + 800, a)
    assert shifted == pytest.approx({"mean_abs_log_ratio": 800.0, "ess_per_token": 1.0}, rel=1e-4)
    with pytest.raises(ValueError, match="no response tokens"):
        hidden_ratio_stats(a, b, torch.zeros_like(mask))


# ------------------------------------------------------------------------------------- trainer
def sft(
    tokenizer, out, callbacks, *, max_steps=4, save_steps=None, seed=0, bf16=True, rules=(), lr=1e-6, **extra
):
    rows = [{"prompt": f"{a}+{b}=", "completion": str(a + b)} for a in range(4) for b in range(4)]
    args = SFTConfig(
        output_dir=str(out),
        per_device_train_batch_size=4,
        max_steps=max_steps,
        learning_rate=lr,
        lr_scheduler_type="constant",
        logging_steps=1,
        report_to=[],
        use_cpu=True,
        bf16=bf16,
        seed=7,
        save_strategy="steps" if save_steps else "no",
        save_steps=save_steps or 500,
        **extra,
    )
    return research_trainer_class(SFTTrainer)(
        model=grid_llama(len(tokenizer), seed=seed),
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        callbacks=callbacks,
        update_rules=list(rules),
    )


@pytest.mark.integration
def test_lag_callback_is_read_only_and_reports_hidden_updates(tokenizer, tmp_path):
    plain = sft(tokenizer, tmp_path / "a", [])
    plain.train()
    lag = ServedLagCallback(every=2, num_elements=10**9)
    probed = sft(tokenizer, tmp_path / "b", [lag])
    m0 = {n: p.detach().clone() for n, p in linear_parameters(probed.model).items()}
    with pytest.warns(UserWarning, match="served policy lag"):
        probed.train()
    after = snapshot(probed.model)
    assert all(torch.equal(v, after[n]) for n, v in snapshot(plain.model).items())
    assert [h["step"] for h in lag.history] == [2, 4]
    assert [h["served/steps_since_baseline"] for h in lag.history] == [2, 4]
    dm = torch.cat([(after[n].double() - v).flatten() for n, v in m0.items()])
    dq = torch.cat([(after[n].to(BF16).double() - v).flatten() for n, v in m0.items()])
    assert lag.history[-1]["served/realised_share"] == pytest.approx(float(dq @ dm / (dm @ dm)), rel=1e-9)
    logged = [h for h in probed.state.log_history if "served/realised_share" in h]
    assert logged == lag.history
    assert all(h["served/nonfinite"] == 0 and h["served/unclassified_frac"] == 0 for h in lag.history)

    # Callback order does not matter: the baseline is the dithered model.
    lag2 = ServedLagCallback(every=2, num_elements=10**9)
    dithered = sft(tokenizer, tmp_path / "c", [lag2, ServedDitherCallback(seed=3)])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="served policy lag")
        dithered.train()
    assert lag2.history[-1]["served/realised_share"] > 0.6 > 0.5 > lag.history[-1]["served/realised_share"]


@pytest.mark.integration
def test_lag_callback_needs_a_bf16_forward(tokenizer, tmp_path):
    fp32 = sft(tokenizer, tmp_path / "a", [ServedLagCallback()], bf16=False)
    with pytest.raises(ValueError, match="needs bf16=True"):
        fp32.train()
    # An external bf16 sampler lags behind an fp32 forward: allowed, with a message that says so.
    external = sft(tokenizer, tmp_path / "b", [ServedLagCallback(every=1, scope="all")], bf16=False)
    with pytest.warns(UserWarning, match="served policy lag") as caught:
        external.train()
    lag = [str(w.message) for w in caught if "served policy lag" in str(w.message)]
    assert len(lag) == 1  # four measurements, one warning
    assert "external sampler" in lag[0] and "ServedDitherCallback" not in lag[0]
    # Parameters stored in bf16 are served in bf16 without autocast.
    args = SFTConfig(output_dir=str(tmp_path), bf16=False, use_cpu=True, report_to=[])
    stored = grid_llama().to(BF16)
    ServedLagCallback().on_train_begin(args, external.state, external.control, model=stored)


@pytest.mark.integration
def test_lag_callback_reports_diverged_weights(tokenizer, tmp_path):
    class Diverge(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step == 2:
                model.lm_head.weight.data[0, :3] = math.nan

    lag = ServedLagCallback(every=1, num_elements=10**9, warn_below=0.0)
    with pytest.warns(UserWarning, match="3 of .* probed weights are NaN") as caught:
        sft(tokenizer, tmp_path, [Diverge(), lag], max_steps=2).train()
    assert sum("NaN" in str(w.message) for w in caught) == 1
    assert [h["served/nonfinite"] for h in lag.history] == [0, 3]
    assert ["served/realised_share" in h for h in lag.history] == [True, False]


@pytest.mark.integration
def test_lag_baseline_after_resume_is_the_resumed_state(tokenizer, tmp_path):
    sft(tokenizer, tmp_path, [], save_steps=2, lr=1e-4).train()
    start = load_file(tmp_path / "checkpoint-2" / "model.safetensors")
    lag = ServedLagCallback(every=1, num_elements=10**9)
    resumed = sft(tokenizer, tmp_path, [lag], lr=1e-4)
    sft(tokenizer, tmp_path / "other", [lag], max_steps=1, lr=1e-4).train()  # leaves a probe on another model
    resumed.train(resume_from_checkpoint=str(tmp_path / "checkpoint-2"))
    after = {n: p.detach() for n, p in linear_parameters(resumed.model).items()}
    dm = torch.cat([(p.double() - start[n]).flatten() for n, p in after.items()])
    dq = torch.cat([(p.to(BF16).double() - start[n].to(BF16)).flatten() for n, p in after.items()])
    last = lag.history[-1]
    assert last["step"] == 4 and last["served/steps_since_baseline"] == 2
    assert last["served/realised_share"] == pytest.approx(float(dq @ dm / (dm @ dm)), rel=1e-9)


@pytest.mark.integration
def test_change_fraction_covers_one_optimizer_step(tokenizer, tmp_path):
    class Recorder(TrainerCallback):
        def __init__(self):
            self.served = []

        def on_step_end(self, args, state, control, model=None, **kwargs):
            values = [p.detach().to(BF16).flatten() for p in linear_parameters(model).values()]
            self.served.append(torch.cat(values))

    lag, recorder = ServedLagCallback(every=4, num_elements=10**9), Recorder()
    sft(tokenizer, tmp_path, [lag, recorder, ServedDitherCallback()], lr=1e-4).train()
    one_step = float((recorder.served[3] != recorder.served[2]).double().mean())
    three_steps = float((recorder.served[3] != recorder.served[0]).double().mean())
    assert lag.history[-1]["served/served_change_frac"] == pytest.approx(one_step)
    assert 0 < one_step < 0.8 * three_steps  # the longer interval would give another number


@pytest.mark.integration
@pytest.mark.parametrize("restore", [False, True])
def test_dither_survives_trl_resume_and_is_not_drawn_again(tokenizer, tmp_path, restore):
    extra = {"restore_callback_states_from_checkpoint": restore}
    full_cb = ServedDitherCallback(seed=3)
    full = sft(tokenizer, tmp_path / "full", [full_cb], lr=1e-3, **extra)
    full.train()
    part = sft(tokenizer, tmp_path / "part", [ServedDitherCallback(seed=3)], save_steps=2, lr=1e-3, **extra)
    part.train()
    ckpt = tmp_path / "part" / "checkpoint-2"
    assert json.loads((ckpt / "config.json").read_text())[DITHER_KEY] == full_cb.record

    resumed = sft(
        tokenizer, tmp_path / "part", [ServedDitherCallback(seed=3)], save_steps=2, seed=99, lr=1e-3, **extra
    )
    resumed.train(resume_from_checkpoint=str(ckpt))
    end = snapshot(resumed.model)
    assert all(torch.equal(v, end[n]) for n, v in snapshot(full.model).items())  # a second draw would differ
    assert dither_record(resumed.model) == full_cb.record
    # The flag also survives in the checkpoint written after the resume.
    saved = json.loads((tmp_path / "part" / "checkpoint-4" / "trainer_state.json").read_text())
    assert saved["stateful_callbacks"]["ServedDitherCallback"]["attributes"]["record"] == full_cb.record

    # Another seed on resume does not redraw, and says so (unless HF rebuilt the callback with the old seed).
    other = sft(tokenizer, tmp_path / "part", [ServedDitherCallback(seed=77)], lr=1e-3, **extra)
    says_so = pytest.warns(UserWarning, match="seed=77 is ignored.*seed 3")
    with contextlib.nullcontext() if restore else says_so:
        other.train(resume_from_checkpoint=str(ckpt))
    assert all(torch.equal(p, end[n]) for n, p in other.model.named_parameters())

    # A new run started from the dithered checkpoint is refused.
    again = sft(tokenizer, tmp_path / "again", [ServedDitherCallback(seed=3)])
    again.model.config = AutoModelForCausalLM.from_pretrained(ckpt).config
    with pytest.raises(RuntimeError, match="already dithered"):
        again.train()


@pytest.mark.integration
def test_second_dither_is_refused_after_a_resume_without_the_callback(tokenizer, tmp_path):
    first = ServedDitherCallback(seed=3)
    sft(tokenizer, tmp_path, [first], save_steps=2, max_steps=2).train()
    ckpt2, ckpt4 = str(tmp_path / "checkpoint-2"), tmp_path / "checkpoint-4"

    sft(tokenizer, tmp_path, [], save_steps=2).train(resume_from_checkpoint=ckpt2)
    assert DITHER_KEY not in json.loads((ckpt4 / "config.json").read_text())  # HF rebuilt the config
    loaded = AutoModelForCausalLM.from_pretrained(ckpt4)
    assert dither_record(loaded) == first.record
    with pytest.raises(RuntimeError, match="already dithered"):
        dither_linear_parameters(loaded)

    # The lag callback alone also keeps the flag in config.json.
    lag = ServedLagCallback()
    sft(tokenizer, tmp_path, [lag], save_steps=2).train(resume_from_checkpoint=ckpt2)
    assert json.loads((ckpt4 / "config.json").read_text())[DITHER_KEY] == first.record

    # Null case: an undithered run and its checkpoints stay free of the flag.
    sft(tokenizer, tmp_path / "plain", [], save_steps=2, max_steps=2).train()
    plain = AutoModelForCausalLM.from_pretrained(tmp_path / "plain" / "checkpoint-2")
    assert dither_record(plain) is None


@pytest.mark.integration
def test_dither_callback_refuses_undithered_checkpoints_and_fp32_forward(tokenizer, tmp_path):
    sft(tokenizer, tmp_path / "p", [], save_steps=2, max_steps=2).train()
    late = sft(tokenizer, tmp_path / "p", [ServedDitherCallback()], save_steps=2)
    with pytest.raises(RuntimeError, match="without the dither"):
        late.train(resume_from_checkpoint=str(tmp_path / "p" / "checkpoint-2"))
    fp32 = sft(tokenizer, tmp_path / "q", [ServedDitherCallback()], bf16=False)
    before = snapshot(fp32.model)
    with pytest.raises(ValueError, match="bf16=True"):
        fp32.train()
    assert all(torch.equal(p, before[n]) for n, p in fp32.model.named_parameters())


@pytest.mark.integration
def test_dither_callback_honours_the_mask_rule(tokenizer, tmp_path):
    name = "model.layers.0.mlp.gate_proj.weight"
    shape = grid_llama(len(tokenizer)).get_parameter(name).shape
    a, b = torch.ones(shape, dtype=torch.bool), torch.ones(shape, dtype=torch.bool)
    a[:10], b[:, :5] = False, False
    rules = [MaskRule(ParameterMask({name: a})), MaskRule(ParameterMask({name: b}))]
    trainer = sft(tokenizer, tmp_path, [ServedDitherCallback()], rules=rules)
    before = trainer.model.get_parameter(name).detach().clone()
    trainer.train()
    same = trainer.model.get_parameter(name).detach() == before
    assert same[~(a & b)].all() and same[a & b].double().mean() < 0.01


@pytest.mark.integration
def test_trl_grpo_samples_and_trains_on_the_rounded_weights(tokenizer, tmp_path):
    """The premise: with bf16=True every Linear output is bf16 in generation and in the loss forward."""
    from trl import GRPOConfig, GRPOTrainer

    seen: dict[bool, set] = {True: set(), False: set()}
    model = grid_llama(len(tokenizer))
    num_linear = len(linear_parameters(model))
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.register_forward_hook(lambda m, i, o: seen[torch.is_grad_enabled()].add(o.dtype))
    args = GRPOConfig(
        output_dir=str(tmp_path),
        per_device_train_batch_size=2,
        num_generations=2,
        max_completion_length=4,
        max_steps=2,
        learning_rate=1e-6,
        report_to=[],
        use_cpu=True,
        bf16=True,
        save_strategy="no",
    )

    def reward(completions, **kwargs) -> list[float | None]:
        return [float(i) for i in range(len(completions))]

    trainer = GRPOTrainer(
        model=model,
        args=args,
        reward_funcs=reward,
        train_dataset=Dataset.from_list([{"prompt": f"{a}+1="} for a in range(4)]),
        processing_class=tokenizer,
        callbacks=[ServedDitherCallback(seed=1)],
    )
    trainer.train()
    assert seen == {True: {BF16}, False: {BF16}}
    assert trainer.model is model
    record = dither_record(trainer.model)
    assert record is not None and record["parameters"] == num_linear and record["served_changed"] == 0


# -------------------------------------------------------------------------------------- export
def off_grid_llama():
    return build_tiny_llama(40, seed=0)


def test_nearest_export_is_the_transformers_cast_and_reloads_bit_exactly(tmp_path):
    model = off_grid_llama()
    dither_linear_parameters(model)
    live = snapshot(model)
    manifest = export_served(model, tmp_path / "e")
    reference = copy.deepcopy(model).to(BF16)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path / "e")
    assert reloaded.dtype == BF16
    got = dict(reloaded.named_parameters())
    assert got and all(torch.equal(p, got[n]) for n, p in reference.named_parameters())
    assert all(torch.equal(p, live[n]) for n, p in model.named_parameters())  # the live model is untouched
    assert manifest["rounding"] == "nearest" and manifest["seed"] is None
    assert manifest["dither"] == dither_record(model) is not None
    assert dither_record(reloaded) is None  # back on the grid, so a new stage may dither it
    assert dither_linear_parameters(reloaded.float())["served_changed"] == 0


def test_stochastic_export_is_unbiased_and_reproducible(tmp_path):
    model = off_grid_llama()
    name = "model.layers.0.mlp.gate_proj.weight"
    w = model.get_parameter(name).detach().double()
    draws = torch.stack([served_state_dict(model, "stochastic", seed=s)[name].double() for s in range(400)])
    lo, hi = draws.amin(0), draws.amax(0)
    assert ((lo <= w) & (w <= hi)).double().mean() > 0.98  # misses: P(upper) close to 0 or 1
    gap = w.abs() * 2**-7  # upper bound of the cell width
    assert ((draws - w).abs() <= gap).all()
    z = (draws.mean(0) - w).sum() / ((gap**2 / 4 / 400).sum().sqrt())
    assert abs(float(z)) < 5
    nearest_bias = served_state_dict(model)[name].double() - w
    assert float(((draws.mean(0) - w) ** 2).mean()) < 0.05 * float((nearest_bias**2).mean())

    a = export_served(model, tmp_path / "a", rounding="stochastic", seed=1)
    b = export_served(model, tmp_path / "b", rounding="stochastic", seed=1)
    c = export_served(model, tmp_path / "c", rounding="stochastic", seed=2)
    assert a == b and a["weights_sha256"] != c["weights_sha256"] and a["seed"] == 1
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path / "a").state_dict()
    for n, t in served_state_dict(model, "stochastic", seed=1).items():
        assert torch.equal(reloaded[n], t), n


def test_stochastic_export_from_masters_and_refusal_when_it_would_do_nothing():
    model = grid_llama().to(BF16)
    opt = HookedOptimizer(
        torch.optim.AdamW(model.parameters(), lr=1e-5), model.named_parameters(), master_weights=True
    )
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    with pytest.raises(ValueError, match="would do nothing"):
        served_state_dict(model, "stochastic")
    out = served_state_dict(model, "stochastic", optimizer=opt)
    moved = 0
    for n, p in model.named_parameters():
        master = opt.master_of(p)
        assert master is not None
        assert ((out[n].double() - master.double()).abs() <= master.double().abs() * 2**-7).all()
        moved += int((out[n] != p).sum())
    assert moved > 0
    nearest = served_state_dict(model, optimizer=opt)
    assert all(torch.equal(nearest[n], p) for n, p in model.named_parameters())
    with pytest.raises(ValueError, match="rounding"):
        served_state_dict(model, "up")


def test_manifest_counts_the_parameters_read_from_masters(tmp_path):
    def optimizer(model):
        return HookedOptimizer(
            torch.optim.AdamW(model.parameters(), lr=1e-5), model.named_parameters(), master_weights=True
        )

    wide, stored = grid_llama(), grid_llama().to(BF16)
    assert export_served(wide, tmp_path / "a", optimizer=optimizer(wide))["from_masters"] == 0
    manifest = export_served(stored, tmp_path / "b", optimizer=optimizer(stored))
    assert manifest["from_masters"] == len(list(stored.parameters()))
    assert export_served(stored, tmp_path / "c")["from_masters"] == 0


def test_buffers_are_rounded_to_nearest_and_integers_kept():
    model = nn.Linear(4, 4)
    model.register_buffer("scale", torch.tensor([0.1, 0.2]))
    model.register_buffer("count", torch.tensor([3]))
    for rounding in ("nearest", "stochastic"):
        out = served_state_dict(model, rounding)
        assert torch.equal(out["scale"], torch.tensor([0.1, 0.2], dtype=BF16))
        assert out["scale"].dtype == BF16 and out["count"].dtype == torch.int64 and int(out["count"]) == 3


def test_export_refuses_peft_models(tmp_path):
    peft = pytest.importorskip("peft")
    model = peft.get_peft_model(grid_llama(), peft.LoraConfig(target_modules=["q_proj"]))
    with pytest.raises(TypeError, match="merge PEFT"):
        export_served(model, tmp_path / "e")


def test_tied_names_share_one_draw():
    a, b = nn.Linear(50, 50, bias=False), nn.Linear(50, 50, bias=False)
    b.weight = a.weight
    tied = served_state_dict(nn.ModuleList([a, b]), "stochastic")
    assert torch.equal(tied["0.weight"], tied["1.weight"])
    untied = served_state_dict(nn.ModuleList([a, copy.deepcopy(b)]), "stochastic")
    assert not torch.equal(untied["0.weight"], untied["1.weight"])


def test_verify_export_detects_a_single_changed_weight(tmp_path):
    export_served(off_grid_llama(), tmp_path / "e")
    assert verify_export(tmp_path / "e")["rounding"] == "nearest"
    file = tmp_path / "e" / "model.safetensors"
    tensors = load_file(file)
    key = sorted(tensors)[0]
    tensors[key].view(torch.int16)[0, 0] += 1  # one bf16 ulp
    save_file(tensors, file, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="do not match the manifest"):
        verify_export(tmp_path / "e")
    with pytest.raises(FileExistsError):
        export_served(off_grid_llama(), tmp_path / "e")
    assert (tmp_path / "e" / EXPORT_MANIFEST).exists()
    with pytest.raises(TypeError, match="PreTrainedModel"):
        export_served(nn.Linear(2, 2), tmp_path / "x")
