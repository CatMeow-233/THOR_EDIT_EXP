"""Signed log-linear teachers (arXiv:2610.10460v2 delta targets, ExOPD) vs direct logit formulas and TRL.

References are plain Python sums of ``exp``/``log`` or fp64 logits of the bare member models; the trainer
tests compare with an ordinary Llama whose head is the signed sum of the members' heads.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

# ruff: noqa: E402
for _module in ("trl", "datasets", "accelerate"):  # 缺套件時整檔跳過，而不是收集失敗
    pytest.importorskip(_module)
from datasets import Dataset

from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, TrainerSpec
from research_rl.models.tiny import build_char_tokenizer, build_tiny_llama
from research_rl.trainers import build_run
from research_rl.trainers.multi_teacher import (
    MultiTeacherBatch,
    TeacherEnsemble,
    TeacherSpec,
    aggregate_teacher_logprobs,
    normalize_weights,
    vocab_tail_mass,
)

V = 40
INF = float("inf")
NAN = float("nan")


def rand_logprobs(*shape: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(2.0 * torch.randn(*shape, generator=g, dtype=torch.float64), dim=-1)


def manual_product(lp: torch.Tensor, w: list[float]) -> list[float]:
    """log of Π_j p_j^{w_j} / Z for ``lp`` [K, V], by enumeration in probability space."""
    un = [
        math.prod(math.exp(float(lp[j, v])) ** w[j] for j in range(len(w)) if w[j] != 0)
        for v in range(lp.shape[1])
    ]
    z = sum(un)
    return [math.log(u / z) if u > 0 else -INF for u in un]


# ------------------------------------------------------------------------------------------- aggregation
@pytest.mark.parametrize("w", [[1.0, 1.0, -1.0], [1.0, 0.5, -0.5], [1.25, -0.25, 0.0], [0.3, 0.9, -2.0]])
def test_signed_product_matches_enumeration(w):
    lp = rand_logprobs(3, 2, 6, seed=0)
    out = aggregate_teacher_logprobs(lp, w, "product", normalize=False)
    for b in range(2):
        assert out[b].tolist() == pytest.approx(manual_product(lp[:, b], w), rel=1e-10)
        # the old code dropped every teacher with w <= 0: that answer is far away
        dropped = manual_product(lp[:, b], [max(x, 0.0) for x in w])
        assert max(abs(a - d) for a, d in zip(out[b].tolist(), dropped)) > 0.1
    torch.testing.assert_close(out.exp().sum(-1), torch.ones(2, dtype=torch.float64))


def test_signed_weights_are_not_rescaled():
    """[1, .5, -.5] and [2, 1, -1] differ by a temperature; both must be honoured."""
    lp = rand_logprobs(3, 5, seed=1)
    a = aggregate_teacher_logprobs(lp, [1.0, 0.5, -0.5], "product", normalize=False)
    b = aggregate_teacher_logprobs(lp, [2.0, 1.0, -1.0], "product", normalize=False)
    assert b.tolist() == pytest.approx(manual_product(lp, [2.0, 1.0, -1.0]), rel=1e-10)
    assert float((a - b).abs().max()) > 0.1


def test_per_sample_signed_routing():
    """Rows = anchor, T0, B0, T1, B1; each prompt selects one delta (2610.10460 routed setting)."""
    lp = rand_logprobs(5, 2, 3, 7, seed=2)
    w = torch.tensor([[1.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    ids, mask = torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.long)
    batch = MultiTeacherBatch(ids, mask, lp, w, normalize=False)
    out = batch.aggregated("product")
    for b in range(2):
        for t in range(3):
            ref = manual_product(lp[:, b, t], w[:, b].tolist())
            assert out[b, t].tolist() == pytest.approx(ref, rel=1e-10)
    student = rand_logprobs(2, 3, 7, seed=3)
    ref_kl = (student.exp() * (student - out)).sum(-1).mean()
    torch.testing.assert_close(batch.reverse_kl(student, "product"), ref_kl)
    with pytest.raises(ValueError, match="non-negative"):
        MultiTeacherBatch(ids, mask, lp, w).aggregated("product")


def test_positive_weights_are_bit_identical_to_the_previous_formula():
    lp = rand_logprobs(3, 2, 4, 9, seed=4).float()
    lp[0, ..., 0] = -INF
    for w in ([0.5, 0.2, 0.3], [5.0, 0.0, 3.0]):
        for normalize in (True, False):
            t = torch.tensor(w, dtype=torch.float64)
            t = (t / t.sum() if normalize else t).float().reshape(3, 1, 1, 1)
            s = torch.where(t > 0, t * lp, torch.zeros_like(lp)).sum(0)  # code before the signed mode
            log_t = torch.where(t > 0, t.clamp_min(torch.finfo(t.dtype).tiny).log(), -torch.inf)
            product = aggregate_teacher_logprobs(lp, w, "product", normalize=normalize)
            mixture = aggregate_teacher_logprobs(lp, w, "mixture", normalize=normalize)
            assert torch.equal(product, s - torch.logsumexp(s, -1, keepdim=True))
            assert torch.equal(mixture, torch.logsumexp(log_t + lp, 0))
            assert not torch.isnan(product).any()


def test_minus_inf_log_probs_in_a_signed_product():
    signed = [1.0, 1.0, -1.0]
    lp = rand_logprobs(3, 5, seed=5)
    # positive member forbids token 0; all members forbid token 1 (a shared vocabulary mask)
    lp[0, 0] = -INF
    lp[:, 1] = -INF
    out = aggregate_teacher_logprobs(lp, signed, "product", normalize=False)
    assert out.tolist() == pytest.approx([-INF, -INF, *manual_product(lp[:, 2:], signed)], rel=1e-10)
    # the same mask applied before log_softmax ("restrict to the effective vocabulary, then compose")
    z = torch.randn(3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    masked = z.clone()
    masked[:, 3:] = -INF
    full = aggregate_teacher_logprobs(torch.log_softmax(masked, -1), signed, "product", normalize=False)
    small = aggregate_teacher_logprobs(torch.log_softmax(z[:, :3], -1), signed, "product", normalize=False)
    torch.testing.assert_close(full[:3], small)
    assert torch.isneginf(full[3:]).all()
    # a -inf of a zero-weight member is irrelevant
    out0 = aggregate_teacher_logprobs(lp[:, 2:], [2.0, 0.0, -1.0], "product", normalize=False)
    lp_bad = lp.clone()
    lp_bad[1, 3] = -INF
    assert torch.equal(
        aggregate_teacher_logprobs(lp_bad[:, 2:], [2.0, 0.0, -1.0], "product", normalize=False), out0
    )


def test_undefined_signed_products_raise():
    lp = rand_logprobs(2, 4, seed=6)
    ok = aggregate_teacher_logprobs(lp, [2.0, -1.0], "product", normalize=False)
    assert torch.isfinite(ok).all()
    bad = lp.clone()
    bad[1, 2] = -INF  # only the subtracted member excludes token 2: ratio is infinite
    with pytest.raises(ValueError, match="unbounded"):
        aggregate_teacher_logprobs(bad, [2.0, -1.0], "product", normalize=False)
    lp3 = rand_logprobs(3, 2, seed=7)
    lp3[0, 0] = lp3[1, 1] = -INF
    with pytest.raises(ValueError, match="no common token"):
        aggregate_teacher_logprobs(lp3, [1.0, 1.0, -1.0], "product", normalize=False)


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_non_finite_weights_raise(bad):
    lp = rand_logprobs(2, 4, seed=8)
    assert normalize_weights([1.0, 3.0]).tolist() == [0.25, 0.75]
    with pytest.raises(ValueError):
        normalize_weights([1.0, bad])
    with pytest.raises(ValueError):
        normalize_weights(torch.tensor([[1.0, 1.0], [1.0, bad]]))
    for mode in ("mixture", "product"):
        with pytest.raises(ValueError, match="finite"):
            aggregate_teacher_logprobs(lp, [1.0, bad], mode, normalize=False)
    with pytest.raises(ValueError, match="finite"):
        TeacherEnsemble([build_tiny_llama(V)], [bad], "product", normalize=False)


def test_negative_or_empty_weights_raise_where_meaningless():
    lp = rand_logprobs(2, 4, seed=9)
    with pytest.raises(ValueError, match="mixture cannot have negative"):
        aggregate_teacher_logprobs(lp, [2.0, -1.0], "mixture", normalize=False)
    with pytest.raises(ValueError, match="all be zero"):
        aggregate_teacher_logprobs(lp, [0.0, 0.0], "product", normalize=False)
    models = [build_tiny_llama(V, seed=s) for s in (1, 2)]
    for mode in ("mixture", "product"):
        with pytest.raises(ValueError, match="non-negative"):
            TeacherEnsemble(models, [2.0, -1.0], mode)
    with pytest.raises(ValueError, match="mode='product'"):
        TeacherEnsemble(models, [2.0, -1.0], "mixture", normalize=False)
    with pytest.raises(ValueError, match="mode='product'"):  # raw positive weights: not a mixture either
        TeacherEnsemble(models, [1.0, 1.0], "mixture", normalize=False)
    assert TeacherEnsemble(models, [1.0, 1.0], "product", normalize=False).weights.tolist() == [1.0, 1.0]
    # per-sample routing: one sample without any teacher is an error even if the others are fine
    routed = rand_logprobs(2, 2, 4, seed=9)
    aggregate_teacher_logprobs(routed, torch.tensor([[1.0, 1.0], [-0.5, 0.0]]), "product", normalize=False)
    with pytest.raises(ValueError, match="all be zero"):
        aggregate_teacher_logprobs(
            routed, torch.tensor([[1.0, 0.0], [-0.5, 0.0]]), "product", normalize=False
        )
    with pytest.raises(ValueError, match="pair"):
        TeacherEnsemble.delta(models[0], [])
    with pytest.raises(ValueError, match="pair"):
        TeacherEnsemble.delta(models[0], [(models[1], models[0])], [1.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        TeacherEnsemble.extrapolated(models[0], models[1], lam=0.0)
    for bad in (NAN, INF):  # must not be mistaken for a negligible weight and dropped
        with pytest.raises(ValueError, match="finite"):
            TeacherEnsemble.delta(models[0], [(models[1], models[0])], [bad])


# ------------------------------------------------------------------------------------------- ensemble
def member(seed: int, hidden: int = 32, scale: float | None = None) -> Any:
    """Tiny Llama; with ``scale``: biased head and a ``config.logit_scale`` as TRL reads it."""
    m: Any = build_tiny_llama(V, seed=seed, hidden_size=hidden)
    g = torch.Generator().manual_seed(100 + seed)
    head = torch.nn.Linear(hidden, V, bias=scale is not None)
    with torch.no_grad():
        head.weight.copy_(torch.randn(V, hidden, generator=g) * 0.3)
        if scale is not None:
            head.bias.copy_(torch.randn(V, generator=g))
            m.config.logit_scale = scale
    m.lm_head = head
    return m


def ids_and_mask():
    ids = torch.randint(3, V, (2, 9), generator=torch.Generator().manual_seed(0))
    mask = torch.ones_like(ids)
    mask[0, :2] = 0
    return ids, mask


def raw_logits(m, ids, mask) -> torch.Tensor:
    """fp64 logits of one bare member as TRL computes them: s·(h Wᵀ + b)."""
    with torch.no_grad():
        h = m.base_model(input_ids=ids, attention_mask=mask).last_hidden_state.double()
        z = h @ m.lm_head.weight.double().T
        if m.lm_head.bias is not None:
            z = z + m.lm_head.bias.double()
    return z * (getattr(m.config, "logit_scale", None) or 1.0)


def trl_view(ens: TeacherEnsemble, ids, mask) -> torch.Tensor:
    with torch.no_grad():
        head = ens.get_output_embeddings()
        h: Any = ens.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
        z = torch.nn.functional.linear(h.float(), head.weight.float())
        return torch.log_softmax(z if head.bias is None else z + head.bias.float(), -1)


def lsm(z: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(z, -1).float()


def test_presets_match_the_logit_formulas_in_both_views():
    a, t0, b0, t1, b1 = (member(s, h) for s, h in enumerate((32, 48, 48, 16, 64)))
    ids, mask = ids_and_mask()
    za, zt0, zb0, zt1, zb1 = (raw_logits(m, ids, mask) for m in (a, t0, b0, t1, b1))
    pairs = [(t0, b0), (t1, b1)]
    cases = [
        (TeacherEnsemble.delta(a, pairs), za + zt0 - zb0 + zt1 - zb1),
        (TeacherEnsemble.delta(a, pairs, [0.5, 2.0]), za + 0.5 * (zt0 - zb0) + 2 * (zt1 - zb1)),
        (TeacherEnsemble.endpoint(a, [t0, t1]), za + (zt0 - za) + (zt1 - za)),
        (TeacherEnsemble.extrapolated(t0, a), 1.25 * zt0 - 0.25 * za),
    ]
    for i, (ens, z) in enumerate(cases):
        torch.testing.assert_close(trl_view(ens, ids, mask), lsm(z), rtol=0, atol=2e-5)
        with torch.no_grad():
            out = ens(input_ids=ids, attention_mask=mask).logits
        torch.testing.assert_close(out, lsm(z), rtol=0, atol=2e-5)
        assert float(ens.weights.sum()) == 1.0
        for j, (_, other) in enumerate(cases):  # the four targets are distinguishable
            assert i == j or float((lsm(z) - lsm(other)).abs().max()) > 1e-2
    # before normalisation the delta and endpoint targets differ by Σ (z_B − z_A): compare centred gaps
    gap = trl_view(cases[2][0], ids, mask) - trl_view(cases[0][0], ids, mask)
    ref = ((zb0 - za) + (zb1 - za)).float()
    torch.testing.assert_close(
        gap - gap.mean(-1, keepdim=True), ref - ref.mean(-1, keepdim=True), rtol=0, atol=5e-5
    )


def test_reductions_merge_shared_members():
    a, t0, t1, b = (member(s) for s in (1, 2, 3, 4))
    ids, mask = ids_and_mask()
    same = TeacherEnsemble.delta(a, [(t0, a)])  # same-origin teacher: plain distillation
    assert list(same.teachers) == [t0] and same.weights.tolist() == [1.0] and same.names == ["teacher0"]
    torch.testing.assert_close(trl_view(same, ids, mask), lsm(raw_logits(t0, ids, mask)), rtol=0, atol=1e-5)
    null = TeacherEnsemble.delta(a, [(t0, t0)])  # no post-training: the anchor
    assert list(null.teachers) == [a] and null.weights.tolist() == [1.0]
    one = TeacherEnsemble.extrapolated(t0, a, lam=1.0)
    assert list(one.teachers) == [t0]
    shared = TeacherEnsemble.delta(a, [(t0, b), (t1, b)])
    assert [id(m) for m in shared.teachers] == [id(m) for m in (a, t0, b, t1)]
    assert shared.weights.tolist() == [1.0, 1.0, -2.0, 1.0]
    assert shared.names == ["anchor", "teacher0", "base0=base1", "teacher1"]
    za, z0, z1, zb = (raw_logits(m, ids, mask) for m in (a, t0, t1, b))
    torch.testing.assert_close(trl_view(shared, ids, mask), lsm(za + z0 + z1 - 2 * zb), rtol=0, atol=2e-5)
    # scales that sum to 1 only up to rounding (1 - .1 - .7 - .2 = 5.6e-17) also drop the anchor ...
    for scales in ([0.1, 0.7, 0.2], [0.3, 0.6, 0.1], [0.1, 0.2, 0.7]):
        exact = TeacherEnsemble.endpoint(a, [t0, t1, b], scales)
        assert list(exact.teachers) == [t0, t1, b] and exact.weights.tolist() == scales
    # ... but a small weight that is really there stays
    small = TeacherEnsemble.endpoint(a, [t0], [1 - 1e-6])
    assert list(small.teachers) == [a, t0] and small.weights[0].item() == pytest.approx(1e-6, rel=1e-6)
    # distinct copies are not merged but cancel numerically
    copies = TeacherEnsemble.delta(a, [(t0, copy.deepcopy(a))])
    assert len(copies.teachers) == 3
    torch.testing.assert_close(trl_view(copies, ids, mask), lsm(z0), rtol=0, atol=2e-5)
    specs = [TeacherSpec("t", t0, 1.25), TeacherSpec("ref", a, -0.25)]
    from_specs = TeacherEnsemble.from_specs(specs, "product", normalize=False)
    torch.testing.assert_close(trl_view(from_specs, ids, mask), lsm(1.25 * z0 - 0.25 * za), rtol=0, atol=2e-5)


@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_signed_target_through_trl_loss_with_bias_and_logit_scale(beta):
    from trl.trainer.distillation_trainer import DistillationTrainer, _chunked_divergence_loss

    a, t, b = member(1, 32, 0.7), member(2, 48, 1.9), member(3, 48, 1.3)
    ens = TeacherEnsemble.delta(a, [(t, b)])
    assert ens.config.logit_scale is None and a.config.logit_scale == 0.7
    student = build_tiny_llama(V, seed=7)
    ids, attn = ids_and_mask()
    k, temp = 5, 1.5
    completion_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    fake = SimpleNamespace(model_kwarg_keys={"input_ids", "attention_mask", "logits_to_keep"}, _is_vlm=False)
    with torch.no_grad():
        hs = DistillationTrainer._get_last_hidden_state(fake, student, ids, attn, k)
        ht = DistillationTrainer._get_last_hidden_state(fake, ens, ids, attn, k)
        head = ens.get_output_embeddings()
        loss, _, _ = _chunked_divergence_loss(
            hs,
            ht,
            student.lm_head.weight,
            head.weight,
            completion_mask,
            beta,
            teacher_lm_head_bias=head.bias,
            temperature=temp,
        )
        z = raw_logits(a, ids, attn) + raw_logits(t, ids, attn) - raw_logits(b, ids, attn)
        lt = torch.log_softmax(z[:, -k - 1 : -1] / temp, -1)
        ls = torch.log_softmax(raw_logits(student, ids, attn)[:, -k - 1 : -1] / temp, -1)
        p, q = (ls, lt) if beta == 1.0 else (lt, ls)
        ref = (p.exp() * (p - q)).sum(-1)[completion_mask.bool()].mean()
    assert float(ref) > 1e-2
    assert float(loss) == pytest.approx(float(ref), rel=1e-4)


def test_signed_arithmetic_is_fp32_for_bf16_members():
    """1.25·h rounded in bf16 is visibly wrong; the signed ensemble must not do that."""
    t, ref = member(1, 32, 1.0).to(torch.bfloat16), member(2, 32, 1.0).to(torch.bfloat16)
    ids, mask = ids_and_mask()
    ens = TeacherEnsemble.extrapolated(t, ref, lam=1.1)
    want = lsm(1.1 * raw_logits(t, ids, mask) - 0.1 * raw_logits(ref, ids, mask))
    torch.testing.assert_close(trl_view(ens, ids, mask), want, rtol=0, atol=2e-5)
    with torch.no_grad():
        h: Any = ens.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
        assert h.dtype == torch.float32
        via_module = lsm(ens.get_output_embeddings()(h))  # the head stays bf16 in memory
        torch.testing.assert_close(via_module, want, rtol=0, atol=2e-5)
        rounded = [
            m.base_model(input_ids=ids, attention_mask=mask).last_hidden_state * w
            for m, w in ((t, 1.1), (ref, 1 - 1.1))
        ]
        z = rounded[0].double() @ t.lm_head.weight.double().T
        z = z + rounded[1].double() @ ref.lm_head.weight.double().T
        z = z + 1.1 * t.lm_head.bias.double() - 0.1 * ref.lm_head.bias.double()
        assert float((lsm(z) - want).abs().max()) > 1e-4


def test_softcapped_member_is_rejected_by_the_trl_view():
    a, t, b = member(1), member(2), member(3)
    ids, mask = ids_and_mask()
    ens = TeacherEnsemble.delta(a, [(t, b)])
    trl_view(ens, ids, mask)
    ens.check_target(ids, mask, effective_vocab=V)
    b.config.final_logit_softcapping = 30.0
    with pytest.raises(ValueError, match="softcapping"):
        trl_view(ens, ids, mask)
    with pytest.raises(ValueError, match="softcapping"):
        ens.check_target(ids, mask, effective_vocab=V)


def test_peft_members_must_be_merged():
    peft = pytest.importorskip("peft")
    a, b = member(1), member(2)
    ids, mask = ids_and_mask()
    config = peft.LoraConfig(target_modules=["q_proj", "lm_head"], r=2, init_lora_weights=False)
    lora = peft.get_peft_model(copy.deepcopy(b), config).eval()
    with torch.no_grad():
        z = raw_logits(a, ids, mask) + lora(input_ids=ids, attention_mask=mask).logits.double()
    ens = TeacherEnsemble.delta(a, [(lora, b)])
    for use in (lambda: trl_view(ens, ids, mask), lambda: ens.check_target(ids, mask, effective_vocab=V)):
        with pytest.raises(TypeError, match="merge_and_unload"):
            use()
    merged = TeacherEnsemble.delta(a, [(copy.deepcopy(lora).merge_and_unload(), b)])
    z = z - raw_logits(b, ids, mask)
    torch.testing.assert_close(trl_view(merged, ids, mask), lsm(z), rtol=0, atol=2e-5)


@pytest.mark.parametrize("mode", ["mixture", "product"])
def test_members_are_eval_and_a_member_in_train_mode_raises(mode):
    a, t = member(1).train(), member(2).train()
    ids, mask = ids_and_mask()
    ens = TeacherEnsemble([a, t], [0.5, 0.5], mode)
    assert not any(m.training for m in ens.teachers.modules())
    ens.train()  # train() / eval() on the ensemble do not reach the members
    assert ens.training and not any(m.training for m in ens.teachers.modules())
    uses = (
        lambda: ens(input_ids=ids, attention_mask=mask),
        lambda: ens.base_model(input_ids=ids, attention_mask=mask),
    )
    for use in uses:
        use()
    for trained in (a, a.model):  # the member itself, or a backbone it shares with the trained model
        trained.train()
        ens.eval()  # TRL calls this right before the teacher forward; it must not hide the problem
        for use in uses:
            with pytest.raises(RuntimeError, match="'teacher0' is in train mode"):
                use()
        a.eval()


def test_anchor_wrapped_in_place_by_a_peft_student_raises():
    peft = pytest.importorskip("peft")
    a, t = member(1), member(2)
    ids, mask = ids_and_mask()
    ens = TeacherEnsemble.delta(a, [(t, member(3))])
    safe = TeacherEnsemble.delta(copy.deepcopy(a), [(t, member(3))])
    student = peft.get_peft_model(a, peft.LoraConfig(target_modules=["q_proj"], r=2))  # injects into `a`
    student.train()
    trl_view(safe, ids, mask)
    with pytest.raises(RuntimeError, match="'anchor' is in train mode"):
        trl_view(ens, ids, mask)


def test_check_target_reports_and_rejects_padding_mass():
    a, t, b = member(1), member(2), member(3)
    ids, mask = ids_and_mask()
    n = V - 4  # the last 4 rows are padding
    with torch.no_grad():
        for m in (a, t, b):
            m.lm_head.weight[n:] = 0
            m.lm_head.bias = torch.nn.Parameter(torch.zeros(V))
            m.lm_head.bias[n:] = -30.0
    ens = TeacherEnsemble.delta(a, [(t, b)])
    report = ens.check_target(ids, mask, effective_vocab=n)
    p = torch.softmax(raw_logits(a, ids, mask) + raw_logits(t, ids, mask) - raw_logits(b, ids, mask), -1)
    p = p[mask.bool()]
    assert report["entropy"] == pytest.approx(float(-(p * p.log()).sum(-1).mean()), rel=1e-4)
    assert report["top_prob"] == pytest.approx(float(p.max(-1).values.mean()), rel=1e-4)
    assert report["tail_mass"] == pytest.approx(float(p[:, n:].sum(-1).max()), rel=1e-3)
    # every member alone keeps its padding rows negligible, but the signed sum does not
    with torch.no_grad():
        b.lm_head.bias[n:] = -90.0
    for m in (a, t, b):
        assert float(torch.softmax(raw_logits(m, ids, mask), -1)[..., n:].sum(-1).max()) < 1e-6
    with pytest.raises(ValueError, match="ids >= 36"):
        TeacherEnsemble.delta(a, [(t, b)]).check_target(ids, mask, effective_vocab=n)
    lp = torch.log(torch.tensor([0.5, 0.25, 0.25]))
    assert float(vocab_tail_mass(lp, 2)) == pytest.approx(0.25)
    assert float(vocab_tail_mass(lp, 3)) == 0.0
    with pytest.raises(ValueError):
        vocab_tail_mass(lp, 4)


@pytest.mark.parametrize("effective_vocab", [V, V - 2])
def test_check_target_rejects_a_nan_target(effective_vocab):
    a, t, b = member(1), member(2), member(3)
    ids, mask = ids_and_mask()
    ens = TeacherEnsemble.delta(a, [(t, b)])
    assert all(math.isfinite(x) for x in ens.check_target(ids, mask, effective_vocab=V).values())
    with torch.no_grad():
        b.lm_head.weight[5] = NAN  # a real token's row, not a padding row
    with pytest.raises(ValueError, match="NaN"):
        TeacherEnsemble.delta(a, [(t, b)]).check_target(ids, mask, effective_vocab=effective_vocab)


@pytest.mark.parametrize("peak, ok", [(0.9e-3, True), (1.1e-3, False)])
def test_check_target_limits_the_worst_position(peak, ok):
    """One position has tail mass ``peak``, all others 1e-6, so the mean is far below the 1e-3 limit."""
    m = member(1)
    ids, mask = ids_and_mask()
    with torch.no_grad():
        h = m.base_model(input_ids=ids, attention_mask=mask).last_hidden_state.double()[mask.bool()]
        tail = torch.full((h.shape[0],), 1e-6, dtype=torch.float64)
        tail[4] = peak
        want = torch.logsumexp(h @ m.lm_head.weight.double().T[:, : V - 1], -1) + torch.logit(tail)
        m.lm_head.weight[V - 1] = torch.linalg.lstsq(h, want).solution  # fewer positions than dimensions
    p = torch.softmax(raw_logits(m, ids, mask), -1)[mask.bool()][:, V - 1]
    assert float(p.max()) == pytest.approx(peak, rel=1e-3) and float(p.mean()) < 1e-4
    ens = TeacherEnsemble([m], [1.0], "product", normalize=False)
    if ok:
        report = ens.check_target(ids, mask, effective_vocab=V - 1)
        assert report["tail_mass"] == pytest.approx(peak, rel=1e-2)
    else:
        with pytest.raises(ValueError, match="ids >= 39"):
            ens.check_target(ids, mask, effective_vocab=V - 1)


@pytest.mark.parametrize("normalize", [True, False])
def test_check_target_inspects_what_trl_reads_for_bf16_members(normalize):
    """forward() uses logits the bf16 heads already rounded; check_target must not."""
    members = [member(s, 32, 1.0) for s in (1, 2)]
    for m in members:
        m.lm_head.weight.data *= 8
        m.to(torch.bfloat16)
    ids, mask = ids_and_mask()
    # positive weights keep the bf16 arithmetic they always had; it is exact for a single member
    w = [1.0, 0.0] if normalize else [1.5, -0.5]
    ens = TeacherEnsemble(members, w, "product", normalize=normalize)
    z0, z1 = (raw_logits(m, ids, mask) for m in members)
    lp = torch.log_softmax(w[0] * z0 + w[1] * z1, -1)
    ref = float(-(lp.exp() * lp).sum(-1)[mask.bool()].mean())
    assert ens.check_target(ids, mask, effective_vocab=V)["entropy"] == pytest.approx(ref, abs=1e-5)
    with torch.no_grad():
        out = ens(input_ids=ids, attention_mask=mask).logits
    assert abs(float(-(out.exp() * out).sum(-1)[mask.bool()].mean()) - ref) > 1e-4


# ------------------------------------------------------------------------------------------- TRL trainer
PROMPTS = Dataset.from_list([{"prompt": f"{a}+{b}="} for a in range(4) for b in range(4)])


@pytest.fixture(scope="module")
def tokenizer():
    return build_char_tokenizer()


def with_head(body, head: torch.Tensor):
    m = copy.deepcopy(body)
    with torch.no_grad():
        m.lm_head.weight.copy_(head)
    return m


def distill(tokenizer, tmp_path, name, student, teacher, copy_student=True, **extra):
    """Train (a copy of) ``student``; return (flat weights, first logged loss, record)."""
    args = {
        "max_steps": 3,
        "learning_rate": 0.5,
        "optim": "sgd",
        "per_device_train_batch_size": 4,
        "max_completion_length": 6,
        "logging_steps": 1,
        "use_cpu": True,
        **extra,
    }
    exp = ExperimentConfig(
        study_id="signed",
        run_name=name,
        model=ModelSpec("tiny"),
        data=DataSpec("toy"),
        trainer=TrainerSpec("distillation", args),
        seed=0,
        output_dir=str(tmp_path),
    )
    run = build_run(
        exp,
        train_dataset=PROMPTS,
        model=copy.deepcopy(student) if copy_student else student,
        processing_class=tokenizer,
        teacher_model=teacher,
    )
    record = run.train()
    loss = next(e["loss"] for e in run.trainer.state.log_history if "loss" in e)
    flat = torch.cat([p.detach().flatten() for p in run.trainer.model.parameters()])
    return flat, loss, record


@pytest.mark.integration
def test_distillation_trainer_follows_the_signed_target(tokenizer, tmp_path):
    """Members sharing one body have the ordinary single-model equivalent head W_A + W_T − W_B."""
    n = len(tokenizer)
    student = build_tiny_llama(n, seed=0)
    w_a = student.lm_head.weight.detach()
    g = torch.Generator().manual_seed(1)
    w_t, w_b = (torch.randn(w_a.shape, generator=g) * 0.3 for _ in range(2))
    anchor, t, b = copy.deepcopy(student), with_head(student, w_t), with_head(student, w_b)
    start = torch.cat([p.detach().flatten() for p in student.parameters()])

    delta, _, record = distill(tokenizer, tmp_path, "delta", student, TeacherEnsemble.delta(anchor, [(t, b)]))
    plain, _, _ = distill(tokenizer, tmp_path, "plain", student, with_head(student, w_a + w_t - w_b))
    moved = float((plain - start).abs().max())
    assert moved > 1e-3
    torch.testing.assert_close(delta, plain, rtol=0, atol=1e-3 * moved)
    # negative control: the endpoint target trains a different student
    end, _, _ = distill(tokenizer, tmp_path, "endpoint", student, TeacherEnsemble.endpoint(anchor, [t]))
    assert float((end - plain).abs().max()) > 0.1 * moved
    # same-origin reduction: the endpoint of one teacher is plain distillation from it
    single, _, _ = distill(tokenizer, tmp_path, "single", student, t)
    torch.testing.assert_close(end, single, rtol=0, atol=1e-3 * moved)

    teacher = record["teacher_model"]
    assert teacher["names"] == ["anchor", "teacher0", "base0"] and teacher["mode"] == "product"
    assert teacher["weights"] == [1.0, 1.0, -1.0]
    assert len({x["weights_sha256"] for x in teacher["teachers"]}) == 3


@pytest.mark.integration
def test_null_delta_leaves_the_student_at_its_anchor(tokenizer, tmp_path):
    n = len(tokenizer)
    student, t = build_tiny_llama(n, seed=0), build_tiny_llama(n, seed=1)
    null = TeacherEnsemble.delta(copy.deepcopy(student), [(t, copy.deepcopy(t))])
    assert len(null.teachers) == 3
    start = torch.cat([p.detach().flatten() for p in student.parameters()])
    flat, loss, _ = distill(tokenizer, tmp_path, "null", student, null)
    assert abs(loss) < 1e-6 and float((flat - start).abs().max()) < 1e-5
    _, other_loss, _ = distill(tokenizer, tmp_path, "nonnull", student, t)
    assert other_loss > 1e-4


@pytest.mark.integration
@pytest.mark.parametrize("role", ["anchor", "base", "endpoint", "reference", "mixture"])
def test_the_live_student_cannot_be_an_ensemble_member(tokenizer, tmp_path, role):
    n = len(tokenizer)
    t, b = build_tiny_llama(n, seed=1), build_tiny_llama(n, seed=2)

    def ensemble(s):
        return {
            "anchor": lambda: TeacherEnsemble.delta(s, [(t, b)]),
            "base": lambda: TeacherEnsemble.delta(b, [(t, s)]),
            "endpoint": lambda: TeacherEnsemble.endpoint(s, [t, b]),
            "reference": lambda: TeacherEnsemble.extrapolated(t, s),
            "mixture": lambda: TeacherEnsemble([s, t]),
        }[role]()

    student = build_tiny_llama(n, seed=0)
    start = torch.cat([p.detach().flatten() for p in student.parameters()]).clone()
    frozen_copy = ensemble(copy.deepcopy(student))
    flat, _, record = distill(tokenizer, tmp_path, "copy", student, frozen_copy, copy_student=False)
    assert record["status"] == "completed" and float((flat - start).abs().max()) > 1e-4
    student = build_tiny_llama(n, seed=0)
    with pytest.raises(RuntimeError, match="is in train mode"):
        distill(tokenizer, tmp_path, "live", student, ensemble(student), copy_student=False)


@pytest.mark.integration
def test_bf16_true_on_cpu_runs_the_loss_outside_autocast(tokenizer, tmp_path, monkeypatch):
    """The docstring's autocast note, for λ = 1.25 (whose ``w·h`` is not exact in bf16)."""
    import trl.trainer.distillation_trainer as module

    original, seen = module._chunked_divergence_loss, []

    def spy(student_h, teacher_h, *args, **kwargs):
        seen.append((torch.is_autocast_enabled("cpu"), student_h.dtype, teacher_h.dtype))
        return original(student_h, teacher_h, *args, **kwargs)

    monkeypatch.setattr(module, "_chunked_divergence_loss", spy)
    n = len(tokenizer)
    student, t = build_tiny_llama(n, seed=0), build_tiny_llama(n, seed=1)
    ens = TeacherEnsemble.extrapolated(t, copy.deepcopy(student))
    _, on, _ = distill(tokenizer, tmp_path, "bf16", student, ens, bf16=True)
    _, off, _ = distill(tokenizer, tmp_path, "fp32", student, ens, bf16=False)
    assert len(seen) == 6 and set(seen) == {(False, torch.float32, torch.float32)}
    assert on == off
