"""最佳化、遮罩、狀態還原、模型介面的回歸測試（2026-12-03 審查修正）。"""

from __future__ import annotations

import copy
import warnings

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.optimizer import register_optimizer_step_pre_hook
from transformers.activations import ACT2FN

from research_rl.models.efficient_ffn import FusedSwiGLUMLP
from research_rl.models.expert_manager import ExpertManager
from research_rl.models.ffn_channels import ChannelSelection, setup_channel_training
from research_rl.models.model_interface import ModelInterfaceError, find_swiglu_ffns
from research_rl.models.parameter_mask import MaskError, ParameterMask
from research_rl.models.tiny import build_tiny_llama
from research_rl.optim import (
    DisplacementLedger,
    HookedOptimizer,
    MaskRule,
    P2PriorRule,
    TaskVector,
    UpdateRule,
    register_gradient_masks,
)
from research_rl.state import best_of_depth


def linear(seed=0):
    torch.manual_seed(seed)
    return nn.Linear(4, 3, bias=False)


def half_mask(shape=(3, 4)):
    m = torch.zeros(shape, dtype=torch.bool)
    m[:, :2] = True
    return m


def lm_backward(model):
    ids = torch.arange(12, device=next(model.parameters()).device).reshape(2, 6) % 40
    model(input_ids=ids, labels=ids).loss.backward()


# ------------------------------------------------------------------ 1 裝置
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="需要 MPS")
def test_gradient_mask_follows_model_to_mps():
    model = build_tiny_llama(40)
    handle = setup_channel_training(model, ChannelSelection({0: [1, 5]}))
    model.to("mps")
    lm_backward(model)
    grads = {n: p.grad.cpu() for n, p in model.named_parameters()}
    for n, m in handle.mask.items():
        assert torch.count_nonzero(grads[n][~m]) == 0, n
    assert any(torch.count_nonzero(g) for g in grads.values())
    handle.remove()


def test_gradient_mask_works_when_switching_back_to_first_device():
    model = linear()
    register_gradient_masks(model, ParameterMask({"weight": half_mask()}))
    model(torch.ones(2, 4)).sum().backward()
    assert torch.equal(model.weight.grad != 0, half_mask())


# ------------------------------------------------------------------ 2 GradScaler
def scaled_steps(make, wrap, *, unscale, inf=False, steps=3):
    model = linear()
    opt = make(model.parameters())
    if wrap:
        opt = HookedOptimizer(opt, model.named_parameters())
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    x = torch.ones(2, 4)
    for _ in range(steps):
        opt.zero_grad()
        scaler.scale(model(x).pow(2).sum()).backward()
        if inf:
            model.weight.grad[0, 0] = float("inf")
        if unscale:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    return model.weight.detach()


MAKERS = {
    "sgd": lambda p: torch.optim.SGD(p, lr=1e-3, fused=True),
    "adamw": lambda p: torch.optim.AdamW(p, lr=1e-3, fused=True),
}


@pytest.mark.parametrize("unscale", [False, True])
@pytest.mark.parametrize("kind", list(MAKERS))
def test_grad_scaler_with_fused_inner_matches_unwrapped(kind, unscale):
    a = scaled_steps(MAKERS[kind], False, unscale=unscale)
    b = scaled_steps(MAKERS[kind], True, unscale=unscale)
    assert torch.equal(a, b)
    assert not torch.equal(b, linear().weight)


@pytest.mark.parametrize("unscale", [False, True])
@pytest.mark.parametrize("kind", list(MAKERS))
def test_grad_scaler_skips_inf_step(kind, unscale):
    assert torch.equal(scaled_steps(MAKERS[kind], True, unscale=unscale, inf=True), linear().weight)


@pytest.mark.parametrize("kind", list(MAKERS))
def test_fused_without_scaler_bit_identical(kind):
    a, b = linear(), linear()
    oa = MAKERS[kind](a.parameters())
    ob = HookedOptimizer(MAKERS[kind](b.parameters()), b.named_parameters())
    for i in range(4):
        for m, o in ((a, oa), (b, ob)):
            o.zero_grad()
            m(torch.full((2, 4), 1.0 + i)).pow(2).sum().backward()
            o.step()
    assert torch.equal(a.weight, b.weight)


# ------------------------------------------------------------------ 3 遮罩名稱
def test_mask_rule_rejects_prefixed_name_and_is_not_kept():
    model = linear()
    inner = torch.optim.SGD(model.parameters(), lr=0.1)
    rule = MaskRule(ParameterMask({"module.weight": half_mask()}))
    with pytest.raises(MaskError, match=r"module\.weight"):
        HookedOptimizer(inner, model.named_parameters(), [rule])
    opt = HookedOptimizer(inner, model.named_parameters())
    with pytest.raises(MaskError):
        opt.add_rule(rule)
    assert opt.rules == []


def test_mask_rule_rejects_tied_alias_and_wrong_shape():
    model = nn.ModuleDict({"emb": linear(), "head": linear()})
    model["head"].weight = model["emb"].weight
    inner = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(MaskError, match=r"head\.weight"):
        HookedOptimizer(
            inner, model.named_parameters(), [MaskRule(ParameterMask({"head.weight": half_mask()}))]
        )
    with pytest.raises(MaskError, match="shape"):
        HookedOptimizer(
            inner, model.named_parameters(), [MaskRule(ParameterMask({"emb.weight": half_mask((2, 4))}))]
        )


def test_mask_for_unoptimised_known_parameter_is_accepted_and_holds_after_add_param_group():
    model = nn.ModuleDict({"a": linear(), "b": linear(1)})
    rule = MaskRule(ParameterMask({"b.weight": torch.zeros(3, 4, dtype=torch.bool)}))
    opt = HookedOptimizer(
        torch.optim.AdamW(model["a"].parameters(), lr=0.1), model.named_parameters(), [rule]
    )
    opt.add_param_group({"params": list(model["b"].parameters())})
    before = model["b"].weight.detach().clone()
    (model["a"].weight.sum() + model["b"].weight.sum()).backward()
    opt.step()
    assert torch.equal(model["b"].weight, before)


def test_mask_restored_from_checkpoint_is_checked():
    model = linear()
    rule = MaskRule(ParameterMask({"weight": half_mask()}), store_mask_in_checkpoint=True)
    HookedOptimizer(torch.optim.SGD(model.parameters(), lr=0.1), model.named_parameters(), [rule])
    other = MaskRule(ParameterMask({"module.weight": half_mask()}), store_mask_in_checkpoint=True)
    with pytest.raises(MaskError):
        rule.load_state_dict(other.state_dict())


# ------------------------------------------------------------------ 4 非有限梯度
@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_frozen_gradient_is_zeroed_in_hook(bad):
    model = linear()
    register_gradient_masks(model, ParameterMask({"weight": half_mask()}))
    up = torch.ones(3, 4)
    up[1, 3] = bad
    (model.weight * up).sum().backward()
    assert torch.equal(model.weight.grad, half_mask().float())
    assert torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), 1.0))


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_frozen_gradient_is_zeroed_in_mask_rule(bad):
    model = linear()
    before = model.weight.detach().clone()
    inner = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
    opt = HookedOptimizer(
        inner, model.named_parameters(), [MaskRule(ParameterMask({"weight": half_mask()}))], clip_norm=1.0
    )
    model.weight.grad = torch.ones(3, 4)
    model.weight.grad[1, 3] = bad
    grad = model.weight.grad
    opt.step()
    assert model.weight.grad is grad and torch.isfinite(model.weight).all()
    assert torch.equal(model.weight[:, 2:], before[:, 2:])
    assert not torch.equal(model.weight[:, :2], before[:, :2])
    assert torch.count_nonzero(inner.state[model.weight]["exp_avg"][:, 2:]) == 0


# ------------------------------------------------------------------ 5 通道凍結
def channel_setup(**kw):
    model = build_tiny_llama(40)
    return model, setup_channel_training(model, ChannelSelection({0: [1, 2]}), **kw)


def test_channel_training_without_rule_warns_once():
    model, handle = channel_setup()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    lm_backward(model)
    with pytest.warns(UserWarning, match="without the handle's MaskRule"):
        opt.step()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt.step()
    handle.remove()


def test_channel_training_strict_raises_before_anything_moves():
    model, handle = channel_setup(enforcement="error")
    before = copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    lm_backward(model)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="MaskRule"):
            opt.step()
    # 包裝器沒有接上規則也要被發現
    with pytest.raises(RuntimeError, match="MaskRule"):
        HookedOptimizer(opt, model.named_parameters()).step()
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    handle.remove()
    opt.step()


@pytest.mark.parametrize("late", [False, True])
def test_channel_training_with_rule_is_silent(late):
    model = build_tiny_llama(40)
    if late:
        opt = HookedOptimizer(torch.optim.AdamW(model.parameters(), lr=1e-2), model.named_parameters())
    handle = setup_channel_training(model, ChannelSelection({0: [1]}), enforcement="error")
    if late:
        opt.add_rule(handle.rules[0])
    else:
        opt = HookedOptimizer(
            torch.optim.AdamW(model.parameters(), lr=1e-2), model.named_parameters(), handle.rules
        )
    before = copy.deepcopy(model.state_dict())
    lm_backward(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt.step()
    for n, m in handle.mask.items():
        assert torch.equal(model.state_dict()[n][~m], before[n][~m])
    # 不相關的最佳化器不受影響
    other = linear()
    other(torch.ones(1, 4)).sum().backward()
    torch.optim.SGD(other.parameters(), lr=0.1).step()
    handle.remove()


def test_channel_training_enforcement_option():
    model, _ = channel_setup(enforcement="off")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    lm_backward(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt.step()
    with pytest.raises(ValueError, match="enforcement"):
        channel_setup(enforcement="maybe")


# ------------------------------------------------------------------ 6 專家
def test_set_trainable_clears_stale_gradients():
    model = build_tiny_llama(40)
    mgr = ExpertManager(model)
    mgr.attach()
    mgr.create_expert("a")
    mgr.create_expert("b")
    mgr.set_trainable("a")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    lm_backward(model)
    opt.step()
    backbone = mgr.backbone_fingerprint()
    mgr.set_trainable("b")
    assert all(p.grad is None for p in mgr.expert_parameters("a"))
    frozen_a = mgr.expert_fingerprint("a")
    opt.zero_grad(set_to_none=False)
    lm_backward(model)
    opt.step()
    assert mgr.expert_fingerprint("a") == frozen_a
    assert mgr.backbone_fingerprint() == backbone


# ------------------------------------------------------------------ 7 規則狀態
class Counter(UpdateRule):
    def __init__(self, name="counter", state_key=None):
        self.name = name
        self.state_key = state_key
        self.x = 0

    def post_grad(self, ctx, named_params):
        self.x += 1

    def state_dict(self):
        return {"x": self.x}

    def load_state_dict(self, state):
        self.x = state["x"]


def hooked(rules, **kw):
    model = linear()
    return HookedOptimizer(torch.optim.SGD(model.parameters(), lr=0.1), model.named_parameters(), rules, **kw)


def run(opt, n=3):
    for _ in range(n):
        opt.step()
    return opt.state_dict()


def test_rule_state_survives_added_and_reordered_rules():
    sd = run(hooked([Counter("a"), Counter("b")]))
    b, a = Counter("b"), Counter("a")
    with pytest.warns(UserWarning, match="start fresh"):
        hooked([DisplacementLedger(), b, a]).load_state_dict(sd)
    assert (a.x, b.x) == (3, 3)


def test_unmatched_rule_state_warns_or_raises_before_loading():
    sd = run(hooked([Counter("a")]))
    with pytest.warns(UserWarning, match="saved but unused"):
        hooked([]).load_state_dict(sd)
    strict = hooked([Counter("b")], strict_rule_state=True)
    with pytest.raises(ValueError, match="do not match"):
        strict.load_state_dict(sd)
    assert strict.nominal_steps == 0


@pytest.mark.parametrize("swap", [False, True])
def test_legacy_positional_rule_keys_still_load(swap):
    sd = run(hooked([DisplacementLedger(), Counter("a"), Counter("b")]))
    extra = sd["research_rl"]
    extra.pop("rules_format", None)
    extra["rules"] = {
        "0:displacement_ledger": {"total_sq_norm": {"w": 1.0}},
        "1:a": {"x": 5},
        "2:b": {"x": 7},
    }
    led, a, b = DisplacementLedger(), Counter("a"), Counter("b")
    opt = hooked([b, led, a] if swap else [led, a, b])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt.load_state_dict(sd)
    assert (a.x, b.x, led.total_sq_norm) == (5, 7, {"w": 1.0})


def test_state_key_makes_same_named_rules_order_independent():
    one, two = Counter(state_key="one"), Counter(state_key="two")
    one.x, two.x = 10, 20
    sd = hooked([one, two]).state_dict()
    n2, n1 = Counter(state_key="two"), Counter(state_key="one")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hooked([n2, n1]).load_state_dict(sd)
    assert (n1.x, n2.x) == (10, 20)
    with pytest.raises(ValueError, match="unique"):
        hooked([Counter(state_key="k"), Counter(state_key="k")])


def test_same_named_rules_without_state_key_warn():
    sd = run(hooked([Counter(), Counter()]))
    with pytest.warns(UserWarning, match="relative order"):
        hooked([Counter(), Counter()]).load_state_dict(sd)


# ------------------------------------------------------------------ 8 P2 否決
class Veto(UpdateRule):
    name = "veto"
    on = False

    def on_attach(self, optimizer):
        self.opt = optimizer

    def post_grad(self, ctx, named_params):
        if self.on:
            self.opt.request_skip()


@pytest.mark.parametrize("veto_first", [True, False])
def test_vetoed_step_does_not_advance_p2(veto_first):
    model = linear()
    tau = TaskVector({"weight": torch.randn(3, 4, generator=torch.Generator().manual_seed(1))})
    p2, veto = P2PriorRule([tau], modules=["weight"], lr=0.1), Veto()
    opt = HookedOptimizer(
        torch.optim.SGD(model.parameters(), lr=0.1),
        model.named_parameters(),
        [veto, p2] if veto_first else [p2, veto],
    )

    def step():
        opt.zero_grad()
        model(torch.ones(2, 4)).pow(2).sum().backward()
        opt.step()

    step()
    before, weight = copy.deepcopy(p2.state_dict()), model.weight.detach().clone()
    assert before["step"] == 1
    veto.on = True
    step()
    opt.request_skip()  # 事先要求的跳過不可再還原一次
    step()
    after = p2.state_dict()
    for k, v in before.items():
        assert torch.equal(after[k], v) if isinstance(v, torch.Tensor) else after[k] == v, k
    assert torch.equal(model.weight, weight)
    veto.on = False
    step()
    assert p2.step_count == 2 and not torch.equal(p2.coefficients, before["coefficients"])


# ------------------------------------------------------------------ 9 融合 FFN 的激活
class MLP(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.gate_proj = nn.Linear(4, 6, bias=False)
        self.up_proj = nn.Linear(4, 6, bias=False)
        self.down_proj = nn.Linear(6, 4, bias=False)
        self.act_fn = act

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


@pytest.mark.parametrize("name", ["gelu_pytorch_tanh", "relu", "gelu"])
def test_fused_rejects_non_silu(name):
    mlp = MLP(ACT2FN[name])
    with pytest.raises(ValueError, match="SiLU"):
        FusedSwiGLUMLP.from_mlp(mlp)
    fused = FusedSwiGLUMLP.from_mlp(MLP(nn.SiLU()))
    with pytest.raises(ValueError, match="SiLU"):
        fused.to_unfused(mlp)


@pytest.mark.parametrize("act", [nn.SiLU(), ACT2FN["silu"], ACT2FN["swish"], F.silu, lambda x: F.silu(x)])
def test_fused_accepts_silu_bit_exact(act):
    mlp = MLP(act)
    x = torch.randn(3, 4)
    fused = FusedSwiGLUMLP.from_mlp(mlp)
    gate, up = fused.gate_up_proj(x).chunk(2, dim=-1)
    assert torch.equal(fused(x), fused.down_proj(F.silu(gate) * up))


def test_from_projections_act_fn_option():
    m = MLP(nn.SiLU())
    parts = (m.gate_proj, m.up_proj, m.down_proj)
    FusedSwiGLUMLP.from_projections(*parts)
    FusedSwiGLUMLP.from_projections(*parts, act_fn=nn.SiLU())
    with pytest.raises(ValueError, match="SiLU"):
        FusedSwiGLUMLP.from_projections(*parts, act_fn=nn.ReLU())


# ------------------------------------------------------------------ 10 模型介面
def test_fused_model_gets_clear_error_and_unfused_round_trip(tmp_path):
    model = build_tiny_llama(40)
    original = model.model.layers[0].mlp
    model.model.layers[0].mlp = FusedSwiGLUMLP.from_mlp(original)
    for call in (lambda: find_swiglu_ffns(model), lambda: ExpertManager(model).attach()):
        with pytest.raises(ModelInterfaceError, match="to_unfused"):
            call()
    mgr = ExpertManager(model)
    mgr.attach([1])
    with pytest.raises(ModelInterfaceError, match="to_unfused"):
        mgr.export_merged("base", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    mgr.detach()
    model.model.layers[0].mlp = model.model.layers[0].mlp.to_unfused(original)
    model.save_pretrained(tmp_path / "ok")
    loaded = type(model).from_pretrained(tmp_path / "ok")
    ref = build_tiny_llama(40).state_dict()
    assert all(torch.equal(v, ref[k]) for k, v in loaded.state_dict().items())


# ------------------------------------------------------------------ 12 best_of_depth
def best(scores, **kw):
    s = torch.tensor(scores)
    return best_of_depth(s.unsqueeze(-1), lambda o: o.squeeze(-1), **kw)


def test_best_of_depth_never_selects_nan():
    nan, inf = float("nan"), float("inf")
    r = best([[0.5, 0.5, nan], [nan, 1.0, -inf], [0.5, nan, -inf]])
    assert r.best_depth.tolist() == [1, 2, 2]
    assert torch.isnan(r.scores[1, 0])


def test_best_of_depth_all_nan():
    nan = float("nan")
    scores = [[nan, 0.0], [nan, 1.0]]
    with pytest.raises(ValueError, match="samples \\[0\\]"):
        best(scores)
    with pytest.warns(UserWarning, match="depth 1"):
        assert best(scores, all_nan="first").best_depth.tolist() == [1, 2]
    with pytest.raises(ValueError, match="all_nan"):
        best(scores, all_nan="x")


# ------------------------------------------------------------------ 13 torch 鉤子
def test_torch_optimizer_hooks_fire_once():
    opt = hooked([])
    log = []
    opt.register_step_pre_hook(lambda o, a, k: log.append(("pre", o is opt)))
    opt.register_step_post_hook(lambda o, a, k: log.append(("post", o is opt)))
    opt.register_state_dict_pre_hook(lambda o: log.append(("sd_pre", o is opt)))
    opt.register_state_dict_post_hook(lambda o, sd: {**sd, "extra": 1})
    opt.register_load_state_dict_pre_hook(
        lambda o, sd: {k: v for k, v in sd.items() if k != "extra"}
    )
    opt.register_load_state_dict_post_hook(lambda o: log.append(("load_post", o is opt)))
    opt.step()
    sd = opt.state_dict()
    assert sd["extra"] == 1
    opt.load_state_dict(sd)
    assert log == [(k, True) for k in ("pre", "post", "sd_pre", "load_post")]
    with pytest.raises(RuntimeError, match="pre hook"):
        opt.register_step_pre_hook(lambda o, a, k: 1)
        opt.step()


def test_global_torch_hooks_are_not_fired_twice():
    opt, seen = hooked([]), []
    h = register_optimizer_step_pre_hook(lambda o, a, k: seen.append(o))
    try:
        opt.step()
    finally:
        h.remove()
    assert seen == [opt.inner]
