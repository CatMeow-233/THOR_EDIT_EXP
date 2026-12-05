"""Track B: Rapid Formula Convergence & Real Qwen3.5-0.8B Lottery-Path Explicit Distillation Benchmark.

Compares 5 matched-budget / matched-wall-clock methods across 4 evaluation targets:
  Targets:
    1. `qwen_lottery_response`: Real Qwen/Qwen3.5-0.8B activation lottery-path gating response surface
       (strictly zero-overlap ID Domain A+B vs OOD unseen Domain C + prose prompts).
    2. `luffy_rational`: p / (p + gamma)  [ID + 2x OOD extrapolation]
    3. `entropy_gated_adv`: A_hat * tanh(1 / (H + 0.2))  [ID + 2x OOD extrapolation]
    4. `log_snr_decay`: log(1 + |u|) / (1 + v^2)  [ID + 2x OOD extrapolation]

  5 Baselines:
    - b0_homo_mlp               : Homogeneous 2-layer SiLU MLP
    - b1_pure_kan               : Pure 2-layer B-spline KAN edge network
    - b2_vanilla_eql            : Classic unprotected EQL (no sqrt-eps guard, no progressive curriculum; logs NaN rate)
    - b3_discrete_gp_sr         : Matched-wall-clock discrete Genetic Programming symbolic regression
    - b4_safe_hetero_eql_kan_mdl: Ours (SafeHeteroFormulaNet + KAN fallback + 30%/70% unlock + MDL #38 hard-zero + FormulaCompiler)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from statistics import mean, stdev
from time import perf_counter
from typing import Sequence

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .compiler import CompiledFormula, FormulaCompiler
from .guards import assert_zero_hooks, clear_device_cache, verify_zero_overlap_splits
from .hetero_net import (
    SafeHeteroFormulaNet,
    bspline_basis_deg2,
    fit_safe_hetero_formula,
)

TRACK_B_METHODS: tuple[str, ...] = (
    "b0_homo_mlp",
    "b1_pure_kan",
    "b2_vanilla_eql",
    "b3_discrete_gp_sr",
    "b4_safe_hetero_eql_kan_mdl",
)


@dataclass(frozen=True)
class FormulaSurfaceDataset:
    name: str
    description: str
    feature_names: tuple[str, ...]
    target_mse: float
    x_train: Tensor
    y_train: Tensor
    x_val: Tensor
    y_val: Tensor
    x_test_id: Tensor
    y_test_id: Tensor
    x_test_ood: Tensor
    y_test_ood: Tensor
    metadata: dict[str, object]


# ---------------------------------------------------------------------------
# 1. Analytical & Real Qwen3.5-0.8B Lottery-Path Datasets
# ---------------------------------------------------------------------------

def build_analytical_surfaces(*, n_train: int = 320, n_val: int = 128, n_test: int = 160, seed: int = 202648) -> list[FormulaSurfaceDataset]:
    """Build the 3 known nonlinear RL/math analytical targets with ID + 2x OOD extrapolation splits."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    def _rand(n: int, lo: float, hi: float) -> Tensor:
        return torch.rand(n, generator=g, dtype=torch.float32) * (hi - lo) + lo

    def _rand_signed_ood(n: int, lo_abs: float, hi_abs: float) -> Tensor:
        half = n // 2
        pos = _rand(half, lo_abs, hi_abs)
        neg = -_rand(n - half, lo_abs, hi_abs)
        return torch.cat([pos, neg], dim=0)

    # 1. LUFFY rational shaping: p / (p + gamma)
    def _luffy_split(n: int, p_rng: tuple[float, float], g_rng: tuple[float, float]) -> tuple[Tensor, Tensor]:
        p = _rand(n, *p_rng)
        gam = _rand(n, *g_rng)
        x = torch.stack([p, gam], dim=-1)
        y = p / (p + gam)
        return x, y

    luffy_tr = _luffy_split(n_train, (0.05, 0.95), (0.05, 0.50))
    luffy_va = _luffy_split(n_val, (0.05, 0.95), (0.05, 0.50))
    luffy_id = _luffy_split(n_test, (0.05, 0.95), (0.05, 0.50))
    luffy_ood = _luffy_split(n_test, (0.95, 1.90), (0.50, 1.00))

    # 2. Smooth entropy-gated advantage: A_hat * tanh(1 / (H + 0.2))
    def _ent_adv_split(n: int, ood: bool) -> tuple[Tensor, Tensor]:
        if not ood:
            a = _rand(n, -1.0, 1.0)
            h = _rand(n, 0.10, 1.00)
        else:
            a = _rand_signed_ood(n, 1.0, 2.0)
            h = _rand(n, 0.05, 2.00)
        x = torch.stack([a, h], dim=-1)
        y = a * torch.tanh(1.0 / (h + 0.2))
        return x, y

    ent_tr = _ent_adv_split(n_train, False)
    ent_va = _ent_adv_split(n_val, False)
    ent_id = _ent_adv_split(n_test, False)
    ent_ood = _ent_adv_split(n_test, True)

    # 3. Log-SNR decay: log(1 + |u|) / (1 + v^2)
    def _log_snr_split(n: int, ood: bool) -> tuple[Tensor, Tensor]:
        if not ood:
            u = _rand(n, -1.5, 1.5)
            v = _rand(n, -1.0, 1.0)
        else:
            u = _rand_signed_ood(n, 1.5, 3.0)
            v = _rand_signed_ood(n, 1.0, 2.0)
        x = torch.stack([u, v], dim=-1)
        y = torch.log(1.0 + u.abs()) / (1.0 + v * v)
        return x, y

    snr_tr = _log_snr_split(n_train, False)
    snr_va = _log_snr_split(n_val, False)
    snr_id = _log_snr_split(n_test, False)
    snr_ood = _log_snr_split(n_test, True)

    return [
        FormulaSurfaceDataset(
            name="luffy_rational",
            description="LUFFY rational policy shaping: p / (p + gamma) with 2x OOD input extrapolation",
            feature_names=("p", "gamma"),
            target_mse=2e-3,
            x_train=luffy_tr[0], y_train=luffy_tr[1],
            x_val=luffy_va[0], y_val=luffy_va[1],
            x_test_id=luffy_id[0], y_test_id=luffy_id[1],
            x_test_ood=luffy_ood[0], y_test_ood=luffy_ood[1],
            metadata={"ground_truth": "p / (p + gamma)", "id_range": "p in [0.05,0.95], gamma in [0.05,0.50]", "ood_range": "2x range"},
        ),
        FormulaSurfaceDataset(
            name="entropy_gated_adv",
            description="Smooth entropy-gated advantage: A_hat * tanh(1 / (H + 0.2)) with 2x OOD input extrapolation",
            feature_names=("A_hat", "H"),
            target_mse=2e-3,
            x_train=ent_tr[0], y_train=ent_tr[1],
            x_val=ent_va[0], y_val=ent_va[1],
            x_test_id=ent_id[0], y_test_id=ent_id[1],
            x_test_ood=ent_ood[0], y_test_ood=ent_ood[1],
            metadata={"ground_truth": "A_hat * tanh(1 / (H + 0.2))", "id_range": "A_hat in [-1,1], H in [0.1,1.0]", "ood_range": "2x range"},
        ),
        FormulaSurfaceDataset(
            name="log_snr_decay",
            description="Logarithmic SNR decay: log(1 + |u|) / (1 + v^2) with 2x OOD input extrapolation",
            feature_names=("u", "v"),
            target_mse=2e-3,
            x_train=snr_tr[0], y_train=snr_tr[1],
            x_val=snr_va[0], y_val=snr_va[1],
            x_test_id=snr_id[0], y_test_id=snr_id[1],
            x_test_ood=snr_ood[0], y_test_ood=snr_ood[1],
            metadata={"ground_truth": "log(1 + |u|) / (1 + v^2)", "id_range": "u in [-1.5,1.5], v in [-1,1]", "ood_range": "2x range"},
        ),
    ]


@dataclass(frozen=True)
class _PromptRecord:
    id: str
    prompt: str
    content: str
    domain: str


def _build_lottery_prompt_splits(*, quick: bool) -> dict[str, list[_PromptRecord]]:
    """Build strictly zero-overlap ID (Domain A+B) and OOD (Domain C) prompt splits for Qwen activation tracing."""
    from research_rl.blackbox_tlc_nsr.real_tasks import interpret as ast_interpret
    from .guards import normalize_text

    n_tr = 24 if quick else 96
    n_va = 12 if quick else 32
    n_id = 16 if quick else 48
    n_ood = 16 if quick else 48

    rng = random.Random(20264899)
    used: set[str] = set()

    def _collect_ab(count: int, split_name: str) -> list[_PromptRecord]:
        items: list[_PromptRecord] = []
        half = count // 2
        # Unique Domain A arithmetic/modular prompts
        idx = 0
        while len(items) < half:
            a = rng.randint(51, 149)
            b = rng.randint(11, 59)
            c = rng.randint(3, 23)
            style = idx % 4
            if style == 0:
                prompt = f"Compute {a} + {b}. Reply with ONLY the integer."
                content = f"tb_a0:{a}+{b}"
            elif style == 1:
                prompt = f"Compute {a} + {b} - {c}. Reply with ONLY the integer."
                content = f"tb_a1:{a}+{b}-{c}"
            elif style == 2:
                mod = c + 4
                prompt = f"Compute ({a} + {b}) % {mod}. Reply with ONLY the integer."
                content = f"tb_a2:({a}+{b})%{mod}"
            else:
                k = rng.randint(2, 6)
                prompt = f"Compute ({k} * {b}) - {c}. Reply with ONLY the integer."
                content = f"tb_a3:({k}*{b})-{c}"
            pk, ck = normalize_text(prompt), normalize_text(content)
            if pk not in used and ck not in used:
                used.add(pk)
                used.add(ck)
                items.append(_PromptRecord(id=f"tb-{split_name}-a-{len(items):03d}", prompt=prompt, content=content, domain="a"))
            idx += 1

        # Unique Domain B Python AST code tracing prompts
        b_added = 0
        while b_added < (count - half):
            x = rng.randint(41, 120)
            d = rng.randint(3, 25)
            style = b_added % 4
            if style == 0:
                src = f"x = {x}\nx = x + {d}"
            elif style == 1:
                src = f"x = {x}\ny = {d}\nx = x - y"
            elif style == 2:
                thresh = rng.randint(45, 110)
                src = f"x = {x}\nif x > {thresh}:\n    x = x - {d}\nelse:\n    x = x + {d}"
            else:
                src = f"x = {x}\nif x % 2 == 0:\n    x = x // 2\nelse:\n    x = x + {d}"
            _ = ast_interpret(src)
            prompt = f"Execute the Python snippet and reply with ONLY the final integer x:\n{src}"
            pk, ck = normalize_text(prompt), normalize_text(src)
            if pk not in used and ck not in used:
                used.add(pk)
                used.add(ck)
                b_added += 1
                items.append(_PromptRecord(id=f"tb-{split_name}-b-{b_added - 1:03d}", prompt=prompt, content=src, domain="b"))
        return items

    tr = _collect_ab(n_tr, "tb_train")
    va = _collect_ab(n_va, "tb_val")
    tid = _collect_ab(n_id, "tb_test_id")

    # Unseen OOD Domain C prompts (4-state cyclic FSM + boolean logic rules)
    states = ("A", "B", "C", "D")
    ood: list[_PromptRecord] = []
    fsm_pool = [
        (s0, st1, st0, g1, g2)
        for s0 in states
        for st1 in (1, 2, 3)
        for st0 in (1, 2, 3)
        if st1 != st0
        for g1 in (0, 1)
        for g2 in (0, 1)
    ]
    rng.shuffle(fsm_pool)
    for s0, st1, st0, g1, g2 in fsm_pool:
        if len(ood) >= n_ood // 2:
            break
        prompt = (
            f"Cycle: A -> B -> C -> D -> A.\n"
            f"Transition: signal 1 advances +{st1}; signal 0 advances +{st0}.\n"
            f"Initial state {s0}. Input sequence [{g1}, {g2}].\n"
            f"Reply with ONLY the final letter (A, B, C, or D)."
        )
        content = f"tb_fsm:{s0}:{st1}:{st0}:{g1}:{g2}"
        pk, ck = normalize_text(prompt), normalize_text(content)
        if pk not in used and ck not in used:
            used.add(pk)
            used.add(ck)
            ood.append(_PromptRecord(id=f"tb-ood-fsm-{len(ood):03d}", prompt=prompt, content=content, domain="c_fsm"))

    rules = (
        "(P AND (NOT Q)) OR (Q AND R)",
        "(P OR Q) AND (NOT R)",
        "(NOT P) OR (Q AND (NOT R))",
        "(P AND R) OR ((NOT P) AND Q)",
        "(P AND Q) OR ((NOT Q) AND R)",
        "((NOT P) AND (NOT R)) OR (P AND Q)",
    )
    bool_pool = [(rid, pv, qv, rv) for rid in range(len(rules)) for pv in (False, True) for qv in (False, True) for rv in (False, True)]
    rng.shuffle(bool_pool)
    for rid, pv, qv, rv in bool_pool:
        if len(ood) >= n_ood:
            break
        prompt = (
            f"Logic rule: {rules[rid]}.\n"
            f"Assignments: P={str(pv).upper()}, Q={str(qv).upper()}, R={str(rv).upper()}.\n"
            f"Reply with ONLY TRUE or FALSE."
        )
        content = f"tb_bool:{rid}:{int(pv)}{int(qv)}{int(rv)}"
        pk, ck = normalize_text(prompt), normalize_text(content)
        if pk not in used and ck not in used:
            used.add(pk)
            used.add(ck)
            ood.append(_PromptRecord(id=f"tb-ood-bool-{len(ood):03d}", prompt=prompt, content=content, domain="c_bool"))

    splits = {"train": tr, "val": va, "test_id": tid, "test_ood": ood}
    verify_zero_overlap_splits(splits)
    return splits


@torch.no_grad()
def extract_qwen_lottery_surface(
    runtime=None,
    *,
    quick: bool = False,
    lottery_keep_ratio: float = 0.25,
    chunk_size: int = 16,
    seed: int = 202648,
) -> FormulaSurfaceDataset:
    """Extract real Qwen/Qwen3.5-0.8B activation lottery-path gating response surface (ID + OOD).

    If `runtime` is None (CPU unit-test mock mode), synthesizes a realistic deterministic surrogate
    surface with identical feature schema so unit tests run cleanly without loading the 0.8B model.
    """
    splits = _build_lottery_prompt_splits(quick=quick)
    overlap_audit = verify_zero_overlap_splits(splits)
    feature_names = ("h_norm", "entropy", "margin", "act_ratio")

    if runtime is None:
        # Deterministic CPU mock surface for stdlib unittest
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def _mock(n: int, ood: bool) -> tuple[Tensor, Tensor]:
            h_norm = torch.rand(n, generator=g) * (0.6 if not ood else 0.7) + (0.3 if not ood else 0.7)
            ent = torch.rand(n, generator=g) * (0.7 if not ood else 0.85) + 0.05
            margin = torch.clamp(1.0 - ent + torch.randn(n, generator=g) * 0.08, 0.02, 0.99)
            act_r = torch.rand(n, generator=g) * 0.5 + 0.35
            x = torch.stack([h_norm, ent, margin, act_r], dim=-1)
            # Smooth nonlinear response mimicking real lottery-path retention
            y = torch.clamp(
                0.75 * margin / torch.sqrt(margin * margin + 0.12) * torch.tanh(1.1 / (ent + 0.25))
                + 0.20 * act_r
                - 0.08 * h_norm
                + torch.randn(n, generator=g) * 0.01,
                0.05,
                1.0,
            )
            return x, y

        tr_x, tr_y = _mock(len(splits["train"]), False)
        va_x, va_y = _mock(len(splits["val"]), False)
        id_x, id_y = _mock(len(splits["test_id"]), False)
        ood_x, ood_y = _mock(len(splits["test_ood"]), True)
        return FormulaSurfaceDataset(
            name="qwen_lottery_response",
            description="Mock CPU activation lottery-path response surface (unit test mode)",
            feature_names=feature_names,
            target_mse=5e-3,
            x_train=tr_x, y_train=tr_y,
            x_val=va_x, y_val=va_y,
            x_test_id=id_x, y_test_id=id_y,
            x_test_ood=ood_x, y_test_ood=ood_y,
            metadata={"mode": "mock_cpu", "overlap_audit": overlap_audit},
        )

    # Real Qwen/Qwen3.5-0.8B extraction under pristine weights and guaranteed zero remaining hooks
    runtime.assert_pristine()
    last_layer_idx = runtime.model.config.num_hidden_layers - 1
    mlp_mod = runtime.model.get_submodule(f"model.layers.{last_layer_idx}.mlp")
    down_proj = mlp_mod.down_proj
    final_norm = runtime.model.get_submodule("model.norm")

    def _extract_split(records: list[_PromptRecord]) -> tuple[Tensor, Tensor, Tensor]:
        raw_h_norms: list[float] = []
        raw_ents: list[float] = []
        raw_margins: list[float] = []
        raw_act_ratios: list[float] = []
        raw_targets: list[float] = []

        pad_id = runtime.tokenizer.pad_token_id
        for start in range(0, len(records), chunk_size):
            batch = records[start : start + chunk_size]
            enc = [runtime.encode_prompt(rec.prompt) for rec in batch]
            max_len = max(len(ids) for ids in enc)
            input_ids = torch.tensor(
                [[pad_id] * (max_len - len(ids)) + ids for ids in enc],
                dtype=torch.long,
                device=runtime.device,
            )
            attn_mask = torch.tensor(
                [[0] * (max_len - len(ids)) + [1] * len(ids) for ids in enc],
                dtype=torch.long,
                device=runtime.device,
            )

            captured: dict[str, Tensor] = {}

            def _capture_mlp_hook(_mod, inp, _out):
                # Input to down_proj is silu(gate_proj(h)) * up_proj(h) of shape (B, T, D_ff)
                captured["mlp_act"] = inp[0][:, -1, :].detach().float()

            def _capture_norm_hook(_mod, _inp, out):
                captured["last_h"] = out[:, -1, :].detach().float()

            mlp_handle = down_proj.register_forward_hook(_capture_mlp_hook)
            norm_handle = final_norm.register_forward_hook(_capture_norm_hook)
            try:
                out_full = runtime.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                    logits_to_keep=1,
                )
            finally:
                mlp_handle.remove()
                norm_handle.remove()

            last_h = captured["last_h"]                                     # (B, D)
            logits_full = out_full.logits[:, -1, :].detach().float()        # (B, V)
            mlp_act = captured["mlp_act"]                                   # (B, D_ff)

            # Build real top-25% lottery channel mask per prompt on last MLP block
            k_keep = max(1, int(round(mlp_act.shape[-1] * lottery_keep_ratio)))
            abs_act = mlp_act.abs()
            topk_vals, topk_idx = torch.topk(abs_act, k=k_keep, dim=-1)
            lottery_mask = torch.zeros_like(mlp_act)
            lottery_mask.scatter_(1, topk_idx, 1.0)

            # Run second forward with ONLY the 25% lottery path active at last-token down_proj
            def _mask_hook(_mod, inp):
                x_in = inp[0].clone()
                x_in[:, -1, :] = x_in[:, -1, :] * lottery_mask.to(dtype=x_in.dtype, device=x_in.device)
                return (x_in,)

            mask_handle = down_proj.register_forward_pre_hook(_mask_hook)
            try:
                out_lot = runtime.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                    logits_to_keep=1,
                )
            finally:
                mask_handle.remove()

            logits_lot = out_lot.logits[:, -1, :].detach().float()  # (B, V)

            # Compute dimensionless features & real lottery-path retention target per prompt
            top64_full, idx64 = torch.topk(logits_full, k=64, dim=-1)
            probs64_full = F.softmax(top64_full, dim=-1)
            logp64_full = F.log_softmax(top64_full, dim=-1)
            ent_norm = -(probs64_full * logp64_full).sum(dim=-1) / math.log(64.0)
            margin = probs64_full[:, 0] - probs64_full[:, 1]
            h_rms = torch.sqrt((last_h * last_h).mean(dim=-1) + 1e-12)
            act_energy_ratio = (topk_vals * topk_vals).sum(dim=-1) / ((abs_act * abs_act).sum(dim=-1) + 1e-12)

            # KL(p_full || p_lottery) on the top-64 support -> smooth retention score y = exp(-KL) in (0, 1]
            lot_at_idx64 = logits_lot.gather(-1, idx64)
            logp64_lot = F.log_softmax(lot_at_idx64, dim=-1)
            kl = (probs64_full * (logp64_full - logp64_lot)).sum(dim=-1).clamp(min=0.0, max=20.0)
            target_retention = torch.exp(-kl)

            raw_h_norms.extend(h_rms.cpu().tolist())
            raw_ents.extend(ent_norm.cpu().tolist())
            raw_margins.extend(margin.cpu().tolist())
            raw_act_ratios.extend(act_energy_ratio.cpu().tolist())
            raw_targets.extend(target_retention.cpu().tolist())

            clear_device_cache(runtime.device)

        h_t = torch.tensor(raw_h_norms, dtype=torch.float32)
        x_raw = torch.stack(
            [
                h_t,
                torch.tensor(raw_ents, dtype=torch.float32),
                torch.tensor(raw_margins, dtype=torch.float32),
                torch.tensor(raw_act_ratios, dtype=torch.float32),
            ],
            dim=-1,
        )
        y_t = torch.tensor(raw_targets, dtype=torch.float32)
        return x_raw, y_t, h_t

    tr_x_raw, tr_y, tr_h = _extract_split(splits["train"])
    va_x_raw, va_y, _ = _extract_split(splits["val"])
    id_x_raw, id_y, _ = _extract_split(splits["test_id"])
    ood_x_raw, ood_y, _ = _extract_split(splits["test_ood"])

    assert_zero_hooks(runtime.model, context="after Track B Qwen lottery extraction")
    runtime.assert_pristine()

    # Scale h_norm strictly by train-set 95th percentile so all 4 features are dimensionless in ~[0, 1]
    h_scale = max(float(torch.quantile(tr_h, 0.95).item()), 1e-6)
    for mat in (tr_x_raw, va_x_raw, id_x_raw, ood_x_raw):
        mat[:, 0] = (mat[:, 0] / h_scale).clamp(0.0, 2.5)

    return FormulaSurfaceDataset(
        name="qwen_lottery_response",
        description=(
            f"Real Qwen/Qwen3.5-0.8B top-{int(lottery_keep_ratio * 100)}% MLP lottery-path retention "
            "response exp(-KL(p_full || p_lottery)) with zero-overlap ID (A+B) vs OOD (C) prompts"
        ),
        feature_names=feature_names,
        target_mse=1.5e-2,
        x_train=tr_x_raw, y_train=tr_y,
        x_val=va_x_raw, y_val=va_y,
        x_test_id=id_x_raw, y_test_id=id_y,
        x_test_ood=ood_x_raw, y_test_ood=ood_y,
        metadata={
            "mode": "real_qwen3_5_0_8b",
            "layer": f"model.layers.{last_layer_idx}.mlp.down_proj",
            "lottery_keep_ratio": lottery_keep_ratio,
            "h_norm_train_p95_scale": h_scale,
            "y_train_mean": float(tr_y.mean().item()),
            "y_train_std": float(tr_y.std().item()),
            "y_ood_mean": float(ood_y.mean().item()),
            "overlap_audit": overlap_audit,
        },
    )


# ---------------------------------------------------------------------------
# 2. The 4 Predecessor Baselines (b0..b3)
# ---------------------------------------------------------------------------

class HomoSiLUMLP(nn.Module):
    """b0_homo_mlp: Traditional homogeneous 2-layer SiLU MLP."""

    def __init__(self, in_features: int, hidden_dim: int = 32, *, out_clip: tuple[float, float] | None = None, seed: int = 0) -> None:
        super().__init__()
        self.out_clip = out_clip
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 997 + 11)
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=gen)
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        squeeze = x.ndim == 1
        h = x.unsqueeze(0) if squeeze else x
        h = F.silu(self.fc1(h))
        h = F.silu(self.fc2(h))
        out = self.fc3(h).squeeze(-1)
        if self.out_clip is not None:
            out = torch.clamp(out, min=self.out_clip[0], max=self.out_clip[1])
        return out.squeeze(0) if squeeze else out


class _PureKANLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, num_intervals: int = 5, grid_range: tuple[float, float] = (-2.0, 2.0), seed: int = 0) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        lo, hi = float(grid_range[0]), float(grid_range[1])
        step = (hi - lo) / float(num_intervals)
        knots = torch.linspace(lo - 2.0 * step, hi + 2.0 * step, num_intervals + 5, dtype=torch.float32)
        self.register_buffer("knots", knots)
        self.num_basis = int(knots.numel() - 3)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 733 + 5)
        self.coeffs = nn.Parameter(torch.randn(out_dim, in_dim, self.num_basis, generator=gen) * 0.15)
        self.base_weight = nn.Parameter(torch.randn(out_dim, in_dim, generator=gen) * 0.15)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, in_dim)
        knots = self.knots.to(dtype=x.dtype, device=x.device)
        basis_list = [bspline_basis_deg2(x[:, j], knots) for j in range(self.in_dim)]
        basis = torch.stack(basis_list, dim=1)  # (B, in_dim, num_basis)
        spline_out = torch.einsum("bik,oik->bo", basis, self.coeffs.to(dtype=x.dtype))
        base_out = F.linear(F.silu(x), self.base_weight.to(dtype=x.dtype), self.bias.to(dtype=x.dtype))
        return spline_out + base_out


class PureBSplineKAN(nn.Module):
    """b1_pure_kan: Pure 2-layer B-spline KAN edge network."""

    def __init__(self, in_features: int, hidden_dim: int = 8, *, num_intervals: int = 5, seed: int = 0) -> None:
        super().__init__()
        self.l1 = _PureKANLayer(in_features, hidden_dim, num_intervals=num_intervals, seed=seed)
        self.l2 = _PureKANLayer(hidden_dim, 1, num_intervals=num_intervals, seed=seed + 101)

    def forward(self, x: Tensor) -> Tensor:
        squeeze = x.ndim == 1
        h = x.unsqueeze(0) if squeeze else x
        out = self.l2(self.l1(h)).squeeze(-1)
        return out.squeeze(0) if squeeze else out


class VanillaUnprotectedEQL(nn.Module):
    """b2_vanilla_eql: Classic unprotected EQL (Martius & Lampert 2016 / Sahoo et al. 2018).

    Includes raw identity, sin, cos, raw product (u * v), and UNPROTECTED division (u / v)
    without progressive unlock curriculum. Honestly exposes EQL's classic division/product NaN/explosion instability.
    """

    def __init__(self, in_features: int, *, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1301 + 29)
        # Layer 1 maps D -> 10 pre-activations: 2 id, 2 sin, 2 cos, 2*1 mul, 2*1 raw div
        self.w1 = nn.Linear(in_features, 10)
        # Output features: 2 + 2 + 2 + 1 + 1 = 8
        self.w2 = nn.Linear(8, 1)
        nn.init.normal_(self.w1.weight, mean=0.0, std=0.8, generator=gen)
        nn.init.normal_(self.w1.bias, mean=0.0, std=0.2, generator=gen)
        nn.init.normal_(self.w2.weight, mean=0.0, std=0.4, generator=gen)
        nn.init.zeros_(self.w2.bias)

    def forward(self, x: Tensor) -> Tensor:
        squeeze = x.ndim == 1
        h = x.unsqueeze(0) if squeeze else x
        z = self.w1(h)
        f_id = z[:, 0:2]
        f_sin = torch.sin(z[:, 2:4])
        f_cos = torch.cos(z[:, 4:6])
        f_mul = z[:, 6:7] * z[:, 7:8]
        # Classic unprotected EQL division (no sqrt(v^2 + eps) shield!)
        f_div = z[:, 8:9] / z[:, 9:10]
        feats = torch.cat([f_id, f_sin, f_cos, f_mul, f_div], dim=-1)
        out = self.w2(feats).squeeze(-1)
        return out.squeeze(0) if squeeze else out


# ---- b3_discrete_gp_sr: Matched-wall-clock Discrete Genetic Programming Symbolic Regression ----

@dataclass
class _GPNode:
    op: str  # "var", "const", "add", "sub", "mul", "pdiv", "log1p_abs", "sqrt_abs", "tanh"
    val: int | float | None = None
    left: _GPNode | None = None
    right: _GPNode | None = None

    def size(self) -> int:
        s = 1
        if self.left is not None:
            s += self.left.size()
        if self.right is not None:
            s += self.right.size()
        return s

    def clone(self) -> _GPNode:
        return _GPNode(
            op=self.op,
            val=self.val,
            left=self.left.clone() if self.left is not None else None,
            right=self.right.clone() if self.right is not None else None,
        )

    def eval_tensor(self, x: Tensor) -> Tensor:
        if self.op == "var":
            return x[:, int(self.val)]  # type: ignore[arg-type]
        if self.op == "const":
            return torch.full((x.shape[0],), float(self.val), dtype=x.dtype, device=x.device)  # type: ignore[arg-type]
        if self.op == "log1p_abs":
            assert self.left is not None
            return torch.log(1.0 + self.left.eval_tensor(x).abs())
        if self.op == "sqrt_abs":
            assert self.left is not None
            return torch.sqrt(self.left.eval_tensor(x).abs() + 1e-3)
        if self.op == "tanh":
            assert self.left is not None
            return torch.tanh(self.left.eval_tensor(x))
        assert self.left is not None and self.right is not None
        a = self.left.eval_tensor(x)
        b = self.right.eval_tensor(x)
        if self.op == "add":
            return (a + b).clamp(-50.0, 50.0)
        if self.op == "sub":
            return (a - b).clamp(-50.0, 50.0)
        if self.op == "mul":
            return (a * b).clamp(-50.0, 50.0)
        if self.op == "pdiv":
            return (a / torch.sqrt(b * b + 1e-4)).clamp(-50.0, 50.0)
        raise ValueError(f"Unknown GP op {self.op}")

    def to_str(self, names: tuple[str, ...]) -> str:
        if self.op == "var":
            return names[int(self.val)]  # type: ignore[arg-type]
        if self.op == "const":
            return f"{float(self.val):.3f}"  # type: ignore[arg-type]
        if self.op == "log1p_abs":
            assert self.left is not None
            return f"log(1 + |{self.left.to_str(names)}|)"
        if self.op == "sqrt_abs":
            assert self.left is not None
            return f"sqrt(|{self.left.to_str(names)}| + 0.001)"
        if self.op == "tanh":
            assert self.left is not None
            return f"tanh({self.left.to_str(names)})"
        assert self.left is not None and self.right is not None
        ls = self.left.to_str(names)
        rs = self.right.to_str(names)
        sym = {"add": "+", "sub": "-", "mul": "*", "pdiv": "/"}[self.op]
        if self.op == "pdiv":
            return f"({ls} / sqrt({rs}^2 + 0.0001))"
        return f"({ls} {sym} {rs})"


_GP_UNARY = ("log1p_abs", "sqrt_abs", "tanh")
_GP_BINARY = ("add", "sub", "mul", "pdiv")


def _gp_random_tree(rng: random.Random, n_vars: int, max_depth: int) -> _GPNode:
    if max_depth <= 0 or (max_depth < 3 and rng.random() < 0.35):
        if rng.random() < 0.7:
            return _GPNode("var", rng.randrange(n_vars))
        return _GPNode("const", round(rng.uniform(-1.5, 1.5), 3))
    if rng.random() < 0.32:
        op = rng.choice(_GP_UNARY)
        return _GPNode(op, left=_gp_random_tree(rng, n_vars, max_depth - 1))
    op = rng.choice(_GP_BINARY)
    return _GPNode(
        op,
        left=_gp_random_tree(rng, n_vars, max_depth - 1),
        right=_gp_random_tree(rng, n_vars, max_depth - 1),
    )


def _gp_collect_nodes(node: _GPNode) -> list[_GPNode]:
    out = [node]
    if node.left is not None:
        out.extend(_gp_collect_nodes(node.left))
    if node.right is not None:
        out.extend(_gp_collect_nodes(node.right))
    return out


def _gp_mutate(tree: _GPNode, rng: random.Random, n_vars: int) -> _GPNode:
    child = tree.clone()
    nodes = _gp_collect_nodes(child)
    target = rng.choice(nodes)
    r = rng.random()
    if target.op == "const" and r < 0.65:
        target.val = float(target.val) + rng.gauss(0.0, 0.25)  # type: ignore[arg-type]
    elif target.op == "var" and r < 0.5:
        target.val = rng.randrange(n_vars)
    elif target.op in _GP_BINARY and r < 0.45:
        target.op = rng.choice(_GP_BINARY)
    elif target.op in _GP_UNARY and r < 0.45:
        target.op = rng.choice(_GP_UNARY)
    else:
        repl = _gp_random_tree(rng, n_vars, max_depth=2)
        target.op, target.val, target.left, target.right = repl.op, repl.val, repl.left, repl.right
    return child


def _gp_crossover(p1: _GPNode, p2: _GPNode, rng: random.Random) -> _GPNode:
    c1 = p1.clone()
    c2 = p2.clone()
    n1 = rng.choice(_gp_collect_nodes(c1))
    n2 = rng.choice(_gp_collect_nodes(c2))
    n1.op, n1.val, n1.left, n1.right = n2.op, n2.val, n2.left, n2.right
    if c1.size() > 15:
        return p1.clone()
    return c1


def fit_discrete_gp_sr(
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    *,
    feature_names: tuple[str, ...],
    wall_budget_seconds: float,
    target_mse: float | None = None,
    pop_size: int = 48,
    seed: int = 0,
) -> dict[str, object]:
    """Run matched-wall-clock discrete genetic programming symbolic regression."""
    rng = random.Random(int(seed) * 4099 + 71)
    n_vars = int(x_train.shape[-1])
    xt = x_train.detach().cpu().float()
    yt = y_train.detach().cpu().float().reshape(-1)
    xv = x_val.detach().cpu().float()
    yv = y_val.detach().cpu().float().reshape(-1)

    t0 = perf_counter()
    pop = [_gp_random_tree(rng, n_vars, max_depth=3) for _ in range(pop_size)]

    def _fit_affine_and_eval(node: _GPNode) -> tuple[float, float, float, float]:
        with torch.no_grad():
            raw = node.eval_tensor(xt)
            if not torch.isfinite(raw).all():
                return 1e9, 1.0, 0.0, 1e9
            # Optimal affine rescaling (a * raw + b) on train set (standard linear-scaling GP-SR!)
            rm = float(raw.mean().item())
            ym = float(yt.mean().item())
            dr = raw - rm
            var_r = float((dr * dr).mean().item())
            if var_r < 1e-10:
                a, b = 0.0, ym
            else:
                cov = float((dr * (yt - ym)).mean().item())
                a = max(-10.0, min(10.0, cov / var_r))
                b = ym - a * rm
            pred_tr = a * raw + b
            tr_mse = float(F.mse_loss(pred_tr, yt).item())
            fitness = tr_mse + 1.5e-4 * node.size()
            raw_v = node.eval_tensor(xv)
            if not torch.isfinite(raw_v).all():
                return 1e9, a, b, 1e9
            v_mse = float(F.mse_loss(a * raw_v + b, yv).item())
            return fitness, a, b, v_mse

    best_node = pop[0]
    best_a, best_b = 1.0, 0.0
    best_val_mse = float("inf")
    steps_to_target: int | None = None
    wall_to_target: float | None = None
    generations = 0

    while True:
        generations += 1
        scored = []
        for ind in pop:
            fit, a, b, v_mse = _fit_affine_and_eval(ind)
            scored.append((fit, ind, a, b, v_mse))
            if v_mse < best_val_mse:
                best_val_mse = v_mse
                best_node = ind.clone()
                best_a, best_b = a, b
                if target_mse is not None and steps_to_target is None and v_mse <= target_mse:
                    steps_to_target = generations
                    wall_to_target = perf_counter() - t0
        scored.sort(key=lambda row: row[0])
        if (perf_counter() - t0) >= wall_budget_seconds and generations >= 3:
            break
        # Elitism + tournament crossover/mutation
        elites = [row[1].clone() for row in scored[:4]]
        next_pop = list(elites)
        while len(next_pop) < pop_size:
            t1 = min(rng.sample(scored, k=4), key=lambda r: r[0])[1]
            t2 = min(rng.sample(scored, k=4), key=lambda r: r[0])[1]
            if rng.random() < 0.55:
                child = _gp_crossover(t1, t2, rng)
            else:
                child = t1.clone()
            if rng.random() < 0.7:
                child = _gp_mutate(child, rng, n_vars)
            next_pop.append(child)
        pop = next_pop

    total_wall = perf_counter() - t0

    def _predict(x: Tensor) -> Tensor:
        with torch.no_grad():
            return best_a * best_node.eval_tensor(x.detach().cpu().float()) + best_b

    expr_str = f"{best_a:.4f} * ({best_node.to_str(feature_names)}) + {best_b:.4f}"
    return {
        "predict": _predict,
        "expression": expr_str,
        "node_size": best_node.size(),
        "train_wall_seconds": float(total_wall),
        "steps_executed": int(generations),
        "steps_to_target": steps_to_target,
        "wall_to_target": wall_to_target,
        "has_nan": False,
    }


def _train_gradient_baseline(
    model: nn.Module,
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    *,
    steps: int,
    lr: float,
    target_mse: float | None = None,
    weight_decay: float = 1e-4,
    clip_grad: float | None = 2.0,
) -> dict[str, object]:
    """Generic matched-step trainer for b0_homo_mlp, b1_pure_kan, and b2_vanilla_eql."""
    xt = x_train.detach().cpu().float()
    yt = y_train.detach().cpu().float().reshape(-1)
    xv = x_val.detach().cpu().float()
    yv = y_val.detach().cpu().float().reshape(-1)
    model = model.to("cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    t0 = perf_counter()
    steps_to_target: int | None = None
    wall_to_target: float | None = None
    has_nan = False
    best_val = float("inf")
    best_state: dict[str, Tensor] | None = None

    for step in range(steps):
        prog = step / float(max(steps - 1, 1))
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        pred = model(xt)
        if not torch.isfinite(pred).all():
            has_nan = True
            break
        loss = F.mse_loss(pred, yt)
        if not torch.isfinite(loss) or float(loss.item()) > 1e6:
            has_nan = True
            break
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            has_nan = True
            break
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        opt.step()
        if any(not torch.isfinite(p.data).all() for p in model.parameters()):
            has_nan = True
            break

        if step % 5 == 0 or step == steps - 1:
            with torch.no_grad():
                vp = model(xv)
                if not torch.isfinite(vp).all():
                    has_nan = True
                    break
                vm = float(F.mse_loss(vp, yv).item())
                if not math.isfinite(vm) or vm > 1e6:
                    has_nan = True
                    break
                if target_mse is not None and steps_to_target is None and vm <= target_mse:
                    steps_to_target = step + 1
                    wall_to_target = perf_counter() - t0
                if vm < best_val:
                    best_val = vm
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if not has_nan and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "train_wall_seconds": float(perf_counter() - t0),
        "steps_executed": int(steps),
        "steps_to_target": steps_to_target,
        "wall_to_target": wall_to_target,
        "has_nan": has_nan,
    }


def _safe_spearman(y_true: Tensor, y_pred: Tensor) -> float:
    a = y_true.detach().cpu().numpy().reshape(-1)
    b = y_pred.detach().cpu().numpy().reshape(-1)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    rho = spearmanr(a, b).statistic
    return 0.0 if (rho is None or not math.isfinite(float(rho))) else float(rho)


def _measure_callable_us(fn, x_single: Tensor, *, warmup: int = 80, iters: int = 1000) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(x_single)
        t0 = perf_counter()
        for _ in range(iters):
            _ = fn(x_single)
        return float((perf_counter() - t0) * 1e6 / iters)


def _agg_mean_std(vals: Sequence[float]) -> dict[str, float]:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return {"mean": float("nan"), "std": 0.0, "n": 0}
    return {
        "mean": float(mean(clean)),
        "std": float(stdev(clean)) if len(clean) > 1 else 0.0,
        "n": len(clean),
    }


def _json_safe(v: float | None) -> float | None:
    if v is None:
        return None
    return float(v) if math.isfinite(float(v)) else None


def run_track_b_benchmark(
    *,
    runtime=None,
    seeds: Sequence[int] = (0, 1, 2),
    steps: int = 280,
    max_terms: int = 5,
    quick: bool = False,
) -> dict[str, object]:
    """Run full Track B benchmark across all 4 surfaces x 5 methods x seeds."""
    if quick:
        steps = min(steps, 120)
        analytical = build_analytical_surfaces(n_train=128, n_val=64, n_test=64)
    else:
        analytical = build_analytical_surfaces(n_train=320, n_val=128, n_test=160)

    qwen_surface = extract_qwen_lottery_surface(runtime=runtime, quick=quick)
    surfaces = [qwen_surface, *analytical]

    task_reports: dict[str, dict[str, object]] = {}
    latency_summary: dict[str, dict[str, float]] = {}

    for surf in surfaces:
        per_method: dict[str, list[dict[str, object]]] = {m: [] for m in TRACK_B_METHODS}
        best_compiled_by_seed: list[dict[str, object]] = []
        lat_measurements: list[dict[str, float]] = []

        for seed in seeds:
            # 1. Run our SafeHeteroFormulaNet FIRST so GP-SR gets the EXACT matched wall-clock budget!
            ours_res = fit_safe_hetero_formula(
                surf.x_train,
                surf.y_train,
                surf.x_val,
                surf.y_val,
                feature_names=surf.feature_names,
                steps=steps,
                lr=0.03,
                max_terms=max_terms,
                target_mse=surf.target_mse,
                seed=seed,
                device="cpu",
            )
            ours_net: SafeHeteroFormulaNet = ours_res["model"]  # type: ignore[assignment]
            compiled: CompiledFormula = FormulaCompiler.compile(ours_net, max_terms=max_terms)
            eq_id = FormulaCompiler.verify_equivalence(ours_net, compiled, surf.x_test_id, atol=1e-6)
            eq_ood = FormulaCompiler.verify_equivalence(ours_net, compiled, surf.x_test_ood, atol=1e-6)
            if not (eq_id["passed"] and eq_ood["passed"]):
                raise RuntimeError(f"FormulaCompiler equivalence failed on {surf.name} seed={seed}: {eq_id}, {eq_ood}")

            with torch.no_grad():
                p_id = compiled(surf.x_test_id)
                p_ood = compiled(surf.x_test_ood)
                id_mse = float(F.mse_loss(p_id, surf.y_test_id).item())
                ood_mse = float(F.mse_loss(p_ood, surf.y_test_ood).item())
                id_sp = _safe_spearman(surf.y_test_id, p_id)
                ood_sp = _safe_spearman(surf.y_test_ood, p_ood)

            # 2. b0_homo_mlp
            mlp = HomoSiLUMLP(surf.x_train.shape[-1], hidden_dim=32, seed=seed)
            mlp_res = _train_gradient_baseline(
                mlp,
                surf.x_train,
                surf.y_train,
                surf.x_val,
                surf.y_val,
                steps=steps,
                lr=0.015,
                target_mse=surf.target_mse,
            )
            with torch.no_grad():
                mlp_id = float(F.mse_loss(mlp(surf.x_test_id), surf.y_test_id).item())
                mlp_ood = float(F.mse_loss(mlp(surf.x_test_ood), surf.y_test_ood).item())
                mlp_id_sp = _safe_spearman(surf.y_test_id, mlp(surf.x_test_id))
                mlp_ood_sp = _safe_spearman(surf.y_test_ood, mlp(surf.x_test_ood))

            lat = FormulaCompiler.benchmark_latency(
                ours_net,
                compiled,
                mlp,
                surf.x_test_id[:64],
                warmup=50 if quick else 150,
                iters=300 if quick else 1500,
            )
            lat_measurements.append(lat)

            per_method["b4_safe_hetero_eql_kan_mdl"].append(
                {
                    "seed": int(seed),
                    "id_test_mse": id_mse,
                    "id_test_spearman": id_sp,
                    "ood_test_mse": ood_mse,
                    "ood_test_spearman": ood_sp,
                    "has_nan": bool(ours_res["has_nan"]),
                    "train_wall_seconds": float(ours_res["train_wall_seconds"]),
                    "steps_to_target": ours_res["steps_to_target"],
                    "wall_to_target": _json_safe(ours_res["wall_to_target"]),  # type: ignore[arg-type]
                    "active_terms": int(compiled.active_term_count),
                    "uses_kan_fallback": bool(compiled.uses_kan_fallback),
                    "expression": compiled.expression,
                    "compiler_max_abs_err": float(max(eq_id["max_abs_err"], eq_ood["max_abs_err"])),  # type: ignore[arg-type]
                    "single_call_us": float(lat["compiled_us"]),
                    "single_call_scalar_us": float(lat["compiled_scalar_us"]),
                    "hetero_net_us": float(lat["hetero_net_us"]),
                }
            )
            best_compiled_by_seed.append(
                {
                    "seed": int(seed),
                    "expression": compiled.expression,
                    "active_terms": int(compiled.active_term_count),
                    "id_test_mse": id_mse,
                    "ood_test_mse": ood_mse,
                    "compiler_max_abs_err": float(max(eq_id["max_abs_err"], eq_ood["max_abs_err"])),  # type: ignore[arg-type]
                }
            )

            per_method["b0_homo_mlp"].append(
                {
                    "seed": int(seed),
                    "id_test_mse": mlp_id,
                    "id_test_spearman": mlp_id_sp,
                    "ood_test_mse": mlp_ood,
                    "ood_test_spearman": mlp_ood_sp,
                    "has_nan": bool(mlp_res["has_nan"]),
                    "train_wall_seconds": float(mlp_res["train_wall_seconds"]),
                    "steps_to_target": mlp_res["steps_to_target"],
                    "wall_to_target": _json_safe(mlp_res["wall_to_target"]),  # type: ignore[arg-type]
                    "active_terms": None,
                    "single_call_us": float(lat["online_mlp_us"]),
                }
            )

            # 3. b1_pure_kan
            kan = PureBSplineKAN(surf.x_train.shape[-1], hidden_dim=8, num_intervals=5, seed=seed)
            kan_res = _train_gradient_baseline(
                kan,
                surf.x_train,
                surf.y_train,
                surf.x_val,
                surf.y_val,
                steps=steps,
                lr=0.02,
                target_mse=surf.target_mse,
            )
            with torch.no_grad():
                kan_id = float(F.mse_loss(kan(surf.x_test_id), surf.y_test_id).item())
                kan_ood = float(F.mse_loss(kan(surf.x_test_ood), surf.y_test_ood).item())
                kan_id_sp = _safe_spearman(surf.y_test_id, kan(surf.x_test_id))
                kan_ood_sp = _safe_spearman(surf.y_test_ood, kan(surf.x_test_ood))
            kan_us = _measure_callable_us(kan, surf.x_test_id[:1], warmup=40, iters=200 if quick else 800)
            per_method["b1_pure_kan"].append(
                {
                    "seed": int(seed),
                    "id_test_mse": kan_id,
                    "id_test_spearman": kan_id_sp,
                    "ood_test_mse": kan_ood,
                    "ood_test_spearman": kan_ood_sp,
                    "has_nan": bool(kan_res["has_nan"]),
                    "train_wall_seconds": float(kan_res["train_wall_seconds"]),
                    "steps_to_target": kan_res["steps_to_target"],
                    "wall_to_target": _json_safe(kan_res["wall_to_target"]),  # type: ignore[arg-type]
                    "active_terms": None,
                    "single_call_us": kan_us,
                }
            )

            # 4. b2_vanilla_eql (unprotected division, NO progressive curriculum, NO clip_grad guard)
            eql = VanillaUnprotectedEQL(surf.x_train.shape[-1], seed=seed)
            eql_res = _train_gradient_baseline(
                eql,
                surf.x_train,
                surf.y_train,
                surf.x_val,
                surf.y_val,
                steps=steps,
                lr=0.03,
                target_mse=surf.target_mse,
                weight_decay=0.0,
                clip_grad=None,
            )
            eql_diverged = bool(eql_res["has_nan"])
            eql_id: float | None = None
            eql_ood: float | None = None
            eql_id_sp: float | None = None
            eql_ood_sp: float | None = None
            if not eql_diverged:
                with torch.no_grad():
                    ep_id = eql(surf.x_test_id)
                    ep_ood = eql(surf.x_test_ood)
                    if torch.isfinite(ep_id).all() and torch.isfinite(ep_ood).all():
                        v_id = float(F.mse_loss(ep_id, surf.y_test_id).item())
                        v_ood = float(F.mse_loss(ep_ood, surf.y_test_ood).item())
                        if v_id > 1e6 or v_ood > 1e6:
                            eql_diverged = True
                        else:
                            eql_id, eql_ood = v_id, v_ood
                            eql_id_sp = _safe_spearman(surf.y_test_id, ep_id)
                            eql_ood_sp = _safe_spearman(surf.y_test_ood, ep_ood)
                    else:
                        eql_diverged = True
            eql_us = _measure_callable_us(eql, surf.x_test_id[:1], warmup=40, iters=200 if quick else 800)
            per_method["b2_vanilla_eql"].append(
                {
                    "seed": int(seed),
                    "id_test_mse": eql_id,
                    "id_test_spearman": eql_id_sp,
                    "ood_test_mse": eql_ood,
                    "ood_test_spearman": eql_ood_sp,
                    "has_nan": eql_diverged,
                    "train_wall_seconds": float(eql_res["train_wall_seconds"]),
                    "steps_to_target": None if eql_diverged else eql_res["steps_to_target"],
                    "wall_to_target": None if eql_diverged else _json_safe(eql_res["wall_to_target"]),  # type: ignore[arg-type]
                    "active_terms": None,
                    "single_call_us": eql_us,
                }
            )

            # 5. b3_discrete_gp_sr (EXACT matched wall-clock budget = ours_res['train_wall_seconds'])
            gp_budget = max(0.08, float(ours_res["train_wall_seconds"]))
            gp_res = fit_discrete_gp_sr(
                surf.x_train,
                surf.y_train,
                surf.x_val,
                surf.y_val,
                feature_names=surf.feature_names,
                wall_budget_seconds=gp_budget,
                target_mse=surf.target_mse,
                pop_size=32 if quick else 48,
                seed=seed,
            )
            gp_pred = gp_res["predict"]
            gp_id_t = gp_pred(surf.x_test_id)
            gp_ood_t = gp_pred(surf.x_test_ood)
            gp_id = float(F.mse_loss(gp_id_t, surf.y_test_id).item())
            gp_ood = float(F.mse_loss(gp_ood_t, surf.y_test_ood).item())
            gp_id_sp = _safe_spearman(surf.y_test_id, gp_id_t)
            gp_ood_sp = _safe_spearman(surf.y_test_ood, gp_ood_t)
            gp_us = _measure_callable_us(gp_pred, surf.x_test_id[:1], warmup=40, iters=200 if quick else 800)
            per_method["b3_discrete_gp_sr"].append(
                {
                    "seed": int(seed),
                    "id_test_mse": gp_id,
                    "id_test_spearman": gp_id_sp,
                    "ood_test_mse": gp_ood,
                    "ood_test_spearman": gp_ood_sp,
                    "has_nan": False,
                    "train_wall_seconds": float(gp_res["train_wall_seconds"]),
                    "steps_to_target": gp_res["steps_to_target"],
                    "wall_to_target": _json_safe(gp_res["wall_to_target"]),  # type: ignore[arg-type]
                    "active_terms": int(gp_res["node_size"]),
                    "expression": str(gp_res["expression"]),
                    "single_call_us": gp_us,
                }
            )

        # Aggregate summary per method
        summary_methods: dict[str, dict[str, object]] = {}
        mlp_wall_to_target_vals = [
            float(r["wall_to_target"]) for r in per_method["b0_homo_mlp"] if r["wall_to_target"] is not None
        ]
        mlp_mean_wall_target = float(mean(mlp_wall_to_target_vals)) if mlp_wall_to_target_vals else None

        for mname in TRACK_B_METHODS:
            rows = per_method[mname]
            nan_rate = sum(1 for r in rows if r["has_nan"]) / float(len(rows))
            valid_id_mse = [float(r["id_test_mse"]) for r in rows if r["id_test_mse"] is not None and not r["has_nan"]]
            valid_ood_mse = [float(r["ood_test_mse"]) for r in rows if r["ood_test_mse"] is not None and not r["has_nan"]]
            valid_id_sp = [float(r["id_test_spearman"]) for r in rows if r["id_test_spearman"] is not None and not r["has_nan"]]
            valid_ood_sp = [float(r["ood_test_spearman"]) for r in rows if r["ood_test_spearman"] is not None and not r["has_nan"]]
            steps_hits = [int(r["steps_to_target"]) for r in rows if r["steps_to_target"] is not None]
            wall_hits = [float(r["wall_to_target"]) for r in rows if r["wall_to_target"] is not None]
            mean_wall_hit = float(mean(wall_hits)) if wall_hits else None
            speedup_vs_mlp = (
                float(mlp_mean_wall_target / max(mean_wall_hit, 1e-6))
                if (mlp_mean_wall_target is not None and mean_wall_hit is not None)
                else None
            )
            term_counts = [int(r["active_terms"]) for r in rows if r.get("active_terms") is not None]
            us_vals = [float(r["single_call_us"]) for r in rows]

            summary_methods[mname] = {
                "id_test_mse_mean": float(mean(valid_id_mse)) if valid_id_mse else None,
                "id_test_mse_std": float(stdev(valid_id_mse)) if len(valid_id_mse) > 1 else 0.0,
                "id_test_spearman_mean": float(mean(valid_id_sp)) if valid_id_sp else None,
                "ood_test_mse_mean": float(mean(valid_ood_mse)) if valid_ood_mse else None,
                "ood_test_mse_std": float(stdev(valid_ood_mse)) if len(valid_ood_mse) > 1 else 0.0,
                "ood_test_spearman_mean": float(mean(valid_ood_sp)) if valid_ood_sp else None,
                "divergence_nan_rate": float(nan_rate),
                "target_mse_reach_rate": float(len(steps_hits) / len(rows)),
                "steps_to_target_mean": float(mean(steps_hits)) if steps_hits else None,
                "wall_to_target_mean": mean_wall_hit,
                "wall_speedup_vs_homo_mlp": speedup_vs_mlp,
                "train_wall_seconds_mean": float(mean(float(r["train_wall_seconds"]) for r in rows)),
                "active_terms_mean": float(mean(term_counts)) if term_counts else None,
                "active_terms_max": max(term_counts) if term_counts else None,
                "single_call_us_mean": float(mean(us_vals)),
                "per_seed": rows,
            }

        best_compiled_by_seed.sort(key=lambda r: float(r["id_test_mse"]))
        latency_summary[surf.name] = {
            key: float(mean(m[key] for m in lat_measurements))
            for key in (
                "compiled_us",
                "compiled_scalar_us",
                "hetero_net_us",
                "online_mlp_us",
                "speedup_compiled_vs_hetero",
                "speedup_compiled_vs_online_mlp",
                "speedup_scalar_vs_online_mlp",
            )
        }

        # Honest per-surface OOD winner check
        ood_candidates = [
            (mname, float(summary_methods[mname]["ood_test_mse_mean"]))
            for mname in TRACK_B_METHODS
            if summary_methods[mname]["ood_test_mse_mean"] is not None
        ]
        ood_candidates.sort(key=lambda pair: pair[1])
        ood_winner = ood_candidates[0][0] if ood_candidates else "none"

        task_reports[surf.name] = {
            "description": surf.description,
            "feature_names": list(surf.feature_names),
            "target_mse": float(surf.target_mse),
            "sample_counts": {
                "train": int(surf.x_train.shape[0]),
                "val": int(surf.x_val.shape[0]),
                "test_id": int(surf.x_test_id.shape[0]),
                "test_ood": int(surf.x_test_ood.shape[0]),
            },
            "metadata": surf.metadata,
            "methods": summary_methods,
            "best_compiled_formula": best_compiled_by_seed[0],
            "latency_benchmark": latency_summary[surf.name],
            "ood_mse_winner": ood_winner,
            "ours_beats_all_baselines_on_ood": bool(ood_winner == "b4_safe_hetero_eql_kan_mdl"),
        }

    # Global Track B summary
    n_surfaces = len(surfaces)
    n_ood_wins = sum(1 for rep in task_reports.values() if rep["ours_beats_all_baselines_on_ood"])
    avg_nan_vanilla = float(
        mean(float(rep["methods"]["b2_vanilla_eql"]["divergence_nan_rate"]) for rep in task_reports.values())
    )
    avg_nan_ours = float(
        mean(float(rep["methods"]["b4_safe_hetero_eql_kan_mdl"]["divergence_nan_rate"]) for rep in task_reports.values())
    )
    max_comp_err = max(
        float(r["compiler_max_abs_err"])
        for rep in task_reports.values()
        for r in rep["methods"]["b4_safe_hetero_eql_kan_mdl"]["per_seed"]
    )
    max_terms_observed = max(
        int(rep["methods"]["b4_safe_hetero_eql_kan_mdl"]["active_terms_max"])
        for rep in task_reports.values()
    )

    return {
        "seeds": [int(s) for s in seeds],
        "steps": int(steps),
        "max_terms_budget": int(max_terms),
        "surfaces": task_reports,
        "global_summary": {
            "num_surfaces": n_surfaces,
            "ours_ood_wins": n_ood_wins,
            "vanilla_eql_mean_nan_rate": avg_nan_vanilla,
            "ours_mean_nan_rate": avg_nan_ours,
            "ours_max_active_terms": max_terms_observed,
            "ours_all_compiled_within_budget": bool(max_terms_observed <= max_terms),
            "compiler_max_abs_err_across_all_runs": max_comp_err,
            "compiler_equivalence_passed": bool(max_comp_err < 1e-6),
            "mean_compiled_us": float(mean(v["compiled_us"] for v in latency_summary.values())),
            "mean_compiled_scalar_us": float(mean(v["compiled_scalar_us"] for v in latency_summary.values())),
            "mean_hetero_net_us": float(mean(v["hetero_net_us"] for v in latency_summary.values())),
            "mean_online_mlp_us": float(mean(v["online_mlp_us"] for v in latency_summary.values())),
        },
    }


__all__ = [
    "FormulaSurfaceDataset",
    "HomoSiLUMLP",
    "PureBSplineKAN",
    "TRACK_B_METHODS",
    "VanillaUnprotectedEQL",
    "build_analytical_surfaces",
    "extract_qwen_lottery_surface",
    "fit_discrete_gp_sr",
    "run_track_b_benchmark",
]
