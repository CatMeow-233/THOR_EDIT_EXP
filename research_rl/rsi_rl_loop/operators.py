"""Full-stack 5-operator self-edit pool + single static GRPO baseline.

Integrates the verified surviving algorithms across all four pillars:
  - Op 0: CISPO_Positive       (clipped importance sampling positive RL + Adafactor+AutoClip + ZeroProbeWatchdog)
  - Op 1: CW_NSR_Prune         (confidence-weighted negative sample RL + Adafactor+AutoClip + ZeroProbeWatchdog)
  - Op 2: Directional_Pair_SWE (gradient-free paired +-Delta directional self-weight edit, RSI.swe spirit)
  - Op 3: FormulaGate_SPARC_Calib (explicit formula scalar gate recalibration + SPARC readout calibration)
  - Op 4: Traditional_Ridge_Fallback (closed-form RidgeClosedForm from ``traditional/`` + conservative damping)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from traditional.closed_form import RidgeClosedForm
from research_rl.blackbox_tlc_nsr.rl_audit import group_advantages, production_kernels
from research_rl.real_opt_watchdog.optimizers import (
    make_optimizer as make_realopt_optimizer,
    optimizer_state_ledger,
)
from research_rl.real_opt_watchdog.watchdog import WatchdogConfig, ZeroProbeWatchdog

from .channels import EditableQwenSystem, ScoredGeneration
from .diagnostics import DiagnosticState


OPERATOR_NAMES = (
    "CISPO_Positive",
    "CW_NSR_Prune",
    "Directional_Pair_SWE",
    "FormulaGate_SPARC_Calib",
    "Traditional_Ridge_Fallback",
)

STEP_MULTIPLIERS = (0.5, 1.0, 1.6)


@dataclass(frozen=True)
class OperatorOutcome:
    op_id: int
    op_name: str
    selected_blocks: list[int]
    step_tier: int
    step_multiplier: float
    executed: bool
    watchdog_action: str
    loss: float | None
    grad_norm: float | None
    param_delta_norm: float
    note: str


def build_adafactor_autoclip(system: EditableQwenSystem, *, lr: float = 2e-3) -> torch.optim.Optimizer:
    """Construct the surviving Adafactor + AutoClip optimizer over all editable channel params."""
    params = system.all_editable_parameters()
    return make_realopt_optimizer(
        "adafactor_autoclip",
        params,
        lr=lr,
        weight_decay=0.0,
        clip_percentile=90.0,
        clip_window=32,
        clip_warmup=4,
        record_update_evidence=True,
    )


def build_zero_probe_watchdog() -> ZeroProbeWatchdog:
    """Construct the surviving zero-extra-probe Watchdog (training scalars only)."""
    return ZeroProbeWatchdog(
        WatchdogConfig(
            window=16,
            min_history=4,
            patience=8,
            mad_multiplier=6.0,
            loss_relative_margin=0.60,
            loss_absolute_margin=0.50,
            grad_relative_margin=4.0,
            grad_absolute_margin=1e-4,
            grad_reject_multiplier=4.0,
            min_improvement=0.01,
        ),
        initial_checkpoint=0,
    )


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def _param_delta_norm(params: Sequence[nn.Parameter], before: Sequence[torch.Tensor]) -> float:
    sq = 0.0
    for p, prev in zip(params, before, strict=True):
        diff = p.detach().float() - prev.to(p.device, dtype=torch.float32)
        sq += float((diff * diff).sum().item())
    return math.sqrt(max(0.0, sq))


def _teacher_force_rollouts(
    system: EditableQwenSystem,
    rollouts: Sequence[ScoredGeneration],
    *,
    temperature: float = 0.85,
    batch_size: int = 4,
) -> list[torch.Tensor]:
    results: list[torch.Tensor] = []
    for start in range(0, len(rollouts), batch_size):
        chunk = rollouts[start:start + batch_size]
        seqs = [(g.prompt_ids, g.completion_ids) for g in chunk if len(g.completion_ids) > 0]
        if not seqs:
            continue
        results.extend(system.runtime.teacher_forcing_batch(seqs, temperature=temperature))
    return results


@torch.no_grad()
def _old_logprobs(
    system: EditableQwenSystem,
    rollouts: Sequence[ScoredGeneration],
    *,
    temperature: float = 0.85,
) -> list[torch.Tensor]:
    return [lp.detach() for lp in _teacher_force_rollouts(system, rollouts, temperature=temperature)]


def _watchdog_step(
    system: EditableQwenSystem,
    optimizer: torch.optim.Optimizer,
    watchdog: ZeroProbeWatchdog,
    active_params: list[nn.Parameter],
    loss_scalar: float,
    *,
    checkpoint_id: int,
) -> tuple[bool, str, float]:
    """Observe training scalars in ZeroProbeWatchdog (zero extra probes) and step optimizer."""
    grads = [p.grad for p in active_params if p.grad is not None]
    grad_norm = float(torch.nn.utils.get_total_norm(grads).item()) if grads else 0.0
    if not math.isfinite(loss_scalar) or not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return False, "reject_nonfinite", grad_norm
    decision = watchdog.observe(float(loss_scalar), float(grad_norm), checkpoint_id=checkpoint_id)
    if decision.action in ("reject", "stop"):
        optimizer.zero_grad(set_to_none=True)
        return False, decision.action, grad_norm
    if decision.action == "clip" and decision.grad_cap is not None:
        torch.nn.utils.clip_grad_norm_(active_params, float(decision.grad_cap))
    else:
        torch.nn.utils.clip_grad_norm_(active_params, 2.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return True, decision.action, grad_norm


def _run_cispo_positive(
    system: EditableQwenSystem,
    optimizer: torch.optim.Optimizer,
    watchdog: ZeroProbeWatchdog,
    diag: DiagnosticState,
    selected_blocks: list[int],
    step_tier: int,
    *,
    base_lr: float,
    checkpoint_id: int,
    clip_max: float = 1.25,
    kl_beta: float = 0.02,
    micro_steps: int = 2,
) -> OperatorOutcome:
    """Op 0: CISPO positive-side clipped importance sampling on selected blocks."""
    step_mult = STEP_MULTIPLIERS[step_tier]
    pos_indices = [i for i, r in enumerate(diag.support_rewards) if r == 1 and len(diag.support_rollouts[i].completion_ids) > 0]
    if not pos_indices:
        return OperatorOutcome(
            0, OPERATOR_NAMES[0], selected_blocks, step_tier, step_mult,
            False, "no_positive_samples", None, 0.0, 0.0, "No positive rollouts in dev_support batch",
        )
    pos_indices = pos_indices[:8]
    chosen = [diag.support_rollouts[i] for i in pos_indices]
    # Weight rare/low-confidence correct answers higher so tail reasoning tokens get preserved
    advantages = [1.0 + (1.0 - float(diag.support_rollouts[i].calibrated_confidence)) for i in pos_indices]

    old_lps = _old_logprobs(system, chosen)
    system.set_active_blocks(selected_blocks, include_gate=False)
    active_params = system.block_parameters(selected_blocks, include_gate=False)
    before = [p.detach().clone() for p in active_params]
    _set_optimizer_lr(optimizer, base_lr * step_mult)

    core, _ = production_kernels()
    any_ok = False
    last_wd = "noop"
    last_loss = None
    last_gn = 0.0
    for micro in range(micro_steps):
        optimizer.zero_grad(set_to_none=True)
        current_lps = _teacher_force_rollouts(system, chosen)
        total_tokens = sum(lp.numel() for lp in current_lps)
        losses = []
        for cur, old, adv in zip(current_lps, old_lps, advantages, strict=True):
            # CISPO: stop-grad clipped importance weight * log_pi * A_pos (never zeroes tail token gradients)
            ratio = (cur - old).exp()
            weight = ratio.detach().clamp(0.5, clip_max)
            cispo_loss = -(weight * cur * float(adv)).sum() / max(total_tokens, 1)
            kl = core.kl_penalty(cur, old, "low_var_kl").mean() * (cur.numel() / max(total_tokens, 1))
            losses.append(cispo_loss + kl_beta * kl)
        loss = torch.stack(losses).sum()
        last_loss = float(loss.detach().item())
        loss.backward()
        system.assert_native_frozen()
        ok, last_wd, last_gn = _watchdog_step(
            system, optimizer, watchdog, active_params, last_loss, checkpoint_id=checkpoint_id * 10 + micro
        )
        any_ok = any_ok or ok
        if not ok:
            break

    delta_n = _param_delta_norm(active_params, before) if any_ok else 0.0
    return OperatorOutcome(
        0, OPERATOR_NAMES[0], selected_blocks, step_tier, step_mult,
        any_ok, last_wd, last_loss, last_gn, delta_n, f"CISPO ({micro_steps} micro-steps) on {len(chosen)} positive rollouts",
    )


def _run_cw_nsr_prune(
    system: EditableQwenSystem,
    optimizer: torch.optim.Optimizer,
    watchdog: ZeroProbeWatchdog,
    diag: DiagnosticState,
    selected_blocks: list[int],
    step_tier: int,
    *,
    base_lr: float,
    checkpoint_id: int,
    kl_beta: float = 0.02,
    micro_steps: int = 2,
) -> OperatorOutcome:
    """Op 1: Confidence-Weighted Negative Sample Reinforcement (CW-NSR) on selected blocks."""
    step_mult = STEP_MULTIPLIERS[step_tier]
    neg_indices = [i for i, r in enumerate(diag.support_rewards) if r == 0 and len(diag.support_rollouts[i].completion_ids) > 0]
    if not neg_indices:
        return OperatorOutcome(
            1, OPERATOR_NAMES[1], selected_blocks, step_tier, step_mult,
            False, "no_negative_samples", None, 0.0, 0.0, "No negative rollouts in dev_support batch",
        )
    # Prioritize the most overconfident incorrect rollouts (highest confidence first)
    neg_indices.sort(key=lambda i: diag.support_rollouts[i].calibrated_confidence, reverse=True)
    neg_indices = neg_indices[:8]
    chosen = [diag.support_rollouts[i] for i in neg_indices]
    advantages = []
    for i in neg_indices:
        c = float(diag.support_rollouts[i].calibrated_confidence)
        fmt_w = 1.0 if diag.support_verdicts[i]["format_ok"] else 1.8
        advantages.append(-(1.0 + 2.0 * c) * fmt_w)

    old_lps = _old_logprobs(system, chosen)
    system.set_active_blocks(selected_blocks, include_gate=False)
    active_params = system.block_parameters(selected_blocks, include_gate=False)
    before = [p.detach().clone() for p in active_params]
    _set_optimizer_lr(optimizer, base_lr * 0.7 * step_mult)

    core, _ = production_kernels()
    any_ok = False
    last_wd = "noop"
    last_loss = None
    last_gn = 0.0
    for micro in range(micro_steps):
        optimizer.zero_grad(set_to_none=True)
        current_lps = _teacher_force_rollouts(system, chosen)
        total_tokens = sum(lp.numel() for lp in current_lps)
        losses = []
        for cur, old, adv in zip(current_lps, old_lps, advantages, strict=True):
            mask = torch.ones_like(cur)
            pol, _, _, _ = core.compute_policy_loss(
                old, cur, torch.full_like(cur, float(adv)), mask,
                cliprange=0.2, clip_ratio_c=math.inf, loss_agg_mode="token-mean",
            )
            kl = core.kl_penalty(cur, old, "low_var_kl").mean()
            scale = cur.numel() / max(total_tokens, 1)
            losses.append((pol + kl_beta * kl) * scale)
        loss = torch.stack(losses).sum()
        last_loss = float(loss.detach().item())
        loss.backward()
        system.assert_native_frozen()
        ok, last_wd, last_gn = _watchdog_step(
            system, optimizer, watchdog, active_params, last_loss, checkpoint_id=checkpoint_id * 10 + micro
        )
        any_ok = any_ok or ok
        if not ok:
            break

    delta_n = _param_delta_norm(active_params, before) if any_ok else 0.0
    return OperatorOutcome(
        1, OPERATOR_NAMES[1], selected_blocks, step_tier, step_mult,
        any_ok, last_wd, last_loss, last_gn, delta_n, f"CW-NSR ({micro_steps} micro-steps) on {len(chosen)} overconfident errors",
    )


@torch.no_grad()
def _support_probe_score(system: EditableQwenSystem, diag: DiagnosticState) -> float:
    """Gradient-free probe score strictly on dev_support verified rollouts (pos - neg logprob margin)."""
    pos = [diag.support_rollouts[i] for i, r in enumerate(diag.support_rewards) if r == 1 and diag.support_rollouts[i].completion_ids][:4]
    neg = [diag.support_rollouts[i] for i, r in enumerate(diag.support_rewards) if r == 0 and diag.support_rollouts[i].completion_ids][:4]
    score = 0.0
    if pos:
        lps = _teacher_force_rollouts(system, pos)
        score += float(torch.cat(lps).mean().item())
    if neg:
        lps = _teacher_force_rollouts(system, neg)
        score -= 0.7 * float(torch.cat(lps).mean().item())
    return score


@torch.no_grad()
def _run_directional_pair_swe(
    system: EditableQwenSystem,
    diag: DiagnosticState,
    selected_blocks: list[int],
    step_tier: int,
    *,
    rng: torch.Generator,
    probe_eps: float = 0.025,
    base_step: float = 0.035,
) -> OperatorOutcome:
    """Op 2: Gradient-free paired +-Delta directional self-weight edit (RSI.swe spirit)."""
    step_mult = STEP_MULTIPLIERS[step_tier]
    active_params = system.block_parameters(selected_blocks, include_gate=False)
    before = [p.detach().clone() for p in active_params]

    # Sample one normalized direction across selected channels
    deltas = []
    for p in active_params:
        raw = torch.randn(p.shape, generator=rng, dtype=torch.float32)
        p_norm = float(p.detach().float().norm().item())
        scale = max(p_norm, 0.05) / max(float(raw.norm().item()), 1e-8)
        deltas.append((raw * scale).to(device=p.device, dtype=p.dtype))

    # Evaluate +eps
    for p, prev, d in zip(active_params, before, deltas, strict=True):
        p.copy_(prev + probe_eps * d)
    plus_score = _support_probe_score(system, diag)

    # Evaluate -eps (from bit-exact baseline)
    for p, prev, d in zip(active_params, before, deltas, strict=True):
        p.copy_(prev - probe_eps * d)
    minus_score = _support_probe_score(system, diag)

    # Restore exact baseline then apply signed step
    sign = 1.0 if plus_score > minus_score else (-1.0 if minus_score > plus_score else 0.0)
    # Confidence-gated step magnitude (higher when average block confidence is lower)
    mean_c = sum(diag.block_confidences[b] for b in selected_blocks) / max(len(selected_blocks), 1)
    eta = base_step * step_mult * max(0.25, 1.0 - mean_c + 0.2)

    for p, prev, d in zip(active_params, before, deltas, strict=True):
        if sign != 0.0:
            p.copy_(prev + (sign * eta) * d)
        else:
            p.copy_(prev)

    delta_n = _param_delta_norm(active_params, before)
    return OperatorOutcome(
        2, OPERATOR_NAMES[2], selected_blocks, step_tier, step_mult,
        sign != 0.0, "zero_probe_paired_swe", None, 0.0, delta_n,
        f"Paired +-Delta sign={int(sign)} (plus={plus_score:.4f}, minus={minus_score:.4f})",
    )


@torch.no_grad()
def _run_formula_gate_sparc_calib(
    system: EditableQwenSystem,
    diag: DiagnosticState,
    selected_blocks: list[int],
    step_tier: int,
) -> OperatorOutcome:
    """Op 3: Explicit formula scalar gate recalibration + SPARC readout head calibration."""
    step_mult = STEP_MULTIPLIERS[step_tier]
    gates = [system.channels[b].gate for b in selected_blocks]
    before = [g.detach().clone() for g in gates]

    # Explicit formula gate adjustment from contrastive activation lottery & overconfidence residual
    eta_gate = 0.12 * step_mult
    for b in selected_blocks:
        act_diff = float(diag.activation_diff_scores[b])
        overconf = float(diag.overconfident_error_scores[b])
        # Explicit symbolic rule: boost channels with contrastive lottery signal, damp overconfident-error channels
        delta_g = eta_gate * math.tanh(1.5 * act_diff - 2.0 * overconf)
        new_val = max(0.25, min(2.25, float(system.channels[b].gate.item()) + delta_g))
        system.channels[b].gate.fill_(new_val)

    # Joint SPARC readout head calibration strictly on dev_support rollouts
    lps = [g.mean_logprob for g in diag.support_rollouts]
    ents = [g.mean_entropy for g in diag.support_rollouts]
    sparc_info = system.sparc_head.fit_calibration(
        lps, ents, diag.support_rewards, steps=int(20 * step_mult), lr=0.25
    )
    delta_n = _param_delta_norm(gates, before)
    return OperatorOutcome(
        3, OPERATOR_NAMES[3], selected_blocks, step_tier, step_mult,
        True, "formula_sparc_calib", None, 0.0, delta_n,
        f"FormulaGate + SPARC calib (brier {sparc_info.get('before_brier', 0):.3f}->{sparc_info.get('after_brier', 0):.3f}, tau={sparc_info.get('temperature', 1.0):.2f})",
    )


@torch.no_grad()
def _run_traditional_ridge_fallback(
    system: EditableQwenSystem,
    diag: DiagnosticState,
    selected_blocks: list[int],
    step_tier: int,
) -> OperatorOutcome:
    """Op 4: Closed-form RidgeClosedForm (traditional/) readout & low-rank B stabilization."""
    step_mult = STEP_MULTIPLIERS[step_tier]
    rollouts = diag.support_rollouts[:8]
    rewards = diag.support_rewards[:8]
    if not rollouts:
        return OperatorOutcome(
            4, OPERATOR_NAMES[4], selected_blocks, step_tier, step_mult,
            False, "no_samples", None, 0.0, 0.0, "Empty dev_support batch",
        )

    # 1. Fit closed-form RidgeClosedForm on (mean_logprob, mean_entropy, raw_conf) -> calibrated confidence target
    x_cal = torch.tensor(
        [[g.mean_logprob, g.mean_entropy, g.raw_confidence] for g in diag.support_rollouts],
        dtype=torch.float32,
    )
    y_cal = torch.tensor([float(r) for r in diag.support_rewards], dtype=torch.float32)
    lam = max(0.05, 0.5 / step_mult)
    ridge = RidgeClosedForm(lam=lam, fit_intercept=True).fit(x_cal, y_cal)

    # Map ridge prediction logits gently into SPARC calibration weights (bounded & non-cheating)
    w_r = ridge.weight.reshape(-1)
    with torch.no_grad():
        target_w0 = float(w_r[0].item()) * 3.0
        target_w1 = float(w_r[1].item()) * 3.0
        cur_w = system.sparc_head.conf_weight.detach().cpu()
        blend = min(0.5, 0.25 * step_mult)
        new_w0 = max(0.15, min(3.5, (1.0 - blend) * float(cur_w[0].item()) + blend * target_w0))
        new_w1 = max(-3.5, min(0.0, (1.0 - blend) * float(cur_w[1].item()) + blend * target_w1))
        system.sparc_head.conf_weight.copy_(torch.tensor([new_w0, new_w1], device=system.device))
        new_b = max(-2.0, min(2.0, float(ridge.bias.item()) - 0.5))
        system.sparc_head.conf_bias.mul_(1.0 - blend).add_(blend * new_b)

    # 2. Capture input & base output activations on selected blocks and solve closed-form ridge for Delta B_b
    captured_in: dict[int, list[torch.Tensor]] = {b: [] for b in selected_blocks}
    captured_out: dict[int, list[torch.Tensor]] = {b: [] for b in selected_blocks}
    handles = []
    for b in selected_blocks:
        def _hook(_mod, inp, out, idx=b):
            x = inp[0].detach().float()
            y = out.detach().float()
            k_tail = min(4, x.shape[1])
            captured_in[idx].append(x[:, -k_tail:, :].mean(dim=1).cpu())
            captured_out[idx].append(y[:, -k_tail:, :].mean(dim=1).cpu())
        handles.append(system.channels[b].register_forward_hook(_hook))
    try:
        pad = system.tokenizer.pad_token_id
        seqs = [g.prompt_ids + g.completion_ids for g in rollouts]
        width = max(len(s) for s in seqs)
        rows = [[pad] * (width - len(s)) + s for s in seqs]
        mask = [[0] * (width - len(s)) + [1] * len(s) for s in seqs]
        system.runtime.forward(rows, mask, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()

    b_params = [system.channels[b].b for b in selected_blocks]
    before = [p.detach().clone() for p in b_params]
    rew_t = torch.tensor([1.0 if r == 1 else -1.0 for r in rewards], dtype=torch.float32)

    for b in selected_blocks:
        ch = system.channels[b]
        x_in = torch.cat(captured_in[b], dim=0)            # [N, d_in]
        y_out = torch.cat(captured_out[b], dim=0)          # [N, d_out]
        z = F.linear(x_in, ch.a.detach().cpu().float())    # [N, rank]
        centered_y = y_out - y_out.mean(dim=0, keepdim=True)
        target_shift = rew_t[:, None] * centered_y         # [N, d_out]
        # Closed-form ridge regression: min ||Z W - target_shift||^2 + lam ||W||^2
        solver = RidgeClosedForm(lam=lam, fit_intercept=False).fit(z, target_shift)
        delta_b = solver.weight.T.float()                  # [d_out, rank]
        d_norm = float(delta_b.norm().item())
        if math.isfinite(d_norm) and d_norm > 1e-8:
            step_mag = 0.025 * step_mult
            update = delta_b * (step_mag / d_norm)
            ch.b.add_(update.to(device=system.device, dtype=ch.b.dtype))

    delta_n = _param_delta_norm(b_params, before)
    return OperatorOutcome(
        4, OPERATOR_NAMES[4], selected_blocks, step_tier, step_mult,
        True, "traditional_ridge_closed_form", None, 0.0, delta_n,
        f"RidgeClosedForm(lam={lam:.2f}, state={ridge.state_bytes()}B) + conservative B stabilization",
    )


def execute_operator(
    op_id: int,
    system: EditableQwenSystem,
    optimizer: torch.optim.Optimizer,
    watchdog: ZeroProbeWatchdog,
    diag: DiagnosticState,
    selected_blocks: list[int],
    step_tier: int,
    *,
    base_lr: float,
    checkpoint_id: int,
    rng: torch.Generator,
) -> OperatorOutcome:
    """Dispatch one of the 5 full-stack self-edit operators."""
    if op_id == 0:
        return _run_cispo_positive(
            system, optimizer, watchdog, diag, selected_blocks, step_tier,
            base_lr=base_lr, checkpoint_id=checkpoint_id,
        )
    if op_id == 1:
        return _run_cw_nsr_prune(
            system, optimizer, watchdog, diag, selected_blocks, step_tier,
            base_lr=base_lr, checkpoint_id=checkpoint_id,
        )
    if op_id == 2:
        return _run_directional_pair_swe(
            system, diag, selected_blocks, step_tier, rng=rng,
        )
    if op_id == 3:
        return _run_formula_gate_sparc_calib(
            system, diag, selected_blocks, step_tier,
        )
    if op_id == 4:
        return _run_traditional_ridge_fallback(
            system, diag, selected_blocks, step_tier,
        )
    raise ValueError(f"Unknown operator id: {op_id}")


def execute_single_static_grpo(
    system: EditableQwenSystem,
    optimizer: torch.optim.Optimizer,
    watchdog: ZeroProbeWatchdog,
    diag: DiagnosticState,
    *,
    draws: int,
    lr: float,
    checkpoint_id: int,
    kl_beta: float = 0.02,
    micro_steps: int = 2,
) -> OperatorOutcome:
    """Arm 2 baseline: fixed single standard GRPO across ALL editable channels + Adafactor+AutoClip."""
    all_blocks = list(range(system.num_blocks))
    rewards_t = torch.tensor(diag.support_rewards, dtype=torch.float32)
    grpo_adv, _ = group_advantages(rewards_t, draws)

    active_indices = [
        i for i in range(len(diag.support_rollouts))
        if abs(float(grpo_adv[i].item())) > 1e-8 and len(diag.support_rollouts[i].completion_ids) > 0
    ]
    if not active_indices:
        return OperatorOutcome(
            -1, "Standard_GRPO_Full", all_blocks, 1, 1.0,
            False, "zero_grpo_advantage", None, 0.0, 0.0, "All rollout groups had uniform reward",
        )
    active_indices = active_indices[:8]
    chosen = [diag.support_rollouts[i] for i in active_indices]
    advs = [float(grpo_adv[i].item()) for i in active_indices]

    old_lps = _old_logprobs(system, chosen)
    system.enable_all_grads(include_gate=False)
    active_params = system.block_parameters(all_blocks, include_gate=False)
    before = [p.detach().clone() for p in active_params]
    _set_optimizer_lr(optimizer, lr)

    core, _ = production_kernels()
    any_ok = False
    last_wd = "noop"
    last_loss = None
    last_gn = 0.0
    for micro in range(micro_steps):
        optimizer.zero_grad(set_to_none=True)
        current_lps = _teacher_force_rollouts(system, chosen)
        total_tokens = sum(lp.numel() for lp in current_lps)
        losses = []
        for cur, old, adv in zip(current_lps, old_lps, advs, strict=True):
            mask = torch.ones_like(cur)
            pol, _, _, _ = core.compute_policy_loss(
                old, cur, torch.full_like(cur, adv), mask,
                cliprange=0.2, clip_ratio_c=math.inf, loss_agg_mode="token-mean",
            )
            kl = core.kl_penalty(cur, old, "low_var_kl").mean()
            scale = cur.numel() / max(total_tokens, 1)
            losses.append((pol + kl_beta * kl) * scale)
        loss = torch.stack(losses).sum()
        last_loss = float(loss.detach().item())
        loss.backward()
        system.assert_native_frozen()
        ok, last_wd, last_gn = _watchdog_step(
            system, optimizer, watchdog, active_params, last_loss, checkpoint_id=checkpoint_id * 10 + micro
        )
        any_ok = any_ok or ok
        if not ok:
            break

    delta_n = _param_delta_norm(active_params, before) if any_ok else 0.0
    return OperatorOutcome(
        -1, "Standard_GRPO_Full", all_blocks, 1, 1.0,
        any_ok, last_wd, last_loss, last_gn, delta_n, f"Standard GRPO ({micro_steps} micro-steps) on {len(chosen)} mixed-group rollouts",
    )


def optimizer_persistent_bytes(optimizer: torch.optim.Optimizer) -> int:
    """Measure deduplicated persistent optimizer state bytes via real_opt_watchdog ledger."""
    ledger = optimizer_state_ledger(optimizer)
    return int(ledger["persistent_tensor_bytes"])
