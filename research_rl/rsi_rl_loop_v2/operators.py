"""V2 4-operator true weight-modifying pool + companion SPARC calibration.

Removes FormulaGate_SPARC_Calib from the independent RL action pool so no arm can
farm calibration-only steps. Instead, all 4 actions modify low-rank weights (A, B):
  - Op 0: CISPO_Positive             (clipped importance sampling positive RL + Adafactor+AutoClip)
  - Op 1: CW_NSR_Prune               (confidence-weighted negative sample RL + Adafactor+AutoClip)
  - Op 2: Directional_Pair_SWE       (gradient-free paired +-Delta directional weight edit)
  - Op 3: Traditional_Ridge_Fallback (closed-form RidgeClosedForm weight solve for Delta B_b only)

Companion SPARC Calibration (`apply_companion_sparc_calibration`) is applied ONLY
as a post-commit readout calibration step after a weight edit is accepted (and is
strictly disabled in Arm 5 blind AI-judge mode so zero ground-truth labels are touched).
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from traditional.closed_form import RidgeClosedForm
from research_rl.real_opt_watchdog.watchdog import ZeroProbeWatchdog
from research_rl.rsi_rl_loop.channels import EditableQwenSystem
from research_rl.rsi_rl_loop.diagnostics import DiagnosticState
from research_rl.rsi_rl_loop.operators import (
    OperatorOutcome,
    STEP_MULTIPLIERS,
    _param_delta_norm,
    _run_cispo_positive,
    _run_cw_nsr_prune,
    _run_directional_pair_swe,
    _run_formula_gate_sparc_calib,
    build_adafactor_autoclip,
    build_zero_probe_watchdog,
    execute_single_static_grpo,
    optimizer_persistent_bytes,
)


OPERATOR_NAMES_V2 = (
    "CISPO_Positive",
    "CW_NSR_Prune",
    "Directional_Pair_SWE",
    "Traditional_Ridge_Fallback",
)

COMPANION_CALIB_NAME = "FormulaGate_SPARC_Calib"


@torch.no_grad()
def _run_traditional_ridge_weight_only(
    system: EditableQwenSystem,
    diag: DiagnosticState,
    selected_blocks: list[int],
    step_tier: int,
) -> OperatorOutcome:
    """Op 3 (V2): Pure weight-modifying closed-form RidgeClosedForm solve for Delta B_b (no SPARC touch)."""
    step_mult = STEP_MULTIPLIERS[step_tier]
    rollouts = diag.support_rollouts[:8]
    rewards = diag.support_rewards[:8]
    if not rollouts:
        return OperatorOutcome(
            3, OPERATOR_NAMES_V2[3], selected_blocks, step_tier, step_mult,
            False, "no_samples", None, 0.0, 0.0, "Empty dev_support batch",
        )

    lam = max(0.05, 0.5 / step_mult)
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

    state_bytes_total = 0
    for b in selected_blocks:
        ch = system.channels[b]
        x_in = torch.cat(captured_in[b], dim=0)            # [N, d_in]
        y_out = torch.cat(captured_out[b], dim=0)          # [N, d_out]
        z = F.linear(x_in, ch.a.detach().cpu().float())    # [N, rank]
        centered_y = y_out - y_out.mean(dim=0, keepdim=True)
        target_shift = rew_t[:, None] * centered_y         # [N, d_out]
        solver = RidgeClosedForm(lam=lam, fit_intercept=False).fit(z, target_shift)
        state_bytes_total = max(state_bytes_total, int(solver.state_bytes()))
        delta_b = solver.weight.T.float()                  # [d_out, rank]
        d_norm = float(delta_b.norm().item())
        if math.isfinite(d_norm) and d_norm > 1e-8:
            step_mag = 0.03 * step_mult
            update = delta_b * (step_mag / d_norm)
            ch.b.add_(update.to(device=system.device, dtype=ch.b.dtype))

    delta_n = _param_delta_norm(b_params, before)
    return OperatorOutcome(
        3,
        OPERATOR_NAMES_V2[3],
        selected_blocks,
        step_tier,
        step_mult,
        delta_n > 0.0,
        "traditional_ridge_weight_only",
        None,
        0.0,
        delta_n,
        f"RidgeClosedForm weight-only (lam={lam:.2f}, state={state_bytes_total}B) on Delta B_b",
    )


def execute_operator_v2(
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
    """Dispatch one of the 4 true weight-modifying V2 self-edit operators."""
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
        return _run_traditional_ridge_weight_only(
            system, diag, selected_blocks, step_tier,
        )
    raise ValueError(
        f"Unknown V2 operator id: {op_id} (valid 4-op pool: 0..{len(OPERATOR_NAMES_V2) - 1})"
    )


@torch.no_grad()
def apply_companion_sparc_calibration(
    system: EditableQwenSystem,
    diag: DiagnosticState,
    selected_blocks: list[int],
    *,
    step_tier: int = 1,
) -> OperatorOutcome:
    """Post-commit companion SPARC readout temperature/bias calibration (never perturbs committed weights)."""
    step_mult = STEP_MULTIPLIERS[step_tier]
    before_params = [
        system.sparc_head.log_temp.detach().clone(),
        system.sparc_head.conf_weight.detach().clone(),
        system.sparc_head.conf_bias.detach().clone(),
    ]
    lps = [g.mean_logprob for g in diag.support_rollouts]
    ents = [g.mean_entropy for g in diag.support_rollouts]
    sparc_info = system.sparc_head.fit_calibration(
        lps, ents, diag.support_rewards, steps=int(20 * step_mult), lr=0.25
    )
    after_params = [
        system.sparc_head.log_temp,
        system.sparc_head.conf_weight,
        system.sparc_head.conf_bias,
    ]
    delta_n = _param_delta_norm(after_params, before_params)
    return OperatorOutcome(
        -2,
        COMPANION_CALIB_NAME,
        list(selected_blocks),
        step_tier,
        step_mult,
        bool(sparc_info.get("updated", False)),
        "companion_sparc_readout_calib",
        None,
        0.0,
        delta_n,
        f"Companion SPARC readout calib (brier {sparc_info.get('before_brier', 0):.3f}->{sparc_info.get('after_brier', 0):.3f}, tau={sparc_info.get('temperature', 1.0):.2f})",
    )


__all__ = [
    "OPERATOR_NAMES_V2",
    "COMPANION_CALIB_NAME",
    "STEP_MULTIPLIERS",
    "OperatorOutcome",
    "build_adafactor_autoclip",
    "build_zero_probe_watchdog",
    "execute_operator_v2",
    "execute_single_static_grpo",
    "apply_companion_sparc_calibration",
    "optimizer_persistent_bytes",
]
