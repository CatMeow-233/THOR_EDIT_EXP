"""APEX-EVO Killers: Fork-Point Causal RSTG Weighter & Online Dynamic Phase-Transition Gate."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ForkPointWeightResult:
    """Per-token mean-normalized causal fork weights and diagnostic telemetry."""

    weights: torch.Tensor  # (B, L) float32, active mean == 1.0 per active sequence
    fork_token_indices: tuple[int, ...]  # absolute sequence index t* per row (-1 if no active tokens)
    fork_rel_positions: tuple[float, ...]  # relative position t*_local / L_active per row
    mean_fork_token_rel_pos: float
    fork_window_weight_share: float
    mean_window_to_tail_ratio: float


class ForkPointCausalWeighter:
    """Killer 1: Fork-Point Causal RSTG token weighter for `all_wrong` (0/K) dead-zone trajectories.

    Zero extra teacher forwards and zero extra rollouts (strict compute parity with standard RSTG).
    Computes causal fork score `c(t) = H_s(t) * (-log p_T(y_t))`, locates the earliest significant
    divergence token `t*` (`c(t) >= mean(c) + alpha * std(c)`, fallback `argmax`), and constructs
    a mean-normalized (`mean(w) == 1.0`) causal weighting mask:
      - Pre-fork prefix (`t < t* - w_pre`): low maintenance weight (`pre_fork_weight = 0.25`)
      - Causal fork window (`[t* - w_pre, t* + w_post]`): triangular peak centered at `t*`
      - Off-track post-fork tail (`t > t* + w_post`): exponential decay `max(tail_floor, exp(-lambda_decay * d))`
    """

    def __init__(
        self,
        *,
        alpha: float = 0.75,
        w_pre: int = 2,
        w_post: int = 4,
        pre_fork_weight: float = 0.25,
        window_peak_weight: float = 2.8,
        window_edge_weight: float = 1.6,
        lambda_decay: float = 0.35,
        tail_floor: float = 0.10,
        enable_fork_prefix_resample: bool = False,
    ) -> None:
        if w_pre < 0 or w_post < 0:
            raise ValueError("w_pre and w_post must be non-negative")
        if window_peak_weight < window_edge_weight or window_edge_weight <= 0.0:
            raise ValueError("window_peak_weight >= window_edge_weight > 0 required")
        if pre_fork_weight <= 0.0 or tail_floor <= 0.0 or lambda_decay <= 0.0:
            raise ValueError("pre_fork_weight, tail_floor, and lambda_decay must be positive")
        self.alpha = float(alpha)
        self.w_pre = int(w_pre)
        self.w_post = int(w_post)
        self.pre_fork_weight = float(pre_fork_weight)
        self.window_peak_weight = float(window_peak_weight)
        self.window_edge_weight = float(window_edge_weight)
        self.lambda_decay = float(lambda_decay)
        self.tail_floor = float(tail_floor)
        # Kept strictly False by default for matched-compute apples-to-apples comparisons;
        # reserved for dual-5090 compute-expanded prefix resampling experiments.
        self.enable_fork_prefix_resample = bool(enable_fork_prefix_resample)

    @torch.no_grad()
    def compute_weights(
        self,
        student_logits: torch.Tensor,
        sampled_teacher_logprobs: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> ForkPointWeightResult:
        """Compute exact mean-normalized (`mean == 1.0`) causal fork weights over active tokens."""
        device = student_logits.device
        batch, seq_len = response_mask.shape
        active_mask = response_mask.to(device=device, dtype=torch.bool)

        log_p_s = F.log_softmax(student_logits.detach().float(), dim=-1)
        p_s = log_p_s.exp()
        entropy_s = -torch.where(p_s > 0.0, p_s * log_p_s, torch.zeros_like(p_s)).sum(dim=-1)
        surprisal_t = (-sampled_teacher_logprobs.detach().to(device=device, dtype=torch.float32)).clamp(min=0.0)
        causal_score = entropy_s * surprisal_t  # (B, L)

        weights = torch.zeros((batch, seq_len), dtype=torch.float32, device=device)
        fork_indices: list[int] = []
        rel_positions: list[float] = []
        window_shares: list[float] = []
        win_tail_ratios: list[float] = []

        for b in range(batch):
            active_idx = torch.nonzero(active_mask[b], as_tuple=False).flatten()
            n_act = int(active_idx.numel())
            if n_act == 0:
                fork_indices.append(-1)
                continue

            c_act = causal_score[b, active_idx]
            mean_c = float(c_act.mean().item())
            std_c = float(c_act.std(unbiased=False).item()) if n_act > 1 else 0.0
            threshold = mean_c + self.alpha * std_c

            if std_c > 1e-8:
                above = torch.nonzero(c_act >= threshold, as_tuple=False).flatten()
                k_star = int(above[0].item()) if above.numel() > 0 else int(c_act.argmax().item())
            else:
                k_star = int(c_act.argmax().item())

            abs_fork = int(active_idx[k_star].item())
            fork_indices.append(abs_fork)
            rel_positions.append(float(k_star) / float(max(n_act, 1)))

            win_lo = k_star - self.w_pre
            win_hi = k_star + self.w_post
            raw_vals: list[float] = []
            win_flags: list[bool] = []
            tail_flags: list[bool] = []
            for k in range(n_act):
                if k < win_lo:
                    raw_vals.append(self.pre_fork_weight)
                    win_flags.append(False)
                    tail_flags.append(False)
                elif k <= win_hi:
                    dist = abs(k - k_star)
                    radius = max(self.w_pre if k < k_star else self.w_post, 1)
                    frac = min(1.0, float(dist) / float(radius))
                    w_val = self.window_peak_weight - (self.window_peak_weight - self.window_edge_weight) * frac
                    raw_vals.append(w_val)
                    win_flags.append(True)
                    tail_flags.append(False)
                else:
                    dist_tail = k - win_hi
                    w_val = max(self.tail_floor, math.exp(-self.lambda_decay * float(dist_tail)))
                    raw_vals.append(w_val)
                    win_flags.append(False)
                    tail_flags.append(True)

            raw_t = torch.tensor(raw_vals, dtype=torch.float32, device=device)
            norm_t = raw_t / raw_t.mean().clamp_min(1e-12)
            weights[b, active_idx] = norm_t

            win_mask_t = torch.tensor(win_flags, dtype=torch.bool, device=device)
            tail_mask_t = torch.tensor(tail_flags, dtype=torch.bool, device=device)
            window_shares.append(float(norm_t[win_mask_t].sum().item() / norm_t.sum().clamp_min(1e-12).item()))
            if bool(tail_mask_t.any().item()) and bool(win_mask_t.any().item()):
                w_mean = float(norm_t[win_mask_t].mean().item())
                t_mean = float(norm_t[tail_mask_t].mean().item())
                win_tail_ratios.append(w_mean / max(t_mean, 1e-12))

        return ForkPointWeightResult(
            weights=weights,
            fork_token_indices=tuple(fork_indices),
            fork_rel_positions=tuple(rel_positions),
            mean_fork_token_rel_pos=sum(rel_positions) / max(len(rel_positions), 1),
            fork_window_weight_share=sum(window_shares) / max(len(window_shares), 1),
            mean_window_to_tail_ratio=sum(win_tail_ratios) / max(len(win_tail_ratios), 1),
        )


@dataclass(frozen=True)
class PhaseGateDecision:
    """Online training-only phase & RSTG lambda decision emitted at every training step."""

    step: int
    phase: str  # "opd_warmstart" or "adaptive_rl"
    switched_now: bool
    switch_reason: str | None
    relapse_triggered: bool
    lambda_rstg: float
    ema_mixed_ratio: float
    ema_all_wrong_ratio: float
    kl_velocity: float | None


class DynamicPhaseGate:
    """Killer 2: Online emergence phase-transition gate with closed-loop relapse valve.

    Strictly online (NEVER peeks at validation metrics; observes only current training batch
    `mixed_ratio`, `all_wrong_ratio`, and `opd_kl`).
    """

    def __init__(
        self,
        *,
        total_steps: int,
        min_warm_frac: float = 0.15,
        max_warm_frac: float = 0.50,
        ema_decay: float = 0.70,
        mixed_switch_threshold: float = 0.25,
        kl_plateau_window: int = 3,
        kl_plateau_rel_tol: float = 0.04,
        relapse_all_wrong_threshold: float = 0.75,
        base_lambda_rstg: float = 0.50,
        min_lambda_rstg: float = 0.20,
        max_lambda_rstg: float = 1.20,
        relapse_ramp_step: float = 0.25,
        recovery_decay_rate: float = 0.35,
    ) -> None:
        if total_steps < 2:
            raise ValueError("total_steps must be >= 2")
        if not (0.0 < min_warm_frac <= max_warm_frac <= 0.90):
            raise ValueError("Require 0 < min_warm_frac <= max_warm_frac <= 0.90")
        self.total_steps = int(total_steps)
        self.min_warm_steps = max(1, int(round(self.total_steps * float(min_warm_frac))))
        self.max_warm_steps = max(self.min_warm_steps, int(round(self.total_steps * float(max_warm_frac))))
        self.ema_decay = float(ema_decay)
        self.mixed_switch_threshold = float(mixed_switch_threshold)
        self.kl_plateau_window = max(2, int(kl_plateau_window))
        self.kl_plateau_rel_tol = float(kl_plateau_rel_tol)
        self.relapse_all_wrong_threshold = float(relapse_all_wrong_threshold)
        self.base_lambda_rstg = float(base_lambda_rstg)
        self.min_lambda_rstg = float(min_lambda_rstg)
        self.max_lambda_rstg = float(max_lambda_rstg)
        self.relapse_ramp_step = float(relapse_ramp_step)
        self.recovery_decay_rate = float(recovery_decay_rate)

        self.phase: str = "opd_warmstart"
        self.phase_switch_step: int | None = None
        self.switch_reason: str | None = None
        self.relapse_trigger_count: int = 0
        self.lambda_rstg: float = self.base_lambda_rstg
        self.ema_mixed_ratio: float = 0.0
        self.ema_all_wrong_ratio: float = 1.0
        self._has_ratio_obs: bool = False
        self._kl_history: list[float] = []
        self.trace: list[dict[str, Any]] = []

    def _update_ema(self, *, mixed_ratio: float | None, all_wrong_ratio: float | None) -> None:
        if mixed_ratio is None and all_wrong_ratio is None:
            return
        m = float(mixed_ratio) if mixed_ratio is not None else max(0.0, 1.0 - float(all_wrong_ratio or 0.0))
        w = float(all_wrong_ratio) if all_wrong_ratio is not None else max(0.0, 1.0 - m)
        if not self._has_ratio_obs:
            self.ema_mixed_ratio = m
            self.ema_all_wrong_ratio = w
            self._has_ratio_obs = True
        else:
            d = self.ema_decay
            self.ema_mixed_ratio = d * self.ema_mixed_ratio + (1.0 - d) * m
            self.ema_all_wrong_ratio = d * self.ema_all_wrong_ratio + (1.0 - d) * w

    def _kl_velocity(self) -> float | None:
        if len(self._kl_history) < self.kl_plateau_window:
            return None
        prev = self._kl_history[-self.kl_plateau_window]
        curr = self._kl_history[-1]
        return (prev - curr) / max(abs(prev), 1e-6)

    def current_phase(self) -> str:
        return self.phase

    def observe_and_decide(
        self,
        step: int,
        *,
        mixed_ratio: float | None = None,
        all_wrong_ratio: float | None = None,
        opd_kl: float | None = None,
    ) -> PhaseGateDecision:
        """Update online EMAs with current training batch telemetry and return next-step phase/lambda."""
        if opd_kl is not None and math.isfinite(float(opd_kl)):
            self._kl_history.append(float(opd_kl))
        self._update_ema(mixed_ratio=mixed_ratio, all_wrong_ratio=all_wrong_ratio)
        kl_vel = self._kl_velocity()

        switched_now = False
        reason: str | None = None
        relapse_triggered = False
        completed_steps = int(step) + 1

        if self.phase == "opd_warmstart":
            if completed_steps >= self.max_warm_steps:
                self.phase = "adaptive_rl"
                self.phase_switch_step = completed_steps
                self.switch_reason = "max_warm_ceiling"
                switched_now = True
                reason = self.switch_reason
            elif completed_steps >= self.min_warm_steps:
                if self._has_ratio_obs and self.ema_mixed_ratio >= self.mixed_switch_threshold:
                    self.phase = "adaptive_rl"
                    self.phase_switch_step = completed_steps
                    self.switch_reason = "mixed_ratio_emergence"
                    switched_now = True
                    reason = self.switch_reason
                elif kl_vel is not None and kl_vel <= self.kl_plateau_rel_tol:
                    self.phase = "adaptive_rl"
                    self.phase_switch_step = completed_steps
                    self.switch_reason = "kl_velocity_plateau"
                    switched_now = True
                    reason = self.switch_reason
        else:
            # Closed-loop Relapse Valve during adaptive_rl.
            if self._has_ratio_obs and self.ema_all_wrong_ratio >= self.relapse_all_wrong_threshold:
                relapse_triggered = True
                self.relapse_trigger_count += 1
                self.lambda_rstg = min(self.max_lambda_rstg, self.lambda_rstg + self.relapse_ramp_step)
            elif self._has_ratio_obs and self.ema_mixed_ratio >= self.mixed_switch_threshold:
                target = self.min_lambda_rstg if self.ema_mixed_ratio >= 0.50 else self.base_lambda_rstg
                self.lambda_rstg = max(
                    self.min_lambda_rstg,
                    self.lambda_rstg + self.recovery_decay_rate * (target - self.lambda_rstg),
                )

        decision = PhaseGateDecision(
            step=int(step),
            phase=self.phase,
            switched_now=switched_now,
            switch_reason=reason,
            relapse_triggered=relapse_triggered,
            lambda_rstg=round(self.lambda_rstg, 6),
            ema_mixed_ratio=round(self.ema_mixed_ratio, 6),
            ema_all_wrong_ratio=round(self.ema_all_wrong_ratio, 6),
            kl_velocity=None if kl_vel is None else round(kl_vel, 6),
        )
        self.trace.append(
            {
                "step": decision.step,
                "phase": decision.phase,
                "switched_now": decision.switched_now,
                "switch_reason": decision.switch_reason,
                "relapse_triggered": decision.relapse_triggered,
                "lambda_rstg": decision.lambda_rstg,
                "ema_mixed_ratio": decision.ema_mixed_ratio,
                "ema_all_wrong_ratio": decision.ema_all_wrong_ratio,
                "kl_velocity": decision.kl_velocity,
            }
        )
        return decision

    def summary(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "min_warm_steps": self.min_warm_steps,
            "max_warm_steps": self.max_warm_steps,
            "phase_switch_step": self.phase_switch_step,
            "switch_reason": self.switch_reason,
            "final_phase": self.phase,
            "relapse_trigger_count": self.relapse_trigger_count,
            "final_lambda_rstg": round(self.lambda_rstg, 6),
            "final_ema_mixed_ratio": round(self.ema_mixed_ratio, 6),
            "final_ema_all_wrong_ratio": round(self.ema_all_wrong_ratio, 6),
        }
