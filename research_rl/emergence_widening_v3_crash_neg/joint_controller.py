"""Joint Growth-Phase Regulator J_theta (<48 KB), Crash-Repulsion Trainer, and Split-Protected Channels.

Addresses Item #34's negative synergy (arm5: 1.1582 NLL, 11 rollbacks, +98% wall-clock overhead):
  1. 12-dim dimensionless features: 10 anti-overfit precursors + 2 explicit growth-phase features
     (`steps_since_split_norm`, `newly_split_fraction`).
  2. 5-dim bounded per-layer actions:
       - p_drop                in [0.00, 0.30]
       - lambda_anchor         in [0.00, 0.08]
       - lr_damp               in [0.40, 1.00]
       - split_protection_gate in [0.00, 1.00]  (exempts newly-split channels from lr_damp, L2-SP, dropout)
       - prune_overfit_ratio   in [0.00, 0.20]  (arm4 only: hard-zeroes DeltaW_{l,j} -> 0 on top overfit mature channels)
  3. Contrastive Crash-Repulsion + Safe Regression + Pairwise Preference trainer (`CrashRepulsionTrainer`),
     plus clean `use_crash_repulsion=False` mode for the exact arm2 ablation.
  4. Read-only subclass of Item #34's ExpandableTicketLayerV2 / ExpandableTicketSystemV2 preserving exact
     zero-shock splitting (<1e-4) and exact 0.0-drift snapshot restore while adding channel-level protection & hard pruning.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_rl.emergence_widening_v2.anti_overfit_net import (
    ANTI_OVERFIT_FEATURE_NAMES,
    _LayerSetSelfAttention,
)
from research_rl.emergence_widening_v2.emergence_predictor import spearman_rank_correlation
from research_rl.emergence_widening_v2.expandable_channels import (
    ExpandableTicketLayerV2,
    ExpandableTicketSystemV2,
    SplitEventReport,
)

from .crash_buffer import (
    CrashNegativeBuffer,
    SafePositiveBuffer,
    action_l2_distance,
)

JOINT_FEATURE_NAMES: tuple[str, ...] = (
    *ANTI_OVERFIT_FEATURE_NAMES,
    "steps_since_split_norm",
    "newly_split_fraction",
)
JOINT_FEATURE_DIM: int = len(JOINT_FEATURE_NAMES)  # 12

ACTION_NAMES: tuple[str, ...] = (
    "p_drop",
    "lambda_anchor",
    "lr_damp",
    "split_protection_gate",
    "prune_overfit_ratio",
)
ACTION_DIM: int = len(ACTION_NAMES)  # 5

P_DROP_MAX: float = 0.30
LAMBDA_ANCHOR_MAX: float = 0.08
LR_DAMP_MIN: float = 0.40
LR_DAMP_SPAN: float = 0.60
LR_DAMP_MAX: float = LR_DAMP_MIN + LR_DAMP_SPAN  # 1.00
SPLIT_PROT_MAX: float = 1.00
PRUNE_OVERFIT_MAX: float = 0.20


@dataclass(frozen=True)
class JointControl:
    """5-dim bounded per-layer control signals emitted by JointGrowthRegulator J_theta."""

    p_drop: tuple[float, ...]
    lambda_anchor: tuple[float, ...]
    lr_damp: tuple[float, ...]
    split_protection_gate: tuple[float, ...]
    prune_overfit_ratio: tuple[float, ...]
    action_norm: torch.Tensor  # CPU float32 shape (L, 5) in [0, 1]


def joint_controls_to_norm(
    p_drop: Sequence[float],
    lambda_anchor: Sequence[float],
    lr_damp: Sequence[float],
    split_protection_gate: Sequence[float],
    prune_overfit_ratio: Sequence[float],
) -> torch.Tensor:
    """Convert bounded 5-dim per-layer controls into normalized [0, 1] tensor of shape (L, 5)."""
    p = torch.tensor([float(v) / P_DROP_MAX for v in p_drop], dtype=torch.float32).clamp(0.0, 1.0)
    lam = torch.tensor([float(v) / LAMBDA_ANCHOR_MAX for v in lambda_anchor], dtype=torch.float32).clamp(0.0, 1.0)
    lr = torch.tensor([(float(v) - LR_DAMP_MIN) / LR_DAMP_SPAN for v in lr_damp], dtype=torch.float32).clamp(0.0, 1.0)
    prot = torch.tensor([float(v) / SPLIT_PROT_MAX for v in split_protection_gate], dtype=torch.float32).clamp(0.0, 1.0)
    prune = torch.tensor([float(v) / PRUNE_OVERFIT_MAX for v in prune_overfit_ratio], dtype=torch.float32).clamp(0.0, 1.0)
    return torch.stack([p, lam, lr, prot, prune], dim=-1)


def norm_to_joint_controls(action_norm: torch.Tensor) -> JointControl:
    """Convert normalized [0, 1] tensor of shape (L, 5) into exact bounded JointControl."""
    u = action_norm.detach().float().cpu().clamp(0.0, 1.0)
    if u.ndim != 2 or u.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected action_norm shape (L, {ACTION_DIM}), got {tuple(u.shape)}")
    return JointControl(
        p_drop=tuple(float(v) for v in (u[:, 0] * P_DROP_MAX).tolist()),
        lambda_anchor=tuple(float(v) for v in (u[:, 1] * LAMBDA_ANCHOR_MAX).tolist()),
        lr_damp=tuple(float(v) for v in (LR_DAMP_MIN + u[:, 2] * LR_DAMP_SPAN).tolist()),
        split_protection_gate=tuple(float(v) for v in (u[:, 3] * SPLIT_PROT_MAX).tolist()),
        prune_overfit_ratio=tuple(float(v) for v in (u[:, 4] * PRUNE_OVERFIT_MAX).tolist()),
        action_norm=u.clone(),
    )


def build_joint_growth_features(
    *,
    train_nll: float,
    val_nll: float,
    prev_gap: float | None,
    best_val_nll: float,
    step: int,
    total_steps: int,
    confidence_sharpness: float,
    layer_telemetry: dict[str, list[float]],
) -> torch.Tensor:
    """Assemble exact (L, 12) CPU float32 dimensionless growth-coupled overfitting feature matrix."""
    gap = float(val_nll) - float(train_nll)
    delta_gap = 0.0 if prev_gap is None else (gap - float(prev_gap))
    val_rebound = float(val_nll) - float(best_val_nll)
    progress = float(step) / float(max(total_steps, 1))
    sharp = float(max(0.0, min(1.0, confidence_sharpness)))

    anchor_drifts = layer_telemetry["anchor_drift"]
    rank_collapses = layer_telemetry["act_rank_collapse"]
    log_gw = layer_telemetry["log_grad_weight_ratio"]
    width_ratios = layer_telemetry["layer_width_ratio"]
    norm_depths = layer_telemetry["norm_layer_depth"]
    steps_since_split = layer_telemetry["steps_since_split_norm"]
    newly_split_frac = layer_telemetry["newly_split_fraction"]

    L = len(anchor_drifts)
    rows: list[list[float]] = []
    for l_idx in range(L):
        rows.append([
            gap,
            delta_gap,
            val_rebound,
            progress,
            sharp,
            float(anchor_drifts[l_idx]),
            float(rank_collapses[l_idx]),
            float(log_gw[l_idx]),
            float(width_ratios[l_idx]),
            float(norm_depths[l_idx]),
            float(steps_since_split[l_idx]),
            float(newly_split_frac[l_idx]),
        ])
    return torch.tensor(rows, dtype=torch.float32)


class JointGrowthRegulator(nn.Module):
    """Joint growth-phase & anti-overfitting per-layer controller J_theta (<48 KB, <1ms forward).

    Architecture:
        FeatureStandardize(12) -> LayerNorm(12) -> Linear(12, 32) -> SiLU
        -> Layer-wise Set Self-Attention(32, 4 heads) + Residual
        -> Residual MLP (32 -> 64 -> 32)
        -> LayerNorm(32) -> Linear(32, 5) -> 5 Bounded Sigmoid Heads
    """

    def __init__(
        self,
        *,
        input_dim: int = JOINT_FEATURE_DIM,
        hidden_dim: int = 32,
        num_heads: int = 4,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.ffn_mult = int(ffn_mult)

        self.in_norm = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, hidden_dim)

        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.attn = _LayerSetSelfAttention(hidden_dim=hidden_dim, num_heads=num_heads)

        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_mult),
            nn.SiLU(),
            nn.Linear(hidden_dim * ffn_mult, hidden_dim),
        )

        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, ACTION_DIM)

        self.register_buffer("feat_mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(input_dim, dtype=torch.float32))

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def parameter_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    @torch.no_grad()
    def fit_feature_stats(self, feature_matrices: Sequence[torch.Tensor]) -> None:
        if not feature_matrices:
            return
        stacked = torch.cat([m.detach().float().reshape(-1, self.input_dim) for m in feature_matrices], dim=0)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False).clamp(min=1e-3)
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)

    def forward_normalized(self, features: torch.Tensor) -> torch.Tensor:
        """Return normalized control signals in (0, 1)^5 with shape (L, 5) or (B, L, 5)."""
        squeeze = features.ndim == 2
        x = features.unsqueeze(0) if squeeze else features
        x = ((x.float() - self.feat_mean) / self.feat_std).clamp(min=-4.0, max=4.0)
        h = F.silu(self.in_proj(self.in_norm(x)))
        h = h + self.attn(self.attn_norm(h))
        h = h + self.ffn(self.ffn_norm(h))
        u = torch.sigmoid(self.head(self.out_norm(h)))
        return u.squeeze(0) if squeeze else u

    def forward(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return bounded (p_drop, lambda_anchor, lr_damp, split_protection_gate, prune_overfit_ratio)."""
        u = self.forward_normalized(features)
        p_drop = P_DROP_MAX * u[..., 0]
        lambda_anchor = LAMBDA_ANCHOR_MAX * u[..., 1]
        lr_damp = LR_DAMP_MIN + LR_DAMP_SPAN * u[..., 2]
        split_prot = SPLIT_PROT_MAX * u[..., 3]
        prune_ratio = PRUNE_OVERFIT_MAX * u[..., 4]
        return p_drop, lambda_anchor, lr_damp, split_prot, prune_ratio

    @torch.no_grad()
    def predict_control(
        self,
        features: torch.Tensor,
        *,
        explore_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> JointControl:
        """Predict bounded 5-dim JointControl from (L, 12) features (<1ms CPU forward)."""
        was_training = self.training
        self.eval()
        try:
            u = self.forward_normalized(features).detach().cpu()
            if explore_std > 0.0:
                noise = torch.randn(u.shape, generator=generator, dtype=torch.float32) * float(explore_std)
                u = (u + noise).clamp(0.02, 0.98)
            return norm_to_joint_controls(u)
        finally:
            self.train(was_training)

    def clone(self) -> "JointGrowthRegulator":
        copied = JointGrowthRegulator(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            ffn_mult=self.ffn_mult,
        )
        copied.load_state_dict({k: v.detach().clone() for k, v in self.state_dict().items()})
        copied.eval()
        return copied


class CrashRepulsionTrainer:
    """Trains JointGrowthRegulator J_theta via Safe Regression + Crash-Repulsion + Pairwise Preference.

    Loss:
        L(theta) = L_safe_mse(theta)
                 + lambda_crash * mean_{(s, a_crash, w) in B_crash} [ w * max(0, m - d(J_theta(s), a_crash))^2 ]
                 + lambda_pair  * mean_{(s_c, a_c, a_+)} [ max(0, m_pair + d(J_theta(s_c), a_+) - d(J_theta(s_c), a_c))^2 ]

    When `use_crash_repulsion=False` (arm2 clean ablation), sets lambda_crash = lambda_pair = 0.0
    and never reads CrashNegativeBuffer.
    """

    def __init__(
        self,
        net: JointGrowthRegulator,
        *,
        lr: float = 3.0e-3,
        weight_decay: float = 1.5e-2,
        lambda_crash: float = 1.25,
        crash_margin: float = 0.65,
        lambda_pair: float = 0.60,
        pair_margin: float = 0.30,
        utility_temperature: float = 0.50,
    ) -> None:
        self.net = net
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.lambda_crash = float(lambda_crash)
        self.crash_margin = float(crash_margin)
        self.lambda_pair = float(lambda_pair)
        self.pair_margin = float(pair_margin)
        self.utility_temperature = float(utility_temperature)

    def fit(
        self,
        safe_buffer: SafePositiveBuffer,
        crash_buffer: CrashNegativeBuffer | None,
        *,
        use_crash_repulsion: bool = True,
        epochs: int = 120,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Train J_theta on SafePositiveBuffer (+ CrashNegativeBuffer when use_crash_repulsion=True)."""
        safe_recs = list(safe_buffer.training_records())
        crash_recs = list(crash_buffer.records) if (use_crash_repulsion and crash_buffer is not None) else []
        if not safe_recs and not crash_recs:
            raise ValueError("Cannot train JointGrowthRegulator with both safe and crash buffers empty")

        torch.manual_seed(int(seed))
        all_states = [r.state_features for r in safe_recs] + [r.state_features for r in crash_recs]
        self.net.fit_feature_stats(all_states)

        # Measure pre-training distance from crash actions (for audit)
        dist_before = (
            crash_buffer.mean_distance_from_policy(self.net.forward_normalized)
            if (crash_buffer is not None and len(crash_buffer) > 0)
            else 0.0
        )

        # Pre-compute utility weights for safe positives
        if safe_recs:
            utils = torch.tensor([r.realized_utility for r in safe_recs], dtype=torch.float32)
            if utils.numel() >= 2 and float(utils.std(unbiased=False).item()) > 1e-6:
                adv = ((utils - utils.mean()) / utils.std(unbiased=False)).clamp(min=-3.0, max=3.0)
                safe_weights = F.softmax(adv / self.utility_temperature, dim=0)
            else:
                safe_weights = torch.ones_like(utils) / float(max(utils.numel(), 1))
        else:
            safe_weights = torch.empty(0, dtype=torch.float32)

        # Match each crash record with its nearest safe transition in standardized state space for pairwise preference
        paired_triplets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
        if use_crash_repulsion and crash_recs and safe_recs:
            for cr in crash_recs:
                nearest = safe_buffer.find_nearest_safe(
                    cr.state_features,
                    just_split=cr.just_split,
                    feat_mean=self.net.feat_mean,
                    feat_std=self.net.feat_std,
                )
                if nearest is not None:
                    paired_triplets.append(
                        (cr.state_features, cr.action_norm, nearest.action_norm, float(cr.severity_weight))
                    )

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        init_total: float | None = None
        last_total = 0.0
        last_safe = 0.0
        last_crash = 0.0
        last_pair = 0.0

        for _ in range(int(epochs)):
            self.net.train()
            opt.zero_grad(set_to_none=True)

            mean_preds: list[torch.Tensor] = []

            if safe_recs:
                safe_losses: list[torch.Tensor] = []
                for rec in safe_recs:
                    pred = self.net.forward_normalized(rec.state_features)
                    mean_preds.append(pred.mean(dim=0))
                    safe_losses.append(F.mse_loss(pred, rec.action_norm))
                loss_safe = (safe_weights * torch.stack(safe_losses)).sum()
            else:
                loss_safe = torch.zeros((), dtype=torch.float32)

            if use_crash_repulsion and crash_recs:
                rep_terms: list[torch.Tensor] = []
                for cr in crash_recs:
                    pred_c = self.net.forward_normalized(cr.state_features)
                    mean_preds.append(pred_c.mean(dim=0))
                    dist_c = action_l2_distance(pred_c, cr.action_norm)
                    hinge = F.relu(self.crash_margin - dist_c)
                    rep_terms.append(float(cr.severity_weight) * hinge.pow(2))
                loss_crash = torch.stack(rep_terms).mean()
            else:
                loss_crash = torch.zeros((), dtype=torch.float32)

            if use_crash_repulsion and paired_triplets:
                pair_terms: list[torch.Tensor] = []
                for s_c, a_c, a_pos, w_c in paired_triplets:
                    pred_c = self.net.forward_normalized(s_c)
                    d_pos = action_l2_distance(pred_c, a_pos)
                    d_neg = action_l2_distance(pred_c, a_c)
                    pair_hinge = F.relu(self.pair_margin + d_pos - d_neg)
                    pair_terms.append(min(2.5, w_c) * pair_hinge.pow(2))
                loss_pair = torch.stack(pair_terms).mean()
            else:
                loss_pair = torch.zeros((), dtype=torch.float32)

            total = loss_safe
            if use_crash_repulsion:
                total = total + self.lambda_crash * loss_crash + self.lambda_pair * loss_pair

            # Mild state-diversity regularizer so controller adapts dynamically across growth phases
            if len(mean_preds) >= 2:
                pred_stack = torch.stack(mean_preds, dim=0)
                state_std = pred_stack.std(dim=0, unbiased=False).clamp(max=0.25).mean()
                total = total - 0.010 * state_std

            total.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.5)
            opt.step()

            t_val = float(total.item())
            if init_total is None:
                init_total = t_val
            last_total = t_val
            last_safe = float(loss_safe.item())
            last_crash = float(loss_crash.item())
            last_pair = float(loss_pair.item())

        self.net.eval()
        dist_after = (
            crash_buffer.mean_distance_from_policy(self.net.forward_normalized)
            if (crash_buffer is not None and len(crash_buffer) > 0)
            else 0.0
        )

        return {
            "use_crash_repulsion": bool(use_crash_repulsion),
            "epochs_run": int(epochs),
            "num_safe_records": len(safe_recs),
            "num_crash_records": len(crash_recs),
            "num_pairwise_triplets": len(paired_triplets),
            "initial_total_loss": float(init_total if init_total is not None else 0.0),
            "final_total_loss": last_total,
            "final_safe_mse_loss": last_safe,
            "final_crash_repulsion_loss": last_crash,
            "final_pairwise_loss": last_pair,
            "mean_distance_from_crash_actions_before": float(dist_before),
            "mean_distance_from_crash_actions_after": float(dist_after),
        }


class ProtectedExpandableLayer(ExpandableTicketLayerV2):
    """Read-only subclass of ExpandableTicketLayerV2 with growth-phase tracking, split protection, and hard pruning."""

    def __init__(
        self,
        dense: nn.Linear,
        *,
        r_init: int,
        r_max: int,
        alpha: float = 1.0,
        p_drop: float = 0.0,
        protection_horizon: int = 32,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__(
            dense,
            r_init=r_init,
            r_max=r_max,
            alpha=alpha,
            p_drop=p_drop,
            generator=generator,
        )
        self.protection_horizon = int(max(1, protection_horizon))
        self.split_protection_gate: float = 0.0
        self._current_step: int = 0
        self._pending_split_step: int | None = None
        self._birth_step: list[int] = [-1] * r_init
        self._last_split_step: list[int] = [-1] * r_init
        self._last_layer_split_step: int = -1
        self._ema_train_act_energy: torch.Tensor = torch.zeros(r_init, dtype=torch.float32)

    def set_split_protection_gate(self, gate: float) -> None:
        self.split_protection_gate = float(max(0.0, min(1.0, gate)))

    def set_current_step(self, step: int) -> None:
        self._current_step = int(step)

    def channel_recency(self, current_step: int | None = None) -> torch.Tensor:
        """Per-channel recency in [0, 1]: 1.0 right after split, decaying linearly to 0.0 over protection_horizon."""
        st = self._current_step if current_step is None else int(current_step)
        H = float(self.protection_horizon)
        vals: list[float] = []
        for s_step in self._last_split_step:
            if s_step >= 0 and 0 <= (st - s_step) < self.protection_horizon:
                vals.append(max(0.0, min(1.0, 1.0 - float(st - s_step) / H)))
            else:
                vals.append(0.0)
        return torch.tensor(vals, dtype=torch.float32)

    def channel_protection_alpha(self, current_step: int | None = None) -> torch.Tensor:
        """Effective per-channel protection alpha_c = split_protection_gate * recency_c in [0, 1]."""
        return self.channel_recency(current_step) * float(self.split_protection_gate)

    def steps_since_split_norm(self, current_step: int | None = None) -> float:
        """Normalized steps since most recent split in this layer: 0.0 = just split, 1.0 = fully steady state."""
        if self._last_layer_split_step < 0:
            return 1.0
        st = self._current_step if current_step is None else int(current_step)
        elapsed = max(0, st - self._last_layer_split_step)
        return float(min(1.0, float(elapsed) / float(self.protection_horizon)))

    def newly_split_fraction(self, current_step: int | None = None) -> float:
        """Fraction of active channels in this layer born within the current protection horizon."""
        st = self._current_step if current_step is None else int(current_step)
        if self.rank == 0:
            return 0.0
        recent = sum(
            1 for b_step in self._birth_step if b_step >= 0 and 0 <= (st - b_step) < self.protection_horizon
        )
        return float(recent) / float(self.rank)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        original = self.dense(values)
        if not self.enabled:
            return original
        z = F.linear(values.float(), self.a)
        if self.training:
            # Zero-extra-pass EMA of per-channel training activation energy E[z_j^2]
            with torch.no_grad():
                z_sq = z.detach().float().reshape(-1, self.rank).pow(2).mean(dim=0).cpu()
                self._ema_train_act_energy.mul_(0.85).add_(z_sq, alpha=0.15)
        if self.capture_eval_z and not self.training:
            z_det = z.detach().float().reshape(-1, self.rank)
            if z_det.shape[0] > 64:
                stride = max(1, z_det.shape[0] // 64)
                z_det = z_det[::stride][:64]
            self._eval_z_chunks.append(z_det.cpu())
        if self.training and self.p_drop > 0.0:
            if self.split_protection_gate > 0.0 and self._last_layer_split_step >= 0:
                alpha_prot = self.channel_protection_alpha().to(device=z.device, dtype=z.dtype)
                keep_prob = (1.0 - float(self.p_drop) * (1.0 - alpha_prot)).clamp(min=0.10, max=1.0)
                mask = (torch.rand_like(z) < keep_prob).to(z.dtype) / keep_prob
                z = z * mask
            else:
                z = F.dropout(z, p=self.p_drop, training=True)
        if self.capture_activations:
            if z.requires_grad:
                z.retain_grad()
            self._last_z = z
        residual = F.linear(z, self.b) * self.alpha
        return (original.float() + residual).to(original.dtype)

    def protected_l2_sp_penalty(self, current_step: int | None = None) -> torch.Tensor:
        """Channel-weighted L2-SP drift where newly-split protected channels are exempt from anchor pull."""
        per_ch_a = (self.a - self._anchor_a).pow(2).sum(dim=1)  # (r_l,)
        per_ch_b = (self.b - self._anchor_b).pow(2).sum(dim=0)  # (r_l,)
        per_ch = per_ch_a + per_ch_b
        if self.split_protection_gate > 0.0 and self._last_layer_split_step >= 0:
            alpha_prot = self.channel_protection_alpha(current_step).to(device=per_ch.device, dtype=per_ch.dtype)
            weights = (1.0 - alpha_prot).clamp(min=0.0, max=1.0)
            return (weights * per_ch).sum()
        return per_ch.sum()

    @torch.no_grad()
    def split_neurons(
        self,
        neuron_indices: Sequence[int],
        *,
        conflict_dirs: dict[int, torch.Tensor] | None = None,
        epsilon_scale: float = 0.05,
        optimizer: torch.optim.Optimizer | None = None,
        fallback_seed: int = 0,
        split_step: int | None = None,
    ) -> list[tuple[int, int]]:
        r_old = self.rank
        pairs = super().split_neurons(
            neuron_indices,
            conflict_dirs=conflict_dirs,
            epsilon_scale=epsilon_scale,
            optimizer=optimizer,
            fallback_seed=fallback_seed,
        )
        if not pairs:
            return pairs
        st = (
            int(split_step)
            if split_step is not None
            else (int(self._pending_split_step) if self._pending_split_step is not None else self._current_step)
        )
        new_birth = list(self._birth_step) + [st] * len(pairs)
        new_last = list(self._last_split_step) + [st] * len(pairs)
        new_ema = torch.zeros(r_old + len(pairs), dtype=torch.float32)
        new_ema[:r_old].copy_(self._ema_train_act_energy)
        for src, dst in pairs:
            new_last[src] = st
            new_last[dst] = st
            new_birth[dst] = st
            new_ema[dst] = self._ema_train_act_energy[src]
        self._birth_step = new_birth
        self._last_split_step = new_last
        self._last_layer_split_step = st
        self._ema_train_act_energy = new_ema
        return pairs

    @torch.no_grad()
    def hard_prune_overfit_channels(
        self,
        *,
        prune_ratio: float,
        current_step: int,
        neg_val_signal: float,
        layer_idx: int,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> list[dict[str, Any]]:
        """Hard-zero DeltaW_{l,j} -> 0 (b[:, j] = 0) on highest-overfit non-protected mature channels."""
        ratio = float(max(0.0, min(PRUNE_OVERFIT_MAX, prune_ratio)))
        if ratio < 0.04 or self.rank <= 2:
            return []

        recency = self.channel_recency(current_step)
        b_norms = self.b.detach().float().norm(dim=0).cpu()
        active_nonzero = int((b_norms > 1e-6).sum().item())
        min_keep = max(2, self.rank // 2)
        max_removable = active_nonzero - min_keep
        if max_removable <= 0:
            return []

        eligible: list[int] = [
            j
            for j in range(self.rank)
            if float(recency[j].item()) <= 1e-6 and float(b_norms[j].item()) > 1e-6
        ]
        if not eligible:
            return []

        k_raw = int(math.floor(ratio * len(eligible) + 1e-9))
        if k_raw == 0 and ratio >= 0.08 and len(eligible) >= 4 and float(neg_val_signal) > 0.015:
            k_raw = 1
        k_prune = min(max_removable, k_raw)
        if k_prune <= 0:
            return []

        # Overfit score = train_act_energy * weight_anchor_drift * (1 + 10 * max(0, neg_val_signal))
        drift_a = (self.a.detach().float() - self._anchor_a.detach().float()).norm(dim=1).cpu()
        drift_b = (self.b.detach().float() - self._anchor_b.detach().float()).norm(dim=0).cpu()
        val_mult = 1.0 + 10.0 * max(0.0, float(neg_val_signal))

        scored: list[tuple[float, int]] = []
        for j in eligible:
            act_e = float(self._ema_train_act_energy[j].item())
            w_drift = float(drift_a[j].item() + drift_b[j].item())
            # Use tiny floor on act_e so newly-warmed channels with huge weight drift are still rankable
            score_j = max(act_e, 1e-4) * max(w_drift, 1e-4) * val_mult
            scored.append((score_j, j))
        scored.sort(key=lambda kv: kv[0], reverse=True)

        pruned_events: list[dict[str, Any]] = []
        for score_j, j in scored[:k_prune]:
            b_before = float(b_norms[j].item())
            # Hard zero output projection column -> exact DeltaW_{l,j} = alpha * b[:, j] @ a[j] == 0.0!
            self.b.data[:, j].zero_()
            self._anchor_b[:, j].zero_()
            self._ema_train_act_energy[j] = 0.0
            if optimizer is not None:
                st_b = optimizer.state.get(self.b)
                if isinstance(st_b, dict) and isinstance(st_b.get("exp_avg"), torch.Tensor):
                    st_b["exp_avg"][:, j].zero_()
            b_after = float(self.b.detach().float()[:, j].norm().item())
            pruned_events.append(
                {
                    "step": int(current_step),
                    "layer_idx": int(layer_idx),
                    "channel_idx": int(j),
                    "overfit_score": float(score_j),
                    "neg_val_signal": float(neg_val_signal),
                    "b_norm_before": b_before,
                    "b_norm_after": b_after,
                }
            )
        return pruned_events

    def snapshot(self) -> dict[str, Any]:
        snap = super().snapshot()
        snap["birth_step"] = list(self._birth_step)
        snap["last_split_step"] = list(self._last_split_step)
        snap["last_layer_split_step"] = int(self._last_layer_split_step)
        snap["split_protection_gate"] = float(self.split_protection_gate)
        snap["ema_train_act_energy"] = self._ema_train_act_energy.detach().to("cpu", copy=True)
        return snap

    @torch.no_grad()
    def restore(self, snap: dict[str, Any], *, optimizer: torch.optim.Optimizer | None = None) -> float:
        drift = super().restore(snap, optimizer=optimizer)
        self._birth_step = list(snap.get("birth_step", [-1] * self.rank))
        self._last_split_step = list(snap.get("last_split_step", [-1] * self.rank))
        self._last_layer_split_step = int(snap.get("last_layer_split_step", -1))
        self.split_protection_gate = float(snap.get("split_protection_gate", self.split_protection_gate))
        if "ema_train_act_energy" in snap:
            self._ema_train_act_energy = snap["ema_train_act_energy"].detach().to("cpu", copy=True)
        else:
            self._ema_train_act_energy = torch.zeros(self.rank, dtype=torch.float32)
        return drift


class ProtectedExpandableSystem(ExpandableTicketSystemV2):
    """Manages top-L ProtectedExpandableLayer blocks with split protection, per-channel LR damp, and hard pruning."""

    def __init__(
        self,
        model: nn.Module,
        *,
        num_layers: int = 8,
        r_init: int = 2,
        r_max: int = 24,
        alpha: float = 1.0,
        p_drop: float = 0.0,
        protection_horizon: int = 32,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.num_layers = int(num_layers)
        self.r_init = int(r_init)
        self.r_max = int(r_max)
        self.alpha = float(alpha)
        self.protection_horizon = int(max(1, protection_horizon))

        total_blocks = int(model.config.num_hidden_layers)
        if not (1 <= self.num_layers <= total_blocks):
            raise ValueError(f"num_layers={self.num_layers} out of range for model with {total_blocks} blocks")
        self.block_indices: tuple[int, ...] = tuple(range(total_blocks - self.num_layers, total_blocks))

        self._parents: list[nn.Module] = []
        self._original_denses: list[nn.Linear] = []
        self.layers: list[ProtectedExpandableLayer] = []
        self._attached = False

        # Match ExpandableTicketSystemV2's exact RNG sequence so initial weights are byte-identical per seed!
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for block_idx in self.block_indices:
            mlp_path = f"model.layers.{block_idx}.mlp"
            parent = model.get_submodule(mlp_path)
            dense = getattr(parent, "down_proj")
            if type(dense) is not nn.Linear:
                raise TypeError(f"Expected native nn.Linear at {mlp_path}.down_proj, got {type(dense)}")
            self._parents.append(parent)
            self._original_denses.append(dense)
            self.layers.append(
                ProtectedExpandableLayer(
                    dense,
                    r_init=self.r_init,
                    r_max=self.r_max,
                    alpha=self.alpha,
                    p_drop=p_drop,
                    protection_horizon=self.protection_horizon,
                    generator=gen,
                )
            )

    def set_current_step(self, step: int) -> None:
        for layer in self.layers:
            layer.set_current_step(step)

    def apply_joint_controls(
        self,
        *,
        p_drops: Sequence[float] | None = None,
        split_protection_gates: Sequence[float] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        base_lr: float | None = None,
        lr_damps: Sequence[float] | None = None,
    ) -> None:
        """Apply per-layer p_drop, split_protection_gate, and base LR."""
        if split_protection_gates is not None:
            if len(split_protection_gates) != len(self.layers):
                raise ValueError(f"Expected {len(self.layers)} split_protection_gates, got {len(split_protection_gates)}")
            for layer, gate in zip(self.layers, split_protection_gates, strict=True):
                layer.set_split_protection_gate(float(gate))
        self.apply_layer_controls(
            p_drops=p_drops,
            optimizer=optimizer,
            base_lr=base_lr,
            lr_damps=lr_damps,
        )

    @torch.no_grad()
    def step_with_protected_lr_damp(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        base_lr: float,
        lr_damps: Sequence[float],
        current_step: int,
    ) -> None:
        """Execute AdamW step with exact per-channel LR scaling that exempts protected newly-split channels.

        For mature channel c (alpha_prot_c = 0): effective update multiplier = lr_damp_l.
        For newly-split protected channel c (alpha_prot_c = 1): effective update multiplier = 1.0 (full base_lr!).
        """
        need_blend: list[tuple[int, float, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for l_idx, (pg, layer, damp) in enumerate(zip(optimizer.param_groups, self.layers, lr_damps, strict=True)):
            damp_f = float(damp)
            if damp_f < 1.0 - 1e-6 and layer.split_protection_gate > 0.0 and layer._last_layer_split_step >= 0:
                alpha_prot = layer.channel_protection_alpha(current_step)
                if float(alpha_prot.max().item()) > 1e-6:
                    # Run AdamW at full base_lr for this layer, then scale each channel update exactly!
                    pg["lr"] = float(base_lr)
                    scale_c = (damp_f + alpha_prot * (1.0 - damp_f)).clamp(min=LR_DAMP_MIN, max=1.0)
                    need_blend.append(
                        (
                            l_idx,
                            damp_f,
                            scale_c.to(device=layer.a.device, dtype=torch.float32),
                            layer.a.data.clone(),
                            layer.b.data.clone(),
                        )
                    )
                    continue
            pg["lr"] = float(base_lr) * damp_f

        optimizer.step()

        for l_idx, _damp_f, scale_c, a_old, b_old in need_blend:
            layer = self.layers[l_idx]
            layer.a.data.sub_(a_old).mul_(scale_c[:, None]).add_(a_old)
            layer.b.data.sub_(b_old).mul_(scale_c[None, :]).add_(b_old)

    def protected_l2_sp_loss(
        self,
        lambda_anchors: Sequence[float],
        *,
        current_step: int,
    ) -> torch.Tensor:
        """Per-layer L2-SP loss exempting newly-split channels via split_protection_gate."""
        if len(lambda_anchors) != len(self.layers):
            raise ValueError(f"Expected {len(self.layers)} lambda_anchors, got {len(lambda_anchors)}")
        total: torch.Tensor | None = None
        for lam, layer in zip(lambda_anchors, self.layers, strict=True):
            lam_f = float(lam)
            if lam_f <= 0.0:
                continue
            term = lam_f * layer.protected_l2_sp_penalty(current_step)
            total = term if total is None else (total + term)
        if total is None:
            return torch.zeros((), dtype=torch.float32, device=self.layers[0].a.device)
        return total

    def apply_split_event(
        self,
        selected_neurons: Sequence[tuple[int, int]],
        *,
        conflict_dirs: dict[tuple[int, int], torch.Tensor] | None = None,
        epsilon_scale: float = 0.05,
        optimizer: torch.optim.Optimizer | None = None,
        probe_logits_fn: Any = None,
        step: int = 0,
        fallback_seed: int = 0,
    ) -> SplitEventReport:
        for layer in self.layers:
            layer._pending_split_step = int(step)
        try:
            return super().apply_split_event(
                selected_neurons,
                conflict_dirs=conflict_dirs,
                epsilon_scale=epsilon_scale,
                optimizer=optimizer,
                probe_logits_fn=probe_logits_fn,
                step=step,
                fallback_seed=fallback_seed,
            )
        finally:
            for layer in self.layers:
                layer._pending_split_step = None

    def collect_joint_telemetry(self, *, current_step: int) -> dict[str, list[float]]:
        """Return 5 base layer telemetry lists + 2 growth-phase lists (`steps_since_split_norm`, `newly_split_fraction`)."""
        base = self.collect_layer_telemetry()
        base["steps_since_split_norm"] = [layer.steps_since_split_norm(current_step) for layer in self.layers]
        base["newly_split_fraction"] = [layer.newly_split_fraction(current_step) for layer in self.layers]
        return base

    def hard_prune_overfit_channels(
        self,
        *,
        prune_ratios: Sequence[float],
        current_step: int,
        neg_val_signal: float,
        gen_gap: float,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> list[dict[str, Any]]:
        """Execute arm4 hard overfit channel zeroing (DeltaW_{l,j} -> 0) when overfitting / val degradation occurs."""
        if len(prune_ratios) != len(self.layers):
            raise ValueError(f"Expected {len(self.layers)} prune_ratios, got {len(prune_ratios)}")
        # Only prune when there is an objective negative validation improvement or elevated generalization gap
        if float(neg_val_signal) <= 0.005 and not (float(gen_gap) > 0.020 and float(neg_val_signal) >= 0.0):
            return []
        events: list[dict[str, Any]] = []
        for l_idx, (layer, ratio) in enumerate(zip(self.layers, prune_ratios, strict=True)):
            events.extend(
                layer.hard_prune_overfit_channels(
                    prune_ratio=float(ratio),
                    current_step=current_step,
                    neg_val_signal=neg_val_signal,
                    layer_idx=l_idx,
                    optimizer=optimizer,
                )
            )
        return events


def summarize_joint_trajectory(trajectory: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Quantify JointGrowthRegulator 5-dim dynamic control response across training checkpoints."""
    if not trajectory:
        return {"num_windows": 0, "non_constant_verified": False}

    def _stats(xs: list[float]) -> dict[str, float]:
        m = sum(xs) / len(xs)
        s = math.sqrt(sum((v - m) ** 2 for v in xs) / len(xs))
        return {
            "mean": float(m),
            "std": float(s),
            "min": float(min(xs)),
            "max": float(max(xs)),
            "range": float(max(xs) - min(xs)),
        }

    gaps = [float(r["gen_gap"]) for r in trajectory]
    p_drops = [float(r["mean_p_drop"]) for r in trajectory]
    lambdas = [float(r["mean_lambda_anchor"]) for r in trajectory]
    lr_damps = [float(r["mean_lr_damp"]) for r in trajectory]
    prot_gates = [float(r["mean_split_protection_gate"]) for r in trajectory]
    prune_ratios = [float(r["mean_prune_overfit_ratio"]) for r in trajectory]

    p_st = _stats(p_drops)
    lam_st = _stats(lambdas)
    lr_st = _stats(lr_damps)
    prot_st = _stats(prot_gates)
    prune_st = _stats(prune_ratios)
    non_const = any(st["range"] > 1e-4 for st in (p_st, lam_st, lr_st, prot_st, prune_st))

    return {
        "num_windows": len(trajectory),
        "p_drop_stats": p_st,
        "lambda_anchor_stats": lam_st,
        "lr_damp_stats": lr_st,
        "split_protection_gate_stats": prot_st,
        "prune_overfit_ratio_stats": prune_st,
        "spearman_gap_vs_p_drop": spearman_rank_correlation(gaps, p_drops) if len(gaps) >= 3 else 0.0,
        "spearman_gap_vs_lr_damp": spearman_rank_correlation(gaps, lr_damps) if len(gaps) >= 3 else 0.0,
        "non_constant_verified": bool(non_const),
    }


__all__ = [
    "ACTION_DIM",
    "ACTION_NAMES",
    "JOINT_FEATURE_DIM",
    "JOINT_FEATURE_NAMES",
    "LAMBDA_ANCHOR_MAX",
    "LR_DAMP_MAX",
    "LR_DAMP_MIN",
    "LR_DAMP_SPAN",
    "PRUNE_OVERFIT_MAX",
    "P_DROP_MAX",
    "SPLIT_PROT_MAX",
    "CrashRepulsionTrainer",
    "JointControl",
    "JointGrowthRegulator",
    "ProtectedExpandableLayer",
    "ProtectedExpandableSystem",
    "build_joint_growth_features",
    "joint_controls_to_norm",
    "norm_to_joint_controls",
    "summarize_joint_trajectory",
]
