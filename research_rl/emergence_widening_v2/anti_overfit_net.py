"""Dedicated real-time Anti-Overfitting Control Network AntiOverfitNet (A_omega, <48 KB) + 0.0-drift Guardrail.

Extracts 10-dim black-box per-layer overfitting precursor features from eval_train / eval_val (zero test leakage):
  0. gen_gap               = val_nll - train_nll
  1. delta_gen_gap         = gap_t - gap_{t-1}
  2. val_rebound           = val_nll_t - best_val_nll
  3. train_progress        = step / total_steps
  4. confidence_sharpness  = 1 - entropy_ratio
  5. anchor_drift          = ||W_l - W_anchor_l||_F / (sqrt(r_l) + eps)
  6. act_rank_collapse     = 1 - (effective_rank_l / r_l)
  7. log_grad_weight_ratio = log(||g_l||_F / (||W_l||_F + eps))
  8. layer_width_ratio     = r_l / r_max
  9. norm_layer_depth      = l / (L - 1)

Outputs 3 continuous bounded per-layer anti-overfitting controls:
  - p_drop_l        = 0.40 * sigmoid(h_1)          in [0.00, 0.40]
  - lambda_anchor_l = 0.12 * sigmoid(h_2)          in [0.00, 0.12]
  - lr_damp_l       = 0.25 + 1.00 * sigmoid(h_3)   in [0.25, 1.25]

Trained via pure black-box Advantage-Weighted Regression (AWR) on real causal rollouts over meta_train/meta_val,
plus lightweight online self-evolution on eval_val (zero hardcoded rules, zero heldout_test leakage).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .emergence_predictor import spearman_rank_correlation

ANTI_OVERFIT_FEATURE_NAMES: tuple[str, ...] = (
    "gen_gap",
    "delta_gen_gap",
    "val_rebound",
    "train_progress",
    "confidence_sharpness",
    "anchor_drift",
    "act_rank_collapse",
    "log_grad_weight_ratio",
    "layer_width_ratio",
    "norm_layer_depth",
)
ANTI_OVERFIT_FEATURE_DIM: int = len(ANTI_OVERFIT_FEATURE_NAMES)

P_DROP_MAX: float = 0.40
LAMBDA_ANCHOR_MAX: float = 0.12
LR_DAMP_MIN: float = 0.25
LR_DAMP_SPAN: float = 1.00
LR_DAMP_MAX: float = LR_DAMP_MIN + LR_DAMP_SPAN  # 1.25


@dataclass(frozen=True)
class AntiOverfitControl:
    """Bounded per-layer control signals emitted by AntiOverfitNet A_omega."""

    p_drop: tuple[float, ...]
    lambda_anchor: tuple[float, ...]
    lr_damp: tuple[float, ...]
    action_norm: torch.Tensor  # CPU float32 shape (L, 3) in [0, 1]


@dataclass(frozen=True)
class AntiOverfitActionOutcome:
    """One causal rollout outcome from applying a candidate per-layer control action."""

    action_norm: torch.Tensor  # CPU float32 shape (L, 3) in [0, 1]
    realized_utility: float    # -(delta_val_nll + 0.4 * max(0, delta_gap))
    delta_val_nll: float = 0.0
    delta_gap: float = 0.0
    label: str = ""


@dataclass(frozen=True)
class AntiOverfitMetaCheckpoint:
    """One wide-trajectory overfitting state with M causal control outcomes."""

    features: torch.Tensor  # CPU float32 shape (L, 10)
    outcomes: tuple[AntiOverfitActionOutcome, ...]
    step: int = 0
    probe_seed: int = 0


def controls_to_norm(
    p_drop: Sequence[float],
    lambda_anchor: Sequence[float],
    lr_damp: Sequence[float],
) -> torch.Tensor:
    """Convert bounded per-layer controls into normalized [0, 1] tensor of shape (L, 3)."""
    p = torch.tensor([float(v) / P_DROP_MAX for v in p_drop], dtype=torch.float32).clamp(0.0, 1.0)
    lam = torch.tensor([float(v) / LAMBDA_ANCHOR_MAX for v in lambda_anchor], dtype=torch.float32).clamp(0.0, 1.0)
    lr = torch.tensor([(float(v) - LR_DAMP_MIN) / LR_DAMP_SPAN for v in lr_damp], dtype=torch.float32).clamp(0.0, 1.0)
    return torch.stack([p, lam, lr], dim=-1)


def norm_to_controls(action_norm: torch.Tensor) -> AntiOverfitControl:
    """Convert normalized [0, 1] tensor of shape (L, 3) into exact bounded AntiOverfitControl."""
    u = action_norm.detach().float().cpu().clamp(0.0, 1.0)
    if u.ndim != 2 or u.shape[1] != 3:
        raise ValueError(f"Expected action_norm shape (L, 3), got {tuple(u.shape)}")
    p_drop = tuple(float(v) for v in (u[:, 0] * P_DROP_MAX).tolist())
    lam = tuple(float(v) for v in (u[:, 1] * LAMBDA_ANCHOR_MAX).tolist())
    lr_damp = tuple(float(v) for v in (LR_DAMP_MIN + u[:, 2] * LR_DAMP_SPAN).tolist())
    return AntiOverfitControl(
        p_drop=p_drop,
        lambda_anchor=lam,
        lr_damp=lr_damp,
        action_norm=u.clone(),
    )


def compute_generalization_utility(delta_val_nll: float, delta_gap: float) -> float:
    """Exact real-time generalization utility U = -(delta_val_nll + 0.4 * max(0, delta_gap))."""
    return float(-(float(delta_val_nll) + 0.4 * max(0.0, float(delta_gap))))


def build_layer_overfit_features(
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
    """Assemble exact (L, 10) CPU float32 overfitting precursor feature matrix."""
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
        ])
    return torch.tensor(rows, dtype=torch.float32)


class _LayerSetSelfAttention(nn.Module):
    """Multi-head layer-wise set self-attention (32-dim, 4 heads)."""

    def __init__(self, hidden_dim: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_layers, dim = x.shape
        q = self.q_proj(x).view(bsz, n_layers, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, n_layers, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, n_layers, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, n_layers, dim)
        return self.o_proj(out)


class AntiOverfitNet(nn.Module):
    """Dedicated real-time per-layer Anti-Overfitting Control Network A_omega (<48 KB).

    Architecture:
        LayerNorm(10) -> Linear(10, 32) -> SiLU
        -> Layer-wise Set Self-Attention(32, 4 heads) + Residual
        -> Residual MLP (32 -> 64 -> 32)
        -> LayerNorm(32) -> Linear(32, 3) -> 3 Bounded Sigmoid Heads
    """

    def __init__(
        self,
        *,
        input_dim: int = ANTI_OVERFIT_FEATURE_DIM,
        hidden_dim: int = 32,
        num_heads: int = 4,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)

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
        self.head = nn.Linear(hidden_dim, 3)

        # Cross-step feature standardization buffers (preserves global trajectory signals like gen_gap!)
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
        """Return normalized control signals in (0, 1)^3 with shape (L, 3) or (B, L, 3)."""
        squeeze = features.ndim == 2
        x = features.unsqueeze(0) if squeeze else features
        x = ((x.float() - self.feat_mean) / self.feat_std).clamp(min=-4.0, max=4.0)
        h = F.silu(self.in_proj(self.in_norm(x)))
        h = h + self.attn(self.attn_norm(h))
        h = h + self.ffn(self.ffn_norm(h))
        u = torch.sigmoid(self.head(self.out_norm(h)))
        return u.squeeze(0) if squeeze else u

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return bounded (p_drop, lambda_anchor, lr_damp) tensors of shape (L,) or (B, L)."""
        u = self.forward_normalized(features)
        p_drop = P_DROP_MAX * u[..., 0]
        lambda_anchor = LAMBDA_ANCHOR_MAX * u[..., 1]
        lr_damp = LR_DAMP_MIN + LR_DAMP_SPAN * u[..., 2]
        return p_drop, lambda_anchor, lr_damp

    @torch.no_grad()
    def predict_control(
        self,
        features: torch.Tensor,
        *,
        explore_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> AntiOverfitControl:
        """Predict bounded AntiOverfitControl from (L, 10) features with optional tiny exploration jitter."""
        was_training = self.training
        self.eval()
        try:
            u = self.forward_normalized(features).detach().cpu()
            if explore_std > 0.0:
                noise = torch.randn(u.shape, generator=generator, dtype=torch.float32) * float(explore_std)
                u = (u + noise).clamp(0.02, 0.98)
            return norm_to_controls(u)
        finally:
            self.train(was_training)


def _checkpoint_awr_loss(
    net: AntiOverfitNet,
    ckpt: AntiOverfitMetaCheckpoint,
    *,
    temperature: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advantage-Weighted Regression loss on one real meta-checkpoint.

    Returns (loss_scalar, mean_pred_norm_3d).
    """
    pred_norm = net.forward_normalized(ckpt.features)  # (L, 3)
    utils = torch.tensor(
        [float(o.realized_utility) for o in ckpt.outcomes],
        dtype=torch.float32,
        device=pred_norm.device,
    )
    u_mean = utils.mean()
    u_std = utils.std(unbiased=False)
    if float(u_std.item()) > 1e-6:
        adv = ((utils - u_mean) / u_std).clamp(min=-3.0, max=3.0)
    else:
        adv = utils - u_mean
    weights = F.softmax(adv / float(temperature), dim=0)

    per_outcome = torch.stack(
        [
            F.smooth_l1_loss(pred_norm, o.action_norm.to(device=pred_norm.device, dtype=torch.float32))
            for o in ckpt.outcomes
        ]
    )
    loss = (weights * per_outcome).sum()
    return loss, pred_norm.mean(dim=0)


class AntiOverfitTrainer:
    """Offline black-box AWR meta-trainer + online self-evolution updater for AntiOverfitNet A_omega."""

    def __init__(
        self,
        net: AntiOverfitNet,
        *,
        pretrain_lr: float = 3e-3,
        online_lr: float = 1e-3,
        weight_decay: float = 1.5e-2,
    ) -> None:
        self.net = net
        self.pretrain_lr = float(pretrain_lr)
        self.online_lr = float(online_lr)
        self.weight_decay = float(weight_decay)
        self._meta_replay: list[AntiOverfitMetaCheckpoint] = []
        self._online_records: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        self._online_opt: torch.optim.AdamW | None = None

    def pretrain(
        self,
        train_checkpoints: Sequence[AntiOverfitMetaCheckpoint],
        *,
        val_checkpoints: Sequence[AntiOverfitMetaCheckpoint] | None = None,
        max_epochs: int = 80,
        patience: int = 18,
        seed: int = 0,
    ) -> dict[str, object]:
        """Pretrain A_omega from scratch on real wide-channel overfitting rollouts (meta_train/meta_val only)."""
        if not train_checkpoints:
            raise ValueError("train_checkpoints must be non-empty")

        if val_checkpoints is None or len(val_checkpoints) == 0:
            if len(train_checkpoints) >= 4:
                n_val = max(1, len(train_checkpoints) // 4)
                fit_ckpts = list(train_checkpoints[:-n_val])
                es_ckpts = list(train_checkpoints[-n_val:])
            else:
                fit_ckpts = list(train_checkpoints)
                es_ckpts = []
        else:
            fit_ckpts = list(train_checkpoints)
            es_ckpts = list(val_checkpoints)

        torch.manual_seed(int(seed))
        self.net.fit_feature_stats([c.features for c in fit_ckpts])
        self._meta_replay = list(fit_ckpts)

        opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.pretrain_lr,
            weight_decay=self.weight_decay,
        )

        train_loss_hist: list[float] = []
        best_val_loss = float("inf")
        best_epoch = 0
        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        no_improve = 0

        for epoch in range(1, int(max_epochs) + 1):
            self.net.train()
            opt.zero_grad(set_to_none=True)
            losses: list[torch.Tensor] = []
            mean_preds: list[torch.Tensor] = []
            for ckpt in fit_ckpts:
                l_c, mp_c = _checkpoint_awr_loss(self.net, ckpt)
                losses.append(l_c)
                mean_preds.append(mp_c)
            total = torch.stack(losses).mean()
            # Tiny anti-constant-collapse regularizer across states when >= 2 checkpoints exist
            if len(mean_preds) >= 2:
                pred_stack = torch.stack(mean_preds, dim=0)  # (C, 3)
                state_std = pred_stack.std(dim=0, unbiased=False).clamp(max=0.30).mean()
                total = total - 0.015 * state_std

            total.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.5)
            opt.step()
            train_loss_hist.append(float(total.item()))

            if es_ckpts:
                self.net.eval()
                with torch.no_grad():
                    v_loss = float(torch.stack([_checkpoint_awr_loss(self.net, c)[0] for c in es_ckpts]).mean().item())
                if v_loss < best_val_loss - 1e-5:
                    best_val_loss = v_loss
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= int(patience) and epoch >= 12:
                        break
            else:
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        self.net.load_state_dict(best_state)
        self.net.eval()
        self._online_opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.online_lr,
            weight_decay=self.weight_decay,
        )

        # Measure predicted control diversity across meta checkpoints
        with torch.no_grad():
            eval_set = es_ckpts if es_ckpts else fit_ckpts
            ctrl_means = torch.stack([self.net.forward_normalized(c.features).mean(dim=0) for c in eval_set], dim=0)
            ctrl_std = [float(v) for v in ctrl_means.std(dim=0, unbiased=False).tolist()] if len(eval_set) > 1 else [0.0, 0.0, 0.0]

        return {
            "max_epochs": int(max_epochs),
            "epochs_run": len(train_loss_hist),
            "best_epoch": int(best_epoch),
            "num_train_checkpoints": len(fit_ckpts),
            "num_val_checkpoints": len(es_ckpts),
            "num_train_outcomes": sum(len(c.outcomes) for c in fit_ckpts),
            "initial_train_loss": train_loss_hist[0],
            "final_train_loss": train_loss_hist[-1],
            "best_val_loss": float(best_val_loss) if es_ckpts else None,
            "val_pred_norm_std": {
                "p_drop_norm_std": ctrl_std[0],
                "lambda_anchor_norm_std": ctrl_std[1],
                "lr_damp_norm_std": ctrl_std[2],
            },
        }

    def clone_for_eval_run(self) -> tuple[AntiOverfitNet, "AntiOverfitTrainer"]:
        """Return an independent deep copy of pretrained A_omega + trainer for an isolated eval seed."""
        cloned = AntiOverfitNet(
            input_dim=self.net.input_dim,
            hidden_dim=self.net.hidden_dim,
            num_heads=self.net.num_heads,
        )
        cloned.load_state_dict({k: v.detach().clone() for k, v in self.net.state_dict().items()})
        cloned.eval()
        trainer = AntiOverfitTrainer(
            cloned,
            pretrain_lr=self.pretrain_lr,
            online_lr=self.online_lr,
            weight_decay=self.weight_decay,
        )
        trainer._meta_replay = list(self._meta_replay)
        trainer._online_opt = torch.optim.AdamW(
            cloned.parameters(),
            lr=self.online_lr,
            weight_decay=self.weight_decay,
        )
        return cloned, trainer

    def record_online_experience(
        self,
        features: torch.Tensor,
        action_norm: torch.Tensor,
        realized_utility: float,
    ) -> None:
        self._online_records.append(
            (
                features.detach().float().cpu().clone(),
                action_norm.detach().float().cpu().clone(),
                float(realized_utility),
            )
        )

    def online_self_update(self, *, steps: int = 2) -> dict[str, float]:
        """Lightweight online AWR policy update on observed eval_val transitions (zero test leakage)."""
        if not self._online_records:
            return {"online_buffer_size": 0.0, "online_update_steps": 0.0, "last_online_loss": 0.0}
        if self._online_opt is None:
            self._online_opt = torch.optim.AdamW(
                self.net.parameters(),
                lr=self.online_lr,
                weight_decay=self.weight_decay,
            )

        self.net.train()
        last_loss = 0.0
        for _ in range(int(steps)):
            self._online_opt.zero_grad(set_to_none=True)
            utils = torch.tensor([u for _, _, u in self._online_records], dtype=torch.float32)
            if utils.numel() >= 2 and float(utils.std(unbiased=False).item()) > 1e-6:
                adv = ((utils - utils.mean()) / utils.std(unbiased=False)).clamp(min=-3.0, max=3.0)
                weights = F.softmax(adv / 0.70, dim=0)
            else:
                weights = torch.ones_like(utils) / float(max(utils.numel(), 1))

            per_rec = torch.stack(
                [
                    F.smooth_l1_loss(self.net.forward_normalized(feat), act)
                    for feat, act, _ in self._online_records
                ]
            )
            online_loss = (weights * per_rec).sum()

            if self._meta_replay:
                replay_loss = torch.stack([_checkpoint_awr_loss(self.net, c)[0] for c in self._meta_replay]).mean()
                total = 0.45 * online_loss + 0.55 * replay_loss
            else:
                total = online_loss

            total.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.5)
            self._online_opt.step()
            last_loss = float(total.item())

        self.net.eval()
        return {
            "online_buffer_size": float(len(self._online_records)),
            "online_update_steps": float(steps),
            "last_online_loss": last_loss,
        }


class BestValGuardrail:
    """Exact 0.0-drift best-validation snapshot rollback guardrail.

    Monitors validation NLL at window boundaries:
      - Updates best_state and L2-SP anchors whenever val_nll improves.
      - Triggers mid-training rollback if val_nll rebounds beyond `rebound_redline` for `patience_windows`
        consecutive windows, restoring exact float32 weights with verified 0.0 drift.
      - Supports width-phase reset immediately after zero-shock widening so final parameter parity (R_final=96)
        is strictly preserved while never losing best validation quality!
    """

    def __init__(
        self,
        *,
        rebound_redline: float = 0.035,
        patience_windows: int = 2,
        enable_mid_rollback: bool = True,
    ) -> None:
        self.rebound_redline = float(rebound_redline)
        self.patience_windows = int(patience_windows)
        self.enable_mid_rollback = bool(enable_mid_rollback)

        self.best_val_nll: float = float("inf")
        self.best_step: int = -1
        self.best_state: list[dict[str, Any]] | None = None
        self.best_total_neurons: int = 0
        self.consecutive_rebounds: int = 0
        self.max_rollback_weight_drift: float = 0.0
        self.rollback_events: list[dict[str, Any]] = []

    def reset_for_new_width(
        self,
        *,
        step: int,
        val_nll: float,
        system: Any,
    ) -> None:
        """Anchor guardrail to the post-split zero-shock state at the new width."""
        self.best_val_nll = float(val_nll)
        self.best_step = int(step)
        self.best_state = system.snapshot_state()
        self.best_total_neurons = int(system.total_neurons)
        self.consecutive_rebounds = 0
        system.update_anchors()

    def observe(
        self,
        *,
        step: int,
        val_nll: float,
        system: Any,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> dict[str, Any]:
        """Observe current validation NLL, update best snapshot/anchors, or trigger 0.0-drift rollback."""
        val_f = float(val_nll)
        if self.best_state is None or val_f < self.best_val_nll - 1e-6:
            self.best_val_nll = val_f
            self.best_step = int(step)
            self.best_state = system.snapshot_state()
            self.best_total_neurons = int(system.total_neurons)
            self.consecutive_rebounds = 0
            system.update_anchors()
            return {"action": "new_best", "best_val_nll": self.best_val_nll, "step": int(step)}

        if val_f > self.best_val_nll + self.rebound_redline:
            self.consecutive_rebounds += 1
        else:
            self.consecutive_rebounds = 0

        if (
            self.enable_mid_rollback
            and self.consecutive_rebounds >= self.patience_windows
            and self.best_state is not None
            and self.best_total_neurons == int(system.total_neurons)
        ):
            drift = float(system.restore_state(self.best_state, optimizer=optimizer))
            self.max_rollback_weight_drift = max(self.max_rollback_weight_drift, drift)
            if drift != 0.0:
                raise RuntimeError(f"BestValGuardrail rollback drift non-zero: {drift}")
            system.update_anchors()
            # Dampen first-moment momentum gently so training doesn't immediately step back into the overfit basin
            if optimizer is not None:
                with torch.no_grad():
                    for st in optimizer.state.values():
                        if isinstance(st, dict) and isinstance(st.get("exp_avg"), torch.Tensor):
                            st["exp_avg"].mul_(0.5)
            event = {
                "trigger": "mid_training_rebound",
                "step": int(step),
                "rebounded_val_nll": val_f,
                "restored_from_step": int(self.best_step),
                "restored_val_nll": float(self.best_val_nll),
                "weight_drift": float(drift),
            }
            self.rollback_events.append(event)
            self.consecutive_rebounds = 0
            return {"action": "rollback", **event}

        return {
            "action": "continue",
            "best_val_nll": self.best_val_nll,
            "consecutive_rebounds": self.consecutive_rebounds,
            "step": int(step),
        }

    def restore_best_if_better(
        self,
        *,
        step: int,
        cur_val_nll: float,
        system: Any,
        optimizer: torch.optim.Optimizer | None = None,
        trigger: str = "end_of_training",
    ) -> dict[str, Any] | None:
        """Restore best snapshot at current width if final/pre-split state is worse than best_val_nll."""
        if (
            self.best_state is None
            or self.best_total_neurons != int(system.total_neurons)
            or float(cur_val_nll) <= self.best_val_nll + 1e-6
        ):
            return None
        drift = float(system.restore_state(self.best_state, optimizer=optimizer))
        self.max_rollback_weight_drift = max(self.max_rollback_weight_drift, drift)
        if drift != 0.0:
            raise RuntimeError(f"BestValGuardrail {trigger} rollback drift non-zero: {drift}")
        system.update_anchors()
        event = {
            "trigger": trigger,
            "step": int(step),
            "rebounded_val_nll": float(cur_val_nll),
            "restored_from_step": int(self.best_step),
            "restored_val_nll": float(self.best_val_nll),
            "weight_drift": float(drift),
        }
        self.rollback_events.append(event)
        return event


def summarize_a_omega_trajectory(trajectory: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Quantify A_omega dynamic control response across training windows (proves non-constant adaptation)."""
    if not trajectory:
        return {
            "num_windows": 0,
            "non_constant_verified": False,
        }
    gaps = [float(r["gen_gap"]) for r in trajectory]
    p_drops = [float(r["mean_p_drop"]) for r in trajectory]
    lambdas = [float(r["mean_lambda_anchor"]) for r in trajectory]
    lr_damps = [float(r["mean_lr_damp"]) for r in trajectory]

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

    p_st = _stats(p_drops)
    lam_st = _stats(lambdas)
    lr_st = _stats(lr_damps)
    non_const = (p_st["range"] > 1e-4) or (lam_st["range"] > 1e-4) or (lr_st["range"] > 1e-4)

    return {
        "num_windows": len(trajectory),
        "p_drop_stats": p_st,
        "lambda_anchor_stats": lam_st,
        "lr_damp_stats": lr_st,
        "spearman_gap_vs_p_drop": spearman_rank_correlation(gaps, p_drops) if len(gaps) >= 3 else 0.0,
        "spearman_gap_vs_lambda_anchor": spearman_rank_correlation(gaps, lambdas) if len(gaps) >= 3 else 0.0,
        "spearman_gap_vs_lr_damp": spearman_rank_correlation(gaps, lr_damps) if len(gaps) >= 3 else 0.0,
        "non_constant_verified": bool(non_const),
    }


__all__ = [
    "ANTI_OVERFIT_FEATURE_DIM",
    "ANTI_OVERFIT_FEATURE_NAMES",
    "AntiOverfitActionOutcome",
    "AntiOverfitControl",
    "AntiOverfitMetaCheckpoint",
    "AntiOverfitNet",
    "AntiOverfitTrainer",
    "BestValGuardrail",
    "LAMBDA_ANCHOR_MAX",
    "LR_DAMP_MAX",
    "LR_DAMP_MIN",
    "LR_DAMP_SPAN",
    "P_DROP_MAX",
    "build_layer_overfit_features",
    "compute_generalization_utility",
    "controls_to_norm",
    "norm_to_controls",
    "summarize_a_omega_trajectory",
]
