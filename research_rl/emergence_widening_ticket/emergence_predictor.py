"""Permutation-equivariant Neural Emergence Predictor E_psi (<64 KB) + meta/online trainer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .expandable_channels import FEATURE_DIM, FEATURE_NAMES


@dataclass(frozen=True)
class MetaSplitCandidate:
    """One real causal widening rollout from a probe checkpoint."""

    selected_indices: tuple[int, ...]   # indices into snapshot.features (0..N-1)
    realized_gain: float                # val_loss(before) - val_loss(after H steps)
    label: str = ""


@dataclass(frozen=True)
class MetaTrajectorySnapshot:
    """One probe checkpoint with N active neurons and K real causal widening outcomes."""

    features: torch.Tensor                  # shape (N, 11), CPU float32
    neuron_ids: tuple[tuple[int, int], ...]
    grad_norms: torch.Tensor                # shape (N,), CPU float32
    grad_conflicts: torch.Tensor            # shape (N,), CPU float32
    candidates: tuple[MetaSplitCandidate, ...]
    step: int = 0
    probe_seed: int = 0


def grad_conflict_heuristic_scores(
    grad_norms: torch.Tensor,
    grad_conflicts: torch.Tensor,
) -> torch.Tensor:
    """Classic hand-crafted baseline: score = ||g||_2 * (1 - cos(g_1, g_2))."""
    return grad_norms.float() * grad_conflicts.float()


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact tie-aware Spearman rank correlation coefficient in [-1, 1]."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _average_ranks([float(v) for v in xs])
    ry = _average_ranks([float(v) for v in ys])
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    denom = math.sqrt(vx * vy)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


class _SetSelfAttention(nn.Module):
    """Multi-head set self-attention with ZERO positional encoding (strictly permutation-equivariant)."""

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
        # x: (B, N, D)
        bsz, n_items, dim = x.shape
        q = self.q_proj(x).view(bsz, n_items, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, n_items, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, n_items, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, n_items, dim)
        return self.o_proj(out)


class EmergencePredictorNet(nn.Module):
    """Permutation-equivariant neural emergence predictor E_psi (<64 KB).

    Architecture:
        LayerNorm(11) -> Linear(11, 32) -> SiLU
        -> Multi-Head Set Self-Attention(32, 4 heads, zero positional encoding) + residual
        -> Residual FFN(32 -> 64 -> 32)
        -> LayerNorm(32) -> Linear(32, 1)
    """

    def __init__(
        self,
        *,
        input_dim: int = FEATURE_DIM,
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
        self.attn = _SetSelfAttention(hidden_dim=hidden_dim, num_heads=num_heads)

        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_mult),
            nn.SiLU(),
            nn.Linear(hidden_dim * ffn_mult, hidden_dim),
        )

        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

        # Register running feature standardization buffers (per-feature across neurons is permutation-invariant)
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
        """Fit per-feature mean/std on meta-training snapshots (permutation-invariant)."""
        if not feature_matrices:
            return
        stacked = torch.cat([m.detach().float().reshape(-1, self.input_dim) for m in feature_matrices], dim=0)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False).clamp(min=1e-4)
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict per-neuron emergence gain scores.

        Args:
            features: (N, 11) or (B, N, 11)
        Returns:
            scores: (N,) or (B, N)
        """
        squeeze = features.ndim == 2
        x = features.unsqueeze(0) if squeeze else features
        x = x.float()
        x = (x - self.feat_mean) / self.feat_std
        h = F.silu(self.in_proj(self.in_norm(x)))
        h = h + self.attn(self.attn_norm(h))
        h = h + self.ffn(self.ffn_norm(h))
        out = self.head(self.out_norm(h)).squeeze(-1)
        return out.squeeze(0) if squeeze else out


def _snapshot_loss(
    predictor: EmergencePredictorNet,
    snapshot: MetaTrajectorySnapshot,
    *,
    margin: float = 0.25,
    reg_weight: float = 0.5,
) -> torch.Tensor:
    """Pairwise margin ranking loss + Smooth-L1 regression loss on a probe snapshot."""
    neuron_scores = predictor(snapshot.features)
    preds = torch.stack(
        [neuron_scores[list(cand.selected_indices)].mean() for cand in snapshot.candidates]
    )
    gains = torch.tensor(
        [float(cand.realized_gain) for cand in snapshot.candidates],
        dtype=torch.float32,
        device=preds.device,
    )
    g_mean = gains.mean()
    g_std = gains.std(unbiased=False)
    if float(g_std.item()) > 1e-6:
        y_norm = (gains - g_mean) / g_std
    else:
        y_norm = gains - g_mean

    reg_loss = F.smooth_l1_loss(preds, y_norm)

    # Pairwise margin ranking loss across all ordered pairs with meaningful gain separation
    diff_y = y_norm.unsqueeze(1) - y_norm.unsqueeze(0)  # (K, K)
    diff_p = preds.unsqueeze(1) - preds.unsqueeze(0)    # (K, K)
    pair_mask = diff_y > 0.05
    if bool(pair_mask.any().item()):
        adaptive_margin = torch.clamp(margin + 0.35 * diff_y[pair_mask], max=1.2)
        rank_loss = F.relu(adaptive_margin - diff_p[pair_mask]).mean()
    else:
        rank_loss = torch.zeros((), dtype=torch.float32, device=preds.device)

    return rank_loss + reg_weight * reg_loss


class OnlinePredictorTrainer:
    """Offline meta-trainer + lightweight online self-updater for EmergencePredictorNet E_psi."""

    def __init__(
        self,
        predictor: EmergencePredictorNet,
        *,
        pretrain_lr: float = 3e-3,
        online_lr: float = 1e-3,
        weight_decay: float = 2e-2,
    ) -> None:
        self.predictor = predictor
        self.pretrain_lr = float(pretrain_lr)
        self.online_lr = float(online_lr)
        self.weight_decay = float(weight_decay)
        self._meta_replay: list[MetaTrajectorySnapshot] = []
        self._online_records: list[tuple[torch.Tensor, tuple[int, ...], float]] = []
        self._online_opt: torch.optim.AdamW | None = None

    def pretrain(
        self,
        train_snapshots: Sequence[MetaTrajectorySnapshot],
        *,
        epochs: int = 80,
        seed: int = 0,
    ) -> dict[str, object]:
        """Pretrain E_psi from scratch on real meta-trajectory causal widening snapshots."""
        if not train_snapshots:
            raise ValueError("train_snapshots must be non-empty")
        torch.manual_seed(int(seed))
        self.predictor.train()
        self.predictor.fit_feature_stats([s.features for s in train_snapshots])
        self._meta_replay = list(train_snapshots)

        opt = torch.optim.AdamW(
            self.predictor.parameters(),
            lr=self.pretrain_lr,
            weight_decay=self.weight_decay,
        )
        loss_history: list[float] = []
        for _ in range(int(epochs)):
            opt.zero_grad(set_to_none=True)
            losses = [_snapshot_loss(self.predictor, snap) for snap in train_snapshots]
            total = torch.stack(losses).mean()
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.predictor.parameters(), 2.0)
            opt.step()
            loss_history.append(float(total.item()))

        self.predictor.eval()
        self._online_opt = torch.optim.AdamW(
            self.predictor.parameters(),
            lr=self.online_lr,
            weight_decay=self.weight_decay,
        )
        return {
            "epochs": int(epochs),
            "num_train_snapshots": len(train_snapshots),
            "num_train_candidates": sum(len(s.candidates) for s in train_snapshots),
            "initial_loss": loss_history[0],
            "final_loss": loss_history[-1],
        }

    @torch.no_grad()
    def evaluate_rank_correlation(
        self,
        eval_snapshots: Sequence[MetaTrajectorySnapshot],
        *,
        random_seed: int = 1234,
    ) -> dict[str, object]:
        """Evaluate E_psi Spearman rank correlation vs grad-conflict heuristic and random on held-out meta probes."""
        self.predictor.eval()
        e_psi_rhos: list[float] = []
        heur_rhos: list[float] = []
        rand_rhos: list[float] = []

        all_real: list[float] = []
        all_e_psi: list[float] = []
        all_heur: list[float] = []
        all_rand: list[float] = []

        gen = torch.Generator(device="cpu").manual_seed(int(random_seed))

        for snap in eval_snapshots:
            e_scores = self.predictor(snap.features)
            h_scores = grad_conflict_heuristic_scores(snap.grad_norms, snap.grad_conflicts)
            r_scores = torch.rand(snap.features.shape[0], generator=gen, dtype=torch.float32)

            real_y = [float(c.realized_gain) for c in snap.candidates]
            pred_e = [float(e_scores[list(c.selected_indices)].mean().item()) for c in snap.candidates]
            pred_h = [float(h_scores[list(c.selected_indices)].mean().item()) for c in snap.candidates]
            pred_r = [float(r_scores[list(c.selected_indices)].mean().item()) for c in snap.candidates]

            e_psi_rhos.append(spearman_rank_correlation(real_y, pred_e))
            heur_rhos.append(spearman_rank_correlation(real_y, pred_h))
            rand_rhos.append(spearman_rank_correlation(real_y, pred_r))

            # Z-normalize within each snapshot before pooling so different steps are comparable
            mean_y = sum(real_y) / max(len(real_y), 1)
            std_y = math.sqrt(sum((v - mean_y) ** 2 for v in real_y) / max(len(real_y), 1))
            if std_y > 1e-8:
                all_real.extend((v - mean_y) / std_y for v in real_y)
            else:
                all_real.extend(0.0 for _ in real_y)

            for dst, vec in ((all_e_psi, pred_e), (all_heur, pred_h), (all_rand, pred_r)):
                mv = sum(vec) / max(len(vec), 1)
                sv = math.sqrt(sum((v - mv) ** 2 for v in vec) / max(len(vec), 1))
                dst.extend(((v - mv) / sv) if sv > 1e-8 else 0.0 for v in vec)

        def _avg(xs: list[float]) -> float:
            return float(sum(xs) / len(xs)) if xs else 0.0

        return {
            "num_eval_snapshots": len(eval_snapshots),
            "num_eval_candidates": sum(len(s.candidates) for s in eval_snapshots),
            "e_psi_spearman_mean": _avg(e_psi_rhos),
            "e_psi_spearman_pooled": spearman_rank_correlation(all_real, all_e_psi),
            "grad_conflict_heuristic_spearman_mean": _avg(heur_rhos),
            "grad_conflict_heuristic_spearman_pooled": spearman_rank_correlation(all_real, all_heur),
            "random_spearman_mean": _avg(rand_rhos),
            "random_spearman_pooled": spearman_rank_correlation(all_real, all_rand),
            "per_snapshot_e_psi_spearman": e_psi_rhos,
            "per_snapshot_heuristic_spearman": heur_rhos,
        }

    def clone_for_eval_run(self) -> tuple[EmergencePredictorNet, "OnlinePredictorTrainer"]:
        """Return an independent deep copy of pretrained E_psi + trainer for an isolated eval seed."""
        cloned = EmergencePredictorNet(
            input_dim=self.predictor.input_dim,
            hidden_dim=self.predictor.hidden_dim,
            num_heads=self.predictor.num_heads,
        )
        cloned.load_state_dict({k: v.detach().clone() for k, v in self.predictor.state_dict().items()})
        cloned.eval()
        trainer = OnlinePredictorTrainer(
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

    def online_self_update(
        self,
        features: torch.Tensor,
        selected_indices: Sequence[int],
        realized_val_gain: float,
        *,
        steps: int = 2,
    ) -> dict[str, float]:
        """Run lightweight online self-update using observed eval_val window gain (zero heldout_test leakage)."""
        self._online_records.append(
            (features.detach().float().cpu().clone(), tuple(int(i) for i in selected_indices), float(realized_val_gain))
        )
        if self._online_opt is None:
            self._online_opt = torch.optim.AdamW(
                self.predictor.parameters(),
                lr=self.online_lr,
                weight_decay=self.weight_decay,
            )

        self.predictor.train()
        last_loss = 0.0
        for _ in range(int(steps)):
            self._online_opt.zero_grad(set_to_none=True)
            preds = torch.stack(
                [self.predictor(feat)[list(idxs)].mean() for feat, idxs, _ in self._online_records]
            )
            gains = torch.tensor(
                [g for _, _, g in self._online_records],
                dtype=torch.float32,
                device=preds.device,
            )
            if gains.numel() >= 2 and float(gains.std(unbiased=False).item()) > 1e-6:
                y_norm = (gains - gains.mean()) / gains.std(unbiased=False)
                online_loss = F.smooth_l1_loss(preds, y_norm)
                diff_y = y_norm.unsqueeze(1) - y_norm.unsqueeze(0)
                diff_p = preds.unsqueeze(1) - preds.unsqueeze(0)
                mask = diff_y > 0.05
                if bool(mask.any().item()):
                    online_loss = online_loss + 0.5 * F.relu(0.25 - diff_p[mask]).mean()
            else:
                # Single window so far: gentle directional regression toward clamped realized gain
                target = torch.clamp(gains * 2.0, min=-2.0, max=2.0)
                online_loss = F.smooth_l1_loss(preds, target)

            if self._meta_replay:
                replay_loss = torch.stack([_snapshot_loss(self.predictor, s) for s in self._meta_replay]).mean()
                total_loss = 0.5 * online_loss + 0.5 * replay_loss
            else:
                total_loss = online_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.predictor.parameters(), 2.0)
            self._online_opt.step()
            last_loss = float(total_loss.item())

        self.predictor.eval()
        return {
            "online_buffer_size": float(len(self._online_records)),
            "online_update_steps": float(steps),
            "last_online_loss": last_loss,
        }


__all__ = [
    "EmergencePredictorNet",
    "FEATURE_DIM",
    "FEATURE_NAMES",
    "MetaSplitCandidate",
    "MetaTrajectorySnapshot",
    "OnlinePredictorTrainer",
    "grad_conflict_heuristic_scores",
    "spearman_rank_correlation",
]
