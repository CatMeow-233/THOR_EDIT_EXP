"""2x-widening function-preserving expandable ticket channels with native per-layer anti-overfitting hooks.

Supports:
  - Top-L (L=8) frozen Qwen3.5-0.8B MLP down_proj residual channels (r_init=2, r_static_wide=12, r_max=24, R_final=96 = 442,368 params)
  - Exact zero-shock antisymmetric conflict-axis splitting (single-round & multi-round for 16->36->56->76->96)
  - Per-layer dynamic channel dropout p_drop_l in [0, 0.40] (inverted scaling in train mode, off in eval mode)
  - Per-layer L2-SP anchor weights W_anchor_l with sum_l lambda_anchor_l * ||W_l - W_anchor_l||^2
  - Per-layer optimizer param_groups supporting real-time lr_damp_l updates & safe rank expansion migration
  - Zero-overhead per-layer activation effective-rank & gradient-to-weight telemetry for AntiOverfitNet A_omega
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

FEATURE_NAMES: tuple[str, ...] = (
    "act_abs_mean",
    "act_std",
    "act_spikiness",
    "grad_conflict",
    "log_grad_norm",
    "grad_snr",
    "weight_velocity",
    "causal_taylor_ablation",
    "log_weight_energy",
    "norm_layer_depth",
    "layer_crowding_ratio",
)
FEATURE_DIM: int = len(FEATURE_NAMES)


@dataclass(frozen=True)
class NeuronStatsBatch:
    """Extracted 11-dim black-box features and conflict directions for all active ticket neurons."""

    features: torch.Tensor                              # shape (N_active, 11), CPU float32
    neuron_ids: tuple[tuple[int, int], ...]             # (layer_idx, neuron_idx)
    conflict_dirs: dict[tuple[int, int], torch.Tensor]  # (layer_idx, neuron_idx) -> CPU float32 (d_in,)
    grad_norms: torch.Tensor                            # shape (N_active,), CPU float32
    grad_conflicts: torch.Tensor                        # shape (N_active,), CPU float32
    layer_ranks: tuple[int, ...]


@dataclass(frozen=True)
class SplitEventReport:
    """Audit record for a single widening event (including multi-round splits like 16 -> 36)."""

    step: int
    selected_neurons: tuple[tuple[int, int], ...]
    ranks_before: tuple[int, ...]
    ranks_after: tuple[int, ...]
    max_logit_shock: float | None
    rounds_executed: int = 1


class ExpandableTicketLayerV2(nn.Module):
    """Wraps a frozen nn.Linear down_proj with growable channels + dynamic dropout + L2-SP anchor.

    Forward:
        z = x @ a^T
        if self.training and self.p_drop > 0:
            z = dropout(z, p=self.p_drop)   # exact 1/(1-p_drop) inverted scaling
        y = dense(x) + alpha * (z @ b^T)
    """

    def __init__(
        self,
        dense: nn.Linear,
        *,
        r_init: int,
        r_max: int,
        alpha: float = 1.0,
        p_drop: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(dense, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(dense)}")
        if r_init < 1 or r_init > r_max:
            raise ValueError(f"Invalid r_init={r_init}, r_max={r_max}")
        self.dense = dense
        self.in_features = int(dense.in_features)
        self.out_features = int(dense.out_features)
        self.r_max = int(r_max)
        self.alpha = float(alpha)
        self.p_drop = float(p_drop)
        self.enabled = True
        self.capture_activations = False
        self.capture_eval_z = False
        self._last_z: torch.Tensor | None = None
        self._eval_z_chunks: list[torch.Tensor] = []
        self._last_grad_norm: float = 0.0

        device = dense.weight.device
        a_init = torch.empty(r_init, self.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=generator)
        b_init = torch.zeros(self.out_features, r_init, dtype=torch.float32)

        self.a = nn.Parameter(a_init.to(device=device))
        self.b = nn.Parameter(b_init.to(device=device))

        # Window-start weight snapshot for E_psi weight velocity feature
        self._prev_a: torch.Tensor = self.a.detach().to("cpu", copy=True)
        self._prev_b: torch.Tensor = self.b.detach().to("cpu", copy=True)

        # On-device L2-SP anchor weights (non-trainable)
        self._anchor_a: torch.Tensor = self.a.detach().clone()
        self._anchor_b: torch.Tensor = self.b.detach().clone()

        # Default to eval mode until explicitly switched into train mode during training steps
        self.eval()

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def num_trainable_params(self) -> int:
        return int(self.a.numel() + self.b.numel())

    def set_p_drop(self, p_drop: float) -> None:
        self.p_drop = float(max(0.0, min(0.95, p_drop)))

    def mark_window_start(self) -> None:
        """Record current weights as the reference point for weight evolution velocity."""
        self._prev_a = self.a.detach().to("cpu", copy=True)
        self._prev_b = self.b.detach().to("cpu", copy=True)

    @torch.no_grad()
    def update_anchor(self) -> None:
        """Set L2-SP anchor W_anchor_l to the current weights (e.g., at best-val or post-split)."""
        self._anchor_a = self.a.detach().clone()
        self._anchor_b = self.b.detach().clone()

    def l2_sp_penalty(self) -> torch.Tensor:
        """Exact squared Frobenius drift ||W_l - W_anchor_l||_F^2 (differentiable wrt self.a, self.b)."""
        return (self.a - self._anchor_a).pow(2).sum() + (self.b - self._anchor_b).pow(2).sum()

    @torch.no_grad()
    def anchor_drift_metric(self) -> float:
        """Normalized anchor drift ||W_l - W_anchor_l||_F / (sqrt(r_l) + eps) for A_omega."""
        sq = float(self.l2_sp_penalty().item())
        return math.sqrt(max(sq, 0.0)) / (math.sqrt(float(self.rank)) + 1e-6)

    @torch.no_grad()
    def weight_frobenius_norm(self) -> float:
        sq = float(self.a.detach().pow(2).sum().item() + self.b.detach().pow(2).sum().item())
        return math.sqrt(max(sq, 0.0))

    @torch.no_grad()
    def record_grad_norm(self) -> float:
        sq = 0.0
        if self.a.grad is not None:
            sq += float(self.a.grad.detach().float().pow(2).sum().item())
        if self.b.grad is not None:
            sq += float(self.b.grad.detach().float().pow(2).sum().item())
        self._last_grad_norm = math.sqrt(max(sq, 0.0))
        return self._last_grad_norm

    @property
    def last_grad_norm(self) -> float:
        return self._last_grad_norm

    def clear_captured(self) -> None:
        self._last_z = None

    def clear_eval_z(self) -> None:
        self._eval_z_chunks.clear()

    @torch.no_grad()
    def activation_rank_collapse(self) -> float:
        """Compute 1 - (effective_rank / r_l) in [0, 1] from captured eval activations (higher = rank collapse)."""
        if not self._eval_z_chunks:
            return 0.0
        z = torch.cat(self._eval_z_chunks, dim=0)  # (N_tok, r_l) CPU float32
        if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2:
            return 0.0
        if z.shape[0] > 256:
            step = max(1, z.shape[0] // 256)
            z = z[::step][:256]
        z_centered = z - z.mean(dim=0, keepdim=True)
        energy = float(z_centered.pow(2).sum().item())
        if energy <= 1e-12:
            return 0.0
        svals = torch.linalg.svdvals(z_centered)
        p = svals.pow(2)
        p_sum = float(p.sum().item())
        if p_sum <= 1e-12:
            return 0.0
        p = (p / p_sum).clamp(min=1e-12)
        entropy = float(-(p * p.log()).sum().item())
        eff_rank = math.exp(entropy)
        ratio = max(0.0, min(1.0, eff_rank / float(z.shape[1])))
        return float(1.0 - ratio)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        original = self.dense(values)
        if not self.enabled:
            return original
        z = F.linear(values.float(), self.a)
        if self.capture_eval_z and not self.training:
            # Subsample lightly along sequence dim to keep CPU overhead negligible
            z_det = z.detach().float().reshape(-1, self.rank)
            if z_det.shape[0] > 64:
                stride = max(1, z_det.shape[0] // 64)
                z_det = z_det[::stride][:64]
            self._eval_z_chunks.append(z_det.cpu())
        if self.training and self.p_drop > 0.0:
            z = F.dropout(z, p=self.p_drop, training=True)
        if self.capture_activations:
            if z.requires_grad:
                z.retain_grad()
            self._last_z = z
        residual = F.linear(z, self.b) * self.alpha
        return (original.float() + residual).to(original.dtype)

    @torch.no_grad()
    def split_neurons(
        self,
        neuron_indices: Sequence[int],
        *,
        conflict_dirs: dict[int, torch.Tensor] | None = None,
        epsilon_scale: float = 0.05,
        optimizer: torch.optim.Optimizer | None = None,
        fallback_seed: int = 0,
    ) -> list[tuple[int, int]]:
        """Execute zero-shock antisymmetric conflict-axis splitting for selected neurons in this layer."""
        unique_indices = list(dict.fromkeys(int(i) for i in neuron_indices))
        if not unique_indices:
            return []
        r_old = self.rank
        k = len(unique_indices)
        if r_old + k > self.r_max:
            raise ValueError(
                f"Split exceeds r_max={self.r_max}: current rank={r_old}, requested +{k}"
            )
        for j in unique_indices:
            if not (0 <= j < r_old):
                raise IndexError(f"Neuron index {j} out of range for rank {r_old}")

        device = self.a.device
        old_a_param = self.a
        old_b_param = self.b

        new_a = torch.empty(r_old + k, self.in_features, dtype=torch.float32, device=device)
        new_b = torch.empty(self.out_features, r_old + k, dtype=torch.float32, device=device)
        new_a[:r_old].copy_(old_a_param.data)
        new_b[:, :r_old].copy_(old_b_param.data)

        new_prev_a = torch.empty(r_old + k, self.in_features, dtype=torch.float32)
        new_prev_b = torch.empty(self.out_features, r_old + k, dtype=torch.float32)
        new_prev_a[:r_old].copy_(self._prev_a)
        new_prev_b[:, :r_old].copy_(self._prev_b)

        new_anc_a = torch.empty(r_old + k, self.in_features, dtype=torch.float32, device=device)
        new_anc_b = torch.empty(self.out_features, r_old + k, dtype=torch.float32, device=device)
        new_anc_a[:r_old].copy_(self._anchor_a)
        new_anc_b[:, :r_old].copy_(self._anchor_b)

        pairs: list[tuple[int, int]] = []
        gen = torch.Generator(device="cpu").manual_seed(int(fallback_seed))

        for offset, j in enumerate(unique_indices):
            dst = r_old + offset
            a_j = old_a_param.data[j].detach().float()
            b_j = old_b_param.data[:, j].detach().float()
            a_norm = float(a_j.norm(p=2).item())

            u: torch.Tensor | None = None
            if conflict_dirs is not None and j in conflict_dirs:
                cand = conflict_dirs[j].detach().to(device=device, dtype=torch.float32)
                if float(cand.norm(p=2).item()) > 1e-12:
                    if a_norm > 1e-12:
                        a_hat = a_j / a_norm
                        cand = cand - torch.dot(cand, a_hat) * a_hat
                    cand_norm = float(cand.norm(p=2).item())
                    if cand_norm > 1e-10:
                        u = cand / cand_norm

            if u is None:
                rand_u = torch.randn(self.in_features, generator=gen, dtype=torch.float32).to(device=device)
                if a_norm > 1e-12:
                    a_hat = a_j / a_norm
                    rand_u = rand_u - torch.dot(rand_u, a_hat) * a_hat
                rn = float(rand_u.norm(p=2).item())
                if rn <= 1e-12:
                    rand_u = torch.zeros(self.in_features, dtype=torch.float32, device=device)
                    rand_u[j % self.in_features] = 1.0
                else:
                    rand_u = rand_u / rn
                u = rand_u

            eps = float(epsilon_scale) * max(a_norm, 1e-3)
            delta = eps * u
            a_1 = a_j + delta
            # Compensated float32 twin: exact sum 2*a_j -> exact zero-shock!
            a_2 = (2.0 * a_j) - a_1
            new_a[j].copy_(a_1)
            new_a[dst].copy_(a_2)
            half_b = 0.5 * b_j
            new_b[:, j].copy_(half_b)
            new_b[:, dst].copy_(half_b)

            delta_cpu = delta.detach().cpu()
            prev_a_j = self._prev_a[j]
            prev_b_j = self._prev_b[:, j]
            new_prev_a[j].copy_(prev_a_j + delta_cpu)
            new_prev_a[dst].copy_(prev_a_j - delta_cpu)
            new_prev_b[:, j].copy_(0.5 * prev_b_j)
            new_prev_b[:, dst].copy_(0.5 * prev_b_j)

            anc_a_j = self._anchor_a[j]
            anc_b_j = self._anchor_b[:, j]
            anc_a_1 = anc_a_j + delta
            anc_a_2 = (2.0 * anc_a_j) - anc_a_1
            new_anc_a[j].copy_(anc_a_1)
            new_anc_a[dst].copy_(anc_a_2)
            new_anc_b[:, j].copy_(0.5 * anc_b_j)
            new_anc_b[:, dst].copy_(0.5 * anc_b_j)

            pairs.append((j, dst))

        self.a = nn.Parameter(new_a)
        self.b = nn.Parameter(new_b)
        self._prev_a = new_prev_a
        self._prev_b = new_prev_b
        self._anchor_a = new_anc_a
        self._anchor_b = new_anc_b

        if optimizer is not None:
            _migrate_optimizer_param(
                optimizer,
                old_param=old_a_param,
                new_param=self.a,
                pairs=pairs,
                dim=0,
                b_half_momentum=False,
            )
            _migrate_optimizer_param(
                optimizer,
                old_param=old_b_param,
                new_param=self.b,
                pairs=pairs,
                dim=1,
                b_half_momentum=True,
            )

        return pairs

    def snapshot(self) -> dict[str, Any]:
        return {
            "a": self.a.detach().to("cpu", copy=True),
            "b": self.b.detach().to("cpu", copy=True),
            "prev_a": self._prev_a.detach().to("cpu", copy=True),
            "prev_b": self._prev_b.detach().to("cpu", copy=True),
            "anchor_a": self._anchor_a.detach().to("cpu", copy=True),
            "anchor_b": self._anchor_b.detach().to("cpu", copy=True),
            "p_drop": float(self.p_drop),
        }

    @torch.no_grad()
    def restore(self, snap: dict[str, Any], *, optimizer: torch.optim.Optimizer | None = None) -> float:
        """Restore exact float32 weights with verified 0.0 drift and optional in-place optimizer binding."""
        device = self.dense.weight.device
        old_a = self.a
        old_b = self.b
        src_a = snap["a"]
        src_b = snap["b"]
        if old_a.shape == src_a.shape and old_b.shape == src_b.shape:
            old_a.data.copy_(src_a.to(device=device, dtype=torch.float32))
            old_b.data.copy_(src_b.to(device=device, dtype=torch.float32))
        else:
            self.a = nn.Parameter(src_a.to(device=device, dtype=torch.float32, copy=True))
            self.b = nn.Parameter(src_b.to(device=device, dtype=torch.float32, copy=True))
            if optimizer is not None:
                _replace_optimizer_param_exact(optimizer, old_a, self.a)
                _replace_optimizer_param_exact(optimizer, old_b, self.b)

        self._prev_a = snap["prev_a"].detach().to("cpu", copy=True)
        self._prev_b = snap["prev_b"].detach().to("cpu", copy=True)
        self._anchor_a = snap["anchor_a"].to(device=device, dtype=torch.float32, copy=True)
        self._anchor_b = snap["anchor_b"].to(device=device, dtype=torch.float32, copy=True)
        self.p_drop = float(snap.get("p_drop", self.p_drop))
        self._last_z = None
        self.clear_eval_z()

        drift_a = float((self.a.detach().cpu() - src_a).abs().max().item())
        drift_b = float((self.b.detach().cpu() - src_b).abs().max().item())
        return max(drift_a, drift_b)


@torch.no_grad()
def _replace_optimizer_param_exact(
    optimizer: torch.optim.Optimizer,
    old_param: nn.Parameter,
    new_param: nn.Parameter,
) -> None:
    for group in optimizer.param_groups:
        params = group["params"]
        for idx, p in enumerate(params):
            if p is old_param:
                params[idx] = new_param
                break
    optimizer.state.pop(old_param, None)


@torch.no_grad()
def _migrate_optimizer_param(
    optimizer: torch.optim.Optimizer,
    *,
    old_param: nn.Parameter,
    new_param: nn.Parameter,
    pairs: Sequence[tuple[int, int]],
    dim: int,
    b_half_momentum: bool,
) -> None:
    """Cleanly replace old_param with new_param in AdamW/Adam per-layer param_groups & state."""
    for group in optimizer.param_groups:
        params = group["params"]
        for idx, p in enumerate(params):
            if p is old_param:
                params[idx] = new_param
                break

    old_state = optimizer.state.pop(old_param, None)
    if not old_state:
        return

    new_state: dict[str, Any] = {}
    r_old = int(old_param.shape[dim])
    for key, val in old_state.items():
        if not isinstance(val, torch.Tensor) or val.ndim != new_param.ndim:
            new_state[key] = val.clone() if isinstance(val, torch.Tensor) else val
            continue
        expanded = torch.zeros_like(new_param.data, dtype=val.dtype, device=val.device)
        if dim == 0:
            expanded[:r_old].copy_(val)
            for src, dst in pairs:
                expanded[dst].copy_(val[src])
        elif dim == 1:
            expanded[:, :r_old].copy_(val)
            scale = 0.5 if (b_half_momentum and key == "exp_avg") else 1.0
            for src, dst in pairs:
                v_src = val[:, src] * scale
                expanded[:, src].copy_(v_src)
                expanded[:, dst].copy_(v_src)
        else:
            raise ValueError(f"Unsupported expand dim={dim}")
        new_state[key] = expanded

    optimizer.state[new_param] = new_state


class ExpandableTicketSystemV2:
    """Manages 2x-widening expandable channels across top-L MLP down_proj blocks with A_omega controls."""

    def __init__(
        self,
        model: nn.Module,
        *,
        num_layers: int = 8,
        r_init: int = 2,
        r_max: int = 24,
        alpha: float = 1.0,
        p_drop: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.num_layers = int(num_layers)
        self.r_init = int(r_init)
        self.r_max = int(r_max)
        self.alpha = float(alpha)

        total_blocks = int(model.config.num_hidden_layers)
        if not (1 <= self.num_layers <= total_blocks):
            raise ValueError(f"num_layers={self.num_layers} out of range for model with {total_blocks} blocks")
        self.block_indices: tuple[int, ...] = tuple(range(total_blocks - self.num_layers, total_blocks))

        self._parents: list[nn.Module] = []
        self._original_denses: list[nn.Linear] = []
        self.layers: list[ExpandableTicketLayerV2] = []
        self._attached = False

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
                ExpandableTicketLayerV2(
                    dense,
                    r_init=self.r_init,
                    r_max=self.r_max,
                    alpha=self.alpha,
                    p_drop=p_drop,
                    generator=gen,
                )
            )

    def attach(self) -> None:
        if self._attached:
            return
        for parent, layer in zip(self._parents, self.layers, strict=True):
            setattr(parent, "down_proj", layer)
        self._attached = True

    def detach(self) -> None:
        if not self._attached:
            return
        for parent, dense, layer in zip(self._parents, self._original_denses, self.layers, strict=True):
            layer.clear_captured()
            layer.clear_eval_z()
            layer.capture_activations = False
            layer.capture_eval_z = False
            layer.eval()
            setattr(parent, "down_proj", dense)
        self._attached = False

    @contextmanager
    def attached(self):
        self.attach()
        try:
            yield self
        finally:
            self.detach()

    @contextmanager
    def train_mode(self):
        """Enable channel dropout on ticket layers while leaving the frozen backbone untouched."""
        prev = [layer.training for layer in self.layers]
        for layer in self.layers:
            layer.train()
        try:
            yield self
        finally:
            for layer, was_train in zip(self.layers, prev, strict=True):
                layer.train(was_train)

    @contextmanager
    def eval_mode(self, *, capture_eval_z: bool = False):
        """Disable channel dropout on ticket layers (exact inference / zero-shock verification)."""
        prev_train = [layer.training for layer in self.layers]
        prev_cap = [layer.capture_eval_z for layer in self.layers]
        for layer in self.layers:
            layer.eval()
            if capture_eval_z:
                layer.clear_eval_z()
                layer.capture_eval_z = True
        try:
            yield self
        finally:
            for layer, wt, wc in zip(self.layers, prev_train, prev_cap, strict=True):
                layer.train(wt)
                layer.capture_eval_z = wc

    @contextmanager
    def tickets_enabled(self, enabled: bool):
        prev = [layer.enabled for layer in self.layers]
        for layer in self.layers:
            layer.enabled = enabled
        try:
            yield self
        finally:
            for layer, val in zip(self.layers, prev, strict=True):
                layer.enabled = val

    def parameters(self) -> list[nn.Parameter]:
        out: list[nn.Parameter] = []
        for layer in self.layers:
            out.append(layer.a)
            out.append(layer.b)
        return out

    def build_per_layer_optimizer(
        self,
        *,
        lr: float,
        weight_decay: float,
    ) -> torch.optim.AdamW:
        """Create AdamW with exactly L=8 per-layer param_groups so lr_damp_l can be written in real time."""
        groups = [
            {
                "params": [layer.a, layer.b],
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "layer_idx": l_idx,
            }
            for l_idx, layer in enumerate(self.layers)
        ]
        return torch.optim.AdamW(groups)

    def apply_layer_controls(
        self,
        *,
        p_drops: Sequence[float] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        base_lr: float | None = None,
        lr_damps: Sequence[float] | None = None,
    ) -> None:
        """Apply per-layer p_drop_l and/or per-layer lr_damp_l directly to layers & optimizer groups."""
        if p_drops is not None:
            if len(p_drops) != len(self.layers):
                raise ValueError(f"Expected {len(self.layers)} p_drops, got {len(p_drops)}")
            for layer, p in zip(self.layers, p_drops, strict=True):
                layer.set_p_drop(float(p))
        if optimizer is not None and base_lr is not None:
            if lr_damps is None:
                for pg in optimizer.param_groups:
                    pg["lr"] = float(base_lr)
            else:
                if len(lr_damps) != len(optimizer.param_groups):
                    raise ValueError(
                        f"Expected {len(optimizer.param_groups)} lr_damps, got {len(lr_damps)}"
                    )
                for pg, damp in zip(optimizer.param_groups, lr_damps, strict=True):
                    pg["lr"] = float(base_lr) * float(damp)

    def l2_sp_loss(self, lambda_anchors: Sequence[float]) -> torch.Tensor:
        """Compute exact per-layer L2-SP anchor regularization: sum_l lambda_anchor_l * ||W_l - W_anchor_l||^2."""
        if len(lambda_anchors) != len(self.layers):
            raise ValueError(f"Expected {len(self.layers)} lambda_anchors, got {len(lambda_anchors)}")
        total: torch.Tensor | None = None
        for lam, layer in zip(lambda_anchors, self.layers, strict=True):
            lam_f = float(lam)
            if lam_f <= 0.0:
                continue
            term = lam_f * layer.l2_sp_penalty()
            total = term if total is None else (total + term)
        if total is None:
            return torch.zeros((), dtype=torch.float32, device=self.layers[0].a.device)
        return total

    def update_anchors(self) -> None:
        for layer in self.layers:
            layer.update_anchor()

    def record_layer_grad_norms(self) -> list[float]:
        return [layer.record_grad_norm() for layer in self.layers]

    def collect_layer_telemetry(self) -> dict[str, list[float]]:
        """Return per-layer anchor drift, activation rank collapse, log(grad/weight), width ratio, norm depth."""
        L = len(self.layers)
        anchor_drifts: list[float] = []
        rank_collapses: list[float] = []
        log_grad_weight: list[float] = []
        width_ratios: list[float] = []
        norm_depths: list[float] = []
        for l_idx, layer in enumerate(self.layers):
            anchor_drifts.append(layer.anchor_drift_metric())
            rank_collapses.append(layer.activation_rank_collapse())
            gn = layer.last_grad_norm
            wn = layer.weight_frobenius_norm()
            log_grad_weight.append(math.log((gn / (wn + 1e-6)) + 1e-8))
            width_ratios.append(float(layer.rank) / float(self.r_max))
            norm_depths.append(float(l_idx) / float(max(L - 1, 1)))
        return {
            "anchor_drift": anchor_drifts,
            "act_rank_collapse": rank_collapses,
            "log_grad_weight_ratio": log_grad_weight,
            "layer_width_ratio": width_ratios,
            "norm_layer_depth": norm_depths,
        }

    @property
    def layer_ranks(self) -> tuple[int, ...]:
        return tuple(layer.rank for layer in self.layers)

    @property
    def total_neurons(self) -> int:
        return sum(layer.rank for layer in self.layers)

    @property
    def total_trainable_params(self) -> int:
        return sum(layer.num_trainable_params for layer in self.layers)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def mark_window_start(self) -> None:
        for layer in self.layers:
            layer.mark_window_start()

    def snapshot_state(self) -> list[dict[str, Any]]:
        return [layer.snapshot() for layer in self.layers]

    def restore_state(
        self,
        state: Sequence[dict[str, Any]],
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> float:
        """Restore exact float32 snapshot across all layers and return max_abs weight drift (must be 0.0)."""
        if len(state) != len(self.layers):
            raise ValueError("Snapshot layer count mismatch")
        max_drift = 0.0
        for layer, snap in zip(self.layers, state, strict=True):
            drift = layer.restore(snap, optimizer=optimizer)
            max_drift = max(max_drift, drift)
        return max_drift

    def extract_neuron_features(
        self,
        loss_fn: Callable[[Any], torch.Tensor],
        batch_1: Any,
        batch_2: Any,
    ) -> NeuronStatsBatch:
        """Compute exact 11-dim black-box features & conflict directions from two disjoint mini-batches (dropout OFF)."""
        if not self._attached:
            raise RuntimeError("ExpandableTicketSystemV2 must be attached before extracting features")

        per_batch_records: list[list[dict[str, torch.Tensor]]] = []
        with self.eval_mode():
            try:
                for layer in self.layers:
                    layer.capture_activations = True

                for batch in (batch_1, batch_2):
                    self.zero_grad()
                    for layer in self.layers:
                        layer.clear_captured()
                    loss = loss_fn(batch)
                    loss.backward()

                    rec_list: list[dict[str, torch.Tensor]] = []
                    for layer in self.layers:
                        z = layer._last_z
                        if z is None or z.grad is None:
                            raise RuntimeError("Failed to capture ticket neuron activation or gradient")
                        z_flat = z.detach().float().reshape(-1, layer.rank).cpu()
                        dz_flat = z.grad.detach().float().reshape(-1, layer.rank).cpu()
                        ga = (
                            layer.a.grad.detach().float().cpu()
                            if layer.a.grad is not None
                            else torch.zeros_like(layer.a.data, device="cpu", dtype=torch.float32)
                        )
                        gb = (
                            layer.b.grad.detach().float().cpu()
                            if layer.b.grad is not None
                            else torch.zeros_like(layer.b.data, device="cpu", dtype=torch.float32)
                        )
                        rec_list.append({"z": z_flat, "dz": dz_flat, "ga": ga, "gb": gb})
                        layer.clear_captured()
                    per_batch_records.append(rec_list)
            finally:
                self.zero_grad()
                for layer in self.layers:
                    layer.capture_activations = False
                    layer.clear_captured()

        b1_recs, b2_recs = per_batch_records[0], per_batch_records[1]
        feats: list[list[float]] = []
        neuron_ids: list[tuple[int, int]] = []
        conflict_dirs: dict[tuple[int, int], torch.Tensor] = {}
        grad_norms: list[float] = []
        grad_conflicts: list[float] = []

        L = len(self.layers)
        eps = 1e-6

        for l_idx, layer in enumerate(self.layers):
            r_l = layer.rank
            z1, dz1, ga1, gb1 = b1_recs[l_idx]["z"], b1_recs[l_idx]["dz"], b1_recs[l_idx]["ga"], b1_recs[l_idx]["gb"]
            z2, dz2, ga2, gb2 = b2_recs[l_idx]["z"], b2_recs[l_idx]["dz"], b2_recs[l_idx]["ga"], b2_recs[l_idx]["gb"]
            z_all = torch.cat([z1, z2], dim=0)

            a_cur = layer.a.detach().float().cpu()
            b_cur = layer.b.detach().float().cpu()
            prev_a = layer._prev_a
            prev_b = layer._prev_b

            depth_norm = float(l_idx) / float(max(L - 1, 1))
            crowding_ratio = float(r_l) / float(self.r_max)

            for j in range(r_l):
                zj = z_all[:, j]
                abs_z = zj.abs()
                act_mean = float(abs_z.mean().item())
                act_std = float(zj.std(unbiased=False).item())
                p95 = float(torch.quantile(abs_z, 0.95).item()) if abs_z.numel() > 0 else 0.0
                spikiness = min(p95 / (act_mean + eps), 50.0)

                g1 = torch.cat([ga1[j], gb1[:, j]], dim=0)
                g2 = torch.cat([ga2[j], gb2[:, j]], dim=0)
                n1 = float(g1.norm(p=2).item())
                n2 = float(g2.norm(p=2).item())
                avg_gnorm = 0.5 * (n1 + n2)
                if n1 > 1e-12 and n2 > 1e-12:
                    cos_val = float(torch.dot(g1, g2).item()) / (n1 * n2)
                    cos_val = max(-1.0, min(1.0, cos_val))
                    conflict = 1.0 - cos_val
                else:
                    conflict = 0.0

                g_mean_norm = float((0.5 * (g1 + g2)).norm(p=2).item())
                g_std_norm = float((0.5 * (g1 - g2)).norm(p=2).item())
                grad_snr = min(g_mean_norm / (g_std_norm + eps), 20.0)

                w_cur = torch.cat([a_cur[j], b_cur[:, j]], dim=0)
                w_prev = torch.cat([prev_a[j], prev_b[:, j]], dim=0)
                w_norm = float(w_cur.norm(p=2).item())
                w_vel = min(float((w_cur - w_prev).norm(p=2).item()) / (w_norm + eps), 20.0)

                taylor_1 = float((z1[:, j] * dz1[:, j]).abs().sum().item())
                taylor_2 = float((z2[:, j] * dz2[:, j]).abs().sum().item())
                taylor_ablation = 0.5 * (taylor_1 + taylor_2)

                a_n = float(a_cur[j].norm(p=2).item())
                b_n = float(b_cur[:, j].norm(p=2).item())
                log_w_energy = math.log(a_n * b_n + 1e-8)

                feats.append([
                    act_mean,
                    act_std,
                    spikiness,
                    conflict,
                    math.log(avg_gnorm + 1e-8),
                    grad_snr,
                    w_vel,
                    taylor_ablation,
                    log_w_energy,
                    depth_norm,
                    crowding_ratio,
                ])
                nid = (l_idx, j)
                neuron_ids.append(nid)
                conflict_dirs[nid] = (ga1[j] - ga2[j]).clone()
                grad_norms.append(avg_gnorm)
                grad_conflicts.append(conflict)

        return NeuronStatsBatch(
            features=torch.tensor(feats, dtype=torch.float32),
            neuron_ids=tuple(neuron_ids),
            conflict_dirs=conflict_dirs,
            grad_norms=torch.tensor(grad_norms, dtype=torch.float32),
            grad_conflicts=torch.tensor(grad_conflicts, dtype=torch.float32),
            layer_ranks=self.layer_ranks,
        )

    def select_top_k_eligible(
        self,
        neuron_ids: Sequence[tuple[int, int]],
        scores: Sequence[float] | torch.Tensor,
        k: int,
        *,
        allow_multi_round: bool = True,
    ) -> list[tuple[int, int]]:
        """Pick k neurons by score respecting per-layer r_max.

        When k > len(neuron_ids) (e.g. step 32 growing 16 -> 36 with +20 neurons) and allow_multi_round=True,
        returns a sequence where top-scoring neurons appear in subsequent rounds so each round splits distinct
        slots while preserving exact zero-shock function equivalence!
        """
        if isinstance(scores, torch.Tensor):
            score_list = [float(v) for v in scores.detach().cpu().tolist()]
        else:
            score_list = [float(v) for v in scores]
        if len(score_list) != len(neuron_ids):
            raise ValueError("scores and neuron_ids length mismatch")

        order = sorted(range(len(neuron_ids)), key=lambda idx: score_list[idx], reverse=True)
        planned = list(self.layer_ranks)
        chosen: list[tuple[int, int]] = []

        while len(chosen) < k:
            added_this_pass = 0
            for idx in order:
                if len(chosen) >= k:
                    break
                l_idx, j = neuron_ids[idx]
                if planned[l_idx] < self.r_max:
                    planned[l_idx] += 1
                    chosen.append((l_idx, j))
                    added_this_pass += 1
            if not allow_multi_round or added_this_pass == 0:
                break

        if len(chosen) < k:
            raise RuntimeError(
                f"Could only select {len(chosen)}/{k} eligible neurons under r_max={self.r_max} (ranks={self.layer_ranks})"
            )
        return chosen

    def apply_split_event(
        self,
        selected_neurons: Sequence[tuple[int, int]],
        *,
        conflict_dirs: dict[tuple[int, int], torch.Tensor] | None = None,
        epsilon_scale: float = 0.05,
        optimizer: torch.optim.Optimizer | None = None,
        probe_logits_fn: Callable[[], torch.Tensor] | None = None,
        step: int = 0,
        fallback_seed: int = 0,
    ) -> SplitEventReport:
        """Apply zero-shock splits across layers (automatically splitting into sequential rounds if a neuron repeats)."""
        ranks_before = self.layer_ranks
        logits_before: torch.Tensor | None = None
        if probe_logits_fn is not None:
            with self.eval_mode(), torch.no_grad():
                logits_before = probe_logits_fn().detach().float().cpu()

        # Partition selected_neurons into rounds where each (l_idx, j) appears at most once per round
        rounds: list[list[tuple[int, int]]] = []
        for nid in selected_neurons:
            placed = False
            for rnd in rounds:
                if nid not in rnd:
                    rnd.append((int(nid[0]), int(nid[1])))
                    placed = True
                    break
            if not placed:
                rounds.append([(int(nid[0]), int(nid[1]))])

        for rnd_idx, rnd in enumerate(rounds):
            by_layer: dict[int, list[int]] = {}
            for l_idx, j in rnd:
                by_layer.setdefault(l_idx, []).append(j)

            for l_idx, indices in sorted(by_layer.items()):
                layer_conflicts: dict[int, torch.Tensor] = {}
                # Use conflict_dirs on round 0; on subsequent rounds use deterministic orthogonal fallback
                # so the second split direction is independent of round 0's direction!
                if rnd_idx == 0 and conflict_dirs is not None:
                    for j in indices:
                        if (l_idx, j) in conflict_dirs:
                            layer_conflicts[j] = conflict_dirs[(l_idx, j)]
                self.layers[l_idx].split_neurons(
                    indices,
                    conflict_dirs=layer_conflicts if rnd_idx == 0 else None,
                    epsilon_scale=epsilon_scale,
                    optimizer=optimizer,
                    fallback_seed=fallback_seed + 1009 * l_idx + 17 * step + 7919 * rnd_idx,
                )

        max_shock: float | None = None
        if probe_logits_fn is not None and logits_before is not None:
            with self.eval_mode(), torch.no_grad():
                logits_after = probe_logits_fn().detach().float().cpu()
            max_shock = float((logits_after - logits_before).abs().max().item())

        return SplitEventReport(
            step=int(step),
            selected_neurons=tuple((int(l), int(j)) for l, j in selected_neurons),
            ranks_before=ranks_before,
            ranks_after=self.layer_ranks,
            max_logit_shock=max_shock,
            rounds_executed=len(rounds),
        )
