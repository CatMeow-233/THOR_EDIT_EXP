"""Function-preserving expandable ticket channels for frozen Qwen3.5-0.8B top-L MLP down_proj layers."""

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

    features: torch.Tensor                          # shape (N_active, 11), CPU float32
    neuron_ids: tuple[tuple[int, int], ...]         # (layer_idx, neuron_idx)
    conflict_dirs: dict[tuple[int, int], torch.Tensor]  # (layer_idx, neuron_idx) -> CPU float32 (d_in,)
    grad_norms: torch.Tensor                        # shape (N_active,), CPU float32
    grad_conflicts: torch.Tensor                    # shape (N_active,), CPU float32
    layer_ranks: tuple[int, ...]


@dataclass(frozen=True)
class SplitEventReport:
    """Audit record for a single widening event."""

    step: int
    selected_neurons: tuple[tuple[int, int], ...]
    ranks_before: tuple[int, ...]
    ranks_after: tuple[int, ...]
    max_logit_shock: float | None


class ExpandableTicketLayer(nn.Module):
    """Wraps a frozen nn.Linear down_proj with dynamically growable function-preserving ticket neurons.

    Forward:
        y = dense(x) + alpha * sum_{j=1}^{r_l} (x . a_{l,j}) b_{l,j}
    with constant scalar alpha so splitting a neuron into (a+eps*u, b/2) and (a-eps*u, b/2)
    is mathematically 100% function-preserving.
    """

    def __init__(
        self,
        dense: nn.Linear,
        *,
        r_init: int,
        r_max: int,
        alpha: float = 1.0,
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
        self.enabled = True
        self.capture_activations = False
        self._last_z: torch.Tensor | None = None

        device = dense.weight.device
        a_init = torch.empty(r_init, self.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=generator)
        b_init = torch.zeros(self.out_features, r_init, dtype=torch.float32)

        self.a = nn.Parameter(a_init.to(device=device))
        self.b = nn.Parameter(b_init.to(device=device))

        # Window-start weight snapshot for velocity feature f6
        self._prev_a: torch.Tensor = self.a.detach().to("cpu", copy=True)
        self._prev_b: torch.Tensor = self.b.detach().to("cpu", copy=True)

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def num_trainable_params(self) -> int:
        return int(self.a.numel() + self.b.numel())

    def mark_window_start(self) -> None:
        """Record current weights as the reference point for weight evolution velocity."""
        self._prev_a = self.a.detach().to("cpu", copy=True)
        self._prev_b = self.b.detach().to("cpu", copy=True)

    def clear_captured(self) -> None:
        self._last_z = None

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        original = self.dense(values)
        if not self.enabled:
            return original
        z = F.linear(values.float(), self.a)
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
        """Execute zero-shock antisymmetric conflict-axis splitting for selected neurons in this layer.

        For each selected neuron j:
            a_1 = a_j + eps * u,  a_2 = a_j - eps * u
            b_1 = 0.5 * b_j,      b_2 = 0.5 * b_j
        where u is unit-norm orthogonal to a_j along the gradient-conflict axis g^(1) - g^(2).
        Returns list of (kept_slot_j, new_slot_idx) pairs.
        """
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
                # Deterministic orthogonal fallback direction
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
            # Compensated float32 twin: mathematically identical to a_j - delta with exact sum 2*a_j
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

            pairs.append((j, dst))

        self.a = nn.Parameter(new_a)
        self.b = nn.Parameter(new_b)
        self._prev_a = new_prev_a
        self._prev_b = new_prev_b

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

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {
            "a": self.a.detach().to("cpu", copy=True),
            "b": self.b.detach().to("cpu", copy=True),
            "prev_a": self._prev_a.detach().to("cpu", copy=True),
            "prev_b": self._prev_b.detach().to("cpu", copy=True),
        }

    @torch.no_grad()
    def restore(self, snap: dict[str, torch.Tensor]) -> None:
        device = self.dense.weight.device
        self.a = nn.Parameter(snap["a"].to(device=device, dtype=torch.float32, copy=True))
        self.b = nn.Parameter(snap["b"].to(device=device, dtype=torch.float32, copy=True))
        self._prev_a = snap["prev_a"].detach().to("cpu", copy=True)
        self._prev_b = snap["prev_b"].detach().to("cpu", copy=True)
        self._last_z = None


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
    """Cleanly replace old_param with new_param in AdamW/Adam optimizer groups & state."""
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


class ExpandableTicketSystem:
    """Manages expandable function-preserving ticket channels across top-L MLP down_proj blocks.

    Native backbone weights remain 100% frozen; detach() restores the exact original nn.Linear modules
    with zero lingering hooks.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        num_layers: int = 8,
        r_init: int = 2,
        r_max: int = 16,
        alpha: float = 1.0,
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
        self.layers: list[ExpandableTicketLayer] = []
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
                ExpandableTicketLayer(
                    dense,
                    r_init=self.r_init,
                    r_max=self.r_max,
                    alpha=self.alpha,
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
            layer.capture_activations = False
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

    def snapshot_state(self) -> list[dict[str, torch.Tensor]]:
        return [layer.snapshot() for layer in self.layers]

    def restore_state(self, state: Sequence[dict[str, torch.Tensor]]) -> None:
        if len(state) != len(self.layers):
            raise ValueError("Snapshot layer count mismatch")
        for layer, snap in zip(self.layers, state, strict=True):
            layer.restore(snap)

    def extract_neuron_features(
        self,
        loss_fn: Callable[[Any], torch.Tensor],
        batch_1: Any,
        batch_2: Any,
    ) -> NeuronStatsBatch:
        """Compute exact 11-dim black-box features & conflict directions from two disjoint mini-batches."""
        if not self._attached:
            raise RuntimeError("ExpandableTicketSystem must be attached before extracting features")

        per_batch_records: list[list[dict[str, torch.Tensor]]] = []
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
            z_all = torch.cat([z1, z2], dim=0)  # (N_tokens, r_l)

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

                # Exact first-order Taylor ablation sensitivity |z_j * dL/dz_j| averaged across the 2 micro-batches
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
    ) -> list[tuple[int, int]]:
        """Greedily pick top-k neurons by score while respecting per-layer r_max and 1-split-per-neuron."""
        if isinstance(scores, torch.Tensor):
            score_list = [float(v) for v in scores.detach().cpu().tolist()]
        else:
            score_list = [float(v) for v in scores]
        if len(score_list) != len(neuron_ids):
            raise ValueError("scores and neuron_ids length mismatch")

        order = sorted(range(len(neuron_ids)), key=lambda idx: score_list[idx], reverse=True)
        planned = list(self.layer_ranks)
        chosen: list[tuple[int, int]] = []
        for idx in order:
            if len(chosen) >= k:
                break
            l_idx, j = neuron_ids[idx]
            if planned[l_idx] < self.r_max:
                planned[l_idx] += 1
                chosen.append((l_idx, j))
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
        """Apply zero-shock splits across layers and optionally measure exact max logit shock."""
        ranks_before = self.layer_ranks
        logits_before: torch.Tensor | None = None
        if probe_logits_fn is not None:
            with torch.no_grad():
                logits_before = probe_logits_fn().detach().float().cpu()

        by_layer: dict[int, list[int]] = {}
        for l_idx, j in selected_neurons:
            by_layer.setdefault(int(l_idx), []).append(int(j))

        for l_idx, indices in sorted(by_layer.items()):
            layer_conflicts: dict[int, torch.Tensor] = {}
            if conflict_dirs is not None:
                for j in indices:
                    if (l_idx, j) in conflict_dirs:
                        layer_conflicts[j] = conflict_dirs[(l_idx, j)]
            self.layers[l_idx].split_neurons(
                indices,
                conflict_dirs=layer_conflicts,
                epsilon_scale=epsilon_scale,
                optimizer=optimizer,
                fallback_seed=fallback_seed + 1009 * l_idx + step,
            )

        max_shock: float | None = None
        if probe_logits_fn is not None and logits_before is not None:
            with torch.no_grad():
                logits_after = probe_logits_fn().detach().float().cpu()
            max_shock = float((logits_after - logits_before).abs().max().item())

        return SplitEventReport(
            step=int(step),
            selected_neurons=tuple((int(l), int(j)) for l, j in selected_neurons),
            ranks_before=ranks_before,
            ranks_after=self.layer_ranks,
            max_logit_shock=max_shock,
        )
