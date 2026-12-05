"""PocketRL-style Activation-Fitted Low-Rank QR Subspace Projector (ActGRA-Lite)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ActGRAMemoryReport:
    """Persistent optimizer state byte comparison: full-rank AdamW vs ActGRA QR subspace."""

    out_features: int
    in_features: int
    rank: int
    full_adamw_state_bytes: int
    actgra_subspace_state_bytes: int
    basis_q_bytes: int
    total_actgra_bytes: int
    compression_ratio: float


class ActGRAProjector:
    """QR-based activation-fitted orthogonal subspace projector for low-memory RL/OPD updates.

    For a linear layer W in R^{d_out x d_in} receiving input activations X in R^{N x d_in},
    the weight gradient G = (dL/dY)^T X lies in the row-space of X. ActGRA fits an
    orthonormal basis Q in R^{d_in x r} (Q^T Q = I_r) using thin QR decomposition on a
    power-iterated activation sketch (no full d_in x d_in covariance matrix, no SVD), projects
    gradients G -> G_low = G @ Q in R^{d_out x r}, updates compact low-rank moments (compatible
    with Adafactor / AdamW / AutoClip), and maps the update cleanly back via DeltaW = Delta_low @ Q^T.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 32,
        power_iters: int = 1,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive")
        if rank < 1:
            raise ValueError("rank must be >= 1")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = min(int(rank), self.in_features)
        self.power_iters = max(0, int(power_iters))
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.seed = int(seed)
        self.dtype = dtype
        self.device = torch.device(device) if device is not None else None

        self.basis_q: torch.Tensor | None = None
        self.m_low: torch.Tensor | None = None
        self.v_low: torch.Tensor | None = None
        self.step_count: int = 0

    @torch.no_grad()
    def fit_from_activations(self, activations: torch.Tensor) -> torch.Tensor:
        """Fit orthonormal basis Q in R^{d_in x r} from layer input activations X (..., d_in) via thin QR."""
        if activations.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected activation last dim {self.in_features}, got {activations.shape[-1]}"
            )
        x = activations.detach().reshape(-1, self.in_features).float()
        n_rows = int(x.shape[0])
        eff_rank = min(self.rank, self.in_features, n_rows)
        if eff_rank < 1:
            raise ValueError("activations must have at least 1 row")

        # Handle deterministic sketching without mutating global RNG state.
        if n_rows <= eff_rank:
            # Exact thin QR directly on X^T in R^{d_in x n_rows} covers 100% of row(X).
            q, _ = torch.linalg.qr(x.t(), mode="reduced")
        else:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed + self.step_count)
            omega = torch.randn((self.in_features, eff_rank), generator=gen, dtype=torch.float32).to(x.device)
            # Range sketch in R^{d_in x eff_rank}: Y = X^T (X Omega), refined by power iterations.
            y = x.t().matmul(x.matmul(omega))
            q, _ = torch.linalg.qr(y, mode="reduced")
            for _ in range(self.power_iters):
                z = x.matmul(q)  # (N, r)
                q, _ = torch.linalg.qr(x.t().matmul(z), mode="reduced")

        # If n_rows < self.rank, pad remaining columns with orthonormal complement if desired,
        # or keep eff_rank columns (always strictly orthonormal: Q^T Q = I).
        self.basis_q = q.to(dtype=self.dtype).contiguous()
        # Reset low-rank state if basis dimension changed (e.g. smaller batch on first call).
        if self.m_low is not None and self.m_low.shape[1] != self.basis_q.shape[1]:
            self.m_low = None
            self.v_low = None
        return self.basis_q

    def _require_basis(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        if self.basis_q is None:
            raise RuntimeError("ActGRAProjector.fit_from_activations(...) must be called before projecting")
        return self.basis_q.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def project_grad(self, grad: torch.Tensor) -> torch.Tensor:
        """Project full gradient G (d_out, d_in) into low-rank activation subspace G_low = G @ Q (d_out, r)."""
        if grad.shape != (self.out_features, self.in_features):
            raise ValueError(
                f"Expected grad shape {(self.out_features, self.in_features)}, got {tuple(grad.shape)}"
            )
        q = self._require_basis(grad)
        return grad.matmul(q)

    def reconstruct(self, low_rank_tensor: torch.Tensor) -> torch.Tensor:
        """Map low-rank subspace tensor U_low (d_out, r) back to full parameter space U_low @ Q^T."""
        q = self._require_basis(low_rank_tensor)
        if low_rank_tensor.shape != (self.out_features, q.shape[1]):
            raise ValueError(
                f"Expected low_rank_tensor shape {(self.out_features, q.shape[1])}, got {tuple(low_rank_tensor.shape)}"
            )
        return low_rank_tensor.matmul(q.t())

    def project_and_reconstruct(self, grad: torch.Tensor) -> torch.Tensor:
        """Orthogonal projection of gradient onto activation subspace: (G Q) Q^T."""
        return self.reconstruct(self.project_grad(grad))

    @torch.no_grad()
    def subspace_step(
        self,
        weight: torch.Tensor,
        grad: torch.Tensor,
        *,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        max_update_norm: float | None = None,
    ) -> torch.Tensor:
        """Update weight in-place using compact Adam-style moments strictly inside the QR subspace.

        Returns the applied full-space update tensor DeltaW (before subtracting lr * DeltaW).
        """
        q = self._require_basis(grad)
        g_low = grad.float().matmul(q.float())  # (d_out, r)
        if self.m_low is None or self.v_low is None:
            self.m_low = torch.zeros_like(g_low)
            self.v_low = torch.zeros_like(g_low)
        else:
            self.m_low = self.m_low.to(device=g_low.device, dtype=torch.float32)
            self.v_low = self.v_low.to(device=g_low.device, dtype=torch.float32)

        self.step_count += 1
        self.m_low.mul_(self.beta1).add_(g_low, alpha=1.0 - self.beta1)
        self.v_low.mul_(self.beta2).addcmul_(g_low, g_low, value=1.0 - self.beta2)

        bias_c1 = 1.0 - self.beta1**self.step_count
        bias_c2 = 1.0 - self.beta2**self.step_count
        m_hat = self.m_low / bias_c1
        v_hat = self.v_low / bias_c2
        delta_low = m_hat / (v_hat.sqrt() + self.eps)

        if max_update_norm is not None and max_update_norm > 0.0:
            norm = delta_low.norm().item()
            if norm > max_update_norm:
                delta_low = delta_low * (max_update_norm / (norm + 1e-12))

        delta_full = delta_low.matmul(q.float().t()).to(dtype=weight.dtype)
        if weight_decay > 0.0:
            weight.mul_(1.0 - lr * weight_decay)
        weight.add_(delta_full, alpha=-lr)
        return delta_full

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        """Return Frobenius norm ||Q^T Q - I_r||_F (should be ~1e-6 in FP32)."""
        if self.basis_q is None:
            raise RuntimeError("Basis Q not fitted yet")
        q = self.basis_q.float()
        gram = q.t().matmul(q)
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=torch.float32)
        return float((gram - eye).norm().item())

    @torch.no_grad()
    def relative_projection_error(self, grad: torch.Tensor) -> float:
        """Return ||G - (G Q) Q^T||_F / max(||G||_F, 1e-12)."""
        proj = self.project_and_reconstruct(grad.float())
        denom = max(float(grad.float().norm().item()), 1e-12)
        return float((grad.float() - proj).norm().item() / denom)

    def memory_report(self, *, state_element_bytes: int = 4) -> ActGRAMemoryReport:
        """Compare persistent optimizer state bytes against full-rank AdamW (2 full matrices)."""
        r = int(self.basis_q.shape[1]) if self.basis_q is not None else self.rank
        full_adamw = 2 * self.out_features * self.in_features * state_element_bytes
        subspace_moments = 2 * self.out_features * r * state_element_bytes
        basis_bytes = self.in_features * r * state_element_bytes
        total = subspace_moments + basis_bytes
        return ActGRAMemoryReport(
            out_features=self.out_features,
            in_features=self.in_features,
            rank=r,
            full_adamw_state_bytes=full_adamw,
            actgra_subspace_state_bytes=subspace_moments,
            basis_q_bytes=basis_bytes,
            total_actgra_bytes=total,
            compression_ratio=round(full_adamw / float(max(total, 1)), 2),
        )


def attach_actgra_hooks(
    modules: Iterable[tuple[str, nn.Linear]],
    *,
    rank: int = 32,
    refresh_every: int = 4,
    power_iters: int = 1,
) -> tuple[dict[str, ActGRAProjector], list[torch.utils.hooks.RemovableHandle]]:
    """Attach lightweight forward pre-hooks to Linear layers to refresh QR activation bases periodically."""
    projectors: dict[str, ActGRAProjector] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []
    call_counts: dict[str, int] = {}

    for name, layer in modules:
        proj = ActGRAProjector(
            layer.in_features,
            layer.out_features,
            rank=rank,
            power_iters=power_iters,
            dtype=layer.weight.dtype,
            device=layer.weight.device,
        )
        projectors[name] = proj
        call_counts[name] = 0

        def _make_hook(layer_name: str, projector: ActGRAProjector):
            def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                c = call_counts[layer_name]
                call_counts[layer_name] = c + 1
                if projector.basis_q is None or (refresh_every > 0 and c % refresh_every == 0):
                    projector.fit_from_activations(inputs[0])

            return _hook

        handles.append(layer.register_forward_pre_hook(_make_hook(name, proj)))

    return projectors, handles
