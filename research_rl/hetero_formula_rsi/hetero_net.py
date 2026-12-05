"""Safe-EQL x Compact B-Spline KAN x Progressive Unlock x MDL Hard-Zeroing Formula Network.

Core engine for Item #48 (`SafeHeteroFormulaNet`):
  1. Dimensionless bounded input normalization (preserving symbolic variable readability).
  2. Parallel heterogeneous primitive channels:
       - Linear identity (`id`)
       - Bounded monotone primitives (`slog`: log(|u|+eps), `ssqrt`: sqrt(|u|+eps),
         `tanh(u)`, `softclip(u)`)
       - Lightweight low-order B-spline `KAN` edge fallback channel
       - Coupling primitives (locked for first 30% curriculum steps, unlocked for remaining 70%):
         * Safe product (`mul`: u * v)
         * Protected division (`pdiv`: u / sqrt(v^2 + eps))
         * Protected log-quadratic ratio (`pdiv_log_quad`: log(|u| + eps1) / (v^2 + eps2))
         * Tanh-gated protected reciprocal product (`mul_tanh_pdiv`: u * tanh(s / sqrt(v^2 + eps)))
         * Ratio-modulated product (`mul_pdiv`: u * (a / sqrt(v^2 + eps)))
  3. Progressive Unlock Curriculum (0-30% skeleton only, 30-100% mul/div unlocked).
  4. MDL (L0/L1 bit-cost penalty) + #38 Hard-Zeroing Pruning to <= 5 active symbolic terms.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# Numerical safety constants
SAFE_VALUE_LIMIT = 50.0
MIN_PDIV_EPS = 1e-4
MIN_UNARY_EPS = 1e-3
MIN_SOFTCLIP_SCALE = 0.5


def _safe_clamp(x: Tensor, limit: float = SAFE_VALUE_LIMIT) -> Tensor:
    return torch.clamp(x, min=-limit, max=limit)


def _positive_eps(raw: Tensor, min_eps: float) -> Tensor:
    return F.softplus(raw) + float(min_eps)


def bspline_basis_deg2(x: Tensor, knots: Tensor) -> Tensor:
    """Evaluate clamped quadratic (degree-2) Cox-de Boor B-spline basis on a 1D knot vector.

    Args:
        x: shape (...,) input coordinates.
        knots: shape (K,) non-decreasing knot vector with K >= 6 (degree=2 => K - 3 basis functions).

    Returns:
        Tensor of shape (..., K - 3) with non-negative finite basis values summing to <= 1.
    """
    # Clamp input strictly inside interior grid [knots[2], knots[-3]] so OOD never produces NaN.
    lo = knots[2]
    hi = knots[-3]
    xc = torch.clamp(x, min=lo, max=hi)
    # Degree 0 basis: B_{i,0}(x) = 1 if knots[i] <= x < knots[i+1] else 0 (right-closed at hi).
    t_i = knots[:-1]
    t_next = knots[1:]
    b0 = ((xc.unsqueeze(-1) >= t_i) & (xc.unsqueeze(-1) < t_next)).to(xc.dtype)
    # Handle exact right endpoint xc == hi cleanly on the last active interior span.
    at_hi = (xc >= hi - 1e-7).to(xc.dtype)
    last_span = knots.numel() - 4
    if last_span >= 0:
        b0 = b0.clone()
        b0[..., last_span] = torch.maximum(b0[..., last_span], at_hi)

    # Cox-de Boor recursion for degree 1 then degree 2.
    b = b0
    for deg in (1, 2):
        n_basis = knots.numel() - deg - 1
        d1 = knots[deg : deg + n_basis] - knots[:n_basis]
        d2 = knots[deg + 1 : deg + 1 + n_basis] - knots[1 : 1 + n_basis]
        left = torch.where(
            d1 > 1e-8,
            (xc.unsqueeze(-1) - knots[:n_basis]) / torch.clamp(d1, min=1e-8),
            torch.zeros_like(d1),
        ) * b[..., :-1]
        right = torch.where(
            d2 > 1e-8,
            (knots[deg + 1 : deg + 1 + n_basis] - xc.unsqueeze(-1)) / torch.clamp(d2, min=1e-8),
            torch.zeros_like(d2),
        ) * b[..., 1:]
        b = left + right
    return b


class CompactBSplineKANChannel(nn.Module):
    """Lightweight low-order (degree-2) B-spline KAN edge fallback channel."""

    def __init__(
        self,
        in_features: int,
        *,
        num_intervals: int = 4,
        grid_range: tuple[float, float] = (-2.0, 2.0),
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.num_intervals = int(num_intervals)
        lo, hi = float(grid_range[0]), float(grid_range[1])
        step = (hi - lo) / float(num_intervals)
        # Extended knot vector for degree-2 B-splines: num_intervals + 5 knots -> num_intervals + 2 basis fns.
        knots = torch.linspace(lo - 2.0 * step, hi + 2.0 * step, num_intervals + 5, dtype=torch.float32)
        self.register_buffer("knots", knots)
        self.num_basis = int(knots.numel() - 3)
        self.coeffs = nn.Parameter(torch.zeros(self.in_features, self.num_basis, dtype=torch.float32))
        self.register_buffer("edge_mask", torch.ones(self.in_features, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        """Return shape (B,) additive B-spline fallback contribution."""
        out = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        knots = self.knots.to(dtype=x.dtype, device=x.device)
        for j in range(self.in_features):
            if float(self.edge_mask[j].item()) == 0.0:
                continue
            basis = bspline_basis_deg2(x[:, j], knots)  # (B, num_basis)
            out = out + (basis * self.coeffs[j].to(dtype=x.dtype)).sum(dim=-1) * self.edge_mask[j].to(dtype=x.dtype)
        return out


@dataclass(frozen=True)
class TermMetadata:
    index: int
    name: str
    family: str           # "id", "slog", "ssqrt", "tanh", "softclip", "mul", "pdiv", "pdiv_log_quad", "mul_tanh_pdiv", "mul_pdiv", "kan"
    is_coupling: bool
    mdl_cost: float


class SafeHeteroFormulaNet(nn.Module):
    """Heterogeneous Mathematical Primitive Network (Safe-EQL + KAN fallback + Progressive Unlock + MDL Hard-Zero).

    Maps dimensionless bounded feature tensor `x` of shape `(B, D)` to scalar prediction `(B,)`.
    Every symbolic channel is explicitly inspectable so `FormulaCompiler` can freeze the pruned
    network (`<= 5` active terms) into a zero-`nn.Module`-overhead closure with `< 1e-6` parity.
    """

    def __init__(
        self,
        in_features: int,
        *,
        feature_names: Sequence[str] | None = None,
        input_center: Sequence[float] | None = None,
        input_scale: Sequence[float] | None = None,
        input_clip: tuple[float, float] | None = (-10.0, 10.0),
        out_clip: tuple[float, float] | None = None,
        n_slog: int = 2,
        n_ssqrt: int = 2,
        n_tanh: int = 2,
        n_softclip: int = 1,
        n_mul: int = 2,
        n_pdiv: int = 3,
        n_pdiv_log_quad: int = 2,
        n_mul_tanh_pdiv: int = 2,
        n_mul_pdiv: int = 2,
        use_kan_fallback: bool = True,
        kan_intervals: int = 4,
        kan_grid_range: tuple[float, float] = (-2.0, 2.0),
        curriculum_unlock_fraction: float = 0.30,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if in_features < 1:
            raise ValueError("in_features must be >= 1")
        if not (0.0 <= curriculum_unlock_fraction <= 0.9):
            raise ValueError("curriculum_unlock_fraction must be in [0.0, 0.9]")

        self.in_features = int(in_features)
        if feature_names is None:
            self.feature_names = tuple(f"x{i}" for i in range(self.in_features))
        else:
            if len(feature_names) != self.in_features:
                raise ValueError("len(feature_names) must match in_features")
            self.feature_names = tuple(str(name) for name in feature_names)

        center = [0.0] * self.in_features if input_center is None else [float(v) for v in input_center]
        scale = [1.0] * self.in_features if input_scale is None else [max(abs(float(v)), 1e-6) for v in input_scale]
        if len(center) != self.in_features or len(scale) != self.in_features:
            raise ValueError("input_center and input_scale must match in_features")

        self.register_buffer("input_center", torch.tensor(center, dtype=torch.float32))
        self.register_buffer("input_scale", torch.tensor(scale, dtype=torch.float32))
        self.input_clip = (float(input_clip[0]), float(input_clip[1])) if input_clip is not None else None
        self.out_clip = (float(out_clip[0]), float(out_clip[1])) if out_clip is not None else None
        self.curriculum_unlock_fraction = float(curriculum_unlock_fraction)
        self.use_kan_fallback = bool(use_kan_fallback)

        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1009 + 17)

        # Build explicit term catalog
        specs: list[tuple[str, str, bool, float]] = []
        for j in range(self.in_features):
            specs.append((f"id_{self.feature_names[j]}", "id", False, 1.0))
        for k in range(n_slog):
            specs.append((f"slog_{k}", "slog", False, 1.4))
        for k in range(n_ssqrt):
            specs.append((f"ssqrt_{k}", "ssqrt", False, 1.4))
        for k in range(n_tanh):
            specs.append((f"tanh_{k}", "tanh", False, 1.3))
        for k in range(n_softclip):
            specs.append((f"softclip_{k}", "softclip", False, 1.4))
        for k in range(n_mul):
            specs.append((f"mul_{k}", "mul", True, 1.9))
        for k in range(n_pdiv):
            specs.append((f"pdiv_{k}", "pdiv", True, 2.0))
        for k in range(n_pdiv_log_quad):
            specs.append((f"pdiv_log_quad_{k}", "pdiv_log_quad", True, 2.2))
        for k in range(n_mul_tanh_pdiv):
            specs.append((f"mul_tanh_pdiv_{k}", "mul_tanh_pdiv", True, 2.2))
        for k in range(n_mul_pdiv):
            specs.append((f"mul_pdiv_{k}", "mul_pdiv", True, 2.1))

        self.term_meta: tuple[TermMetadata, ...] = tuple(
            TermMetadata(idx, name, fam, is_cpl, cost)
            for idx, (name, fam, is_cpl, cost) in enumerate(specs)
        )
        self.num_symbolic_terms = len(self.term_meta)

        # Counts per family for vectorized computation
        self.counts = {
            "id": self.in_features,
            "slog": int(n_slog),
            "ssqrt": int(n_ssqrt),
            "tanh": int(n_tanh),
            "softclip": int(n_softclip),
            "mul": int(n_mul),
            "pdiv": int(n_pdiv),
            "pdiv_log_quad": int(n_pdiv_log_quad),
            "mul_tanh_pdiv": int(n_mul_tanh_pdiv),
            "mul_pdiv": int(n_mul_pdiv),
        }

        def _init_w(n_rows: int, scale_val: float = 0.7) -> Tensor:
            w = torch.randn(n_rows, self.in_features, generator=gen, dtype=torch.float32) * scale_val
            # Seed diverse axis-aligned initializations on early rows to speed up symbolic convergence!
            for r in range(min(n_rows, self.in_features)):
                w[r].mul_(0.15)
                w[r, r] = 1.0
            return w

        def _init_b(n_rows: int, scale_val: float = 0.25) -> Tensor:
            return torch.randn(n_rows, generator=gen, dtype=torch.float32) * scale_val

        # Unary parameters (each family has w: (K, D), b: (K,), plus optional eps/scale)
        self.slog_w = nn.Parameter(_init_w(n_slog))
        self.slog_b = nn.Parameter(_init_b(n_slog, 0.1))
        self.slog_eps_raw = nn.Parameter(torch.full((n_slog,), 0.54, dtype=torch.float32))  # softplus(0.54) ~= 1.0

        self.ssqrt_w = nn.Parameter(_init_w(n_ssqrt))
        self.ssqrt_b = nn.Parameter(_init_b(n_ssqrt, 0.1))
        self.ssqrt_eps_raw = nn.Parameter(torch.full((n_ssqrt,), -1.5, dtype=torch.float32))

        self.tanh_w = nn.Parameter(_init_w(n_tanh))
        self.tanh_b = nn.Parameter(_init_b(n_tanh, 0.2))

        self.softclip_w = nn.Parameter(_init_w(n_softclip))
        self.softclip_b = nn.Parameter(_init_b(n_softclip, 0.1))
        self.softclip_c_raw = nn.Parameter(torch.full((n_softclip,), 0.5, dtype=torch.float32))

        # Coupling parameters (locked during first 30% curriculum)
        # 1. mul: u * v
        self.mul_u_w = nn.Parameter(_init_w(n_mul))
        self.mul_u_b = nn.Parameter(_init_b(n_mul, 0.1))
        self.mul_v_w = nn.Parameter(_init_w(n_mul))
        if n_mul > 0 and self.in_features >= 2:
            with torch.no_grad():
                for r in range(n_mul):
                    self.mul_v_w[r].mul_(0.15)
                    self.mul_v_w[r, (r + 1) % self.in_features] = 1.0
        self.mul_v_b = nn.Parameter(_init_b(n_mul, 0.1))

        # 2. pdiv: u / sqrt(v^2 + eps)
        self.pdiv_u_w = nn.Parameter(_init_w(n_pdiv))
        self.pdiv_u_b = nn.Parameter(torch.zeros(n_pdiv, dtype=torch.float32))
        self.pdiv_v_w = nn.Parameter(_init_w(n_pdiv))
        if n_pdiv > 0 and self.in_features >= 2:
            with torch.no_grad():
                self.pdiv_v_w[0].zero_()
                self.pdiv_v_w[0, 0] = 1.0
                self.pdiv_v_w[0, 1] = 1.0
        self.pdiv_v_b = nn.Parameter(torch.full((n_pdiv,), 0.15, dtype=torch.float32))
        self.pdiv_eps_raw = nn.Parameter(torch.full((n_pdiv,), -3.0, dtype=torch.float32))

        # 3. pdiv_log_quad: log(|u| + eps1) / (v^2 + eps2)
        self.plq_u_w = nn.Parameter(_init_w(n_pdiv_log_quad))
        self.plq_u_b = nn.Parameter(torch.zeros(n_pdiv_log_quad, dtype=torch.float32))
        self.plq_eps1_raw = nn.Parameter(torch.full((n_pdiv_log_quad,), 0.54, dtype=torch.float32))
        self.plq_v_w = nn.Parameter(_init_w(n_pdiv_log_quad))
        if n_pdiv_log_quad > 0 and self.in_features >= 2:
            with torch.no_grad():
                for r in range(n_pdiv_log_quad):
                    self.plq_v_w[r].zero_()
                    self.plq_v_w[r, (r + 1) % self.in_features] = 1.0
        self.plq_v_b = nn.Parameter(torch.zeros(n_pdiv_log_quad, dtype=torch.float32))
        self.plq_eps2_raw = nn.Parameter(torch.full((n_pdiv_log_quad,), 0.54, dtype=torch.float32))

        # 4. mul_tanh_pdiv: u * tanh(s / sqrt(v^2 + eps))
        self.mtp_u_w = nn.Parameter(_init_w(n_mul_tanh_pdiv))
        self.mtp_u_b = nn.Parameter(torch.zeros(n_mul_tanh_pdiv, dtype=torch.float32))
        self.mtp_s = nn.Parameter(torch.ones(n_mul_tanh_pdiv, dtype=torch.float32))
        self.mtp_v_w = nn.Parameter(_init_w(n_mul_tanh_pdiv))
        if n_mul_tanh_pdiv > 0 and self.in_features >= 2:
            with torch.no_grad():
                for r in range(n_mul_tanh_pdiv):
                    self.mtp_v_w[r].zero_()
                    self.mtp_v_w[r, (r + 1) % self.in_features] = 1.0
        self.mtp_v_b = nn.Parameter(torch.full((n_mul_tanh_pdiv,), 0.25, dtype=torch.float32))
        self.mtp_eps_raw = nn.Parameter(torch.full((n_mul_tanh_pdiv,), -3.0, dtype=torch.float32))

        # 5. mul_pdiv: u * (a / sqrt(v^2 + eps))
        self.mpd_u_w = nn.Parameter(_init_w(n_mul_pdiv))
        self.mpd_u_b = nn.Parameter(torch.zeros(n_mul_pdiv, dtype=torch.float32))
        self.mpd_a_w = nn.Parameter(_init_w(n_mul_pdiv))
        self.mpd_a_b = nn.Parameter(torch.zeros(n_mul_pdiv, dtype=torch.float32))
        self.mpd_v_w = nn.Parameter(_init_w(n_mul_pdiv))
        self.mpd_v_b = nn.Parameter(torch.full((n_mul_pdiv,), 0.15, dtype=torch.float32))
        self.mpd_eps_raw = nn.Parameter(torch.full((n_mul_pdiv,), -2.5, dtype=torch.float32))

        # Optional KAN fallback channel
        self.kan_channel = (
            CompactBSplineKANChannel(self.in_features, num_intervals=kan_intervals, grid_range=kan_grid_range)
            if self.use_kan_fallback
            else None
        )

        # Output linear combination across symbolic terms + KAN + scalar bias
        alpha_init = torch.zeros(self.num_symbolic_terms, dtype=torch.float32)
        for meta in self.term_meta:
            if not meta.is_coupling:
                alpha_init[meta.index] = float(torch.randn(1, generator=gen).item() * 0.1)
            else:
                # Small coupling alpha init prevents jump at 30% unlock while allowing fast gradient flow
                alpha_init[meta.index] = float(torch.randn(1, generator=gen).item() * 0.05)
        self.alpha = nn.Parameter(alpha_init)
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.alpha_kan = nn.Parameter(torch.tensor(0.25 if self.use_kan_fallback else 0.0, dtype=torch.float32))

        # Persistent #38 hard-zeroing masks
        self.register_buffer("alpha_mask", torch.ones(self.num_symbolic_terms, dtype=torch.float32))
        self.register_buffer("bias_mask", torch.ones(1, dtype=torch.float32))
        self.register_buffer("kan_mask", torch.tensor(1.0 if self.use_kan_fallback else 0.0, dtype=torch.float32))

        # Coupling curriculum gate (0.0 for progress < 0.30, 1.0 for progress >= 0.30)
        self.register_buffer(
            "is_coupling_mask",
            torch.tensor([1.0 if m.is_coupling else 0.0 for m in self.term_meta], dtype=torch.float32),
        )
        self.register_buffer(
            "mdl_costs",
            torch.tensor([m.mdl_cost for m in self.term_meta], dtype=torch.float32),
        )
        self.register_buffer("coupling_gate", torch.tensor(0.0, dtype=torch.float32))
        self._curriculum_progress: float = 0.0

        # Inner affine weight/bias hard-zero masks (registered dynamically by name)
        self._inner_param_names: tuple[str, ...] = (
            "slog_w", "slog_b",
            "ssqrt_w", "ssqrt_b",
            "tanh_w", "tanh_b",
            "softclip_w", "softclip_b",
            "mul_u_w", "mul_u_b", "mul_v_w", "mul_v_b",
            "pdiv_u_w", "pdiv_u_b", "pdiv_v_w", "pdiv_v_b",
            "plq_u_w", "plq_u_b", "plq_v_w", "plq_v_b",
            "mtp_u_w", "mtp_u_b", "mtp_v_w", "mtp_v_b",
            "mpd_u_w", "mpd_u_b", "mpd_a_w", "mpd_a_b", "mpd_v_w", "mpd_v_b",
        )
        for pname in self._inner_param_names:
            param = getattr(self, pname)
            self.register_buffer(f"{pname}_mask", torch.ones_like(param))

    def set_curriculum_progress(self, progress: float) -> float:
        """Update progressive curriculum progress in [0.0, 1.0].

        First 30% (`progress < curriculum_unlock_fraction`) hard-locks mul/div coupling channels (`gate = 0.0`).
        Remaining 70% (`progress >= curriculum_unlock_fraction`) unlocks coupling channels (`gate = 1.0`).
        """
        p = max(0.0, min(1.0, float(progress)))
        self._curriculum_progress = p
        gate_val = 0.0 if p < self.curriculum_unlock_fraction else 1.0
        self.coupling_gate.fill_(gate_val)
        return gate_val

    @property
    def curriculum_progress(self) -> float:
        return self._curriculum_progress

    @property
    def coupling_unlocked(self) -> bool:
        return float(self.coupling_gate.item()) > 0.0

    def _masked(self, name: str) -> Tensor:
        return getattr(self, name) * getattr(self, f"{name}_mask")

    def normalize_inputs(self, x: Tensor) -> Tensor:
        """Apply dimensionless bounded normalization to inputs."""
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected input dim {self.in_features}, got {x.shape[-1]}")
        z = (x - self.input_center.to(dtype=x.dtype, device=x.device)) / self.input_scale.to(
            dtype=x.dtype, device=x.device
        )
        if self.input_clip is not None:
            z = torch.clamp(z, min=self.input_clip[0], max=self.input_clip[1])
        return z

    def _linear_bank(self, x: Tensor, w_name: str, b_name: str) -> Tensor:
        w = self._masked(w_name).to(dtype=x.dtype)
        b = self._masked(b_name).to(dtype=x.dtype)
        return F.linear(x, w, b)

    def evaluate_channels(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Compute all symbolic channel activations `(B, K)` and KAN fallback `(B,)`."""
        z = self.normalize_inputs(x)
        parts: list[Tensor] = [z]  # id channels: (B, D)

        if self.counts["slog"] > 0:
            u = _safe_clamp(self._linear_bank(z, "slog_w", "slog_b"))
            eps = _positive_eps(self.slog_eps_raw.to(dtype=z.dtype), MIN_UNARY_EPS)
            parts.append(torch.log(torch.abs(u) + eps))

        if self.counts["ssqrt"] > 0:
            u = _safe_clamp(self._linear_bank(z, "ssqrt_w", "ssqrt_b"))
            eps = _positive_eps(self.ssqrt_eps_raw.to(dtype=z.dtype), MIN_UNARY_EPS)
            parts.append(torch.sqrt(torch.abs(u) + eps))

        if self.counts["tanh"] > 0:
            u = _safe_clamp(self._linear_bank(z, "tanh_w", "tanh_b"))
            parts.append(torch.tanh(u))

        if self.counts["softclip"] > 0:
            u = _safe_clamp(self._linear_bank(z, "softclip_w", "softclip_b"))
            c = _positive_eps(self.softclip_c_raw.to(dtype=z.dtype), MIN_SOFTCLIP_SCALE)
            parts.append(c * torch.tanh(u / c))

        gate = self.coupling_gate.to(dtype=z.dtype)
        if self.counts["mul"] > 0:
            if float(gate.item()) == 0.0:
                parts.append(torch.zeros(z.shape[0], self.counts["mul"], dtype=z.dtype, device=z.device))
            else:
                u = _safe_clamp(self._linear_bank(z, "mul_u_w", "mul_u_b"))
                v = _safe_clamp(self._linear_bank(z, "mul_v_w", "mul_v_b"))
                parts.append(_safe_clamp(u * v) * gate)

        if self.counts["pdiv"] > 0:
            if float(gate.item()) == 0.0:
                parts.append(torch.zeros(z.shape[0], self.counts["pdiv"], dtype=z.dtype, device=z.device))
            else:
                u = _safe_clamp(self._linear_bank(z, "pdiv_u_w", "pdiv_u_b"))
                v = _safe_clamp(self._linear_bank(z, "pdiv_v_w", "pdiv_v_b"))
                eps = _positive_eps(self.pdiv_eps_raw.to(dtype=z.dtype), MIN_PDIV_EPS)
                parts.append(_safe_clamp(u / torch.sqrt(v * v + eps)) * gate)

        if self.counts["pdiv_log_quad"] > 0:
            if float(gate.item()) == 0.0:
                parts.append(torch.zeros(z.shape[0], self.counts["pdiv_log_quad"], dtype=z.dtype, device=z.device))
            else:
                u = _safe_clamp(self._linear_bank(z, "plq_u_w", "plq_u_b"))
                v = _safe_clamp(self._linear_bank(z, "plq_v_w", "plq_v_b"))
                eps1 = _positive_eps(self.plq_eps1_raw.to(dtype=z.dtype), MIN_UNARY_EPS)
                eps2 = _positive_eps(self.plq_eps2_raw.to(dtype=z.dtype), MIN_UNARY_EPS)
                parts.append(_safe_clamp(torch.log(torch.abs(u) + eps1) / (v * v + eps2)) * gate)

        if self.counts["mul_tanh_pdiv"] > 0:
            if float(gate.item()) == 0.0:
                parts.append(torch.zeros(z.shape[0], self.counts["mul_tanh_pdiv"], dtype=z.dtype, device=z.device))
            else:
                u = _safe_clamp(self._linear_bank(z, "mtp_u_w", "mtp_u_b"))
                v = _safe_clamp(self._linear_bank(z, "mtp_v_w", "mtp_v_b"))
                s = _safe_clamp(self.mtp_s.to(dtype=z.dtype))
                eps = _positive_eps(self.mtp_eps_raw.to(dtype=z.dtype), MIN_PDIV_EPS)
                inner = _safe_clamp(s / torch.sqrt(v * v + eps))
                parts.append(_safe_clamp(u * torch.tanh(inner)) * gate)

        if self.counts["mul_pdiv"] > 0:
            if float(gate.item()) == 0.0:
                parts.append(torch.zeros(z.shape[0], self.counts["mul_pdiv"], dtype=z.dtype, device=z.device))
            else:
                u = _safe_clamp(self._linear_bank(z, "mpd_u_w", "mpd_u_b"))
                a = _safe_clamp(self._linear_bank(z, "mpd_a_w", "mpd_a_b"))
                v = _safe_clamp(self._linear_bank(z, "mpd_v_w", "mpd_v_b"))
                eps = _positive_eps(self.mpd_eps_raw.to(dtype=z.dtype), MIN_PDIV_EPS)
                parts.append(_safe_clamp(u * (a / torch.sqrt(v * v + eps))) * gate)

        feats = torch.cat(parts, dim=-1)  # (B, num_symbolic_terms)
        if self.kan_channel is not None and float(self.kan_mask.item()) > 0.0:
            kan_out = self.kan_channel(z)
        else:
            kan_out = torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
        return feats, kan_out

    def forward(self, x: Tensor) -> Tensor:
        squeeze = x.ndim == 1
        feats, kan_out = self.evaluate_channels(x)
        eff_alpha = self.alpha.to(dtype=feats.dtype) * self.alpha_mask.to(dtype=feats.dtype)
        eff_bias = (self.bias * self.bias_mask).to(dtype=feats.dtype)
        eff_kan = (self.alpha_kan * self.kan_mask).to(dtype=feats.dtype)
        out = (feats * eff_alpha.unsqueeze(0)).sum(dim=-1) + eff_kan * kan_out + eff_bias
        if self.out_clip is not None:
            out = torch.clamp(out, min=self.out_clip[0], max=self.out_clip[1])
        return out.squeeze(0) if squeeze else out

    def mdl_penalty(
        self,
        *,
        l1_weight: float = 1e-3,
        l0_weight: float = 2e-3,
        l0_tau: float = 0.05,
        inner_l1_weight: float = 5e-4,
    ) -> Tensor:
        """MDL bit-cost weighted L1 + smooth L0 sparsity penalty over symbolic terms & KAN fallback."""
        eff_alpha = self.alpha * self.alpha_mask
        costs = self.mdl_costs
        l1_sym = (costs * eff_alpha.abs()).sum()
        l0_sym = (costs * (eff_alpha * eff_alpha) / (eff_alpha * eff_alpha + l0_tau * l0_tau)).sum()

        # Higher MDL bit-cost (3.5) on KAN fallback so network prefers closed-form symbolic terms
        eff_kan = self.alpha_kan * self.kan_mask
        kan_coeff_l1 = (
            self.kan_channel.coeffs.abs().mean()
            if self.kan_channel is not None and float(self.kan_mask.item()) > 0.0
            else torch.tensor(0.0, device=eff_alpha.device, dtype=eff_alpha.dtype)
        )
        l1_kan = 3.5 * eff_kan.abs() * (1.0 + kan_coeff_l1)
        l0_kan = 3.5 * (eff_kan * eff_kan) / (eff_kan * eff_kan + l0_tau * l0_tau)

        inner_l1 = torch.tensor(0.0, device=eff_alpha.device, dtype=eff_alpha.dtype)
        for pname in self._inner_param_names:
            inner_l1 = inner_l1 + self._masked(pname).abs().sum()

        return (
            float(l1_weight) * (l1_sym + l1_kan)
            + float(l0_weight) * (l0_sym + l0_kan)
            + float(inner_l1_weight) * inner_l1
        )

    def active_term_indices(self) -> list[int]:
        """Return indices of active (non-zeroed) symbolic terms."""
        indices: list[int] = []
        for idx in range(self.num_symbolic_terms):
            if float(self.alpha_mask[idx].item()) > 0.0 and abs(float(self.alpha[idx].item())) > 1e-9:
                indices.append(idx)
        return indices

    def active_term_count(self) -> int:
        """Total count of active terms (symbolic terms + 1 if KAN fallback is active)."""
        count = len(self.active_term_indices())
        if self.kan_channel is not None and float(self.kan_mask.item()) > 0.0 and abs(float(self.alpha_kan.item())) > 1e-9:
            count += 1
        return count

    @torch.no_grad()
    def apply_masks_to_params(self) -> None:
        """Enforce exact 0.0 on all hard-zeroed parameters."""
        self.alpha.data.mul_(self.alpha_mask)
        self.bias.data.mul_(self.bias_mask)
        self.alpha_kan.data.mul_(self.kan_mask)
        if self.kan_channel is not None:
            if float(self.kan_mask.item()) == 0.0:
                self.kan_channel.coeffs.data.zero_()
                self.kan_channel.edge_mask.zero_()
            else:
                self.kan_channel.coeffs.data.mul_(self.kan_channel.edge_mask.unsqueeze(-1))
        for pname in self._inner_param_names:
            param = getattr(self, pname)
            mask = getattr(self, f"{pname}_mask")
            param.data.mul_(mask)

    @torch.no_grad()
    def apply_masks_to_grads(self) -> None:
        """Zero out gradients on all hard-zeroed parameters during post-prune polish."""
        if self.alpha.grad is not None:
            self.alpha.grad.mul_(self.alpha_mask)
        if self.bias.grad is not None:
            self.bias.grad.mul_(self.bias_mask)
        if self.alpha_kan.grad is not None:
            self.alpha_kan.grad.mul_(self.kan_mask)
        if self.kan_channel is not None and self.kan_channel.coeffs.grad is not None:
            self.kan_channel.coeffs.grad.mul_(self.kan_channel.edge_mask.unsqueeze(-1) * self.kan_mask)
        for pname in self._inner_param_names:
            param = getattr(self, pname)
            mask = getattr(self, f"{pname}_mask")
            if param.grad is not None:
                param.grad.mul_(mask)

    @torch.no_grad()
    def hard_zero_prune(
        self,
        x_calib: Tensor,
        y_calib: Tensor | None = None,
        *,
        max_terms: int = 5,
        weight_tol: float = 1e-2,
        inner_tol: float = 4e-2,
        contrib_tol: float = 1e-3,
        kan_mse_margin: float = 1.05,
    ) -> dict[str, object]:
        """#38 Hard-zeroing pruning: collapse network strictly to <= max_terms active symbolic terms."""
        if max_terms < 1:
            raise ValueError("max_terms must be >= 1")
        was_training = self.training
        self.eval()
        # Ensure coupling gate is active when inspecting full trained model
        if float(self.coupling_gate.item()) == 0.0:
            self.set_curriculum_progress(1.0)

        before_count = self.active_term_count()
        x_c = x_calib.to(device=self.alpha.device, dtype=torch.float32)
        y_c = y_calib.to(device=self.alpha.device, dtype=torch.float32).reshape(-1) if y_calib is not None else None

        # Step 1: Hard-zero small inner weights and biases to simplify symbolic sub-expressions.
        for pname in self._inner_param_names:
            param = getattr(self, pname)
            mask = getattr(self, f"{pname}_mask")
            if pname.endswith("_w"):
                # Keep entries >= inner_tol, but always preserve max-magnitude entry in each row if row is non-empty
                for r in range(param.shape[0]):
                    row_abs = param.data[r].abs() * mask[r]
                    max_val = float(row_abs.max().item())
                    if max_val < 1e-9:
                        mask[r].zero_()
                    else:
                        new_m = (row_abs >= inner_tol).to(mask.dtype)
                        if float(new_m.sum().item()) == 0.0:
                            best_j = int(row_abs.argmax().item())
                            new_m[best_j] = 1.0
                        mask[r].copy_(new_m)
            else:
                new_m = (param.data.abs() >= inner_tol).to(mask.dtype)
                mask.mul_(new_m)
        self.apply_masks_to_params()

        # Step 2: Compute empirical channel contributions on calibration batch.
        feats, kan_out = self.evaluate_channels(x_c)
        eff_alpha = self.alpha.data * self.alpha_mask
        rms_feats = torch.sqrt((feats * feats).mean(dim=0) + 1e-12)
        contribs = eff_alpha.abs() * rms_feats

        # Threshold tiny channels
        for idx in range(self.num_symbolic_terms):
            if abs(float(eff_alpha[idx].item())) < weight_tol or float(contribs[idx].item()) < contrib_tol:
                self.alpha_mask[idx] = 0.0

        # Check bias threshold
        if abs(float(self.bias.data.item())) < weight_tol * 0.5:
            self.bias_mask.zero_()

        # Check KAN threshold
        if self.kan_channel is not None and float(self.kan_mask.item()) > 0.0:
            kan_rms = float(torch.sqrt((kan_out * kan_out).mean() + 1e-12).item())
            kan_contrib = abs(float(self.alpha_kan.data.item())) * kan_rms
            if abs(float(self.alpha_kan.data.item())) < weight_tol or kan_contrib < contrib_tol:
                self.kan_mask.zero_()

        # Guard: never prune down to 0 terms if any term existed; restore top contributor if all zeroed.
        if self.active_term_count() == 0:
            best_idx = int(contribs.argmax().item())
            self.alpha_mask[best_idx] = 1.0
            if abs(float(self.alpha.data[best_idx].item())) < 1e-6:
                self.alpha.data[best_idx] = 1e-2

        self.apply_masks_to_params()

        # Step 3: Check whether dropping KAN keeps MSE within kan_mse_margin (prefer pure symbolic!)
        if y_c is not None and self.kan_channel is not None and float(self.kan_mask.item()) > 0.0:
            if len(self.active_term_indices()) >= 1:
                mse_with_kan = float(F.mse_loss(self.forward(x_c), y_c).item())
                self.kan_mask.zero_()
                mse_no_kan = float(F.mse_loss(self.forward(x_c), y_c).item())
                if mse_no_kan > max(mse_with_kan * kan_mse_margin, mse_with_kan + 1e-4):
                    self.kan_mask.fill_(1.0)
                else:
                    self.apply_masks_to_params()

        # Step 4: Greedy backward elimination down to <= max_terms, continuing further if BIC/MDL improves.
        def _active_mdl_cost() -> float:
            total = sum(self.term_meta[i].mdl_cost for i in self.active_term_indices())
            if (
                self.kan_channel is not None
                and float(self.kan_mask.item()) > 0.0
                and abs(float(self.alpha_kan.data.item())) > 1e-9
            ):
                total += 3.5
            return total

        def _bic_score(mse_val: float, mdl_cost: float, n_obs: int) -> float:
            return float(n_obs) * math.log(max(mse_val, 1e-10)) + 1.5 * mdl_cost * math.log(max(n_obs, 2))

        best_sparse_masks: tuple[Tensor, Tensor, Tensor] | None = None
        best_sparse_bic = float("inf")
        n_obs = int(x_c.shape[0])

        while self.active_term_count() > 1:
            cur_count = self.active_term_count()
            if y_c is not None and cur_count <= max_terms:
                cur_mse = float(F.mse_loss(self.forward(x_c), y_c).item())
                cur_bic = _bic_score(cur_mse, _active_mdl_cost(), n_obs)
                if cur_bic < best_sparse_bic:
                    best_sparse_bic = cur_bic
                    best_sparse_masks = (
                        self.alpha_mask.clone(),
                        self.bias_mask.clone(),
                        self.kan_mask.clone(),
                    )

            active_syms = self.active_term_indices()
            kan_active = (
                self.kan_channel is not None
                and float(self.kan_mask.item()) > 0.0
                and abs(float(self.alpha_kan.data.item())) > 1e-9
            )
            if y_c is not None:
                best_candidate: tuple[str, int] | None = None
                best_cand_bic = float("inf")
                for idx in active_syms:
                    self.alpha_mask[idx] = 0.0
                    cand_mse = float(F.mse_loss(self.forward(x_c), y_c).item())
                    cand_bic = _bic_score(cand_mse, _active_mdl_cost(), n_obs)
                    if cand_bic < best_cand_bic:
                        best_cand_bic = cand_bic
                        best_candidate = ("sym", idx)
                    self.alpha_mask[idx] = 1.0
                if kan_active:
                    self.kan_mask.zero_()
                    cand_mse = float(F.mse_loss(self.forward(x_c), y_c).item())
                    cand_bic = _bic_score(cand_mse, _active_mdl_cost(), n_obs)
                    if cand_bic < best_cand_bic:
                        best_cand_bic = cand_bic
                        best_candidate = ("kan", -1)
                    self.kan_mask.fill_(1.0)
                assert best_candidate is not None
                if cur_count <= max_terms and best_cand_bic > best_sparse_bic + 1e-6:
                    # Stopping early: further pruning hurts BIC/MDL
                    break
                if best_candidate[0] == "kan":
                    self.kan_mask.zero_()
                else:
                    self.alpha_mask[best_candidate[1]] = 0.0
            else:
                if cur_count <= max_terms:
                    break
                worst_idx = min(active_syms, key=lambda idx: float(contribs[idx].item()))
                self.alpha_mask[worst_idx] = 0.0
            self.apply_masks_to_params()

        if y_c is not None and self.active_term_count() <= max_terms:
            cur_mse = float(F.mse_loss(self.forward(x_c), y_c).item())
            cur_bic = _bic_score(cur_mse, _active_mdl_cost(), n_obs)
            if cur_bic < best_sparse_bic:
                best_sparse_bic = cur_bic
                best_sparse_masks = (
                    self.alpha_mask.clone(),
                    self.bias_mask.clone(),
                    self.kan_mask.clone(),
                )
            if best_sparse_masks is not None:
                self.alpha_mask.copy_(best_sparse_masks[0])
                self.bias_mask.copy_(best_sparse_masks[1])
                self.kan_mask.copy_(best_sparse_masks[2])
                self.apply_masks_to_params()

        after_count = self.active_term_count()
        self.train(was_training)
        return {
            "active_terms_before": before_count,
            "active_terms_after": after_count,
            "max_terms": int(max_terms),
            "kan_active": bool(
                self.kan_channel is not None
                and float(self.kan_mask.item()) > 0.0
                and abs(float(self.alpha_kan.data.item())) > 1e-9
            ),
            "surviving_term_names": [self.term_meta[i].name for i in self.active_term_indices()],
        }


def _polish_sparse_net(
    net: SafeHeteroFormulaNet,
    xt: Tensor,
    yt: Tensor,
    xv: Tensor,
    yv: Tensor,
    *,
    steps: int,
    lr: float,
    use_lbfgs: bool = True,
) -> float:
    """Fine-tune only unmasked surviving weights while keeping pruned weights strictly 0.0."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    for s in range(max(steps, 1)):
        prog = s / float(max(steps - 1, 1))
        lr_now = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(net(xt), yt)
        if not torch.isfinite(loss):
            break
        loss.backward()
        net.apply_masks_to_grads()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        net.apply_masks_to_params()
        if s % 5 == 0 or s == steps - 1:
            with torch.no_grad():
                v_mse = float(F.mse_loss(net(xv), yv).item())
                if math.isfinite(v_mse) and v_mse < best_val:
                    best_val = v_mse
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.apply_masks_to_params()

    if use_lbfgs:
        # Optional brief second-order polish strictly on the sparse unmasked manifold with rollback guard
        lbfgs = torch.optim.LBFGS(
            net.parameters(),
            lr=0.8,
            max_iter=15,
            line_search_fn="strong_wolfe",
        )

        def _closure() -> Tensor:
            lbfgs.zero_grad(set_to_none=True)
            loss_val = F.mse_loss(net(xt), yt)
            if torch.isfinite(loss_val):
                loss_val.backward()
                net.apply_masks_to_grads()
            return loss_val

        try:
            lbfgs.step(_closure)
            net.apply_masks_to_params()
            with torch.no_grad():
                v_mse = float(F.mse_loss(net(xv), yv).item())
                if math.isfinite(v_mse) and v_mse < best_val:
                    best_val = v_mse
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    net.load_state_dict(best_state)
                    net.apply_masks_to_params()
        except Exception:
            net.load_state_dict(best_state)
            net.apply_masks_to_params()

    return best_val


def fit_safe_hetero_formula(
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    *,
    feature_names: Sequence[str] | None = None,
    out_clip: tuple[float, float] | None = None,
    steps: int = 350,
    lr: float = 0.03,
    mdl_l1: float = 1.2e-3,
    mdl_l0: float = 2.0e-3,
    inner_l1: float = 5e-4,
    max_terms: int = 5,
    curriculum_unlock_fraction: float = 0.30,
    target_mse: float | None = None,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, object]:
    """Train SafeHeteroFormulaNet end-to-end with 30%/70% progressive unlock, MDL sparsity, #38 hard-zeroing, and polish."""
    dev = torch.device(device)
    xt = x_train.to(device=dev, dtype=torch.float32)
    yt = y_train.to(device=dev, dtype=torch.float32).reshape(-1)
    xv = x_val.to(device=dev, dtype=torch.float32)
    yv = y_val.to(device=dev, dtype=torch.float32).reshape(-1)

    net = SafeHeteroFormulaNet(
        in_features=xt.shape[-1],
        feature_names=feature_names,
        out_clip=out_clip,
        curriculum_unlock_fraction=curriculum_unlock_fraction,
        seed=seed,
    ).to(dev)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    unlock_step = int(steps * curriculum_unlock_fraction)
    prune_step = max(int(steps * 0.72), unlock_step + 15)
    prune_step = min(prune_step, max(steps - 20, 1))

    t0 = perf_counter()
    steps_to_target: int | None = None
    wall_to_target: float | None = None
    has_nan = False
    prune_report: dict[str, object] | None = None
    pruned = False
    unlocked_once = False
    best_val_mse = float("inf")
    best_state: dict[str, Tensor] | None = None

    for step in range(steps):
        progress = step / float(max(steps - 1, 1))
        net.set_curriculum_progress(progress)

        # At exact 30% unlock transition: refresh optimizer & gently damp skeleton dominance so coupling
        # terms can compete cleanly on the stabilized manifold without early NaN explosions.
        if (not unlocked_once) and net.coupling_unlocked:
            unlocked_once = True
            with torch.no_grad():
                # Mildly shrink skeleton/KAN alphas by 0.65x and warm-seed coupling alphas so they get clean grads
                skel_mask = 1.0 - net.is_coupling_mask
                net.alpha.data.mul_(1.0 - 0.35 * skel_mask)
                net.alpha_kan.data.mul_(0.5)
                # Give coupling channels non-vanishing initial scale proportional to target std
                y_std = max(float(yt.std().item()), 0.1)
                feats_u, _ = net.evaluate_channels(xt)
                for meta in net.term_meta:
                    if meta.is_coupling:
                        col = feats_u[:, meta.index]
                        col_std = float(col.std().item())
                        if col_std > 1e-4:
                            corr = float(((col - col.mean()) * (yt - yt.mean())).mean().item()) / (col_std * y_std + 1e-6)
                            net.alpha.data[meta.index] = max(-1.5, min(1.5, corr * y_std / (col_std + 0.1)))
            optimizer = torch.optim.Adam(net.parameters(), lr=lr)

        if not pruned:
            if not unlocked_once:
                lr_now = lr * 0.7
            else:
                phase2_prog = (step - unlock_step) / float(max(prune_step - unlock_step, 1))
                lr_now = lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(phase2_prog, 1.0))))
        else:
            polish_prog = (step - prune_step) / float(max(steps - prune_step, 1))
            lr_now = lr * 0.5 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * polish_prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        pred = net(xt)
        mse = F.mse_loss(pred, yt)
        if pruned:
            mdl_scale = 0.02
        elif not unlocked_once:
            mdl_scale = 0.15
        else:
            mdl_scale = min(1.0, (step - unlock_step) / float(max(int(steps * 0.2), 1)))
        loss = mse + mdl_scale * net.mdl_penalty(
            l1_weight=mdl_l1,
            l0_weight=mdl_l0,
            inner_l1_weight=inner_l1,
        )
        if not torch.isfinite(loss):
            has_nan = True
            break
        loss.backward()
        if pruned:
            net.apply_masks_to_grads()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optimizer.step()
        if pruned:
            net.apply_masks_to_params()

        # Trigger #38 hard-zeroing pruning + BIC/MDL single-family competition at prune_step
        if (not pruned) and step == prune_step:
            pre_prune_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            # Candidate A: direct BIC backward elimination from full network
            prune_report_a = net.hard_zero_prune(
                xv,
                yv,
                max_terms=max_terms,
                weight_tol=1e-2,
                inner_tol=3e-2,
            )
            val_a = _polish_sparse_net(net, xt, yt, xv, yv, steps=max(20, (steps - prune_step) // 2), lr=lr * 0.5)
            state_a = {k: v.detach().clone() for k, v in net.state_dict().items()}
            cost_a = sum(net.term_meta[i].mdl_cost for i in net.active_term_indices()) + (
                3.5 if float(net.kan_mask.item()) > 0.0 else 0.0
            )
            n_val = int(xv.shape[0])
            bic_a = n_val * math.log(max(val_a, 1e-10)) + 1.5 * cost_a * math.log(max(n_val, 2))

            # Candidate B: test best 1-term representative from each coupling family under BIC!
            net.load_state_dict(pre_prune_state)
            with torch.no_grad():
                feats_v, _ = net.evaluate_channels(xv)
                yv_c = yv - yv.mean()
                yv_norm = float(torch.sqrt((yv_c * yv_c).mean() + 1e-12).item())
                best_per_family: dict[str, tuple[float, int]] = {}
                for meta in net.term_meta:
                    if meta.is_coupling:
                        fv = feats_v[:, meta.index]
                        fv_c = fv - fv.mean()
                        fv_norm = float(torch.sqrt((fv_c * fv_c).mean() + 1e-12).item())
                        corr = abs(float((fv_c * yv_c).mean().item()) / (fv_norm * yv_norm + 1e-8))
                        prev = best_per_family.get(meta.family)
                        if prev is None or corr > prev[0]:
                            best_per_family[meta.family] = (corr, meta.index)

            best_state_cand = state_a
            best_bic_cand = bic_a
            best_report_cand = prune_report_a

            single_polish_steps = max(55, steps - prune_step)
            for _, (_, cpl_idx) in sorted(best_per_family.items()):
                net.load_state_dict(pre_prune_state)
                with torch.no_grad():
                    net.alpha_mask.zero_()
                    net.alpha_mask[cpl_idx] = 1.0
                    net.kan_mask.zero_()
                    net.bias_mask.fill_(1.0)
                    # Reset inner masks for this single candidate before polishing so it can adapt cleanly
                    for pname in net._inner_param_names:
                        getattr(net, f"{pname}_mask").fill_(1.0)
                    if abs(float(net.alpha.data[cpl_idx].item())) < 0.2:
                        net.alpha.data[cpl_idx] = 1.0
                    net.apply_masks_to_params()
                _polish_sparse_net(net, xt, yt, xv, yv, steps=single_polish_steps, lr=lr * 1.1)
                rep_b = net.hard_zero_prune(xv, yv, max_terms=max_terms, weight_tol=1e-2, inner_tol=3e-2)
                val_b = _polish_sparse_net(net, xt, yt, xv, yv, steps=30, lr=lr * 0.4)
                cost_b = sum(net.term_meta[i].mdl_cost for i in net.active_term_indices())
                bic_b = n_val * math.log(max(val_b, 1e-10)) + 1.5 * cost_b * math.log(max(n_val, 2))
                if bic_b < best_bic_cand:
                    best_bic_cand = bic_b
                    best_state_cand = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    best_report_cand = rep_b

            net.load_state_dict(best_state_cand)
            net.apply_masks_to_params()
            prune_report = best_report_cand
            pruned = True
            optimizer = torch.optim.Adam(net.parameters(), lr=lr * 0.4)

        if step % 5 == 0 or step == steps - 1 or step == prune_step:
            with torch.no_grad():
                v_pred = net(xv)
                v_mse = float(F.mse_loss(v_pred, yv).item())
                if not math.isfinite(v_mse):
                    has_nan = True
                    break
                if target_mse is not None and steps_to_target is None and v_mse <= target_mse:
                    steps_to_target = step + 1
                    wall_to_target = perf_counter() - t0
                if pruned and v_mse < best_val_mse:
                    best_val_mse = v_mse
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    if not pruned:
        prune_report = net.hard_zero_prune(xv, yv, max_terms=max_terms)
    elif best_state is not None:
        net.load_state_dict(best_state)
        net.apply_masks_to_params()

    if net.active_term_count() > max_terms:
        prune_report = net.hard_zero_prune(xv, yv, max_terms=max_terms)

    total_wall = perf_counter() - t0
    net.eval()
    return {
        "model": net,
        "train_wall_seconds": float(total_wall),
        "steps_executed": int(steps),
        "steps_to_target": steps_to_target,
        "wall_to_target": wall_to_target,
        "has_nan": has_nan,
        "prune_report": prune_report,
        "active_terms": net.active_term_count(),
    }


__all__ = [
    "CompactBSplineKANChannel",
    "MIN_PDIV_EPS",
    "MIN_SOFTCLIP_SCALE",
    "MIN_UNARY_EPS",
    "SAFE_VALUE_LIMIT",
    "SafeHeteroFormulaNet",
    "TermMetadata",
    "bspline_basis_deg2",
    "fit_safe_hetero_formula",
]
