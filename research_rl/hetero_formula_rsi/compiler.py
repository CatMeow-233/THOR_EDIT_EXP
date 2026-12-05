"""FormulaCompiler: freeze pruned SafeHeteroFormulaNet into zero-nn.Module-overhead explicit closures & readable math strings.

Guarantees:
  - Extracts ONLY active non-zeroed terms (strictly <= max_terms, default 5).
  - Zero `nn.Module` dispatch, zero Parameter traversal, zero hooks, zero dead-channel evaluation.
  - Mandatory equivalence check: `max_abs_err < 1e-6` between sparse `SafeHeteroFormulaNet` and compiled closure.
  - Microsecond latency benchmarking: `compiled_us` vs `hetero_net_us` vs `online_mlp_us`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Callable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .hetero_net import (
    MIN_PDIV_EPS,
    MIN_SOFTCLIP_SCALE,
    MIN_UNARY_EPS,
    SAFE_VALUE_LIMIT,
    SafeHeteroFormulaNet,
    bspline_basis_deg2,
)


def _format_linear_expr(
    weights: tuple[tuple[int, float], ...],
    bias: float,
    feature_names: tuple[str, ...],
    *,
    prec: int = 4,
) -> str:
    """Format an affine combination sum_j w_j * x_j + b cleanly."""
    parts: list[str] = []
    for j, w in weights:
        if abs(w) < 1e-9:
            continue
        name = feature_names[j]
        sign = "-" if w < 0 else "+"
        mag = abs(w)
        if abs(mag - 1.0) < 1e-4:
            term = name
        else:
            term = f"{mag:.{prec}f} * {name}"
        if not parts:
            parts.append(f"-{term}" if sign == "-" else term)
        else:
            parts.append(f" {sign} {term}")
    if abs(bias) >= 1e-9 or not parts:
        sign = "-" if bias < 0 else "+"
        mag = abs(bias)
        if not parts:
            parts.append(f"-{mag:.{prec}f}" if sign == "-" else f"{mag:.{prec}f}")
        else:
            parts.append(f" {sign} {mag:.{prec}f}")
    return "".join(parts)


def _wrap_parens(expr: str) -> str:
    if " + " in expr or " - " in expr or expr.startswith("-"):
        return f"({expr})"
    return expr


def _eval_linear_tensor(z: Tensor, pairs: tuple[tuple[int, float], ...], bias: float) -> Tensor:
    acc: Tensor | None = None
    for j, w in pairs:
        term = z[:, j] * w
        acc = term if acc is None else (acc + term)
    if acc is None:
        return torch.full((z.shape[0],), bias, dtype=z.dtype, device=z.device)
    if bias != 0.0:
        acc = acc + bias
    return acc


def _eval_linear_scalar(z: tuple[float, ...], pairs: tuple[tuple[int, float], ...], bias: float) -> float:
    acc = bias
    for j, w in pairs:
        acc += w * z[j]
    return acc


def _clamp_scalar(v: float, limit: float = SAFE_VALUE_LIMIT) -> float:
    if v > limit:
        return limit
    if v < -limit:
        return -limit
    return v


def _bspline_deg2_scalar(val: float, knots: tuple[float, ...], coeffs: tuple[float, ...]) -> float:
    lo = knots[2]
    hi = knots[-3]
    xc = hi if val > hi else (lo if val < lo else val)
    k = len(knots)
    b = [0.0] * (k - 1)
    for i in range(k - 1):
        if knots[i] <= xc < knots[i + 1]:
            b[i] = 1.0
    if xc >= hi - 1e-7 and (k - 4) >= 0:
        b[k - 4] = 1.0
    for deg in (1, 2):
        n_b = k - deg - 1
        nb = [0.0] * n_b
        for i in range(n_b):
            d1 = knots[i + deg] - knots[i]
            d2 = knots[i + deg + 1] - knots[i + 1]
            left = ((xc - knots[i]) / d1) * b[i] if d1 > 1e-8 else 0.0
            right = ((knots[i + deg + 1] - xc) / d2) * b[i + 1] if d2 > 1e-8 else 0.0
            nb[i] = left + right
        b = nb
    return sum(c * bi for c, bi in zip(coeffs, b))


@dataclass(frozen=True)
class CompiledFormula:
    """Zero-nn.Module-overhead frozen mathematical closure compiled from a pruned SafeHeteroFormulaNet."""

    expression: str
    feature_names: tuple[str, ...]
    active_term_count: int
    term_descriptions: tuple[str, ...]
    uses_kan_fallback: bool
    out_clip: tuple[float, float] | None
    _tensor_fn: Callable[[Tensor], Tensor]
    _scalar_fn: Callable[[Sequence[float]], float]

    def __call__(self, x: Tensor) -> Tensor:
        """Evaluate compiled formula on a 1D `(D,)` or 2D `(B, D)` tensor with zero nn.Module overhead."""
        return self._tensor_fn(x)

    def eval_scalar(self, values: Sequence[float]) -> float:
        """Pure-Python scalar evaluation path for ultra-low-latency single-sample scoring."""
        return self._scalar_fn(values)

    def call_named(self, **kwargs: Tensor | float) -> Tensor | float:
        """Evaluate compiled formula by keyword feature names (e.g. `p=..., r=..., H=..., A_hat=...`)."""
        ordered = [kwargs[name] for name in self.feature_names]
        if all(isinstance(v, (int, float)) for v in ordered):
            return self._scalar_fn([float(v) for v in ordered])
        tensors = [torch.as_tensor(v, dtype=torch.float32) for v in ordered]
        ref = next(t for t in tensors if t.ndim > 0) if any(t.ndim > 0 for t in tensors) else tensors[0]
        bcast = [t.expand_as(ref) if t.ndim == 0 else t for t in tensors]
        stacked = torch.stack(bcast, dim=-1)
        return self._tensor_fn(stacked)

    def to_metadata_dict(self) -> dict[str, object]:
        return {
            "expression": self.expression,
            "feature_names": list(self.feature_names),
            "active_term_count": int(self.active_term_count),
            "term_descriptions": list(self.term_descriptions),
            "uses_kan_fallback": bool(self.uses_kan_fallback),
            "out_clip": list(self.out_clip) if self.out_clip is not None else None,
        }


class FormulaCompiler:
    """Compiles a pruned SafeHeteroFormulaNet into a pure tensor/scalar closure + math formula string."""

    @staticmethod
    @torch.no_grad()
    def compile(
        net: SafeHeteroFormulaNet,
        *,
        max_terms: int | None = 5,
        precision: int = 4,
    ) -> CompiledFormula:
        """Compile only active non-zeroed terms into a standalone closure with zero nn.Module references."""
        was_training = net.training
        net.eval()
        active_count = net.active_term_count()
        if max_terms is not None and active_count > max_terms:
            net.train(was_training)
            raise ValueError(
                f"Cannot compile SafeHeteroFormulaNet with {active_count} active terms > max_terms={max_terms}. "
                "Call net.hard_zero_prune(x_calib, y_calib, max_terms=max_terms) first."
            )

        feature_names = tuple(net.feature_names)
        in_features = int(net.in_features)
        centers = tuple(float(v) for v in net.input_center.detach().cpu().tolist())
        scales = tuple(float(v) for v in net.input_scale.detach().cpu().tolist())
        is_identity_norm = all(abs(c) < 1e-12 for c in centers) and all(abs(s - 1.0) < 1e-12 for s in scales)
        input_clip = net.input_clip
        out_clip = net.out_clip
        gate = float(net.coupling_gate.item())

        eff_bias = float((net.bias * net.bias_mask).item())
        eff_alpha = (net.alpha.detach().cpu() * net.alpha_mask.detach().cpu()).tolist()

        def _extract_pairs(w_tensor: Tensor, w_mask: Tensor, row: int) -> tuple[tuple[int, float], ...]:
            vals = (w_tensor[row].detach().cpu() * w_mask[row].detach().cpu()).tolist()
            return tuple((j, float(v)) for j, v in enumerate(vals) if abs(float(v)) > 0.0)

        def _extract_bias(b_tensor: Tensor, b_mask: Tensor, row: int) -> float:
            return float((b_tensor[row].detach().cpu() * b_mask[row].detach().cpu()).item())

        def _extract_pos_eps(raw_tensor: Tensor, row: int, min_eps: float) -> float:
            val = float(F.softplus(raw_tensor[row].detach().cpu()).item()) + float(min_eps)
            return val

        # Build family start offsets in term_meta
        offsets: dict[str, int] = {}
        cursor = 0
        for fam in ("id", "slog", "ssqrt", "tanh", "softclip", "mul", "pdiv", "pdiv_log_quad", "mul_tanh_pdiv", "mul_pdiv"):
            offsets[fam] = cursor
            cursor += net.counts[fam]

        # Extract pure-Python compiled operations list
        ops: list[tuple] = []
        term_descriptions: list[str] = []
        expr_pieces: list[tuple[float, str]] = []

        for meta in net.term_meta:
            a = float(eff_alpha[meta.index])
            if float(net.alpha_mask[meta.index].item()) == 0.0 or abs(a) <= 1e-9:
                continue
            if meta.is_coupling and gate == 0.0:
                continue
            row = meta.index - offsets[meta.family]
            fam = meta.family

            if fam == "id":
                ops.append(("id", a, row))
                term_str = feature_names[row]
                expr_pieces.append((a, term_str))
                term_descriptions.append(f"{a:+.{precision}f} * {term_str}")

            elif fam == "slog":
                pairs = _extract_pairs(net.slog_w, net.slog_w_mask, row)
                b = _extract_bias(net.slog_b, net.slog_b_mask, row)
                eps = _extract_pos_eps(net.slog_eps_raw, row, MIN_UNARY_EPS)
                ops.append(("slog", a, pairs, b, eps))
                u_str = _format_linear_expr(pairs, b, feature_names, prec=precision)
                term_str = f"log(|{u_str}| + {eps:.{precision}f})"
                expr_pieces.append((a, term_str))
                term_descriptions.append(f"{a:+.{precision}f} * {term_str}")

            elif fam == "ssqrt":
                pairs = _extract_pairs(net.ssqrt_w, net.ssqrt_w_mask, row)
                b = _extract_bias(net.ssqrt_b, net.ssqrt_b_mask, row)
                eps = _extract_pos_eps(net.ssqrt_eps_raw, row, MIN_UNARY_EPS)
                ops.append(("ssqrt", a, pairs, b, eps))
                u_str = _format_linear_expr(pairs, b, feature_names, prec=precision)
                term_str = f"sqrt(|{u_str}| + {eps:.{precision}f})"
                expr_pieces.append((a, term_str))
                term_descriptions.append(f"{a:+.{precision}f} * {term_str}")

            elif fam == "tanh":
                pairs = _extract_pairs(net.tanh_w, net.tanh_w_mask, row)
                b = _extract_bias(net.tanh_b, net.tanh_b_mask, row)
                ops.append(("tanh", a, pairs, b))
                u_str = _format_linear_expr(pairs, b, feature_names, prec=precision)
                term_str = f"tanh({u_str})"
                expr_pieces.append((a, term_str))
                term_descriptions.append(f"{a:+.{precision}f} * {term_str}")

            elif fam == "softclip":
                pairs = _extract_pairs(net.softclip_w, net.softclip_w_mask, row)
                b = _extract_bias(net.softclip_b, net.softclip_b_mask, row)
                c = _extract_pos_eps(net.softclip_c_raw, row, MIN_SOFTCLIP_SCALE)
                ops.append(("softclip", a, pairs, b, c))
                u_str = _format_linear_expr(pairs, b, feature_names, prec=precision)
                term_str = f"softclip({u_str}, {c:.{precision}f})"
                expr_pieces.append((a, term_str))
                term_descriptions.append(f"{a:+.{precision}f} * {term_str}")

            elif fam == "mul":
                up = _extract_pairs(net.mul_u_w, net.mul_u_w_mask, row)
                ub = _extract_bias(net.mul_u_b, net.mul_u_b_mask, row)
                vp = _extract_pairs(net.mul_v_w, net.mul_v_w_mask, row)
                vb = _extract_bias(net.mul_v_b, net.mul_v_b_mask, row)
                ops.append(("mul", a * gate, up, ub, vp, vb))
                u_str = _wrap_parens(_format_linear_expr(up, ub, feature_names, prec=precision))
                v_str = _wrap_parens(_format_linear_expr(vp, vb, feature_names, prec=precision))
                term_str = f"({u_str} * {v_str})"
                expr_pieces.append((a * gate, term_str))
                term_descriptions.append(f"{a * gate:+.{precision}f} * {term_str}")

            elif fam == "pdiv":
                up = _extract_pairs(net.pdiv_u_w, net.pdiv_u_w_mask, row)
                ub = _extract_bias(net.pdiv_u_b, net.pdiv_u_b_mask, row)
                vp = _extract_pairs(net.pdiv_v_w, net.pdiv_v_w_mask, row)
                vb = _extract_bias(net.pdiv_v_b, net.pdiv_v_b_mask, row)
                eps = _extract_pos_eps(net.pdiv_eps_raw, row, MIN_PDIV_EPS)
                ops.append(("pdiv", a * gate, up, ub, vp, vb, eps))
                u_str = _wrap_parens(_format_linear_expr(up, ub, feature_names, prec=precision))
                v_str = _wrap_parens(_format_linear_expr(vp, vb, feature_names, prec=precision))
                term_str = f"({u_str} / sqrt({v_str}^2 + {eps:.{precision}f}))"
                expr_pieces.append((a * gate, term_str))
                term_descriptions.append(f"{a * gate:+.{precision}f} * {term_str}")

            elif fam == "pdiv_log_quad":
                up = _extract_pairs(net.plq_u_w, net.plq_u_w_mask, row)
                ub = _extract_bias(net.plq_u_b, net.plq_u_b_mask, row)
                eps1 = _extract_pos_eps(net.plq_eps1_raw, row, MIN_UNARY_EPS)
                vp = _extract_pairs(net.plq_v_w, net.plq_v_w_mask, row)
                vb = _extract_bias(net.plq_v_b, net.plq_v_b_mask, row)
                eps2 = _extract_pos_eps(net.plq_eps2_raw, row, MIN_UNARY_EPS)
                ops.append(("pdiv_log_quad", a * gate, up, ub, eps1, vp, vb, eps2))
                u_str = _format_linear_expr(up, ub, feature_names, prec=precision)
                v_str = _wrap_parens(_format_linear_expr(vp, vb, feature_names, prec=precision))
                term_str = f"(log(|{u_str}| + {eps1:.{precision}f}) / ({v_str}^2 + {eps2:.{precision}f}))"
                expr_pieces.append((a * gate, term_str))
                term_descriptions.append(f"{a * gate:+.{precision}f} * {term_str}")

            elif fam == "mul_tanh_pdiv":
                up = _extract_pairs(net.mtp_u_w, net.mtp_u_w_mask, row)
                ub = _extract_bias(net.mtp_u_b, net.mtp_u_b_mask, row)
                s_val = _clamp_scalar(float(net.mtp_s[row].detach().cpu().item()))
                vp = _extract_pairs(net.mtp_v_w, net.mtp_v_w_mask, row)
                vb = _extract_bias(net.mtp_v_b, net.mtp_v_b_mask, row)
                eps = _extract_pos_eps(net.mtp_eps_raw, row, MIN_PDIV_EPS)
                ops.append(("mul_tanh_pdiv", a * gate, up, ub, s_val, vp, vb, eps))
                u_str = _wrap_parens(_format_linear_expr(up, ub, feature_names, prec=precision))
                v_str = _wrap_parens(_format_linear_expr(vp, vb, feature_names, prec=precision))
                term_str = f"({u_str} * tanh({s_val:.{precision}f} / sqrt({v_str}^2 + {eps:.{precision}f})))"
                expr_pieces.append((a * gate, term_str))
                term_descriptions.append(f"{a * gate:+.{precision}f} * {term_str}")

            elif fam == "mul_pdiv":
                up = _extract_pairs(net.mpd_u_w, net.mpd_u_w_mask, row)
                ub = _extract_bias(net.mpd_u_b, net.mpd_u_b_mask, row)
                ap = _extract_pairs(net.mpd_a_w, net.mpd_a_w_mask, row)
                ab = _extract_bias(net.mpd_a_b, net.mpd_a_b_mask, row)
                vp = _extract_pairs(net.mpd_v_w, net.mpd_v_w_mask, row)
                vb = _extract_bias(net.mpd_v_b, net.mpd_v_b_mask, row)
                eps = _extract_pos_eps(net.mpd_eps_raw, row, MIN_PDIV_EPS)
                ops.append(("mul_pdiv", a * gate, up, ub, ap, ab, vp, vb, eps))
                u_str = _wrap_parens(_format_linear_expr(up, ub, feature_names, prec=precision))
                a_str = _wrap_parens(_format_linear_expr(ap, ab, feature_names, prec=precision))
                v_str = _wrap_parens(_format_linear_expr(vp, vb, feature_names, prec=precision))
                term_str = f"({u_str} * ({a_str} / sqrt({v_str}^2 + {eps:.{precision}f})))"
                expr_pieces.append((a * gate, term_str))
                term_descriptions.append(f"{a * gate:+.{precision}f} * {term_str}")

        # Optional KAN fallback (only compiled if NOT hard-zeroed)
        uses_kan = False
        kan_alpha = float((net.alpha_kan * net.kan_mask).item())
        kan_knots_tuple: tuple[float, ...] = ()
        kan_knots_tensor: Tensor | None = None
        kan_edges: list[tuple[int, tuple[float, ...], Tensor]] = []
        if net.kan_channel is not None and float(net.kan_mask.item()) > 0.0 and abs(kan_alpha) > 1e-9:
            uses_kan = True
            kan_knots_tensor = net.kan_channel.knots.detach().cpu().clone()
            kan_knots_tuple = tuple(float(v) for v in kan_knots_tensor.tolist())
            for j in range(in_features):
                if float(net.kan_channel.edge_mask[j].item()) == 0.0:
                    continue
                c_t = net.kan_channel.coeffs[j].detach().cpu().clone()
                if float(c_t.abs().max().item()) > 0.0:
                    kan_edges.append((j, tuple(float(v) for v in c_t.tolist()), c_t))
            kan_names = ",".join(feature_names[j] for j, _, _ in kan_edges) or "0"
            expr_pieces.append((kan_alpha, f"BSplineKAN({kan_names})"))
            term_descriptions.append(f"{kan_alpha:+.{precision}f} * BSplineKAN({kan_names})")

        # Assemble readable expression string
        formatted_parts: list[str] = []
        for coeff, t_str in expr_pieces:
            sign = "-" if coeff < 0 else "+"
            mag = abs(coeff)
            piece = f"{mag:.{precision}f} * {t_str}"
            if not formatted_parts:
                formatted_parts.append(f"-{piece}" if sign == "-" else piece)
            else:
                formatted_parts.append(f" {sign} {piece}")
        if abs(eff_bias) > 1e-9 or not formatted_parts:
            sign = "-" if eff_bias < 0 else "+"
            mag = abs(eff_bias)
            if not formatted_parts:
                formatted_parts.append(f"-{mag:.{precision}f}" if sign == "-" else f"{mag:.{precision}f}")
            else:
                formatted_parts.append(f" {sign} {mag:.{precision}f}")
        body_expr = "".join(formatted_parts)
        if out_clip is not None:
            expression = f"clip({body_expr}, {out_clip[0]:.2f}, {out_clip[1]:.2f})"
        else:
            expression = body_expr

        ops_tuple = tuple(ops)
        kan_edges_tuple = tuple(kan_edges)
        center_t = None if is_identity_norm else torch.tensor(centers, dtype=torch.float32)
        scale_t = None if is_identity_norm else torch.tensor(scales, dtype=torch.float32)

        def _tensor_closure(x: Tensor) -> Tensor:
            squeeze = x.ndim == 1
            z = x.unsqueeze(0) if squeeze else x
            if not is_identity_norm:
                z = (z - center_t.to(dtype=z.dtype, device=z.device)) / scale_t.to(dtype=z.dtype, device=z.device)
            if input_clip is not None:
                z = torch.clamp(z, min=input_clip[0], max=input_clip[1])

            out = torch.full((z.shape[0],), eff_bias, dtype=z.dtype, device=z.device)
            for op in ops_tuple:
                kind = op[0]
                if kind == "id":
                    _, coeff, col = op
                    out = out + coeff * z[:, col]
                elif kind == "slog":
                    _, coeff, pairs, b, eps = op
                    u = torch.clamp(_eval_linear_tensor(z, pairs, b), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    out = out + coeff * torch.log(torch.abs(u) + eps)
                elif kind == "ssqrt":
                    _, coeff, pairs, b, eps = op
                    u = torch.clamp(_eval_linear_tensor(z, pairs, b), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    out = out + coeff * torch.sqrt(torch.abs(u) + eps)
                elif kind == "tanh":
                    _, coeff, pairs, b = op
                    u = torch.clamp(_eval_linear_tensor(z, pairs, b), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    out = out + coeff * torch.tanh(u)
                elif kind == "softclip":
                    _, coeff, pairs, b, c = op
                    u = torch.clamp(_eval_linear_tensor(z, pairs, b), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    out = out + coeff * (c * torch.tanh(u / c))
                elif kind == "mul":
                    _, coeff, up, ub, vp, vb = op
                    u = torch.clamp(_eval_linear_tensor(z, up, ub), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    v = torch.clamp(_eval_linear_tensor(z, vp, vb), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    out = out + coeff * torch.clamp(u * v, min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                elif kind == "pdiv":
                    _, coeff, up, ub, vp, vb, eps = op
                    u = torch.clamp(_eval_linear_tensor(z, up, ub), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    v = torch.clamp(_eval_linear_tensor(z, vp, vb), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    out = out + coeff * torch.clamp(u / torch.sqrt(v * v + eps), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                elif kind == "pdiv_log_quad":
                    _, coeff, up, ub, eps1, vp, vb, eps2 = op
                    u = torch.clamp(_eval_linear_tensor(z, up, ub), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    v = torch.clamp(_eval_linear_tensor(z, vp, vb), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    val = torch.log(torch.abs(u) + eps1) / (v * v + eps2)
                    out = out + coeff * torch.clamp(val, min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                elif kind == "mul_tanh_pdiv":
                    _, coeff, up, ub, s_val, vp, vb, eps = op
                    u = torch.clamp(_eval_linear_tensor(z, up, ub), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    v = torch.clamp(_eval_linear_tensor(z, vp, vb), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    inner = torch.clamp(s_val / torch.sqrt(v * v + eps), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    out = out + coeff * torch.clamp(u * torch.tanh(inner), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                elif kind == "mul_pdiv":
                    _, coeff, up, ub, ap, ab, vp, vb, eps = op
                    u = torch.clamp(_eval_linear_tensor(z, up, ub), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    av = torch.clamp(_eval_linear_tensor(z, ap, ab), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    v = torch.clamp(_eval_linear_tensor(z, vp, vb), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)
                    out = out + coeff * torch.clamp(u * (av / torch.sqrt(v * v + eps)), min=-SAFE_VALUE_LIMIT, max=SAFE_VALUE_LIMIT)

            if uses_kan and kan_knots_tensor is not None:
                kt = kan_knots_tensor.to(dtype=z.dtype, device=z.device)
                kan_acc = torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
                for j, _, c_t in kan_edges_tuple:
                    basis = bspline_basis_deg2(z[:, j], kt)
                    kan_acc = kan_acc + (basis * c_t.to(dtype=z.dtype, device=z.device)).sum(dim=-1)
                out = out + kan_alpha * kan_acc

            if out_clip is not None:
                out = torch.clamp(out, min=out_clip[0], max=out_clip[1])
            return out.squeeze(0) if squeeze else out

        def _scalar_closure(vals: Sequence[float]) -> float:
            if is_identity_norm:
                z_list = [float(v) for v in vals]
            else:
                z_list = [(float(vals[j]) - centers[j]) / scales[j] for j in range(in_features)]
            if input_clip is not None:
                lo_c, hi_c = input_clip
                z_list = [hi_c if v > hi_c else (lo_c if v < lo_c else v) for v in z_list]
            z_t = tuple(z_list)
            out = eff_bias
            for op in ops_tuple:
                kind = op[0]
                if kind == "id":
                    _, coeff, col = op
                    out += coeff * z_t[col]
                elif kind == "slog":
                    _, coeff, pairs, b, eps = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, pairs, b))
                    out += coeff * math.log(abs(u) + eps)
                elif kind == "ssqrt":
                    _, coeff, pairs, b, eps = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, pairs, b))
                    out += coeff * math.sqrt(abs(u) + eps)
                elif kind == "tanh":
                    _, coeff, pairs, b = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, pairs, b))
                    out += coeff * math.tanh(u)
                elif kind == "softclip":
                    _, coeff, pairs, b, c = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, pairs, b))
                    out += coeff * (c * math.tanh(u / c))
                elif kind == "mul":
                    _, coeff, up, ub, vp, vb = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, up, ub))
                    v = _clamp_scalar(_eval_linear_scalar(z_t, vp, vb))
                    out += coeff * _clamp_scalar(u * v)
                elif kind == "pdiv":
                    _, coeff, up, ub, vp, vb, eps = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, up, ub))
                    v = _clamp_scalar(_eval_linear_scalar(z_t, vp, vb))
                    out += coeff * _clamp_scalar(u / math.sqrt(v * v + eps))
                elif kind == "pdiv_log_quad":
                    _, coeff, up, ub, eps1, vp, vb, eps2 = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, up, ub))
                    v = _clamp_scalar(_eval_linear_scalar(z_t, vp, vb))
                    out += coeff * _clamp_scalar(math.log(abs(u) + eps1) / (v * v + eps2))
                elif kind == "mul_tanh_pdiv":
                    _, coeff, up, ub, s_val, vp, vb, eps = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, up, ub))
                    v = _clamp_scalar(_eval_linear_scalar(z_t, vp, vb))
                    inner = _clamp_scalar(s_val / math.sqrt(v * v + eps))
                    out += coeff * _clamp_scalar(u * math.tanh(inner))
                elif kind == "mul_pdiv":
                    _, coeff, up, ub, ap, ab, vp, vb, eps = op
                    u = _clamp_scalar(_eval_linear_scalar(z_t, up, ub))
                    av = _clamp_scalar(_eval_linear_scalar(z_t, ap, ab))
                    v = _clamp_scalar(_eval_linear_scalar(z_t, vp, vb))
                    out += coeff * _clamp_scalar(u * (av / math.sqrt(v * v + eps)))

            if uses_kan:
                kan_acc = 0.0
                for j, c_tuple, _ in kan_edges_tuple:
                    kan_acc += _bspline_deg2_scalar(z_t[j], kan_knots_tuple, c_tuple)
                out += kan_alpha * kan_acc

            if out_clip is not None:
                lo_o, hi_o = out_clip
                if out > hi_o:
                    out = hi_o
                elif out < lo_o:
                    out = lo_o
            return float(out)

        net.train(was_training)
        return CompiledFormula(
            expression=expression,
            feature_names=feature_names,
            active_term_count=active_count,
            term_descriptions=tuple(term_descriptions),
            uses_kan_fallback=uses_kan,
            out_clip=out_clip,
            _tensor_fn=_tensor_closure,
            _scalar_fn=_scalar_closure,
        )

    @staticmethod
    @torch.no_grad()
    def verify_equivalence(
        net: SafeHeteroFormulaNet,
        compiled: CompiledFormula,
        x_samples: Tensor,
        *,
        atol: float = 1e-6,
    ) -> dict[str, object]:
        """Verify compiled pure-tensor closure matches sparse SafeHeteroFormulaNet within atol (< 1e-6)."""
        was_training = net.training
        net.eval()
        dev = next(net.parameters()).device
        x_dev = x_samples.to(device=dev, dtype=torch.float32)
        y_net = net(x_dev).detach().cpu()
        y_comp = compiled(x_dev).detach().cpu()
        diff = (y_net - y_comp).abs()
        max_abs_err = float(diff.max().item())
        mean_abs_err = float(diff.mean().item())

        # Also verify scalar path on first 16 rows
        x_cpu = x_dev.detach().cpu()
        n_scalar = min(16, x_cpu.shape[0])
        scalar_errs = [
            abs(float(y_net[i].item()) - compiled.eval_scalar(x_cpu[i].tolist()))
            for i in range(n_scalar)
        ]
        scalar_max_err = max(scalar_errs) if scalar_errs else 0.0
        net.train(was_training)

        passed = bool(math.isfinite(max_abs_err) and max_abs_err < atol and scalar_max_err < atol)
        return {
            "passed": passed,
            "atol": float(atol),
            "max_abs_err": max_abs_err,
            "mean_abs_err": mean_abs_err,
            "scalar_max_abs_err": scalar_max_err,
            "num_samples": int(x_cpu.shape[0]),
        }

    @staticmethod
    @torch.no_grad()
    def benchmark_latency(
        net: SafeHeteroFormulaNet,
        compiled: CompiledFormula,
        online_mlp: nn.Module,
        sample_x: Tensor,
        *,
        warmup: int = 100,
        iters: int = 1500,
    ) -> dict[str, float]:
        """Benchmark microsecond inference latency: compiled closure vs hetero_net vs online_mlp."""
        net_cpu = net.eval().to("cpu")
        mlp_cpu = online_mlp.eval().to("cpu")
        x_batch = sample_x.detach().to(device="cpu", dtype=torch.float32)
        x_single = x_batch[:1]
        x_scalar = x_single[0].tolist()

        for _ in range(warmup):
            _ = compiled(x_single)
            _ = compiled.eval_scalar(x_scalar)
            _ = net_cpu(x_single)
            _ = mlp_cpu(x_single)

        t0 = perf_counter()
        for _ in range(iters):
            _ = compiled(x_single)
        compiled_us = (perf_counter() - t0) * 1e6 / iters

        t0 = perf_counter()
        for _ in range(iters):
            _ = compiled.eval_scalar(x_scalar)
        compiled_scalar_us = (perf_counter() - t0) * 1e6 / iters

        t0 = perf_counter()
        for _ in range(iters):
            _ = net_cpu(x_single)
        hetero_net_us = (perf_counter() - t0) * 1e6 / iters

        t0 = perf_counter()
        for _ in range(iters):
            _ = mlp_cpu(x_single)
        online_mlp_us = (perf_counter() - t0) * 1e6 / iters

        # Also measure batch latency (e.g., B=64)
        batch_iters = max(200, iters // 5)
        t0 = perf_counter()
        for _ in range(batch_iters):
            _ = compiled(x_batch)
        compiled_batch_us = (perf_counter() - t0) * 1e6 / batch_iters

        t0 = perf_counter()
        for _ in range(batch_iters):
            _ = net_cpu(x_batch)
        hetero_batch_us = (perf_counter() - t0) * 1e6 / batch_iters

        t0 = perf_counter()
        for _ in range(batch_iters):
            _ = mlp_cpu(x_batch)
        mlp_batch_us = (perf_counter() - t0) * 1e6 / batch_iters

        return {
            "compiled_us": float(compiled_us),
            "compiled_scalar_us": float(compiled_scalar_us),
            "hetero_net_us": float(hetero_net_us),
            "online_mlp_us": float(online_mlp_us),
            "speedup_compiled_vs_hetero": float(hetero_net_us / max(compiled_us, 1e-6)),
            "speedup_compiled_vs_online_mlp": float(online_mlp_us / max(compiled_us, 1e-6)),
            "speedup_scalar_vs_online_mlp": float(online_mlp_us / max(compiled_scalar_us, 1e-6)),
            "compiled_batch_us": float(compiled_batch_us),
            "hetero_batch_us": float(hetero_batch_us),
            "online_mlp_batch_us": float(mlp_batch_us),
            "batch_size": int(x_batch.shape[0]),
            "iters": int(iters),
        }


__all__ = [
    "CompiledFormula",
    "FormulaCompiler",
]
