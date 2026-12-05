"""Faithful implementations of advisor-requested prior baselines for C1 multi-expert fusion & calibration.

Implements:
  1. Task Arithmetic (Ilharco et al., ICLR 2023): naive additive task-vector merge.
  2. TIES-Merging (Yadav et al., NeurIPS 2023): Trim -> Elect Sign -> Disjoint Merge.
  3. DARE (Yu et al., ICML 2024): Drop And REscale (Bernoulli mask p, rescale 1/(1-p)) + merge.
  4. BiC (Wu et al., CVPR 2019): 2-parameter affine bias correction (a * o + b) on new-domain logits
     fitted on balanced calibration set (cal_A + cal_B), with exact replay_bytes accounting.
  5. WA (Zhao et al., CVPR 2020): Weight Aligning (gamma = ||W_old|| / ||W_new||), 0 replay bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def task_arithmetic_merge(
    deltas_a: Mapping[str, Tensor],
    deltas_b: Mapping[str, Tensor],
    *,
    alpha_a: float = 1.0,
    alpha_b: float = 1.0,
) -> tuple[dict[str, Tensor], dict[str, object]]:
    """Naive additive task-vector merging: alpha_a * delta_a + alpha_b * delta_b."""
    if set(deltas_a.keys()) != set(deltas_b.keys()):
        raise ValueError("Task Arithmetic requires identical parameter keys for Expert A and Expert B")
    if not (math.isfinite(alpha_a) and math.isfinite(alpha_b)):
        raise ValueError("alpha_a and alpha_b must be finite")
    merged: dict[str, Tensor] = {}
    for name in sorted(deltas_a):
        a = deltas_a[name].detach().to(device="cpu", dtype=torch.float32)
        b = deltas_b[name].detach().to(device="cpu", dtype=torch.float32)
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch at {name}: {a.shape} vs {b.shape}")
        merged[name] = alpha_a * a + alpha_b * b
    return merged, {
        "method": "task_arithmetic",
        "alpha_a": float(alpha_a),
        "alpha_b": float(alpha_b),
        "tensor_count": len(merged),
    }


def _trim_global_topk(deltas: Mapping[str, Tensor], density: float) -> tuple[dict[str, Tensor], dict[str, float]]:
    """Step 1 of TIES-Merging: retain global top-k% entries by magnitude across all tensors."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"TIES density must be in (0, 1], got {density}")
    names = sorted(deltas.keys())
    tensors = {name: deltas[name].detach().to(device="cpu", dtype=torch.float32) for name in names}
    total_elems = sum(t.numel() for t in tensors.values())
    if total_elems == 0:
        raise ValueError("Empty delta dictionary passed to TIES trim")
    keep = max(1, min(total_elems, int(math.floor(total_elems * density))))
    if keep >= total_elems:
        return {n: t.clone() for n, t in tensors.items()}, {
            "total_elements": float(total_elems),
            "kept_elements": float(total_elems),
            "actual_density": 1.0,
            "cutoff": 0.0,
        }

    abs_all = np.empty(total_elems, dtype=np.float32)
    offset = 0
    for name in names:
        flat = tensors[name].numpy().reshape(-1)
        np.abs(flat, out=abs_all[offset : offset + flat.size])
        offset += flat.size
    kth_idx = total_elems - keep
    abs_all.partition(kth_idx)
    cutoff = float(abs_all[kth_idx])
    strictly_above = int(np.count_nonzero(abs_all[kth_idx:] > cutoff))
    ties_left = keep - strictly_above

    trimmed: dict[str, Tensor] = {}
    actual_kept = 0
    for name in names:
        t = tensors[name]
        mag = t.abs()
        mask = mag > cutoff
        if ties_left > 0 and cutoff > 0.0:
            tied = (mag == cutoff).reshape(-1).nonzero(as_tuple=False).reshape(-1)
            take = tied[:ties_left]
            if take.numel() > 0:
                mask_flat = mask.reshape(-1)
                mask_flat[take] = True
                ties_left -= int(take.numel())
        actual_kept += int(mask.sum().item())
        trimmed[name] = torch.where(mask, t, torch.zeros_like(t))

    return trimmed, {
        "total_elements": float(total_elems),
        "kept_elements": float(actual_kept),
        "actual_density": float(actual_kept / total_elems),
        "cutoff": cutoff,
    }


def ties_merge(
    deltas_a: Mapping[str, Tensor],
    deltas_b: Mapping[str, Tensor],
    *,
    density: float = 0.2,
    scaling: float = 1.0,
) -> tuple[dict[str, Tensor], dict[str, object]]:
    """Faithful 3-step TIES-Merging (Yadav et al., NeurIPS 2023).

    Step 1 (Trim): retain top-`density` fraction by |delta| independently per expert.
    Step 2 (Elect Sign): aggregate signed magnitude tau = trim_a + trim_b, elect s = sign(tau).
    Step 3 (Disjoint Merge): average only non-zero trimmed entries agreeing with elected sign s.
    """
    if set(deltas_a.keys()) != set(deltas_b.keys()):
        raise ValueError("TIES-Merging requires identical parameter keys for Expert A and Expert B")
    if not (0.0 < density <= 1.0) or not math.isfinite(scaling):
        raise ValueError("Invalid density or scaling for TIES-Merging")

    trim_a, audit_a = _trim_global_topk(deltas_a, density)
    trim_b, audit_b = _trim_global_topk(deltas_b, density)

    merged: dict[str, Tensor] = {}
    sign_conflicts = 0
    agree_both = 0
    single_active = 0
    total_elems = 0

    for name in sorted(trim_a):
        a = trim_a[name]
        b = trim_b[name]
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch at {name}: {a.shape} vs {b.shape}")
        total_elems += a.numel()
        a_nz = a != 0
        b_nz = b != 0
        both_nz = a_nz & b_nz
        conflicts = both_nz & ((a * b) < 0)
        sign_conflicts += int(conflicts.sum().item())

        # Step 2: Elect dominant sign by total magnitude
        elected = (a + b).sign()  # {-1, 0, +1}

        # Step 3: Disjoint merge over non-zero entries matching elected sign
        keep_a = a_nz & (a.sign() == elected) & (elected != 0)
        keep_b = b_nz & (b.sign() == elected) & (elected != 0)
        count = keep_a.to(torch.float32) + keep_b.to(torch.float32)
        agree_both += int((keep_a & keep_b).sum().item())
        single_active += int((keep_a ^ keep_b).sum().item())

        disjoint = (torch.where(keep_a, a, torch.zeros_like(a)) + torch.where(keep_b, b, torch.zeros_like(b))) / count.clamp_min(1.0)
        merged[name] = disjoint * float(scaling)

    return merged, {
        "method": "ties_neurips23",
        "density": float(density),
        "scaling": float(scaling),
        "trim_a": audit_a,
        "trim_b": audit_b,
        "total_elements": total_elems,
        "sign_conflict_elements": sign_conflicts,
        "agree_both_elements": agree_both,
        "single_active_elements": single_active,
    }


def dare_drop_and_rescale(
    tensor: Tensor,
    *,
    drop_rate: float,
    generator: torch.Generator,
) -> tuple[Tensor, float]:
    """DARE (Yu et al., ICML 2024): drop entries with probability p and rescale survivors by 1/(1-p).

    Unbiasedness property: E[dare_drop_and_rescale(T, p)] == T exactly for all p in [0, 1).
    """
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"DARE drop_rate must be in [0, 1), got {drop_rate}")
    t = tensor.detach().to(device="cpu", dtype=torch.float32)
    if drop_rate == 0.0:
        return t.clone(), 0.0
    keep_prob = 1.0 - float(drop_rate)
    u = torch.rand(t.shape, generator=generator, dtype=torch.float32)
    keep_mask = u < keep_prob
    rescaled = torch.where(keep_mask, t / keep_prob, torch.zeros_like(t))
    observed_drop = float(1.0 - keep_mask.to(torch.float32).mean().item())
    return rescaled, observed_drop


def dare_merge(
    deltas_a: Mapping[str, Tensor],
    deltas_b: Mapping[str, Tensor],
    *,
    drop_rate: float = 0.5,
    scaling: float = 1.0,
    seed: int = 0,
) -> tuple[dict[str, Tensor], dict[str, object]]:
    """Faithful DARE-TA merging (Yu et al., ICML 2024): Bernoulli drop + 1/(1-p) rescale + merge."""
    if set(deltas_a.keys()) != set(deltas_b.keys()):
        raise ValueError("DARE requires identical parameter keys for Expert A and Expert B")
    if not (0.0 <= drop_rate < 1.0) or not math.isfinite(scaling):
        raise ValueError("Invalid drop_rate or scaling for DARE")

    gen_a = torch.Generator(device="cpu").manual_seed(int(seed) * 1009 + 17)
    gen_b = torch.Generator(device="cpu").manual_seed(int(seed) * 1009 + 53)

    merged: dict[str, Tensor] = {}
    drops_a: list[float] = []
    drops_b: list[float] = []
    for name in sorted(deltas_a):
        a_hat, da = dare_drop_and_rescale(deltas_a[name], drop_rate=drop_rate, generator=gen_a)
        b_hat, db = dare_drop_and_rescale(deltas_b[name], drop_rate=drop_rate, generator=gen_b)
        if a_hat.shape != b_hat.shape:
            raise ValueError(f"Shape mismatch at {name}: {a_hat.shape} vs {b_hat.shape}")
        merged[name] = float(scaling) * (a_hat + b_hat)
        drops_a.append(da)
        drops_b.append(db)

    return merged, {
        "method": "dare_icml24",
        "drop_rate": float(drop_rate),
        "rescale_factor": float(1.0 / (1.0 - drop_rate)),
        "scaling": float(scaling),
        "seed": int(seed),
        "mean_observed_drop_a": float(np.mean(drops_a)),
        "mean_observed_drop_b": float(np.mean(drops_b)),
    }


@dataclass
class BiCCalibrator:
    """Bias Correction (BiC, Wu et al., CVPR 2019) affine layer on new-domain logits.

    For unified logits o = [o_old, o_new]:
      q_old = o_old
      q_new = alpha * o_new + beta
    Fitted strictly on held-out calibration set (cal_A + cal_B) with exact replay_bytes accounting.
    """

    old_indices: tuple[int, ...] = tuple(range(0, 8))
    new_indices: tuple[int, ...] = tuple(range(8, 16))
    alpha: float = 1.0
    beta: float = 0.0

    @property
    def extra_inference_params(self) -> int:
        return 2

    def apply(self, logits: Tensor) -> Tensor:
        out = logits.clone().float()
        new_idx = torch.tensor(self.new_indices, dtype=torch.long, device=out.device)
        out.index_copy_(-1, new_idx, out.index_select(-1, new_idx) * float(self.alpha) + float(self.beta))
        return out

    def fit(
        self,
        cal_logits: Tensor,
        cal_labels: Tensor,
        *,
        steps: int = 250,
        lr: float = 0.05,
        l2_reg: float = 1e-3,
    ) -> dict[str, object]:
        """Fit (alpha, beta) on calibration logits via cross-entropy minimization."""
        logits = cal_logits.detach().to(device="cpu", dtype=torch.float32)
        labels = cal_labels.detach().to(device="cpu", dtype=torch.long)
        if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
            raise ValueError("BiC fit requires 2D cal_logits [N, C] and 1D cal_labels [N]")
        new_idx = torch.tensor(self.new_indices, dtype=torch.long)

        with torch.no_grad():
            nll_before = float(F.cross_entropy(logits, labels).item())
            acc_before = float((logits.argmax(dim=-1) == labels).float().mean().item())

        # Parameterize alpha = exp(log_alpha) to guarantee strictly positive slope alpha > 0
        log_alpha = torch.zeros((), dtype=torch.float32, requires_grad=True)
        beta = torch.zeros((), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([log_alpha, beta], lr=lr)

        new_mask = torch.zeros(logits.shape[-1], dtype=torch.float32)
        new_mask[new_idx] = 1.0

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            alpha_val = torch.exp(log_alpha.clamp(-2.5, 2.5))
            scaled = logits * (1.0 - new_mask) + (alpha_val * logits + beta) * new_mask
            loss = F.cross_entropy(scaled, labels) + l2_reg * ((alpha_val - 1.0) ** 2 + beta ** 2)
            loss.backward()
            opt.step()

        self.alpha = float(torch.exp(log_alpha.detach().clamp(-2.5, 2.5)).item())
        self.beta = float(beta.detach().item())

        with torch.no_grad():
            calibrated = self.apply(logits)
            nll_after = float(F.cross_entropy(calibrated, labels).item())
            acc_after = float((calibrated.argmax(dim=-1) == labels).float().mean().item())

        return {
            "method": "bic_cvpr19",
            "alpha": self.alpha,
            "beta": self.beta,
            "cal_rows": int(labels.numel()),
            "nll_before": nll_before,
            "nll_after": nll_after,
            "acc_before": acc_before,
            "acc_after": acc_after,
            "extra_inference_params": self.extra_inference_params,
        }


def weight_align_readout(
    readout_weight: Tensor,
    *,
    old_indices: Sequence[int] = tuple(range(0, 8)),
    new_indices: Sequence[int] = tuple(range(8, 16)),
    eps: float = 1e-12,
) -> tuple[Tensor, dict[str, object]]:
    """Weight Aligning (WA, Zhao et al., CVPR 2020): align new-domain readout weight norms to old domain.

    Requires strictly 0 replay bytes and 0 extra inference parameters:
      gamma = Mean_{i in old}(||W_i||_2) / Mean_{j in new}(||W_j||_2)
      W_aligned[j] = gamma * W[j]  for j in new
    """
    w = readout_weight.detach().to(device="cpu", dtype=torch.float32).clone()
    if w.ndim != 2:
        raise ValueError(f"readout_weight must be 2D [num_classes, hidden_dim], got {tuple(w.shape)}")
    old_idx = torch.tensor(list(old_indices), dtype=torch.long)
    new_idx = torch.tensor(list(new_indices), dtype=torch.long)

    old_norms = w.index_select(0, old_idx).norm(p=2, dim=-1)
    new_norms = w.index_select(0, new_idx).norm(p=2, dim=-1)
    mean_old = float(old_norms.mean().item())
    mean_new = float(new_norms.mean().item())
    if mean_new <= eps:
        raise ValueError("New-domain readout weights have near-zero norm; cannot compute WA ratio")
    gamma = mean_old / mean_new

    w_aligned = w.clone()
    w_aligned[new_idx] = w_aligned[new_idx] * float(gamma)

    after_old = float(w_aligned.index_select(0, old_idx).norm(p=2, dim=-1).mean().item())
    after_new = float(w_aligned.index_select(0, new_idx).norm(p=2, dim=-1).mean().item())

    return w_aligned, {
        "method": "wa_cvpr20",
        "mean_old_norm_before": mean_old,
        "mean_new_norm_before": mean_new,
        "gamma": float(gamma),
        "mean_old_norm_after": after_old,
        "mean_new_norm_after": after_new,
        "replay_bytes": 0,
        "extra_inference_params": 0,
    }


__all__ = [
    "BiCCalibrator",
    "dare_drop_and_rescale",
    "dare_merge",
    "task_arithmetic_merge",
    "ties_merge",
    "weight_align_readout",
]
