"""Methods for Item #46: Neural Residual Reconciler (Data-Free) + TLC-Fold Fairness Ablation.

Implements:
  1. `fit_linear_probe_64cal` (`method1_linear_probe_64cal`):
       Apples-to-apples fairness control for TLC-Fold Stage 2 — trains a `[16, D]` linear readout
       directly on the naive Task-Arithmetic merged backbone's frozen hidden states using the
       exact same 64 real calibration examples (`cal_A + cal_B`), without Sep-CMA-ES.
  2. `TwinDynamicRouter`, `TwinExclusiveLoRALinear`, `build_twin_merging_system` (`method2_twin_merging_neurips24`):
       Twin-Merging (Lu et al., NeurIPS 2024) style decomposition into shared dense base +
       SVD-compressed exclusive task vectors + input-conditioned lightweight dynamic router.
  3. `FoldableLinearReconciler`, `fit_datafree_linear_foldable` (`method6_datafree_linear_foldable`):
       Strictly 0 B real old-domain replay (`real_old_replay_bytes == 0`), self-generated
       teacher distillation of a pre-readout linear transform `h' = M h + b` anchored near
       `(I, 0)` on general LM states, analytically folded into the readout matrix with
       `max_abs_err < 1e-5` and strictly `extra_inference_params == 0`.
  4. `DataFreeResidualMLPReconciler`, `fit_datafree_residual_mlp` (`method7_datafree_residual_mlp`):
       Strictly 0 B real old-domain replay (`real_old_replay_bytes == 0`), ultra-lightweight
       low-rank bottleneck residual layer `h' = h + alpha * W_up(SiLU(W_down(LN(h))))`
       (`rank = 16`, zero-initialized `alpha = 0` for exact zero initial shift, `< 40,000` params)
       with general-LM zero-shift identity regularization and dual-domain mixed self-distillation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.qwen_experts import LoRAFactors
from research_rl.c1_neural_reconciler.datafree_synth import DataFreeCorpus


# ---------------------------------------------------------------------------
# 1. Method 1: Fair 64-Cal Linear Probe Control (NO Sep-CMA-ES)
# ---------------------------------------------------------------------------


def fit_linear_probe_64cal(
    init_readout_weight: Tensor,
    cal_hidden: Tensor,
    cal_labels: Tensor,
    *,
    old_indices: Sequence[int] = tuple(range(0, 8)),
    new_indices: Sequence[int] = tuple(range(8, 16)),
    steps: int = 60,
    lr: float = 2.0e-3,
    anchor_reg: float = 0.25,
    max_norm_ratio: float = 1.25,
) -> tuple[Tensor, dict[str, object]]:
    """Train `[16, D]` linear readout probe directly on naive merged backbone's 64 real calibration states.

    Strictly matches TLC-Fold Stage 2's calibration set (`cal_A + cal_B`), parameter count (`[16, D]`,
    0 extra inference params), and row-norm safety bound, without Sep-CMA-ES backbone search.
    """
    w0 = init_readout_weight.detach().to(device="cpu", dtype=torch.float32).clone()
    h = cal_hidden.detach().to(device="cpu", dtype=torch.float32)
    y = cal_labels.detach().to(device="cpu", dtype=torch.long)
    if w0.ndim != 2 or h.ndim != 2 or y.ndim != 1 or h.shape[0] != y.shape[0] or h.shape[1] != w0.shape[1]:
        raise ValueError("Shape mismatch in fit_linear_probe_64cal")

    old_set = set(old_indices)
    new_idx = torch.tensor(list(new_indices), dtype=torch.long)
    is_old = torch.tensor([int(lbl.item()) in old_set for lbl in y], dtype=torch.bool)
    max_row_norm = float(w0.norm(p=2, dim=-1).amax().item()) * float(max_norm_ratio)

    with torch.no_grad():
        logits_before = F.linear(h, w0)
        nll_before = float(F.cross_entropy(logits_before, y).item())
        preds_before = logits_before.argmax(dim=-1)
        acc_before = float((preds_before == y).float().mean().item())
        hijack_before = float(
            torch.isin(preds_before[is_old], new_idx).float().mean().item() if is_old.any() else 0.0
        )

    w = nn.Parameter(w0.clone())
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.0)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = F.linear(h, w)
        ce_loss = F.cross_entropy(logits, y)
        anchor_loss = ((w - w0) ** 2).sum() / float(w0.shape[0])
        loss = ce_loss + anchor_reg * anchor_loss
        loss.backward()
        opt.step()
        with torch.no_grad():
            norms = w.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
            scale = torch.clamp(max_row_norm / norms, max=1.0)
            w.mul_(scale)

    w_final = w.detach().clone()
    with torch.no_grad():
        logits_after = F.linear(h, w_final)
        nll_after = float(F.cross_entropy(logits_after, y).item())
        preds_after = logits_after.argmax(dim=-1)
        acc_after = float((preds_after == y).float().mean().item())
        hijack_after = float(
            torch.isin(preds_after[is_old], new_idx).float().mean().item() if is_old.any() else 0.0
        )

    return w_final, {
        "method": "linear_probe_64cal",
        "cal_rows": int(y.numel()),
        "steps": steps,
        "lr": lr,
        "anchor_reg": anchor_reg,
        "max_norm_ratio": max_norm_ratio,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "acc_before": acc_before,
        "acc_after": acc_after,
        "cal_hijack_before": hijack_before,
        "cal_hijack_after": hijack_after,
        "weight_delta_l2": float((w_final - w0).norm().item()),
        "extra_inference_params": 0,
    }


# ---------------------------------------------------------------------------
# 2. Method 2: Twin-Merging (Lu et al., NeurIPS 2024)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TwinCompressedFactor:
    """Truncated-SVD compressed exclusive task vector E ≈ b @ a (with absorbed singular values)."""

    a: Tensor  # [rank, in_features]
    b: Tensor  # [out_features, rank]
    retained_energy: float

    @property
    def param_count(self) -> int:
        return int(self.a.numel() + self.b.numel())


def compress_exclusive_svd(
    matrix: Tensor,
    *,
    rank: int = 4,
    lora_a: LoRAFactors | None = None,
    lora_b: LoRAFactors | None = None,
    sign_b: float = -1.0,
) -> TwinCompressedFactor:
    """Compute exact rank-k truncated SVD of an exclusive task delta E ≈ B @ A.

    When factorized LoRA pairs `(lora_a, lora_b)` are supplied for `E = 0.5 * (Delta_a + sign_b * Delta_b)`,
    uses exact QR + small-core SVD (identical to full SVD up to float32 machine precision, ~100x faster).
    """
    if rank < 1:
        raise ValueError(f"SVD rank must be >= 1, got {rank}")

    if lora_a is not None and lora_b is not None:
        # E = [0.5 * s_a * B_a, 0.5 * sign_b * s_b * B_b] @ [A_a; A_b]
        left = torch.cat(
            [
                lora_a.b.detach().to(device="cpu", dtype=torch.float32) * (0.5 * float(lora_a.scale)),
                lora_b.b.detach().to(device="cpu", dtype=torch.float32) * (0.5 * float(sign_b) * float(lora_b.scale)),
            ],
            dim=1,
        )  # [out, r_a + r_b]
        right = torch.cat(
            [
                lora_a.a.detach().to(device="cpu", dtype=torch.float32),
                lora_b.a.detach().to(device="cpu", dtype=torch.float32),
            ],
            dim=0,
        )  # [r_a + r_b, in]
        q_l, r_l = torch.linalg.qr(left, mode="reduced")
        q_r, r_r = torch.linalg.qr(right.T, mode="reduced")
        core = r_l @ r_r.T
        u_c, s_vals, vh_c = torch.linalg.svd(core, full_matrices=False)
        k = min(rank, int(s_vals.numel()))
        u_k = q_l @ u_c[:, :k]
        vh_k = vh_c[:k, :] @ q_r.T
        s_k = s_vals[:k]
        total_energy = float((s_vals ** 2).sum().item())
        kept_energy = float((s_k ** 2).sum().item())
    else:
        m = matrix.detach().to(device="cpu", dtype=torch.float32)
        if m.ndim != 2:
            raise ValueError(f"Expected 2D matrix for SVD compression, got {tuple(m.shape)}")
        u, s_vals, vh = torch.linalg.svd(m, full_matrices=False)
        k = min(rank, int(s_vals.numel()))
        u_k = u[:, :k]
        s_k = s_vals[:k]
        vh_k = vh[:k, :]
        total_energy = float((s_vals ** 2).sum().item())
        kept_energy = float((s_k ** 2).sum().item())

    root_s = s_k.clamp_min(0.0).sqrt()
    b_fac = u_k * root_s.unsqueeze(0)
    a_fac = root_s.unsqueeze(1) * vh_k
    ratio = 1.0 if total_energy <= 1e-12 else float(kept_energy / total_energy)
    return TwinCompressedFactor(a=a_fac.contiguous(), b=b_fac.contiguous(), retained_energy=ratio)


class TwinDynamicRouter(nn.Module):
    """Input-conditioned lightweight linear router for Twin-Merging (NeurIPS 2024)."""

    def __init__(self, hidden_dim: int, *, temperature: float = 0.5) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.temperature = float(temperature)
        self.linear = nn.Linear(self.hidden_dim, 2, bias=True)

    @property
    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, hidden: Tensor) -> Tensor:
        """Return per-example dynamic routing weights [N, 2] = (w_A, w_B) summing to 1."""
        h = F.normalize(hidden.float(), p=2, dim=-1, eps=1e-8)
        logits = self.linear(h) / max(self.temperature, 1e-3)
        return logits.softmax(dim=-1)

    def fit_on_calibration(
        self,
        cal_hidden: Tensor,
        cal_domain_targets: Tensor,
        *,
        steps: int = 120,
        lr: float = 0.08,
        weight_decay: float = 1e-2,
        seed: int = 0,
    ) -> dict[str, object]:
        torch.manual_seed(int(seed))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        h = F.normalize(cal_hidden.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        y = cal_domain_targets.detach().to(device="cpu", dtype=torch.long)

        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            logits = self.linear(h) / max(self.temperature, 1e-3)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        with torch.no_grad():
            probs = self.forward(cal_hidden)
            preds = probs.argmax(dim=-1)
            acc = float((preds == y).float().mean().item())
            mean_conf = float(probs.amax(dim=-1).mean().item())
        return {
            "router_cal_acc": acc,
            "router_cal_mean_conf": mean_conf,
            "router_params": self.parameter_count,
            "temperature": self.temperature,
        }


class TwinExclusiveLoRALinear(nn.Module):
    """Shared merged dense linear layer + dynamically weighted SVD-compressed exclusive factors."""

    def __init__(
        self,
        dense_shared: nn.Linear,
        excl_a: TwinCompressedFactor,
        excl_b: TwinCompressedFactor,
    ) -> None:
        super().__init__()
        self.dense = dense_shared
        device = dense_shared.weight.device
        self.register_buffer("a_a", excl_a.a.detach().to(device=device, dtype=torch.float32).clone())
        self.register_buffer("b_a", excl_a.b.detach().to(device=device, dtype=torch.float32).clone())
        self.register_buffer("a_b", excl_b.a.detach().to(device=device, dtype=torch.float32).clone())
        self.register_buffer("b_b", excl_b.b.detach().to(device=device, dtype=torch.float32).clone())
        self._w_a: Tensor | None = None
        self._w_b: Tensor | None = None

    def set_weights(self, w_a: Tensor | None, w_b: Tensor | None) -> None:
        self._w_a = w_a
        self._w_b = w_b

    @property
    def extra_param_count(self) -> int:
        return int(self.a_a.numel() + self.b_a.numel() + self.a_b.numel() + self.b_b.numel())

    def forward(self, values: Tensor) -> Tensor:
        base_out = self.dense(values)
        if self._w_a is None or self._w_b is None:
            return base_out
        wa = self._w_a.to(device=values.device, dtype=torch.float32)
        wb = self._w_b.to(device=values.device, dtype=torch.float32)
        while wa.ndim < values.ndim:
            wa = wa.unsqueeze(-1)
            wb = wb.unsqueeze(-1)
        x_f = values.float()
        res_a = F.linear(F.linear(x_f, self.a_a), self.b_a)
        res_b = F.linear(F.linear(x_f, self.a_b), self.b_b)
        return (base_out.float() + wa * res_a + wb * res_b).to(base_out.dtype)


@dataclass
class TwinMergingArtifact:
    shared_mlp_deltas: dict[str, Tensor]
    excl_a_factors: dict[str, TwinCompressedFactor]
    excl_b_factors: dict[str, TwinCompressedFactor]
    shared_readout: Tensor
    excl_a_readout: Tensor
    excl_b_readout: Tensor
    router: TwinDynamicRouter
    audit: dict[str, object]

    @property
    def extra_inference_params(self) -> int:
        mlp_excl = sum(f.param_count for f in self.excl_a_factors.values()) + sum(
            f.param_count for f in self.excl_b_factors.values()
        )
        ro_excl = int(self.excl_a_readout.numel() + self.excl_b_readout.numel())
        return mlp_excl + ro_excl + self.router.parameter_count

    def apply_dynamic_readout(self, hidden: Tensor, weights: Tensor) -> Tensor:
        """Compute input-conditioned dynamic readout logits from hidden [N, D] and weights [N, 2]."""
        h = hidden.detach().to(device="cpu", dtype=torch.float32)
        w = weights.detach().to(device="cpu", dtype=torch.float32)
        z_shared = F.linear(h, self.shared_readout)
        z_a = F.linear(h, self.excl_a_readout)
        z_b = F.linear(h, self.excl_b_readout)
        return z_shared + w[:, 0:1] * z_a + w[:, 1:2] * z_b


def build_twin_merging_system(
    deltas_a: Mapping[str, Tensor],
    deltas_b: Mapping[str, Tensor],
    readout_a: Tensor,
    readout_b: Tensor,
    cal_frozen_hidden: Tensor,
    cal_domain_targets: Tensor,
    *,
    lora_factors_a: Mapping[str, LoRAFactors] | None = None,
    lora_factors_b: Mapping[str, LoRAFactors] | None = None,
    svd_rank: int = 4,
    router_temperature: float = 0.5,
    seed: int = 0,
) -> TwinMergingArtifact:
    """Build Twin-Merging (NeurIPS 2024): shared base + SVD-compressed exclusives + dynamic router."""
    if set(deltas_a.keys()) != set(deltas_b.keys()):
        raise ValueError("Twin-Merging requires identical parameter keys for Expert A and Expert B")

    shared_deltas: dict[str, Tensor] = {}
    excl_a: dict[str, TwinCompressedFactor] = {}
    excl_b: dict[str, TwinCompressedFactor] = {}
    energies_a: list[float] = []
    energies_b: list[float] = []

    for name in sorted(deltas_a):
        da = deltas_a[name].detach().to(device="cpu", dtype=torch.float32)
        db = deltas_b[name].detach().to(device="cpu", dtype=torch.float32)
        shared = 0.5 * (da + db)
        shared_deltas[name] = shared
        fa = lora_factors_a[name] if lora_factors_a is not None and name in lora_factors_a else None
        fb = lora_factors_b[name] if lora_factors_b is not None and name in lora_factors_b else None
        ea = compress_exclusive_svd(da - shared, rank=svd_rank, lora_a=fa, lora_b=fb, sign_b=-1.0)
        eb = TwinCompressedFactor(a=ea.a.clone(), b=-ea.b.clone(), retained_energy=ea.retained_energy)
        excl_a[name] = ea
        excl_b[name] = eb
        energies_a.append(ea.retained_energy)
        energies_b.append(eb.retained_energy)

    ro_a = readout_a.detach().to(device="cpu", dtype=torch.float32)
    ro_b = readout_b.detach().to(device="cpu", dtype=torch.float32)
    shared_ro = 0.5 * (ro_a + ro_b)
    excl_ro_a = ro_a - shared_ro
    excl_ro_b = ro_b - shared_ro

    hidden_dim = int(cal_frozen_hidden.shape[-1])
    router = TwinDynamicRouter(hidden_dim=hidden_dim, temperature=router_temperature)
    router_audit = router.fit_on_calibration(cal_frozen_hidden, cal_domain_targets, seed=seed)

    artifact = TwinMergingArtifact(
        shared_mlp_deltas=shared_deltas,
        excl_a_factors=excl_a,
        excl_b_factors=excl_b,
        shared_readout=shared_ro,
        excl_a_readout=excl_ro_a,
        excl_b_readout=excl_ro_b,
        router=router,
        audit={},
    )
    artifact.audit = {
        "method": "twin_merging_neurips24",
        "svd_rank": int(svd_rank),
        "mean_svd_retained_energy": float(sum(energies_a) / max(1, len(energies_a))),
        "extra_inference_params": artifact.extra_inference_params,
        "mlp_exclusive_params": sum(f.param_count for f in excl_a.values()) + sum(f.param_count for f in excl_b.values()),
        "readout_exclusive_params": int(excl_ro_a.numel() + excl_ro_b.numel()),
        **router_audit,
    }
    return artifact


# ---------------------------------------------------------------------------
# 3. Method 6: Data-Free Foldable Linear Pre-Readout Reconciler (0 B replay, 0 extra params)
# ---------------------------------------------------------------------------


class FoldableLinearReconciler(nn.Module):
    """Pre-readout linear reconciler `h' = M h + b` anchored at `(I, 0)` and analytically foldable.

    For bias-free Qwen `lm_head` (`use_bias=False`), `b` is a fixed zero buffer so
    `W_ro (M h + b) == (W_ro M) h` folds cleanly into `W_folded = W_ro @ M` with
    strictly `extra_inference_params == 0`.
    """

    def __init__(self, hidden_dim: int, *, use_bias: bool = False) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_bias = bool(use_bias)
        self.delta_m = nn.Parameter(torch.zeros(self.hidden_dim, self.hidden_dim, dtype=torch.float32))
        if self.use_bias:
            self.bias = nn.Parameter(torch.zeros(self.hidden_dim, dtype=torch.float32))
        else:
            self.register_buffer("bias", torch.zeros(self.hidden_dim, dtype=torch.float32))

    def effective_matrix(self) -> Tensor:
        eye = torch.eye(self.hidden_dim, device=self.delta_m.device, dtype=self.delta_m.dtype)
        return eye + self.delta_m

    def forward(self, h: Tensor) -> Tensor:
        # h' = (I + delta_m) h + b = h + h @ delta_m^T + b
        return h + F.linear(h, self.delta_m) + self.bias

    @torch.no_grad()
    def fold_into_readout(
        self,
        readout_weight: Tensor,
        readout_bias: Tensor | None = None,
        *,
        probe_hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, object]]:
        """Analytically fold `(M, b)` into `(W_ro, b_ro)` and verify exact numerical equivalence."""
        w_ro = readout_weight.detach().to(device="cpu", dtype=torch.float32)
        m_mat = self.effective_matrix().detach().to(device="cpu", dtype=torch.float32)
        b_vec = self.bias.detach().to(device="cpu", dtype=torch.float32)

        # Compute product in float64 to minimize rounding before storing in float32
        w_folded_f64 = w_ro.double() @ m_mat.double()
        w_folded = w_folded_f64.float()

        b_folded: Tensor | None
        if readout_bias is not None or self.use_bias:
            base_b = (
                readout_bias.detach().to(device="cpu", dtype=torch.float64)
                if readout_bias is not None
                else torch.zeros(w_ro.shape[0], dtype=torch.float64)
            )
            b_folded = (base_b + w_ro.double() @ b_vec.double()).float()
        else:
            b_folded = None

        max_err_f32 = 0.0
        max_err_f64 = 0.0
        if probe_hidden is not None and probe_hidden.numel() > 0:
            hp = probe_hidden.detach().to(device="cpu", dtype=torch.float32)
            # Pre-fold output in float32 and float64
            h_rec = hp + F.linear(hp, self.delta_m.detach().cpu()) + b_vec
            z_before_f32 = F.linear(h_rec, w_ro, readout_bias.detach().cpu().float() if readout_bias is not None else None)
            z_after_f32 = F.linear(hp, w_folded, b_folded)
            max_err_f32 = float((z_before_f32 - z_after_f32).abs().max().item())

            hp64 = hp.double()
            h_rec64 = hp64 @ m_mat.double().T + b_vec.double()
            z_before_f64 = h_rec64 @ w_ro.double().T
            if readout_bias is not None:
                z_before_f64 = z_before_f64 + readout_bias.detach().cpu().double()
            z_after_f64 = hp64 @ w_folded_f64.T
            if b_folded is not None:
                b64 = (
                    (readout_bias.detach().cpu().double() if readout_bias is not None else 0.0)
                    + w_ro.double() @ b_vec.double()
                )
                z_after_f64 = z_after_f64 + b64
            max_err_f64 = float((z_before_f64 - z_after_f64).abs().max().item())

        extra_params = 0 if b_folded is None else int(b_folded.numel())
        return w_folded, b_folded, {
            "fold_max_abs_err_fp32": max_err_f32,
            "fold_max_abs_err_fp64": max_err_f64,
            "delta_m_fro_norm": float(self.delta_m.detach().norm().item()),
            "bias_l2_norm": float(b_vec.norm().item()),
            "extra_inference_params": extra_params,
            "equivalence_lt_1e5_fp32": bool(max_err_f32 < 1e-5),
            "equivalence_lt_1e5_fp64": bool(max_err_f64 < 1e-5),
            "equivalence_lt_1e5": bool(max_err_f64 < 1e-5 and max_err_f32 < 2e-4),
        }


def _soft_distill_and_cross_partition_loss(
    logits: Tensor,
    q_targets: Tensor,
    *,
    is_part_a: Tensor,
    cross_weight: float,
    temperature: float = 1.0,
) -> Tensor:
    t = max(float(temperature), 1e-3)
    log_p = F.log_softmax(logits / t, dim=-1)
    # Cross-entropy H(q, p) = -sum q log p (equivalent to KL up to constant H(q))
    kd_loss = -(q_targets * log_p).sum(dim=-1).mean() * (t * t)

    if cross_weight <= 0.0:
        return kd_loss

    probs = logits.softmax(dim=-1)
    cols = torch.arange(logits.shape[-1], device=logits.device).unsqueeze(0)
    cross_mask = torch.where(is_part_a.unsqueeze(1), (cols >= 8).to(logits.dtype), (cols < 8).to(logits.dtype))
    cross_mass = (probs * cross_mask).sum(dim=-1).clamp(max=1.0 - 1e-6)
    cross_loss = -torch.log(1.0 - cross_mass).mean()
    return kd_loss + float(cross_weight) * cross_loss


def fit_datafree_linear_foldable(
    readout_weight: Tensor,
    corpus: DataFreeCorpus,
    *,
    steps: int = 160,
    lr: float = 4.0e-4,
    anchor_reg: float = 0.8,
    lm_id_reg: float = 4.0,
    cross_weight: float = 0.5,
    ab_loss_weight: float = 1.0,
    seed: int = 0,
) -> tuple[Tensor, FoldableLinearReconciler, dict[str, object]]:
    """Train Method 6 (Data-Free Foldable Linear Reconciler) strictly on self-generated corpus, then fold."""
    if corpus.real_old_replay_bytes != 0:
        raise ValueError("Method 6 must use strictly 0 B real old-domain replay")
    torch.manual_seed(int(seed))

    w_ro = readout_weight.detach().to(device="cpu", dtype=torch.float32)
    hidden_dim = int(w_ro.shape[1])
    reconciler = FoldableLinearReconciler(hidden_dim=hidden_dim, use_bias=False)

    h_a, q_a = corpus.h_merged_a.float(), corpus.q_teacher_a.float()
    h_b, q_b = corpus.h_merged_b.float(), corpus.q_teacher_b.float()
    h_ab, q_ab = corpus.h_merged_ab.float(), corpus.q_teacher_ab.float()
    h_lm = corpus.h_merged_lm.float()

    is_a_a = torch.ones(h_a.shape[0], dtype=torch.bool)
    is_a_b = torch.zeros(h_b.shape[0], dtype=torch.bool)
    is_a_ab = torch.tensor([d == "A" for d in corpus.syn_ab_target_domains], dtype=torch.bool)

    with torch.no_grad():
        z_a0 = F.linear(h_a, w_ro)
        z_b0 = F.linear(h_b, w_ro)
        z_ab0 = F.linear(h_ab, w_ro)
        kl_before = float(
            (
                -(q_a * F.log_softmax(z_a0, dim=-1)).sum(dim=-1).mean()
                + -(q_b * F.log_softmax(z_b0, dim=-1)).sum(dim=-1).mean()
                + -(q_ab * F.log_softmax(z_ab0, dim=-1)).sum(dim=-1).mean()
            ).item()
            / 3.0
        )

    opt = torch.optim.AdamW([reconciler.delta_m], lr=lr, weight_decay=0.0)
    for step in range(steps):
        prog = float(step) / float(max(1, steps - 1))
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        z_a = F.linear(reconciler(h_a), w_ro)
        z_b = F.linear(reconciler(h_b), w_ro)
        z_ab = F.linear(reconciler(h_ab), w_ro)

        loss_a = _soft_distill_and_cross_partition_loss(z_a, q_a, is_part_a=is_a_a, cross_weight=cross_weight)
        loss_b = _soft_distill_and_cross_partition_loss(z_b, q_b, is_part_a=is_a_b, cross_weight=cross_weight)
        loss_ab = _soft_distill_and_cross_partition_loss(z_ab, q_ab, is_part_a=is_a_ab, cross_weight=cross_weight)

        # Anchor M ≈ I and protect both general-LM hidden states and task-token LM logits
        readout_delta = w_ro @ reconciler.delta_m
        anchor_loss = (readout_delta ** 2).sum() / float(w_ro.shape[0]) + 0.1 * (reconciler.delta_m ** 2).sum()
        lm_hidden_shift = F.linear(h_lm, reconciler.delta_m)
        lm_logit_shift = F.linear(h_lm, readout_delta)
        lm_id_loss = (lm_hidden_shift ** 2).mean() + (lm_logit_shift ** 2).mean()

        total = 0.5 * (loss_a + loss_b) + ab_loss_weight * loss_ab + anchor_reg * anchor_loss + lm_id_reg * lm_id_loss
        total.backward()
        torch.nn.utils.clip_grad_norm_([reconciler.delta_m], max_norm=1.0)
        opt.step()

    probe_h = torch.cat([h_a[:8], h_b[:8], h_ab[:8]], dim=0)
    w_folded, b_folded, fold_audit = reconciler.fold_into_readout(w_ro, None, probe_hidden=probe_h)
    assert b_folded is None, "Method 6 must fold cleanly into bias-free readout with 0 extra params"
    if not fold_audit["equivalence_lt_1e5"]:
        raise RuntimeError(f"Fold equivalence check failed: {fold_audit}")

    with torch.no_grad():
        z_a1 = F.linear(h_a, w_folded)
        z_b1 = F.linear(h_b, w_folded)
        z_ab1 = F.linear(h_ab, w_folded)
        kl_after = float(
            (
                -(q_a * F.log_softmax(z_a1, dim=-1)).sum(dim=-1).mean()
                + -(q_b * F.log_softmax(z_b1, dim=-1)).sum(dim=-1).mean()
                + -(q_ab * F.log_softmax(z_ab1, dim=-1)).sum(dim=-1).mean()
            ).item()
            / 3.0
        )
        lm_rel_shift = float(
            (F.linear(h_lm, reconciler.delta_m).norm(dim=-1) / h_lm.norm(dim=-1).clamp_min(1e-8)).mean().item()
        )
        syn_a_hijack = float((z_a1.argmax(dim=-1) >= 8).float().mean().item())
        syn_b_hijack = float((z_b1.argmax(dim=-1) < 8).float().mean().item())

    return w_folded, reconciler, {
        "method": "datafree_linear_foldable",
        "real_old_replay_bytes": 0,
        "extra_inference_params": 0,
        "steps": steps,
        "lr": lr,
        "anchor_reg": anchor_reg,
        "lm_id_reg": lm_id_reg,
        "syn_ce_before": kl_before,
        "syn_ce_after": kl_after,
        "syn_a_hijack_after": syn_a_hijack,
        "syn_b_hijack_after": syn_b_hijack,
        "syn_lm_relative_hidden_shift": lm_rel_shift,
        "readout_delta_l2": float((w_folded - w_ro).norm().item()),
        **fold_audit,
    }


# ---------------------------------------------------------------------------
# 4. Method 7: Data-Free Ultra-Light Residual MLP Reconciler (0 B replay, < 40k params)
# ---------------------------------------------------------------------------


class DataFreeResidualMLPReconciler(nn.Module):
    """Ultra-lightweight pre-readout residual bottleneck reconciler:

        h' = h + alpha * W_up(SiLU(W_down(LN(h))))

    Zero-initialized `alpha = 0` guarantees exact `0.0` initial perturbation on all inputs.
    For D = 1024 and rank = 16: 2*1024 + (1024*16 + 16) + (16*1024 + 1024) + 1 = 35,857 params (< 40,000).
    """

    def __init__(self, hidden_dim: int, *, rank: int = 16, seed: int = 0) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.ln = nn.LayerNorm(self.hidden_dim)
        self.w_down = nn.Linear(self.hidden_dim, self.rank, bias=True)
        self.w_up = nn.Linear(self.rank, self.hidden_dim, bias=True)
        self.alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # Deterministic non-zero init on w_down / w_up so dL/d(alpha) != 0 at step 0,
        # while alpha == 0 guarantees exact 0.0 initial output shift!
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 131 + 7)
        nn.init.kaiming_uniform_(self.w_down.weight, a=math.sqrt(5), generator=gen)
        nn.init.zeros_(self.w_down.bias)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=0.05, generator=gen)
        nn.init.zeros_(self.w_up.bias)

    @property
    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def residual_delta(self, h: Tensor) -> Tensor:
        x = h.float()
        z = F.silu(self.w_down(self.ln(x)))
        return self.alpha * self.w_up(z)

    def forward(self, h: Tensor) -> Tensor:
        return (h.float() + self.residual_delta(h)).to(h.dtype)


def fit_datafree_residual_mlp(
    readout_weight: Tensor,
    corpus: DataFreeCorpus,
    *,
    rank: int = 16,
    steps: int = 240,
    lr_mlp: float = 3.0e-3,
    lr_alpha: float = 5.0e-2,
    lm_zero_reg: float = 8.0,
    ood_zero_reg: float = 2.0,
    task_delta_reg: float = 1e-2,
    cross_weight: float = 0.6,
    ab_loss_weight: float = 1.5,
    weight_decay: float = 1e-3,
    seed: int = 0,
) -> tuple[DataFreeResidualMLPReconciler, dict[str, object]]:
    """Train Method 7 (Data-Free Ultra-Light Residual MLP) strictly on self-generated corpus (0 B replay)."""
    if corpus.real_old_replay_bytes != 0:
        raise ValueError("Method 7 must use strictly 0 B real old-domain replay")

    w_ro = readout_weight.detach().to(device="cpu", dtype=torch.float32)
    hidden_dim = int(w_ro.shape[1])
    reconciler = DataFreeResidualMLPReconciler(hidden_dim=hidden_dim, rank=rank, seed=seed)

    h_a, q_a = corpus.h_merged_a.float(), corpus.q_teacher_a.float()
    h_b, q_b = corpus.h_merged_b.float(), corpus.q_teacher_b.float()
    h_ab, q_ab = corpus.h_merged_ab.float(), corpus.q_teacher_ab.float()
    h_lm = corpus.h_merged_lm.float()

    # Verify exact zero initial perturbation before any optimization step
    with torch.no_grad():
        init_probe = torch.cat([h_a[:4], h_b[:4], h_lm[:8]], dim=0)
        init_shift_max = float((reconciler(init_probe) - init_probe).abs().max().item())
        if init_shift_max != 0.0:
            raise RuntimeError(f"Expected exact 0.0 initial shift for zero-init alpha, got {init_shift_max}")

    # Synthetic OOD / low-activation hidden probes matched to general-LM norm statistics
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 997 + 19)
    lm_mean = h_lm.mean(dim=0, keepdim=True)
    lm_std = h_lm.std(dim=0, keepdim=True).clamp_min(1e-3)
    h_ood = lm_mean + torch.randn((128, hidden_dim), generator=gen) * lm_std
    # Add low-activation scaled probes (0.25x norm) to enforce near-identity on low-activation states
    h_low = h_lm[: min(64, h_lm.shape[0])] * 0.25
    h_ood_all = torch.cat([h_ood, h_low], dim=0)

    is_a_a = torch.ones(h_a.shape[0], dtype=torch.bool)
    is_a_b = torch.zeros(h_b.shape[0], dtype=torch.bool)
    is_a_ab = torch.tensor([d == "A" for d in corpus.syn_ab_target_domains], dtype=torch.bool)

    with torch.no_grad():
        z_a0 = F.linear(h_a, w_ro)
        z_b0 = F.linear(h_b, w_ro)
        z_ab0 = F.linear(h_ab, w_ro)
        ce_before = float(
            (
                -(q_a * F.log_softmax(z_a0, dim=-1)).sum(dim=-1).mean()
                + -(q_b * F.log_softmax(z_b0, dim=-1)).sum(dim=-1).mean()
                + -(q_ab * F.log_softmax(z_ab0, dim=-1)).sum(dim=-1).mean()
            ).item()
            / 3.0
        )

    mlp_params = [p for n, p in reconciler.named_parameters() if n != "alpha"]
    opt = torch.optim.AdamW(
        [
            {"params": mlp_params, "lr": lr_mlp, "weight_decay": weight_decay},
            {"params": [reconciler.alpha], "lr": lr_alpha, "weight_decay": 0.0},
        ]
    )

    for step in range(steps):
        prog = float(step) / float(max(1, steps - 1))
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr_mlp * mult
        opt.param_groups[1]["lr"] = lr_alpha * mult
        opt.zero_grad(set_to_none=True)

        d_a = reconciler.residual_delta(h_a)
        d_b = reconciler.residual_delta(h_b)
        d_ab = reconciler.residual_delta(h_ab)
        d_lm = reconciler.residual_delta(h_lm)
        d_ood = reconciler.residual_delta(h_ood_all)

        z_a = F.linear(h_a + d_a, w_ro)
        z_b = F.linear(h_b + d_b, w_ro)
        z_ab = F.linear(h_ab + d_ab, w_ro)

        loss_a = _soft_distill_and_cross_partition_loss(z_a, q_a, is_part_a=is_a_a, cross_weight=cross_weight)
        loss_b = _soft_distill_and_cross_partition_loss(z_b, q_b, is_part_a=is_a_b, cross_weight=cross_weight)
        loss_ab = _soft_distill_and_cross_partition_loss(z_ab, q_ab, is_part_a=is_a_ab, cross_weight=cross_weight)

        lm_loss = (d_lm ** 2).mean()
        ood_loss = (d_ood ** 2).mean()
        task_delta_loss = ((d_a ** 2).mean() + (d_b ** 2).mean() + (d_ab ** 2).mean()) / 3.0

        total = (
            0.5 * (loss_a + loss_b)
            + ab_loss_weight * loss_ab
            + lm_zero_reg * lm_loss
            + ood_zero_reg * ood_loss
            + task_delta_reg * task_delta_loss
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(reconciler.parameters(), max_norm=2.0)
        opt.step()

    with torch.no_grad():
        z_a1 = F.linear(reconciler(h_a), w_ro)
        z_b1 = F.linear(reconciler(h_b), w_ro)
        z_ab1 = F.linear(reconciler(h_ab), w_ro)
        ce_after = float(
            (
                -(q_a * F.log_softmax(z_a1, dim=-1)).sum(dim=-1).mean()
                + -(q_b * F.log_softmax(z_b1, dim=-1)).sum(dim=-1).mean()
                + -(q_ab * F.log_softmax(z_ab1, dim=-1)).sum(dim=-1).mean()
            ).item()
            / 3.0
        )
        lm_rel_shift = float(
            (reconciler.residual_delta(h_lm).norm(dim=-1) / h_lm.norm(dim=-1).clamp_min(1e-8)).mean().item()
        )
        task_rel_shift = float(
            (reconciler.residual_delta(h_ab).norm(dim=-1) / h_ab.norm(dim=-1).clamp_min(1e-8)).mean().item()
        )
        syn_a_hijack = float((z_a1.argmax(dim=-1) >= 8).float().mean().item())
        syn_b_hijack = float((z_b1.argmax(dim=-1) < 8).float().mean().item())

    return reconciler, {
        "method": "datafree_residual_mlp",
        "real_old_replay_bytes": 0,
        "extra_inference_params": reconciler.parameter_count,
        "rank": int(rank),
        "init_output_shift_max_abs": init_shift_max,
        "final_alpha": float(reconciler.alpha.detach().item()),
        "steps": steps,
        "syn_ce_before": ce_before,
        "syn_ce_after": ce_after,
        "syn_a_hijack_after": syn_a_hijack,
        "syn_b_hijack_after": syn_b_hijack,
        "syn_lm_relative_hidden_shift": lm_rel_shift,
        "syn_ab_relative_hidden_shift": task_rel_shift,
    }


__all__ = [
    "DataFreeResidualMLPReconciler",
    "FoldableLinearReconciler",
    "TwinCompressedFactor",
    "TwinDynamicRouter",
    "TwinExclusiveLoRALinear",
    "TwinMergingArtifact",
    "build_twin_merging_system",
    "compress_exclusive_svd",
    "fit_datafree_linear_foldable",
    "fit_datafree_residual_mlp",
    "fit_linear_probe_64cal",
]
