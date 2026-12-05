"""TLC-Assemble (CREST + SPARC, 0 replay bytes) and TLC-Fold (Single Dense, 0 extra inference params).

1. TLC-Assemble + CREST + SPARC (`method5_tlc_assemble_sparc`):
   - Strictly 0 replay bytes (`replay_bytes == 0`): never accesses `cal_A` or `cal_B`.
   - Frozen Qwen3.5-0.8B backbone + physically isolated Expert A & Expert B LoRA channels.
   - `CRESTPrototypeRouter`: frozen multi-prototype cosine margin router fitted independently
     on each expert's own training hidden states (`train_A` for A; `train_B` for B), with a
     similarity rejection gate falling back to frozen base on general LM text (`delta_lm_nll == 0.0`).
   - `SPARCZeroReplayCalibrator`: zero-replay partitioned readout scale & center calibration
     computed purely from each expert's own training-time in-domain logit statistics (3 scalars
     per partition) + CREST confidence partition prior.

2. TLC-Fold Single Dense (`method6_tlc_fold_single_dense`):
   - Strictly 0 extra inference parameters (`extra_inference_params == 0`): all MLP edits
     folded into native `nn.Linear` dense weights and all readout calibration / negative-sample
     suppression folded directly into the single `[16, D]` readout weight matrix.
   - Stage 1: Black-box `Sep-CMA-ES` search over layerwise/projection merge recipe `alpha*`
     combining `(Delta_A, Delta_B)` into a single dense delta tensor.
   - Stage 2: Lightweight readout calibration + Negative-Sample Wrong-Answer Suppression (NSR)
     directly on the single readout matrix with strict drift guard & fold equivalence audit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.merge_search import SepCMAES
from research_rl.blackbox_tlc_nsr.qwen_experts import LoRAFactors
from research_rl.c1_advisor_baselines.baselines_prior import weight_align_readout


# ---------------------------------------------------------------------------
# 1. CREST: Frozen Multi-Prototype Margin Router (0 replay bytes)
# ---------------------------------------------------------------------------


def fit_spherical_prototypes(
    hidden_states: Tensor,
    *,
    num_prototypes: int = 4,
    iters: int = 25,
    seed: int = 0,
) -> tuple[Tensor, dict[str, float]]:
    """Fit K L2-normalized spherical k-means prototypes on one expert's own training features."""
    x = hidden_states.detach().to(device="cpu", dtype=torch.float32)
    if x.ndim != 2 or x.shape[0] < num_prototypes:
        raise ValueError(f"Expected 2D hidden_states with N >= {num_prototypes}, got {tuple(x.shape)}")
    x = F.normalize(x, p=2, dim=-1, eps=1e-8)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Deterministic k-means++ style initialization on the unit hypersphere
    n = x.shape[0]
    first = int(torch.randint(0, n, (1,), generator=gen).item())
    chosen = [first]
    while len(chosen) < num_prototypes:
        centers = x[chosen]  # [c, D]
        sims = (x @ centers.T).amax(dim=-1)  # max cosine sim to existing centers
        dists = (1.0 - sims).clamp_min(1e-6)
        probs = dists / dists.sum()
        nxt = int(torch.multinomial(probs, 1, generator=gen).item())
        chosen.append(nxt)

    prototypes = x[chosen].clone()
    for _ in range(iters):
        sims = x @ prototypes.T  # [N, K]
        assign = sims.argmax(dim=-1)
        new_proto = prototypes.clone()
        for k in range(num_prototypes):
            members = x[assign == k]
            if members.shape[0] > 0:
                new_proto[k] = F.normalize(members.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-8)[0]
        if torch.allclose(new_proto, prototypes, atol=1e-6):
            prototypes = new_proto
            break
        prototypes = new_proto

    max_sims = (x @ prototypes.T).amax(dim=-1)
    stats = {
        "mean_sim": float(max_sims.mean().item()),
        "std_sim": float(max_sims.std(unbiased=False).item()),
        "min_sim": float(max_sims.min().item()),
        "q05_sim": float(torch.quantile(max_sims, 0.05).item()),
    }
    return prototypes, stats


class CRESTPrototypeRouter(nn.Module):
    """Zero-replay frozen multi-prototype margin router with base-model rejection gate."""

    def __init__(
        self,
        prototypes_a: Tensor,
        prototypes_b: Tensor,
        *,
        min_similarity: float = 0.65,
        margin: float = 0.03,
        temperature: float = 0.03,
    ) -> None:
        super().__init__()
        pa = F.normalize(prototypes_a.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        pb = F.normalize(prototypes_b.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        if pa.ndim != 2 or pb.ndim != 2 or pa.shape[1] != pb.shape[1]:
            raise ValueError("Prototypes A and B must be 2D [K, D] with matching hidden dim")
        self.register_buffer("prototypes_a", pa)
        self.register_buffer("prototypes_b", pb)
        self.min_similarity = float(min_similarity)
        self.margin = float(margin)
        self.temperature = float(temperature)

    @property
    def parameter_count(self) -> int:
        return int(self.prototypes_a.numel() + self.prototypes_b.numel())

    @torch.no_grad()
    def route(self, hidden: Tensor) -> dict[str, Tensor]:
        """Compute per-example gates (g_a, g_b), similarities, margins, and rejection mask."""
        h = F.normalize(hidden.detach().to(device=self.prototypes_a.device, dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        sim_a = (h @ self.prototypes_a.T).amax(dim=-1).clamp(-1.0, 1.0)
        sim_b = (h @ self.prototypes_b.T).amax(dim=-1).clamp(-1.0, 1.0)
        best = torch.maximum(sim_a, sim_b)
        margin = sim_a - sim_b
        abs_margin = margin.abs()

        rejected = best < self.min_similarity
        crisp = (~rejected) & (abs_margin >= self.margin)
        soft = (~rejected) & (~crisp)

        # Soft blend in ambiguous / compositional zone
        pair_logits = torch.stack([sim_a, sim_b], dim=-1) / max(self.temperature, 1e-4)
        soft_probs = pair_logits.softmax(dim=-1)

        g_a = torch.zeros_like(sim_a)
        g_b = torch.zeros_like(sim_b)

        # Crisp routing
        g_a = torch.where(crisp & (margin > 0), torch.ones_like(g_a), g_a)
        g_b = torch.where(crisp & (margin <= 0), torch.ones_like(g_b), g_b)
        # Soft routing
        g_a = torch.where(soft, soft_probs[:, 0], g_a)
        g_b = torch.where(soft, soft_probs[:, 1], g_b)

        return {
            "g_a": g_a,
            "g_b": g_b,
            "sim_a": sim_a,
            "sim_b": sim_b,
            "margin": margin,
            "rejected": rejected,
            "crisp": crisp,
            "soft": soft,
        }


# ---------------------------------------------------------------------------
# 2. SPARC: Zero-Replay Partitioned Readout Scale Calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PartitionSummaryStats:
    """Self-recorded summary statistics from one expert's own training split (0 replay bytes)."""

    mean_logit: float
    std_logit: float
    top1_mean: float

    @classmethod
    def from_in_domain_logits(cls, logits_partition: Tensor) -> PartitionSummaryStats:
        z = logits_partition.detach().to(device="cpu", dtype=torch.float32)
        if z.ndim != 2 or z.shape[0] < 1:
            raise ValueError("Expected 2D [N, C_part] in-domain logits")
        return cls(
            mean_logit=float(z.mean().item()),
            std_logit=float(z.std(unbiased=False).clamp_min(1e-4).item()),
            top1_mean=float(z.amax(dim=-1).mean().item()),
        )


class SPARCZeroReplayCalibrator:
    """Zero-replay partitioned readout scale & center calibration + CREST gate prior.

    Uses ONLY the 3 scalar summary stats saved independently during Expert A's and Expert B's
    own training sessions (0 replay bytes!).
    """

    def __init__(
        self,
        stats_a: PartitionSummaryStats,
        stats_b: PartitionSummaryStats,
        *,
        old_indices: Sequence[int] = tuple(range(0, 8)),
        new_indices: Sequence[int] = tuple(range(8, 16)),
        crest_prior_weight: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        self.stats_a = stats_a
        self.stats_b = stats_b
        self.old_indices = tuple(old_indices)
        self.new_indices = tuple(new_indices)
        self.crest_prior_weight = float(crest_prior_weight)
        self.eps = float(eps)

        # Canonical shared scale & center derived purely from the two partition summaries
        self.ref_std = math.sqrt(max(stats_a.std_logit, eps) * max(stats_b.std_logit, eps))
        self.ref_mean = 0.5 * (stats_a.mean_logit + stats_b.mean_logit)
        self.scale_a = min(2.0, max(0.5, self.ref_std / max(stats_a.std_logit, eps)))
        self.scale_b = min(2.0, max(0.5, self.ref_std / max(stats_b.std_logit, eps)))

    @property
    def extra_inference_params(self) -> int:
        # 2 scales + 2 centers + 1 prior weight = 5 scalars
        return 5

    @property
    def replay_bytes(self) -> int:
        return 0

    def calibrate_logits(
        self,
        raw_logits: Tensor,
        *,
        g_a: Tensor | None = None,
        g_b: Tensor | None = None,
        rejected: Tensor | None = None,
    ) -> Tensor:
        """Align partition A and partition B logit scales/centers with zero replay data."""
        z = raw_logits.float()
        old_idx = torch.tensor(self.old_indices, dtype=torch.long, device=z.device)
        new_idx = torch.tensor(self.new_indices, dtype=torch.long, device=z.device)

        z_a = z.index_select(-1, old_idx)
        z_b = z.index_select(-1, new_idx)

        cal_a = (z_a - self.stats_a.mean_logit) * self.scale_a + self.ref_mean
        cal_b = (z_b - self.stats_b.mean_logit) * self.scale_b + self.ref_mean

        if g_a is not None and g_b is not None and self.crest_prior_weight > 0.0:
            ga = g_a.to(device=z.device, dtype=torch.float32).unsqueeze(-1)
            gb = g_b.to(device=z.device, dtype=torch.float32).unsqueeze(-1)
            prior_a = self.crest_prior_weight * torch.log(ga.clamp_min(1e-4))
            prior_b = self.crest_prior_weight * torch.log(gb.clamp_min(1e-4))
            if rejected is not None:
                active = (~rejected.to(device=z.device)).to(torch.float32).unsqueeze(-1)
                prior_a = prior_a * active
                prior_b = prior_b * active
            cal_a = cal_a + prior_a
            cal_b = cal_b + prior_b

        out = z.clone()
        out.index_copy_(-1, old_idx, cal_a)
        out.index_copy_(-1, new_idx, cal_b)
        return out

    def report(self) -> dict[str, object]:
        return {
            "replay_bytes": 0,
            "extra_inference_params": self.extra_inference_params,
            "scale_a": self.scale_a,
            "scale_b": self.scale_b,
            "mean_a": self.stats_a.mean_logit,
            "mean_b": self.stats_b.mean_logit,
            "std_a": self.stats_a.std_logit,
            "std_b": self.stats_b.std_logit,
            "ref_std": self.ref_std,
            "ref_mean": self.ref_mean,
            "crest_prior_weight": self.crest_prior_weight,
        }


# ---------------------------------------------------------------------------
# 3. Physically Isolated Dual-Channel LoRA Wrapper for TLC-Assemble
# ---------------------------------------------------------------------------


class DualChannelLoRALinear(nn.Module):
    """Physically isolated dual-expert LoRA wrapper on a frozen base Linear layer.

    Forward:
      y = W_base x + g_A * scale_A * B_A (A_A x) + g_B * scale_B * B_B (A_B x)
    where per-example gates (g_A, g_B) are supplied by CRESTPrototypeRouter.
    When g_A == 0 and g_B == 0 (rejected LM input), output is bit-exact base_out.
    """

    def __init__(
        self,
        dense: nn.Linear,
        factor_a: LoRAFactors,
        factor_b: LoRAFactors,
    ) -> None:
        super().__init__()
        self.dense = dense
        device = dense.weight.device
        self.register_buffer("a_a", factor_a.a.detach().to(device=device, dtype=torch.float32).clone())
        self.register_buffer("b_a", factor_a.b.detach().to(device=device, dtype=torch.float32).clone())
        self.register_buffer("a_b", factor_b.a.detach().to(device=device, dtype=torch.float32).clone())
        self.register_buffer("b_b", factor_b.b.detach().to(device=device, dtype=torch.float32).clone())
        self.scale_a = float(factor_a.scale)
        self.scale_b = float(factor_b.scale)
        self._gate_a: Tensor | None = None
        self._gate_b: Tensor | None = None

    def set_gates(self, g_a: Tensor | None, g_b: Tensor | None) -> None:
        self._gate_a = g_a
        self._gate_b = g_b

    @property
    def extra_param_count(self) -> int:
        return int(self.a_a.numel() + self.b_a.numel() + self.a_b.numel() + self.b_b.numel())

    def forward(self, values: Tensor) -> Tensor:
        base_out = self.dense(values)
        if self._gate_a is None or self._gate_b is None:
            return base_out
        ga = self._gate_a.to(device=values.device, dtype=torch.float32)
        gb = self._gate_b.to(device=values.device, dtype=torch.float32)
        if not (bool(ga.any().item()) or bool(gb.any().item())):
            return base_out
        while ga.ndim < values.ndim:
            ga = ga.unsqueeze(-1)
            gb = gb.unsqueeze(-1)
        x_f = values.float()
        res_a = F.linear(F.linear(x_f, self.a_a), self.b_a) * self.scale_a
        res_b = F.linear(F.linear(x_f, self.a_b), self.b_b) * self.scale_b
        return (base_out.float() + ga * res_a + gb * res_b).to(base_out.dtype)


# ---------------------------------------------------------------------------
# 4. TLC-Fold (Single Dense, 0 Extra Inference Params): Sep-CMA-ES + NSR
# ---------------------------------------------------------------------------

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)\.weight$")


class LayerwiseMergeRecipeSpace:
    """Continuous merge recipe space for black-box Sep-CMA-ES folding into a single dense model."""

    def __init__(self, deltas_a: Mapping[str, Tensor], deltas_b: Mapping[str, Tensor]) -> None:
        if set(deltas_a.keys()) != set(deltas_b.keys()):
            raise ValueError("RecipeSpace requires identical parameter keys")
        self.deltas_a = {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in deltas_a.items()}
        self.deltas_b = {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in deltas_b.items()}
        self.targets: dict[str, tuple[int, str]] = {}
        layers_set: set[int] = set()
        for name in sorted(self.deltas_a):
            m = _LAYER_RE.search(name)
            if m is None:
                # Fallback for synthetic/unit-test tensor names
                layer_idx = len(layers_set)
                mod_name = name
            else:
                layer_idx = int(m.group(1))
                mod_name = m.group(2)
            self.targets[name] = (layer_idx, mod_name)
            layers_set.add(layer_idx)
        self.layers = sorted(layers_set)
        self.coordinates: list[str] = []
        for layer in self.layers:
            for field in ("a_scale", "b_scale", "trim_ratio", "conflict_keep"):
                self.coordinates.append(f"layers.{layer}.{field}")
        self.coordinates.append("readout_gamma_delta")

    @property
    def dim(self) -> int:
        return len(self.coordinates)

    def decode(self, vector: np.ndarray) -> tuple[dict[str, dict[str, float]], float]:
        if len(vector) != self.dim or not np.isfinite(vector).all():
            raise ValueError(f"Expected finite recipe vector of length {self.dim}")
        c = dict(zip(self.coordinates, np.tanh(vector), strict=True))
        per_layer: dict[str, dict[str, float]] = {}
        for name, (layer, _mod) in self.targets.items():
            prefix = f"layers.{layer}."
            per_layer[name] = {
                "a_scale": float(0.85 + 0.45 * c[prefix + "a_scale"]),         # [0.40, 1.30]
                "b_scale": float(0.85 + 0.45 * c[prefix + "b_scale"]),         # [0.40, 1.30]
                "trim_ratio": float(0.55 + 0.40 * c[prefix + "trim_ratio"]),   # [0.15, 0.95]
                "conflict_keep": float(0.45 + 0.45 * c[prefix + "conflict_keep"]),  # [0.00, 0.90]
            }
        readout_gamma_mult = float(math.exp(0.35 * c["readout_gamma_delta"]))  # ~[0.70, 1.42]
        return per_layer, readout_gamma_mult

    def materialize(self, vector: np.ndarray) -> tuple[dict[str, Tensor], float]:
        """Materialize a single dense delta dictionary from recipe vector."""
        per_layer, gamma_mult = self.decode(vector)
        merged: dict[str, Tensor] = {}
        for name in sorted(self.deltas_a):
            cfg = per_layer[name]
            a = self.deltas_a[name] * cfg["a_scale"]
            b = self.deltas_b[name] * cfg["b_scale"]
            # Fast per-tensor quantile trim
            q = max(0.0, min(0.95, 1.0 - cfg["trim_ratio"]))
            if q > 0.0:
                flat_a = a.abs().reshape(-1)
                flat_b = b.abs().reshape(-1)
                # Use kthvalue for exact deterministic threshold
                ka = max(1, min(flat_a.numel(), int(math.floor(q * flat_a.numel())) + 1))
                kb = max(1, min(flat_b.numel(), int(math.floor(q * flat_b.numel())) + 1))
                ta = torch.kthvalue(flat_a, ka).values
                tb = torch.kthvalue(flat_b, kb).values
                a = torch.where(a.abs() >= ta, a, torch.zeros_like(a))
                b = torch.where(b.abs() >= tb, b, torch.zeros_like(b))

            # Sign-aware blend: agreeing signs combine fully; conflicting signs damp the losing sign
            elected = (a + b).sign()
            a_win = (a.sign() == elected) | (elected == 0)
            b_win = (b.sign() == elected) | (elected == 0)
            a_eff = torch.where(a_win, a, a * cfg["conflict_keep"])
            b_eff = torch.where(b_win, b, b * cfg["conflict_keep"])
            merged[name] = a_eff + b_eff
        return merged, gamma_mult


def run_tlc_fold_sep_cmaes(
    deltas_a: Mapping[str, Tensor],
    deltas_b: Mapping[str, Tensor],
    base_readout_merged: Tensor,
    evaluate_candidate: Callable[[dict[str, Tensor], Tensor], dict[str, float]],
    *,
    population_size: int = 6,
    generations: int = 4,
    sigma: float = 0.6,
    seed: int = 0,
    old_indices: Sequence[int] = tuple(range(0, 8)),
    new_indices: Sequence[int] = tuple(range(8, 16)),
) -> tuple[dict[str, Tensor], Tensor, dict[str, object]]:
    """Stage 1 of TLC-Fold: Black-box Sep-CMA-ES search for single-dense merged weights.

    `evaluate_candidate(deltas, readout_weight)` returns dict containing at least:
      `acc_a`, `acc_b`, `hijack_rate`, `cal_nll`.
    """
    space = LayerwiseMergeRecipeSpace(deltas_a, deltas_b)
    wa_readout, wa_info = weight_align_readout(
        base_readout_merged, old_indices=old_indices, new_indices=new_indices
    )
    new_idx = torch.tensor(list(new_indices), dtype=torch.long)

    optimizer = SepCMAES(dimension=space.dim, population_size=population_size, sigma=sigma)
    rng = np.random.default_rng(int(seed) * 97 + 13)

    best_score = -1e18
    best_vec = np.zeros(space.dim, dtype=np.float64)
    best_metrics: dict[str, float] = {}
    history: list[dict[str, object]] = []

    def _fitness(m: dict[str, float]) -> float:
        acc_a = float(m["acc_a"])
        acc_b = float(m["acc_b"])
        hijack = float(m["hijack_rate"])
        nll = float(m["cal_nll"])
        bal_min = min(acc_a, acc_b)
        return 0.5 * acc_a + 0.5 * acc_b + 0.25 * bal_min - 0.60 * hijack - 0.12 * nll

    # Evaluate center (zero vector = balanced + WA readout) first as anchor
    init_deltas, init_gmult = space.materialize(best_vec)
    init_ro = wa_readout.clone()
    init_ro[new_idx] = init_ro[new_idx] * init_gmult
    init_metrics = evaluate_candidate(init_deltas, init_ro)
    best_score = _fitness(init_metrics)
    best_metrics = dict(init_metrics)

    for gen in range(generations):
        noise = rng.standard_normal(size=(population_size, space.dim))
        shift = np.zeros(space.dim, dtype=np.float64)
        pop = optimizer.sample(noise, shift)
        scores: list[float] = []
        gen_rows: list[dict[str, float]] = []
        for idx in range(population_size):
            vec = pop[idx]
            cand_deltas, gmult = space.materialize(vec)
            cand_ro = wa_readout.clone()
            cand_ro[new_idx] = cand_ro[new_idx] * gmult
            m = evaluate_candidate(cand_deltas, cand_ro)
            fit = _fitness(m)
            scores.append(fit)
            gen_rows.append({"fitness": fit, **m})
            if fit > best_score:
                best_score = fit
                best_vec = vec.copy()
                best_metrics = dict(m)
        order = np.argsort([-s for s in scores])
        optimizer.update(pop, order)
        history.append({
            "generation": gen,
            "best_fitness_in_gen": float(max(scores)),
            "mean_fitness_in_gen": float(np.mean(scores)),
            "best_so_far": float(best_score),
            "sigma": float(optimizer.sigma),
        })

    best_deltas, best_gmult = space.materialize(best_vec)
    best_readout = wa_readout.clone()
    best_readout[new_idx] = best_readout[new_idx] * best_gmult

    return best_deltas, best_readout, {
        "dim": space.dim,
        "population_size": population_size,
        "generations": generations,
        "candidates_evaluated": 1 + population_size * generations,
        "wa_init_gamma": wa_info["gamma"],
        "best_readout_gamma_mult": best_gmult,
        "best_fitness": float(best_score),
        "best_cal_metrics": best_metrics,
        "history": history,
    }


def nsr_readout_finetune_single_dense(
    readout_weight: Tensor,
    cal_hidden: Tensor,
    cal_labels: Tensor,
    *,
    old_indices: Sequence[int] = tuple(range(0, 8)),
    new_indices: Sequence[int] = tuple(range(8, 16)),
    steps: int = 45,
    lr: float = 1.5e-3,
    nsr_weight: float = 0.6,
    anchor_reg: float = 0.25,
    max_norm_ratio: float = 1.25,
) -> tuple[Tensor, dict[str, object]]:
    """Stage 2 of TLC-Fold: Lightweight readout calibration + Negative-Sample Wrong-Answer Suppression (NSR).

    Updates the single `[16, D]` readout matrix directly in-place (keeping `extra_inference_params == 0`)
    with strict row-norm bounding so general LM logits cannot drift, using:
      L = CE(W h, y) + nsr_weight * Unlikelihood(wrong_partition_top_classes) + anchor_reg * ||W - W_0||_F^2
    """
    w0 = readout_weight.detach().to(device="cpu", dtype=torch.float32).clone()
    h = cal_hidden.detach().to(device="cpu", dtype=torch.float32)
    y = cal_labels.detach().to(device="cpu", dtype=torch.long)
    if w0.ndim != 2 or h.ndim != 2 or y.ndim != 1 or h.shape[0] != y.shape[0] or h.shape[1] != w0.shape[1]:
        raise ValueError("Shape mismatch in nsr_readout_finetune_single_dense")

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

        # NSR negative-sample wrong-answer suppression: unlikelihood on wrong classes,
        # especially emphasizing cross-partition hijack mass.
        probs = logits.softmax(dim=-1)
        correct_mask = F.one_hot(y, num_classes=w0.shape[0]).to(torch.bool)
        wrong_probs = probs.masked_fill(correct_mask, 0.0)
        # Penalize total wrong-partition probability mass (crushes cross-domain hijacking)
        cross_mask = torch.zeros_like(probs)
        if is_old.any():
            cross_mask[is_old.unsqueeze(1) & (torch.arange(w0.shape[0]).unsqueeze(0) >= len(old_indices))] = 1.0
        if (~is_old).any():
            cross_mask[(~is_old).unsqueeze(1) & (torch.arange(w0.shape[0]).unsqueeze(0) < len(old_indices))] = 1.0
        cross_mass = (probs * cross_mask).sum(dim=-1).clamp(max=1.0 - 1e-6)
        top_wrong = wrong_probs.amax(dim=-1).clamp(max=1.0 - 1e-6)
        nsr_loss = -torch.log(1.0 - cross_mass).mean() - 0.5 * torch.log(1.0 - top_wrong).mean()

        # L2 anchor to preserve base geometry & prevent LM drift
        anchor_loss = ((w - w0) ** 2).sum() / float(w0.shape[0])
        loss = ce_loss + nsr_weight * nsr_loss + anchor_reg * anchor_loss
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
        "steps": steps,
        "lr": lr,
        "nsr_weight": nsr_weight,
        "anchor_reg": anchor_reg,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "acc_before": acc_before,
        "acc_after": acc_after,
        "cal_hijack_before": hijack_before,
        "cal_hijack_after": hijack_after,
        "weight_delta_l2": float((w_final - w0).norm().item()),
        "extra_inference_params": 0,
    }


__all__ = [
    "CRESTPrototypeRouter",
    "DualChannelLoRALinear",
    "LayerwiseMergeRecipeSpace",
    "PartitionSummaryStats",
    "SPARCZeroReplayCalibrator",
    "fit_spherical_prototypes",
    "nsr_readout_finetune_single_dense",
    "run_tlc_fold_sep_cmaes",
]
