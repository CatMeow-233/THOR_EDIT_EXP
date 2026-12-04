"""NeuralTicketTracerNet: blackbox activation + weight lottery-ticket path tracer."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .guards import assert_zero_hooks, count_hooks

FEATURE_NAMES: tuple[str, ...] = (
    "task_mean_abs",
    "task_std",
    "task_sparsity",
    "task_p90",
    "contrast_score",
    "output_sensitivity",
    "w_in_l2",
    "w_out_l2",
    "w_l1_l2_ratio",
    "w_kurtosis",
    "w_path_energy",
    "depth_norm",
    "depth_sin",
    "depth_cos",
)
NUM_NEURON_FEATURES = len(FEATURE_NAMES)


@dataclass(frozen=True)
class TrackedLayerSpec:
    """Descriptor for one tracked teacher MLP block."""

    layer_index: int
    mlp_path: str
    down_proj_path: str
    in_proj_paths: tuple[str, ...]
    width: int


def discover_tracked_layers(model: nn.Module, *, top_blocks: int = 4) -> tuple[TrackedLayerSpec, ...]:
    """Discover the top-N Transformer MLP blocks to trace (supports Qwen3.5 and generic MLP blocks)."""
    # Try standard HuggingFace Qwen / Llama layout: model.model.layers[i].mlp.{gate_proj,up_proj,down_proj}
    layer_container = None
    prefix = ""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layer_container = model.model.layers
        prefix = "model.layers"
    elif hasattr(model, "layers"):
        layer_container = model.layers
        prefix = "layers"
    elif hasattr(model, "blocks"):
        layer_container = model.blocks
        prefix = "blocks"
    else:
        raise ValueError(f"Cannot locate Transformer layer stack on {type(model).__name__}")

    total_layers = len(layer_container)
    if top_blocks < 1 or top_blocks > total_layers:
        raise ValueError(f"top_blocks={top_blocks} invalid for model with {total_layers} layers")

    specs: list[TrackedLayerSpec] = []
    for idx in range(total_layers - top_blocks, total_layers):
        block = layer_container[idx]
        mlp_attr = "mlp" if hasattr(block, "mlp") else "ffn"
        mlp = getattr(block, mlp_attr)
        mlp_path = f"{prefix}.{idx}.{mlp_attr}"
        if hasattr(mlp, "down_proj"):
            down_attr = "down_proj"
            in_attrs = tuple(a for a in ("gate_proj", "up_proj") if hasattr(mlp, a))
        elif hasattr(mlp, "fc2") and hasattr(mlp, "fc1"):
            down_attr = "fc2"
            in_attrs = ("fc1",)
        else:
            raise ValueError(f"Unsupported MLP structure at {mlp_path}: {type(mlp).__name__}")
        down_mod = getattr(mlp, down_attr)
        if not isinstance(down_mod, nn.Linear):
            raise TypeError(f"Expected nn.Linear at {mlp_path}.{down_attr}")
        specs.append(
            TrackedLayerSpec(
                layer_index=idx,
                mlp_path=mlp_path,
                down_proj_path=f"{mlp_path}.{down_attr}",
                in_proj_paths=tuple(f"{mlp_path}.{a}" for a in in_attrs),
                width=int(down_mod.in_features),
            )
        )
    return tuple(specs)


def _extract_weight_fingerprints(
    model: nn.Module,
    specs: Sequence[TrackedLayerSpec],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute 5 blackbox weight geometric statistics per neuron (no analytical assumptions)."""
    per_layer_feats: list[torch.Tensor] = []
    magnitude_scores: dict[str, torch.Tensor] = {}

    for spec in specs:
        down_w = model.get_submodule(spec.down_proj_path).weight.detach().float().cpu()  # [d_model, width]
        in_ws = [model.get_submodule(p).weight.detach().float().cpu() for p in spec.in_proj_paths]  # each [width, d_model]

        # Output column L2 norm: ||W_down[:, i]||_2
        w_out_l2 = down_w.norm(dim=0)  # [width]
        in_l2s = [w.norm(dim=1) for w in in_ws]  # each [width]
        w_in_l2 = torch.stack(in_l2s, dim=0).mean(dim=0)  # [width]

        # Path energy product: ||W_out[:, i]||_2 * geom_mean(||W_in[i, :]||_2)
        if len(in_l2s) >= 2:
            in_geom = (in_l2s[0] * in_l2s[1]).clamp(min=0.0).sqrt()
        else:
            in_geom = in_l2s[0]
        w_path_energy = w_out_l2 * in_geom

        # Combined neuron profile across output column + input rows for sparsity ratio & kurtosis
        combined = torch.cat([down_w.T] + in_ws, dim=1)  # [width, d_total]
        d_total = combined.shape[1]
        l1 = combined.abs().sum(dim=1)
        l2 = combined.norm(dim=1).clamp(min=1e-8)
        w_l1_l2_ratio = l1 / (l2 * math.sqrt(d_total))

        centered = combined - combined.mean(dim=1, keepdim=True)
        var = centered.pow(2).mean(dim=1).clamp(min=1e-10)
        m4 = centered.pow(4).mean(dim=1)
        w_kurtosis = (m4 / (var * var) - 3.0).clamp(min=-5.0, max=20.0)

        layer_w_feats = torch.stack(
            [w_in_l2, w_out_l2, w_l1_l2_ratio, w_kurtosis, w_path_energy],
            dim=-1,
        )  # [width, 5]
        per_layer_feats.append(layer_w_feats)
        magnitude_scores[spec.down_proj_path] = w_path_energy.clone()

    return torch.stack(per_layer_feats, dim=0), magnitude_scores  # [L, width, 5]


def _pad_sequences(
    sequences: Sequence[Sequence[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in sequences)
    rows = [list(s) + [pad_id] * (max_len - len(s)) for s in sequences]
    mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in sequences]
    return (
        torch.tensor(rows, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.long, device=device),
    )


def _forward_logits(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def _collect_activation_stats(
    model: nn.Module,
    specs: Sequence[TrackedLayerSpec],
    sequences: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    batch_size: int = 4,
    collect_sensitivity: bool = True,
    max_reservoir_tokens: int = 512,
    sparsity_threshold: float = 0.05,
) -> dict[str, dict[str, torch.Tensor]]:
    """Collect read-only forward activation statistics with strict try/finally hook cleanup."""
    assert_zero_hooks(model, context="before_activation_collect")
    was_training = model.training
    model.eval()

    acc: dict[str, dict[str, object]] = {}
    for spec in specs:
        acc[spec.down_proj_path] = {
            "sum_abs": torch.zeros(spec.width, dtype=torch.float64),
            "sum": torch.zeros(spec.width, dtype=torch.float64),
            "sum_sq": torch.zeros(spec.width, dtype=torch.float64),
            "sum_abs_sq": torch.zeros(spec.width, dtype=torch.float64),
            "active": torch.zeros(spec.width, dtype=torch.float64),
            "sum_act_conf": torch.zeros(spec.width, dtype=torch.float64),
            "sum_conf": 0.0,
            "sum_conf_sq": 0.0,
            "count": 0,
            "reservoir": [],
            "reservoir_len": 0,
        }

    batch_captures: dict[str, torch.Tensor] = {}
    handles = []

    def _make_pre_hook(key: str):
        def _hook(_mod, inputs):
            # Capture MLP post-SwiGLU hidden activations entering down_proj: [B, T, width]
            batch_captures[key] = inputs[0].detach().float().cpu()
        return _hook

    try:
        for spec in specs:
            mod = model.get_submodule(spec.down_proj_path)
            handles.append(mod.register_forward_pre_hook(_make_pre_hook(spec.down_proj_path)))

        for start in range(0, len(sequences), batch_size):
            batch_seqs = sequences[start : start + batch_size]
            input_ids, attn_mask = _pad_sequences(batch_seqs, pad_id=pad_id, device=device)
            batch_captures.clear()
            logits = _forward_logits(model, input_ids, attn_mask)

            valid_mask = attn_mask.cpu().bool().reshape(-1)  # [B*T]
            if collect_sensitivity:
                # Blackbox token-level confidence: log p_max = max(logits) - logsumexp(logits)
                flat_logits = logits.detach().float().reshape(-1, logits.shape[-1])[valid_mask.to(logits.device)]
                conf = (flat_logits.max(dim=-1).values - flat_logits.logsumexp(dim=-1)).cpu().double()  # [M]
                del flat_logits
            else:
                conf = None
            del logits

            for spec in specs:
                key = spec.down_proj_path
                act = batch_captures[key].reshape(-1, spec.width)[valid_mask].double()  # [M, width]
                abs_act = act.abs()
                st = acc[key]
                st["sum_abs"] = st["sum_abs"] + abs_act.sum(dim=0)
                st["sum"] = st["sum"] + act.sum(dim=0)
                st["sum_sq"] = st["sum_sq"] + act.pow(2).sum(dim=0)
                st["sum_abs_sq"] = st["sum_abs_sq"] + abs_act.pow(2).sum(dim=0)
                st["active"] = st["active"] + (abs_act > sparsity_threshold).double().sum(dim=0)
                st["count"] = int(st["count"]) + int(act.shape[0])

                if conf is not None:
                    st["sum_act_conf"] = st["sum_act_conf"] + (abs_act * conf[:, None]).sum(dim=0)
                    st["sum_conf"] = float(st["sum_conf"]) + float(conf.sum().item())
                    st["sum_conf_sq"] = float(st["sum_conf_sq"]) + float(conf.pow(2).sum().item())

                if int(st["reservoir_len"]) < max_reservoir_tokens:
                    take = min(int(abs_act.shape[0]), max_reservoir_tokens - int(st["reservoir_len"]))
                    st["reservoir"].append(abs_act[:take].float())
                    st["reservoir_len"] = int(st["reservoir_len"]) + take
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    assert_zero_hooks(model, context="after_activation_collect")

    results: dict[str, dict[str, torch.Tensor]] = {}
    for spec in specs:
        key = spec.down_proj_path
        st = acc[key]
        n = max(1, int(st["count"]))
        mean_abs = st["sum_abs"] / n
        mean_val = st["sum"] / n
        var_val = (st["sum_sq"] / n - mean_val.pow(2)).clamp(min=1e-12)
        std_val = var_val.sqrt()
        var_abs = (st["sum_abs_sq"] / n - mean_abs.pow(2)).clamp(min=1e-12)
        std_abs = var_abs.sqrt()
        sparsity = st["active"] / n

        if st["reservoir"]:
            res_cat = torch.cat(st["reservoir"], dim=0)
            p90 = torch.quantile(res_cat, 0.90, dim=0)
        else:
            p90 = mean_abs.float()

        if collect_sensitivity and n > 1:
            mean_c = float(st["sum_conf"]) / n
            var_c = max(float(st["sum_conf_sq"]) / n - mean_c * mean_c, 1e-12)
            cov = st["sum_act_conf"] / n - mean_abs * mean_c
            corr = (cov / (std_abs * math.sqrt(var_c) + 1e-8)).clamp(min=-1.0, max=1.0)
        else:
            corr = torch.zeros(spec.width, dtype=torch.float64)

        results[key] = {
            "mean_abs": mean_abs.float(),
            "std": std_val.float(),
            "std_abs": std_abs.float(),
            "sparsity": sparsity.float(),
            "p90": p90.float(),
            "output_sensitivity": corr.abs().float(),
        }
    return results


def extract_blackbox_neuron_features(
    model: nn.Module,
    specs: Sequence[TrackedLayerSpec],
    task_sequences: Sequence[Sequence[int]],
    bg_sequences: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    batch_size: int = 4,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Extract standardized [L, width, 14] neuron features combining activation states & blackbox weights."""
    if not task_sequences:
        raise ValueError("task_sequences must be nonempty")
    if not bg_sequences:
        raise ValueError("bg_sequences must be nonempty")

    widths = {s.width for s in specs}
    if len(widths) != 1:
        raise ValueError(f"All tracked MLP layers must share uniform width, got {widths}")

    task_stats = _collect_activation_stats(
        model, specs, task_sequences, pad_id=pad_id, device=device,
        batch_size=batch_size, collect_sensitivity=True,
    )
    bg_stats = _collect_activation_stats(
        model, specs, bg_sequences, pad_id=pad_id, device=device,
        batch_size=batch_size, collect_sensitivity=False,
    )
    weight_feats, magnitude_scores = _extract_weight_fingerprints(model, specs)  # [L, width, 5]

    min_layer = min(s.layer_index for s in specs)
    max_layer = max(s.layer_index for s in specs)
    layer_span = max(1, max_layer - min_layer)

    raw_layers: list[torch.Tensor] = []
    norm_layers: list[torch.Tensor] = []
    activation_scores: dict[str, torch.Tensor] = {}

    for i, spec in enumerate(specs):
        key = spec.down_proj_path
        ts = task_stats[key]
        bs = bg_stats[key]
        contrast = (ts["mean_abs"] - bs["mean_abs"]).abs() / (bs["std_abs"] + 1e-4)

        depth_val = (spec.layer_index - min_layer) / float(layer_span)
        depth_t = torch.full((spec.width,), depth_val, dtype=torch.float32)
        depth_sin = torch.full((spec.width,), math.sin(math.pi * depth_val), dtype=torch.float32)
        depth_cos = torch.full((spec.width,), math.cos(math.pi * depth_val), dtype=torch.float32)

        act_block = torch.stack(
            [
                ts["mean_abs"],
                ts["std"],
                ts["sparsity"],
                ts["p90"],
                contrast,
                ts["output_sensitivity"],
            ],
            dim=-1,
        )  # [width, 6]
        depth_block = torch.stack([depth_t, depth_sin, depth_cos], dim=-1)  # [width, 3]
        full = torch.cat([act_block, weight_feats[i], depth_block], dim=-1)  # [width, 14]
        raw_layers.append(full)

        # Standardize dynamic+weight features (first 11 dims) per layer; keep positional encoding raw
        dyn_w = full[:, :11]
        mu = dyn_w.mean(dim=0, keepdim=True)
        sd = dyn_w.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-5)
        dyn_w_norm = ((dyn_w - mu) / sd).clamp(min=-6.0, max=6.0)
        norm_layers.append(torch.cat([dyn_w_norm, depth_block], dim=-1))
        activation_scores[key] = ts["mean_abs"].clone()

    features = torch.stack(norm_layers, dim=0)  # [L, width, 14]
    raw_meta = {
        "feature_names": FEATURE_NAMES,
        "magnitude_scores": magnitude_scores,
        "activation_scores": activation_scores,
        "raw_features": torch.stack(raw_layers, dim=0),
    }
    return features, raw_meta


class _GatedResidualBlock(nn.Module):
    """Gated residual MLP block for neuron feature representation."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.val_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = torch.sigmoid(self.gate_proj(h)) * F.silu(self.val_proj(h))
        return x + self.out_proj(gated)


class NeuralTicketTracerNet(nn.Module):
    """Lightweight Layer-Aware Gated Residual MLP + Cross-Layer Self-Attention lottery tracer (~140 KB)."""

    def __init__(
        self,
        in_features: int = NUM_NEURON_FEATURES,
        hidden_dim: int = 48,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.in_proj = nn.Linear(in_features, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.block1 = _GatedResidualBlock(hidden_dim)
        self.block2 = _GatedResidualBlock(hidden_dim)

        # Layer-level summary cross-layer self-attention
        self.summary_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.summary_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.summary_norm = nn.LayerNorm(hidden_dim)
        self.summary_gate = nn.Linear(hidden_dim * 2, hidden_dim)

        # Per-neuron-slot cross-layer self-attention across tracked layers L
        self.slot_norm = nn.LayerNorm(hidden_dim)
        self.slot_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)

        # Final neuron importance scoring head
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map [L, width, F] features -> [L, width] raw ticket logits."""
        if features.ndim != 3:
            raise ValueError(f"Expected [L, width, F] tensor, got shape {tuple(features.shape)}")
        h = F.silu(self.in_norm(self.in_proj(features)))  # [L, N, D]
        h = self.block1(h)
        h = self.block2(h)

        # Cross-layer global context via layer summaries: [1, L, D]
        mean_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values
        summary = self.summary_proj(torch.cat([mean_pool, max_pool], dim=-1)).unsqueeze(0)  # [1, L, D]
        attn_sum, _ = self.summary_attn(summary, summary, summary, need_weights=False)
        ctx = self.summary_norm(summary + attn_sum).squeeze(0).unsqueeze(1).expand_as(h)  # [L, N, D]
        fusion_gate = torch.sigmoid(self.summary_gate(torch.cat([h, ctx], dim=-1)))
        h = h + fusion_gate * ctx

        # Cross-layer self-attention across L tracked blocks per aligned neuron slot: [N, L, D]
        h_slot = self.slot_norm(h).transpose(0, 1)  # [N, L, D]
        slot_out, _ = self.slot_attn(h_slot, h_slot, h_slot, need_weights=False)
        h = h + slot_out.transpose(0, 1)  # [L, N, D]

        logits = self.score_head(self.head_norm(h)).squeeze(-1)  # [L, N]
        return logits

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


def straight_through_topk_mask(
    logits: torch.Tensor,
    keep_ratio: float,
    *,
    tau: float = 1.0,
    training: bool = False,
    noise_scale: float = 0.2,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Straight-Through Top-K + Gumbel-Sigmoid binary mask preserving exact sparsity."""
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")

    if training and noise_scale > 0.0:
        u = torch.rand(logits.shape, generator=generator, device="cpu", dtype=logits.dtype).to(logits.device)
        u = u.clamp(min=1e-5, max=1.0 - 1e-5)
        logistic_noise = torch.log(u) - torch.log(1.0 - u)
        noisy = (logits + noise_scale * logistic_noise) / tau
    else:
        noisy = logits / tau

    probs = torch.sigmoid(noisy)
    width = logits.shape[-1]
    k = max(1, min(width, int(round(keep_ratio * width))))
    topk_indices = torch.topk(probs, k=k, dim=-1, largest=True, sorted=False).indices
    hard_mask = torch.zeros_like(probs)
    hard_mask.scatter_(-1, topk_indices, 1.0)
    ste_mask = hard_mask - probs.detach() + probs
    return ste_mask, hard_mask, probs


@dataclass
class TicketPathArtifact:
    """Structured lottery ticket path exported by NeuralTicketTracerNet (or baseline extractors)."""

    method: str
    keep_ratio: float
    layer_names: tuple[str, ...]
    layer_indices: tuple[int, ...]
    layer_widths: dict[str, int]
    indices: dict[str, list[int]]
    scores: dict[str, torch.Tensor]
    importance_weights: dict[str, torch.Tensor]
    seed: int = 0
    tracer_stats: dict[str, object] = field(default_factory=dict)
    fidelity_self_check: dict[str, object] = field(default_factory=dict)

    def binary_mask(self, layer_name: str, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        width = self.layer_widths[layer_name]
        mask = torch.zeros(width, dtype=dtype, device=device)
        mask[self.indices[layer_name]] = 1.0
        return mask

    def actual_keep_ratio(self) -> float:
        kept = sum(len(self.indices[name]) for name in self.layer_names)
        total = sum(self.layer_widths[name] for name in self.layer_names)
        return float(kept) / float(max(1, total))

    def summary_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "seed": self.seed,
            "target_keep_ratio": self.keep_ratio,
            "actual_keep_ratio": self.actual_keep_ratio(),
            "layer_names": list(self.layer_names),
            "layer_indices": list(self.layer_indices),
            "layer_widths": dict(self.layer_widths),
            "kept_per_layer": {name: len(self.indices[name]) for name in self.layer_names},
            "importance_weight_stats": {
                name: {
                    "min": float(self.importance_weights[name].min().item()),
                    "mean": float(self.importance_weights[name].mean().item()),
                    "max": float(self.importance_weights[name].max().item()),
                }
                for name in self.layer_names
            },
            "tracer_stats": self.tracer_stats,
            "fidelity_self_check": self.fidelity_self_check,
        }

    def save(self, artifact_dir: Path | str) -> tuple[Path, Path]:
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pt_path = out_dir / "ticket_path.pt"
        json_path = out_dir / "ticket_path_summary.json"
        payload = {
            "method": self.method,
            "keep_ratio": self.keep_ratio,
            "layer_names": list(self.layer_names),
            "layer_indices": list(self.layer_indices),
            "layer_widths": dict(self.layer_widths),
            "indices": {k: list(v) for k, v in self.indices.items()},
            "scores": {k: v.detach().cpu().float() for k, v in self.scores.items()},
            "importance_weights": {k: v.detach().cpu().float() for k, v in self.importance_weights.items()},
            "seed": self.seed,
            "tracer_stats": self.tracer_stats,
            "fidelity_self_check": self.fidelity_self_check,
        }
        torch.save(payload, pt_path)
        json_path.write_text(
            json.dumps(self.summary_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return pt_path, json_path

    @classmethod
    def load(cls, artifact_dir_or_file: Path | str) -> "TicketPathArtifact":
        p = Path(artifact_dir_or_file)
        pt_path = p if p.is_file() else (p / "ticket_path.pt")
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        return cls(
            method=str(data["method"]),
            keep_ratio=float(data["keep_ratio"]),
            layer_names=tuple(data["layer_names"]),
            layer_indices=tuple(int(i) for i in data["layer_indices"]),
            layer_widths={str(k): int(v) for k, v in data["layer_widths"].items()},
            indices={str(k): [int(i) for i in v] for k, v in data["indices"].items()},
            scores={str(k): v.float() for k, v in data["scores"].items()},
            importance_weights={str(k): v.float() for k, v in data["importance_weights"].items()},
            seed=int(data.get("seed", 0)),
            tracer_stats=dict(data.get("tracer_stats", {})),
            fidelity_self_check=dict(data.get("fidelity_self_check", {})),
        )


def build_full_dense_ticket(specs: Sequence[TrackedLayerSpec]) -> TicketPathArtifact:
    """100% dense baseline (all neurons kept with uniform weight 1.0) for Arm 2 FitNets."""
    layer_names = tuple(s.down_proj_path for s in specs)
    layer_indices = tuple(s.layer_index for s in specs)
    layer_widths = {s.down_proj_path: s.width for s in specs}
    indices = {s.down_proj_path: list(range(s.width)) for s in specs}
    scores = {s.down_proj_path: torch.ones(s.width, dtype=torch.float32) for s in specs}
    weights = {s.down_proj_path: torch.ones(s.width, dtype=torch.float32) for s in specs}
    return TicketPathArtifact(
        method="full_dense",
        keep_ratio=1.0,
        layer_names=layer_names,
        layer_indices=layer_indices,
        layer_widths=layer_widths,
        indices=indices,
        scores=scores,
        importance_weights=weights,
    )


def build_random_ticket(
    specs: Sequence[TrackedLayerSpec],
    *,
    keep_ratio: float = 0.25,
    seed: int = 0,
) -> TicketPathArtifact:
    """Random sparse baseline matching exact keep_ratio (Arm 3 litmus control)."""
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + 42)
    layer_names = tuple(s.down_proj_path for s in specs)
    layer_indices = tuple(s.layer_index for s in specs)
    layer_widths = {s.down_proj_path: s.width for s in specs}
    indices: dict[str, list[int]] = {}
    scores: dict[str, torch.Tensor] = {}
    weights: dict[str, torch.Tensor] = {}
    for spec in specs:
        k = max(1, min(spec.width, int(round(keep_ratio * spec.width))))
        raw = torch.rand(spec.width, generator=gen, dtype=torch.float32)
        chosen = sorted(int(i) for i in torch.topk(raw, k=k).indices.tolist())
        indices[spec.down_proj_path] = chosen
        scores[spec.down_proj_path] = raw
        weights[spec.down_proj_path] = torch.ones(k, dtype=torch.float32)
    return TicketPathArtifact(
        method="random_ticket",
        keep_ratio=keep_ratio,
        layer_names=layer_names,
        layer_indices=layer_indices,
        layer_widths=layer_widths,
        indices=indices,
        scores=scores,
        importance_weights=weights,
        seed=seed,
    )


def build_magnitude_ticket(
    model: nn.Module,
    specs: Sequence[TrackedLayerSpec],
    *,
    keep_ratio: float = 0.25,
    seed: int = 0,
) -> TicketPathArtifact:
    """Classical static weight magnitude (|W| path energy) lottery baseline (Arm 4 litmus control)."""
    _, mag_scores = _extract_weight_fingerprints(model, specs)
    layer_names = tuple(s.down_proj_path for s in specs)
    layer_indices = tuple(s.layer_index for s in specs)
    layer_widths = {s.down_proj_path: s.width for s in specs}
    indices: dict[str, list[int]] = {}
    scores: dict[str, torch.Tensor] = {}
    weights: dict[str, torch.Tensor] = {}
    for spec in specs:
        key = spec.down_proj_path
        k = max(1, min(spec.width, int(round(keep_ratio * spec.width))))
        sc = mag_scores[key].float()
        chosen = sorted(int(i) for i in torch.topk(sc, k=k).indices.tolist())
        indices[key] = chosen
        scores[key] = sc
        weights[key] = torch.ones(k, dtype=torch.float32)
    return TicketPathArtifact(
        method="magnitude_ticket",
        keep_ratio=keep_ratio,
        layer_names=layer_names,
        layer_indices=layer_indices,
        layer_widths=layer_widths,
        indices=indices,
        scores=scores,
        importance_weights=weights,
        seed=seed,
    )


@contextmanager
def apply_ticket_masks(
    model: nn.Module,
    masks: dict[str, torch.Tensor],
):
    """Temporarily multiply tracked down_proj inputs by masks via pre-hooks with guaranteed cleanup."""
    assert_zero_hooks(model, context="before_apply_ticket_masks")
    handles = []

    def _make_hook(mask_tensor: torch.Tensor):
        def _pre_hook(_mod, inputs):
            x = inputs[0]
            m = mask_tensor.to(device=x.device, dtype=x.dtype)
            if len(inputs) == 1:
                return (x * m,)
            return (x * m, *inputs[1:])
        return _pre_hook

    try:
        for path, mask_tensor in masks.items():
            mod = model.get_submodule(path)
            handles.append(mod.register_forward_pre_hook(_make_hook(mask_tensor)))
        yield
    finally:
        for h in handles:
            h.remove()
        assert_zero_hooks(model, context="after_apply_ticket_masks")


def _build_supervised_batch(
    pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[tuple[int, list[int]]]]:
    """Build padded teacher-forcing batch and compact logits_to_keep positions."""
    max_len = max(len(p) + len(c) - 1 for p, c in pairs)
    rows: list[list[int]] = []
    masks: list[list[int]] = []
    pos_set: set[int] = set()
    spans: list[tuple[int, list[int]]] = []
    for p, c in pairs:
        p_l, c_l = list(p), list(c)
        seq = p_l + c_l[:-1]
        pad = max_len - len(seq)
        rows.append(seq + [pad_id] * pad)
        masks.append([1] * len(seq) + [0] * pad)
        start = len(p_l) - 1
        pos_set.update(range(start, start + len(c_l)))
        spans.append((start, c_l))
    positions = sorted(pos_set)
    return (
        torch.tensor(rows, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.long, device=device),
        positions,
        spans,
    )


def _extract_span_logits(
    logits: torch.Tensor,
    positions: Sequence[int],
    spans: Sequence[tuple[int, list[int]]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = {pos: i for i, pos in enumerate(positions)}
    gathered_logits: list[torch.Tensor] = []
    gathered_targets: list[torch.Tensor] = []
    for row_idx, (start, targets) in enumerate(spans):
        off = offsets[start]
        gathered_logits.append(logits[row_idx, off : off + len(targets)].float())
        gathered_targets.append(torch.tensor(targets, dtype=torch.long, device=device))
    return torch.cat(gathered_logits, dim=0), torch.cat(gathered_targets, dim=0)


def _forward_at_positions(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: Sequence[int],
) -> torch.Tensor:
    pos_t = torch.tensor(positions, dtype=torch.long, device=input_ids.device)
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=pos_t)
        return out.logits if hasattr(out, "logits") else out
    except TypeError:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        full_logits = out.logits if hasattr(out, "logits") else out
        return full_logits[:, pos_t, :]


def train_neural_ticket_tracer(
    model: nn.Module,
    specs: Sequence[TrackedLayerSpec],
    train_task_pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
    bg_sequences: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    keep_ratio: float = 0.25,
    steps: int = 24,
    batch_size: int = 4,
    lr: float = 8e-3,
    lambda_ce: float = 0.25,
    lambda_sparsity: float = 2.0,
    seed: int = 0,
    importance_temp: float = 1.5,
) -> tuple[TicketPathArtifact, NeuralTicketTracerNet]:
    """Train NeuralTicketTracerNet end-to-end against frozen blackbox teacher fidelity."""
    if not train_task_pairs:
        raise ValueError("train_task_pairs must be nonempty")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    assert_zero_hooks(model, context="before_tracer_train")

    started = perf_counter()
    torch.manual_seed(seed)

    # 1. Extract blackbox activation + weight features (strictly read-only, zero hooks left)
    task_full_seqs = [list(p) + list(c[:-1]) for p, c in train_task_pairs]
    features_cpu, raw_meta = extract_blackbox_neuron_features(
        model,
        specs,
        task_full_seqs,
        bg_sequences,
        pad_id=pad_id,
        device=device,
        batch_size=batch_size,
    )
    features = features_cpu.to(device)

    # 2. Initialize lightweight NeuralTicketTracerNet
    tracer = NeuralTicketTracerNet(in_features=NUM_NEURON_FEATURES, hidden_dim=48, num_heads=4).to(device)
    # Mild warm-start bias on the final bias so initial sigmoid mean sits near keep_ratio
    init_bias = math.log(keep_ratio / max(1e-5, 1.0 - keep_ratio))
    with torch.no_grad():
        tracer.score_head[-1].bias.fill_(init_bias)

    optimizer = torch.optim.AdamW(tracer.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.1)
    rng = torch.Generator(device="cpu").manual_seed(seed * 4099 + 17)
    noise_gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 31)

    # 3. Precompute batch plan & frozen full-teacher target logits for each step's unique batches
    order: list[int] = []
    batch_plan: list[list[int]] = []
    for _ in range(steps):
        while len(order) < batch_size:
            order.extend(torch.randperm(len(train_task_pairs), generator=rng).tolist())
        batch_plan.append(order[:batch_size])
        order = order[batch_size:]

    # Cache full-teacher completion log-probs per individual training example on CPU to avoid redundant teacher runs
    was_training = model.training
    model.eval()
    cached_full_logits: list[torch.Tensor] = [None] * len(train_task_pairs)  # type: ignore[list-item]
    with torch.no_grad():
        for start in range(0, len(train_task_pairs), batch_size):
            chunk = train_task_pairs[start : start + batch_size]
            ids, mask, positions, spans = _build_supervised_batch(chunk, pad_id=pad_id, device=device)
            full_out = _forward_at_positions(model, ids, mask, positions)
            offsets = {pos: i for i, pos in enumerate(positions)}
            for j, (st, targets) in enumerate(spans):
                off = offsets[st]
                cached_full_logits[start + j] = full_out[j, off : off + len(targets)].detach().float().cpu()

    loss_history: list[dict[str, float]] = []
    best_fidelity = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in tracer.state_dict().items()}
    grad_norms: list[float] = []

    try:
        tracer.train()
        for step in range(steps):
            batch_idx = batch_plan[step]
            chunk = [train_task_pairs[i] for i in batch_idx]
            ids, mask, positions, spans = _build_supervised_batch(chunk, pad_id=pad_id, device=device)
            full_logits = torch.cat([cached_full_logits[i] for i in batch_idx], dim=0).to(device)

            tau = 1.0 - 0.5 * (step / max(1, steps - 1))
            optimizer.zero_grad(set_to_none=True)

            raw_logits = tracer(features)  # [L, width]
            ste_mask, _, probs = straight_through_topk_mask(
                raw_logits,
                keep_ratio=keep_ratio,
                tau=tau,
                training=True,
                noise_scale=0.2,
                generator=noise_gen,
            )
            layer_masks = {spec.down_proj_path: ste_mask[i] for i, spec in enumerate(specs)}

            with apply_ticket_masks(model, layer_masks):
                masked_out = _forward_at_positions(model, ids, mask, positions)

            masked_logits, targets = _extract_span_logits(masked_out, positions, spans, device)
            teacher_log_probs = F.log_softmax(full_logits, dim=-1)
            masked_log_probs = F.log_softmax(masked_logits, dim=-1)
            loss_kl = F.kl_div(masked_log_probs, teacher_log_probs, log_target=True, reduction="batchmean")
            loss_ce = F.cross_entropy(masked_logits, targets)
            loss_sp = ((probs.mean(dim=-1) - keep_ratio) ** 2).mean()
            total_loss = loss_kl + lambda_ce * loss_ce + lambda_sparsity * loss_sp

            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite NeuralTicketTracerNet loss at step {step}")

            total_loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(tracer.parameters(), max_norm=2.0).item())
            grad_norms.append(grad_norm)
            optimizer.step()
            scheduler.step()

            fidelity_score = float((loss_kl + lambda_ce * loss_ce).detach().item())
            loss_history.append(
                {
                    "step": float(step),
                    "total_loss": float(total_loss.detach().item()),
                    "loss_kl": float(loss_kl.detach().item()),
                    "loss_ce": float(loss_ce.detach().item()),
                    "loss_sparsity": float(loss_sp.detach().item()),
                    "grad_norm": grad_norm,
                }
            )
            if fidelity_score < best_fidelity:
                best_fidelity = fidelity_score
                best_state = {k: v.detach().cpu().clone() for k, v in tracer.state_dict().items()}
    finally:
        model.train(was_training)
        assert_zero_hooks(model, context="after_tracer_train")

    # Restore best tracer checkpoint and extract deterministic ticket path
    tracer.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    tracer.eval()
    with torch.no_grad():
        final_logits = tracer(features).detach().cpu()  # [L, width]
        final_probs = torch.sigmoid(final_logits)

    layer_names = tuple(s.down_proj_path for s in specs)
    layer_indices = tuple(s.layer_index for s in specs)
    layer_widths = {s.down_proj_path: s.width for s in specs}
    indices: dict[str, list[int]] = {}
    scores: dict[str, torch.Tensor] = {}
    importance_weights: dict[str, torch.Tensor] = {}

    for i, spec in enumerate(specs):
        key = spec.down_proj_path
        k = max(1, min(spec.width, int(round(keep_ratio * spec.width))))
        sc = final_logits[i]
        chosen = sorted(int(idx) for idx in torch.topk(sc, k=k).indices.tolist())
        chosen_probs = final_probs[i][chosen]
        # Well-conditioned positive importance weights (mean = 1.0) favoring highest-fidelity ticket neurons
        centered = chosen_probs - chosen_probs.mean()
        std = chosen_probs.std(unbiased=False).clamp(min=1e-5)
        imp = (1.0 + 0.25 * (centered / std).clamp(min=-1.6, max=2.0)).clamp(min=0.5, max=1.6)
        imp = imp * (float(k) / imp.sum().clamp(min=1e-8))
        indices[key] = chosen
        scores[key] = final_probs[i].clone()
        importance_weights[key] = imp.float()

    wall_seconds = perf_counter() - started
    tracer_stats = {
        "tracer_params": tracer.param_count(),
        "tracer_param_bytes": tracer.param_bytes(),
        "tracer_param_kb": round(tracer.param_bytes() / 1024.0, 2),
        "train_steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "lambda_ce": lambda_ce,
        "lambda_sparsity": lambda_sparsity,
        "wall_seconds": wall_seconds,
        "initial_total_loss": loss_history[0]["total_loss"],
        "final_total_loss": loss_history[-1]["total_loss"],
        "initial_kl": loss_history[0]["loss_kl"],
        "best_fidelity_obj": best_fidelity,
        "mean_grad_norm": sum(grad_norms) / max(1, len(grad_norms)),
        "nonzero_grad_steps": sum(1 for g in grad_norms if g > 0.0),
        "feature_names": list(FEATURE_NAMES),
    }

    artifact = TicketPathArtifact(
        method="neural_ticket_tracer",
        keep_ratio=keep_ratio,
        layer_names=layer_names,
        layer_indices=layer_indices,
        layer_widths=layer_widths,
        indices=indices,
        scores=scores,
        importance_weights=importance_weights,
        seed=seed,
        tracer_stats=tracer_stats,
    )
    return artifact, tracer


@torch.no_grad()
def evaluate_masked_teacher_fidelity(
    model: nn.Module,
    ticket: TicketPathArtifact,
    eval_pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    pad_id: int,
    device: torch.device,
    batch_size: int = 4,
    precomputed_full_logits: Sequence[torch.Tensor] | None = None,
) -> dict[str, float]:
    """Measure Stage A fidelity: KL(full_teacher || masked_teacher) and NLL at exact ticket sparsity."""
    assert_zero_hooks(model, context="before_fidelity_eval")
    was_training = model.training
    model.eval()
    masks = {
        name: ticket.binary_mask(name, device=device, dtype=next(model.parameters()).dtype)
        for name in ticket.layer_names
    }

    total_tokens = 0
    total_kl = 0.0
    total_masked_nll = 0.0
    total_full_nll = 0.0

    try:
        for start in range(0, len(eval_pairs), batch_size):
            chunk = eval_pairs[start : start + batch_size]
            ids, attn, positions, spans = _build_supervised_batch(chunk, pad_id=pad_id, device=device)

            if precomputed_full_logits is not None:
                full_logits = torch.cat(
                    [precomputed_full_logits[i] for i in range(start, start + len(chunk))], dim=0
                ).to(device)
                _, targets = _extract_span_logits(
                    torch.zeros((len(chunk), len(positions), 1), device=device), positions, spans, device
                )
            else:
                full_out = _forward_at_positions(model, ids, attn, positions)
                full_logits, targets = _extract_span_logits(full_out, positions, spans, device)

            with apply_ticket_masks(model, masks):
                masked_out = _forward_at_positions(model, ids, attn, positions)
            masked_logits, _ = _extract_span_logits(masked_out, positions, spans, device)

            log_p_full = F.log_softmax(full_logits, dim=-1)
            log_p_masked = F.log_softmax(masked_logits, dim=-1)
            kl_sum = float(F.kl_div(log_p_masked, log_p_full, log_target=True, reduction="sum").item())
            masked_nll_sum = float(F.cross_entropy(masked_logits, targets, reduction="sum").item())
            full_nll_sum = float(F.cross_entropy(full_logits, targets, reduction="sum").item())

            n_tok = int(targets.numel())
            total_tokens += n_tok
            total_kl += kl_sum
            total_masked_nll += masked_nll_sum
            total_full_nll += full_nll_sum
    finally:
        model.train(was_training)
        assert_zero_hooks(model, context="after_fidelity_eval")

    denom = float(max(1, total_tokens))
    return {
        "actual_keep_ratio": ticket.actual_keep_ratio(),
        "tokens_evaluated": total_tokens,
        "kl_full_vs_masked": total_kl / denom,
        "masked_teacher_nll": total_masked_nll / denom,
        "full_teacher_nll": total_full_nll / denom,
        "nll_degradation": (total_masked_nll - total_full_nll) / denom,
    }
