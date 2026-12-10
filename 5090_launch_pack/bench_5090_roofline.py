#!/usr/bin/env python3
"""One-Click RTX 5090 (sm_120, 32GB GDDR7) Roofline & 2B/5B Sparse MoE Throughput Probe.

Benchmarks two target Sparse MoE transformer block profiles in < 5 minutes on RTX 5090:
  - Profile A: 2.02B total / 1.15B active Sparse MoE (d=2048, 24L, 1 shared + 8 routed top-2, V=32,768)
  - Profile B: 5.0B  total / 1.0B  active Sparse MoE (d=2048, 24L, 1 shared + 32 routed top-2, V=65,536)

Across all 6 progressive optimization stages:
  1. Baseline BF16 Eager
  2. + Lossless RMSNorm Weight Fold (`fold_rmsnorm_pair` / `fold_rmsnorm_into_linear_list`)
  3. + ChunkedLinearCE / Cut-CE (`V=32k–64k`, 8x logit HBM reduction)
  4. + Varlen Packing (zero pad waste vs realistic 35%-padded uneven batch)
  5. + torch.compile(mode="reduce-overhead") / CUDA Graphs
  6. + FP8 (`torch._scaled_mm` / TransformerEngine if installed; graceful skip with install hint)

Supports `--dry-run` on Mac (CPU/MPS) with micro-scaled dimensions so syntax, shapes,
parity, and reporting can be verified in < 2 seconds with zero CUDA hardware!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PACK_DIR = Path(__file__).resolve().parent
if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))

from speed_modules import (  # noqa: E402
    ChunkedLinearCrossEntropy,
    RMSNorm,
    UnitRMSNorm,
    fold_rmsnorm_into_linear_list,
    fold_rmsnorm_pair,
    pack_varlen_sequences,
)

# RTX 5090 (sm_120, GB202, 32GB GDDR7 @ 1,792 GB/s) nominal dense Tensor Core peaks
RTX5090_BF16_PEAK_TFLOPS = 209.5
RTX5090_FP8_PEAK_TFLOPS = 419.0
RTX5090_HBM_BW_GBS = 1792.0


@dataclass(frozen=True)
class MoEProfile:
    name: str
    total_params_label: str
    active_params_label: str
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff_shared: int
    n_experts: int
    top_k: int
    d_ff_expert: int
    n_layers_full: int
    vocab_size: int
    batch_size: int
    seq_len: int
    ce_chunk_size: int


FULL_5090_PROFILES: List[MoEProfile] = [
    MoEProfile(
        name="moe_2.02B_1.15B_act",
        total_params_label="2.02B",
        active_params_label="1.15B-act",
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        d_ff_shared=2048,
        n_experts=8,
        top_k=2,
        d_ff_expert=1408,
        n_layers_full=24,
        vocab_size=32768,
        batch_size=8,
        seq_len=1024,
        ce_chunk_size=1024,
    ),
    MoEProfile(
        name="moe_5.0B_1.0B_act",
        total_params_label="5.0B",
        active_params_label="1.0B-act",
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        d_ff_shared=1024,
        n_experts=32,
        top_k=2,
        d_ff_expert=1408,
        n_layers_full=24,
        vocab_size=65536,
        batch_size=8,
        seq_len=1024,
        ce_chunk_size=1024,
    ),
]

DRY_RUN_PROFILES: List[MoEProfile] = [
    MoEProfile(
        name="moe_2.02B_1.15B_act_dryrun",
        total_params_label="2.02B (micro dry-run)",
        active_params_label="1.15B-act (micro dry-run)",
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff_shared=128,
        n_experts=4,
        top_k=2,
        d_ff_expert=64,
        n_layers_full=24,
        vocab_size=512,
        batch_size=4,
        seq_len=64,
        ce_chunk_size=64,
    ),
    MoEProfile(
        name="moe_5.0B_1.0B_act_dryrun",
        total_params_label="5.0B (micro dry-run)",
        active_params_label="1.0B-act (micro dry-run)",
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff_shared=64,
        n_experts=8,
        top_k=2,
        d_ff_expert=64,
        n_layers_full=24,
        vocab_size=1024,
        batch_size=4,
        seq_len=64,
        ce_chunk_size=64,
    ),
]


def varlen_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """True per-document causal block-diagonal SDPA using `cu_seqlens` (zero cross-doc leakage)."""
    if q.size(0) != 1:
        raise ValueError(
            f"varlen_causal_sdpa expects batch_size=1 packed input, got shape {tuple(q.shape)}"
        )
    bounds = [int(b) for b in cu_seqlens.tolist()]
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != q.size(2):
        raise ValueError(
            f"Invalid cu_seqlens={bounds} for packed sequence length {q.size(2)}"
        )
    outs: List[torch.Tensor] = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e < s:
            raise ValueError(f"cu_seqlens must be non-decreasing, got {bounds}")
        if e == s:
            continue
        outs.append(
            F.scaled_dot_product_attention(
                q[:, :, s:e, :],
                k[:, :, s:e, :],
                v[:, :, s:e, :],
                is_causal=True,
            )
        )
    return torch.cat(outs, dim=2)


class SparseMoEBlock(nn.Module):
    """Realistic GQA + Shared-SwiGLU + Top-K Sparse MoE Transformer Block.

    Supports:
      - `dispatch_mode="realistic_routed"` (default): exact per-expert token dispatch with
        actual top-k routing and optional Zipf skew (`router_skew_alpha > 0`).
      - `dispatch_mode="balanced_ref"`: uniform-capacity reference ceiling for side-by-side comparison.
      - True per-document causal block-diagonal attention when `cu_seqlens` is supplied.
    """

    def __init__(
        self,
        prof: MoEProfile,
        *,
        dispatch_mode: str = "realistic_routed",
        router_skew_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        if dispatch_mode not in ("realistic_routed", "balanced_ref"):
            raise ValueError(f"Unknown dispatch_mode={dispatch_mode!r}")
        self.prof = prof
        self.dispatch_mode = dispatch_mode
        self.router_skew_alpha = float(router_skew_alpha)
        self.d_model = prof.d_model
        self.n_heads = prof.n_heads
        self.n_kv_heads = prof.n_kv_heads
        self.head_dim = prof.d_model // prof.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim

        # Attention (GQA)
        self.norm1: nn.Module = RMSNorm(self.d_model)
        self.w_qkv = nn.Linear(self.d_model, self.d_model + 2 * self.kv_dim, bias=False)
        self.w_o = nn.Linear(self.d_model, self.d_model, bias=False)

        # Shared + Routed Sparse MoE FFN
        self.norm2: nn.Module = RMSNorm(self.d_model)
        self.shared_gate_up = nn.Linear(self.d_model, 2 * prof.d_ff_shared, bias=False)
        self.shared_down = nn.Linear(prof.d_ff_shared, self.d_model, bias=False)

        self.router = nn.Linear(self.d_model, prof.n_experts, bias=False)
        if self.router_skew_alpha > 0.0 and prof.n_experts > 1:
            ranks = torch.arange(1, prof.n_experts + 1, dtype=torch.float32)
            zipf_p = ranks.pow(-self.router_skew_alpha)
            zipf_p = zipf_p / zipf_p.sum()
            bias = torch.log(zipf_p) * 0.5
            bias = bias - bias.mean()
        else:
            bias = torch.zeros(prof.n_experts, dtype=torch.float32)
        self.register_buffer("router_bias", bias)

        # Batched expert weights: [E, 2*d_ff_exp, d_model] and [E, d_model, d_ff_exp]
        self.expert_gate_up = nn.Parameter(
            torch.randn(prof.n_experts, 2 * prof.d_ff_expert, self.d_model) * 0.02
        )
        self.expert_down = nn.Parameter(
            torch.randn(prof.n_experts, self.d_model, prof.d_ff_expert) * 0.02
        )

    def fold_rmsnorms_lossless(self) -> "SparseMoEBlock":
        """Return a copy with BOTH norm1 and norm2 algebraically folded in FP64."""
        folded = copy.deepcopy(self)
        dt = self.w_qkv.weight.dtype
        dev = self.w_qkv.weight.device

        # 1. Fold norm1 -> w_qkv
        if isinstance(folded.norm1, RMSNorm):
            folded.norm1, folded.w_qkv = fold_rmsnorm_pair(folded.norm1, folded.w_qkv, out_dtype=dt)

        # 2. Fold norm2 -> shared_gate_up, router, AND expert_gate_up
        if isinstance(folded.norm2, RMSNorm):
            gamma2 = folded.norm2.weight.detach().to(device="cpu", dtype=torch.float64)
            unit2, (new_shared, new_router) = fold_rmsnorm_into_linear_list(
                folded.norm2, [folded.shared_gate_up, folded.router], out_dtype=dt
            )
            folded.norm2 = unit2
            folded.shared_gate_up = new_shared
            folded.router = new_router
            with torch.no_grad():
                w_exp = folded.expert_gate_up.detach().to(device="cpu", dtype=torch.float64)
                w_exp_folded = w_exp * gamma2.view(1, 1, -1)
                folded.expert_gate_up.copy_(w_exp_folded.to(device=dev, dtype=dt))
        return folded

    @torch.no_grad()
    def measure_routing_imbalance(self, x: torch.Tensor) -> Dict[str, Any]:
        """Compute exact per-expert token counts and load imbalance statistics for input `x`."""
        h2 = self.norm2(x)
        h_flat = h2.reshape(-1, self.d_model)
        router_logits = self.router(h_flat) + self.router_bias.to(dtype=h_flat.dtype)
        _, topk_idx = torch.topk(router_logits, k=self.prof.top_k, dim=-1)
        counts = torch.bincount(topk_idx.reshape(-1), minlength=self.prof.n_experts).tolist()
        mean_load = sum(counts) / max(1, len(counts))
        var_load = sum((c - mean_load) ** 2 for c in counts) / max(1, len(counts))
        cv = math.sqrt(var_load) / max(1e-9, mean_load)
        return {
            "dispatch_mode": self.dispatch_mode,
            "router_skew_alpha": self.router_skew_alpha,
            "expert_counts": counts,
            "mean_load": round(mean_load, 2),
            "min_load": int(min(counts)),
            "max_load": int(max(counts)),
            "max_over_mean": round(max(counts) / max(1e-9, mean_load), 3),
            "load_cv": round(cv, 4),
        }

    def forward_attention(
        self, x: torch.Tensor, cu_seqlens: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """GQA attention sub-layer supporting padded `[B, T, D]` or packed `[1, N, D]` + `cu_seqlens`."""
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.w_qkv(h)
        q, k, v = qkv.split([D, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if cu_seqlens is not None:
            attn_out = varlen_causal_sdpa(q, k, v, cu_seqlens)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.w_o(attn_out.transpose(1, 2).contiguous().view(B, T, D))

    def forward(
        self, x: torch.Tensor, cu_seqlens: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Supports [B, T, D] (padded) OR [1, N_packed, D] + cu_seqlens (true per-doc varlen packed)
        B, T, D = x.shape
        x = x + self.forward_attention(x, cu_seqlens=cu_seqlens)

        h2 = self.norm2(x)
        # Shared SwiGLU path
        sg, su = self.shared_gate_up(h2).chunk(2, dim=-1)
        y_shared = self.shared_down(F.silu(sg) * su)

        # Routed Top-K MoE path
        h_flat = h2.reshape(-1, D)  # [N, D]
        N = h_flat.size(0)
        router_logits = self.router(h_flat) + self.router_bias.to(dtype=h_flat.dtype)  # [N, E]
        topk_vals, topk_idx = torch.topk(router_logits, k=self.prof.top_k, dim=-1)
        topk_w = F.softmax(topk_vals, dim=-1, dtype=torch.float32).to(h_flat.dtype)  # [N, K]

        flat_exp = topk_idx.reshape(-1)  # [N*K]
        flat_tok = torch.arange(N, device=h_flat.device).unsqueeze(1).expand(N, self.prof.top_k).reshape(-1)
        flat_w = topk_w.reshape(-1)  # [N*K]

        order = torch.argsort(flat_exp, stable=True)
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]
        sorted_h = h_flat[sorted_tok]  # [N*K, D]

        E = self.prof.n_experts
        nk = N * self.prof.top_k

        if self.dispatch_mode == "realistic_routed":
            # Exact per-expert variable-length dispatch (honest load-imbalanced MoE throughput)
            counts = torch.bincount(flat_exp, minlength=E).tolist()
            chunks = torch.split(sorted_h, counts, dim=0)
            expert_outs: List[torch.Tensor] = []
            for e_idx, h_e in enumerate(chunks):
                if h_e.size(0) == 0:
                    continue
                gu_e = F.linear(h_e, self.expert_gate_up[e_idx])
                eg_e, eu_e = gu_e.chunk(2, dim=-1)
                out_e = F.linear(F.silu(eg_e) * eu_e, self.expert_down[e_idx])
                expert_outs.append(out_e)
            e_out_flat = torch.cat(expert_outs, dim=0) * sorted_w.unsqueeze(-1)
        else:
            # Explicit uniform-capacity reference ceiling (optimistic balanced split)
            slots = (nk + E - 1) // E
            total_slots = E * slots
            if total_slots > nk:
                pad_h = torch.zeros((total_slots - nk, D), device=h_flat.device, dtype=h_flat.dtype)
                h_padded = torch.cat([sorted_h, pad_h], dim=0)
            else:
                h_padded = sorted_h
            h_grouped = h_padded.view(E, slots, D)
            gu = torch.bmm(h_grouped, self.expert_gate_up.transpose(1, 2))  # [E, slots, 2*d_exp]
            eg, eu = gu.chunk(2, dim=-1)
            e_out = torch.bmm(F.silu(eg) * eu, self.expert_down.transpose(1, 2))  # [E, slots, D]
            e_out_flat = e_out.reshape(total_slots, D)[:nk] * sorted_w.unsqueeze(-1)

        y_routed = torch.zeros_like(h_flat)
        y_routed.index_add_(0, sorted_tok, e_out_flat)

        return x + y_shared + y_routed.view(B, T, D)


def estimate_block_flops_per_token(prof: MoEProfile) -> float:
    """Analytical forward FLOPs per active token for one SparseMoEBlock (2 * MACs)."""
    d = prof.d_model
    kv = prof.n_kv_heads * (d // prof.n_heads)
    # QKV + O
    attn_lin = 2.0 * (d * (d + 2 * kv) + d * d)
    # Causal SDPA: 2 * T * d (1 * T * d MACs * 2)
    sdpa = 2.0 * prof.seq_len * d
    # Shared SwiGLU: 3 * d * d_ff_shared * 2
    shared = 2.0 * (3 * d * prof.d_ff_shared)
    # Router + top_k routed SwiGLU experts
    router = 2.0 * (d * prof.n_experts)
    routed = 2.0 * prof.top_k * (3 * d * prof.d_ff_expert)
    return attn_lin + sdpa + shared + router + routed


def sync_dev(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_fn(
    fn,
    device: torch.device,
    warmup: int,
    iters: int,
) -> Tuple[float, float]:
    """Return (median_ms, peak_vram_mb)."""
    for _ in range(warmup):
        fn()
    sync_dev(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync_dev(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0
    return med_ms, peak_mb


def probe_fp8_gemm(
    n_tokens: int, d_model: int, d_out: int, device: torch.device, warmup: int, iters: int
) -> Dict[str, Any]:
    """Probe FP8 (`torch._scaled_mm` or TransformerEngine) with graceful skip if unavailable."""
    if device.type != "cuda":
        return {
            "status": "skipped",
            "reason": f"FP8 requires CUDA sm_89+/sm_120 (current device={device.type}).",
            "install_hint": "Run on RTX 5090 (sm_120) with PyTorch >= 2.5 CUDA 12.8+ or `pip install transformer-engine[pytorch]`.",
        }
    cap = torch.cuda.get_device_capability(device)
    if cap < (8, 9):
        return {
            "status": "skipped",
            "reason": f"GPU compute capability sm_{cap[0]}{cap[1]} < sm_89 (FP8 Tensor Cores unavailable).",
            "install_hint": "Requires RTX 4090 (sm_89) / H100 (sm_90) / RTX 5090 (sm_120).",
        }
    if not hasattr(torch, "_scaled_mm"):
        return {
            "status": "skipped",
            "reason": "torch._scaled_mm not present in this PyTorch build.",
            "install_hint": "pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128",
        }
    try:
        a = torch.randn(n_tokens, d_model, device=device, dtype=torch.bfloat16)
        b = torch.randn(d_out, d_model, device=device, dtype=torch.bfloat16)
        a_fp8 = a.to(torch.float8_e4m3fn)
        b_fp8 = b.to(torch.float8_e4m3fn).t()  # column-major [d_model, d_out]
        scale_a = torch.ones(1, device=device, dtype=torch.float32)
        scale_b = torch.ones(1, device=device, dtype=torch.float32)

        def _bf16_mm():
            return F.linear(a, b)

        def _fp8_mm():
            return torch._scaled_mm(a_fp8, b_fp8, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)

        bf16_ms, _ = measure_fn(_bf16_mm, device, warmup=warmup, iters=iters)
        fp8_ms, peak_mb = measure_fn(_fp8_mm, device, warmup=warmup, iters=iters)
        flops = 2.0 * n_tokens * d_model * d_out
        bf16_tflops = (flops / (bf16_ms * 1e-3)) / 1e12
        fp8_tflops = (flops / (fp8_ms * 1e-3)) / 1e12
        return {
            "status": "ok",
            "backend": "torch._scaled_mm (float8_e4m3fn)",
            "bf16_ms": round(bf16_ms, 4),
            "fp8_ms": round(fp8_ms, 4),
            "bf16_tflops": round(bf16_tflops, 2),
            "fp8_tflops": round(fp8_tflops, 2),
            "fp8_speedup_vs_bf16": round(bf16_ms / max(1e-9, fp8_ms), 3),
            "peak_vram_mb": round(peak_mb, 2),
        }
    except Exception as exc:
        return {
            "status": "skipped",
            "reason": f"torch._scaled_mm failed: {exc}",
            "install_hint": "Install PyTorch cu128 nightly or `pip install transformer-engine[pytorch]` on sm_120.",
        }


def benchmark_profile(
    prof: MoEProfile,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    dry_run: bool,
) -> Dict[str, Any]:
    torch.manual_seed(42)
    block = SparseMoEBlock(
        prof, dispatch_mode="realistic_routed", router_skew_alpha=1.0
    ).to(device=device, dtype=dtype).eval()
    balanced_ref_block = copy.deepcopy(block)
    balanced_ref_block.dispatch_mode = "balanced_ref"
    folded_block = block.fold_rmsnorms_lossless().to(device=device, dtype=dtype).eval()

    x_padded = torch.randn(prof.batch_size, prof.seq_len, prof.d_model, device=device, dtype=dtype)
    routing_stats = block.measure_routing_imbalance(x_padded)
    lm_head_w = torch.randn(prof.vocab_size, prof.d_model, device=device, dtype=dtype) * 0.02
    targets_padded = torch.randint(0, prof.vocab_size, (prof.batch_size, prof.seq_len), device=device)
    chunked_ce = ChunkedLinearCrossEntropy(chunk_size=prof.ce_chunk_size)

    # Realistic uneven RL/SFT batch (~35% padding waste eliminated by varlen packing)
    raw_seqs = [
        list(range(max(8, int(prof.seq_len * frac))))
        for frac in ([0.35, 0.55, 0.70, 1.0] * ((prof.batch_size + 3) // 4))[: prof.batch_size]
    ]
    packed = pack_varlen_sequences(raw_seqs, device=device)
    n_active_tokens = int(packed.input_ids.numel())
    n_padded_tokens = prof.batch_size * prof.seq_len
    x_packed = torch.randn(1, n_active_tokens, prof.d_model, device=device, dtype=dtype)

    flops_per_tok = estimate_block_flops_per_token(prof)
    stages: Dict[str, Any] = {}

    def _summarize_stage(name: str, med_ms: float, peak_mb: float, active_toks: int, extra: Optional[Dict[str, Any]] = None):
        block_tok_s = active_toks / max(1e-9, med_ms * 1e-3)
        proj_full_tok_s = block_tok_s / prof.n_layers_full
        tflops = (active_toks * flops_per_tok) / max(1e-9, med_ms * 1e-3) / 1e12
        entry: Dict[str, Any] = {
            "stage": name,
            "block_median_ms": round(med_ms, 4),
            "active_tokens": active_toks,
            "block_tok_per_s": round(block_tok_s, 1),
            "projected_24L_tok_per_s": round(proj_full_tok_s, 1),
            "achieved_tflops": round(tflops, 2),
            "pct_5090_bf16_peak": round(100.0 * tflops / RTX5090_BF16_PEAK_TFLOPS, 2),
            "peak_vram_mb": round(peak_mb, 2),
        }
        if extra:
            entry.update(extra)
        stages[name] = entry

    # Stage 1: Baseline BF16 Eager (primary = honest realistic_routed; plus balanced_ref comparison)
    with torch.no_grad():
        ms1, vram1 = measure_fn(lambda: block(x_padded), device, warmup=warmup, iters=iters)
        ms1_bal, vram1_bal = measure_fn(lambda: balanced_ref_block(x_padded), device, warmup=warmup, iters=iters)
    _summarize_stage(
        "1_baseline_bf16_eager",
        ms1,
        vram1,
        n_padded_tokens,
        extra={
            "dispatch_mode": "realistic_routed",
            "routing_imbalance": routing_stats,
            "balanced_ref_median_ms": round(ms1_bal, 4),
            "balanced_ref_block_tok_per_s": round(n_padded_tokens / max(1e-9, ms1_bal * 1e-3), 1),
            "balanced_ref_peak_vram_mb": round(vram1_bal, 2),
            "realistic_vs_balanced_ratio": round(ms1 / max(1e-9, ms1_bal), 3),
        },
    )

    # Stage 2: + Lossless RMSNorm Weight Fold (same realistic_routed dispatch)
    with torch.no_grad():
        ms2, vram2 = measure_fn(lambda: folded_block(x_padded), device, warmup=warmup, iters=iters)
    _summarize_stage(
        "2_plus_rmsnorm_fold",
        ms2,
        vram2,
        n_padded_tokens,
        extra={"speedup_vs_stage1": round(ms1 / max(1e-9, ms2), 3)},
    )

    # Stage 3: + ChunkedLinearCE / Cut-CE (V=32k-64k) vs Full Logits CE
    h_ce = x_padded.detach()
    full_logit_bytes = n_padded_tokens * prof.vocab_size * 4  # fp32 logits
    chunk_logit_bytes = min(n_padded_tokens, prof.ce_chunk_size) * prof.vocab_size * 4
    with torch.no_grad():
        ms3_full, vram3_full = measure_fn(
            lambda: F.cross_entropy(F.linear(h_ce, lm_head_w).reshape(-1, prof.vocab_size).float(), targets_padded.reshape(-1)),
            device,
            warmup=warmup,
            iters=iters,
        )
        ms3_chk, vram3_chk = measure_fn(
            lambda: chunked_ce(h_ce, lm_head_w, targets_padded),
            device,
            warmup=warmup,
            iters=iters,
        )
    stages["3_plus_chunked_ce"] = {
        "stage": "3_plus_chunked_ce",
        "vocab_size": prof.vocab_size,
        "chunk_size": prof.ce_chunk_size,
        "full_ce_ms": round(ms3_full, 4),
        "chunked_ce_ms": round(ms3_chk, 4),
        "full_logit_mb": round(full_logit_bytes / (1024**2), 2),
        "chunked_logit_mb": round(chunk_logit_bytes / (1024**2), 2),
        "logit_hbm_reduction_x": round(full_logit_bytes / max(1, chunk_logit_bytes), 2),
        "full_ce_peak_vram_mb": round(vram3_full, 2),
        "chunked_ce_peak_vram_mb": round(vram3_chk, 2),
    }

    # Stage 4: + Varlen Packing (zero pad waste + TRUE per-document causal block-diagonal attention via cu_seqlens)
    with torch.no_grad():
        ms4, vram4 = measure_fn(
            lambda: folded_block(x_packed, cu_seqlens=packed.cu_seqlens),
            device,
            warmup=warmup,
            iters=iters,
        )
    # Effective active-token throughput gain vs padded baseline!
    eff_padded_tok_s = n_active_tokens / max(1e-9, ms1 * 1e-3)
    eff_packed_tok_s = n_active_tokens / max(1e-9, ms4 * 1e-3)
    _summarize_stage(
        "4_plus_varlen_packing",
        ms4,
        vram4,
        n_active_tokens,
        extra={
            "varlen_cu_seqlens_applied": True,
            "n_packed_docs": len(raw_seqs),
            "pad_waste_eliminated_pct": round(packed.pad_waste_eliminated_pct, 2),
            "effective_active_tok_speedup_vs_stage1": round(eff_packed_tok_s / max(1e-9, eff_padded_tok_s), 3),
        },
    )

    # Stage 5: + torch.compile(mode="reduce-overhead") / CUDA Graphs
    if device.type == "cuda" and not dry_run:
        try:
            compiled = torch.compile(folded_block, mode="reduce-overhead")
            with torch.no_grad():
                ms5, vram5 = measure_fn(
                    lambda: compiled(x_packed, cu_seqlens=packed.cu_seqlens),
                    device,
                    warmup=max(5, warmup),
                    iters=iters,
                )
            _summarize_stage(
                "5_plus_compile_cudagraphs",
                ms5,
                vram5,
                n_active_tokens,
                extra={"speedup_vs_stage4": round(ms4 / max(1e-9, ms5), 3)},
            )
        except Exception as exc:
            stages["5_plus_compile_cudagraphs"] = {
                "stage": "5_plus_compile_cudagraphs",
                "status": "skipped",
                "reason": f"torch.compile failed: {exc}",
            }
    else:
        stages["5_plus_compile_cudagraphs"] = {
            "stage": "5_plus_compile_cudagraphs",
            "status": "skipped_dry_run" if dry_run else "skipped_non_cuda",
            "reason": "CUDA Graphs via torch.compile(mode='reduce-overhead') activates automatically on RTX 5090 CUDA.",
        }

    # Stage 6: + FP8 (`torch._scaled_mm` / TransformerEngine)
    stages["6_plus_fp8_scaled_mm"] = probe_fp8_gemm(
        n_tokens=n_active_tokens,
        d_model=prof.d_model,
        d_out=2 * prof.d_ff_shared,
        device=device,
        warmup=warmup,
        iters=iters,
    )

    return {
        "profile": asdict(prof),
        "flops_per_token_per_block": flops_per_tok,
        "stages": stages,
    }


def format_markdown_table(results: Dict[str, Any]) -> str:
    lines = [
        f"# RTX 5090 Roofline Probe ({results['meta']['device']}, dtype={results['meta']['dtype']}, dry_run={results['meta']['dry_run']})",
        "",
    ]
    for pname, pdata in results["profiles"].items():
        prof = pdata["profile"]
        lines.append(f"## {pname} ({prof['total_params_label']} / {prof['active_params_label']}, V={prof['vocab_size']})")
        lines.append("")
        lines.append("| Stage | Median ms | Block tok/s | Proj 24L tok/s | TFLOP/s | Peak VRAM (MB) | Notes |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for st_name, st in pdata["stages"].items():
            if st_name == "3_plus_chunked_ce":
                lines.append(
                    f"| {st_name} | {st['chunked_ce_ms']:.3f} | — | — | — | {st['chunked_ce_peak_vram_mb']:.1f} | "
                    f"Logit HBM {st['full_logit_mb']:.1f}->{st['chunked_logit_mb']:.1f} MB ({st['logit_hbm_reduction_x']:.1f}x) |"
                )
            elif st_name == "6_plus_fp8_scaled_mm":
                if st.get("status") == "ok":
                    lines.append(
                        f"| {st_name} | {st['fp8_ms']:.3f} | — | — | {st['fp8_tflops']:.1f} | {st['peak_vram_mb']:.1f} | "
                        f"{st['fp8_speedup_vs_bf16']:.2f}x vs BF16 ({st['backend']}) |"
                    )
                else:
                    lines.append(f"| {st_name} | skipped | — | — | — | — | {st.get('reason', '')} |")
            elif "block_median_ms" not in st:
                lines.append(f"| {st_name} | skipped | — | — | — | — | {st.get('reason', '')} |")
            else:
                note = ""
                if "balanced_ref_median_ms" in st:
                    imb = st.get("routing_imbalance", {})
                    note = (
                        f"realistic_routed (max/mean={imb.get('max_over_mean', 1.0):.2f}x; "
                        f"balanced_ref={st['balanced_ref_median_ms']:.3f}ms)"
                    )
                elif "speedup_vs_stage1" in st:
                    note = f"{st['speedup_vs_stage1']:.3f}x vs Stage 1"
                elif "effective_active_tok_speedup_vs_stage1" in st:
                    note = (
                        f"{st['effective_active_tok_speedup_vs_stage1']:.3f}x eff tok/s "
                        f"(-{st['pad_waste_eliminated_pct']:.1f}% pad, cu_seqlens)"
                    )
                elif "speedup_vs_stage4" in st:
                    note = f"{st['speedup_vs_stage4']:.3f}x vs Stage 4"
                lines.append(
                    f"| {st_name} | {st['block_median_ms']:.3f} | {st['block_tok_per_s']:,.1f} | "
                    f"{st['projected_24L_tok_per_s']:,.1f} | {st['achieved_tflops']:.2f} | "
                    f"{st['peak_vram_mb']:.1f} | {note} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-Click RTX 5090 (sm_120) Roofline & 2B/5B Sparse MoE Throughput Probe"
    )
    parser.add_argument("--dry-run", action="store_true", help="Fast Mac/CPU micro-scaled verification mode")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if args.cpu or args.dry_run:
        device = torch.device("cpu")
        dtype = torch.float32
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dtype = torch.bfloat16
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    profiles = DRY_RUN_PROFILES if args.dry_run else FULL_5090_PROFILES
    warmup = args.warmup if args.warmup is not None else (2 if args.dry_run else 10)
    iters = args.iters if args.iters is not None else (4 if args.dry_run else 30)

    t0 = time.perf_counter()
    prof_results: Dict[str, Any] = {}
    for prof in profiles:
        prof_results[prof.name] = benchmark_profile(
            prof=prof, device=device, dtype=dtype, warmup=warmup, iters=iters, dry_run=args.dry_run
        )

    payload = {
        "meta": {
            "script": "bench_5090_roofline.py",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "cuda_capability": list(torch.cuda.get_device_capability(0)) if device.type == "cuda" else None,
            "dtype": str(dtype),
            "dry_run": bool(args.dry_run),
            "wall_s": round(time.perf_counter() - t0, 3),
        },
        "profiles": prof_results,
    }

    print(format_markdown_table(payload))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))
        print(f"[bench_5090_roofline] Saved JSON -> {out_p}")


if __name__ == "__main__":
    main()
