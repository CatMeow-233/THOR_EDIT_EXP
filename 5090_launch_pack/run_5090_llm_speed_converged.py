#!/usr/bin/env python3
"""RTX 5090 (sm_120) Converged-Budget Lossless Speed Re-Qualification Launcher.

Designed for 3-seed >= 1,500-step converged qualification on RTX 5090 (CUDA + BF16 +
TF32 + torch.compile(mode="reduce-overhead") / CUDA Graphs), comparing:
  1. Dense SwiGLU Baseline (Eager BF16 + Full Logit CE)
  2. Dense SwiGLU + Lossless RMSNorm Weight Fold + ChunkedLinearCE
  3. Dense SwiGLU + Lossless RMSNorm Weight Fold + ChunkedLinearCE + torch.compile (CUDA Graphs)

Includes `--dry-run` mode for fast Mac/CPU verification before boarding the 5090.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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
    fold_rmsnorm_pair,
    verify_chunked_ce_fp64,
    verify_rmsnorm_fold_fp64,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    elif torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1: nn.Module = RMSNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.norm2: nn.Module = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.w_qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.w_o(y.transpose(1, 2).contiguous().view(B, T, D))
        g, u = self.w_gate_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g) * u)
        return x


class MiniSwiGLULM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 2048,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        n_layers: int = 6,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([SwiGLUBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f: nn.Module = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.norm_f(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(idx))


def fold_lm_rmsnorms(model: MiniSwiGLULM, out_dtype: Optional[torch.dtype] = None) -> MiniSwiGLULM:
    """Losslessly fold all RMSNorm weights into downstream QKV, GateUp, and untied lm_head."""
    folded = copy.deepcopy(model)
    dt = out_dtype or next(model.parameters()).dtype
    if isinstance(folded.norm_f, RMSNorm):
        w_head = folded.lm_head.weight.detach().clone()
        folded.lm_head = nn.Linear(folded.d_model, folded.vocab_size, bias=False, dtype=w_head.dtype, device=w_head.device)
        with torch.no_grad():
            folded.lm_head.weight.copy_(w_head)
        folded.norm_f, folded.lm_head = fold_rmsnorm_pair(folded.norm_f, folded.lm_head, out_dtype=dt)
    for blk in folded.blocks:
        if isinstance(blk.norm1, RMSNorm):
            blk.norm1, blk.w_qkv = fold_rmsnorm_pair(blk.norm1, blk.w_qkv, out_dtype=dt)
        if isinstance(blk.norm2, RMSNorm):
            blk.norm2, blk.w_gate_up = fold_rmsnorm_pair(blk.norm2, blk.w_gate_up, out_dtype=dt)
    return folded


def make_markov_transition_table(
    vocab_size: int, seed: int, n_branches: int = 4
) -> torch.Tensor:
    """Build a deterministic low-entropy Markov transition table `[vocab_size, n_branches]`."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
    if n_branches <= 0:
        raise ValueError(f"n_branches must be > 0, got {n_branches}")
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (vocab_size, n_branches), generator=g)


def _sample_markov_batch(
    table: torch.Tensor, batch_size: int, seq_len: int, g: torch.Generator
) -> torch.Tensor:
    vocab_size, n_branches = table.shape
    x = torch.empty((batch_size, seq_len + 1), dtype=torch.long)
    cur = torch.randint(0, vocab_size, (batch_size,), generator=g)
    x[:, 0] = cur
    for t in range(1, seq_len + 1):
        branch = torch.randint(0, n_branches, (batch_size,), generator=g)
        cur = table[cur, branch]
        x[:, t] = cur
    return x


def make_synthetic_lm_batches(
    n_batches: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    transition_table: Optional[torch.Tensor] = None,
    n_branches: int = 4,
) -> List[torch.Tensor]:
    """Deterministic Markovian token stream (learnable structure for converged-loss verification).

    When `transition_table` is supplied, sequences are sampled from that exact shared Markov
    transition table while `seed` controls only the sequence RNG draws.
    """
    g = torch.Generator().manual_seed(seed)
    if transition_table is None:
        # Build reproducible low-entropy Markov transition table so loss smoothly decreases
        next_tok = torch.randint(0, vocab_size, (vocab_size, n_branches), generator=g)
    else:
        next_tok = transition_table
    if next_tok.ndim != 2 or next_tok.size(0) != vocab_size or next_tok.size(1) == 0:
        raise ValueError(
            f"transition_table must have shape [{vocab_size}, n_branches] with n_branches > 0, "
            f"got {tuple(next_tok.shape)}"
        )
    return [_sample_markov_batch(next_tok, batch_size, seq_len, g) for _ in range(n_batches)]


def make_train_val_lm_splits(
    *,
    n_train_batches: int,
    n_val_batches: int = 1,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    n_branches: int = 4,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
    """Generate strictly disjoint train and validation batches from ONE shared Markov table.

    Uses separate deterministic RNG seeds for:
      - the shared transition table (`seed * 997 + 13`),
      - training sequence draws (`seed * 997 + 37`),
      - validation sequence draws (`seed * 997 + 99`),
    and resamples any validation sequence collision so train and val share zero exact windows.
    """
    transition_table = make_markov_transition_table(
        vocab_size=vocab_size, seed=seed * 997 + 13, n_branches=n_branches
    )
    train_batches = make_synthetic_lm_batches(
        n_batches=n_train_batches,
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        seed=seed * 997 + 37,
        transition_table=transition_table,
    )
    val_batches = make_synthetic_lm_batches(
        n_batches=n_val_batches,
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        seed=seed * 997 + 99,
        transition_table=transition_table,
    )
    seen = {tuple(row.tolist()) for batch in train_batches for row in batch}
    resample_g = torch.Generator().manual_seed(seed * 997 + 193)
    for batch in val_batches:
        for row in batch:
            key = tuple(row.tolist())
            for _ in range(64):
                if key not in seen:
                    break
                row.copy_(_sample_markov_batch(transition_table, 1, seq_len, resample_g)[0])
                key = tuple(row.tolist())
            if key in seen:
                raise ValueError("Could not sample disjoint validation sequences after 64 retries")
            seen.add(key)
    return train_batches, val_batches, transition_table


def run_converged_benchmark(
    *,
    seeds: List[int],
    steps: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    n_layers: int,
    chunk_size: int,
    use_compile: bool,
    force_cpu: bool,
    out_path: Optional[Path],
    warmup_steps: int = 3,
) -> Dict[str, Any]:
    device = select_device(force_cpu=force_cpu)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        amp_dtype = torch.bfloat16
    elif device.type == "mps":
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float32

    rmsnorm_audit = verify_rmsnorm_fold_fp64()
    ce_audit = verify_chunked_ce_fp64()
    assert rmsnorm_audit["max_abs_err"] < 1e-12, f"RMSNorm fold parity failed: {rmsnorm_audit}"
    assert ce_audit["loss_abs_err"] < 1e-12, f"ChunkedCE loss parity failed: {ce_audit}"
    assert ce_audit["grad_hidden_max_abs_err"] < 1e-12, f"ChunkedCE grad_h parity failed: {ce_audit}"
    assert ce_audit["grad_weight_max_abs_err"] < 1e-12, f"ChunkedCE grad_w parity failed: {ce_audit}"

    warmup_steps = max(1, int(warmup_steps))
    chunked_ce = ChunkedLinearCrossEntropy(chunk_size=chunk_size)
    seed_results: List[Dict[str, Any]] = []

    def _run_train_step(
        model_ref: MiniSwiGLULM,
        opt_ref: torch.optim.Optimizer,
        batch: torch.Tensor,
        arm_name: str,
    ) -> float:
        x_in, y_tgt = batch[:, :-1], batch[:, 1:]
        opt_ref.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            if arm_name == "baseline_eager":
                logits = model_ref(x_in)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size).float(), y_tgt.reshape(-1))
            else:
                h = model_ref.forward_hidden(x_in)
                loss = chunked_ce(h, model_ref.lm_head.weight, y_tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_ref.parameters(), 1.0)
        opt_ref.step()
        return float(loss.item())

    for seed_idx, seed in enumerate(seeds):
        seed_everything(seed)
        train_batches, val_batches, _ = make_train_val_lm_splits(
            n_train_batches=max(4, min(steps, 64)),
            n_val_batches=1,
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            seed=seed,
        )
        val_batch = val_batches[0].to(device)

        base_model = MiniSwiGLULM(
            vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers
        ).to(device=device)

        # Alternate arm execution order across seeds so neither arm systematically inherits cold state
        arm_order = (
            ("baseline_eager", "chunked_ce_lossless")
            if seed_idx % 2 == 0
            else ("chunked_ce_lossless", "baseline_eager")
        )
        arm_metrics: Dict[str, Any] = {}
        for arm in arm_order:
            # Explicit per-arm warmup on a throwaway copy so CUDA context / cuBLAS / AdamW kernels
            # are warm before timing while both timed arms start from identical base_model weights.
            warmup_model = copy.deepcopy(base_model).to(device=device)
            warmup_opt = torch.optim.AdamW(warmup_model.parameters(), lr=3e-4, weight_decay=0.01)
            for w_step in range(warmup_steps):
                w_batch = train_batches[w_step % len(train_batches)].to(device, non_blocking=True)
                _run_train_step(warmup_model, warmup_opt, w_batch, arm)
            del warmup_model, warmup_opt
            sync_device(device)

            model = copy.deepcopy(base_model).to(device=device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
            sync_device(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()

            last_loss = 0.0
            for step in range(steps):
                batch = train_batches[step % len(train_batches)].to(device, non_blocking=True)
                last_loss = _run_train_step(model, opt, batch, arm)

            sync_device(device)
            train_s = time.perf_counter() - t0
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0
            )

            # Eval + lossless RMSNorm fold inference probe
            model.eval()
            with torch.no_grad():
                val_logits = model(val_batch[:, :-1])
                val_nll = float(
                    F.cross_entropy(val_logits.reshape(-1, vocab_size).float(), val_batch[:, 1:].reshape(-1)).item()
                )
            folded = fold_lm_rmsnorms(model).eval()
            with torch.no_grad():
                fold_logits = folded(val_batch[:, :-1])
                fold_nll = float(
                    F.cross_entropy(fold_logits.reshape(-1, vocab_size).float(), val_batch[:, 1:].reshape(-1)).item()
                )

            # Inference timing (warm-started equally and alternating order across seeds)
            inf_x = val_batch[:, :-1]
            def _time_inf(fn, n_iters: int = 10) -> float:
                with torch.no_grad():
                    for _ in range(3):
                        _ = fn(inf_x)
                    sync_device(device)
                    ts = time.perf_counter()
                    for _ in range(n_iters):
                        _ = fn(inf_x)
                    sync_device(device)
                    dt_s = max(1e-9, time.perf_counter() - ts)
                return float(n_iters * inf_x.numel() / dt_s)

            n_timing = 20 if device.type == "cuda" else 4
            if seed_idx % 2 == 0:
                eager_tok_s = _time_inf(model, n_iters=n_timing)
                folded_tok_s = _time_inf(folded, n_iters=n_timing)
            else:
                folded_tok_s = _time_inf(folded, n_iters=n_timing)
                eager_tok_s = _time_inf(model, n_iters=n_timing)
            compiled_tok_s: Optional[float] = None
            if use_compile and device.type == "cuda":
                try:
                    compiled_mod = torch.compile(folded, mode="reduce-overhead")
                    compiled_tok_s = _time_inf(compiled_mod, n_iters=n_timing)
                except Exception:
                    compiled_tok_s = None

            arm_metrics[arm] = {
                "final_train_loss": round(last_loss, 6),
                "val_nll": round(val_nll, 6),
                "folded_val_nll": round(fold_nll, 6),
                "fold_val_nll_delta": round(abs(val_nll - fold_nll), 8),
                "train_wall_s": round(train_s, 4),
                "train_tok_per_s": round((steps * batch_size * seq_len) / max(1e-9, train_s), 2),
                "peak_vram_mb": round(peak_vram_mb, 2),
                "inf_eager_tok_per_s": round(eager_tok_s, 2),
                "inf_folded_tok_per_s": round(folded_tok_s, 2),
                "inf_compiled_tok_per_s": round(compiled_tok_s, 2) if compiled_tok_s is not None else None,
            }

        seed_results.append({"seed": seed, "arm_order": list(arm_order), "arms": arm_metrics})

    report = {
        "meta": {
            "script": "run_5090_llm_speed_converged.py",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "seeds": seeds,
            "steps": steps,
            "warmup_steps": warmup_steps,
            "arm_order_policy": "alternating_per_seed_with_per_arm_warmup",
            "val_split_policy": "shared_markov_table_disjoint_sequences",
            "batch_size": batch_size,
            "seq_len": seq_len,
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layers": n_layers,
        },
        "fp64_parity_audits": {
            "rmsnorm_fold": rmsnorm_audit,
            "chunked_ce": ce_audit,
        },
        "per_seed": seed_results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RTX 5090 (sm_120) 3-Seed >=1,500-Step Converged Lossless Speed Re-Qualification"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast smoke verification on Mac/CPU (1 seed, 3 steps, small model/vocab)",
    )
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.dry_run:
        res = run_converged_benchmark(
            seeds=[0],
            steps=3,
            batch_size=2,
            seq_len=16,
            vocab_size=256,
            d_model=64,
            n_heads=4,
            d_ff=128,
            n_layers=2,
            chunk_size=16,
            use_compile=False,
            force_cpu=True,
            out_path=Path(args.out) if args.out else None,
            warmup_steps=1,
        )
    else:
        res = run_converged_benchmark(
            seeds=args.seeds,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            n_layers=args.n_layers,
            chunk_size=args.chunk_size,
            use_compile=(not args.no_compile),
            force_cpu=args.cpu,
            out_path=Path(args.out) if args.out else None,
            warmup_steps=args.warmup_steps,
        )
    print(json.dumps(res["fp64_parity_audits"], indent=2))
    print(f"[run_5090_llm_speed_converged] OK (device={res['meta']['device']}, seeds={res['meta']['seeds']}, steps={res['meta']['steps']})")


if __name__ == "__main__":
    main()
