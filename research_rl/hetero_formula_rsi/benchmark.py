"""Dual-Track Benchmark Orchestrator for Item #48 (Heterogeneous Formula Neural Network RSI).

Coordinates:
  - Concurrency-safe repository integrity baseline & post-run verification (`git diff --name-only == []`,
    31 pinned sealed runs, 77 locked sources, 4 corpus docs; NEVER hardcodes runs/ file count).
  - Repository-wide `MODEL_LOCK` (`/tmp/thor-blackbox-tlc-qwen-model.lock`) for real `Qwen/Qwen3.5-0.8B` MPS execution.
  - MPS `bfloat16` stability probe with automatic safe fallback to `float32` + smaller chunk batch size.
  - Track B: 5-method formula convergence & real Qwen lottery-path distillation + 2x OOD extrapolation + microsecond latency.
  - Track A: Outer-loop meta-discovery (meta_train/meta_val ONLY, Pass@1 + entropy health, NO val NLL) +
    Inner-loop 6-arm matched-budget showdown on unseen eval_train -> N=300 (200 ID + 100 OOD) x 3 seeds = 900 pooled.
  - Atomic `0o644` publication to `runs/hetero_formula_rsi/results.json`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Sequence

from .guards import (
    MODEL_LOCK,
    OFFICIAL_RESULTS_PATH,
    ROOT,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    clear_device_cache,
    file_lock,
    probe_qwen_runtime_with_dtype_fallback,
    publish_results_json,
    validate_output_path,
)
from .track_a_rl_rsi import MockQwenRLRuntime, run_track_a_benchmark
from .track_b_distill import run_track_b_benchmark


@dataclass(frozen=True)
class HeteroFormulaRSIConfig:
    quick: bool = False
    mock_cpu: bool = False
    seeds: tuple[int, ...] = (0, 1, 2)
    preferred_dtype: str = "bfloat16"
    device: str = "auto"
    top_blocks: int = 4
    track_b_steps: int = 280
    track_a_rl_steps: int = 24
    max_terms: int = 5
    eval_chunk_size: int = 32
    model_path: str | None = None

    @classmethod
    def for_mode(
        cls,
        *,
        quick: bool = False,
        mock_cpu: bool = False,
        seeds: Sequence[int] | None = None,
        preferred_dtype: str = "bfloat16",
        device: str = "auto",
        track_b_steps: int | None = None,
        track_a_rl_steps: int | None = None,
        max_terms: int = 5,
        model_path: str | None = None,
    ) -> HeteroFormulaRSIConfig:
        if quick or mock_cpu:
            return cls(
                quick=True,
                mock_cpu=mock_cpu,
                seeds=tuple(int(s) for s in (seeds if seeds is not None else (0, 1))),
                preferred_dtype="float32" if mock_cpu else preferred_dtype,
                device="cpu" if mock_cpu else device,
                track_b_steps=int(track_b_steps if track_b_steps is not None else 110),
                track_a_rl_steps=int(track_a_rl_steps if track_a_rl_steps is not None else 4),
                max_terms=int(max_terms),
                eval_chunk_size=16,
                model_path=model_path,
            )
        return cls(
            quick=False,
            mock_cpu=False,
            seeds=tuple(int(s) for s in (seeds if seeds is not None else (0, 1, 2))),
            preferred_dtype=preferred_dtype,
            device=device,
            track_b_steps=int(track_b_steps if track_b_steps is not None else 280),
            track_a_rl_steps=int(track_a_rl_steps if track_a_rl_steps is not None else 24),
            max_terms=int(max_terms),
            eval_chunk_size=32,
            model_path=model_path,
        )


def run_dual_track_benchmark(
    config: HeteroFormulaRSIConfig,
    *,
    output_path: Path | str | None = None,
    formal: bool = False,
    root: Path = ROOT,
) -> dict[str, object]:
    """Execute full Item #48 Dual-Track (Track B + Track A) benchmark and optionally publish atomic 0644 JSON."""
    if formal and (config.quick or config.mock_cpu):
        raise ValueError("Formal run cannot use quick=True or mock_cpu=True")

    started = perf_counter()
    baseline = capture_integrity_baseline(root=root)

    if output_path is not None:
        validate_output_path(output_path, formal=formal, root=root)

    lock_audit: dict[str, object]
    dtype_audit: dict[str, object]
    model_identity: dict[str, object]

    if config.mock_cpu:
        runtime = MockQwenRLRuntime()
        lock_audit = {"lock_acquired": False, "reason": "mock_cpu_mode"}
        dtype_audit = {
            "preferred_dtype": "float32",
            "selected_dtype": "float32",
            "fallback_triggered": False,
            "recommended_eval_chunk_size": config.eval_chunk_size,
        }
        model_identity = {"model_id": "MockQwenRLRuntime", "device": "cpu", "dtype": "torch.float32"}

        track_b_res = run_track_b_benchmark(
            runtime=None,
            seeds=config.seeds,
            steps=config.track_b_steps,
            max_terms=config.max_terms,
            quick=config.quick,
        )
        track_a_res = run_track_a_benchmark(
            runtime,
            seeds=config.seeds,
            rl_steps=config.track_a_rl_steps,
            max_terms=config.max_terms,
            eval_chunk_size=config.eval_chunk_size,
            quick=config.quick,
        )
    else:
        with file_lock(MODEL_LOCK) as lk:
            lock_audit = {"lock_acquired": True, **lk}
            runtime, dtype_audit = probe_qwen_runtime_with_dtype_fallback(
                model_path=config.model_path,
                device=config.device,
                preferred_dtype=config.preferred_dtype,
                top_blocks=config.top_blocks,
            )
            try:
                model_identity = dict(runtime.identity)
                chunk_size = min(
                    int(config.eval_chunk_size),
                    int(dtype_audit["recommended_eval_chunk_size"]),
                )
                track_b_res = run_track_b_benchmark(
                    runtime=runtime,
                    seeds=config.seeds,
                    steps=config.track_b_steps,
                    max_terms=config.max_terms,
                    quick=config.quick,
                )
                clear_device_cache(runtime.device)
                track_a_res = run_track_a_benchmark(
                    runtime,
                    seeds=config.seeds,
                    rl_steps=config.track_a_rl_steps,
                    max_terms=config.max_terms,
                    eval_chunk_size=chunk_size,
                    quick=config.quick,
                )
                clear_device_cache(runtime.device)
            finally:
                try:
                    runtime.restore_base()
                except Exception:
                    pass
                clear_device_cache(runtime.device)
                del runtime

    integrity_after = assert_integrity_unchanged(baseline, root=root)
    total_wall = perf_counter() - started

    report: dict[str, object] = {
        "protocol": "item48_hetero_formula_neural_network_dual_track_rsi",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "formal": bool(formal),
        "config": asdict(config),
        "model_lock": lock_audit,
        "dtype_stability_audit": dtype_audit,
        "model_identity": model_identity,
        "total_wall_seconds": float(total_wall),
        "track_b_distill": track_b_res,
        "track_a_rl_rsi": track_a_res,
        "integrity_verification": integrity_after,
    }

    if output_path is not None:
        published = publish_results_json(
            output_path,
            report,
            formal=formal,
            baseline=baseline,
            root=root,
        )
        report["published_path"] = str(published)

    return report


__all__ = [
    "HeteroFormulaRSIConfig",
    "OFFICIAL_RESULTS_PATH",
    "run_dual_track_benchmark",
]
