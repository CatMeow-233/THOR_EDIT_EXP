"""Track D: RSI-RL V2 on 5x Larger Harder Unseen OOD Domain C (24 support / 24 verify / 60 test, 10 rounds)."""

from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from typing import Callable, Sequence

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.rsi_rl_loop_v2.runner import (
    ARM_NAMES_V2,
    RSILoopV2Config,
    run_seed_v2,
    summarize_seeds_v2,
)

from .datasets import build_track_d_harder_c_dataset


def build_track_d_config(*, quick: bool = False) -> RSILoopV2Config:
    """Build RSILoopV2Config with extended meta-training (8x4) and 10 unseen Domain C evolution rounds."""
    if quick:
        return RSILoopV2Config(
            quick=True,
            meta_episodes=2,
            meta_rounds_per_episode=2,
            eval_rounds_ab=2,
            eval_rounds_c=3,
        )
    return RSILoopV2Config(
        quick=False,
        meta_episodes=8,
        meta_rounds_per_episode=4,
        eval_rounds_ab=6,
        eval_rounds_c=10,
    )


def run_track_d(
    runtime: QwenRuntime,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    quick: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Run Track D: Complete 5-arm RSI-RL V2 benchmark on 5x larger harder unseen OOD Domain C."""
    def _emit(msg: str) -> None:
        if log is not None:
            log(f"[Track D] {msg}")

    t_start = perf_counter()
    tasks, tasks_manifest = build_track_d_harder_c_dataset(quick=quick)
    config = build_track_d_config(quick=quick)
    _emit(
        f"Harder Domain C splits: support={len(tasks['domain_c_support'])}, "
        f"verify={len(tasks['domain_c_verify'])}, test={len(tasks['domain_c_test'])} | "
        f"meta={config.meta_episodes}x{config.meta_rounds_per_episode}, eval_ab={config.eval_rounds_ab}, eval_c={config.eval_rounds_c}"
    )

    runtime.assert_pristine()
    seed_rows: list[dict] = []
    for seed in seeds:
        s = int(seed)
        _emit(f"--- Starting RSI-RL V2 seed={s} ---")
        row = run_seed_v2(runtime, tasks, seed=s, config=config, log=log)
        seed_rows.append(row)
        runtime.assert_pristine()

    summary = summarize_seeds_v2(seed_rows, config=config, tasks_manifest=tasks_manifest)
    total_wall = perf_counter() - t_start
    _emit(f"Track D finished in {total_wall:.1f}s")

    return {
        "schema_version": "overnight_scaleup_track_d_v1",
        "track": "track_d_rsi_v2_harder_c",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "quick" if quick else "formal",
        "seeds": [int(s) for s in seeds],
        "device": str(runtime.device),
        "dtype": str(runtime.dtype),
        "model_identity": dict(runtime.identity),
        "arm_names": list(ARM_NAMES_V2),
        **summary,
        "total_wall_seconds": float(total_wall),
    }
