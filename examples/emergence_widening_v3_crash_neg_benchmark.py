#!/usr/bin/env python3
"""Item #38 CLI Entry: Mixed Growth + Anti-Overfit Co-Training via Real Crash-Negative Data (Qwen3.5-0.8B 5-Arm)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

# Enforce strict offline mode before importing transformers / huggingface_hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.emergence_widening_v3_crash_neg.benchmark import (
    ARM_NAMES,
    BenchmarkConfigV3,
    run_emergence_widening_v3_crash_neg_benchmark,
)
from research_rl.emergence_widening_v3_crash_neg.guards import (
    MODEL_LOCK,
    OFFICIAL_RESULTS_PATH,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    file_lock,
    publish_results_json,
    sha256,
    validate_output_path,
)


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts} UTC] {msg}", flush=True)


def _parse_seeds(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _print_summary_table(result: dict) -> None:
    phys = result["physics_and_controller_audit"]
    co = result["co_training_crash_loop"]
    rounds = co["rounds"]
    print("\n=== ITEM #38: MIXED GROWTH + CRASH-NEGATIVE CO-TRAINING (REAL QWEN3.5-0.8B 5-ARM) ===", flush=True)
    print(
        f"max_split_logit_shock={phys['max_split_logit_shock']:.3e} (zero_shock={phys['zero_shock_verified']}), "
        f"exact_final_param_parity={phys['exact_final_param_parity_verified']}, "
        f"max_rollback_drift={phys['max_rollback_weight_drift']:.1e}, "
        f"J_theta={phys['joint_controller_architecture']['parameter_bytes']}B "
        f"(<48KB={phys['joint_controller_architecture']['under_48kb_verified']})",
        flush=True,
    )
    print(
        "Stage 1 Crash-Negative Loop (Round 0 -> Round 1 -> Round 2): "
        f"crash_rate={[round(x, 3) for x in co['crash_rate_curve']]}, "
        f"unseen_eval_crash_rate={[round(x, 3) for x in co['unseen_eval_crash_rate_curve']]}, "
        f"dist_from_crash={[round(x, 4) for x in co['distance_from_crash_curve']]}, "
        f"crash_buf={rounds['round2']['crash_buffer_size']}, "
        f"stage1_wall={co['stage1_wall_seconds']:.1f}s",
        flush=True,
    )
    print(
        f"{'Arm':<34} | {'Test NLL':>13} | {'Pass@1':>11} | {'Gap':>8} | {'Val AUC':>13} | {'dLM':>8} | {'Wall(s)':>7} | {'Ovhd%':>6} | {'RB':>3} | {'Cr':>3} | {'Pr':>3}",
        flush=True,
    )
    print("-" * 136, flush=True)
    for arm in ARM_NAMES:
        s = result["arm_summaries"][arm]
        print(
            f"{arm:<34} | "
            f"{s['heldout_test_nll']['mean']:.4f}+-{s['heldout_test_nll']['std']:.4f} | "
            f"{s['heldout_pass_at_1']['mean']:.3f}+-{s['heldout_pass_at_1']['std']:.3f} | "
            f"{s['train_val_gap_final']['mean']:+.4f} | "
            f"{s['val_nll_auc']['mean']:.4f}+-{s['val_nll_auc']['std']:.4f} | "
            f"{s['delta_lm_nll']['mean']:+.4f} | "
            f"{s['train_wall_seconds']['mean']:7.1f} | "
            f"{s['overhead_pct_vs_arm0']:+5.1f}% | "
            f"{s['total_rollback_events']:3d} | "
            f"{s['total_crash_events']:3d} | "
            f"{s['hard_pruned_channels_count']:3d}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Item #38: Mixed Growth + Anti-Overfit Co-Training via Real Crash-Negative Data"
    )
    parser.add_argument("--device", type=str, default="mps", help="Torch device (mps, cuda, cpu, auto)")
    parser.add_argument("--dtype", type=str, default="float32", help="Model dtype (float32, bfloat16, float16)")
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated random seeds")
    parser.add_argument("--quick", action="store_true", help="Fast smoke mode (must use non-official --output)")
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT / OFFICIAL_RESULTS_PATH),
        help="Output JSON path (official default requires non-quick formal run)",
    )
    parser.add_argument("--model-path", type=str, default=None, help="Optional local Qwen snapshot override")
    args = parser.parse_args(argv)

    formal = not args.quick
    seeds = _parse_seeds(args.seeds)
    if formal and len(seeds) < 3:
        raise ValueError(f"Formal run requires at least 3 seeds; got {seeds}")

    validate_output_path(args.output, formal=formal, root=ROOT)

    _log("Capturing concurrency-safe integrity baseline (32 pinned sealed runs incl. #33/#34 + 77 locked sources + 4 LM docs)...")
    baseline = capture_integrity_baseline(root=ROOT)

    with file_lock(MODEL_LOCK):
        _log(f"Acquired MODEL_LOCK ({MODEL_LOCK}); loading verified offline Qwen/Qwen3.5-0.8B on {args.device} ({args.dtype})...")
        runtime = QwenRuntime.load(
            model_path=args.model_path,
            device=args.device,
            dtype=args.dtype,
            top_blocks=4,
        )
        assert_zero_hooks(runtime.model)
        runtime.assert_pristine(deep=True)

        config = BenchmarkConfigV3.quick_preset() if args.quick else BenchmarkConfigV3()
        result = run_emergence_widening_v3_crash_neg_benchmark(
            runtime,
            seeds=seeds,
            config=config,
            quick=args.quick,
            log_fn=_log,
        )

        integrity_checks = assert_integrity_unchanged(baseline, root=ROOT)
        result["repository_integrity_audit"] = integrity_checks

        published = publish_results_json(
            args.output,
            result,
            formal=formal,
            baseline=baseline,
            root=ROOT,
        )

    digest = sha256(published)
    _print_summary_table(result)
    _log(f"Published atomically (0644) -> {published}")
    _log(f"SHA-256: {digest}")
    _log(f"Total benchmark wall time: {result['total_wall_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
