#!/usr/bin/env python3
"""Item #39 CLI Entry: 8-Arm Convergence Speed Fusion (Modded-NanoGPT × Self-Owned Assets on Real Qwen3.5-0.8B)."""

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
from research_rl.nano_speed_fusion.benchmark import (
    ARM_NAMES,
    SpeedFusionConfig,
    run_nano_speed_fusion_benchmark,
)
from research_rl.nano_speed_fusion.guards import (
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


def _fmt_opt(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "   N/A"
    return f"{val:5.1f}{suffix}"


def _fmt_x(val: float | None) -> str:
    if val is None:
        return "  N/A"
    return f"{val:4.2f}x"


def _print_summary_table(result: dict) -> None:
    phys = result["physics_and_guard_audit"]
    cfg = result["config"]
    print("\n=== ITEM #39: CONVERGENCE SPEED 8-ARM FUSION LITMUS (REAL QWEN3.5-0.8B MPS FP32) ===", flush=True)
    print(
        f"exact_param_parity={phys['exact_final_param_parity_verified']} ({phys['final_trainable_params_all_arms']} params), "
        f"max_split_shock={phys['max_split_logit_shock']:.2e} (ok={phys['zero_shock_verified']}), "
        f"max_rollback_drift={phys['max_rollback_weight_drift']:.1e} (ok={phys['zero_rollback_drift_verified']})",
        flush=True,
    )
    if phys.get("arm7_learnability_gate_decision"):
        gd = phys["arm7_learnability_gate_decision"]
        print(f"arm7_learnability_gate: mode={gd['chosen_mode']} ({gd['reason']})", flush=True)

    print(
        f"\n{'Arm':<33} | {'M1(' + str(cfg['milestone_1_val_nll']) + ') St/Wall':>15} | "
        f"{'M2(' + str(cfg['milestone_2_val_nll']) + ') St/Wall':>15} | "
        f"{'M1 W-Spd':>8} | {'EqWallVal':>9} | {'TestNLL':>8} | {'Pass@1':>6} | {'OptKB':>6} | {'Verdict'}",
        flush=True,
    )
    print("-" * 140, flush=True)
    for arm in ARM_NAMES:
        s = result["arm_summaries"][arm]
        v = result["litmus_verdicts"][arm]
        m1_str = f"{_fmt_opt(s['steps_to_m1']['mean'])}/{_fmt_opt(s['wall_seconds_to_m1']['mean'], 's')}"
        m2_str = f"{_fmt_opt(s['steps_to_m2']['mean'])}/{_fmt_opt(s['wall_seconds_to_m2']['mean'], 's')}"
        print(
            f"{arm:<33} | {m1_str:>15} | {m2_str:>15} | {_fmt_x(v['m1_wall_speedup_x']):>8} | "
            f"{s['val_nll_at_arm0_wall']['mean']:9.4f} | {s['heldout_test_nll']['mean']:8.4f} | "
            f"{s['heldout_pass_at_1']['mean']:6.3f} | {s['optimizer_state_bytes'] / 1024.0:6.0f} | {v['verdict']}",
            flush=True,
        )

    sc = result["nano_tlc_scratch_audit"]
    print("\n=== 5090 SCRATCH-PRETRAINING NANO-TLC ARCHITECTURE AUDIT ===", flush=True)
    print(
        f"param_parity: GPT={sc['param_parity']['gpt_baseline_params']} vs Nano-TLC={sc['param_parity']['nano_tlc_params']} "
        f"(diff={sc['param_parity']['relative_diff_pct']:.2f}%)",
        flush=True,
    )
    for name, a in sc["arms"].items():
        print(
            f"  {name:<28} | val={a['final_val_loss']:.4f} | eqWall={a['equal_wall_clock_val_loss']:.4f} | "
            f"target_st={_fmt_opt(a['steps_to_target_loss'])} | target_w={_fmt_opt(a['wall_seconds_to_target_loss'], 's')} | "
            f"step_x={_fmt_x(a['step_speedup_x'])} | wall_x={_fmt_x(a['wall_speedup_x'])}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Item #39: 8-Arm Convergence Speed Fusion Benchmark")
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

    _log("Capturing concurrent-safe repo integrity baseline (32 sealed runs incl. #33/#34 + 77 locked sources + 4 LM docs)...")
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

        config = SpeedFusionConfig.quick_preset() if args.quick else SpeedFusionConfig()
        result = run_nano_speed_fusion_benchmark(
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
