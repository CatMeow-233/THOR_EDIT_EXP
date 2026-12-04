#!/usr/bin/env python3
"""Formal 3-scenario x 5-arm real Qwen/Qwen3.5-0.8B benchmark for CosineWarmupOnlineBOScheduler."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from research_rl.cosine_bo_scheduler.benchmark import ARM_NAMES, run_benchmark
from research_rl.cosine_bo_scheduler.guards import (
    OFFICIAL_OUTPUT,
    capture_integrity_baseline,
    publish_result,
    validate_output,
)


def _parse_seeds(raw: str) -> tuple[int, ...]:
    seeds = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not seeds:
        raise ValueError("At least one seed must be provided")
    return seeds


def _print_summary_table(report: dict) -> None:
    print("\n" + "=" * 116)
    print("COSINE WARMUP + ONLINE GP-BO BENCHMARK SUMMARY (Real Qwen/Qwen3.5-0.8B)")
    print("=" * 116)
    for sc_name, sc_data in report["scenarios"].items():
        print(f"\nScenario: {sc_name} — {sc_data['spec']['description']}")
        header = (
            f"{'Arm':<32} | {'Test NLL':>13} | {'Acc':>11} | {'Best Val':>8} | "
            f"{'Steps':>6} | {'Wall(s)':>7} | {'Save%':>6} | {'BO(ms)':>6} | {'HPUpd':>5} | {'Drift':>6}"
        )
        print(header)
        print("-" * len(header))
        for arm in ARM_NAMES:
            s = sc_data["arms"][arm]
            nll_m, nll_s = s["heldout_test_nll"]["mean"], s["heldout_test_nll"]["std"]
            acc_m, acc_s = s["heldout_task_acc"]["mean"], s["heldout_task_acc"]["std"]
            bval = s["best_val_nll"]["mean"]
            st = s["steps_executed"]["mean"]
            wall = s["wall_seconds"]["mean"]
            save = s["wall_time_saved_vs_cosine_pct"]["mean"]
            bo = s["bo_overhead_ms_total"]["mean"]
            hpu = s["hyperparam_updates_count"]["mean"]
            drift = s["max_rollback_weight_drift"]
            print(
                f"{arm:<32} | {nll_m:6.4f}±{nll_s:5.4f} | {acc_m:5.3f}±{acc_s:4.3f} | "
                f"{bval:8.4f} | {st:6.1f} | {wall:7.2f} | {save:+5.1f}% | {bo:6.1f} | {hpu:5.1f} | {drift:6.1e}"
            )
        lv = report["litmus_verdicts"][sc_name]
        for comp_name, comp in lv.items():
            print(
                f"  Litmus {comp_name}: {comp['verdict'].upper()} "
                f"(mean_delta_nll={comp['mean_delta_test_nll']:+.4f}, "
                f"W/T/L={comp['wins']}/{comp['ties']}/{comp['losses']}, "
                f"wall_saved={comp['mean_wall_time_saved_pct']:+.1f}%)"
            )
    print("\nHonest Conclusions:")
    for line in report["honest_conclusions"]:
        print(f"  - {line}")
    print("=" * 116)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CosineWarmupOnlineBOScheduler benchmark on Qwen3.5-0.8B.")
    parser.add_argument("--device", default="mps", help="Execution device (mps, cuda, cpu, auto)")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16", "auto"))
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated seed list (formal default: 0,1,2)")
    parser.add_argument("--model-path", default=None, help="Optional local Qwen3.5-0.8B snapshot directory")
    parser.add_argument("--output", default=None, help="Output JSON path (formal default: runs/cosine_bo_scheduler/results.json)")
    parser.add_argument("--quick", action="store_true", help="Short diagnostic run (must output outside workspace)")
    parser.add_argument("--demo", action="store_true", help="1-seed fast demo run (prints summary; external output if set)")
    args = parser.parse_args(argv)

    is_quick = bool(args.quick or args.demo)
    seeds = (0,) if args.demo else _parse_seeds(args.seeds)
    formal = (not is_quick) and (seeds == (0, 1, 2))

    if args.output is not None:
        out_path = Path(args.output)
    elif formal:
        out_path = ROOT / OFFICIAL_OUTPUT
    else:
        out_path = Path("/tmp/cosine_bo_scheduler_quick.json")

    baseline = capture_integrity_baseline(root=ROOT)
    destination = validate_output(out_path, formal=formal, root=ROOT)

    report = run_benchmark(
        device=args.device,
        dtype=args.dtype,
        seeds=seeds,
        quick=is_quick,
        model_path=args.model_path,
        root=ROOT,
    )
    published = publish_result(
        out_path,
        destination,
        report,
        formal=formal,
        baseline=baseline,
        root=ROOT,
    )
    digest = hashlib.sha256(published.read_bytes()).hexdigest()
    _print_summary_table(report)
    print(f"\nPublished JSON: {published}")
    print(f"SHA-256:        {digest}")
    print(f"Total Wall:     {report['total_benchmark_wall_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
