#!/usr/bin/env python3
"""CLI runner for Item #42: C1 Advisor-Requested Prior Baselines vs TLC on real Qwen/Qwen3.5-0.8B (N=400)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.c1_advisor_baselines.benchmark import BenchmarkConfig, METHOD_ORDER, run_benchmark
from research_rl.c1_advisor_baselines.guards import OFFICIAL_RESULTS_PATH, sha256


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run C1 advisor-requested baselines (Task Arithmetic / TIES / DARE / BiC / WA) vs TLC on Qwen3.5-0.8B (N=400)."
    )
    parser.add_argument("--device", default="mps", help="Execution device (mps, cuda, cpu, auto).")
    parser.add_argument("--dtype", default="float32", help="Model dtype (float32, bfloat16, float16).")
    parser.add_argument("--model", default=None, help="Optional local Qwen3.5-0.8B snapshot directory.")
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated integer seeds (default: 0,1,2).")
    parser.add_argument("--quick", action="store_true", help="Run reduced-step smoke check (must write outside workspace).")
    parser.add_argument(
        "--out",
        default=str(ROOT / OFFICIAL_RESULTS_PATH),
        help="Output JSON path (official runs/c1_advisor_baselines/results.json requires non-quick formal run).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = BenchmarkConfig.for_mode(quick=bool(args.quick), seeds=seeds)
    formal = not bool(args.quick)

    result = run_benchmark(
        cfg=cfg,
        device=args.device,
        dtype=args.dtype,
        model_path=args.model,
        out_path=args.out,
        formal=formal,
    )

    out_file = Path(result["published_path"])
    digest = sha256(out_file)
    print("\n=== Item #42 Summary (3-seed N=400 Qwen/Qwen3.5-0.8B) ===", flush=True)
    for m_name in METHOD_ORDER:
        ms = result["method_summaries"][m_name]
        ov = ms["overall_acc"]
        old = ms["old_domain_acc"]
        new = ms["new_domain_acc"]
        ab = ms["unseen_compositional_acc"]
        hij = ms["readout_hijack_rate"]
        print(
            f"  {m_name:30s} | "
            f"Overall={ov['mean']*100:5.2f}% [{ov['wilson_95_ci'][0]*100:5.2f}, {ov['wilson_95_ci'][1]*100:5.2f}] | "
            f"Old={old['mean']*100:5.2f}% New={new['mean']*100:5.2f}% AB={ab['mean']*100:5.2f}% | "
            f"Hijack={hij['mean']*100:5.2f}% | dLM={ms['delta_lm_nll']['mean']:+.4f} | "
            f"Replay={ms['replay_bytes']}B ExtraP={ms['extra_inference_params']}",
            flush=True,
        )
    print(f"\nPublished: {out_file}", flush=True)
    print(f"SHA-256  : {digest}", flush=True)
    print(f"TotalWall: {result['total_wall_seconds']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
