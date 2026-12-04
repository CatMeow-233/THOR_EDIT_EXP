"""Formal 3-seed x 6-arm matched-budget litmus benchmark CLI for StagedApexPipeline on real Qwen/Qwen3.5-0.8B."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_rl.staged_apex_pipeline.benchmark import ARM_NAMES, run_formal_benchmark


def _parse_seeds(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--seeds must contain at least one integer seed")
    return [int(p) for p in parts]


def _print_summary(result: dict[str, object], digest: str, output_path: str) -> None:
    print("\n" + "=" * 96)
    print("ITEM #31 · STAGED APEX PIPELINE · 6-ARM THREE-AXIS LITMUS SUMMARY")
    print("=" * 96)
    print(f"Output : {output_path}")
    print(f"SHA256 : {digest}")
    print(
        f"Mode   : {result['mode']} | Seeds={result['seeds']} | Device={result['device']} | "
        f"Dtype={result['dtype']} | Budget={result['config']['total_budget']} | "
        f"Wall={result['total_benchmark_wall_seconds']:.1f}s | MaxDrift={result['max_global_rollback_weight_drift']:.1e}"
    )

    header = (
        f"{'Arm':<33} | {'ID P@1':>7} | {'ID P@4':>7} | {'ID Prob':>7} | {'ID NLL':>6} | "
        f"{'OOD P@1':>7} | {'OOD NLL':>7} | {'LM NLL':>6} | {'dLM':>7} | {'Steps':>5} | {'Wall':>6}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    summaries = result["arm_summaries"]
    for arm in ARM_NAMES:
        m = summaries[arm]["metrics"]
        c = summaries[arm]["cost"]
        print(
            f"{arm:<33} | "
            f"{m['id_pass_at_1']['mean']:7.3f} | "
            f"{m['id_pass_at_4']['mean']:7.3f} | "
            f"{m['id_gold_prob']['mean']:7.3f} | "
            f"{m['id_test_nll']['mean']:6.3f} | "
            f"{m['ood_c_pass_at_1']['mean']:7.3f} | "
            f"{m['ood_c_nll']['mean']:7.3f} | "
            f"{m['lm_test_nll']['mean']:6.3f} | "
            f"{m['delta_lm_nll']['mean']:+7.4f} | "
            f"{c['steps_executed']['mean']:5.1f} | "
            f"{c['wall_seconds']['mean']:5.1f}s"
        )
    print("-" * len(header))

    arm5 = summaries["arm5_staged_apex_ours"]
    if "stage_trajectory_summary" in arm5:
        print("\nArm 5 Stage-by-Stage Progression (Mean across seeds):")
        traj = arm5["stage_trajectory_summary"]
        for st in ("post_stage2", "post_stage3", "post_stage4"):
            sm = traj[st]
            print(
                f"  {st:<12}: ID P@1={sm['id_pass_at_1']['mean']:.3f} | ID P@4={sm['id_pass_at_4']['mean']:.3f} | "
                f"ID Prob={sm['id_gold_prob']['mean']:.3f} | ID NLL={sm['id_test_nll']['mean']:.3f} | "
                f"OOD P@1={sm['ood_c_pass_at_1']['mean']:.3f} | OOD NLL={sm['ood_c_nll']['mean']:.3f} | "
                f"LM NLL={sm['lm_test_nll']['mean']:.3f} (dLM={sm['delta_lm_nll']['mean']:+.4f})"
            )
        d4 = arm5["stage4_apex_delta_summary"]
        print(
            "  stage4_delta: "
            f"ID P@1={d4['id_pass_at_1']['mean']:+.3f} | ID P@4={d4['id_pass_at_4']['mean']:+.3f} | "
            f"ID Prob={d4['id_gold_prob']['mean']:+.3f} | ID NLL={d4['id_test_nll']['mean']:+.3f} | "
            f"OOD P@1={d4['ood_c_pass_at_1']['mean']:+.3f} | OOD NLL={d4['ood_c_nll']['mean']:+.3f} | "
            f"dLM={d4['delta_lm_nll']['mean']:+.4f}"
        )

    print("\nLitmus Verdicts (arm5_staged_apex_ours vs baselines):")
    for key, comp in result["litmus_verdicts"]["pairwise_vs_arm5"].items():
        a1 = comp["axis1_seed_metric_tally"]
        a2 = comp["axis2_seed_metric_tally"]
        d_id = comp["axis1_capability_ceiling"]["id_pass_at_1"]["mean_delta"]
        d_nll = comp["axis1_capability_ceiling"]["id_test_nll"]["mean_delta"]
        d_ood = comp["axis2_ood_and_lm_preservation"]["ood_c_pass_at_1"]["mean_delta"]
        d_lm = comp["axis2_ood_and_lm_preservation"]["delta_lm_nll"]["mean_delta"]
        print(
            f"  {key:<38}: Axis1(W/T/L)={a1['wins']}/{a1['ties']}/{a1['losses']} "
            f"(dID_P1={d_id:+.3f}, dID_NLL={d_nll:+.3f}) | "
            f"Axis2(W/T/L)={a2['wins']}/{a2['ties']}/{a2['losses']} "
            f"(dOOD_P1={d_ood:+.3f}, ddLM={d_lm:+.4f})"
        )
    print("=" * 96)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Item #31 Staged Apex Pipeline 6-arm benchmark.")
    parser.add_argument("--device", default="mps", help="Compute device: mps, cuda, cpu, or auto")
    parser.add_argument("--dtype", default="float32", help="Model dtype: float32, bfloat16, float16, or auto")
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated random seeds (default: 0,1,2)")
    parser.add_argument("--budget", type=int, default=None, help="Total matched gradient step budget (default: 40 formal, 10 quick)")
    parser.add_argument("--algo", default="cispo", choices=("cispo", "grpo"), help="Stage 3 standard RL algorithm")
    parser.add_argument("--quick", action="store_true", help="Run reduced quick smoke configuration")
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: runs/staged_apex_pipeline/results.json for formal, /tmp/staged_apex_quick.json for quick)",
    )
    parser.add_argument("--model-path", default=None, help="Optional local Qwen3.5-0.8B snapshot directory")
    args = parser.parse_args()

    seeds = _parse_seeds(args.seeds)
    formal = not args.quick
    budget = args.budget if args.budget is not None else (10 if args.quick else 40)
    output = args.output if args.output is not None else (
        "runs/staged_apex_pipeline/results.json" if formal else "/tmp/staged_apex_quick.json"
    )

    result, digest = run_formal_benchmark(
        output_path=output,
        device=args.device,
        dtype=args.dtype,
        seeds=seeds,
        total_budget=budget,
        rl_algo=args.algo,
        quick=args.quick,
        formal=formal,
        model_path=args.model_path,
        verbose=True,
    )
    _print_summary(result, digest, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
