#!/usr/bin/env python3
"""Production CLI for Item #30: Neural Activation + Blackbox Weight Lottery Ticket Tracer & Distillation.

Subcommands:
  extract-ticket  Trace real Qwen3.5-0.8B activations + weights -> ticket_path.pt
  distill         Distill CompactStudentLM using ticket_path.pt -> student_model.pt
  infer           Cold-load ONLY student_model.pt (zero teacher!) -> real text generation & tok/s
  benchmark       Run formal 3-seed x 6-arm litmus benchmark -> runs/ticket_tracer_distill/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from research_rl.ticket_tracer_distill.benchmark import STUDENT_ARM_NAMES, run_benchmark
from research_rl.ticket_tracer_distill.guards import (
    OFFICIAL_ARTIFACT_DIR,
    OFFICIAL_OUTPUT,
    capture_integrity_baseline,
    publish_result,
    validate_artifact_dir,
    validate_output,
)
from research_rl.ticket_tracer_distill.pipeline import (
    TicketTracerDistillationPipeline,
    infer_standalone,
)


def _parse_seeds(raw: str) -> tuple[int, ...]:
    seeds = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not seeds:
        raise ValueError("At least one seed must be provided")
    return seeds


def _print_benchmark_summary(report: dict) -> None:
    print("\n" + "=" * 116)
    print("ITEM #30: NEURAL TICKET TRACER + STANDALONE STUDENT DISTILLATION BENCHMARK (Real Qwen/Qwen3.5-0.8B)")
    print("=" * 116)

    print("\n[Stage A] Teacher 25% Sparsity Ticket Fidelity (Lower KL & NLL = Better, Higher Acc = Better)")
    header_a = f"{'Extractor':<28} | {'Keep%':>6} | {'KL(Full||Mask)':>15} | {'Masked NLL':>13} | {'Task Acc':>11} | {'Wall(s)':>8}"
    print(header_a)
    print("-" * len(header_a))
    for name in ("random_25", "magnitude_25", "neural_ticket_tracer_25"):
        s = report["stage_a_ticket_extraction"][name]
        print(
            f"{name:<28} | {s['actual_keep_ratio']['mean']*100:5.1f}% | "
            f"{s['heldout_kl_full_vs_masked']['mean']:7.4f}±{s['heldout_kl_full_vs_masked']['std']:6.4f} | "
            f"{s['masked_teacher_nll']['mean']:6.4f}±{s['masked_teacher_nll']['std']:5.4f} | "
            f"{s['masked_teacher_task_acc']['mean']:5.3f}±{s['masked_teacher_task_acc']['std']:4.3f} | "
            f"{s['extractor_wall_seconds']['mean']:8.2f}"
        )

    print("\n[Stage B] Student 6-Arm Distillation Litmus (CompactStudentLM vs 752.4M Qwen3.5-0.8B Teacher)")
    header_b = (
        f"{'Arm':<33} | {'Test NLL':>13} | {'Task NLL':>8} | {'LM NLL':>8} | "
        f"{'Teacher KL':>13} | {'Task Acc':>11} | {'Wall(s)':>8}"
    )
    print(header_b)
    print("-" * len(header_b))
    tref = report["stage_b_student_distillation"]["arm0_teacher_ref"]["full_teacher"]
    print(
        f"{'arm0_teacher_ref (752.4M)':<33} | {tref['heldout_test_nll']:6.4f}±0.0000 | "
        f"{tref['heldout_task_nll']:8.4f} | {tref['heldout_lm_nll']:8.4f} | "
        f"{0.0:6.4f}±0.0000 | {tref['heldout_task_acc']:5.3f}±0.000 | {'ref':>8}"
    )
    for arm in STUDENT_ARM_NAMES:
        s = report["stage_b_student_distillation"][arm]
        print(
            f"{arm:<33} | "
            f"{s['heldout_test_nll']['mean']:6.4f}±{s['heldout_test_nll']['std']:6.4f} | "
            f"{s['heldout_task_nll']['mean']:8.4f} | {s['heldout_lm_nll']['mean']:8.4f} | "
            f"{s['heldout_teacher_kl']['mean']:6.4f}±{s['heldout_teacher_kl']['std']:6.4f} | "
            f"{s['heldout_task_acc']['mean']:5.3f}±{s['heldout_task_acc']['std']:4.3f} | "
            f"{s['total_wall_seconds_including_tracer']['mean']:8.2f}"
        )

    sa = report.get("standalone_artifact_audit") or {}
    if sa:
        print(
            f"\n[Standalone Artifact] params={sa['student_params']:,} "
            f"({sa['compression_ratio_vs_teacher']}x smaller), ckpt={sa['student_checkpoint_mb']} MB, "
            f"student={sa['student_standalone_tok_per_sec']} tok/s vs teacher={sa['teacher_tok_per_sec']} tok/s "
            f"({sa['speedup_ratio']}x speedup)"
        )

    print("\nHonest Conclusions:")
    for line in report["honest_conclusions"]:
        print(f"  - {line}")
    print("=" * 116)


def _cmd_extract_ticket(args: argparse.Namespace) -> int:
    pipe = TicketTracerDistillationPipeline(
        device=args.device,
        dtype=args.dtype,
        model_path=args.model_path,
        top_blocks=args.top_blocks,
    )
    ticket, pt_path, json_path = pipe.extract_ticket(
        args.artifact_dir,
        keep_ratio=args.keep_ratio,
        tracer_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        quick=args.quick,
        root=ROOT,
    )
    print(json.dumps(ticket.summary_dict(), ensure_ascii=False, indent=2))
    print(f"Saved ticket path: {pt_path}")
    print(f"Saved summary:     {json_path}")
    return 0


def _cmd_distill(args: argparse.Namespace) -> int:
    pipe = TicketTracerDistillationPipeline(
        device=args.device,
        dtype=args.dtype,
        model_path=args.model_path,
        top_blocks=args.top_blocks,
    )
    student, res, model_path, cfg_path = pipe.distill_student(
        args.ticket_path,
        args.artifact_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        quick=args.quick,
        root=ROOT,
    )
    print(
        json.dumps(
            {
                "student_params": student.param_count(),
                "steps_executed": res.steps_executed,
                "best_val_nll": res.best_val_nll,
                "final_val_nll": res.final_val_nll,
                "train_wall_seconds": round(res.train_wall_seconds, 2),
                "student_model_pt": str(model_path),
                "student_config_json": str(cfg_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    out = infer_standalone(
        args.artifact_dir,
        args.prompt,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        use_chat_template=not args.raw_prompt,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    seeds = _parse_seeds(args.seeds)
    formal = (not args.quick) and (seeds == (0, 1, 2))
    out_path = Path(args.output) if args.output is not None else (
        ROOT / OFFICIAL_OUTPUT if formal else Path("/tmp/ticket_tracer_distill_quick.json")
    )
    export_dir = Path(args.export_dir) if args.export_dir is not None else (
        ROOT / OFFICIAL_ARTIFACT_DIR if formal else Path("/tmp/ticket_tracer_distill_quick_artifact")
    )

    baseline = capture_integrity_baseline(root=ROOT)
    destination = validate_output(out_path, formal=formal, root=ROOT)
    validated_export = validate_artifact_dir(export_dir, formal=formal, root=ROOT)

    report = run_benchmark(
        device=args.device,
        dtype=args.dtype,
        seeds=seeds,
        keep_ratio=args.keep_ratio,
        tracer_steps=args.tracer_steps,
        distill_steps=args.distill_steps,
        batch_size=args.batch_size,
        quick=args.quick,
        model_path=args.model_path,
        export_dir=validated_export,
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
    _print_benchmark_summary(report)
    print(f"\nPublished JSON:  {published}")
    print(f"SHA-256:         {digest}")
    print(f"Exported dir:    {validated_export}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Neural Ticket Tracer + Standalone CompactStudentLM Distillation CLI (Item #30)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract-ticket", help="Trace frozen Qwen activations+weights -> ticket_path.pt")
    p_ext.add_argument("--artifact-dir", required=True, help="Output directory for ticket_path.pt")
    p_ext.add_argument("--device", default="mps")
    p_ext.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16", "auto"))
    p_ext.add_argument("--model-path", default=None)
    p_ext.add_argument("--top-blocks", type=int, default=4)
    p_ext.add_argument("--keep-ratio", type=float, default=0.25)
    p_ext.add_argument("--steps", type=int, default=32)
    p_ext.add_argument("--batch-size", type=int, default=4)
    p_ext.add_argument("--lr", type=float, default=8e-3)
    p_ext.add_argument("--seed", type=int, default=0)
    p_ext.add_argument("--quick", action="store_true")
    p_ext.set_defaults(func=_cmd_extract_ticket)

    p_dist = sub.add_parser("distill", help="Distill standalone CompactStudentLM from ticket_path.pt")
    p_dist.add_argument("--ticket-path", required=True, help="Path to ticket_path.pt or directory containing it")
    p_dist.add_argument("--artifact-dir", required=True, help="Output directory for student_model.pt")
    p_dist.add_argument("--device", default="mps")
    p_dist.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16", "auto"))
    p_dist.add_argument("--model-path", default=None)
    p_dist.add_argument("--top-blocks", type=int, default=4)
    p_dist.add_argument("--steps", type=int, default=160)
    p_dist.add_argument("--batch-size", type=int, default=4)
    p_dist.add_argument("--lr", type=float, default=4e-3)
    p_dist.add_argument("--seed", type=int, default=0)
    p_dist.add_argument("--quick", action="store_true")
    p_dist.set_defaults(func=_cmd_distill)

    p_inf = sub.add_parser("infer", help="Cold-load standalone student_model.pt without teacher and generate")
    p_inf.add_argument("--artifact-dir", required=True, help="Directory with student_model.pt & student_config.json")
    p_inf.add_argument("--prompt", required=True, help="Input prompt text")
    p_inf.add_argument("--device", default="auto")
    p_inf.add_argument("--max-new-tokens", type=int, default=24)
    p_inf.add_argument("--temperature", type=float, default=0.0)
    p_inf.add_argument("--top-p", type=float, default=1.0)
    p_inf.add_argument("--seed", type=int, default=0)
    p_inf.add_argument("--raw-prompt", action="store_true", help="Encode prompt without chat template")
    p_inf.set_defaults(func=_cmd_infer)

    p_bench = sub.add_parser("benchmark", help="Run formal 3-seed x 6-arm litmus benchmark on Qwen3.5-0.8B")
    p_bench.add_argument("--device", default="mps")
    p_bench.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16", "auto"))
    p_bench.add_argument("--seeds", default="0,1,2")
    p_bench.add_argument("--keep-ratio", type=float, default=0.25)
    p_bench.add_argument("--tracer-steps", type=int, default=None)
    p_bench.add_argument("--distill-steps", type=int, default=None)
    p_bench.add_argument("--batch-size", type=int, default=4)
    p_bench.add_argument("--model-path", default=None)
    p_bench.add_argument("--output", default=None)
    p_bench.add_argument("--export-dir", default=None)
    p_bench.add_argument("--quick", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
