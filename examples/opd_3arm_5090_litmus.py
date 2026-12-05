#!/usr/bin/env python3
"""Single-GPU RTX 5090 / MPS OPD+RL CLI: TT-OPD Grad Parity, 3-Arm Staged Litmus, and 7-Arm Fused/APEX-EVO Benchmark."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.blackbox_tlc_nsr.qwen_runtime import select_device
from research_rl.hutter_nlu.pretrained import QWEN, default_hub, local_snapshot
from research_rl.opd_rl_fusion import (
    FusedTrainerConfig,
    MODEL_LOCK,
    StagedLitmusConfig,
    atomic_write_json,
    file_lock,
    run_fused_7arm_benchmark,
    run_three_arm_staged_litmus,
    verify_distinct_adapter_gradient_parity,
    verify_repo_isolation,
    verify_tt_opd_gradient_parity,
)


def _resolve_dtype(name: str) -> torch.dtype:
    key = name.strip().lower()
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype '{name}'; expected 'bfloat16' or 'float32'")


def _resolve_snapshot_path(model_arg: str | None) -> Path:
    if model_arg is not None:
        p = Path(model_arg).expanduser()
        if p.is_file() and p.suffix == ".safetensors":
            p = p.parent
        return p.resolve()
    return local_snapshot(QWEN, default_hub()).resolve()


def _load_hf_causal_lm(snapshot: Path, *, device: torch.device, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(device)
    return model, tokenizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OPD+RL Fusion CLI: TT-OPD Grad Parity, 3-Arm Staged Litmus, and 7-Arm Fused/APEX-EVO Benchmark."
    )
    parser.add_argument("--teacher", type=str, default=None, help="Offline teacher snapshot path (default: local Qwen3.5-0.8B).")
    parser.add_argument("--student", type=str, default=None, help="Offline student snapshot path (default: same as --teacher).")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--dtype", type=str, default="float32", choices=("bfloat16", "float32"))
    parser.add_argument(
        "--kl-mode",
        type=str,
        default="analytic_tail",
        choices=("analytic_tail", "hybrid_tail", "tt_reverse", "forward", "biased_topk"),
    )
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--refresh-rounds", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-new-tokens", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chain-rl", action="store_true", help="Chain identical RSTG-CISPO RL after all 3 OPD arms.")
    parser.add_argument("--rl-steps", type=int, default=4)
    parser.add_argument("--rl-draws", type=int, default=4)
    parser.add_argument("--rl-lr", type=float, default=1e-4)
    parser.add_argument("--rl-kl-redline", type=float, default=0.35)
    parser.add_argument(
        "--verify-tt-opd-grad",
        action="store_true",
        help="Run single-mini-batch real-vocab exact vs biased vs analytic 33rd bucket vs MC TT-OPD parity check.",
    )
    parser.add_argument("--mc-samples", type=int, default=256, help="Monte Carlo draws for --verify-tt-opd-grad.")
    parser.add_argument(
        "--run-fused-7arm",
        action="store_true",
        help="Run full 7-arm matched-budget FusedOPDRSTGTrainer + APEX-EVO (arm6) real benchmark.",
    )
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated seeds for --run-fused-7arm.")
    parser.add_argument("--total-steps", type=int, default=30, help="Matched total steps per arm for --run-fused-7arm.")
    parser.add_argument("--teacher-pretrain-steps", type=int, default=56, help="Disjoint teacher LoRA steps when teacher==student.")
    parser.add_argument("--quick", action="store_true", help="Use smaller splits for fast smoke checks.")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path (written atomically 0644).")
    parser.add_argument(
        "--no-model-lock",
        action="store_true",
        help="Disable repo-level MODEL_LOCK (NOT allowed on shared local MPS).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = select_device(args.device)
    dtype = _resolve_dtype(args.dtype)
    teacher_path = _resolve_snapshot_path(args.teacher)
    student_path = _resolve_snapshot_path(args.student) if args.student is not None else teacher_path
    use_lock = (not args.no_model_lock) and device.type in ("mps", "cuda")

    lock_ctx = file_lock(MODEL_LOCK) if use_lock else nullcontext({"path": None, "wait_seconds": 0.0})
    with lock_ctx as lock_info:
        if args.verify_tt_opd_grad:
            if student_path != teacher_path:
                student_model, student_tok = _load_hf_causal_lm(student_path, device=device, dtype=dtype)
                teacher_model, teacher_tok = _load_hf_causal_lm(teacher_path, device=device, dtype=dtype)
                from research_rl.opd_rl_fusion import audit_teacher_student_alignment

                audit_teacher_student_alignment(
                    teacher_tok,
                    student_tok,
                    ["Question: What is 17 + 28? Answer: 45."],
                )
                report = verify_tt_opd_gradient_parity(
                    student_model=student_model,
                    teacher_model=teacher_model,
                    tokenizer=student_tok,
                    topk=args.topk,
                    mc_samples=args.mc_samples,
                    device=device,
                    seed=args.seed,
                )
            else:
                # Dual-regime audit: (1) same_model_temp_perturbation (explicitly marked optimistic upper bound)
                # AND (2) distinct_adapter_parity (trained disjoint domain LoRA teacher vs un-finetuned base student).
                runtime = QwenRuntime.load(str(student_path), device=str(device), dtype=dtype, top_blocks=4)
                temp_report = verify_tt_opd_gradient_parity(
                    student_model=runtime.model,
                    teacher_model=None,
                    tokenizer=runtime.tokenizer,
                    topk=args.topk,
                    mc_samples=args.mc_samples,
                    device=device,
                    seed=args.seed,
                )
                distinct_report = verify_distinct_adapter_gradient_parity(
                    runtime=runtime,
                    teacher_pretrain_steps=args.teacher_pretrain_steps,
                    topk=args.topk,
                    mc_samples=args.mc_samples,
                    seed=args.seed,
                )
                report = {
                    "protocol": "dual_regime_gradient_parity_audit",
                    "device": str(device),
                    "vocab_size": distinct_report["vocab_size"],
                    "topk": distinct_report["topk"],
                    "mc_samples": distinct_report["mc_samples"],
                    "note": (
                        "same_model_temp_perturbation is reported strictly as an optimistic upper bound "
                        "due to correlated tail ordering; distinct_adapter_parity evaluates a real trained "
                        "domain LoRA teacher against an un-finetuned base student with genuine within-tail divergence."
                    ),
                    "same_model_temp_perturbation": temp_report,
                    "distinct_adapter_parity": distinct_report,
                }
            report["teacher_snapshot"] = str(teacher_path)
            report["student_snapshot"] = str(student_path)
            report["dtype"] = str(dtype)
            report["model_lock"] = lock_info
            report["repo_isolation"] = verify_repo_isolation()
        elif args.run_fused_7arm:
            seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
            runtime = QwenRuntime.load(str(student_path), device=str(device), dtype=dtype, top_blocks=4)
            ext_teacher = None
            ext_tok = None
            if teacher_path != student_path:
                ext_teacher, ext_tok = _load_hf_causal_lm(teacher_path, device=torch.device("cpu"), dtype=dtype)
            cfg = FusedTrainerConfig(
                total_steps=args.total_steps,
                topk=args.topk,
                max_new_tokens=args.max_new_tokens,
            )
            report = run_fused_7arm_benchmark(
                runtime=runtime,
                seeds=seeds,
                config=cfg,
                external_teacher_model=ext_teacher,
                external_teacher_tokenizer=ext_tok,
                teacher_pretrain_steps=args.teacher_pretrain_steps,
                quick=args.quick,
            )
            report["teacher_snapshot"] = str(teacher_path)
            report["student_snapshot"] = str(student_path)
            report["model_lock"] = lock_info
            report["repo_isolation"] = verify_repo_isolation()
        else:
            teacher_model, teacher_tok = _load_hf_causal_lm(teacher_path, device=torch.device("cpu"), dtype=dtype)
            _, student_tok = (
                (None, teacher_tok)
                if student_path == teacher_path
                else _load_hf_causal_lm(student_path, device=torch.device("cpu"), dtype=dtype)
            )

            def _student_factory():
                m, _ = _load_hf_causal_lm(student_path, device=torch.device("cpu"), dtype=dtype)
                return m

            cfg3 = StagedLitmusConfig(
                kl_mode=args.kl_mode,
                topk=args.topk,
                steps=args.steps,
                refresh_rounds=args.refresh_rounds,
                batch_size=args.batch_size,
                lr=args.lr,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
                chain_rl=args.chain_rl,
                rl_steps=args.rl_steps,
                rl_draws=args.rl_draws,
                rl_lr=args.rl_lr,
                rl_kl_redline=args.rl_kl_redline,
            )
            report = run_three_arm_staged_litmus(
                teacher_model=teacher_model,
                student_factory=_student_factory,
                teacher_tokenizer=teacher_tok,
                student_tokenizer=student_tok,
                config=cfg3,
                device=device,
                logprob_dtype=torch.bfloat16 if dtype == torch.bfloat16 else torch.float16,
            )
            report["teacher_snapshot"] = str(teacher_path)
            report["student_snapshot"] = str(student_path)
            report["dtype"] = str(dtype)
            report["model_lock"] = lock_info
            report["repo_isolation"] = verify_repo_isolation()

    if args.out:
        dest = atomic_write_json(args.out, report, mode=0o644)
        print(f"Published atomic 0644 report to: {dest}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
