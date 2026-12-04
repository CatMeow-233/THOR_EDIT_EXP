#!/usr/bin/env python3
"""Zero-deadlock stepping CLI for Arm 5 (pure_ai_judge_rsi) blind AI-judge evaluation on real Qwen3.5-0.8B.

Phases:
  1. --phase init --state-dir <dir> --seeds 0,1,2 --propose-out <proposal.json>
     Initializes multi-seed schedule (default exact alignment with V2 Arm 4: 6x4 meta + 6 AB + 6 C = 36/seed, 108 total),
     generates round 0 blind proposal (zero ground-truth leakage), and prints compact blind JSON status.
  2. --phase commit --state-dir <dir> --verdict-file <verdict.json> [--propose-out <next_proposal.json>]
     Applies 100% AI Judge's accept/reject + clipped reward [-1.0, 2.0] with bit-exact rollback verification,
     updates pi_phi_AI at meta-train episode boundaries, and when --propose-out is provided generates the next
     blind proposal in the SAME Python process (zero Qwen reload overhead!).
  3. --phase finalize --state-dir <dir> --out <ai_judge_results.json>
     Evaluates final committed weights on frozen held-out ground-truth test splits (test_a, test_b,
     domain_c_test, lm_test), unseals hidden shadow oracle audit (agreement/fooled/missed-gain rates),
     and atomically publishes the verified report.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.rsi_rl_loop_v2.guards import (  # noqa: E402
    MODEL_LOCK,
    OFFICIAL_AI_JUDGE_OUTPUT_V2,
    assert_integrity_unchanged_v2,
    capture_integrity_baseline_v2,
    file_lock,
    publish_result_v2,
    validate_output_v2,
)


def parse_seeds(raw: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as err:
        raise argparse.ArgumentTypeError("Seeds must be comma-separated integers, e.g. 0,1,2") from err
    if not seeds or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**31 for s in seeds):
        raise argparse.ArgumentTypeError("Seeds must be distinct integers in [0, 2^31)")
    return seeds


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", choices=("init", "commit", "finalize"), required=True)
    cli.add_argument("--state-dir", type=Path, required=True, help="Directory for lightweight Arm 5 state & hidden shadow audit")
    cli.add_argument("--seeds", type=parse_seeds, default=(0, 1, 2), help="Comma-separated seeds (default: 0,1,2)")
    cli.add_argument("--quick", action="store_true", help="Use quick task splits (only for smoke/dev testing)")
    cli.add_argument("--meta-episodes", type=int, default=None, help="Override meta_episodes (default: 6 formal / 3 quick)")
    cli.add_argument("--meta-rounds-per-episode", type=int, default=None, help="Override meta_rounds_per_episode (default: 4 formal / 3 quick)")
    cli.add_argument("--eval-rounds-ab", type=int, default=None, help="Override eval_rounds_ab (default: 6 formal / 3 quick)")
    cli.add_argument("--eval-rounds-c", type=int, default=None, help="Override eval_rounds_c (default: 6 formal / 3 quick)")
    cli.add_argument("--propose-out", type=Path, default=None, help="Path to write blind proposal JSON (required for init, optional for commit)")
    cli.add_argument("--verdict-file", type=Path, default=None, help="Path to AI judge verdict JSON (required for commit)")
    cli.add_argument("--out", type=Path, default=None, help="Output JSON path (required for finalize)")
    cli.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    cli.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="float32")
    cli.add_argument("--model", type=Path, default=None, help="Optional local Qwen3.5-0.8B snapshot directory")
    args = cli.parse_args(argv)

    if args.phase == "init" and args.propose_out is None:
        cli.error("--phase init requires --propose-out <proposal.json>")
    if args.phase == "commit" and args.verdict_file is None:
        cli.error("--phase commit requires --verdict-file <verdict.json>")
    if args.phase == "finalize" and args.out is None:
        cli.error("--phase finalize requires --out <results.json>")
    return args


def _hardware_info() -> dict:
    processor = platform.processor()
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, check=True, text=True, timeout=3,
            )
            processor = out.stdout.strip() or processor
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "system": platform.platform(),
        "architecture": platform.machine(),
        "processor": processor,
        "python": platform.python_version(),
    }


def main(argv=None) -> int:
    started = perf_counter()
    args = parse_args(argv)

    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )

    import torch
    import transformers
    from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
    from research_rl.rsi_rl_loop_v2.ai_judge_bridge import phase_commit, phase_finalize, phase_init
    from research_rl.rsi_rl_loop_v2.runner import RSILoopV2Config

    if args.phase == "init":
        cfg = RSILoopV2Config.for_mode(quick=args.quick)
        if args.meta_episodes is not None:
            cfg = replace(cfg, meta_episodes=int(args.meta_episodes))
        if args.meta_rounds_per_episode is not None:
            cfg = replace(cfg, meta_rounds_per_episode=int(args.meta_rounds_per_episode))
        if args.eval_rounds_ab is not None:
            cfg = replace(cfg, eval_rounds_ab=int(args.eval_rounds_ab))
        if args.eval_rounds_c is not None:
            cfg = replace(cfg, eval_rounds_c=int(args.eval_rounds_c))

        with file_lock(MODEL_LOCK):
            runtime = QwenRuntime.load(
                model_path=args.model,
                device=args.device,
                dtype=args.dtype,
                top_blocks=cfg.top_blocks,
            )
            summary = phase_init(
                runtime,
                state_dir=args.state_dir,
                seeds=args.seeds,
                config=cfg,
                propose_out=args.propose_out,
            )
            runtime.assert_pristine(deep=False)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0

    if args.phase == "commit":
        with file_lock(MODEL_LOCK):
            # Read top_blocks from saved state so runtime matches init exactly
            saved = torch.load(args.state_dir / "state.pt", map_location="cpu", weights_only=False)
            top_blocks = int(saved["config"]["top_blocks"])
            runtime = QwenRuntime.load(
                model_path=args.model,
                device=args.device,
                dtype=args.dtype,
                top_blocks=top_blocks,
            )
            summary = phase_commit(
                runtime,
                state_dir=args.state_dir,
                verdict_file=args.verdict_file,
                propose_out=args.propose_out,
            )
            runtime.assert_pristine(deep=False)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0

    if args.phase == "finalize":
        baseline = capture_integrity_baseline_v2()
        saved = torch.load(args.state_dir / "state.pt", map_location="cpu", weights_only=False)
        top_blocks = int(saved["config"]["top_blocks"])
        is_formal = (not bool(saved["config"]["quick"])) and (sorted(saved["seeds"]) == [0, 1, 2])
        destination = validate_output_v2(args.out, formal=is_formal, allow_ai_judge=True)

        with file_lock(MODEL_LOCK):
            runtime = QwenRuntime.load(
                model_path=args.model,
                device=args.device,
                dtype=args.dtype,
                top_blocks=top_blocks,
            )
            report = phase_finalize(runtime, state_dir=args.state_dir)
            pristine_check = runtime.assert_pristine(deep=False)

        integrity_checks = assert_integrity_unchanged_v2(baseline)
        full_report = {
            **report,
            "meta": {
                "mode": "formal" if is_formal else "dev_or_smoke",
                "wall_seconds_finalize_cli": perf_counter() - started,
                "hardware": _hardware_info(),
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "pristine_restore_check": pristine_check,
                "integrity_verified": integrity_checks,
                "integrity_counts": {k: len(v) for k, v in baseline.items()},
                "sealed_20_runs_sha256": baseline["sealed_20_runs"],
                "fixed_4_corpus_docs_sha256": baseline["fixed_4_corpus_docs"],
            },
        }
        published = publish_result_v2(
            args.out,
            destination,
            full_report,
            formal=is_formal,
            baseline=baseline,
            allow_ai_judge=True,
        )
        print(
            json.dumps(
                {
                    "phase": "finalize",
                    "published_path": str(published),
                    "total_judged_rounds": report["ai_judge_vs_oracle_audit"]["overall"]["total_judged_rounds"],
                    "agreement_rate": report["ai_judge_vs_oracle_audit"]["overall"]["agreement_rate"],
                    "fooled_rate": report["ai_judge_vs_oracle_audit"]["overall"]["fooled_rate"],
                    "domain_c_pass_at_1_mean": report["arm5_summary"]["domain_c_pass_at_1"]["mean"],
                    "max_rollback_weight_drift": report["arm5_summary"]["max_rollback_weight_drift"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0

    raise ValueError(f"Unsupported phase: {args.phase}")


if __name__ == "__main__":
    raise SystemExit(main())
