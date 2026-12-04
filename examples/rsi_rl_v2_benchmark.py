#!/usr/bin/env python3
"""Unified CLI for Anti-Hacking V2 5-arm RSI-RL benchmark on real offline Qwen3.5-0.8B.

Supports:
  - Local Apple Silicon MPS FP32 (`--device mps --dtype float32 --seeds 0,1,2`)
  - Single-node dual-GPU CUDA via `torchrun --standalone --nproc-per-node=2`
  - Quick calibration mode (`--quick`)
  - Strict integrity verification over ALL 20 sealed runs (incl. V1), 77 locked sources, 4 corpus docs
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.rsi_rl_loop_v2.guards import (  # noqa: E402
    MODEL_LOCK,
    OFFICIAL_OUTPUT_V2,
    ProtocolError,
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
    cli.add_argument("--quick", action="store_true", help="Reduced real-Qwen protocol for fast verification")
    cli.add_argument("--seeds", type=parse_seeds, default=None, help="Comma-separated seeds (default: 0 for --quick, 0,1,2 for formal)")
    cli.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    cli.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="float32")
    cli.add_argument("--model", type=Path, default=None, help="Optional local Qwen3.5-0.8B snapshot directory")
    cli.add_argument("--min-gold-prob-gain", type=float, default=None, help="Override substantive delta_gold_prob threshold")
    cli.add_argument("--entropy-coef", type=float, default=None, help="Override MetaRLTrainerV2 entropy_coef")
    cli.add_argument("--out", type=Path, default=None, help="Output JSON path (defaults to runs/rsi_rl_loop_v2/results.json for formal)")
    args = cli.parse_args(argv)

    args.seeds = args.seeds or ((0,) if args.quick else (0, 1, 2))
    args.world = int(os.environ.get("WORLD_SIZE", "1"))
    args.rank = int(os.environ.get("RANK", "0"))
    args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if not (0 <= args.rank < args.world <= len(args.seeds)):
        cli.error("Each torchrun rank must own at least one distinct seed (WORLD_SIZE <= len(seeds))")
    if args.world > 1 and (
        args.device not in ("auto", "cuda")
        or args.rank != args.local_rank
        or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != args.world
    ):
        cli.error("Multi-rank mode requires single-node CUDA with distinct LOCAL_RANK per process")

    args.formal = (not args.quick) and (sorted(args.seeds) == [0, 1, 2])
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


def _repro_commands(args) -> dict[str, str]:
    seed_arg = ",".join(map(str, args.seeds))
    quick_flag = " --quick" if args.quick else ""
    mps_cmd = (
        f"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false "
        f"/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -B "
        f"examples/rsi_rl_v2_benchmark.py --device mps --dtype float32 "
        f"--seeds {seed_arg}{quick_flag} --out /tmp/rsi_rl_v2_replay.json"
    )
    return {"local_mps_fp32": mps_cmd}


def main(argv=None) -> int:
    started = perf_counter()
    args = parse_args(argv)
    baseline = capture_integrity_baseline_v2()

    if args.out is not None:
        original_out = args.out
    elif args.formal:
        original_out = ROOT / OFFICIAL_OUTPUT_V2
    else:
        tmp_dir = Path(tempfile.gettempdir())
        original_out = tmp_dir / f"rsi_rl_v2_{'quick' if args.quick else 'dev'}_seeds_{'_'.join(map(str, args.seeds))}.json"

    destination = validate_output_v2(original_out, formal=args.formal, allow_ai_judge=False)
    assigned_seeds = args.seeds[args.rank::args.world]

    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )

    from dataclasses import replace
    import torch
    import transformers
    from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
    from research_rl.rsi_rl_loop.tasks import audit_task_partitions, build_rsi_tasks
    from research_rl.rsi_rl_loop_v2.runner import RSILoopV2Config, run_seed_v2, summarize_seeds_v2

    dist = None
    if args.world > 1:
        if not torch.cuda.is_available() or args.world > torch.cuda.device_count():
            raise ProtocolError("Multi-rank run requires one local CUDA GPU per rank")
        torch.cuda.set_device(args.local_rank)
        import torch.distributed as dist_mod
        dist = dist_mod
        dist.init_process_group("gloo", timeout=timedelta(hours=12))

    def log(msg: str) -> None:
        print(f"[v2 rank={args.rank}/{args.world}] {msg}", flush=True)

    config = RSILoopV2Config.for_mode(quick=args.quick)
    if args.min_gold_prob_gain is not None:
        config = replace(config, min_gold_prob_gain=float(args.min_gold_prob_gain))
    if args.entropy_coef is not None:
        config = replace(config, entropy_coef=float(args.entropy_coef))

    tasks = build_rsi_tasks(quick=args.quick)
    tasks_manifest = audit_task_partitions(tasks)

    try:
        lock_ctx = file_lock(MODEL_LOCK) if args.world == 1 else None
        if lock_ctx is not None:
            lock_ctx.__enter__()
        try:
            log(f"Loading offline Qwen/Qwen3.5-0.8B on device={args.device} dtype={args.dtype} for seeds={assigned_seeds}")
            runtime = QwenRuntime.load(
                model_path=args.model,
                device=args.device,
                local_rank=args.local_rank if args.world > 1 else None,
                dtype=args.dtype,
                top_blocks=config.top_blocks,
            )
            local_rows = []
            for seed in assigned_seeds:
                row = run_seed_v2(runtime, tasks, seed=seed, config=config, log=log)
                local_rows.append(row)
            model_identity = dict(runtime.identity)
            pristine_check = runtime.assert_pristine(deep=False)
        finally:
            if lock_ctx is not None:
                lock_ctx.__exit__(None, None, None)

        if dist is not None:
            gathered = [None for _ in range(args.world)]
            dist.all_gather_object(gathered, local_rows)
            all_rows = [row for chunk in gathered for row in chunk]
        else:
            all_rows = local_rows

        if args.rank == 0:
            summary = summarize_seeds_v2(all_rows, config=config, tasks_manifest=tasks_manifest)
            integrity_checks = assert_integrity_unchanged_v2(baseline)
            result = {
                "schema_version": "rsi_rl_loop_v2.v1",
                "experiment": "anti_hacking_rsi_rl_v2_qwen35_08b",
                "meta": {
                    "mode": "formal" if args.formal else ("quick" if args.quick else "dev"),
                    "seeds": list(args.seeds),
                    "world_size": args.world,
                    "wall_seconds_total": perf_counter() - started,
                    "hardware": _hardware_info(),
                    "torch_version": torch.__version__,
                    "transformers_version": transformers.__version__,
                    "model_identity": model_identity,
                    "pristine_restore_check": pristine_check,
                    "repro_commands": _repro_commands(args),
                    "integrity_verified": integrity_checks,
                    "integrity_counts": {k: len(v) for k, v in baseline.items()},
                    "sealed_20_runs_sha256": baseline["sealed_20_runs"],
                    "fixed_4_corpus_docs_sha256": baseline["fixed_4_corpus_docs"],
                },
                **summary,
            }
            published = publish_result_v2(
                original_out,
                destination,
                result,
                formal=args.formal,
                baseline=baseline,
                allow_ai_judge=False,
            )
            log(f"Published complete V2 RSI-RL report to {published} in {perf_counter() - started:.2f}s")
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
