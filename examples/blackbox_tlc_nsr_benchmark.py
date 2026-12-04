#!/usr/bin/env python3
"""Run and atomically publish the offline Qwen black-box TLC benchmark."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
from importlib import metadata
import os
from pathlib import Path
import platform
import shlex
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.blackbox_tlc_nsr.guards import (  # noqa: E402
    MODEL_LOCK, OFFICIAL_OUTPUT, PREVIOUS_FORMAL_LOCK, ProtocolError, file_lock,
    protected_snapshot, publish_result, sha256, source_snapshot, validate_output,
)


def _parse_seeds(text):
    try:
        seeds = tuple(int(value) for value in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("种子须为逗号分隔的整数") from error
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(seed < 0 or seed >= 2**31 for seed in seeds)):
        raise argparse.ArgumentTypeError("种子须互异且在 [0, 2^31) 内")
    return seeds


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="真实 Qwen 缩减协议")
    parser.add_argument("--seeds", type=_parse_seeds, default=(0, 1, 2))
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parser.add_argument("--model", type=Path, help="离线 Qwen3.5-0.8B 快照目录")
    parser.add_argument("--out", type=Path, help="严格 JSON 原子发布路径")
    parser.add_argument("--evidence-dir", type=Path, help="项目外持久目录，单独保存已完成种子的原始记录")
    args = parser.parse_args(argv)
    args.world = int(os.environ.get("WORLD_SIZE", "1"))
    args.rank = int(os.environ.get("RANK", "0"))
    args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= args.rank < args.world <= len(args.seeds):
        parser.error("每个 rank 至少负责一个独立种子，并须提供合法的 rank")
    if args.world > 1 and (
        args.device not in ("auto", "cuda") or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != args.world
        or args.rank != args.local_rank
    ):
        parser.error("并行入口需要单节点 CUDA 和互异 LOCAL_RANK")
    args.formal = not args.quick and tuple(sorted(args.seeds)) == (0, 1, 2)
    if args.out is None:
        if args.formal:
            args.out = ROOT / OFFICIAL_OUTPUT
        elif args.world > 1:
            parser.error("并行开发运行须显式指定 --out")
        else:
            args.out = Path(tempfile.mkdtemp(prefix="thor-blackbox-tlc-nsr-")) / "results.json"
    return args


def _reproduction(args, model_snapshot):
    python = sys.executable
    script = str(Path(__file__).resolve())
    options = ["--seeds", ",".join(str(seed) for seed in args.seeds),
               "--model", str(model_snapshot), "--out", str(args.out.absolute())]
    if args.quick:
        options += ["--quick"]
    if args.dtype != "auto":
        options += ["--dtype", args.dtype]
    single = shlex.join([python, "-B", script, "--device", args.device, *options])
    multi = shlex.join([
        python, "-B", "-m", "torch.distributed.run", "--nnodes=1", "--nproc-per-node=2",
        "--master-addr=127.0.0.1", "--master-port=29589",
        "--no-python", python, "-B", script, "--device", "cuda", *options,
    ])
    return {"single_process": single, "single_node_two_cuda_ranks": multi,
            "dual_rank_note": "两卡各用一个 LOCAL_RANK。0,1,2 分为 rank 0 的 0,2 和 rank 1 的 1。两个 rank 共享同次作业锁，由 rank 0 发布。29589 如已用可换成本机其他空闲端口。"}


def _make_report(args, payloads, history, sources, lock_details, elapsed):
    from dataclasses import asdict
    from research_rl.blackbox_tlc_nsr.real_tasks import build_tasks, describe_tasks
    from research_rl.blackbox_tlc_nsr.runner import Protocol, aggregate_ranks, summarize_runs

    protocol = Protocol.for_mode(args.quick)
    tasks = build_tasks(quick=args.quick)
    rows, budgets = aggregate_ranks(payloads, args.seeds)
    stage1, stage2, gates, conclusions, unverified = summarize_runs(rows, protocol)
    identities = {(row["model"]["text_parameter_sha256"], row["model"]["dtype"],
                   str(row["model"]["files"])) for row in rows}
    if len(identities) != 1 or any(row["model"]["local_files_only"] is not True for row in rows):
        raise ProtocolError("各种子没有使用同一经过校验的离线权重及精度")
    expected_ranks = {str(rank) for rank in range(args.world)}
    if args.world > 1 and {str(row["model"]["local_rank"]) for row in rows} != expected_ranks:
        raise ProtocolError("实际 CUDA rank 设备分配不一致")
    gates.update({"identical_verified_offline_model": True, "all_ranks_deep_freeze_check": True,
                  "protected_file_digests_at_start": True, "source_and_history_rechecked_at_publication": True,
                  "rank_seed_allocation_and_global_root_counters": True})
    data = describe_tasks(tasks)
    data["records"] = {key: [asdict(case) for case in cases] for key, cases in tasks.items()}
    return {
        "schema_version": 1, "experiment": "real_qwen_blackbox_tlc_nsr",
        "meta": {
            "scope": "本机真实离线 Qwen3.5-0.8B 双阶段连续实验",
            "mode": "quick" if args.quick else "formal" if args.formal else "full_protocol_subset",
            "source_sha256": sources, "historical_results_sha256": history,
            "historical_results_independently_sealed": 13, "protected_results_total": len(history),
            "runtime": {"python": sys.version, "executable": sys.executable,
                        "platform": platform.platform(), "torch": metadata.version("torch"),
                        "transformers": metadata.version("transformers")},
            "device_requested": args.device, "devices_observed": sorted({row["model"]["device"] for row in rows}),
            "dtype_requested": args.dtype,
            "dtype_observed": sorted({row["model"]["dtype"] for row in rows}),
            "seeds": list(args.seeds), "cuda_ranks": args.world if args.world > 1 else None,
            "rank_work_wall_seconds": [payload["wall_seconds"] for payload in payloads],
            "cli_wall_seconds_through_rank_gather": elapsed, "locks": lock_details,
            "reproduction_commands": _reproduction(args, rows[0]["model"]["snapshot"]),
        },
        "protocol": {
            **asdict(protocol),
            "pass_at_k": "第 0 槽为 pass@1，四条中有任一完整严格配对正确为 pass@4。EOS 和截断分开列出。",
            "confidence": "原始模型分布的逐 token logprob 平均后取指数，包含生成的 EOS。行为分布按温度重标定。",
            "retention": "对每片段排除首个 token，所有剩余 token 的负 logprob 总和除以 token 总数。LM 保留率为 exp(NLL_base - NLL_arm)，超过 1 表示旧域 NLL 改善。常识为严格选项命中，分母另列。",
            "split": "训练和开发与同任务族留出按实际文字／代码规范化去重。组合只用于最终评测。历史语料和基准原始模型预训练可能重叠。",
            "failure_threshold": "正式前固定。相对该阶段起点，A/B 宏平均 pass@1 降至少 0.25 或旧域 LM 相对保留率低于 0.80。",
        },
        "data": data, "gates": gates,
        "stage1": stage1, "stage2": stage2, "by_seed": rows,
        "forward_budget_global": budgets, "conclusions": conclusions, "unverified_items": unverified,
    }


def main(argv=None):
    started = perf_counter()
    args = _arguments(argv)
    args.original = args.out
    args.destination = validate_output(args.out, formal=args.formal)
    history = protected_snapshot()
    sources = source_snapshot()
    if args.evidence_dir:
        completed = args.evidence_dir.absolute() / f"rank-{args.rank}-seed-{args.seeds[args.rank]}.json"
        if validate_output(completed, formal=False) == args.destination:
            raise ProtocolError("种子证据和最终结果须使用不同文件")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from research_rl.blackbox_tlc_nsr.runner import run_rank, split_seeds

    distribution = None
    if args.world > 1:
        if not torch.cuda.is_available() or args.world > torch.cuda.device_count():
            raise ProtocolError("CUDA 并行要求每个本机 rank 都有独立可用的 GPU")
        torch.cuda.set_device(args.local_rank)
        from torch import distributed as distribution
        distribution.init_process_group("gloo", timeout=timedelta(hours=12))
    try:
        with ExitStack() as stack:
            lock_details = {}
            if args.rank == 0:
                if not args.quick:
                    lock_details["previous_runs_formal"] = stack.enter_context(file_lock(PREVIOUS_FORMAL_LOCK))
                lock_details["qwen_residency_job"] = stack.enter_context(file_lock(MODEL_LOCK))
                if protected_snapshot() != history or source_snapshot() != sources:
                    raise ProtocolError("持锁前历史或源码发生变化")
            if distribution:
                announcement = [{"history": history, "sources": sources} if args.rank == 0 else None]
                distribution.broadcast_object_list(announcement, src=0)
                if announcement[0] != {"history": history, "sources": sources}:
                    raise ProtocolError("不同 CUDA rank 读取了不同的源代码或历史文件")
            def persist_seed(row):
                path = args.evidence_dir.absolute() / f"rank-{args.rank}-seed-{row['seed']}.json"
                resolved = validate_output(path, formal=False)
                if resolved == args.destination:
                    raise ProtocolError("种子证据和最终结果须使用不同文件")
                publish_result(path, resolved, {
                    "state": "complete_seed_only", "rank": args.rank, "seeds_planned": list(args.seeds),
                    "quick": args.quick, "source_sha256": sources, "historical_results_sha256": history,
                    "by_seed": row,
                }, formal=False, history_before=history, sources_before=sources)
                print(f"seed_checkpoint={resolved}", flush=True)

            payload = run_rank(
                seeds=split_seeds(args.seeds, args.rank, args.world), quick=args.quick,
                device="cuda" if distribution else args.device, model_path=args.model,
                local_rank=args.local_rank if distribution else None,
                dtype=args.dtype, persist_seed=persist_seed if args.evidence_dir else None,
            )
            if distribution:
                payloads = [None] * args.world if args.rank == 0 else None
                distribution.gather_object(payload, payloads, dst=0)
            else:
                payloads = [payload]
            if args.rank == 0:
                report = _make_report(args, payloads, history, sources, lock_details,
                                      perf_counter() - started)
                publish_result(args.original, args.destination, report, formal=args.formal,
                               history_before=history, sources_before=sources)
                if protected_snapshot() != history:
                    raise ProtocolError("发布后受保护的历史结果发生变化")
                print(f"{args.destination} sha256={sha256(args.destination)}", flush=True)
            if distribution:
                distribution.barrier()
    finally:
        if distribution:
            distribution.destroy_process_group()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ProtocolError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2) from error

