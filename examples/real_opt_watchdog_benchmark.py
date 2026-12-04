#!/usr/bin/env python3
"""离线运行真实 Qwen 优化器及零探针看门狗实验。"""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.real_opt_watchdog.guards import (  # noqa: E402
    MODEL_LOCK, OFFICIAL_OUTPUT, ProtocolError, accepted_history, file_lock, publish_file,
    publish_result, sha256, source_snapshot, validate_output, verify_history,
)


def parse_seeds(raw):
    try:
        seeds = tuple(int(part) for part in raw.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("使用逗号分隔整数种子") from error
    if len(set(seeds)) != len(seeds) or not all(0 <= value < 2**31 for value in seeds):
        raise argparse.ArgumentTypeError("种子须互异且在 [0, 2^31) 内")
    return seeds


def arguments(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--quick", action="store_true", help="使用真实离线 Qwen 的缩减协议")
    cli.add_argument("--seeds", type=parse_seeds)
    cli.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    cli.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="float32")
    cli.add_argument("--model", type=Path, help="本地 Qwen3.5-0.8B 快照目录")
    cli.add_argument("--coord-dir", type=Path, default=os.environ.get("THOR_REALOPT_COORD_DIR"),
                     help="含可信前序验收记录与历史清单的项目外目录")
    cli.add_argument("--evidence-dir", type=Path, help="独立运行的项目外种子证据目录")
    cli.add_argument("--out", type=Path, help="完整报告路径，默认完整正式运行使用项目内正式路径")
    args = cli.parse_args(argv)
    args.seeds = args.seeds or ((0,) if args.quick else (0, 1, 2))
    args.world = int(os.environ.get("WORLD_SIZE", "1"))
    args.rank = int(os.environ.get("RANK", "0"))
    args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= args.rank < args.world <= len(args.seeds):
        cli.error("每个 rank 须至少负责一个独立种子，且 rank 范围须合法")
    if args.world > 1 and (args.device not in ("auto", "cuda") or args.rank != args.local_rank
                           or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != args.world):
        cli.error("多 rank 入口要求单节点 CUDA 和互异 LOCAL_RANK")
    if args.coord_dir is None:
        cli.error("须提供 --coord-dir 或 THOR_REALOPT_COORD_DIR")
    args.formal = not args.quick and sorted(args.seeds) == [0, 1, 2]
    if args.world > 1 and args.evidence_dir is None:
        cli.error("多 rank 入口须通过 --evidence-dir 使用单次作业共享的独立证据目录")
    if args.world > 1 and not args.formal and args.out is None:
        cli.error("多 rank 开发入口须显式提供 --out")
    return args


def _commands(args, model, output):
    selected = ["--seeds", ",".join(map(str, args.seeds)), "--dtype", args.dtype,
                "--model", model, "--coord-dir", str(args.coord_dir.resolve())]
    if args.quick:
        selected.append("--quick")
    script = str(Path(__file__).resolve())
    executable = sys.executable
    # Neither command reuses an existing evidence archive or output.
    single = shlex.join([executable, "-B", script, "--device", args.device, *selected,
                         "--out", str(output.parent / f"replay-{output.name}") if not args.formal else
                         str(args.evidence_dir.resolve() / "replay-results.json")])
    if len(args.seeds) >= 2:
        portable = ["--seeds", ",".join(map(str, args.seeds)), "--dtype", args.dtype] + (["--quick"] if args.quick else [])
        multi = ("python -B -m torch.distributed.run --standalone --nproc-per-node=2 --no-python "
                 "python -B examples/real_opt_watchdog_benchmark.py --device cuda " + shlex.join(portable)
                 + ' --model "$THOR_QWEN_MODEL" --coord-dir "$THOR_REALOPT_COORD_DIR"'
                 + ' --evidence-dir "$THOR_REALOPT_EVIDENCE_DIR" --out "$THOR_REALOPT_RESULT"')
    else:
        multi = None
    return {"local_replay": single, "single_node_two_cuda_ranks": multi,
            "cuda_variables": "将模型、协调目录、全新的证据目录和全新结果路径设为对应环境变量。"}


def _hardware():
    processor = platform.processor()
    if sys.platform == "darwin":
        try:
            probe = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                   capture_output=True, check=True, text=True, timeout=3)
            processor = probe.stdout.strip() or processor
        except (OSError, subprocess.SubprocessError):
            pass
    return {"system": platform.platform(), "architecture": platform.machine(), "processor": processor}


def main(argv=None):
    start = perf_counter()
    args = arguments(argv)
    history, acceptance = accepted_history(args.coord_dir)
    records = {name: sha256(args.coord_dir / name) for name in ("predecessor-16.json", "blackbox-accepted.json")}
    sources = source_snapshot()
    if args.evidence_dir is None:
        args.evidence_dir = Path(tempfile.mkdtemp(prefix="real-opt-watchdog-", dir=args.coord_dir.resolve()))
    original = args.out or (ROOT / OFFICIAL_OUTPUT if args.formal else args.evidence_dir / "results.json")
    dest = validate_output(original, formal=args.formal, history=history)
    assigned = args.seeds[args.rank::args.world]
    seed_artifacts = {}
    for seed in assigned:
        prefix = args.evidence_dir / f"rank-{args.rank}-seed-{seed}"
        files = (prefix.with_suffix(".pt"), prefix.with_suffix(".json"))
        seed_artifacts[seed] = [(path, validate_output(path, formal=False, history=history)) for path in files]
        if dest in {resolved for _, resolved in seed_artifacts[seed]}:
            raise ProtocolError("种子证据与聚合结果路径必须分开")

    def verify():
        if verify_history(history) != history or source_snapshot() != sources:
            raise ProtocolError("运行期间历史结果或源码发生变化")
        if any(sha256(args.coord_dir / name) != digest for name, digest in records.items()):
            raise ProtocolError("运行期间可信协调记录发生变化")

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

    import torch
    import transformers
    from research_rl.real_opt_watchdog.runner import run_rank, summarize

    distribution = None
    if args.world > 1:
        if not torch.cuda.is_available() or args.world > torch.cuda.device_count():
            raise ProtocolError("多 rank 真实运行需要每个 LOCAL_RANK 对应本机独立 CUDA 设备")
        torch.cuda.set_device(args.local_rank)
        from torch import distributed as distribution
        distribution.init_process_group("gloo", timeout=timedelta(hours=12))

    def log(note):
        print(f"rank={args.rank} {note}", flush=True)

    def persist(row, snapshots):
        (binary, resolved_binary), (record, resolved_record) = seed_artifacts[row["seed"]]
        publish_file(binary, resolved_binary, lambda stream: torch.save(snapshots, stream),
                     formal=False, history=history, verify=verify)
        archive = {"path": str(resolved_binary), "sha256": sha256(resolved_binary),
                   "bytes": resolved_binary.stat().st_size,
                   "seed_record": str(resolved_record)}
        publish_result(record, resolved_record, {"seed": row["seed"], "mode": "quick" if args.quick else "full",
                       "snapshot_archive": archive, "source_sha256": sources, "predecessor_17_sha256": history,
                       "row": row}, formal=False, history=history, verify=verify)
        log(f"种子证据 {resolved_record}")
        return archive

    try:
        with ExitStack() as stack:
            lock = None
            if args.rank == 0:
                lock = stack.enter_context(file_lock(MODEL_LOCK))
                log("已持有共同真实模型锁")
                if accepted_history(args.coord_dir) != (history, acceptance):
                    raise ProtocolError("持锁后可信验收记录发生变化")
                verify()
            if distribution is not None:
                seal = [{"sources": sources, "history": history} if args.rank == 0 else None]
                distribution.broadcast_object_list(seal, src=0)
                if seal[0] != {"sources": sources, "history": history}:
                    raise ProtocolError("各 rank 看到的源码或受保护结果不同")
            payload = run_rank(seeds=assigned, quick=args.quick, device="cuda" if distribution else args.device,
                               model_path=args.model, local_rank=args.local_rank if distribution else None,
                               dtype=args.dtype, persist=persist, log=log)
            if distribution is not None:
                payloads = [None] * args.world if args.rank == 0 else None
                distribution.gather_object(payload, payloads, dst=0)
            else:
                payloads = [payload]
            if args.rank == 0:
                for rank, value in enumerate(payloads):
                    if value["seeds"] != list(args.seeds[rank::args.world]):
                        raise ProtocolError("种子分配与 rank 声明不一致")
                    if distribution and value["model"]["local_rank"] != rank:
                        raise ProtocolError("真实 CUDA 设备分配与 rank 不一致")
                report = summarize(payloads, args.seeds, args.quick)
                now = perf_counter() - start
                report.update(schema_version=1, experiment="real_qwen_optimizer_and_zero_probe_watchdog",
                              meta={"mode": "quick" if args.quick else "formal" if args.formal else "full_protocol_subset",
                                    "seeds": list(args.seeds), "source_sha256": sources,
                                    "predecessor_17_sha256": history, "protected_results_total": len(history),
                                    "predecessor_acceptance": acceptance, "coordination_record_sha256": records,
                                    "argv": [sys.executable, "-B", *sys.argv], "hardware": _hardware(),
                                    "python": sys.version, "torch": str(torch.__version__),
                                    "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
                                    "transformers": transformers.__version__, "device_requested": args.device,
                                    "devices_observed": [value["model"]["device"] for value in payloads],
                                    "dtype_requested": args.dtype,
                                    "dtypes_observed": [value["model"]["dtype"] for value in payloads],
                                    "wall_seconds_through_gather": now, "real_model_lock": lock,
                                    "rank_wall_seconds": [value["runtime_wall_seconds"] for value in payloads],
                                    "reproduction_commands": _commands(args, payloads[0]["model"]["snapshot"], dest)})
                for row in report["by_seed"]:
                    archive = row["snapshot_archive"]
                    if sha256(archive["path"]) != archive["sha256"]:
                        raise ProtocolError("种子快照归档在发布前发生变化")
                report["gates"].update(predecessor_and_sources_rechecked_at_atomic_commit=True,
                                       rank_seed_assignment_verified=True, seed_snapshot_archives_verified=True)
                publish_result(original, dest, report, formal=args.formal, history=history, verify=verify)
                verify()
                log(f"结果 {dest} sha256={sha256(dest)}")
            if distribution is not None:
                distribution.barrier()
    finally:
        if distribution is not None:
            distribution.destroy_process_group()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ProtocolError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2) from error
