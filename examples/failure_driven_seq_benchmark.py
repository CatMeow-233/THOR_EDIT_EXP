#!/usr/bin/env python3
"""Run the independent CPU benchmark with provenance and protected publication."""

import time

BOOT_WALL = time.time()
BOOT_MONOTONIC = time.perf_counter()

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.failure_driven_seq.guards import (
    OFFICIAL, GuardError, atomic_publish, formal_lock, history_snapshot, sha256_file, validate_output,
)


THREAD_ENV = {key: "1" for key in (
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "ACCELERATE_NUM_THREADS",
)}


def utc(timestamp=None):
    when = datetime.now(timezone.utc) if timestamp is None else datetime.fromtimestamp(timestamp, timezone.utc)
    return when.isoformat(timespec="microseconds")


def log(event, **fields):
    print(json.dumps({"event": event, "time_utc": utc(), "pid": os.getpid(), **fields},
                     ensure_ascii=False, allow_nan=False), flush=True)


def provenance(torch):
    package = ROOT / "research_rl/failure_driven_seq"
    sources = [Path(__file__).resolve(), ROOT / "research_rl/__init__.py",
               ROOT / "tests/research_rl/test_failure_driven_seq.py", *sorted(package.glob("*.py"))]
    dependencies = [ROOT / "pyproject.toml", ROOT / "requirements.txt", Path(sys.executable).resolve(),
                    Path(torch.__file__).resolve(), Path(torch._C.__file__).resolve()]
    library_dir = Path(torch.__file__).parent / "lib"
    dependencies.extend(path for path in sorted(library_dir.glob("libtorch_cpu.*")) if path.is_file())
    return ({str(path.relative_to(ROOT)): sha256_file(path) for path in sources},
            {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): sha256_file(path)
             for path in dependencies})


def cpu_name():
    if sys.platform == "darwin":
        return subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor() or platform.machine()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="one-seed end-to-end smoke configuration")
    parser.add_argument("--seeds", type=lambda value: tuple(int(field) for field in value.split(",")))
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    seeds = args.seeds or ((0,) if args.quick else (0, 1, 2))
    if (len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds)
            or (not args.quick and seeds != (0, 1, 2)) or (args.quick and len(seeds) != 1)):
        parser.error("正式模式必须用种子 0,1,2，轻量模式使用一个非负种子")
    destination = args.out if args.out is not None or args.quick else ROOT / OFFICIAL

    try:
        preflight = history_snapshot("启动前")
        resolved = validate_output(destination, formal=not args.quick) if destination is not None else None
        os.environ.update(THREAD_ENV)
        log("process_start", process_start_utc=utc(BOOT_WALL), quick=args.quick, seeds=seeds,
            output=str(resolved) if resolved else None)
        with (nullcontext({"wait_seconds": 0.0, "quick_unlocked": True}) if args.quick else formal_lock()) as lock:
            locked_at = time.perf_counter()
            log("execution_start", lock=lock)
            if destination is not None and validate_output(destination, formal=not args.quick) != resolved:
                raise GuardError("等待运行期间输出路径发生变化")

            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            from research_rl.failure_driven_seq.runner import FORMAL, QUICK, run

            sources, dependencies = provenance(torch)
            result = run(seeds, QUICK if args.quick else FORMAL, log=log)
            postflight = history_snapshot("执行后")
            if any(sha256_file(ROOT / relative) != digest for relative, digest in sources.items()):
                raise GuardError("执行期间源码指纹变化")
            ended = time.perf_counter()
            run_seconds = ended - BOOT_MONOTONIC
            result["meta"] = {
                "schema_version": 1, "mode": "quick" if args.quick else "formal", "device": args.device,
                "cpu": cpu_name(), "machine": platform.machine(), "python": sys.version,
                "python_executable": sys.executable, "torch": torch.__version__, "cwd": os.getcwd(),
                "thread_environment": THREAD_ENV, "torch_num_threads": torch.get_num_threads(),
                "torch_num_interop_threads": torch.get_num_interop_threads(), "pid": os.getpid(), "ppid": os.getppid(),
                "source_sha256": sources, "dependency_sha256": dependencies,
                "history_preflight_sha256": preflight, "history_postflight_sha256": postflight,
                "history_order": list(preflight),
                "reproduction_command": shlex.join([sys.executable, "-B", *sys.argv]),
                "cold_start_process_started_utc": utc(BOOT_WALL), "report_ready_utc": utc(),
                "python_entry_to_report_seconds": run_seconds,
                "python_entry_to_report_excluding_lock_wait_seconds": run_seconds - lock["wait_seconds"],
                "execution_wall_seconds": ended - locked_at, "formal_lock": lock,
                "full_process_wall_clock_source": "复现命令前加 /usr/bin/time -p，读取进程日志 real 行。",
            }
            result["gates"]["thirteen_history_sha256_unchanged"] = preflight == postflight and len(preflight) == 13
            if not args.quick:
                result["gates"]["cold_start_to_report_within_60s"] = run_seconds - lock["wait_seconds"] <= 60.0
            if destination is not None:
                atomic_publish(destination, resolved, result, formal=not args.quick)
            log("result_ready", output=str(resolved) if resolved else None, gates=result["gates"],
                conclusions=result["conclusions"], python_entry_wall_seconds=time.perf_counter() - BOOT_MONOTONIC)
        log("process_finish", python_entry_wall_seconds=time.perf_counter() - BOOT_MONOTONIC)
    except (GuardError, OSError, ValueError, RuntimeError) as error:
        log("process_failed", failure=str(error), error_type=type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
