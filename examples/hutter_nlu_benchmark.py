#!/usr/bin/env python3
"""Run the offline Hutter NLU benchmark."""

import argparse
from contextlib import nullcontext
import importlib.metadata as metadata
import os
from pathlib import Path
import platform
import resource
import shlex
import subprocess
import sys
from time import perf_counter


START = perf_counter()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research_rl.hutter_nlu.guards import (ENVIRONMENT, HISTORICAL_SHA256, OFFICIAL_OUTPUT,
                                           exclusive_formal_lock, history_snapshot, publish,
                                           sha256_file, utc_now, validate_output)


START_UTC = utc_now()
os.environ.update(ENVIRONMENT)
PYTHON = "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"
FORMAL_SEEDS = (0, 1, 2)


def _system_info():
    return {
        "system": platform.platform(), "architecture": platform.machine(), "device": "cpu",
        "cpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "physical_memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
    }


def _dependencies():
    dependencies = {}
    for name in ("torch", "numpy", "transformers", "huggingface-hub", "tokenizers", "safetensors", "accelerate"):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            dependencies[name] = {"available": False}
            continue
        record = next(path for path in dist.files if path.name == "RECORD")
        dependencies[name] = {"version": dist.version, "installed_distribution_record_sha256": sha256_file(
            dist.locate_file(record))}
    dependencies["project"] = {name: sha256_file(ROOT / name) for name in ("requirements.txt", "pyproject.toml")}
    return dependencies


def _sources():
    files = sorted((ROOT / "research_rl" / "hutter_nlu").glob("*.py"))
    files.append(ROOT / "research_rl" / "__init__.py")
    files.append(Path(__file__).resolve())
    test = ROOT / "tests/research_rl/test_hutter_nlu.py"
    if test.is_file():
        files.append(test)
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in files}


def _conclusions(result):
    conclusions = {}
    for model, report in result["models"].items():
        table = report["summary"]
        comparisons = {}
        for baseline in ("frozen", "fixed_cache", "ttt"):
            comparisons[baseline] = {
                suite: {metric: table["mixer_sse"][suite][metric] - table[baseline][suite][metric]
                        for metric in ("accuracy", "nll", "brier", "ece_10_equal_width")}
                for suite in ("A", "B", "C")
            }
        conclusions[model] = {
            "full_mixer_minus_baseline": comparisons,
            "seed_replicates": len(report["seed_results"]),
            "interpretation": "准确率差为正和 NLL/Brier/ECE 差为负分别代表该指标改善。"
                              "逐种子配对差展示波动。相同模板和连续 token 相关，聚合量仅作本实验的描述。",
        }
    return conclusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--hub", type=Path, help="可选的本地 Hugging Face hub 目录")
    args = parser.parse_args()
    if args.quick and args.out is None:
        parser.error("--quick 需显式提供临时输出路径")
    seeds = (0,) if args.quick else tuple(int(value) for value in args.seeds.split(","))
    if not args.quick and seeds != FORMAL_SEEDS:
        parser.error("正式 CPU 配置要求 --seeds 0,1,2")
    destination = args.out if args.out else ROOT / OFFICIAL_OUTPUT
    resolved = validate_output(destination, formal=not args.quick)
    before = history_snapshot()
    history_started = perf_counter()
    with (nullcontext(None) if args.quick else exclusive_formal_lock()) as lock:
        launched = perf_counter()
        print(f"pid={os.getpid()} started_utc={START_UTC} run_utc={utc_now()} lock={lock}", flush=True)
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(0)
        from research_rl.hutter_nlu.pretrained import default_hub
        from research_rl.hutter_nlu.runner import run

        source = _sources()
        deps = _dependencies()
        hub = args.hub if args.hub is not None else default_hub()
        compute_start = perf_counter()
        result = run(seeds, hub, quick=args.quick)
        compute_end = perf_counter()
        after = history_snapshot()
        history_ended = perf_counter()
        if source != _sources():
            raise RuntimeError("基准源码在运行中发生变化")
        result["meta"] = {
            **_system_info(), "pid": os.getpid(), "python": sys.version,
            "python_executable": sys.executable, "quick": args.quick, "seeds": list(seeds),
            "torch_intraop_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "process_environment": ENVIRONMENT, "source_sha256": source, "dependencies": deps,
            "reproduction_command": shlex.join([PYTHON, "-B", "examples/hutter_nlu_benchmark.py", *sys.argv[1:]]),
            "started_utc": START_UTC, "ended_utc_before_publication": utc_now(), "formal_lock": lock,
            "compute_load_and_audit_wall_seconds": compute_end - compute_start,
            "history_post_hash_seconds": history_ended - compute_end,
            "startup_and_initial_history_seconds": history_started - START,
            "exclusive_elapsed_before_publication_seconds": perf_counter() - launched,
            "process_wall_seconds_before_publication": perf_counter() - START,
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "process_cpu_user_seconds_before_publication": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
            "process_cpu_system_seconds_before_publication": resource.getrusage(resource.RUSAGE_SELF).ru_stime,
            "cache_reuse": "Each loaded model is shared across seeds and methods in one process. "
                           "Frozen feature and logit rows are shared only within the paired path. "
                           "Independent timing recomputes those rows for every arm. "
                           "The process does not flush the operating-system disk or JIT cache.",
        }
        result["gates"]["historical_sha256"] = {"pass": before == after == HISTORICAL_SHA256,
                                               "expected": HISTORICAL_SHA256, "before": before, "after": after}
        result["gates"]["formal_90_second_target_before_publication"] = (
            None if args.quick else result["meta"]["process_wall_seconds_before_publication"] <= 90)
        result["gates"]["all_requested_coverage_and_timing_gates"] = (
            result["gates"]["pass"] and result["gates"]["offline_pretrained_all_available"]
            and result["gates"]["formal_90_second_target_before_publication"] is not False)
        result["conclusions"] = _conclusions(result)
        unavailable = [name for name, report in result["model_availability"].items()
                       if report["status"] != "offline_pretrained_verified"]
        result["unverified_items"] = [
            *[f"{name} 的本地固定修订缺少完整权重或配置。没有该模型前向、五臂数值或跨主干复现。" for name in unavailable],
            "未评估自然采集的 NLU 数据、其他主干或其他设备。合成模板与文档内 token 相关。",
            "TTT 漂移对照只用一个旧域留出文本和两个中间文档。独立延迟在一个短文档上做三次轮换次序测量。",
            "进程峰值 RSS 是整次运行的系统高水位。状态审计给出控制、索引和已知张量存储，"
            "未逐臂使用系统采样器归因临时原生内存。",
        ]
        publish(destination, resolved, result, formal=not args.quick)
        print(f"published={resolved} pid={os.getpid()} ended_utc={utc_now()} "
              f"wall_seconds={perf_counter() - START:.6f}", flush=True)


if __name__ == "__main__":
    main()
