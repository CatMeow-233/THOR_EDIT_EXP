"""Run the TLC ROTE and SPARC tracks sequentially and publish a strict JSON report."""

from __future__ import annotations

from time import perf_counter

CLI_STARTED = perf_counter()

import argparse
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import shlex
from statistics import fmean
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.tlc_rote_sparc.guards import (
    HISTORICAL_SHA256,
    ProtocolError,
    fingerprint,
    history_snapshot,
    publish_result,
    validate_output,
)


ENTRY = "examples/tlc_rote_sparc_benchmark.py"
FORMAL_PYTHON = "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"
FORMAL_SEEDS = (0, 1, 2)
FORMAL_LIMIT_SECONDS = 45
LEGACY_TEST = "tests/research_rl/test_efficient_train.py"
LEGACY_TEST_SHA256 = "614e1025e7c07cc85440f80f59ff73d5e6459150cd9658ae05311228d7e715a6"
ORACLE_GUARD = "research_rl/tlc_rote_sparc/oracle_guard.py"
THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)
RUNNERS = {
    "rote": ("rote_experiment", "run_rote"),
    "classification": ("ablation_runner", "run_sparc_classification"),
    "lm": ("lm_experiment", "run_sparc_lm"),
}


def _parse_seeds(value):
    try:
        return tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("种子须为逗号分隔的整数") from error


def _profile(seeds, device, quick):
    expected = (0,) if quick else FORMAL_SEEDS
    if device != "cpu" or tuple(seeds) != expected:
        raise ProtocolError(f"{'快速' if quick else '正式'}配置要求 CPU 和种子 {','.join(map(str, expected))}")


def _command(seeds, device, quick, output):
    args = [sys.executable, "-B", ENTRY, "--seeds", ",".join(map(str, seeds)), "--device", device]
    if quick:
        args.append("--quick")
    if output is not None:
        args.extend(("--out", str(output)))
    return shlex.join(args)


def _source_snapshot():
    paths = {
        Path(ENTRY),
        Path("tests/research_rl/test_tlc_rote_sparc.py"),
        Path(LEGACY_TEST),
        Path(ORACLE_GUARD),
        Path("research_rl/__init__.py"),
        Path("research_rl/forward_only/__init__.py"),
        Path("research_rl/forward_only/guards.py"),
        Path("research_rl/models/__init__.py"),
        Path("research_rl/models/efficient_ffn.py"),
        Path("research_rl/optim_lab/__init__.py"),
        Path("research_rl/optim_lab/lm_tasks.py"),
        Path("research_rl/algo_suite/__init__.py"),
        Path("research_rl/algo_suite/three_interface_crest_icer.py"),
    }
    paths.update(path.relative_to(ROOT) for path in (ROOT / "research_rl/tlc_rote_sparc").glob("*.py"))
    return {path.as_posix(): fingerprint(ROOT / path) for path in sorted(paths)}


def _prepare_cpu():
    for key in THREAD_ENV:
        os.environ[key] = "1"
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    cpu = platform.processor()
    if sys.platform == "darwin":
        info = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, check=False)
        cpu = info.stdout.strip() or cpu
    return {
        "processor": cpu, "device": "cpu", "platform": platform.platform(),
        "python": platform.python_version(), "python_executable": sys.executable,
        "dont_write_bytecode": sys.dont_write_bytecode, "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "thread_env": {key: os.environ[key] for key in THREAD_ENV},
    }


def _gates(track, result):
    gates = result.get("gates")
    if not isinstance(gates, dict) or not gates:
        raise ProtocolError(f"{track} 缺少验收门")
    normalized = {}
    for name, value in gates.items():
        row = value.copy() if isinstance(value, dict) else {"pass": value}
        if type(name) is not str or type(row.get("pass")) is not bool:
            raise ProtocolError(f"{track}.{name} 缺少布尔型 pass")
        normalized[f"{track}.{name}"] = row
    return normalized


def _encode(value, *, pretty=False):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True,
                      indent=2 if pretty else None).encode("utf-8")


def _lm_g_comparison(runs, key, *, slow, fast, no_rote):
    by_seed = {str(run["seed"]): run[key] for run in runs}
    return {
        "arms": {"slow": slow, "t1": fast, "no_rote": no_rote},
        "balanced_nll_deltas_by_seed": by_seed,
        "mean_balanced_nll_deltas": {
            metric: fmean(row[metric] for row in by_seed.values()) for metric in runs[0][key]
        },
    }


def _lm_conclusions(lm):
    runs = lm["runs"]
    reference = lm["development_selection"]["selected_g_sparc"]
    hard = _lm_g_comparison(runs, "primary_g_comparison_balanced_nll",
                            slow="G_hard", fast="G_hard_fast_T1", no_rote=reference)
    hard["admission_rule"] = "按原生 CREST+Margin 选择唯一可用专家，并保持原生拒绝。"
    hard["held_out_native_admission_by_seed"] = {
        str(run["seed"]): {name: run["variants"][name]["hard_admission"]["held_out_rows"]
                         for name in ("G_hard", "G_hard_fast_T1")}
        for run in runs
    }
    soft = _lm_g_comparison(runs, "g_comparison_balanced_nll",
                            slow="G", fast="G_fast_T1", no_rote=reference)
    soft["admission_rule"] = "按相似度下限独立纳入专家候选，满足下限的多个专家可同时进入候选。"
    return {
        **lm["summary"],
        "primary_g_policy": "hard_crest_margin",
        "g_policy_comparisons": {"hard_crest_margin": hard, "soft_similarity_candidates": soft},
        "legacy_g_comparison_policy": "soft_similarity_candidates",
        "g_delta_balanced_nll_by_seed": soft["balanced_nll_deltas_by_seed"],
        "g_mean_delta_balanced_nll": soft["mean_balanced_nll_deltas"],
        "old_expert_freeze_all_adaptation_arms": lm["gates"]["old_expert_frozen_in_all_adaptation_arms_and_replay"],
        "old_expert_freeze_negative_controls": lm["old_expert_freeze_negative_controls"],
        "codec_measurements_by_seed": {str(run["seed"]): run["codec_reconstruction"] for run in runs},
    }


def _classification_conclusions(classification):
    replay_fields = ("header_bytes", "target_bytes", "scale_bytes", "payload_bytes", "padding_bytes", "stored_bytes", "entries")
    table = {
        seed: {name: {field: sum(store[field] for store in trial["replay"]["stores"]) for field in replay_fields}
               for name, trial in trials.items() if name.startswith("D_")}
        for seed, trials in classification["trials"].items()
    }
    return {
        "means": {name: row["mean"] for name, row in classification["paired_table"].items()},
        "paired_factorial_deltas": classification["paired_factorial_deltas"],
        "development_selected_sparc": classification["development_selection"]["G_sparc_formal_control"],
        "G_deltas_by_seed": classification["G_deltas_by_seed"],
        "G_timescale_pairing_by_seed": classification["G_timescale_pairing_by_seed"],
        "codec_measurements_by_seed": table,
    }


def _conclusions(tracks):
    rote = tracks["rote"]
    route_metrics = ("old_accuracy", "new_accuracy", "composition_accuracy", "unseen_accuracy", "false_fire_ood")
    factorial = {}
    for scene, groups in rote["summary"].items():
        comparisons = {}
        for period in (4, 8, 16):
            delayed = groups[f"timescale_T{period}"]["mean_metrics"]
            comparisons[str(period)] = {
                f"timescale_minus_{control}": {
                    metric: delayed[metric] - groups[f"{control}_T{period}"]["mean_metrics"][metric]
                    for metric in route_metrics
                }
                for control in ("scaled_lr", "ema")
            }
        factorial[scene] = comparisons
    return {
        "rote": {"development_choice": rote["development_selection"]["config"], "means": rote["summary"],
                 "matched_period_deltas": factorial, "science_diagnostics": rote["science_diagnostics"]},
        "classification": _classification_conclusions(tracks["classification"]),
        "lm": _lm_conclusions(tracks["lm"]),
    }


def run_benchmark(seeds=FORMAL_SEEDS, device="cpu", *, quick=False):
    """Run once with fixed stage ordering and pass a fresh copy of ROTE's selection to each consumer."""
    seeds = tuple(seeds)
    _profile(seeds, device, quick)
    sources = _source_snapshot()
    if sources[LEGACY_TEST] != LEGACY_TEST_SHA256:
        raise ProtocolError("既有 Efficient Train 回归源码 SHA-256 不符")
    hardware = _prepare_cpu()
    if not quick and (Path(hardware["python_executable"]).resolve() != Path(FORMAL_PYTHON).resolve()
                      or not hardware["dont_write_bytecode"]):
        raise ProtocolError(f"正式配置要求 {FORMAL_PYTHON} -B")
    from research_rl.tlc_rote_sparc.oracle_guard import OracleAccessError

    tracks, gates, track_seconds = {}, {}, {}
    selection = None
    for name, (module_name, entry) in RUNNERS.items():
        started = perf_counter()
        module = import_module(f"research_rl.tlc_rote_sparc.{module_name}")
        kwargs = {} if selection is None else {"rote_selection": json.loads(selection)}
        try:
            result = getattr(module, entry)(seeds, device=device, quick=quick, **kwargs)
        except OracleAccessError as error:
            raise ProtocolError(f"{name} 评分拒绝评测标签读取：{error}") from error
        if not isinstance(result, dict):
            raise ProtocolError(f"{name} 的运行结果须为字典")
        if name == "rote":
            chosen = result.get("development_selection")
            if not isinstance(chosen, dict) or not chosen:
                raise ProtocolError("ROTE 缺少独立开发选参结果")
            selection = _encode(chosen)
        elif _encode(kwargs["rote_selection"]) != selection:
            raise ProtocolError(f"{name} 修改了 ROTE 的开发选参结果")
        gates.update(_gates(name, result))
        tracks[name] = result
        track_seconds[name] = perf_counter() - started

    if _source_snapshot() != sources:
        raise ProtocolError("运行期间源文件 SHA-256 发生变化")
    gates["source_fingerprints"] = {"pass": True, "files_checked": len(sources)}
    gates["single_thread_cpu"] = {"pass": hardware["torch_threads"] == hardware["torch_interop_threads"] == 1}
    chosen_config = tracks["rote"]["development_selection"]["config"]
    classification_config = tracks["classification"]["development_selection"]["G_rote"]["config"]
    lm_selection = tracks["lm"]["development_selection"]
    lm_proposal = lm_selection["external_rote_development_config"]
    gates["rote_development_selection_handoff"] = {
        "pass": chosen_config == classification_config == lm_proposal,
        "sha256": hashlib.sha256(selection).hexdigest(),
        "classification_config": classification_config, "lm_proposed_config": lm_proposal,
        "lm_proposal_entered_development_pool": lm_selection["external_config_entered_candidate_pool"],
        "lm_development_selected_config": lm_selection["selected_g_config"],
    }
    return {
        "meta": {
            "schema_version": 1, "profile": "quick" if quick else "formal", "seeds": list(seeds),
            "hardware": hardware, "source_sha256": sources, "working_directory": str(ROOT),
            "references": {"ROTE": "https://arxiv.org/abs/2611.39687", "SPARC": "https://arxiv.org/abs/2611.38823"},
        },
        "gates": gates,
        "tracks": tracks,
        "wall_clock": {"track_seconds": track_seconds},
        "conclusions": _conclusions(tracks),
        "unverified_items": {
            "experiment_scope": ["原论文 SAM 持续分割与 SNN/TESS 复现",
                                 "规模化语言模型、训练显存峰值、加速器吞吐与实际部署"],
            "rote": ["真实分割输入、比本实验更长的任务链及更大规模专家模型"],
            "classification": ["真实分类数据流、跨任务序列泛化及端到端内存峰值"],
            "lm": ["外部自然语言或代码语料、长上下文、持续多域扩展及真实部署吞吐"],
        },
    }


def execute(seeds, device, quick, output, *, started):
    _profile(seeds, device, quick)
    resolved = validate_output(output, formal=not quick) if output is not None else None
    before = history_snapshot("启动时")
    report = run_benchmark(seeds, device, quick=quick)
    after = history_snapshot("计算结束后")
    report["meta"]["reproduction_command"] = _command(seeds, device, quick, output)
    report["gates"]["historical_results"] = {
        "pass": before == after == HISTORICAL_SHA256,
        "files": {path: {"before_sha256": before[path], "after_sha256": after[path], "expected_sha256": expected}
                  for path, expected in HISTORICAL_SHA256.items()},
    }
    elapsed = perf_counter() - started
    report["wall_clock"].update({
        "cli_to_serialization_seconds": elapsed,
        "scope": "计时从 CLI 入口开始，覆盖导入、训练、评估和历史校验。外部进程计时覆盖序列化、原子提交与退出。",
    })
    deadline = None
    if not quick:
        deadline = started + FORMAL_LIMIT_SECONDS
        if elapsed > FORMAL_LIMIT_SECONDS:
            raise ProtocolError("正式运行超过 45 秒")
        report["gates"]["formal_time_limit"] = {"pass": True, "limit_seconds": FORMAL_LIMIT_SECONDS}
    report["all_passed"] = all(row["pass"] for row in report["gates"].values())
    payload = _encode(report, pretty=True) + b"\n"
    if resolved is not None:
        publish_result(output, resolved, payload, formal=not quick, deadline=deadline)
        history_snapshot("原子提交后")
    else:
        if deadline is not None and perf_counter() > deadline:
            raise ProtocolError("正式运行在输出前超过时间上限")
        sys.stdout.buffer.write(payload)
        sys.stdout.flush()
        history_snapshot("输出后")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", type=_parse_seeds)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    seeds = args.seeds if args.seeds is not None else ((0,) if args.quick else FORMAL_SEEDS)
    try:
        report = execute(seeds, args.device, args.quick, args.out, started=CLI_STARTED)
    except (ProtocolError, OSError, TypeError, ValueError) as error:
        print(f"TLC 运行失败：{error}", file=sys.stderr)
        return 2
    gates = report["gates"]
    failed = [name for name, row in gates.items() if not row["pass"]]
    print(f"TLC 通过 {len(gates) - len(failed)}/{len(gates)} 项验收，"
          f"进程内耗时 {perf_counter() - CLI_STARTED:.3f} 秒", file=sys.stderr)
    if failed:
        print("未通过验收：" + "、".join(failed), file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
