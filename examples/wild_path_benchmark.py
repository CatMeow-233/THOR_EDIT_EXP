"""Run both wild-path experiments and publish strict JSON with provenance."""

from time import perf_counter

CLI_STARTED = perf_counter()

import argparse
import ast
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib import metadata
import math
import os
from pathlib import Path
import platform
import re
import shlex
from statistics import mean
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.wild_path_lab.guards import (  # noqa: E402
    OFFICIAL_OUTPUT, ProtocolError, check_unchanged, formal_lock,
    protected_snapshot, publish_result, sha256, validate_output,
)


ENTRY = "examples/wild_path_benchmark.py"
FORMAL_SEEDS = (0, 1, 2)
LIMIT_SECONDS = 60
THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)
MARKER_DIR = Path("/tmp/thor-seq-hutter.0zE7xCOs")
MARKERS = ("seq-clean-final-exited", "hutter-final-v2-exited")
CLI_STARTED_UTC = datetime.now(timezone.utc).isoformat()


def parse_seeds(text):
    try:
        seeds = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("种子须为逗号分隔的整数") from None
    if any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("种子须为互异的非负整数")
    return seeds


def _module_files(module):
    if not module:
        return ()
    candidate = ROOT.joinpath(*module.split("."))
    candidates = (candidate.with_suffix(".py"), candidate / "__init__.py")
    return [path for path in candidates if path.is_file()]


def _project_imports(path):
    relative = path.relative_to(ROOT)
    package = relative.parts[:-1]
    for statement in ast.walk(ast.parse(path.read_bytes(), filename=str(relative))):
        if isinstance(statement, ast.Import):
            yield from (member.name for member in statement.names)
        if isinstance(statement, ast.ImportFrom):
            base = package[:len(package) + 1 - statement.level] if statement.level else ()
            module = ".".join((*base, *((statement.module or "").split(".")))).strip(".")
            yield module
            yield from (f"{module}.{member.name}" for member in statement.names)


def source_snapshot():
    """Hash the entry, tests, track sources, and their local Python import closure."""
    paths = {ROOT / ENTRY, ROOT / "tests/research_rl/test_wild_path_lab.py"}
    paths.update((ROOT / "research_rl/wild_path_lab").glob("*.py"))
    pending = list(paths)
    complete = set()
    while pending:
        path = pending.pop()
        if path in complete:
            continue
        relative = path.relative_to(ROOT)
        if relative.parts[:2] in (("research_rl", "failure_driven_seq"), ("research_rl", "hutter_nlu")):
            raise ProtocolError(f"存在禁止复用的开发包依赖 {relative}")
        complete.add(path)
        for name in _project_imports(path):
            parts = name.split(".")
            for size in range(1, len(parts) + 1):
                pending.extend(_module_files(".".join(parts[:size])))
    complete.update(ROOT / filename for filename in ("pyproject.toml", "requirements.txt"))
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(complete)}


def _loaded_project_sources():
    detected = set()
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and Path(name).is_absolute() and Path(name).is_relative_to(ROOT):
            detected.add(Path(name).relative_to(ROOT).as_posix())
    return detected


def _package_metadata():
    records = {}
    for name in ("torch", "numpy", "safetensors", "transformers"):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        records[name] = {"version": dist.version, "sha256": {}}
        for item in dist.files or ():
            if str(item) == f"{name}/__init__.py" or (len(item.parts) == 2 and item.name in {"METADATA", "RECORD"}):
                records[name]["sha256"][str(item)] = sha256(dist.locate_file(item))
    return records


def _hardware_name():
    if sys.platform != "darwin":
        return platform.processor() or platform.machine()
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()


def marker_snapshot():
    """Require the two predecessor closeouts before entering a full run."""
    return {name: sha256(MARKER_DIR / name) for name in MARKERS if (MARKER_DIR / name).is_file()}


def _check_external_tests_before_training():
    """Check active test roots and predecessor processes again under the formal lock."""
    arguments = ["/bin/ps", "-ww", "-Ao", "pid=,ucomm=,command="]
    running = subprocess.check_output(arguments, text=True)
    blocked = []
    for line in running.splitlines():
        fields = line.split(None, 2)
        if len(fields) != 3 or not fields[0].isdigit():
            continue
        pid, executable, argv = fields
        executable = executable.casefold()
        if int(pid) in (os.getpid(), os.getppid()):
            continue
        if executable in {"pytest", "torchrun"} or ("python" in executable and re.search(
            r"(?:^|[/\s])(?:pytest|torchrun|unittest)(?:[.\s/-]|$)|failure_driven_seq|hutter_nlu|seq_clean|hutter_v2",
            argv,
        )):
            blocked.append(f"{pid} ({executable})")
    if blocked:
        raise ProtocolError(f"正式锁内检测到外部训练或测试进程：{', '.join(blocked)}")


def _boolean_checks(value, prefix):
    """Keep explicit boolean leaves; numeric scientific results stay in their tracks."""
    if type(value) is bool:
        return {prefix: value}
    if isinstance(value, dict):
        checks = {}
        for name, child in value.items():
            checks.update(_boolean_checks(child, f"{prefix}.{name}"))
        return checks
    return {}


def _run_tracks(seeds, device, *, quick):
    from research_rl.wild_path_lab.hybrid_watchdog import run_watchdog
    from research_rl.wild_path_lab.optimizer_accounting import audit_dense_state_rejection
    from research_rl.wild_path_lab.optimizer_experiment import run_optimizer_experiment
    from research_rl.wild_path_lab.tri_hybrid_opt import audit_tri_hybrid_updates

    tracks = {}
    seconds = {}
    checks = {}
    for name, runner in (("watchdog", run_watchdog), ("optimizer", run_optimizer_experiment)):
        started = perf_counter()
        report = runner(seeds, device=device, quick=quick)
        seconds[name] = perf_counter() - started
        if not isinstance(report, dict):
            raise ProtocolError(f"{name} 返回值须为结果字典")
        tracks[name] = report
    tracks["optimizer"]["update_mechanism_audit"] = audit_tri_hybrid_updates(seeds)
    tracks["optimizer"]["dense_state_negative_audit"] = audit_dense_state_rejection()
    checks.update(_boolean_checks(_watchdog_checks(tracks["watchdog"]), "watchdog"))
    optimizer = tracks["optimizer"]
    checks.update(_boolean_checks(optimizer["engineering_gates"], "optimizer"))
    checks["optimizer.complete_training_matrix"] = _check_optimizer_matrix(optimizer, seeds, quick=quick)
    checks["optimizer.update_mechanisms"] = optimizer["update_mechanism_audit"]["passed"]
    checks["optimizer.dense_state_negative_control"] = optimizer["dense_state_negative_audit"]["passed"]
    if not quick:
        qwen = optimizer["qwen_state"]
        checks["optimizer.qwen_actual_shape_updates"] = (
            len(qwen["by_method"]) == 6 and len(qwen["tensors"]) > 0
            and all(row["tensor_count"] == len(qwen["tensors"])
                    and all(math.isfinite(update["first_value_after"]) and update["first_value_after"] != 0.25
                            for update in row["rows"])
                    for row in qwen["by_method"].values())
        )
    return tracks, seconds, checks


def _check_optimizer_matrix(report, seeds, *, quick):
    methods = {
        "adamw_ref", "adagrad_baseline", "adafactor_autoclip", "came_baseline",
        "muon_adamw_autoclip", "tri_hybrid_opt",
    }
    regimes = {"normal", "stress"}
    protocol = report["protocol"]
    steps = protocol["formal_steps_per_run"]
    if set(steps) != {"small_2x64", "wide_4x128"} or not quick and steps != {"small_2x64": 168, "wide_4x128": 48}:
        return False
    architectures = protocol["architectures"]
    if {key: (row["layers"], row["dim"]) for key, row in architectures.items()} != {
        "small_2x64": (2, 64), "wide_4x128": (4, 128),
    }:
        return False
    expected = {
        (seed, size, regime, method)
        for seed in seeds for size in steps for regime in regimes for method in methods
    }
    runs = report["runs"]
    observed = {(row["seed"], row["architecture"], row["regime"], row["method"]) for row in runs}
    candidates = report["development"]["methods"]
    return (
        observed == expected and len(runs) == len(expected) and set(candidates) == methods
        and all(row["train_steps"] == steps[row["architecture"]]
                and [point["fraction"] for point in row["checkpoints"]] == [0.25, 0.5, 0.75, 1.0]
                and set(row["endpoint"]) == {"old", "new"} for row in runs)
        and all(len(config["candidates"]) == 3
                and all({row["regime"] for row in candidate["runs"]} == regimes
                        and len(candidate["runs"]) == len(regimes) for candidate in config["candidates"])
                for config in candidates.values())
    )


def _watchdog_trial_counts(row):
    """Reconcile the entry counters with the complete step ledger."""
    events = row["events"]
    forwards = row["forward_counts"]
    return (
        row["walked_steps"] == len(events)
        and row["blank_steps"] == sum(event["path"] == "blank" for event in events)
        and row["pure_steps"] == sum(event["path"] == "pure" for event in events)
        and row["updates"] == sum(event["updated"] for event in events)
        and row["backward_calls"] == sum(event["path"] in {"bp", "anchor", "rescue"} for event in events)
        and forwards.get("train_bp", 0) == row["backward_calls"]
        and forwards.get("train_forward", 0) == 2 * row["pure_steps"]
        and forwards.get("final_holdout", 0) == 1
        and all(not event["updated"] for event in events if event["path"] == "blank")
    )


def _watchdog_executed_step_budget(row):
    """Recompute cumulative backprop from the path backed by the entry ledger."""
    capped = row["method"] != "full_backprop_100pct_ref"
    spent = 0
    for step, entry in enumerate(row["events"], 1):
        cap = step // 5 if capped else step
        before = spent
        spent += entry["path"] in {"bp", "anchor", "rescue"}
        if (entry["step"] != step or spent > cap or entry.get("backward_cap_at_step") != cap
                or entry.get("backward_calls_before") != before or entry.get("backward_calls_after") != spent):
            return False
    walked_cap = row["walked_steps"] // 5 if capped else row["walked_steps"]
    return (
        spent == row["backward_calls"] <= walked_cap
        and row.get("backward_cap_walked") == walked_cap
        and (capped or spent == row["walked_steps"])
    )


def _watchdog_checks(report):
    trials = report["trials"]
    methods = {
        "pure_forward_100pct", "sparse_backprop_only_20pct", "periodic_hybrid_80_20",
        "wild_hybrid_neg_watchdog", "full_backprop_100pct_ref",
    }
    paired = {}
    for row in trials:
        paired.setdefault((row["task"], row["scenario"], row["seed"]), []).append(row)
    wild = [row for row in trials if row["method"] == "wild_hybrid_neg_watchdog"]
    scheduled = {"sparse_backprop_only_20pct": "bp", "periodic_hybrid_80_20": "anchor"}
    memory = [row["paths"] for row in report["memory"].values()]
    budget_trials = trials + [row["continue_run"] for row in report["stop_controls"]]
    return {
        "paired_initialization_and_batch_order": bool(paired) and all(
            len(rows) == len(methods) and {row["method"] for row in rows} == methods
            and len({row["initial_parameter_sha256"] for row in rows}) ==
            len({row["stream"]["batch_order_sha256"] for row in rows}) == 1
            for rows in paired.values()
        ),
        "actual_entry_ledger_and_blank_steps": all(_watchdog_trial_counts(row) for row in trials),
        "strict_backprop_limit_on_executed_steps": bool(budget_trials) and all(
            _watchdog_trial_counts(row) and _watchdog_executed_step_budget(row)
            for row in budget_trials
        ),
        "planned_caps_and_periodic_backward": all(
            row["backward_calls"] <= row["backward_cap"]
            and row["backward_cap"] == (row["planned_steps"] if row["method"] == "full_backprop_100pct_ref"
                                       else row["planned_steps"] // 5)
            and (row["method"] not in scheduled or [e["step"] for e in row["events"]
                                                    if e["path"] == scheduled[row["method"]]] ==
                 list(range(5, row["planned_steps"] + 1, 5)))
            and (row["method"] != "pure_forward_100pct" or row["pure_steps"] == row["planned_steps"])
            for row in trials
        ),
        "negative_proposals_txn_and_checkpoint_restore": all(
            all(not event.get("negative") or (event.get("rejected") and
                                               event["reject_restore_parameter_sha256"] == event["prior_parameter_sha256"])
                for event in row["events"])
            and (not row["stopped"] or (
                row["events"][-1]["rollback_actual_sha256"] == row["events"][-1]["rollback_expected_sha256"]
                == row["final_checkpoint_sha256"] == row["heldout"]["checkpoint_sha256"]
                and all(e["path"] == "rescue" for e in row["events"][-report["rescue_nonimprovement_limit"]:])
            ))
            for row in wild
        ),
        "comparable_real_wall_clock_endpoints": len(report["comparisons"]) == len(paired) and all(
            row["common_window_seconds"] == min(row["wild_loop_seconds"], row["sparse_loop_seconds"])
            and all(row[method]["checkpoint_completed_seconds"] <= row["common_window_seconds"]
                    and row[method]["final_holdout"]["forward_calls"] == 1 for method in ("wild", "sparse"))
            for row in report["comparisons"]
        ),
        "same_prefix_stop_loss_controls": (
            len(report["stop_controls"]) >= sum(row["scenario"] == "unrecoverable_degenerate" for row in wild)
            and all(row["identical_prefix_before_stop"] for row in report["stop_controls"])
        ),
        "logical_storage_measured_on_three_training_paths": len(memory) == 2 and all(
            paths["pure_forward"]["backward_calls"] == 0
            and not paths["pure_forward"]["logical_autograd_saved_peak_bytes_by_device"]
            and paths["full_model_bp"]["backward_calls"] == paths["isolated_expert_adafactor"]["backward_calls"] == 1
            and 0 < paths["isolated_expert_adafactor"]["reverse_trainable_parameter_count"] <
            paths["full_model_bp"]["reverse_trainable_parameter_count"]
            and bool(paths["isolated_expert_adafactor"]["changed_parameters"])
            for paths in memory
        ),
    }


def _summarize_rescue(watchdog, groups):
    stop_controls = {(row["task"], row["scenario"], row["seed"]): row for row in watchdog["stop_controls"]}
    outcomes = {(row["task"], row["scenario"], row["seed"]): row for row in watchdog["outcomes"]}
    rescue_table = []
    for (task, scenario), rows in groups.items():
        trials = []
        for row in rows:
            seed = row["seed"]
            outcome = outcomes[task, scenario, seed]
            events = row["events"]
            episode_start = [event["step"] for i, event in enumerate(events)
                             if event["path"] == "rescue" and (i == 0 or events[i - 1]["path"] != "rescue")]
            rescued = [event["step"] for event in events
                       if event["path"] == "rescue" and event["accepted"] and event["updated"]
                       and event["consecutive_rescue_misses"] == 0]
            onset = row["stream"]["intervention_first_step"]
            pulse_end = row["stream"]["intervention_end_step_inclusive"]
            control = stop_controls.get((task, scenario, seed))
            continue_run = control["continue_run"] if control else None
            continue_at_pulse = control.get("continued_post_spike_holdout") if control else None
            continue_improved = outcome.get("continued_improved_after_spike")
            continue_better = continue_run["heldout"]["loss"] < row["heldout"]["loss"] if continue_run else None
            trials.append({
                "seed": seed,
                "rescue_episode_starts": episode_start, "visible_recovery_steps": rescued,
                "visible_recovery_after_intervention_onset": bool(onset and any(step >= onset for step in rescued)),
                "visible_recovery_after_spike_end": bool(pulse_end and any(step > pulse_end for step in rescued)),
                "rescue_budget_deferred_steps": sum(event["rescue_budget_deferred"] for event in events),
                "stopped": row["stopped"],
                "walked_steps": row["walked_steps"], "planned_steps": row["planned_steps"],
                "actual_bp": row["backward_calls"], "bp_fraction_planned": row["bp_fraction_planned"],
                "bp_fraction_walked": row["bp_fraction_walked"],
                "wild_final_holdout_loss": row["heldout"]["loss"],
                "wild_post_spike_holdout_loss": outcome["post_spike"]["loss"] if outcome.get("post_spike") else None,
                "wild_post_spike_improved": outcome.get("improved_after_spike"),
                "continue_prefix_verified": control["identical_prefix_before_stop"] if control else None,
                "continue_post_spike_holdout_loss": continue_at_pulse["loss"] if continue_at_pulse else None,
                "continue_final_holdout_loss": continue_run["heldout"]["loss"] if continue_run else None,
                "continue_post_spike_improved": continue_improved,
                "continue_final_beats_wild": continue_better,
            })
        rescue_table.append({
            "task": task, "scenario": scenario, "trial_count": len(trials),
            "trials_entering_rescue": sum(bool(row["rescue_episode_starts"]) for row in trials),
            "rescue_entries": sum(len(row["rescue_episode_starts"]) for row in trials),
            "trials_with_visible_recovery": sum(bool(row["visible_recovery_steps"]) for row in trials),
            "visible_recovery_steps": sum(len(row["visible_recovery_steps"]) for row in trials),
            "trials_with_visible_recovery_after_intervention_onset": sum(
                row["visible_recovery_after_intervention_onset"] for row in trials
            ),
            "trials_with_visible_recovery_after_spike_end": sum(
                row["visible_recovery_after_spike_end"] for row in trials
            ),
            "rescue_budget_deferred_steps": sum(row["rescue_budget_deferred_steps"] for row in trials),
            "stopped_trials": sum(row["stopped"] for row in trials),
            "recoverable_spike_stops": sum(scenario == "recoverable_spike" and row["stopped"] for row in trials),
            "recoverable_spike_stops_with_continued_holdout_improvement": sum(
                scenario == "recoverable_spike" and row["stopped"] and row["continue_post_spike_improved"] is True
                for row in trials
            ),
            "recoverable_spike_stops_with_continued_holdout_better_than_wild": sum(
                scenario == "recoverable_spike" and row["stopped"] and row["continue_final_beats_wild"] is True
                for row in trials
            ),
            "trials": trials,
        })
    return rescue_table


def summarize(tracks):
    watchdog, optimizer = tracks["watchdog"], tracks["optimizer"]
    paired = {}
    for comparison in watchdog["comparisons"]:
        paired.setdefault((comparison["task"], comparison["scenario"]), []).append(comparison)
    wild_groups = {}
    counts = {}
    for trial in watchdog["trials"]:
        key = trial["task"], trial["scenario"]
        method = trial["method"]
        counts.setdefault(key, {}).setdefault(method, {})[str(trial["seed"])] = trial["backward_calls"]
        if method == "wild_hybrid_neg_watchdog":
            wild_groups.setdefault(key, []).append(trial)
    watchdog_table = []
    for (task, scenario), rows in paired.items():
        pairs = [(row["wild"]["final_holdout"]["loss"], row["sparse"]["final_holdout"]["loss"]) for row in rows]
        watchdog_table.append({
            "task": task, "scenario": scenario, "seeds": [point["seed"] for point in rows],
            "mean_common_training_window_ms": 1000 * mean(row["common_window_seconds"] for row in rows),
            "mean_equal_time_holdout_loss": {
                key: mean(row[key]["final_holdout"]["loss"] for row in rows) for key in ("wild", "sparse")
            },
            "mean_equal_time_completed_updates": {
                key: mean(row[key]["completed_updates"] for row in rows) for key in ("wild", "sparse")
            },
            "wild_equal_time_win_tie_loss": [
                sum(wild < sparse for wild, sparse in pairs),
                sum(wild == sparse for wild, sparse in pairs),
                sum(wild > sparse for wild, sparse in pairs),
            ],
            "same_total_actual_bp_runs": sum(row["same_actual_bp_count"] for row in rows),
            "actual_bp_by_method_and_seed": counts[task, scenario],
            "total_actual_bp_difference_wild_minus_sparse_by_seed": {
                str(row["seed"]): row["bp_count_difference_wild_minus_sparse"] for row in rows
            },
        })
    optimizer_table = {}
    for architecture, regimes in optimizer["summary"]["conditions"].items():
        for regime, data in regimes.items():
            for method, values in data["methods"].items():
                optimizer_table.setdefault(method, {})[f"{architecture}.{regime}"] = {
                    key: values[key] for key in ("mean_endpoint_nll", "mean_endpoint_ppl", "nonfinite_step_count",
                                                 "pooled_step_p50_ms", "peak_state_bytes")
                }
    return {
        "watchdog": watchdog_table, "optimizer": optimizer_table,
        "watchdog_rescue_by_model_and_scenario": _summarize_rescue(watchdog, wild_groups),
        "watchdog_rescue_definition": (
            "连续抢救步计为一次启动。恢复步须实际提交参数更新，且可见探针改善超过已冻结阈值。"
            "尖峰误停另列同前缀禁停臂的尖峰后留出改善及相对停损臂的终点表现。"
        ),
        "per_seed_counterexamples": {
            "watchdog": [row for row in watchdog["outcomes"] if row.get("false_stop") is True
                         or any(row.get(flag) is False for flag in
                                ("better_than_sparse", "improved_after_spike", "early_stop"))],
            "watchdog_equal_time": [
                {"task": row["task"], "scenario": row["scenario"], "seed": row["seed"],
                 "wild_holdout_loss": row["wild"]["final_holdout"]["loss"],
                 "sparse_holdout_loss": row["sparse"]["final_holdout"]["loss"]}
                for row in watchdog["comparisons"]
                if row["wild"]["final_holdout"]["loss"] >= row["sparse"]["final_holdout"]["loss"]
            ],
            "tri_vs_adamw": {
                f"{architecture}.{regime}": next(
                    {"tri_win_tie_loss": row["left_win_tie_loss"][::-1], "seeds": row["seeds"]}
                    for row in data["paired_comparisons"]
                    if row["left"] == "adamw_ref" and row["right"] == "tri_hybrid_opt" and row["metric"] == "mean"
                )
                for architecture, regimes in optimizer["summary"]["conditions"].items() for regime, data in regimes.items()
            },
        },
    }


def _conclusions(tracks, tables):
    optimizer = tracks["optimizer"]
    watchdog_rows = tables["watchdog"]
    paired_outcomes = [sum(row["wild_equal_time_win_tie_loss"][i] for row in watchdog_rows) for i in range(3)]
    comparisons = {}
    tri = "tri_hybrid_opt"
    for architecture, regimes in optimizer["summary"]["conditions"].items():
        for regime, data in regimes.items():
            by_baseline = {}
            for row in data["paired_comparisons"]:
                if row["metric"] != "mean" or tri not in (row["left"], row["right"]):
                    continue
                if row["left"] == tri:
                    baseline, wins = row["right"], row["left_win_tie_loss"]
                else:
                    baseline, wins = row["left"], row["left_win_tie_loss"][::-1]
                by_baseline[baseline] = {
                    "tri_win_tie_loss": wins,
                    "tri_mean_nll": data["methods"][tri]["mean_endpoint_nll"],
                    "baseline_mean_nll": data["methods"][baseline]["mean_endpoint_nll"],
                }
            comparisons[f"{architecture}.{regime}"] = by_baseline
    pressure = optimizer.get("pressure_validation", {})
    confirmation = pressure.get("heldout_confirmation")
    return {
        "watchdog_vs_sparse_20pct": {
            "equal_wall_clock_wild_win_tie_loss": paired_outcomes,
            "pairs": sum(paired_outcomes),
            "scope": "共同训练墙钟内取各自最后实际完成的状态，比较独立留出损失。实际反传数逐种子列于主表。",
            "stop_outcomes": tables["watchdog_rescue_by_model_and_scenario"],
        },
        "tri_vs_baselines": {
            "paired_mean_nll_win_tie_loss_by_condition": comparisons,
            "scope": "按两个留出域的平均终点 NLL 比较，使用开发阶段冻结的候选和预设平局容差。",
            "qwen_layer0_persistent_bytes": {
                name: row["persistent_bytes"] for name, row in optimizer["qwen_state"].get("by_method", {}).items()
            },
        },
        "pressure_validation": {
            "original_32x_calibration_qualified": optimizer["calibration"]["qualified"],
            "original_32x_calibration_delta_mean_nll": optimizer["calibration"]["paired"]["mean_endpoint_nll_stress_minus_normal"],
            "heldout_confirmed": pressure.get("confirmed"),
            "heldout_delta_mean_nll": confirmation["paired"]["mean_endpoint_nll_stress_minus_normal"]
            if confirmation else None,
            "interpretation": pressure.get("stability_interpretation"),
        },
    }


def build_report(args, before, source_before, lock, markers):
    for variable in THREAD_ENV:
        os.environ[variable] = "1"
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    software = _package_metadata()
    tracks, timing, gates = _run_tracks(args.seeds, args.device, quick=args.quick)
    after = protected_snapshot("实验完成后")
    check_unchanged(before, after, "实验完成后")
    source_after = source_snapshot()
    check_unchanged(source_before, source_after, "源码冻结检查")
    loaded_project = _loaded_project_sources()
    untracked = sorted(loaded_project - source_before.keys())
    if untracked:
        raise ProtocolError(f"运行加载了未冻结的项目依赖：{', '.join(untracked)}")
    check_unchanged(software, _package_metadata(), "安装依赖指纹")
    if markers:
        check_unchanged(markers, marker_snapshot(), "前序退出标志")
    gates.update({"protected_results_unchanged": True, "source_and_dependency_frozen": True})
    tables = summarize(tracks)
    unverified = [
        "物理 GPU 显存、CUDA/MPS 吞吐和全尺寸生产训练。",
        "安装依赖的 SHA 取自发行清单、元数据和入口文件。",
        "进程完整耗时、外部 CPU 竞争与独立重放须以外部进程观测为准。",
    ]
    return {
        "schema_version": 1,
        "meta": {"source_sha256": source_before, "dependency_sha256": software},
        "profile": {"seeds": list(args.seeds), "device": args.device, "quick": args.quick},
        "argv": [sys.executable, "-B", ENTRY, *args.original_argv],
        "reproduction_command": shlex.join([
            sys.executable, "-B", ENTRY, "--seeds", "0,1,2", "--device", "cpu", "--out", str(OFFICIAL_OUTPUT),
        ]),
        "environment": {
            "hardware": _hardware_name(), "platform": platform.platform(), "python": sys.version,
            "python_executable_sha256": sha256(sys.executable), "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "thread_env": {name: os.environ[name] for name in THREAD_ENV},
        },
        "provenance": {
            "project_sha256": source_before, "runtime_project_modules": sorted(loaded_project),
            "distribution_metadata_and_entrypoint_sha256": software,
            "protected_before": before, "protected_after": after,
            "protected_expected_at_atomic_publish": before,
        },
        "engineering_gates": gates,
        "gates": gates,
        "tracks": tracks,
        "main_tables": tables,
        "conclusions": _conclusions(tracks, tables),
        "process": {
            "pid": os.getpid(), "started_utc_in_python": CLI_STARTED_UTC,
            "cli_elapsed_before_publish_seconds": perf_counter() - CLI_STARTED,
            "track_wall_seconds": timing, "lock": lock, "target_full_process_seconds": LIMIT_SECONDS,
            "predecessor_exit_markers_sha256": markers,
            "external_observation": None,
        },
        "independent_replay": None,
        "unverified": unverified,
        "unverified_items": unverified,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", type=parse_seeds)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--out", type=Path)
    original_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(original_argv)
    args.original_argv = original_argv
    args.seeds = args.seeds or ((0,) if args.quick else FORMAL_SEEDS)
    args.out = args.out or (Path(f"/tmp/wild-path-quick-{os.getpid()}.json") if args.quick else OFFICIAL_OUTPUT)
    formal = not args.quick and args.seeds == FORMAL_SEEDS
    try:
        resolved = validate_output(args.out, formal=formal)
        if not args.quick and not formal:
            raise ProtocolError("正式运行固定使用种子 0,1,2，其他种子可用 --quick")
        before = protected_snapshot("开始前")
        with formal_lock() if formal else nullcontext(None) as lock:
            if validate_output(args.out, formal=formal) != resolved:
                raise ProtocolError("获取锁期间输出路径发生变化")
            markers = marker_snapshot() if formal else {}
            if formal and set(markers) != set(MARKERS):
                raise ProtocolError("两个前序正式工作均须已有退出标志")
            if formal:
                _check_external_tests_before_training()
            check_unchanged(before, protected_snapshot("训练前"), "训练前")
            report = build_report(args, before, source_snapshot(), lock, markers)
            if (formal and resolved == (ROOT / OFFICIAL_OUTPUT).resolve()
                    and not report["engineering_gates"]["optimizer.complete_training_matrix"]):
                raise ProtocolError("六法矩阵缺少完整的实跑行或开发候选，正式路径禁止发布")
            if (formal and resolved == (ROOT / OFFICIAL_OUTPUT).resolve()
                    and not report["engineering_gates"]["watchdog.strict_backprop_limit_on_executed_steps"]):
                raise ProtocolError("看门狗实际走步预算中的反传超出 20%，正式路径禁止发布")
            publish_result(args.out, resolved, report, formal=formal, before=before)
            check_unchanged(before, protected_snapshot("发布后"), "发布后")
        print(f"结果 {resolved}\nSHA-256 {sha256(resolved)}\n进程 PID {os.getpid()}")
        return 0
    except (ProtocolError, OSError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
