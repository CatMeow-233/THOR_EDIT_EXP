"""运行纯前向更新及搜索基准，保存可复核的 CPU 实验报告。"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import platform
import shlex
from statistics import fmean
import subprocess
import sys
import tempfile
from time import perf_counter, process_time
import traceback


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_OUTPUT = ROOT / "runs/forward_only/results.json"
OFFICIAL_SEEDS = (0, 1, 2)
FORMAL_TIME_LIMIT_SECONDS = 90
HISTORICAL_SHA256 = {
    "runs/core_algo_suite/results.json": "5cea2298b265f3dba88c094b4909415449ea8daacf39c32c2a7ad62c6328e247",
    "runs/efficient_train/results.json": "bd8f4fac99861f74d3d46e4c6244652a039d5b62954961550d74b71c4e0930fd",
    "runs/fast_matmul/results.json": "2d00ca3112495995a27c298f7cfce556a0414f83cfd9d9639d4723ce97dd7297",
    "runs/learned_lowmem_optim/results.json": "18e28d183e85c979a1c1e9d3add48dfbd8dffdd1d23e73948fbbe15f82e3f5a3",
    "runs/se_minimal/se_benchmark_results.json": "e3c1d5f2cd6f78f05ab795873a1f2fd650f74c786f78815d4728297df547aa55",
    "runs/stabilizer_ufr/results.json": "668a13d7e025fcd5140b9844fd9762f60c5988d766d73183f5e1c514f7340780",
    "runs/synthesis_v2/results.json": "4f65f9eafe7b2d47b23d3ac59b97804293a02eb64c7dfaaded8d8ad4f99b1bd1",
    "runs/v2_followup/results.json": "a5d644a926796573f41928e3e7ee4ad61211ee92c5390445520bc895d46814bc",
    "runs/v3_bio_transfer/results.json": "839d7217c39c58208704d52c820f4de2c9ca0a8809550d5504fe00e5174877ed",
}
THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)
TRACKS = {
    "zo": ("fitted_zo_update", "run_zo"),
    "pepita": ("pepita_local_forward", "run_pepita"),
    "grad_search": ("grad_search", "run_grad_search"),
    "weight_search": ("weight_search", "run_weight_search"),
}
ZO_METHODS = ("mezo_spsa", "spsa_scalar_moment_clip", "zo_variance_adaptive", "fitted_zo_controller")
PEPITA_METHODS = ("spsa", "spsa_mom_clip", "pepita_vanilla", "pepita_fitted")
GRAD_METHODS = ("random_zo_k", "orthogonal_random_k", "momentum_subspace_zo", "learned_grad_searcher")
WEIGHT_METHODS = ("random_weight_search", "es_cem_from_scratch", "mezo_spsa_from_scratch",
                  "trained_weight_searcher_only", "trained_weight_searcher_plus_forward_refine")
PROPOSER_LAYERS = ("proposer_linear_in", "proposer_activation", "proposer_linear_out")


class ProtocolError(RuntimeError):
    """A runner or output path violated the benchmark protocol."""


def parse_seeds(value):
    try:
        seeds = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("种子必须是逗号分隔的整数") from error
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise argparse.ArgumentTypeError("种子须互异且位于 [0, 2³²) 内")
    return seeds


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_snapshot():
    return {
        name: _sha256(ROOT / name) if (ROOT / name).is_file() else None
        for name in HISTORICAL_SHA256
    }


def _source_fingerprints():
    sources = [Path(__file__).resolve(), ROOT / "tests/research_rl/test_forward_only_and_search.py",
               ROOT / "research_rl/__init__.py", ROOT / "research_rl/optim_lab/__init__.py",
               ROOT / "research_rl/optim_lab/lm_tasks.py"]
    sources.extend(sorted((ROOT / "research_rl/forward_only").glob("*.py")))
    return {str(path.relative_to(ROOT)): _sha256(path) if path.is_file() else None for path in sources}


def _same_file(left, right):
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def validate_output(requested, *, official=None):
    """Resolve an output path, applying the same history protection in every profile."""
    destination = requested.resolve()
    for name in HISTORICAL_SHA256:
        protected = ROOT / name
        if destination == protected.resolve() or _same_file(destination, protected):
            raise ProtocolError(f"输出指向受保护的历史结果 {name}")
    if destination.exists() and not destination.is_file():
        raise ProtocolError("输出路径必须是普通文件")
    return destination


def write_report(requested, destination, report, *, official):
    contents = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if validate_output(requested, official=official) != destination:
        raise ProtocolError("输出路径在执行期间改变")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        if validate_output(requested, official=official) != destination:
            raise ProtocolError("输出路径在保存期间改变")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _cpu_model():
    if platform.system() == "Darwin":
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return platform.processor() or platform.machine()


def _threads(torch):
    return {
        "torch_intraop_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "native_thread_environment": {name: os.environ.get(name) for name in THREAD_ENV},
    }


def _one_thread(snapshot):
    return (snapshot["torch_intraop_threads"] == snapshot["torch_interop_threads"] == 1
            and all(value == "1" for value in snapshot["native_thread_environment"].values()))


def _run_track(module_name, runner_name, args):
    start = perf_counter()
    try:
        module = import_module(f"research_rl.forward_only.{module_name}")
        runner = getattr(module, runner_name)
        result = runner(args.seeds, args.device, quick=args.quick)
        if not isinstance(result, dict):
            raise ProtocolError(f"{runner_name} 未返回报告对象")
        json.dumps(result, allow_nan=False)
    except Exception as error:
        traceback.print_exc()
        result = {"status": "error", "error_type": type(error).__name__, "message": str(error)}
    return result, perf_counter() - start


def _run(args, destination, official, history_before, clock_start):
    source_before = _source_fingerprints()
    import numpy
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    threads_before = _threads(torch)
    track_threads = {}
    track_seconds = {}
    track_cpu_seconds = {}
    tracks = {}
    for name, (module_name, runner_name) in TRACKS.items():
        cpu_start = process_time()
        tracks[name], track_seconds[name] = _run_track(module_name, runner_name, args)
        track_cpu_seconds[name] = process_time() - cpu_start
        track_threads[name] = _threads(torch)
        print(f"{name} {track_seconds[name]:.3f} 秒", flush=True)

    conclusions, experiment_gates = summarize(tracks, args.seeds, quick=args.quick)
    source_after = _source_fingerprints()
    history_after = historical_snapshot()
    cpu_model = _cpu_model()
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--seeds",
               ",".join(map(str, args.seeds)), "--device", args.device, "--out", str(destination)]
    if args.quick:
        command.append("--quick")
    wall_seconds = perf_counter() - clock_start
    reported_threads = {
        "zo": tracks["zo"].get("cpu_threads"),
        "pepita": tracks["pepita"].get("torch_threads"),
        "grad_search": tracks["grad_search"].get("runtime", {}).get("torch_threads"),
        "weight_search": tracks["weight_search"].get("cpu_threads"),
    }
    gates = {
        "historical_results_sha256": {
            "pass": history_before == history_after == HISTORICAL_SHA256,
            "expected": HISTORICAL_SHA256, "before": history_before, "after": history_after,
        },
        "source_sha256_unchanged_during_execution": {
            "pass": source_before == source_after and None not in source_before.values(),
        },
        "cpu_single_thread": {
            "pass": args.device == "cpu" and all(
                _one_thread(snapshot) for snapshot in (threads_before, *track_threads.values())
            ) and all(count == 1 for count in reported_threads.values()),
            "intraop_threads_observed_inside_runners": reported_threads,
        },
        "formal_wall_time": {
            "pass": wall_seconds <= FORMAL_TIME_LIMIT_SECONDS if official else None,
            "applicable": official, "limit_seconds": FORMAL_TIME_LIMIT_SECONDS,
            "measured_seconds_through_checks": wall_seconds,
        },
        **experiment_gates,
    }
    gates["all_passed"] = all(gate["pass"] is not False for gate in gates.values())
    return {
        "meta": {
            "schema_version": 1, "profile": "quick" if args.quick else "formal",
            "official_three_seed_run": official, "status": "ok" if gates["all_passed"] else "failed",
            "seeds": list(args.seeds), "device": args.device, "cpu_model": cpu_model,
            "platform": platform.platform(), "architecture": platform.machine(),
            "python_executable": sys.executable, "python_version": platform.python_version(),
            "python_no_bytecode": sys.dont_write_bytecode,
            "torch_version": torch.__version__, "numpy_version": numpy.__version__,
            "threads_before_tracks": threads_before, "threads_after_each_track": track_threads,
            "source_sha256": source_before, "source_sha256_after": source_after,
            "track_wall_seconds": track_seconds, "track_process_cpu_seconds": track_cpu_seconds,
            "wall_seconds_through_checks": wall_seconds,
        },
        "reproduction_command": shlex.join(command),
        "gates": gates,
        "exp_fitted_forward_update": {"zo": tracks["zo"], "pepita": tracks["pepita"]},
        "exp_grad_search": tracks["grad_search"],
        "exp_weight_search": tracks["weight_search"],
        "conclusions": conclusions,
        "unverified_items": [
            "真实任务、生产规模模型、CUDA/MPS 以及跨机器性能。",
            "更多种子、更长更新和搜索预算，以及统计显著性。",
            "零反传防护的适用范围为本报告的 Python eager 路径。预绑定原生入口、编译执行及审计作用域外线程仍待验证。",
            "等调用预算的结论适用于实测派发次数。等 FLOPs、等峰值内存和等墙钟表现仍待验证。",
        ],
    }


def _gate(condition, detail=None):
    result = {"pass": bool(condition)}
    if detail is not None:
        result["detail"] = detail
    return result


def _clean_guard(report, *, require_tracked_tensors=True):
    return (bool(report and report.get("tracked_tensors", -1) >= int(require_tracked_tensors))
            and all(key in report and not report[key] for key in ("attempts", "boundary_failures"))
            and not report.get("alias_attempts"))


def _budget_matches(ledger, **expected):
    events = ledger["events"]
    actual = Counter(event["kind"] for event in events)
    return (actual == Counter(expected) == Counter(ledger["observed"]) == Counter(ledger["claimed"])
            and all(event["ok"] for event in events))


def _weight_target_execution_matches(dispatch, execution, kind, *, candidate_ordinals=False):
    dispatched = [event for event in dispatch["events"] if event["kind"] == kind]
    performed = execution["events"]
    return (execution["observed"] == {kind: len(dispatched)}
            and all(event["kind"] == kind and event["ok"] for event in performed)
            and [(event["phase"], event["step"]) for event in performed]
            == [(event["phase"], index if candidate_ordinals else event["step"])
                for index, event in enumerate(dispatched)])


def _paired_deltas(candidate, baseline):
    if set(candidate) != set(baseline):
        raise ProtocolError("配对比较的种子集合不同")
    by_seed = {
        str(seed): None if candidate[seed] is None or baseline[seed] is None else candidate[seed] - baseline[seed]
        for seed in candidate
    }
    finite = [metric for metric in by_seed.values() if metric is not None]
    return {
        "delta_candidate_minus_baseline": by_seed,
        "mean_delta_all_seeds": fmean(finite) if len(finite) == len(by_seed) else None,
        "wins": sum(metric < 0 for metric in finite), "ties": sum(metric == 0 for metric in finite),
        "losses": sum(metric > 0 for metric in finite), "noncomparable": len(by_seed) - len(finite),
    }


def _summarize_zo(report, seeds, quick):
    rows = report["formal"]
    reference = "backprop_adamw_ref"
    pure_trials = [row["trials"][method] for row in rows for method in ZO_METHODS]
    gates = {
        "coverage": _gate(Counter((row["seed"], row["architecture"], row["stressed"]) for row in rows)
                          == Counter(product(seeds, ("2x64", "4x128"), (False, True)))
                          and all(set(row["trials"]) == {*ZO_METHODS, reference} for row in rows)),
        "frozen_actual_inputs_and_parameters": _gate(report["audit"].get("post_formal_freeze_verified")
                                                     and all(row["paired_inputs"]["each_consumed_prefix_verified"]
                                                             for row in rows)),
        "matched_dev_candidate_counts": _gate(report["dev"]["equal_candidates_per_method"] > 0 and all(
            len(report["dev"][method]["candidates"]) == report["dev"]["equal_candidates_per_method"]
            for method in (*ZO_METHODS, reference))),
        "formal_zero_backprop_and_observed_budget": _gate(all(
            trial["backward_calls"] == 0 and _clean_guard(trial["gradient_guard"])
            and _budget_matches(trial["forward_budget"], target=2 * trial["steps_attempted"],
                                rule=trial["steps_completed"])
            and trial["exact_restorations"] == trial["steps_attempted"]
            for trial in pure_trials)),
        "heldout_evaluation_guard_and_budget": _gate(all(
            _clean_guard(trial["heldout_eval_audit"][phase]["gradient_guard"])
            and _budget_matches(trial["heldout_eval_audit"][phase]["forward_budget"],
                                heldout=sum(split["forwards"] for split in trial[phase].values()))
            for trial in pure_trials for phase in ("initial", "final"))),
        "target_execution_matches_dispatch_by_phase": _gate(all(_zo_target_execution_matches(trial)
                                                                for trial in pure_trials)),
        "stress_qualification": ({"pass": None, "applicable": False} if quick else
                                 _gate(report["stress_qualification"]["passed"])),
    }
    panels = {}
    for architecture, stressed in product(("2x64", "4x128"), (False, True)):
        cell = [row for row in rows if row["architecture"] == architecture and row["stressed"] == stressed]
        pure = {}
        references = {}
        for row in cell:
            seed = row["seed"]
            pure[seed] = {}
            for method in ZO_METHODS:
                trial = row["trials"][method]
                pure[seed][method] = {
                    "status": trial["status"], "steps_completed": trial["steps_completed"],
                    "old_nll": trial["final"]["old"]["nll"], "new_nll": trial["final"]["new"]["nll"],
                    "old_ppl": trial["final"]["old"]["ppl"], "new_ppl": trial["final"]["new"]["ppl"],
                    "target_forwards": trial["forward_main_calls"], "rule_evaluations": trial["rule_calls"],
                    "frozen_rule_ms": trial["timing_ms"]["rule"],
                    "step_with_audit_p50_ms": trial["timing_ms"]["step_with_audit_median"],
                    "rule_peak_tensor_bytes": trial["memory_bytes"]["optimizer_peak"]["tensor_bytes"],
                    "full_budget_spent": row["budget"]["full_budget_spent"][method],
                }
            trial = row["trials"][reference]
            references[seed] = {"status": trial["status"], "old_nll": trial["final"]["old"]["nll"],
                                "new_nll": trial["final"]["new"]["nll"], "target_forwards": trial["forward_main_calls"],
                                "backward_calls": trial["backward_calls"],
                                "step_with_audit_p50_ms": trial["timing_ms"]["step_with_audit_median"]}
        candidate = ZO_METHODS[-1]
        comparisons = {}
        for method in ZO_METHODS[:-1]:
            comparisons[method] = {}
            for metric in ("old_nll", "new_nll"):
                comparable = {seed for seed, trials in pure.items() if all(
                    trials[name]["full_budget_spent"] and trials[name]["status"] in {"ok", "ppl_overflow"}
                    for name in (candidate, method)
                )}
                comparisons[method][metric] = _paired_deltas(
                    {seed: trials[candidate][metric] if seed in comparable else None for seed, trials in pure.items()},
                    {seed: trials[method][metric] if seed in comparable else None for seed, trials in pure.items()},
                )
        condition = "stress" if stressed else "clean"
        timing = report["summary"][architecture][condition]["methods"]
        panels[f"{architecture}/{condition}"] = {
            "forward_only_per_seed": pure, "backprop_reference": references,
            "fitted_vs_baselines_at_equal_budget": comparisons,
            **{key: {"forward_only": {method: timing[method][key] for method in ZO_METHODS},
                     "backprop_reference": timing[reference][key]}
               for key in ("pooled_step_with_audit_p50_ms", "pooled_step_timing_samples")},
        }
    fit = {"wall_ms": report["fit"]["wall_ms"], **report["fit"]["cost"]}
    dev = {method: {"wall_ms": report["dev"][method]["wall_ms"], **report["dev"][method]["cost"]}
           for method in (*ZO_METHODS, reference)}
    return {"panels": panels, "fit_cost": fit, "dev_cost_by_method": dev,
            "controller_program_and_constants": report["audit"]["final_rule"],
            "step_timing": report["protocol"]["step_timing"],
            "stress_qualification": report["stress_qualification"]}, gates


def _zo_target_execution_matches(trial):
    def matches(stats, phase, count):
        return stats["phase"] == phase and stats["expected"] == stats["observed"] == stats["matched_model_calls"] == count

    forwards_per_step = Counter(event["step"] for event in trial["forward_budget"]["events"]
                                if event["kind"] == "target" and event["phase"] == "probe")
    if (not matches(trial["training_token_embedding_audit"], "probe", trial["forward_main_calls"])
            or sum(forwards_per_step.values()) != trial["forward_main_calls"]
            or len(trial["events"]) != len(forwards_per_step)
            or any(event["token_embedding_calls"] != forwards_per_step[event["step"] - 1] for event in trial["events"])):
        return False
    for phase in ("initial", "final"):
        audit = trial["heldout_eval_audit"][phase]
        events = audit["forward_budget"]["events"]
        if not matches(audit["token_embedding_audit"], phase, len(events)) or any(event["phase"] != phase for event in events):
            return False
    return True


def _summarize_pepita(report, seeds, _quick):
    rows = report["rows"]
    scenarios = ("base", "long_high_lr", "wide")
    reference = "sgd_backprop"
    actual_prefixes = {}
    manifests = {manifest["task"]: manifest for manifest in report["audit"]["manifests"]}
    for row in rows:
        prefix = (row["seed"], row["scenario"], row["steps_attempted"])
        actual_prefixes.setdefault(prefix, set()).add(row["ordered_training_pairs_sha256"])
    gates = {
        "coverage": _gate(Counter((row["seed"], row["scenario"], row["method"]) for row in rows)
                          == Counter(product(seeds, scenarios, (*PEPITA_METHODS, reference)))),
        "frozen_actual_inputs_and_parameters": _gate(report["audit"]["frozen_and_paired_checks_passed"]
            and report["audit"]["sample_overlap"] == 0
            and all(len(hashes) == 1 for hashes in actual_prefixes.values())
            and all(row["support_pair_sha256"] == manifests[row["task"]]["support_pair_sha256"]
                    and row["test_pair_sha256"] == manifests[row["task"]]["heldout_pair_sha256"] for row in rows)),
        "matched_dev_candidate_counts": _gate(report["dev"]["candidates_per_method"] > 0 and all(
            len(report["dev"]["by_method"][method]["candidates"]) == report["dev"]["candidates_per_method"]
            for method in (*PEPITA_METHODS, reference))),
        "formal_zero_backprop_and_observed_budget": _gate(all(
            row["backprop_calls"] == 0 and _clean_guard(row["runtime_gradient_guard"])
            and _budget_matches(row["runtime_forward_budget"], target=2 * row["steps_attempted"] + 2,
                                rule=row["steps_attempted"])
            and Counter(row["runtime_forward_budget"]["kernel_observed"]) ==
                Counter(target=2 * row["steps_attempted"] + 2, rule=row["steps_attempted"])
            for row in rows if row["method"] in PEPITA_METHODS)),
        "spsa_momentum_is_used": _gate(all(row["steps_applied"] < 2 or row["spsa_mom_clip"]["nonzero_momentum_carry_steps"] > 0
                                          for row in rows if row["method"] == "spsa_mom_clip")),
        "initial_final_evaluation_separate_from_updates": _gate(all(_pepita_witnesses_phases(row)
                                                                    for row in rows)),
    }
    panels = {}
    fields = ("status", "loss", "accuracy", "steps_attempted", "steps_applied", "main_forwards", "rule_evals",
              "eval_forwards", "backprop_calls", "train_seconds", "per_layer_nonzero_write_steps")
    for scenario in scenarios:
        cell = {(row["seed"], row["method"]): row for row in rows if row["scenario"] == scenario}
        pure = {seed: {method: {**{field: cell[seed, method][field] for field in fields},
                               "rule_seconds": cell[seed, method]["runtime_forward_budget"]["seconds"].get("rule", 0.0)}
                       for method in PEPITA_METHODS} for seed in seeds}
        refs = {seed: {field: cell[seed, reference][field] for field in fields} for seed in seeds}
        candidate = PEPITA_METHODS[-1]
        comparisons = {}
        for method in PEPITA_METHODS[:-1]:
            comparable = {seed for seed in seeds if all(cell[seed, name]["status"] == "ok" and
                          cell[seed, name]["steps_applied"] == cell[seed, name]["steps_requested"]
                          for name in (candidate, method))}
            comparisons[method] = _paired_deltas(
                {seed: cell[seed, candidate]["loss"] if seed in comparable else None for seed in seeds},
                {seed: cell[seed, method]["loss"] if seed in comparable else None for seed in seeds},
            )
        panels[scenario] = {"forward_only_per_seed": pure, "backprop_reference": refs,
                            "fitted_vs_baselines_at_equal_budget": comparisons}
    return {"panels": panels, "fit_cost": {"wall_seconds": report["fit"]["seconds"], **report["fit"]["budget"]},
            "dev_wall_seconds": report["dev"]["seconds"],
            "dev_cost_by_method": {method: trial["budget"] for method, trial in report["dev"]["by_method"].items()}}, gates


def _pepita_witnesses_phases(row):
    events = row["runtime_forward_budget"]["events"]
    observed = [(event["phase"], event["step"], event["kind"]) for event in events]
    heldout = ("eval", None, "target")
    step_kinds = ("target", "target", "rule") if row["method"] in PEPITA_METHODS else ("target",)
    expected = [("step", step, kind) for step in range(row["steps_attempted"]) for kind in step_kinds]
    return observed == [heldout, *expected, heldout]


def _layer_diagnostic_valid(blocks):
    from research_rl.forward_only.guards import check_cosines

    layers = {"hidden_cosine": "hidden_combined", "output_cosine": "output"}
    for name in (*layers.values(), "hidden_one", "hidden_two"):
        if name not in blocks:
            raise ProtocolError(f"缺少独立层诊断 {name}")
    for hidden in ("hidden_combined", "hidden_one", "hidden_two"):
        check_cosines({"hidden_cosine": blocks[hidden]["cosine"], "hidden_cosine_status": blocks[hidden]["status"],
                       "output_cosine": blocks["output"]["cosine"], "output_cosine_status": blocks["output"]["status"]})
    return True


def _summarize_grad(report, seeds, _quick):
    rows = report["runs"]
    cases = ("unseen_iid", "fresh_downstream", "hidden_2x")
    steps = report["protocol"]["formal_steps"]
    main_count = (2 * report["protocol"]["k"] + 1) * steps
    diagnostics = report["diagnostics"]
    diag_checkpoints = sum(len(row["checkpoints"]) for row in diagnostics["runs"])
    gates = {
        "coverage": _gate(Counter((row["seed"], row["case"], row["method"]) for row in rows)
                          == Counter(product(seeds, cases, GRAD_METHODS))),
        "frozen_actual_inputs_and_parameters": _gate(
            report["audit"]["content_partitions_disjoint_by_seed_teacher_theta_downstream_and_inputs"]
            and report["audit"]["frozen_material_rechecked_after_diagnostics"]
            and report["audit"]["initial_theta_batch_and_reference_paired"]),
        "matched_dev_candidate_counts": _gate(report["dev"]["candidates_per_method"] > 0 and all(
            len(report["dev"]["candidates"][method]) == report["dev"]["candidates_per_method"] for method in GRAD_METHODS)),
        "formal_zero_backprop_and_observed_budget": _gate(_clean_guard(report["audit"]["formal_zero_backprop"])
            and report["protocol"]["formal_backprop_count"] == 0 and all(
                _budget_matches(row["budget"], main=main_count, proposal=steps, evaluation=2)
                and row["budget"]["phase_step_verified"]
                and [event["phase"] for event in row["budget"]["events"] if event["kind"] == "evaluation"]
                    == ["evaluation_initial", "evaluation_final"]
                and row["orthogonal_qr_calls"] == (0 if row["method"] == GRAD_METHODS[0] else steps) for row in rows)),
        "learned_kernel_and_history_provenance": _gate(all(_grad_internal_audit(row, steps) for row in rows)),
        "isolated_fit_and_diagnostic_backprop": _gate(
            diagnostics["private_clone_storage"]
            and diagnostics["forward_count"] == diagnostics["backprop_count"] == diag_checkpoints
            and report["fit"]["forward_count"] == report["fit"]["backprop_count"] == len(report["fit"]["fit_records"])
            and _clean_guard(report["dev"]["guard"])),
        "independent_layer_diagnostics": _gate(all(
            diag["checkpoints"] and all(_layer_diagnostic_valid(blocks)
                for checkpoint in diag["checkpoints"]
                for blocks in (checkpoint["estimate"], checkpoint["proposal_first_direction"], checkpoint["structured_prior"])
                if blocks is not None) for diag in report["diagnostics"]["runs"])),
    }
    comparisons = {}
    per_seed = {}
    fields = ("final_nll", "initial_nll", "orthogonal_qr_calls", "proposal_seconds", "qr_seconds", "learned_map_seconds")
    for case in cases:
        cell = {(row["seed"], row["method"]): row for row in rows if row["case"] == case}
        per_seed[case] = {seed: {method: {**{field: cell[seed, method][field] for field in fields},
                         "observed": cell[seed, method]["budget"]["observed"],
                         "learned_kernel_calls": cell[seed, method]["budget"]["learned_map"]["observed"]}
                         for method in GRAD_METHODS} for seed in seeds}
        final = {method: {seed: cell[seed, method]["final_nll"] for seed in seeds} for method in GRAD_METHODS}
        comparisons[case] = {method: _paired_deltas(final[GRAD_METHODS[-1]], final[method]) for method in GRAD_METHODS[:-1]}
    dev_cost = {}
    for method in GRAD_METHODS:
        trials = [row for candidate in report["dev"]["candidates"][method] for row in candidate["runs"]]
        dev_cost[method] = {"rollouts": len(trials), "observed_calls": dict(sum(
            (Counter(row["budget"]["observed"]) for row in trials), Counter())),
            "rollout_seconds": sum(row["runtime_seconds"] for row in trials),
            "qr_seconds": sum(row["qr_seconds"] for row in trials),
            "learned_map_calls": sum(row["budget"]["learned_map"]["observed"] for row in trials),
            "learned_map_seconds": sum(row["learned_map_seconds"] for row in trials)}
    return {"forward_only_per_seed": per_seed, "learned_vs_baselines_at_equal_budget": comparisons,
            "per_case_layer_cosines_and_losses": report["summary"],
            "fit_cost": {key: report["fit"][key] for key in ("forward_count", "backprop_count", "total_seconds")},
            "dev_cost_by_method": dev_cost, "dev_wall_seconds": report["runtime"]["dev_seconds"],
            "post_optimization_diagnostic_cost": {key: report["diagnostics"][key]
                for key in ("phase", "forward_count", "backprop_count", "runtime_seconds")}}, gates


def _grad_internal_audit(row, steps):
    expected = steps if row["method"] == GRAD_METHODS[-1] else 0
    kernel = row["budget"]["learned_map"]
    history = row["history_provenance"]
    return (kernel["observed"] == kernel["expected"] == len(kernel["events"]) == expected
            and all(event["kind"] == "learned_map" and event["ok"] for event in kernel["events"])
            and history["verified"] and history["runner_issued_states"] == steps + 1
            and history["verified_proposal_reads"] == steps and history["verified_learned_map_reads"] == expected
            and history["final_history_sha256"] == row["final_history_hash"])


def _summarize_weight(report, seeds, quick):
    rows = report["formal_rows"]
    families = ("in_distribution", "ood_output_sign_flip", "ood_input_mix_and_label_map")
    reference = "backprop_finetune_reference"
    calls = report["budget"]["search_forwards_per_method_task"]
    tasks_per_cell = 1 if quick else 4
    gates = {
        "coverage": _gate(Counter((row["seed"], row["family"], row["task_index"], row["method"]) for row in rows)
                          == Counter(product(seeds, families, range(tasks_per_cell), (*WEIGHT_METHODS, reference)))),
        "frozen_actual_inputs_and_parameters": _gate(report["audit"]["status"] == "passed"
            and report["audit"]["fit_teacher_or_init_candidate_overlaps"] == 0),
        "actual_ood_family_transformations": _gate(report["audit"]["formal_family_replay"]["status"] == "passed"
            and report["audit"]["formal_family_replay"]["tasks_by_family"] == dict.fromkeys(families, tasks_per_cell * len(seeds))
            and _budget_matches(report["audit"]["formal_family_replay"]["reference_forward"],
                                reference_teacher=8 * tasks_per_cell * len(seeds))),
        "matched_dev_candidate_counts": _gate(report["dev"]["candidates_per_method"] > 0 and all(
            len(report["dev"]["methods"][method]["candidates"]) == report["dev"]["candidates_per_method"]
            for method in (*WEIGHT_METHODS, reference))),
        "formal_zero_backprop_and_observed_budget": _gate(all(
            row["backward_calls"] == 0 and _clean_guard(
                row["zero_backprop"], require_tracked_tensors=row["method"] in WEIGHT_METHODS[-2:],
            )
            and row["effective_search_forward_evals"] == calls
            and _budget_matches(row["search_forward"], target=calls - int(row["method"] in WEIGHT_METHODS[-2:]),
                                proposer=int(row["method"] in WEIGHT_METHODS[-2:]))
            and row["distinct_candidate_evals"] == calls - int(row["method"] in WEIGHT_METHODS[-2:])
            for row in rows if row["method"] in WEIGHT_METHODS)),
        "isolated_query_and_nested_proposer_observation": _gate(all(
            _weight_evaluation_audit(row) for row in rows if row["method"] in WEIGHT_METHODS)),
        "target_execution_matches_dispatch_and_query_by_phase": _gate(all(
            _weight_target_execution_matches(row["search_forward"], row["search_target_execution"],
                                             "target", candidate_ordinals=True)
            and _weight_target_execution_matches(row["query_forward"], row["query_target_execution"], "query")
            for row in rows)),
    }
    comparisons = {}
    per_seed = {}
    refs = {}
    for family in families:
        cell = {seed: report["by_seed_and_family"][str(seed)][family] for seed in seeds}
        per_seed[family] = {}
        for seed, summaries in cell.items():
            per_seed[family][seed] = {}
            for method in WEIGHT_METHODS:
                method_rows = [row for row in rows if (row["seed"], row["family"], row["method"]) == (seed, family, method)]
                per_seed[family][seed][method] = {
                    **summaries[method],
                    "observed_search_forwards": dict(sum(
                        (Counter(row["search_forward"]["observed"]) for row in method_rows), Counter(),
                    )),
                    "search_seconds": sum(row["search_seconds"] for row in method_rows),
                    "proposer_network_seconds": sum(row["proposer_network_forward"]["seconds"]["proposer_network"]
                                                     for row in method_rows if row["proposer_network_forward"]),
                }
        refs[family] = {seed: summary[reference] for seed, summary in cell.items()}
        mse = {method: {seed: cell[seed][method]["mean_query_mse"] for seed in seeds} for method in WEIGHT_METHODS}
        comparisons[family] = {method: {baseline: _paired_deltas(mse[method], mse[baseline])
                                        for baseline in WEIGHT_METHODS[:3]} for method in WEIGHT_METHODS[-2:]}
    fit_keys = ("optimizer_steps", "backward_calls", "teacher_label_forward_evals", "wall_seconds",
                "outer_wall_seconds_including_fit_data_and_audits")
    dev_keys = ("target_forward_evals", "proposer_forward_evals", "proposer_network_forward_evals",
                "heldout_query_evals", "backward_calls", "wall_seconds")
    dev_costs = {method: {key: sum(candidate[key] for candidate in trial["candidates"]) for key in dev_keys}
                 for method, trial in report["dev"]["methods"].items()}
    return {"forward_only_per_seed": per_seed, "backprop_reference": refs,
            "trained_vs_scratch_at_equal_budget": comparisons, "paired_refinement_and_ood": report["paired_transfer"],
            "fit_cost": {**{key: report["fit"][key] for key in fit_keys},
                         "observed_proposer_fit": report["fit"]["fit_calls"]["observed"],
                         "observed_proposer_calibration": report["fit"]["residual_calibration_calls"]["observed"]},
            "dev_cost_by_method": dev_costs,
            "dev_wall_seconds": report["dev"]["wall_seconds_including_dev_data_and_audits"]}, gates


def _weight_evaluation_audit(row):
    if not (_clean_guard(row["query_zero_backprop"]) and _budget_matches(row["query_forward"], query=1)):
        return False
    network = row["proposer_network_forward"]
    layers = row["proposer_network_layers_forward"]
    if row["method"] in WEIGHT_METHODS[-2:]:
        if (layers["observed"] != dict.fromkeys(PROPOSER_LAYERS, 1)
                or tuple(event["kind"] for event in layers["events"]) != PROPOSER_LAYERS
                or not all(event["ok"] for event in layers["events"])
                or network["observed"] != {"proposer_network": 1} or len(network["events"]) != 1
                or not network["events"][0]["ok"] or network["events"][0]["kind"] != "proposer_network"):
            return False
    elif network is not None or layers is not None:
        return False
    diagnostic = row["pre_refinement_query_diagnostic"]
    if row["method"] != WEIGHT_METHODS[-1]:
        return diagnostic is None
    if diagnostic["effective_forward_evals"] == 1:
        return (_clean_guard(diagnostic["zero_backprop"])
                and _budget_matches(diagnostic["forward"], query_before_refinement=1)
                and _weight_target_execution_matches(diagnostic["forward"], diagnostic["target_execution"],
                                                     "query_before_refinement"))
    return (diagnostic["effective_forward_evals"] == 0 and diagnostic["forward"] is None
            and diagnostic["zero_backprop"] is None and diagnostic["target_execution"] is None
            and diagnostic["weights_sha256"] == row["selected_candidate_sha256"])


def _findings(conclusions):
    observations = {}
    if "zo" in conclusions:
        strongest = observations["zo_fitted_vs_strongest_baseline"] = {}
        for label, panel in conclusions["zo"]["panels"].items():
            strongest[label] = {}
            for split in ("old_nll", "new_nll"):
                valid = [(name, pair[split]) for name, pair in panel["fitted_vs_baselines_at_equal_budget"].items()
                         if pair[split]["mean_delta_all_seeds"] is not None]
                if valid:
                    method, paired = max(valid, key=lambda trial: trial[1]["mean_delta_all_seeds"])
                    strongest[label][split] = {"baseline": method, **paired}
    if "pepita" in conclusions:
        observations["pepita_fitted_vs_vanilla"] = {
            scenario: panel["fitted_vs_baselines_at_equal_budget"]["pepita_vanilla"]
            for scenario, panel in conclusions["pepita"]["panels"].items()
        }
    if "grad_search" in conclusions:
        grad = conclusions["grad_search"]
        observations["gradient_search_loss_and_initial_cosines"] = {
            case: {
                "learned_minus_orthogonal_nll": grad["learned_vs_baselines_at_equal_budget"][case]["orthogonal_random_k"],
                **{method: {layer: grad["per_case_layer_cosines_and_losses"][case][method]
                                    ["same_theta_initial_estimate_cosines"][layer]
                            for layer in ("hidden_combined", "output")}
                   for method in ("orthogonal_random_k", "learned_grad_searcher")},
            }
            for case in grad["forward_only_per_seed"]
        }
    if "weight_search" in conclusions:
        observations["weight_search_transfer"] = conclusions["weight_search"]["paired_refinement_and_ood"]
    return observations


def summarize(tracks, seeds, *, quick):
    handlers = {"zo": _summarize_zo, "pepita": _summarize_pepita,
                "grad_search": _summarize_grad, "weight_search": _summarize_weight}
    allowed_status = {"ok", "completed", "completed_with_failed_trials", "stress_not_qualified"}
    gates = {}
    conclusions = {"scope": "快速烟测" if quick else "合成任务 CPU 基准", "seeds": list(seeds),
                   "comparison_rule": "损失差值为候选减基线，负值表示候选损失更低。等预算比较仅使用各自预算完整或合约通过的数据。"}
    for name, report in tracks.items():
        status = report.get("status")
        gates[f"{name}_runner"] = _gate(status in allowed_status, status)
        if status not in allowed_status:
            continue
        try:
            conclusions[name], track_gates = handlers[name](report, seeds, quick)
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            gates[f"{name}_summary"] = _gate(False, f"{type(error).__name__}: {error}")
        else:
            gates.update({f"{name}_{key}": value for key, value in track_gates.items()})
    conclusions["key_findings"] = _findings(conclusions)
    return conclusions, gates


def main(argv=None):
    clock_start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="运行减小预算的烟测")
    parser.add_argument("--seeds", type=parse_seeds, default=OFFICIAL_SEEDS)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    official = not args.quick and args.seeds == OFFICIAL_SEEDS
    try:
        destination = validate_output(args.out, official=official)
        history = historical_snapshot()
        changed = [path for path, expected in HISTORICAL_SHA256.items() if history[path] != expected]
        if changed:
            raise ProtocolError(f"历史结果的运行前 SHA256 不符 {', '.join(changed)}")
        os.environ.update(dict.fromkeys(THREAD_ENV, "1"))
        sys.path.insert(0, str(ROOT))
        report = _run(args, destination, official, history, clock_start)
        write_report(args.out, destination, report, official=official)
    except (OSError, ProtocolError, ValueError) as error:
        parser.exit(1, f"基准失败：{error}\n")
    print(f"结果 {destination}，写入结束于 {perf_counter() - clock_start:.3f} 秒", flush=True)
    for name, gate in report["gates"].items():
        if name != "all_passed" and gate["pass"] is False:
            print(f"门禁失败 {name} {gate.get('detail', '')}".rstrip(), file=sys.stderr)
    return 0 if report["gates"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
