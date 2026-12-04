"""Run the CPU stabilizer and UFR experiments and save their audit evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
import shlex
from statistics import fmean
import sys
import tempfile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_OUTPUT = ROOT / "runs/stabilizer_ufr/results.json"
OFFICIAL_SEEDS = (0, 1, 2)
FORMAL_TIME_LIMIT_SECONDS = 120
HISTORICAL_SHA256 = {
    "runs/core_algo_suite/results.json": "5cea2298b265f3dba88c094b4909415449ea8daacf39c32c2a7ad62c6328e247",
    "runs/efficient_train/results.json": "bd8f4fac99861f74d3d46e4c6244652a039d5b62954961550d74b71c4e0930fd",
    "runs/fast_matmul/results.json": "2d00ca3112495995a27c298f7cfce556a0414f83cfd9d9639d4723ce97dd7297",
    "runs/learned_lowmem_optim/results.json": "18e28d183e85c979a1c1e9d3add48dfbd8dffdd1d23e73948fbbe15f82e3f5a3",
    "runs/se_minimal/se_benchmark_results.json": "e3c1d5f2cd6f78f05ab795873a1f2fd650f74c786f78815d4728297df547aa55",
    "runs/synthesis_v2/results.json": "4f65f9eafe7b2d47b23d3ac59b97804293a02eb64c7dfaaded8d8ad4f99b1bd1",
    "runs/v2_followup/results.json": "a5d644a926796573f41928e3e7ee4ad61211ee92c5390445520bc895d46814bc",
    "runs/v3_bio_transfer/results.json": "839d7217c39c58208704d52c820f4de2c9ca0a8809550d5504fe00e5174877ed",
}
THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
SCALAR_METHODS = ("fer_standard_relu", "ufr_factored_arch", "ufr_reg_or_distilled")
MULTIFACTOR_METHODS = ("fer_standard_mlp", "ufr_factorized_mlp", "ufr_distilled_mlp")
STABILIZER_ENGINES = ("adafactor", "muon_adamw")
STABILIZER_SCENARIOS = ("clean_normal_lr", "aggressive_high_lr", "heterogeneous_spike")
STABILIZER_MODELS = ("2x64", "4x128")
STABILIZER_METHODS = (
    "bare", "global_grad_clip", "autoclip_ema", "linear_64b_predictor", "layerwise_neural_stabilizer",
)


class GateFailure(RuntimeError):
    """A benchmark protocol requirement was violated."""


def parse_seeds(value):
    try:
        seeds = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("seeds must be distinct nonnegative integers")
    return seeds


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_gate(root=ROOT):
    rows = {}
    for relative_path, expected in HISTORICAL_SHA256.items():
        path = root / relative_path
        actual = _sha256(path) if path.is_file() else None
        rows[relative_path] = {
            "expected_sha256": expected,
            "actual_sha256": actual,
            "pass": actual == expected,
        }
    return {"pass": all(row["pass"] for row in rows.values()), "files": rows}


def require_history(stage):
    check = historical_gate()
    if not check["pass"]:
        changed = ", ".join(path for path, row in check["files"].items() if not row["pass"])
        raise GateFailure(f"historical results changed {stage}: {changed}")
    return check


def _validate_output(destination, *, official):
    for relative_path in HISTORICAL_SHA256:
        protected = ROOT / relative_path
        if destination == protected.resolve() or (
            destination.exists() and protected.exists() and destination.samefile(protected)
        ):
            raise GateFailure(f"output is a protected historical result: {relative_path}")
    if destination == OFFICIAL_OUTPUT.resolve() and not official:
        raise GateFailure("the official output requires the CPU formal profile and seeds 0,1,2")


def _write_json(destination, report):
    contents = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(contents)
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _source_fingerprints():
    sources = [Path(__file__), ROOT / "tests/research_rl/test_stabilizer_and_ufr.py"]
    sources.extend(sorted((ROOT / "research_rl/next_experiments").glob("*.py")))
    sources.extend(ROOT / "research_rl/optim_lab" / name for name in (
        "lm_tasks.py", "memory_audit.py", "loss_predictor_opt.py",
    ))
    return {str(path.relative_to(ROOT)): _sha256(path) for path in sources}


def _require(condition, message):
    if not condition:
        raise GateFailure(message)


def _seed_coverage(rows, seeds, label):
    _require(sorted(row["seed"] for row in rows) == sorted(seeds), f"{label} seed coverage is incomplete")


def _stabilizer_comparisons(cells):
    rows = []
    for (model, engine, scenario), methods in cells.items():
        baseline = methods["autoclip_ema"]
        for method in STABILIZER_METHODS:
            scores = {}
            for metric in ("old_nll", "new_nll"):
                per_seed = {}
                for seed, row in methods[method].items():
                    candidate, auto = row["metrics"]["final"][metric], baseline[seed]["metrics"]["final"][metric]
                    per_seed[str(seed)] = candidate - auto if candidate is not None and auto is not None else None
                values = [value for value in per_seed.values() if value is not None]
                mean = fmean(values) if len(values) == len(per_seed) else None
                scores[metric] = {
                    "per_seed_delta": per_seed,
                    "mean_delta": mean,
                    "wins": sum(value < 0 for value in values),
                    "ties": sum(value == 0 for value in values),
                    "losses": sum(value > 0 for value in values),
                    "nonfinite_pairs": len(per_seed) - len(values),
                    "result_by_mean": ("incomplete" if mean is None else "win" if mean < 0
                                       else "loss" if mean > 0 else "tie"),
                }
            rows.append({"model": model, "engine": engine, "scenario": scenario, "method": method, **scores})
    return rows


def _bare_pressure_metrics(trial):
    metrics = trial["metrics"]
    report = {
        "nominal_lr": trial["nominal_lr"],
        "optimizer_updates": trial["optimizer_updates"],
        "final_old_nll": metrics["final"]["old_nll"],
        "final_new_nll": metrics["final"]["new_nll"],
        "nonfinite": metrics["nonfinite"],
        "severe_nll_regression": metrics["severe_nll_regression"],
        "loss_jump_p90": metrics["training_loss_oscillation_p90"],
    }
    if trial["engine"] == "adafactor":
        rate, steps = report["nominal_lr"], report["optimizer_updates"]
        report["native_rho_from_schedule"] = {
            "first_update": min(rate, 1.0) if steps else None,
            "last_update": min(rate, steps**-0.5) if steps else None,
            "capped_updates": sum(step**-0.5 < rate for step in range(1, steps + 1)),
        }
    return report


def _formal_high_lr_stress(trials):
    from research_rl.next_experiments.stabilizer_experiment import OSCILLATION_EXCESS, _high_lr_signal

    bare = defaultdict(dict)
    for trial in trials:
        if trial["method"] == "bare" and trial["scenario"] in ("clean_normal_lr", "aggressive_high_lr"):
            bare[trial["model"], trial["engine"], trial["seed"]][trial["scenario"]] = trial

    rows, nominal_only = [], []
    for (model, engine, seed), arms in sorted(bare.items()):
        clean, high = arms["clean_normal_lr"], arms["aggressive_high_lr"]
        signal = _high_lr_signal(high, clean)
        identity = {"model": model, "engine": engine, "seed": seed}
        rows.append({
            **identity,
            "qualified": signal["qualifies"],
            "objective_delta_wrt_clean": signal["delta_dev_objective"],
            "loss_jump_p90_delta": signal["extra_loss_jump_p90"],
            "clean_bare": _bare_pressure_metrics(clean),
            "high_lr_bare": _bare_pressure_metrics(high),
        })
        if not signal["qualifies"]:
            nominal_only.append(identity)

    nominal_only_note = None
    if nominal_only:
        engine_names = {"adafactor": "Adafactor", "muon_adamw": "Muon+AdamW"}
        labels = "、".join(f"{row['model'].replace('x', '×')} {engine_names[row['engine']]} 种子 {row['seed']}"
                          for row in nominal_only)
        nominal_only_note = f"{labels} 的高 LR 仅按名义配置解释，按冻结判据尚未证实实效压力。"
        if any(row["engine"] == "adafactor" for row in nominal_only):
            nominal_only_note += "这些配对中的 Adafactor 步长系数仍受原生 ρ_t = min(lr, t^(-1/2)) 封顶。"
    return {
        "report_only": True,
        "qualifies_if_any": [
            "high_lr_nonfinite",
            "high_lr_severe_nll_regression",
            f"objective_delta_wrt_clean >= {OSCILLATION_EXCESS:.2f}",
            f"loss_jump_p90_delta >= {OSCILLATION_EXCESS:.2f} and high_lr_p90 >= 1.30 * clean_p90",
        ],
        "total_pairs": len(rows),
        "qualified_pairs": len(rows) - len(nominal_only),
        "nominal_only_pairs": nominal_only,
        "nominal_only_note": nominal_only_note,
        "per_pair": rows,
    }


def _stabilizer_summary(experiment, seeds):
    trials = experiment["formal"]
    fsd = experiment["fsd_momentum"]
    failed = [name for name, passed in experiment["gates"].items() if name != "passed" and not passed]
    _require(experiment["gates"]["passed"], f"stabilizer production gates failed: {', '.join(failed)}")
    keys = [(row["model"], row["engine"], row["scenario"], row["method"], row["seed"]) for row in trials]
    expected = set(product(STABILIZER_MODELS, STABILIZER_ENGINES, STABILIZER_SCENARIOS, STABILIZER_METHODS, seeds))
    _require(len(keys) == len(expected) and set(keys) == expected, "stabilizer trial coverage is incomplete")
    fit_steps = experiment["fit"]["fitting_steps_per_engine"]
    fit_and_development_seeds = {experiment["fit"]["seed"], experiment["development"]["seed"]}
    _require(len(fit_and_development_seeds) == 2 and not fit_and_development_seeds.intersection(seeds),
             "stabilizer evaluation seeds overlap fitting or development seeds")
    model_config = experiment["config"]["models"]["4x128"]
    _require((model_config["layers"], model_config["dim"]) == (4, 128), "cross-size trials omitted the 4×128 model")
    cells = defaultdict(lambda: defaultdict(dict))
    realized = set()
    for row in trials:
        _require(row["model_seed"] == row["seed"], "stabilizer trial did not use its sealed evaluation model seed")
        realized.add((row["model"], row["planned_steps"]))
        cells[(row["model"], row["engine"], row["scenario"])][row["method"]][row["seed"]] = row

    fsd_keys = [(row["seed"], row["lr_multiplier"]) for row in fsd["rows"]]
    _require(fsd["engine"] == "muon_adamw" and len(fsd_keys) == len(seeds) * 3
             and set(fsd_keys) == set(product(seeds, (1.0, 2.0, 4.0))), "FSD pair coverage is incomplete")
    for row in fsd["rows"]:
        _require(row["paired_inputs_and_scales"] and row["pre"]["optimizer_updates"] > 0
                 and row["post"]["optimizer_updates"] > 0,
                 "FSD arms lack paired real updates at their assigned positions")
        pre, post = row["pre"]["train_trace"], row["post"]["train_trace"]
        _require(any(left["effective_group_lrs"] != right["effective_group_lrs"]
                     for left, right in zip(pre, post, strict=True)), "FSD paired steps never applied different update rates")

    comparisons = _stabilizer_comparisons(cells)
    neural_rows = [row for row in comparisons if row["method"] == "layerwise_neural_stabilizer"]
    gate = {
        "pass": True,
        "actual_trials": len(trials),
        "fully_executed_trials": sum(row["executed_steps"] == row["planned_steps"] for row in trials),
        "engine_count": len(STABILIZER_ENGINES),
        "model_count": len(STABILIZER_MODELS),
        "scenario_count": len(STABILIZER_SCENARIOS),
        "strategy_count": len(STABILIZER_METHODS),
        "model_and_planned_step_counts": sorted(realized),
        "fitting_steps": fit_steps,
        "fsd_pairs": len(fsd_keys),
        "fsd_real_arms": 2 * len(fsd_keys),
    }
    conclusions = {
        "criterion": "逐工况和 OOD 尺寸对同种子终点 NLL 做配对，统计差使用策略减 AutoClip EMA，负值为胜。",
        "formal_high_lr_stress": _formal_high_lr_stress(trials),
        "neural_vs_autoclip_by_mean_cell": {
            metric: {status: sum(row[metric]["result_by_mean"] == status for row in neural_rows)
                     for status in ("win", "tie", "loss", "incomplete")}
            for metric in ("old_nll", "new_nll")
        },
        "comparisons_against_autoclip_by_cell": comparisons,
    }
    return {"stabilizer_coverage_and_production_gates": gate}, conclusions


def _ufr_summary(scalar, multi, seeds):
    scalar_rows, multi_rows = scalar["per_seed"], multi["seeds"]
    _seed_coverage(scalar_rows, seeds, "scalar UFR")
    _seed_coverage(multi_rows, seeds, "multifactor UFR")
    _require(scalar["gates"]["passed"] and multi["gates"]["passed"], "a UFR production gate failed")

    scalar_scores = informed_scores = multi_scores = multi_ablations = 0
    for row in scalar_rows:
        _require(set(row["methods"]) == set(SCALAR_METHODS), "scalar UFR method coverage is incomplete")
        for method in row["methods"].values():
            for target in ("compatible", "incompatible"):
                _require(all(math.isfinite(method[target][measure]) for measure in
                             ("full_domain_mse", "positive_mse", "negative_mse")),
                         "scalar UFR has an invalid held-out score")
                scalar_scores += 1
            informed = method["informed_asymmetric"]
            _require(all(math.isfinite(informed[measure]) for measure in
                         ("full_domain_mse", "positive_mse", "negative_mse")),
                     "scalar UFR has an invalid informed-asymmetric held-out score")
            informed_scores += 1

    for row in multi_rows:
        _require(set(row["regimes"]) == {"compatible", "cross_factor"}, "multifactor UFR regime coverage is incomplete")
        for regime in row["regimes"].values():
            _require(set(regime["methods"]) == set(MULTIFACTOR_METHODS),
                     "multifactor UFR method coverage is incomplete")
            for arm in (*regime["methods"].values(), regime["slot_preserved_ablation"]):
                _require(arm["norm"]["passed"] and 0 <= arm["metrics"]["factor1_target_accuracy"] <= 1,
                         "multifactor UFR has an invalid held-out score or edit norm")
            multi_scores += len(regime["methods"])
            multi_ablations += 1

    scalar_summary = {}
    for name in SCALAR_METHODS:
        rows = [row["methods"][name] for row in scalar_rows]
        scalar_summary[name] = {
            "mean_initial_full_domain_mse": fmean(row["sealed_initial"]["full_domain_mse"] for row in rows),
            "observed_final_l2_by_seed": [row["edit"]["delta_l2"] for row in rows],
            "observed_edit_steps_by_seed": [row["edit"]["steps"] for row in rows],
        }
        for target in ("compatible", "incompatible", "informed_asymmetric"):
            scalar_summary[name][target] = {
                measure: fmean(row[target][measure] for row in rows)
                for measure in ("full_domain_mse", "positive_mse", "negative_mse")
            }
    multi_summary = multi["summary"]
    best_scalar = {}
    for target in ("compatible", "incompatible"):
        values = {name: scalar_summary[name][target]["negative_mse"] for name in SCALAR_METHODS}
        best_scalar[target] = [name for name, value in values.items() if value == min(values.values())]
    best_multi = {}
    for regime in ("compatible", "cross_factor"):
        values = {name: multi_summary[regime][name]["factor1_target_accuracy"] for name in MULTIFACTOR_METHODS}
        best_multi[regime] = [name for name, value in values.items() if value == max(values.values())]
    notes = {
        "absolute_value": {
            "mean_scores_by_method": scalar_summary,
            "methods_with_lowest_mean_negative_mse_by_target": best_scalar,
            "mean_even_full_domain_mse_floor_on_informed_pairs":
                fmean(row["informed_even_full_domain_mse_floor"] for row in scalar_rows),
            "identification_limit": scalar["protocol"]["identification_limit"],
        },
        "multifactor": {
            "methods_with_highest_mean_heldout_factor1_accuracy_by_regime": best_multi,
            "cross_factor_slot_preserved_ablation_mean_heldout_factor1_accuracy":
                multi_summary["cross_factor"]["slot_preserved_ablation"]["factor1_target_accuracy"],
        },
    }
    gates = {
        "pass": True,
        "absolute_value_positive_only_real_edits": len(scalar_rows) * len(SCALAR_METHODS),
        "absolute_value_positive_only_target_scores": scalar_scores,
        "absolute_value_informed_real_edits_and_target_scores": informed_scores,
        "multifactor_real_edits_and_target_scores": multi_scores,
        "multifactor_slot_preserved_ablation_edits_and_scores": multi_ablations,
        "absolute_value_equal_observed_final_l2": scalar["gates"]["equal_observed_final_l2_for_all_seeds"],
    }
    return gates, notes


def _summarize(results, seeds, *, quick):
    ufr_gate, ufr_conclusions = _ufr_summary(results["ufr_scalar"], results["ufr_multifactor"], seeds)
    stab_gates, stab_conclusions = _stabilizer_summary(results["neural_stabilizer"], seeds)
    return (
        {"ufr_coverage_and_production_gates": ufr_gate, **stab_gates},
        {
            "scope": "非正式烟测" if quick else "封存合成数据的正式 CPU 实验",
            "neural_stabilizer": stab_conclusions,
            "ufr_editability": ufr_conclusions,
        },
    )


def _run(args, destination, official, history_before, clock_start):
    import numpy as np
    import torch

    from research_rl.next_experiments.stabilizer_experiment import run_stabilizer
    from research_rl.next_experiments.ufr_editability import run_scalar_ufr
    from research_rl.next_experiments.ufr_multifactor import run_multifactor_ufr

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tracks = {
        "neural_stabilizer": run_stabilizer,
        "ufr_scalar": run_scalar_ufr,
        "ufr_multifactor": run_multifactor_ufr,
    }
    source_before = _source_fingerprints()
    elapsed_by_track = {}
    results = {}
    for name, runner in tracks.items():
        start = perf_counter()
        results[name] = runner(args.seeds, args.device, quick=args.quick)
        elapsed_by_track[name] = perf_counter() - start
        print(f"{name}: {elapsed_by_track[name]:.3f} s", flush=True)

    history_after = require_history("after execution")
    if _source_fingerprints() != source_before:
        raise GateFailure("experiment source files changed during execution")
    run_gates, conclusions = _summarize(results, args.seeds, quick=args.quick)
    high_lr_stress = conclusions["neural_stabilizer"]["formal_high_lr_stress"]
    print(f"bare high-LR pressure: {high_lr_stress['qualified_pairs']}/{high_lr_stress['total_pairs']} qualified (report only)")
    unverified = [
        "真实语料、生产规模模型、更长展开及 CPU 之外的设备尚未验证。",
        "尚未评估统计显著性、额外种子或跨数据集复现。",
        "尚未验证 UFR 对其他规则和语境划分的编辑泛化。",
    ]
    if high_lr_stress["nominal_only_note"]:
        unverified.append(high_lr_stress["nominal_only_note"])
    wall_seconds = perf_counter() - clock_start
    repro = [sys.executable, "-B", str(Path(__file__).relative_to(ROOT)), "--seeds",
             ",".join(map(str, args.seeds)), "--device", args.device, "--out", str(args.out)]
    if args.quick:
        repro.append("--quick")
    report = {
        "meta": {
            "schema_version": 1,
            "profile": "quick" if args.quick else "formal",
            "official_three_seed_run": official,
            "seeds": list(args.seeds),
            "device": args.device,
            "processor": platform.processor(),
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "python_no_bytecode": sys.dont_write_bytecode,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "source_sha256": source_before,
            "reproduction_command_from_project_root": shlex.join(repro),
            "track_wall_seconds": elapsed_by_track,
            "wall_seconds_through_checks": wall_seconds,
        },
        "gates": {
            "historical_results_sha256": {
                "pass": history_before["pass"] and history_after["pass"],
                "count": len(HISTORICAL_SHA256),
                "before": history_before["files"],
                "after": history_after["files"],
            },
            "source_sha256_unchanged_during_execution": {"pass": True},
            "formal_wall_time": {
                "pass": wall_seconds < FORMAL_TIME_LIMIT_SECONDS if official else None,
                "applicable": official,
                "limit_seconds_exclusive": FORMAL_TIME_LIMIT_SECONDS,
                "measured_seconds": wall_seconds,
            },
            **run_gates,
        },
        "exp_neural_stabilizer": results["neural_stabilizer"],
        "exp_ufr_editability": {
            "absolute_value": results["ufr_scalar"],
            "multifactor": results["ufr_multifactor"],
        },
        "conclusions": conclusions,
        "unverified_items": unverified,
    }
    _write_json(destination, report)
    print(f"{report['meta']['profile']} report: {destination} ({wall_seconds:.3f} s through checks)")


def main(argv=None):
    clock_start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default=OFFICIAL_SEEDS)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="run a nonformal, reduced-budget smoke test")
    args = parser.parse_args(argv)
    official = not args.quick and args.seeds == OFFICIAL_SEEDS
    destination = args.out.resolve()
    try:
        _validate_output(destination, official=official)
        history_before = require_history("before execution")
        os.environ.update(dict.fromkeys(THREAD_ENV, "1"))
        sys.path.insert(0, str(ROOT))
        _run(args, destination, official, history_before, clock_start)
    except GateFailure as error:
        parser.exit(1, f"benchmark gate failure: {error}\n")


if __name__ == "__main__":
    main()
