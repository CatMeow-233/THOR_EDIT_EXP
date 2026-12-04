"""Paired A–G classification ablations with development-only method selection."""

from __future__ import annotations

import hashlib
from statistics import fmean, median
from time import perf_counter

from .tlc_core import (DEVELOPMENT_SEED, REPLAY_BYTES_PER_TASK, TASKS, make_classification_data,
                       run_class_trial, run_production_negatives, tensor_sha256)


_D_METHODS = {"D_binary_1bit": "bit1", "D_int4": "int4", "D_fp16_equal_bytes": "fp16"}
_METHODS = {
    "A": {},
    "B": {"feedback": True},
    "C": {"partitioned": True},
    **{name: {"replay": codec} for name, codec in _D_METHODS.items()},
    "D_fp16": {"replay": "fp16", "replay_equal_rows": True},
    "E": {"feedback": True, "partitioned": True},
}
_SCORE_METRICS = ("old_accuracy", "new_accuracy", "composition_accuracy", "unseen_accuracy")
_DELTA_METRICS = _SCORE_METRICS + ("joint_accuracy", "old_to_new_prediction", "old_to_new_route",
                                  "false_fire_ood", "ood_edit_top1_rate")
_EVAL_SPLITS = ("joint", "composition", "unseen", "ood")


def _choice(metrics):
    return fmean(metrics[name] for name in _SCORE_METRICS), -metrics["false_fire_ood"]


def _select_methods(device, quick):
    variants = {name: _METHODS[name] for name in ("A", "B", "C", *_D_METHODS, "E")}
    variants.update({f"F_{codec}": {**_METHODS["E"], "replay": codec} for codec in _D_METHODS.values()})
    candidates = {}
    for name, config in variants.items():
        row = run_class_trial(DEVELOPMENT_SEED, device=device, quick=quick, split="development", **config)
        candidates[name] = {"config": config, "metrics": row["metrics"], "stored_bytes": row["replay"]["stored_bytes"],
                            "initial_sha256": row["initial_sha256"], "data_sha256": row["data_sha256"],
                            "gates": row["gates"]}
    f_winner = max((f"F_{codec}" for codec in _D_METHODS.values()), key=lambda key: _choice(candidates[key]["metrics"]))
    eligible = ("B", "C", *_D_METHODS, "E", f_winner)
    sparc_winner = max(eligible, key=lambda key: _choice(candidates[key]["metrics"]))
    return {"seed": DEVELOPMENT_SEED, "split": "development", "candidates": candidates,
            "F": f_winner, "G_sparc": sparc_winner, "G_sparc_formal_control": "F" if sparc_winner == f_winner else sparc_winner,
            "F_config": candidates[f_winner]["config"], "G_sparc_config": candidates[sparc_winner]["config"],
            "selection_rule": "Maximize mean old, new, composition and unseen accuracy, then minimize actual OOD expert firing. "
            "Ties preserve candidate order. F compares three fixed-byte replay codecs; G considers B, C, three fixed-byte D variants, E and F."}


def _content_by_role(seed, split, quick):
    data = make_classification_data(seed, split=split, quick=quick)
    groups = {f"{role}/{task}": pair for role in ("train", "calibration") for task, pair in enumerate(data[role])}
    groups.update({role: data[role] for role in _EVAL_SPLITS})
    return {role: {tensor_sha256(row) for row in x.unbind()} for role, (x, _) in groups.items()}


def _isolation(seeds, quick):
    development = _content_by_role(DEVELOPMENT_SEED, "development", quick)
    dev_rows = set().union(*development.values())
    all_sets, per_seed = [development], []
    for seed in seeds:
        formal = _content_by_role(seed, "formal", quick)
        all_sets.append(formal)
        formal_rows = set().union(*formal.values())
        per_seed.append({"seed": seed, "development_feature_rows": len(dev_rows), "formal_feature_rows": len(formal_rows),
                         "development_formal_overlaps": len(dev_rows & formal_rows)})
    internal_overlaps = sum(len(first & second) for groups in all_sets for index, first in enumerate(groups.values())
                            for second in list(groups.values())[index + 1:])
    return {"development_seed": DEVELOPMENT_SEED, "formal": per_seed, "within_split_feature_overlaps": internal_overlaps,
            "pass": not internal_overlaps and not any(row["development_formal_overlaps"] for row in per_seed)}


def _vector_delta(rows, coefficients, names):
    return {metric: fmean(sum(coefficient * trials[name]["metrics"][metric]
                              for coefficient, name in zip(coefficients, names, strict=True)) for trials in rows.values())
            for metric in _DELTA_METRICS}


def _run_learned_trial(seed, device, quick, sparc_config, rote_config, factory):
    build_router = factory(seed, rote_config)
    actual_config = {}

    def build(**kwargs):
        router, state = build_router(**kwargs)
        actual_config.update(method=state.method, T=state.T, lr=state.lr, ema=state.ema)
        return router, state

    row = run_class_trial(seed, device=device, quick=quick, router_factory=build, **sparc_config)
    row["actual_router_config"] = actual_config
    return row


def _matched_training_batches(one, other):
    fields = ("step", "task", "live_batch_sha256", "train_batch_sha256")
    first = [tuple(step[key] for key in fields) for step in one["steps"]]
    second = [tuple(step[key] for key in fields) for step in other["steps"]]
    return bool(first) and first == second


def _timescale_pair(trials, sparc_config, router_configs, scheduled):
    delayed, fast = trials["G"], trials["G_fast_T1"]
    slow_parameters = delayed["router_audit"]
    fast_parameters = fast["router_audit"]
    fixed_config = {**delayed["actual_router_config"], "T": 1}
    return {
        "actual_router_config_matches_except_T": delayed["actual_router_config"] == router_configs["G"]
        and fast["actual_router_config"] == router_configs["G_fast_T1"] == fixed_config,
        "actual_shared_initial_state_and_router_layout": bool(slow_parameters and fast_parameters
            and delayed["initial_full_sha256"] == fast["initial_full_sha256"]
            and all(slow_parameters[0][key] == fast_parameters[0][key] for key in (
                "before_sha256", "router_parameter_count", "actual_parameter_bytes"))),
        "actual_data_batches_and_budget": delayed["data_sha256"] == fast["data_sha256"]
        and delayed["data_rows"] == fast["data_rows"] and _matched_training_batches(delayed, fast),
        "actual_update_schedules": all(len(trials[name]["router_audit"] or ()) == len(trials[name]["steps"])
                                      and scheduled(trials[name], config) for name, config in router_configs.items()),
        "actual_sparc_factors_and_replay_storage": delayed["replay"] == fast["replay"]
        and all(bool(stage["partition_calibration"]) == sparc_config.get("partitioned", False)
                and bool(stage["feedback"].get("active_feedback_nonzero", 0)) == sparc_config.get("feedback", False)
                for arm in (delayed, fast) for stage in arm["stages"]),
    }


def _summary_row(name, rows, config):
    methods = [trials[name] for trials in rows.values()]
    return {"config": config,
            "mean": {metric: fmean(row["metrics"][metric] for row in methods) for metric in methods[0]["metrics"]},
            "mean_delta_vs_A": _vector_delta(rows, (1, -1), (name, "A")),
            "per_seed": [{"seed": seed, "metrics": trials[name]["metrics"], "wall_seconds": trials[name]["wall_seconds"],
                          "step_p50_ms": median(trials[name]["step_seconds"]) * 1000,
                          "stored_bytes": trials[name]["replay"]["stored_bytes"],
                          "replay_entries": trials[name]["replay"]["entries"]} for seed, trials in rows.items()]}


def _compact(trial):
    steps = trial["steps"]
    compact = {key: trial[key] for key in ("metrics", "route", "data_sha256", "initial_sha256", "initial_full_sha256",
                                          "data_rows", "gates", "stages", "inference_label_invariance", "replay",
                                          "execution", "wall_seconds")}
    compact["training_trace"] = {
        key: hashlib.sha256("".join(row[key] for row in steps).encode()).hexdigest()
        for key in ("live_batch_sha256", "train_batch_sha256")}
    compact["training_trace"]["active_expert_write_steps"] = sum(row["active_expert_changed"] for row in steps)
    if trial["router_audit"]:
        audit = trial["router_audit"]
        compact["router_execution"] = {"initial_sha256": audit[0]["before_sha256"], "final_sha256": audit[-1]["after_sha256"],
                                       "config": trial["actual_router_config"],
                                       "parameter_count": audit[0]["router_parameter_count"],
                                       "parameter_bytes": audit[0]["actual_parameter_bytes"],
                                       "commit_steps": [row["step"] for row in audit if row["commit"]],
                                       "buffer_bytes": audit[-1]["actual_buffer_bytes"]}
    return compact


def run_sparc_classification(seeds=(0, 1, 2), device="cpu", *, quick=False, rote_selection=None) -> dict:
    """Run the classification matrix without selecting a configuration on formal outcomes."""
    from .rote_experiment import _PERIODS, _factory, _scheduled, _select

    start = perf_counter()
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("classification requires distinct integer seeds")
    if DEVELOPMENT_SEED in seeds:
        raise ValueError("formal seeds overlap the fixed SPARC development seed")
    if rote_selection is None:
        rote_selection = _select(quick, device)
    if rote_selection.get("dataset_split") != "development" or type(rote_selection.get("development_seed")) is not int:
        raise ValueError("G requires provenance from a ROTE development selection")
    if rote_selection["development_seed"] in seeds:
        raise ValueError("formal seeds overlap the ROTE development seed")
    rote_config = rote_selection["config"]
    if rote_config.get("method") != "timescale" or rote_config.get("T") not in _PERIODS:
        raise ValueError("G requires a delayed timescale selected on development data")
    router_configs = {"G": rote_config, "G_fast_T1": {**rote_config, "T": 1}}
    selection = _select_methods(device, quick)
    selection["G_rote"] = {"development_seed": rote_selection["development_seed"], "config": rote_config,
                           "selection_rule": rote_selection.get("selection_rule")}
    selection["G_fast_T1_control"] = {"sparc": selection["G_sparc"], "config": router_configs["G_fast_T1"],
                                      "rule": "沿用 G 的开发集配置，将路由更新周期固定为 1。"}
    isolation = _isolation(seeds, quick)
    configs = {**_METHODS, "F": selection["F_config"], **dict.fromkeys(router_configs, selection["G_sparc_config"])}
    rows = {}
    for seed in seeds:
        rows[seed] = {name: (_run_learned_trial(seed, device, quick, config, router_configs[name], _factory)
                            if name in router_configs else run_class_trial(seed, device=device, quick=quick, **config))
                      for name, config in configs.items()}

    budget = (TASKS - 1) * REPLAY_BYTES_PER_TASK
    negatives = run_production_negatives(device)
    dev_trials = selection["candidates"].values()
    timescale_pairs = {str(seed): _timescale_pair(trials, selection["G_sparc_config"], router_configs, _scheduled)
                       for seed, trials in rows.items()}
    native_sparc = selection["G_sparc_formal_control"]
    gates = {
        "production_trial_gates": all(all(trial["gates"].values()) for trials in rows.values() for trial in trials.values()),
        "production_negatives_rejected": negatives["pass"],
        "development_formal_actual_content_disjoint": isolation["pass"],
        "development_fixed_candidate_configurations": all(all(row["gates"].values()) for row in dev_trials)
        and len({row["initial_sha256"] for row in dev_trials}) == 1
        and all(row["data_sha256"] == selection["candidates"]["A"]["data_sha256"] for row in dev_trials),
        "paired_actual_data_order_initial_state_and_step_budget": all(
            all(trial["data_sha256"] == trials["A"]["data_sha256"] and trial["initial_sha256"] == trials["A"]["initial_sha256"]
                and trial["data_rows"]["batch_size"] == trials["A"]["data_rows"]["batch_size"]
                and trial["data_rows"]["gradient_steps"] == trials["A"]["data_rows"]["gradient_steps"]
                and trial["data_rows"]["new"] + trial["data_rows"]["replay"] == trials["A"]["data_rows"]["new"]
                for trial in trials.values()) for trials in rows.values()),
        "matched_live_batch_order_and_G_replay_draws": all(
            all(group[0]["live_batch_sha256"] == group[1]["live_batch_sha256"] for name in configs for group in zip(
                trials[name]["steps"], trials["D_binary_1bit" if configs[name].get("replay") else "A"]["steps"], strict=True))
            and all(_matched_training_batches(trials[name], trials[native_sparc]) for name in router_configs)
            for trials in rows.values()),
        "matched_crest_route_visibility": all(all(
            [stage["crest"] for stage in trial["stages"]] == [stage["crest"] for stage in trials["A"]["stages"]]
            for trial in trials.values()) for trials in rows.values()),
        "replay_fixed_actual_bytes_and_same_row_extra_control": all(
            all(trials[method]["replay"]["stored_bytes"] == budget for method in (*_D_METHODS, "F"))
            and trials["D_fp16"]["replay"]["entries"] == trials["D_binary_1bit"]["replay"]["entries"]
            and trials["D_fp16"]["replay"]["stored_bytes"] > budget for trials in rows.values())
        and all(selection["candidates"][method]["stored_bytes"] == budget for method in (
            *_D_METHODS, *(f"F_{codec}" for codec in _D_METHODS.values()))),
        "combined_G_exercised_development_router": all(trials["G"]["router_audit"] and any(
            step["after_sha256"] != step["before_sha256"] for step in trials["G"]["router_audit"])
            and trials[native_sparc]["router_audit"] is None for trials in rows.values()),
        "G_and_fast_T1_actual_timescale_pairing": all(all(pair.values()) for pair in timescale_pairs.values()),
    }
    return {"seeds": list(seeds), "quick": quick, "device": str(device), "gates": gates,
            "development_selection": selection, "isolation": isolation, "production_negatives": negatives,
            "paired_table": {name: _summary_row(name, rows, {**config, **({"rote": router_configs[name]} if name in router_configs else {})})
                             for name, config in configs.items()},
            "paired_factorial_deltas": {"B_minus_A": _vector_delta(rows, (1, -1), ("B", "A")),
                                         "C_minus_A": _vector_delta(rows, (1, -1), ("C", "A")),
                                         "E_minus_B_minus_C_plus_A": _vector_delta(rows, (1, -1, -1, 1), ("E", "B", "C", "A")),
                                         "F_minus_E": _vector_delta(rows, (1, -1), ("F", "E")),
                                         "G_minus_development_selected_SPARC": _vector_delta(
                                             rows, (1, -1), ("G", native_sparc)),
                                         "G_minus_G_fast_T1": _vector_delta(rows, (1, -1), ("G", "G_fast_T1"))},
            "G_timescale_pairing_by_seed": timescale_pairs,
            "G_deltas_by_seed": {str(seed): {
                "G_minus_G_fast_T1": _vector_delta({seed: trials}, (1, -1), ("G", "G_fast_T1")),
                "G_minus_development_selected_SPARC": _vector_delta({seed: trials}, (1, -1), ("G", native_sparc)),
            } for seed, trials in rows.items()},
            "G_metric_definitions": {
                "old_accuracy": "联合测试中首个任务的分类准确率。",
                "new_accuracy": "联合测试中后三个任务的分类准确率。",
                "joint_accuracy": "四个任务合并后的分类准确率。",
                "composition_accuracy": "带有另一任务特征的组合输入上，主类别的准确率。",
                "unseen_accuracy": "留出的分布偏移输入上的分类准确率。",
                "false_fire_ood": "OOD 输入获得任意非零专家混合权重的比例。",
                "ood_edit_top1_rate": "OOD 输入的最高专家权重超过拒绝权重的比例。",
                "old_to_new_prediction": "旧类输入被预测成新类的比例。",
                "old_to_new_route": "旧类输入上，新专家在路由中胜过其他专家和拒绝槽的比例。",
            },
            "trials": {str(seed): {name: _compact(row) for name, row in trials.items()} for seed, trials in rows.items()},
            "elapsed_s": perf_counter() - start,
            "scope": ["Four synthetic class-incremental tasks with an independent per-seed model-calibration split and development-only factor selection.",
                      "Replay budgets count actual serialized headers, targets, scales, payload and padding; ordinary temporary compute, shared calibration records and prototypes are outside the replay ledger.",
                      "Equal-row FP16 matches the bit1 buffer and is an intentionally larger-storage control.",
                      "All trials use a shared frozen vocabulary, backbone and base head. The alternative readouts begin with matching effective weights."]}
