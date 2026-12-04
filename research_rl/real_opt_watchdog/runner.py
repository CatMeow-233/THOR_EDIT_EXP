"""Matched-budget optimizer and watchdog experiments on a verified Qwen checkpoint."""

from collections import Counter
from dataclasses import asdict, dataclass
from statistics import mean
from time import perf_counter

import torch

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.blackbox_tlc_nsr.real_tasks import build_tasks, describe_tasks

from .guards import ProtocolError
from .optimizers import OPTIMIZER_NAMES
from .training import (Pressure, adapter_digest, batch_info, batch_sequence, digest_json, encode,
                       norm, score_states, train)
from .watchdog import WatchdogConfig, paired_cutoffs


CHAMPION = "adafactor_autoclip"
LR_GRID = {
    "adamw_ref": (0.001, 0.003, 0.009),
    CHAMPION: (0.003, 0.009, 0.027),
    "tri_hybrid_opt": (0.001, 0.003, 0.009),
    "tri_hybrid_opt_v2": (0.003, 0.009, 0.027),
}


@dataclass(frozen=True)
class Protocol:
    attempts: int
    development_attempts: int
    calibration_attempts: int
    max_new_tokens: int
    initial_pressure: int
    persistent_pressure: int
    lora_rank: int = 4
    lora_alpha: float = 8.0
    top_blocks: int = 4
    weight_decay: float = 0.01
    eval_batch_size: int = 8
    spike_scale: float = -256.0
    persistent_scale: float = -96.0

    @classmethod
    def for_mode(cls, quick):
        return cls(12, 3, 3, 8, 6, 8) if quick else cls(84, 8, 6, 12, 27, 43)

    @property
    def quarter(self):
        return self.attempts // 4

    @property
    def pressures(self):
        return (Pressure("clean"), Pressure("spike", self.initial_pressure, self.initial_pressure + 1,
                                           self.spike_scale),
                Pressure("persistent", self.persistent_pressure, self.attempts, self.persistent_scale))


def _phase_seed(seed, tag):
    return int(digest_json([seed, tag])[:15], 16)


def _options(protocol, adapter_seed):
    return dict(adapter_seed=adapter_seed, rank=protocol.lora_rank, alpha=protocol.lora_alpha)


def _score(runtime, states, data, protocol, adapter_seed, *, phase, generation):
    return score_states(runtime, states, data, **_options(protocol, adapter_seed), phase=phase,
                        generation=generation, max_new_tokens=protocol.max_new_tokens,
                        batch_size=protocol.eval_batch_size)


def _progress(log, label):
    return lambda step: log(f"{label} 步 {step}") if step == 1 or step % 12 == 0 else None


def _development(runtime, dev, train_batches, protocol, adapter_seed, log):
    candidates = []
    states = {}
    for method in OPTIMIZER_NAMES:
        for candidate, lr in enumerate(LR_GRID[method]):
            label = f"{method}/{candidate}"
            log(f"开发 {label} 学习率 {lr}")
            fit = train(runtime, method, lr, train_batches, Pressure("clean"),
                        **_options(protocol, adapter_seed), weight_decay=protocol.weight_decay, audit=False)
            candidates.append({"label": label, "method": method, "lr": lr, "training": fit.report})
            states[label] = fit.snapshots[len(train_batches)]
    if len({row["training"]["start_adapter_sha256"] for row in candidates}) != 1:
        raise ProtocolError("选参各臂 LoRA 起点不一致")
    results, budget = _score(runtime, states, dev, protocol, adapter_seed,
                             phase="development_evaluation", generation=False)
    selected = {}
    for row in candidates:
        row["development_nll"] = results[row["label"]]
    for method in OPTIMIZER_NAMES:
        eligible = [row for row in candidates if row["method"] == method]
        choice = min(eligible, key=lambda row: (row["development_nll"]["nll"], row["lr"]))
        selected[method] = {"label": choice["label"], "lr": choice["lr"],
                            "development_nll": choice["development_nll"]["nll"]}
    return {"candidates": candidates, "selected": selected, "development_root_budget": budget,
            "frozen_selection_sha256": digest_json(selected)}


def _calibration(runtime, batches, protocol, seed, lr):
    last = len(batches)
    adapter_seed = _phase_seed(seed, "independent-pressure-calibration")
    arms = {label: train(runtime, CHAMPION, lr, batches, Pressure(label, last, last, scale),
                         **_options(protocol, adapter_seed), weight_decay=protocol.weight_decay,
                         audit=False, keep_steps=(last - 1,))
            for label, scale in (("clean", 1.0), ("spike", protocol.spike_scale),
                                 ("persistent", protocol.persistent_scale))}
    before = arms["clean"].snapshots[last - 1]
    clean_row = arms["clean"].report["steps"][-1]
    clean_delta = {name: value - before[name] for name, value in arms["clean"].snapshots[last].items()}
    observations = {}
    for label, arm in arms.items():
        row = arm.report["steps"][-1]
        delta = {name: value - before[name] for name, value in arm.snapshots[last].items()}
        norms = norm(delta.values()) * norm(clean_delta.values())
        dot = sum(torch.dot(value.flatten(), clean_delta[name].flatten()).item() for name, value in delta.items())
        matched_before = adapter_digest(arm.snapshots[last - 1]) == adapter_digest(before)
        grad_ratio = row["grad_norm"] / clean_row["grad_norm"] if clean_row["grad_norm"] else None
        observations[label] = {
            "matched_pre_injection_adapter": matched_before, "actual_gradient_norm_ratio": grad_ratio,
            "clean_loss_at_shared_state": clean_row["loss"], "actual_training_loss": row["loss"],
            "update_l2": norm(delta.values()), "update_cosine_vs_clean": dot / norms if norms else None,
            "update_l2_distance_from_clean": norm(delta[name] - clean_delta[name] for name in delta),
            "updated": row["optimizer_updated"], "actual_backward_multiplier": row["injected_backward_multiplier"],
        }
    qualified = all(row["matched_pre_injection_adapter"] and row["updated"]
                    and row["actual_gradient_norm_ratio"] is not None
                    and abs(row["actual_gradient_norm_ratio"] / abs(row["actual_backward_multiplier"]) - 1) < 1e-4
                    and (label == "clean" or row["update_l2_distance_from_clean"] > 0)
                    for label, row in observations.items())
    return {"protocol": "独立 LoRA 种子上的同起点同训练批次操作检查，最后一步仅改变真实反传倍率。压力固定，校准不会选择倍率。",
            "seed": adapter_seed, "observations": observations, "gradient_intervention_verified": qualified,
            "arms": {label: arm.report for label, arm in arms.items()}}


def _timing_pair(bare, guarded):
    left = bare.report["steps"]
    right = guarded.report["steps"]
    n = min(len(left), len(right))
    bare_common = left[n - 1]["wall_end_seconds"]
    guard_common = right[n - 1]["wall_end_seconds"]
    return {"equal_attempts": n, "bare_equal_attempts_seconds": bare_common,
            "guarded_equal_attempts_seconds": guard_common,
            "incremental_wall_seconds_same_attempts": guard_common - bare_common,
            "incremental_wall_fraction_same_attempts": (guard_common - bare_common) / bare_common,
            "actual_guard_wall_minus_full_bare_seconds": right[-1]["wall_end_seconds"] - left[-1]["wall_end_seconds"],
            "actual_guard_wall_saved_fraction_vs_full_bare": 1 - right[-1]["wall_end_seconds"] / left[-1]["wall_end_seconds"],
            "guard_checkpoint_seconds": guarded.report["checkpoint_seconds_total"],
            "guard_restoration_seconds": guarded.report["restore_seconds_total"]}


def _prefix_matches(first, second, through):
    return all(left["batch"] == right["batch"] and left["adapter_sha256"] == right["adapter_sha256"]
               and left["loss"] == right["loss"] and left["grad_norm"] == right["grad_norm"]
               for left, right in zip(first.report["steps"][:through], second.report["steps"][:through], strict=True))


def _checkpoint_archive(value):
    # The native state is kept alongside the action digest. Use only plain
    # containers and CPU tensors so the archive can load with weights_only.
    def cpu(item):
        if isinstance(item, torch.Tensor):
            return item.detach().to("cpu", copy=True)
        if isinstance(item, dict):
            return {key: cpu(part) for key, part in item.items()}
        if isinstance(item, (list, tuple)):
            return type(item)(cpu(part) for part in item)
        return item

    parameters, optimizer, scheduler, rng, extra = value._state
    return {"checkpoint_id": value.checkpoint_id, "digest": asdict(value.digest),
            "adapter": cpu(parameters), "optimizer_state_dict": cpu(optimizer),
            "scheduler_state_dict": cpu(scheduler), "rng": cpu(rng), "controls": cpu(extra)}


def _pairs(runtime, trajectories, heldout, protocol, adapter_seed):
    selections, states, metadata, best_archives = {}, {}, {}, {}
    for pressure in protocol.pressures:
        scenario = pressure.name
        bare, guarded = trajectories[scenario]
        left, right = bare.report, guarded.report
        cutoff = paired_cutoffs(left["training_root_budget"]["training"], right["training_root_budget"]["training"])
        n = cutoff["equal_attempt"] or 0
        left_wall, right_wall = (attempt or 0 for attempt in cutoff["wall_attempts"])
        best = guarded.retained_optimizer.get("best")
        best_attempt = max(0, best.checkpoint_id - 1) if best is not None else None
        comparisons = {"equal_attempts": (n, n), "equal_wall": (left_wall, right_wall),
                       "full_budget_endpoint": (left["completed_attempts"], right["completed_attempts"])}
        if scenario == "spike" and right["completed_attempts"] >= pressure.end:
            comparisons["spike_window_end"] = (pressure.end, pressure.end)
        if best_attempt is not None:
            comparisons["best_training_verified_state"] = (best_attempt, best_attempt)
            best_archives[scenario] = _checkpoint_archive(best)
            if adapter_digest(best_archives[scenario]["adapter"]) != adapter_digest(guarded.snapshots[best_attempt]):
                raise ProtocolError("控制器选择的最佳更新前状态与保存的真实轨迹不同")
            if right["stopped"] and adapter_digest(guarded.snapshots[right["completed_attempts"]]) != adapter_digest(
                    best_archives[scenario]["adapter"]):
                raise ProtocolError("早停后未保持最佳真实状态")
        selections[scenario] = {}
        for condition, pair in comparisons.items():
            labels = (f"{scenario}/{condition}/bare", f"{scenario}/{condition}/guarded")
            for label, attempt, trajectory in zip(labels, pair, (bare, guarded), strict=True):
                states[label] = trajectory.snapshots[attempt]
                metadata[label] = {"attempt": attempt, "optimizer_step": trajectory.report["steps"][attempt - 1]["optimizer_step"] if attempt else 0}
            selections[scenario][condition] = labels
        selections[scenario]["cutoffs"] = cutoff
    scores, budget = _score(runtime, states, heldout, protocol, adapter_seed, phase="fair_evaluation", generation=True)
    rows = {}
    for pressure in protocol.pressures:
        scenario = pressure.name
        bare, guarded = trajectories[scenario]
        left, right = bare.report, guarded.report
        views = {name: {
            "bare": {**metadata[labels[0]], "evaluation": scores[labels[0]]},
            "guarded": {**metadata[labels[1]], "evaluation": scores[labels[1]]},
            "guarded_minus_bare_nll": scores[labels[1]]["nll"] - scores[labels[0]]["nll"],
            "guarded_minus_bare_accuracy": scores[labels[1]]["strict_accuracy"] - scores[labels[0]]["strict_accuracy"],
        } for name, labels in selections[scenario].items() if name != "cutoffs"}
        first_action = next((row["attempt"] for row in right["steps"] if row["watchdog_decision"]["action"] != "accept"),
                            right["completed_attempts"] + 1)
        first_injected = pressure.start or protocol.attempts + 1
        before_action = min(first_action - 1, right["completed_attempts"])
        injected = [row for row in right["steps"] if row["injected_backward_multiplier"] != 1.0]
        naked_injected = [row for row in left["steps"] if row["injected_backward_multiplier"] != 1.0]
        original_clean = trajectories["clean"][0]
        clean_attempts = [original_clean.report["steps"][row["attempt"] - 1] for row in naked_injected]
        loss_diffs = [row["loss"] - clean["loss"] for row, clean in zip(naked_injected, clean_attempts, strict=True)
                      if row["loss"] is not None and clean["loss"] is not None]
        best = guarded.retained_optimizer.get("best")
        rows[scenario] = {
            "bare": left, "guarded": right, "comparison": views, "cutoffs": selections[scenario]["cutoffs"],
            "timing": _timing_pair(bare, guarded), "same_start": left["start_adapter_sha256"] == right["start_adapter_sha256"],
            "same_optimizer_and_hyperparameters": all(left[key] == right[key] for key in ("optimizer_class", "optimizer_controls")),
            "matched_prefix_attempts": before_action, "matched_prefix_verified": _prefix_matches(bare, guarded, before_action),
            "bare_matches_clean_until_pressure": _prefix_matches(bare, original_clean, first_injected - 1),
            "shared_batch_and_pressure_schedule": all((one["batch"], one["injected_backward_multiplier"]) ==
                                                        (two["batch"], two["injected_backward_multiplier"])
                                                        for one, two in zip(left["steps"], right["steps"])),
            "injected_attempts_observed_by_guarded": [row["attempt"] for row in injected],
            "injected_attempts_rejected_or_stopped": [row["attempt"] for row in injected
                                                      if row["watchdog_decision"]["action"] in ("reject", "stop")],
            "injected_attempts_clipped": [row["attempt"] for row in injected if row["watchdog_decision"]["action"] == "clip"],
            "recovery_attempts": [row["attempt"] for row in right["steps"] if row["watchdog_decision"]["recovered"]],
            "bare_pressure_attempts": len(naked_injected),
            "bare_training_nll_delta_vs_clean_during_injection": mean(loss_diffs) if loss_diffs else None,
            "bare_spike_recovery_nll_delta": (
                views["full_budget_endpoint"]["bare"]["evaluation"]["nll"] -
                views["spike_window_end"]["bare"]["evaluation"]["nll"] if "spike_window_end" in views else None),
            "bare_final_nll_delta_vs_clean": (views["full_budget_endpoint"]["bare"]["evaluation"]["nll"] -
                                               scores["clean/full_budget_endpoint/bare"]["nll"]),
            "actual_stop_attempt": right["completed_attempts"] if right["stopped"] else None,
            "actual_attempt_fraction_of_planned": right["completed_attempts"] / protocol.attempts,
            "actual_attempt_saved_fraction": 1 - right["completed_attempts"] / protocol.attempts,
            "guarded_best_checkpoint": {"checkpoint_id": best.checkpoint_id, "optimizer_step": best.step,
                                         "digest": asdict(best.digest)} if best is not None else None,
        }
    return rows, budget, states, best_archives


def run_seed(runtime, tasks, seed, protocol, log):
    adapter_seed = _phase_seed(seed, "adapter")
    train_a, train_b = (encode(runtime, tasks[f"train_{letter}"]) for letter in "ab")
    dev = encode(runtime, tasks["dev_a"] + tasks["dev_b"])
    batches = batch_sequence(train_a, train_b, _phase_seed(seed, "formal-batches"), protocol.attempts)
    dev_batches = batch_sequence(train_a, train_b, _phase_seed(seed, "dev-batches"), protocol.development_attempts)
    calibration_batches = batch_sequence(train_a, train_b, _phase_seed(seed, "pressure-calibration-batches"),
                                         protocol.calibration_attempts)
    start = perf_counter()
    log(f"种子 {seed} 开发候选")
    development = _development(runtime, dev, dev_batches, protocol, adapter_seed, log)
    selected = development["selected"]
    champion_lr = selected[CHAMPION]["lr"]
    log(f"种子 {seed} 压力校准")
    calibration = _calibration(runtime, calibration_batches, protocol, seed, champion_lr)
    clean = protocol.pressures[0]
    optimizers = {}
    for method in OPTIMIZER_NAMES:
        log(f"种子 {seed} 清洁优化器 {method} 学习率 {selected[method]['lr']}")
        optimizers[method] = train(runtime, method, selected[method]["lr"], batches, clean,
                                   **_options(protocol, adapter_seed), weight_decay=protocol.weight_decay,
                                   capture_every=True, keep_steps=(protocol.quarter,),
                                   progress=_progress(log, method))
        if method != CHAMPION:
            arm = optimizers[method]
            arm.snapshots = {step: arm.snapshots[step] for step in (0, protocol.quarter, protocol.attempts)}
    trajectories = {}
    for pressure in protocol.pressures:
        scenario = pressure.name
        if scenario == "clean":
            bare = optimizers[CHAMPION]
        else:
            log(f"种子 {seed} 裸臂 {scenario}")
            bare = train(runtime, CHAMPION, champion_lr, batches, pressure, **_options(protocol, adapter_seed),
                         weight_decay=protocol.weight_decay, capture_every=True, keep_steps=(protocol.quarter,),
                         progress=_progress(log, f"裸臂 {scenario}"))
        log(f"种子 {seed} 看门狗 {scenario}")
        guarded = train(runtime, CHAMPION, champion_lr, batches, pressure, **_options(protocol, adapter_seed),
                        weight_decay=protocol.weight_decay, watch_config=WatchdogConfig(), capture_every=True,
                        keep_steps=(protocol.quarter,), progress=_progress(log, f"看门狗 {scenario}"))
        trajectories[scenario] = (bare, guarded)
    # This is the first access to held-out task/answer records in any training or selection path.
    heldout = encode(runtime, tasks["test_a"] + tasks["test_b"])
    public_states = {f"{method}/{tag}": arm.snapshots[step] for method, arm in optimizers.items()
                     for tag, step in (("quarter", protocol.quarter), ("final", protocol.attempts))}
    log(f"种子 {seed} 固定留出")
    public, public_budget = _score(runtime, public_states, heldout, protocol, adapter_seed,
                                   phase="public_holdout", generation=True)
    optimizer_rows = {method: {**arm.report, "quarter": public[f"{method}/quarter"], "final": public[f"{method}/final"]}
                      for method, arm in optimizers.items()}
    log(f"种子 {seed} 公平切点和最佳状态复算")
    paired, fair_budget, fair_states, best_archives = _pairs(runtime, trajectories, heldout, protocol, adapter_seed)
    phase_snapshots = {"shared_initial_adapter": optimizers[CHAMPION].snapshots[0],
                       **{f"public/{label}": state for label, state in public_states.items()},
                       **{f"fair/{label}": state for label, state in fair_states.items()}}
    snapshot_labels = {label: adapter_digest(state) for label, state in phase_snapshots.items()}
    snapshot_archive = {snapshot_labels[label]: state for label, state in phase_snapshots.items()}
    if any(step["attempt"] != i for candidate in development["candidates"]
           for i, step in enumerate(candidate["training"]["steps"], 1)):
        raise ProtocolError("开发尝试步数据缺口")
    all_runs = list(optimizer_rows.values()) + [arm.report for scenario, pair in trajectories.items()
                                               for i, arm in enumerate(pair) if scenario != "clean" or i == 1]
    candidate_runs = [row["training"] for row in development["candidates"]]
    calibration_runs = list(calibration["arms"].values())
    heldout_fingerprint = digest_json([row.pair for row in heldout])
    ledgers = [*(row["training_root_budget"] for row in all_runs + candidate_runs + calibration_runs),
               development["development_root_budget"], public_budget, fair_budget]
    phase_forwards = Counter()
    for ledger in ledgers:
        phase_forwards.update(ledger["totals"])
    public_seconds = sum(row["elapsed_seconds"] for row in public_budget["public_holdout"])
    fair_seconds = sum(row["elapsed_seconds"] for row in fair_budget["fair_evaluation"])
    budget = {
        "training_formal_attempts": sum(row["completed_attempts"] for row in all_runs),
        "training_development_attempts": sum(row["completed_attempts"] for row in candidate_runs),
        "training_calibration_attempts": sum(row["completed_attempts"] for row in calibration_runs),
        "reused_training_arm": "watchdog/clean/bare=optimizer/adafactor_autoclip",
        "public_holdout": public_budget, "fair_evaluation_outside_training_budget": fair_budget,
        "root_ledgers": len(ledgers), "actual_root_forwards_by_phase": dict(phase_forwards),
        "public_holdout_seconds": public_seconds, "fair_evaluation_seconds": fair_seconds,
    }
    row = {"seed": seed, "adapter_seed": adapter_seed, "development": development, "calibration": calibration,
           "optimizer": optimizer_rows, "watchdog": paired, "forward_budget": budget,
           "formal_batch_plan_sha256": digest_json([batch_info(batch) for batch in batches]),
           "heldout_token_plan_sha256": heldout_fingerprint, "heldout_ids": [row.task.id for row in heldout],
           "snapshot_labels": snapshot_labels, "archived_lora_tensor_bytes": sum(t.untyped_storage().nbytes()
                                                             for state in snapshot_archive.values() for t in state.values()),
           "native_freeze": runtime.assert_pristine(), "wall_seconds": perf_counter() - start}
    return row, {"adapter_by_sha256": snapshot_archive, "labels": snapshot_labels, "best_checkpoints": best_archives}


def run_rank(*, seeds, quick, device, model_path, local_rank, dtype, persist, log):
    protocol = Protocol.for_mode(quick)
    tasks = build_tasks(quick=quick)
    started = perf_counter()
    runtime = QwenRuntime.load(model_path, device, local_rank=local_rank, dtype=dtype, top_blocks=protocol.top_blocks)
    before = runtime.assert_pristine(deep=True)
    rows = []
    for seed in seeds:
        row, snapshot = run_seed(runtime, tasks, seed, protocol, log)
        row["snapshot_archive"] = persist(row, snapshot)
        rows.append(row)
    after = runtime.assert_pristine(deep=True)
    return {"seeds": list(seeds), "rows": rows, "model": {**runtime.identity, "target_manifest": runtime.target_manifest},
            "full_native_before": before, "full_native_after": after, "runtime_wall_seconds": perf_counter() - started}


def _optimizer_table(rows):
    return [{"seed": row["seed"], "method": method, "lr": run["lr"], "attempts": run["completed_attempts"],
             "updates": run["committed_updates"], "quarter_nll": run["quarter"]["nll"],
             "quarter_correct": run["quarter"]["strict_correct"], "quarter_answer_count": run["quarter"]["total_answers"],
             "quarter_target_tokens": run["quarter"]["target_tokens"], "final_nll": run["final"]["nll"],
             "final_correct": run["final"]["strict_correct"], "final_answer_count": run["final"]["total_answers"],
             "final_target_tokens": run["final"]["target_tokens"], "mean_step_seconds": run["mean_step_seconds"],
             "p50_step_seconds": run["p50_step_seconds"], "training_wall_seconds": run["training_wall_seconds"],
             "peak_persistent_bytes": max(step["optimizer_state"]["persistent_bytes"] for step in run["steps"]),
             "peak_tensor_state_bytes": max(step["optimizer_state"]["tensor_state_bytes"] for step in run["steps"]),
             "peak_control_bytes": max(step["optimizer_state"]["control_bytes"] for step in run["steps"]),
             "peak_sampled_temporary_tensor_bytes": max((step["temporary_tensor_peak_bytes"] or 0) for step in run["steps"])}
            for row in rows for method, run in row["optimizer"].items()]


def _watchdog_table(rows):
    return [{"seed": row["seed"], "scenario": name,
             "planned_attempts": run["bare"]["planned_attempts"], "bare_attempts": run["bare"]["completed_attempts"],
             "guarded_attempts": run["guarded"]["completed_attempts"], "actual_stop_attempt": run["actual_stop_attempt"],
             "bare_p50_seconds": run["bare"]["p50_step_seconds"], "guarded_p50_seconds": run["guarded"]["p50_step_seconds"],
             "guarded_action_counts": run["guarded"]["action_counts"], "timing": run["timing"],
             "attempt_saved_fraction": run["actual_attempt_saved_fraction"],
             "injected_attempts_rejected_or_stopped": run["injected_attempts_rejected_or_stopped"],
             "comparisons": {kind: {"attempts": [view[key]["attempt"] for key in ("bare", "guarded")],
                                    "optimizer_steps": [view[key]["optimizer_step"] for key in ("bare", "guarded")],
                                    "nll": [view[key]["evaluation"]["nll"] for key in ("bare", "guarded")],
                                    "strict_counts": [[view[key]["evaluation"]["strict_correct"],
                                                       view[key]["evaluation"]["total_answers"]] for key in ("bare", "guarded")]}
                             for kind, view in run["comparison"].items()}}
            for row in rows for name, run in row["watchdog"].items()]


def summarize(payloads, seeds, quick):
    rows = sorted((row for payload in payloads for row in payload["rows"]), key=lambda row: row["seed"])
    if [row["seed"] for row in rows] != sorted(seeds):
        raise ProtocolError("协调 rank 未形成所需完整种子分区")
    models = [payload["model"] for payload in payloads]
    if len({digest_json([model["files"], model["text_parameter_sha256"], model["dtype"]]) for model in models}) != 1:
        raise ProtocolError("各 rank 的真实检查点或实际精度不一致")
    protocol = Protocol.for_mode(quick)
    all_runs = [arm for row in rows for arm in row["optimizer"].values()]
    all_pairs = [pair for row in rows for pair in row["watchdog"].values()]
    phase_totals = Counter()
    for row in rows:
        phase_totals.update(row["forward_budget"]["actual_root_forwards_by_phase"])
    gates = {
        "offline_verified_actual_qwen_checkpoint": all(model["local_files_only"] and model["checkpoint_text_consistency"]["matched_tensors"] > 0 for model in models),
        "full_frozen_native_checkpoint_at_rank_boundaries": all(payload["full_native_before"] == payload["full_native_after"] and payload["full_native_after"]["full_state_rehashed"] for payload in payloads),
        "same_initialization_and_batches_for_the_four_methods": all(len({arm["start_adapter_sha256"] for arm in row["optimizer"].values()}) == 1 and len({digest_json([step["batch"] for step in arm["steps"]]) for arm in row["optimizer"].values()}) == 1 for row in rows),
        "three_development_candidates_per_arm": all(Counter(candidate["method"] for candidate in row["development"]["candidates"]) == {method: 3 for method in OPTIMIZER_NAMES} for row in rows),
        "every_optimizer_arm_completed_planned_attempts": all(arm["completed_attempts"] == protocol.attempts for arm in all_runs),
        "every_bare_watchdog_control_used_the_full_budget": all(pair["bare"]["completed_attempts"] == protocol.attempts for pair in all_pairs),
        "all_optimizer_arms_update_lora_a_and_b": all(arm["adapter_factor_change"][factor]["l2_change"] > 0
            and any(step["applied_gradient_by_factor"] is not None and step["applied_gradient_by_factor"][factor] > 0
                    and step["displacement_l2_beyond_wd_by_factor"][factor] > 0 for step in arm["steps"])
            for arm in all_runs for factor in ("a", "b")),
        "same_seed_pairs_match_prefix_and_training_schedule": all(
            pair["same_start"] and pair["same_optimizer_and_hyperparameters"] and pair["matched_prefix_verified"]
            and pair["bare_matches_clean_until_pressure"] and pair["shared_batch_and_pressure_schedule"]
            for pair in all_pairs),
        "observed_watchdog_rollbacks_verified": all(step["action_receipt"]["restore_verified"] for pair in all_pairs for step in pair["guarded"]["steps"] if step["watchdog_decision"]["action"] in ("reject", "stop")),
        "independent_training_gradient_intervention_verified": all(row["calibration"]["gradient_intervention_verified"] for row in rows),
        "identical_heldout_token_and_answer_denominators": all(len({(view[key]["evaluation"]["target_tokens"], view[key]["evaluation"]["total_answers"]) for pair in row["watchdog"].values() for view in pair["comparison"].values() for key in ("bare", "guarded")} | {(arm[point]["target_tokens"], arm[point]["total_answers"]) for arm in row["optimizer"].values() for point in ("quarter", "final")}) == 1 for row in rows),
        "all_outer_training_steps_use_one_root_forward": all(step["forwards"] == 1 and step["completed"] for arm in all_runs + [pair[key] for pair in all_pairs for key in ("bare", "guarded")] for step in arm["training_root_budget"]["training"]),
    }
    if not all(gates.values()):
        raise ProtocolError(f"工程门未通过 {sorted(key for key, value in gates.items() if not value)}")
    conclusions = {
        "optimizer_final_mean_nll": {name: mean(row["optimizer"][name]["final"]["nll"] for row in rows) for name in OPTIMIZER_NAMES},
        "optimizer_final_strict_correct_total": {name: sum(row["optimizer"][name]["final"]["strict_correct"] for row in rows) for name in OPTIMIZER_NAMES},
        "clean_false_stops": sum(row["watchdog"]["clean"]["guarded"]["stopped"] for row in rows),
        "clean_intervention_attempts": sum(sum(value for action, value in row["watchdog"]["clean"]["guarded"]["action_counts"].items()
                                                     if action != "accept") for row in rows),
        "spike_total_rejected_or_stopped": sum(len(row["watchdog"]["spike"]["injected_attempts_rejected_or_stopped"]) for row in rows),
        "spike_observed_injected_attempts": sum(len(row["watchdog"]["spike"]["injected_attempts_observed_by_guarded"]) for row in rows),
        "spike_equal_step_nll_improved_seed_count": sum(row["watchdog"]["spike"]["comparison"]["equal_attempts"]["guarded_minus_bare_nll"] < 0 for row in rows),
        "persistent_actual_stops": sum(row["watchdog"]["persistent"]["guarded"]["stopped"] for row in rows),
        "persistent_attempt_fractions": [row["watchdog"]["persistent"]["actual_attempt_fraction_of_planned"] for row in rows],
        "persistent_wall_saved_fractions": [row["watchdog"]["persistent"]["timing"]["actual_guard_wall_saved_fraction_vs_full_bare"] for row in rows],
        "persistent_stops_during_injection": sum(row["watchdog"]["persistent"]["actual_stop_attempt"] is not None
                                                 and row["watchdog"]["persistent"]["actual_stop_attempt"] >= protocol.persistent_pressure for row in rows),
        "watchdog_full_endpoint_mean_nll_delta": {name: mean(row["watchdog"][name]["comparison"]["full_budget_endpoint"]["guarded_minus_bare_nll"] for row in rows) for name in ("clean", "spike", "persistent")},
        "bare_persistent_final_mean_nll_delta_vs_clean": mean(row["watchdog"]["persistent"]["bare_final_nll_delta_vs_clean"] for row in rows),
    }
    task_groups = build_tasks(quick=quick)
    data = describe_tasks(task_groups)
    data["records"] = {key: [asdict(case) for case in task_groups[key]]
                       for key in ("train_a", "train_b", "dev_a", "dev_b", "test_a", "test_b")}
    return {"protocol": {**asdict(protocol), "quarter_attempt": protocol.quarter, "lr_grid": LR_GRID,
                         "watchdog": asdict(WatchdogConfig()), "champion": CHAMPION,
                         "pressures": [asdict(pressure) for pressure in protocol.pressures],
                         "heldout_policy": "仅使用算术和代码测试组，目标含 EOS。NLL 用目标 token 总数加权，严格正确要求完整文本匹配且生成 EOS。",
                         "timing_policy": "步计时包含审计、设备同步、快照和复原。公开留出和公平复算在训练结束后另计。等时间取共同实测墙钟内最后完成的状态。",
                         "full_endpoint_policy": "裸臂使用完整训练上限，早停臂使用实际停止且复原后的终点，无填充尝试。"},
            "models": models, "rank_native_freeze": [{"before": payload["full_native_before"], "after": payload["full_native_after"]} for payload in payloads],
            "data": data, "gates": gates, "optimizer_table": _optimizer_table(rows), "watchdog_table": _watchdog_table(rows),
            "by_seed": rows, "conclusions": conclusions,
            "forward_budget_global": {"actual_root_forwards_by_phase": dict(phase_totals),
                                      "public_holdout_seconds_summed_across_ranks": sum(row["forward_budget"]["public_holdout_seconds"] for row in rows),
                                      "fair_evaluation_seconds_summed_across_ranks": sum(row["forward_budget"]["fair_evaluation_seconds"] for row in rows)},
            "unverified_items": ["双 RTX 5090 与 CUDA 实机尚未独立运行。", "结论限于该离线检查点、固定 LoRA、两类题型和已声明压力模型。", "临时显存会计覆盖可观察 Torch storage，后端内部 workspace 和 allocator reserve 不在范围内。"]}
