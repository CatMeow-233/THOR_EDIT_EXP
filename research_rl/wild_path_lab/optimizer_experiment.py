"""Matched-budget optimizer study on causal language models and unseen width."""

from __future__ import annotations

from dataclasses import asdict
from itertools import combinations
import math
from numbers import Integral
import statistics
from time import perf_counter

import torch
from torch.nn import functional as F

from research_rl.optim_lab.lm_tasks import fingerprint_tensors, make_model

from .optimizer_accounting import (
    assert_no_dense_matrix_state,
    measure_qwen_layer0_optimizer_states,
    optimizer_state_ledger,
)
from .stress_tasks import (
    BATCH_SIZE, CONFIGS, DOMAINS, FORMAL_STEPS, ORIGINAL_PRESSURE_MULTIPLIER, PRESSURE,
    PRESSURE_MULTIPLIERS, QUICK_STEPS, REGIMES, SMALL, WIDE,
    GradientPressure, StressDataLedger, audit_trial_isolation, expected_pulses, make_trial,
)
from .tri_hybrid_opt import OPTIMIZER_NAMES, make_optimizer


REFERENCE = "adamw_ref"
HYBRID = "tri_hybrid_opt"
WEIGHT_DECAY = 0.01
LR_CANDIDATES = {
    REFERENCE: (0.001, 0.003, 0.009),
    "adagrad_baseline": (0.005, 0.015, 0.045),
    "adafactor_autoclip": (0.003, 0.009, 0.027),
    "came_baseline": (0.001, 0.003, 0.009),
    "muon_adamw_autoclip": (0.001, 0.003, 0.009),
    HYBRID: (0.001, 0.003, 0.009),
}
CALIBRATION_LR = 0.003
CALIBRATION_STEPS = 42
CALIBRATION_EVAL_SEQUENCES = 32
CALIBRATION_MIN_NLL_RISE = 0.25
PAIRED_SEVERE_NLL_RISE = 0.50
TIE_NLL = 0.01
SEVERE_ABOVE_UNIFORM_NLL = 1.0
STATE_METRICS = (
    "persistent_bytes", "persistent_tensor_bytes", "parameter_bytes", "gradient_bytes",
    "tensor_state_bytes", "control_bytes",
)


def _synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _metrics(loss, severe_nll):
    if not math.isfinite(loss):
        return {"nll": None, "ppl": None, "ppl_overflow": False, "status": "nonfinite"}
    try:
        perplexity = math.exp(loss)
    except OverflowError:
        perplexity = None
    return {
        "nll": loss,
        "ppl": perplexity,
        "ppl_overflow": perplexity is None,
        "status": "severe" if loss >= severe_nll else "ok",
    }


@torch.no_grad()
def _evaluate(model, trial, severe_nll, device):
    model.eval()
    metrics = {}
    for domain, (inputs, targets) in zip(DOMAINS, trial.validation_batches, strict=True):
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten()).item()
        metrics[domain] = {**_metrics(loss, severe_nll), "target_tokens": targets.numel()}
    model.train()
    _synchronize(device)
    return metrics


@torch.no_grad()
def _all_finite(tensors):
    norms = torch._foreach_norm(tensors, math.inf)
    return bool(torch.isfinite(torch.stack(norms)).all().item())


def _valid_pressure(witnesses):
    if not witnesses:
        return None
    checked = []
    for lane, gain in (("amplified", "amplification"), ("attenuated", "attenuation")):
        before = witnesses[0][f"first_weight_{lane}_max_before"]
        after = witnesses[0][f"first_weight_{lane}_max_after"]
        if before is not None and 0 < before * PRESSURE[gain] <= torch.finfo(torch.float32).max:
            checked.append(after is not None and math.isclose(after, before * PRESSURE[gain], rel_tol=1e-6))
    return all(checked) if checked else None


def _run(trial, method, regime, base_lr, device, *, checkpoints, pressure_multiplier):
    wall_start = perf_counter()
    severe_nll = math.log(trial.config.vocab_size) + SEVERE_ABOVE_UNIFORM_NLL
    applied_multiplier = pressure_multiplier if regime == "stress" else 1.0
    learning_rate = base_lr * applied_multiplier
    model = make_model(trial.config, trial.initial_seed, device)
    params = tuple(model.parameters())
    initial_hash = fingerprint_tensors(model.state_dict())
    optimizer = make_optimizer(method, model, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    initial_state = optimizer_state_ledger(optimizer, include_details=False)
    if method == HYBRID:
        assert_no_dense_matrix_state(optimizer, ledger=initial_state)
    peak = {key: initial_state[key] for key in STATE_METRICS}
    pressure = GradientPressure(model) if regime == "stress" else None
    _synchronize(device)
    initialization = perf_counter() - wall_start

    samples, batches, pulses, nonfinite, severe_loss, snapshots = [], [], [], [], [], []
    evaluation = 0.0
    optimizer_steps = target_tokens = 0
    model.train()
    for step, (inputs, targets) in enumerate(trial.train, start=1):
        started = perf_counter()
        batch_hash = fingerprint_tensors((inputs, targets))
        if batch_hash != trial.train.sealed_batch_hashes[step - 1]:
            raise ValueError(f"training batch content mismatch at step {step}")
        batches.append(batch_hash)
        target_tokens += targets.numel()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        loss.backward()
        loss_value = loss.detach().item()
        reasons = []
        if not math.isfinite(loss_value):
            reasons.append("loss")
        elif loss_value >= severe_nll:
            severe_loss.append(step)
        if pressure is not None:
            witness = pressure.apply(step, witness=not pulses)
            if witness is not None:
                pulses.append({key: None if isinstance(value, float) and not math.isfinite(value) else value
                               for key, value in witness.items()})
        grads = tuple(parameter.grad for parameter in params)
        if any(grad is None for grad in grads):
            raise RuntimeError(f"missing LM gradient at step {step}")
        if not _all_finite(grads):
            reasons.append("gradient")
        if not reasons:
            optimizer.step()
            optimizer_steps += 1
        if not _all_finite(params):
            reasons.append("parameter")
        if reasons:
            nonfinite.append({"step": step, "fields": reasons})
        step_state = optimizer_state_ledger(optimizer, include_details=False)
        if method == HYBRID:
            assert_no_dense_matrix_state(optimizer, ledger=step_state)
        for key in STATE_METRICS:
            peak[key] = max(peak[key], step_state[key])
        _synchronize(device)
        samples.append(perf_counter() - started)

        if step in checkpoints:
            evaluation_start = perf_counter()
            metrics = _evaluate(model, trial, severe_nll, device)
            evaluation += perf_counter() - evaluation_start
            snapshots.append({"step": step, "fraction": step / len(trial.train),
                              "target_tokens_consumed": target_tokens, "domains": metrics})

    return {
        "seed": trial.seed, "architecture": trial.architecture, "regime": regime, "method": method,
        "base_lr": base_lr, "effective_lr": learning_rate, "applied_lr_multiplier": applied_multiplier,
        "initial_model_sha256": initial_hash, "consumed_batch_order_sha256": fingerprint_tensors(tuple(batches)),
        "train_steps": len(samples), "optimizer_steps": optimizer_steps, "epochs": 1,
        "target_tokens_consumed": target_tokens, "target_words_consumed": target_tokens,
        "checkpoints": snapshots, "endpoint": snapshots[-1]["domains"],
        "pressure_pulses": pulses, "pressure_first_pulse_verified": _valid_pressure(pulses),
        "nonfinite_steps": nonfinite, "nonfinite_step_count": len(nonfinite),
        "nonfinite_step_rate": len(nonfinite) / len(samples),
        "severe_train_loss_steps": severe_loss, "severe_train_loss_step_count": len(severe_loss),
        "nonfinite_eval_count": sum(metric["status"] == "nonfinite" for snapshot in snapshots
                                     for metric in snapshot["domains"].values()),
        "severe_eval_count": sum(metric["status"] == "severe" for snapshot in snapshots
                                 for metric in snapshot["domains"].values()),
        "state_peak_bytes": peak,
        "tri_axis_layout_checks": len(samples) + 1 if method == HYBRID else None,
        "timing": {
            "wall_s": perf_counter() - wall_start, "initialization_wall_s": initialization,
            "training_wall_s": sum(samples), "evaluation_wall_s": evaluation,
            "step_count": len(samples), "step_p50_ms": statistics.median(samples) * 1000.0,
            "step_seconds": samples,
        },
    }


def _finite_mean(values):
    values = tuple(values)
    if not values or any(value is None for value in values):
        return None
    return math.fsum(value / len(values) for value in values)


def _difference(left, right):
    return left - right if left is not None and right is not None else None


def _paired_delta(normal, stress):
    checkpoints = []
    for reference, pressured in zip(normal["checkpoints"], stress["checkpoints"], strict=True):
        shifts = {domain: _difference(pressured["domains"][domain]["nll"], reference["domains"][domain]["nll"])
                  for domain in DOMAINS}
        checkpoints.append({"step": reference["step"], "nll_stress_minus_normal": shifts,
                            "severely_degraded_domains": sum(value is not None and value >= PAIRED_SEVERE_NLL_RISE
                                                             for value in shifts.values())})
    old_new = checkpoints[-1]["nll_stress_minus_normal"]
    stress_only_nonfinite = any(stress["endpoint"][domain]["nll"] is None and
                                normal["endpoint"][domain]["nll"] is not None for domain in DOMAINS)
    return {
        "seed": normal["seed"], "architecture": normal["architecture"], "method": normal["method"],
        "endpoint_nll_stress_minus_normal": old_new,
        "endpoint_ppl_stress_minus_normal": {
            domain: _difference(stress["endpoint"][domain]["ppl"], normal["endpoint"][domain]["ppl"])
            for domain in DOMAINS
        },
        "mean_endpoint_nll_stress_minus_normal": _finite_mean(old_new.values()),
        "nonfinite_step_rate_stress_minus_normal": stress["nonfinite_step_rate"] - normal["nonfinite_step_rate"],
        "stress_only_nonfinite_endpoint": stress_only_nonfinite,
        "severely_degraded_domains": checkpoints[-1]["severely_degraded_domains"],
        "checkpoint_degradation": checkpoints,
    }


def _qualification(normal, stress):
    paired = _paired_delta(normal, stress)
    delta = paired["mean_endpoint_nll_stress_minus_normal"]
    qualified = (
        (delta is not None and delta >= CALIBRATION_MIN_NLL_RISE)
        or paired["nonfinite_step_rate_stress_minus_normal"] > 0.0
        or paired["stress_only_nonfinite_endpoint"]
    )
    return {"qualified": qualified, "paired": paired}


def _calibration_run(trial, regime, multiplier, device):
    return _run(trial, REFERENCE, regime, CALIBRATION_LR, device, checkpoints=(len(trial.train),),
                pressure_multiplier=multiplier)


def _calibrate(trial, device, multiplier=ORIGINAL_PRESSURE_MULTIPLIER):
    started = perf_counter()
    normal, stress = [_calibration_run(trial, regime, multiplier, device) for regime in REGIMES]
    return {"base_lr": CALIBRATION_LR, "multiplier": multiplier, "runs": [normal, stress],
            **_qualification(normal, stress), "wall_s": perf_counter() - started}


def _prepare_pressure_validation(ledger, device):
    """Replay the existing pilot, ladder, and held-out measurements for provenance."""
    started = perf_counter()
    trial_options = {"steps": CALIBRATION_STEPS, "eval_steps": CALIBRATION_EVAL_SEQUENCES}
    original = make_trial(ledger, "fit_calibration", 1001, SMALL, **trial_options)
    screen = make_trial(ledger, "pressure_development", 2002, SMALL, **trial_options)
    isolation = audit_trial_isolation((original, screen))
    if not isolation["passed"]:
        raise ValueError(f"pressure screening leakage: {isolation['errors']}")
    original_result = _calibrate(original, device)

    screen_started = perf_counter()
    normal = _calibration_run(screen, "normal", 1.0, device)
    candidates = []
    for multiplier in PRESSURE_MULTIPLIERS:
        stress = _calibration_run(screen, "stress", multiplier, device)
        candidates.append({"multiplier": multiplier, "stress_run": stress, **_qualification(normal, stress)})
    screen_wall = perf_counter() - screen_started
    heldout = make_trial(ledger, "pressure_heldout", 1002, SMALL, **trial_options)
    trials = (original, screen, heldout)
    isolation = audit_trial_isolation(trials)
    if not isolation["passed"]:
        raise ValueError(f"pressure holdout leakage: {isolation['errors']}")
    confirmation = _calibrate(heldout, device, ORIGINAL_PRESSURE_MULTIPLIER)
    confirmed = confirmation["qualified"]
    return original_result, {
        "method": REFERENCE, "architecture": SMALL, "base_lr": CALIBRATION_LR,
        "train_steps_per_run": CALIBRATION_STEPS, "evaluation_sequences_per_domain": CALIBRATION_EVAL_SEQUENCES,
        "scope": "The held-out verdict applies to the 2x64 AdamW reference at base LR 0.003. Each formal method uses the original 32x stress multiplier on its own selected base LR at both widths.",
        "screen_policy": "Replay the previously measured fixed ladder for provenance. The formal multiplier is fixed at the original 32x.",
        "comparison_policy": "Run optimizer development and formal comparisons under the fixed 32x design regardless of the calibration verdict.",
        "development_screen": {"normal": normal, "candidates": candidates, "wall_s": screen_wall},
        "selected_multiplier": ORIGINAL_PRESSURE_MULTIPLIER, "heldout_confirmation": confirmation,
        "confirmed": confirmed, "status": "confirmed" if confirmed else "heldout_failed",
        "stability_interpretation": "pressure_confirmed_for_reference" if confirmed else "descriptive_only",
        "wall_s": perf_counter() - started,
    }, trials


def _select_rates(trial, device, multiplier):
    methods = {}
    for method in OPTIMIZER_NAMES:
        started = perf_counter()
        candidates = []
        for lr in LR_CANDIDATES[method]:
            runs = [_run(trial, method, regime, lr, device,
                         checkpoints=(len(trial.train),), pressure_multiplier=multiplier) for regime in REGIMES]
            score = _finite_mean(run["endpoint"][domain]["nll"] for run in runs for domain in DOMAINS)
            candidates.append({"base_lr": lr, "score_nll": score, "runs": runs})
        best = min(candidates, key=lambda row: (math.inf if row["score_nll"] is None else row["score_nll"],
                                                row["base_lr"]))
        methods[method] = {
            "selected_base_lr": best["base_lr"], "selected_score_nll": best["score_nll"],
            "all_candidates_nonfinite": all(row["score_nll"] is None for row in candidates),
            "wall_s": perf_counter() - started, "candidates": candidates,
            "train_steps": len(candidates) * len(REGIMES) * len(trial.train),
            "train_target_tokens": sum(run["target_tokens_consumed"] for row in candidates for run in row["runs"]),
        }
    return methods


def _balanced_groups(rows, trial):
    return (
        len({row["initial_model_sha256"] for row in rows}) == 1
        and {row["consumed_batch_order_sha256"] for row in rows} == {trial.train.batch_order_hash}
        and {row["train_steps"] for row in rows} == {len(trial.train)}
        and {row["target_tokens_consumed"] for row in rows} == {len(trial.train) * BATCH_SIZE * trial.config.seq_len}
        and all(row["target_tokens_consumed"] == row["target_words_consumed"] for row in rows)
    )


def _wlt_pair(left, right):
    if left is None or right is None:
        return "tie" if left is right else "loss" if left is None else "win"
    if abs(left - right) <= TIE_NLL:
        return "tie"
    return "win" if left < right else "loss"


def _comparisons(rows_by_method):
    results = []
    for left, right in combinations(OPTIMIZER_NAMES, 2):
        for metric in (*DOMAINS, "mean"):
            def value(row):
                if metric == "mean":
                    return _finite_mean(row["endpoint"][domain]["nll"] for domain in DOMAINS)
                return row["endpoint"][metric]["nll"]

            pairs = []
            for seed in sorted(rows_by_method[left]):
                a, b = value(rows_by_method[left][seed]), value(rows_by_method[right][seed])
                pairs.append({"seed": seed, "left_nll": a, "right_nll": b, "left_outcome": _wlt_pair(a, b)})
            results.append({"left": left, "right": right, "metric": metric,
                            "left_win_tie_loss": [sum(pair["left_outcome"] == key for pair in pairs)
                                                  for key in ("win", "tie", "loss")],
                            "seeds": pairs})
    return results


def _summary(runs, seeds):
    conditions, state_peaks, degradation = {}, {}, []
    index = {(row["seed"], row["architecture"], row["regime"], row["method"]): row for row in runs}
    for architecture in CONFIGS:
        conditions[architecture] = {}
        state_peaks[architecture] = {}
        for regime in REGIMES:
            rows = {method: {seed: index[seed, architecture, regime, method] for seed in seeds}
                    for method in OPTIMIZER_NAMES}
            key_results = _comparisons(rows)
            by_method = {}
            for method, group in rows.items():
                trials = tuple(group.values())
                by_method[method] = {
                    "mean_endpoint_nll": {domain: _finite_mean(row["endpoint"][domain]["nll"] for row in trials)
                                          for domain in DOMAINS},
                    "mean_endpoint_ppl": {domain: _finite_mean(row["endpoint"][domain]["ppl"] for row in trials)
                                          for domain in DOMAINS},
                    **{key: sum(row[key] for row in trials) for key in
                       ("train_steps", "nonfinite_step_count", "severe_train_loss_step_count",
                        "nonfinite_eval_count", "severe_eval_count")},
                    "nonfinite_step_rate": sum(row["nonfinite_step_count"] for row in trials) /
                                           sum(row["train_steps"] for row in trials),
                    "pooled_step_p50_ms": 1000 * statistics.median(
                        sample for row in trials for sample in row["timing"]["step_seconds"]),
                    "sum_training_wall_s": sum(row["timing"]["training_wall_s"] for row in trials),
                    "peak_state_bytes": {key: max(row["state_peak_bytes"][key] for row in trials)
                                         for key in STATE_METRICS},
                }
            conditions[architecture][regime] = {"methods": by_method, "paired_comparisons": key_results}
        for method in OPTIMIZER_NAMES:
            state_peaks[architecture][method] = {
                key: max(conditions[architecture][regime]["methods"][method]["peak_state_bytes"][key]
                         for regime in REGIMES) for key in STATE_METRICS
            }
            degradation.extend(_paired_delta(index[seed, architecture, "normal", method],
                                             index[seed, architecture, "stress", method]) for seed in seeds)
    return {"conditions": conditions, "stress_degradation_by_seed": degradation}, state_peaks


def run_optimizer_experiment(seeds, device="cpu", *, quick=False):
    """Run the isolated calibration and development before materializing any formal data."""
    seeds = tuple(seeds)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) for seed in seeds):
        raise ValueError("optimizer experiment requires a nonempty sequence of integer seeds")
    seeds = tuple(int(seed) for seed in seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("optimizer experiment requires unique seeds")
    device = torch.device(device)
    old_threads = torch.get_num_threads()
    if device.type == "cpu" and old_threads != 1:
        torch.set_num_threads(1)
    try:
        return _experiment(seeds, device, quick)
    finally:
        if torch.get_num_threads() != old_threads:
            torch.set_num_threads(old_threads)


def _experiment(seeds, device, quick):
    start = perf_counter()
    ledger = StressDataLedger(device)
    eval_steps = 8 if quick else 32
    budgets = QUICK_STEPS if quick else FORMAL_STEPS
    multiplier = ORIGINAL_PRESSURE_MULTIPLIER
    calibration, pressure_validation, pressure_trials = _prepare_pressure_validation(ledger, device)
    screen = pressure_validation["development_screen"]
    confirmation = pressure_validation["heldout_confirmation"]
    screen_runs = [screen["normal"], *(row["stress_run"] for row in screen["candidates"])]
    confirmation_runs = confirmation["runs"]
    calibration_runs = calibration["runs"] + screen_runs + confirmation_runs

    development_trial = make_trial(ledger, "development", 2001, SMALL,
                                   steps=4 if quick else 20, eval_steps=eval_steps)
    isolation = audit_trial_isolation((*pressure_trials, development_trial))
    if not isolation["passed"]:
        raise ValueError(f"optimizer development leakage: {isolation['errors']}")
    started = perf_counter()
    development = _select_rates(development_trial, device, multiplier)
    development_wall = perf_counter() - started
    selected = {method: record["selected_base_lr"] for method, record in development.items()}
    development_runs = [run for record in development.values()
                        for row in record["candidates"] for run in row["runs"]]

    formal = tuple(make_trial(ledger, "formal", seed, architecture, steps=budgets[architecture], eval_steps=eval_steps)
                   for seed in seeds for architecture in CONFIGS)
    isolation = audit_trial_isolation((*pressure_trials, development_trial, *formal))
    if not isolation["passed"]:
        raise ValueError(f"formal data isolation violated: {isolation['errors']}")
    runs, balance = [], []
    for trial in formal:
        steps = len(trial.train)
        rows = [_run(trial, method, regime, selected[method], device,
                     checkpoints=tuple(steps * quarter // 4 for quarter in range(1, 5)),
                     pressure_multiplier=multiplier) for regime in REGIMES for method in OPTIMIZER_NAMES]
        runs.extend(rows)
        balance.append(_balanced_groups(rows, trial))
    summary, state_peaks = _summary(runs, seeds)
    all_runs = calibration_runs + development_runs + runs
    started = perf_counter()
    # Qwen runs once in the full experiment; the local smoke exercises both LM widths only.
    qwen_state = {"status": "skipped_quick"} if quick else measure_qwen_layer0_optimizer_states(device=str(device))
    qwen_wall = perf_counter() - started

    gates = {
        "content_and_seed_isolation": isolation["passed"],
        "calibration_pairing": _balanced_groups(calibration["runs"], pressure_trials[0]),
        "pressure_ladder_and_pairing": (tuple(row["multiplier"] for row in screen["candidates"]) == PRESSURE_MULTIPLIERS
                                        and _balanced_groups(screen_runs, pressure_trials[1])),
        "complete_paired_comparison": len(runs) == len(seeds) * len(CONFIGS) * len(REGIMES) * len(OPTIMIZER_NAMES),
        "stress_schedule_and_actual_gradient_pulse": (
            all(tuple(pulse["step"] for pulse in row["pressure_pulses"]) ==
                (expected_pulses(row["train_steps"]) if row["regime"] == "stress" else ())
                for row in all_runs)
            and any(row["pressure_first_pulse_verified"] is True for row in all_runs)
            and all(row["pressure_first_pulse_verified"] is not False for row in all_runs)
        ),
        "timed_audited_steps": all(len(row["timing"]["step_seconds"]) == row["train_steps"]
                                   and all(sample > 0 for sample in row["timing"]["step_seconds"])
                                   for row in all_runs),
        "pressure_heldout_pairing": (
            _balanced_groups(confirmation_runs, pressure_trials[2])
            and confirmation["multiplier"] == multiplier
            and confirmation_runs[1]["applied_lr_multiplier"] == confirmation["multiplier"]
        ),
        "development_pairing": _balanced_groups(development_runs, development_trial),
        "formal_pairing": all(balance),
        "development_candidate_budget": all(len(row["candidates"]) == 3 and
                                            row["train_steps"] == len(development_trial.train) * 6
                                            for row in development.values()),
        "unseen_formal_width": all(row["architecture"] == SMALL for row in calibration_runs + development_runs)
                               and any(row["architecture"] == WIDE for row in runs),
        "shared_fixed_multiplier": all(row["applied_lr_multiplier"] ==
                                       (multiplier if row["regime"] == "stress" else 1.0)
                                       for row in development_runs + runs),
        "tri_factorized_state_every_step": all(row["tri_axis_layout_checks"] == row["train_steps"] + 1
                                               for row in all_runs if row["method"] == HYBRID),
        "quarter_checkpoints": all([point["fraction"] for point in row["checkpoints"]] == [0.25, 0.5, 0.75, 1.0]
                                   for row in runs),
    }
    pressure_data = {trial.role: trial.audit() for trial in pressure_trials}
    return {
        "optimizer_comparison_status": "completed",
        "protocol": {
            "seeds": seeds, "quick": quick, "device": str(device), "torch_intraop_threads": torch.get_num_threads(),
            "methods": OPTIMIZER_NAMES, "architectures": {key: asdict(config) for key, config in CONFIGS.items()},
            "formal_steps_per_run": budgets, "batch_size": BATCH_SIZE, "epochs": 1,
            "objective": "Unweighted mean causal next-word cross entropy over target tokens; one word per token.",
            "regimes": REGIMES, "evaluation_domains": DOMAINS, "evaluation_sequences_per_domain": eval_steps,
            "weight_decay": WEIGHT_DECAY, "pressure": {**PRESSURE, "learning_rate_multiplier": multiplier},
            "selection": "Minimize equal-weight mean endpoint NLL across both domains and both regimes on development only. Nonfinite scores rank last; ties use lower base LR.",
            "calibration_min_endpoint_rise_nats_per_token": CALIBRATION_MIN_NLL_RISE,
            "calibration_alternate_criteria": "Increased nonfinite step rate or stress-only nonfinite endpoint.",
            "paired_severe_rise_nats_per_token": PAIRED_SEVERE_NLL_RISE,
            "severe_loss_above_uniform_nats_per_token": SEVERE_ABOVE_UNIFORM_NLL,
            "paired_tie_nats_per_token": TIE_NLL,
            "nll_unit": "nats per target token", "ppl_unit": "dimensionless",
            "nonfinite_step_policy": "Consume the full batch budget. Skip an optimizer update on nonfinite loss or gradient and record any nonfinite post-step parameter.",
            "timed_step_scope": "Each observed step includes ordered batch hashing, forward/backward, optimizer update or recorded skip, pressure, finiteness and persistent storage checks. Held-out evaluation and initialization are timed separately.",
            "state_peak_scope": "Sampled maximum of actual optimizer-owned persistent storage and controls at initialization and each optimizer step. Parameters and gradients are reported separately.",
        },
        "engineering_gates": gates, "calibration": calibration, "pressure_validation": pressure_validation,
        "development": {"methods": development, "selected_base_lrs": selected, "selection_wall_s": development_wall},
        "data_isolation": isolation,
        "data": {**pressure_data, "development": development_trial.audit(),
                  "formal": [trial.audit() for trial in formal]},
        "runs": runs, "summary": summary, "state_peaks": state_peaks, "qwen_state": qwen_state,
        "timing": {
            "wall_s": perf_counter() - start, "calibration_wall_s": calibration["wall_s"],
            "pressure_validation_wall_s": pressure_validation["wall_s"],
            "selection_wall_s": development_wall, "qwen_state_wall_s": qwen_wall,
            "formal_run_wall_s": sum(row["timing"]["wall_s"] for row in runs),
            "formal_initialization_wall_s": sum(row["timing"]["initialization_wall_s"] for row in runs),
            "formal_training_wall_s": sum(row["timing"]["training_wall_s"] for row in runs),
            "formal_evaluation_wall_s": sum(row["timing"]["evaluation_wall_s"] for row in runs),
        },
    }
