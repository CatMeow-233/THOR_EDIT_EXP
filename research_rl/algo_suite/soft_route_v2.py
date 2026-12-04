"""Feature-only mixtures on the unchanged V1/V2 synthesis world."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from time import perf_counter_ns

import numpy as np

from . import editing as v1
from . import synthesis_v2 as v2

V1 = "v1_block_routed_synthesis"
HARD = "v2_hard_top1_routed"
SOFT = "v2_soft_temp_mixture"
TOPK = "v2_topk_confidence_mix"
METHODS = (V1, HARD, SOFT, TOPK)
TWO_UNSEEN_PAIRS = v2._UNSEEN_PAIRS[:2]

_MODULE = "soft_route_v2"
_TEMPERATURE = 8.0
_TOP1_CONFIDENCE = 0.90
_OLD_MARGIN_QUANTILE = 0.975
_SCORE_FLOOR_QUANTILE = 0.01
_MIXTURE_ATOL = 1e-12
_COEFFICIENT_FIELDS = {"quadratic", "offsets", "base", "expert_updates", "min_base_margin", "minimum_score"}

check_thresholds = v2.check_thresholds
check_router_metadata = v2.check_router_metadata


def check_threshold_contract(checker=None) -> dict:
    """Audit the callable against literal V1 thresholds and inclusive boundaries."""
    checker = check_thresholds if checker is None else checker
    drop, kl = 0.15, 0.075
    cases = {
        "just_below_both": (math.nextafter(drop, -math.inf), math.nextafter(kl, -math.inf)),
        "exact_old_drop": (drop, 0.0),
        "exact_logit_kl": (0.0, kl),
    }
    checks = {name: checker(*values) for name, values in cases.items()}
    passed = all(row.get("pass") is (name == "just_below_both")
                 and row.get("collapsed") is (name != "just_below_both")
                 and row.get("old_drop_gte") == drop and row.get("logit_kl_gte") == kl
                 and row.get("old_drop_crossed") is (name == "exact_old_drop")
                 and row.get("kl_crossed") is (name == "exact_logit_kl")
                 for name, row in checks.items())
    return {"pass": passed, "case_count": len(checks), "by_case": checks}


def check_mixture_weights(weights) -> dict:
    """Check every executed row, including the base weight at column zero."""
    invalid = {"pass": False, "row_count": 0, "invalid_weight_matrix": True}
    try:
        weights = np.asarray(weights, dtype=float)
    except (TypeError, ValueError):
        return invalid
    if weights.ndim != 2 or min(weights.shape) == 0 or not np.isfinite(weights).all():
        return invalid
    errors = np.abs(weights.sum(axis=1) - 1.0)
    invalid_rows = int(np.count_nonzero((weights < 0.0).any(axis=1) | (errors > _MIXTURE_ATOL)))
    return {"pass": invalid_rows == 0, "row_count": len(weights), "invalid_rows": invalid_rows,
            "max_abs_row_sum_error": float(errors.max()), "min_weight": float(weights.min())}


def _router_scores(features, quadratic, offsets):
    return np.einsum("nbq,sbq->ns", v2._quadratic_features(features), quadratic) + offsets


def _probabilities(scores):
    scaled = (scores - scores.max(axis=1, keepdims=True)) / _TEMPERATURE
    likelihood = np.exp(scaled)
    return likelihood / likelihood.sum(axis=1, keepdims=True)


def _mixture_weights(scores, min_base_margin, minimum_score, *, topk):
    expert_scores = scores[:, 1:]
    best = expert_scores.argmax(axis=1)
    rows = np.arange(len(scores))
    best_scores = expert_scores[rows, best]
    rejected = (best_scores - scores[:, 0] < min_base_margin) | (best_scores < minimum_score)

    if topk:
        expert_prob = _probabilities(expert_scores)
        weights = np.zeros_like(scores)
        weights[rows, best + 1] = 1.0
        if expert_scores.shape[1] >= 2:
            mixed = (expert_prob[rows, best] < _TOP1_CONFIDENCE) & ~rejected
            runner_up = expert_scores.copy()
            runner_up[rows, best] = -np.inf
            second = runner_up.argmax(axis=1)
            selected_rows = rows[mixed]
            top2_slots = np.column_stack((best[mixed], second[mixed]))
            top2 = _probabilities(expert_scores[selected_rows[:, None], top2_slots])
            weights[selected_rows[:, None], top2_slots + 1] = top2
    else:
        weights = _probabilities(scores)

    weights[rejected] = 0.0
    weights[rejected, 0] = 1.0
    return weights


def _predict_mixture(x, coefficients, *, topk):
    if not isinstance(coefficients, dict) or coefficients.keys() != _COEFFICIENT_FIELDS:
        raise ValueError("unexpected or missing mixture model coefficient fields")
    x = np.asarray(x, dtype=float)
    base = np.asarray(coefficients["base"], dtype=float)
    updates = np.asarray(coefficients["expert_updates"], dtype=float)
    quadratic = np.asarray(coefficients["quadratic"], dtype=float)
    offsets = np.asarray(coefficients["offsets"], dtype=float)
    margin = float(coefficients["min_base_margin"])
    floor = float(coefficients["minimum_score"])
    if (x.ndim != 3 or x.shape[1:] != v2._SHAPE or base.shape != v2._SHAPE
            or updates.ndim != 3 or updates.shape[1:] != v2._SHAPE or not len(updates)
            or quadratic.shape != (len(updates) + 1, v2._SHAPE[0], len(v2._COL))
            or offsets.shape != (len(updates) + 1,) or margin < v2._ROUTER_REJECTION_MARGIN
            or not all(np.isfinite(array).all() for array in (x, base, updates, quadratic, offsets, margin, floor))):
        raise ValueError("invalid mixture inputs or fitted coefficients")
    scores = _router_scores(x, quadratic, offsets)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite mixture router scores")
    weights = _mixture_weights(scores, margin, floor, topk=topk)
    # Each expert is base + its slot delta. The simplex leaves one copy of the base.
    logits = v1._logits(x, base)
    for slot, update in enumerate(updates, 1):
        active = weights[:, slot] > 0.0
        logits[active] += weights[active, slot] * v1._logits(x[active], update)
    return logits, weights


def predict_soft_temp_mixture(x, coefficients, /):
    """Return logits and executed [base, experts...] weights from temperature softmax."""
    return _predict_mixture(x, coefficients, topk=False)


def predict_topk_confidence_mix(x, coefficients, /):
    """Return logits and executed [base, experts...] weights from confidence-based Top1/Top2."""
    return _predict_mixture(x, coefficients, topk=True)


def mixture_coefficients(base, hard_model: dict, calibration: dict) -> dict:
    """Materialize the predictor's whitelist from an isolated model and frozen thresholds."""
    return {**hard_model["router"], "base": base, "expert_updates": v2._expand_slots(hard_model["slots"]),
            "min_base_margin": calibration["min_base_margin"], "minimum_score": calibration["minimum_score"]}


def _records_with_input_hashes(records, batch_groups):
    result = []
    for row in records:
        parts = row["id"].split(":")
        record = {**row, "id": ":".join((*parts[:2], _MODULE, *parts[3:]))}
        if len(parts) == 6 and (row["role"], parts[-2]) in batch_groups:
            features = batch_groups[row["role"], parts[-2]].x[int(parts[-1])]
            record["input_sha256"] = v1._sha(features.tolist())
        result.append(record)
    return result


def _support_records(data):
    support = data.v1_support
    groups = {("train_old_support", "old"): support.old, ("train_gate_old_probe", "old"): data.gate_old,
              ("train_router_old_support", "old"): data.router_old, (v2._REPAIR_OLD_ROLE, "old"): data.repair_old}
    for role, batches in (("train_retrieval_support", support.prior_pairs), ("train_adaptation_support", support.new_tasks),
                          ("train_router_new_support", data.router_tasks), (v2._REPAIR_NEW_ROLE, data.repair_tasks)):
        groups.update({(role, str(index)): batch for index, batch in enumerate(batches)})
    return _records_with_input_hashes(data.records, groups)


def _evaluation_records(evaluation):
    groups = {("eval_old_probe", "old"): evaluation.old}
    groups.update({("eval_new_target", str(index)): batch for index, batch in enumerate(evaluation.tasks)})
    groups.update({("eval_paraphrase_behavior", str(index)): batch for index, batch in enumerate(evaluation.shifted)})
    groups.update({("eval_unseen_combo", f"{pair[0]}-{pair[1]}"): batch
                   for pair, batch in zip(v2._UNSEEN_PAIRS, evaluation.unseen, strict=True)})
    return _records_with_input_hashes(evaluation.records, groups)


def check_unseen_isolation(training_records, evaluation_records, *, expected_training_records=None) -> dict:
    """Check every keyed evaluation role for overlap, including renamed or relabelled inputs."""
    for records in (training_records, evaluation_records):
        if not isinstance(records, list) or not records or any(
                not isinstance(row, dict) or any(not isinstance(row.get(key), str) for key in
                                                 ("id", "role", "content_sha256"))
                or "input_sha256" in row and not isinstance(row["input_sha256"], str) for row in records):
            return {"pass": False, "invalid_ledger_count": 1}
    expected = training_records if expected_training_records is None else expected_training_records
    all_record_overlap = v1._record_gate(training_records, expected, evaluation_records)
    train_inputs = {row["input_sha256"] for row in training_records if "input_sha256" in row}
    role_counts = Counter(row["role"] for row in evaluation_records)
    input_overlap_by_role = defaultdict(set)
    unseen_groups = Counter()
    for row in evaluation_records:
        if row.get("input_sha256") in train_inputs:
            input_overlap_by_role[row["role"]].add(row["input_sha256"])
        if row["role"] == "eval_unseen_combo" and "input_sha256" in row:
            unseen_groups[row["id"].rsplit(":", 2)[-2]] += 1
    expected_groups = {f"{a}-{b}": 320 for a, b in v2._UNSEEN_PAIRS}
    expected_roles = {"eval_old_probe": 640, "eval_new_target": 320 * len(v1._EDIT_PAIRS),
                      "eval_paraphrase_behavior": 320 * len(v1._EDIT_PAIRS),
                      "eval_paraphrase_request": len(v1._EDIT_PAIRS),
                      "eval_unseen_combo": sum(expected_groups.values())}
    bad_training_roles = sum(not row["role"].startswith("train_") or "unseen" in row["role"]
                             for row in training_records)
    pair_overlap = len(set(v2._UNSEEN_PAIRS) & set((*v1._TRAIN_PAIRS, *v1._EDIT_PAIRS)))
    input_overlap = sum(map(len, input_overlap_by_role.values()))
    return {**all_record_overlap, "pass": (all_record_overlap["pass"] and input_overlap == 0
                                           and unseen_groups == expected_groups and role_counts == expected_roles
                                           and bad_training_roles == pair_overlap == 0),
            "evaluation_role_counts": dict(role_counts), "unseen_pair_counts": dict(unseen_groups),
            "input_overlap": input_overlap, "input_overlap_by_role": {key: len(hashes)
                                                                        for key, hashes in input_overlap_by_role.items()},
            "bad_training_roles": bad_training_roles, "unseen_pair_overlap": pair_overlap}


def _settings():
    return {"temperature": _TEMPERATURE, "top1_expert_posterior_gte": _TOP1_CONFIDENCE,
            "old_margin_quantile": _OLD_MARGIN_QUANTILE, "score_floor_quantile": _SCORE_FLOOR_QUANTILE,
            "min_v2_margin": v2._ROUTER_REJECTION_MARGIN, "calibration_role": "train_gate_old_probe"}


def _calibrate(router, old_features):
    scores = _router_scores(old_features, np.asarray(router["quadratic"]), np.asarray(router["offsets"]))
    expert_margin = scores[:, 1:].max(axis=1) - scores[:, 0]
    return {"min_base_margin": max(v2._ROUTER_REJECTION_MARGIN, float(np.quantile(expert_margin, _OLD_MARGIN_QUANTILE))),
            "minimum_score": float(np.quantile(scores.max(axis=1), _SCORE_FLOOR_QUANTILE)),
            "calibration_examples": len(scores)}


def _plan_from_data(seed, data, anchored):
    original = v2._plan_from_data(seed, data, anchored)
    hard = original["methods"][v2.ISOLATED]
    return {"seed": seed, "schema_version": 1, "base_sha256": original["base_sha256"],
            "methods": {V1: original["methods"][V1], HARD: hard},
            "v1_routing": [{"assignments": [{"block": row["block"], "task_index": row["task_index"]}
                                            for row in trace["routing_decisions"] + trace["routing_budget_fill"]]}
                           for trace in anchored["prefix_trace"]],
            "settings": _settings(), "calibration": [_calibrate(row["router"], data.gate_old.x) for row in hard],
            "records": _support_records(data)}


def plan_seed(seed: int) -> dict:
    """Build a JSON-serializable snapshot using public support, with no evaluation key."""
    seed = int(seed)
    data = v2._training_data(seed)
    anchored, _ = v2._v1_candidates(seed, data.v1_support)
    return _plan_from_data(seed, data, anchored)


def check_frozen_state(state: dict, expected: dict) -> dict:
    """Compare candidate values and calibration against independently rebuilt support."""
    fields = ("seed", "schema_version", "base_sha256", "methods", "v1_routing", "settings", "calibration")
    try:
        actual_sha = v1._sha([state.get(field) for field in fields])
        expected_sha = v1._sha([expected[field] for field in fields])
    except (TypeError, ValueError, OverflowError) as exc:
        return {"pass": False, "error": str(exc)}
    return {"pass": actual_sha == expected_sha, "actual_sha256": actual_sha, "expected_sha256": expected_sha}


def check_metadata_invariance(predictor, evaluation, coefficients, original=None) -> dict:
    """Run the same prediction entry against stripped, replaced and reversed sample envelopes."""
    batches = (evaluation.old, *evaluation.tasks, *evaluation.shifted, *evaluation.unseen)
    labels = np.concatenate([batch.y for batch in batches])
    tasks = np.repeat(np.arange(len(batches)), [len(batch.y) for batch in batches])
    envelopes = [{"x": x, "labels": label, "task_id": task}
                 for x, label, task in zip(evaluation.features, labels, tasks, strict=True)]
    removed = [{"x": row["x"]} for row in envelopes]
    replaced = [{"x": row["x"], "labels": -row["labels"], "task_id": -row["task_id"] - 1} for row in envelopes]
    if original is None:
        original = predictor(evaluation.features, coefficients)

    matches = {}
    for variant, rows in (("removed", removed), ("replaced", replaced), ("reversed", replaced[::-1])):
        logits, weights = predictor(np.stack([row["x"] for row in rows]), coefficients)
        if variant == "reversed":
            logits, weights = logits[::-1], weights[::-1]
        matches[variant] = {"logit_match_count": int(np.count_nonzero(logits == original[0])),
                            "weight_match_count": int(np.count_nonzero(weights == original[1]))}

    injection_rejections = {}
    for key in ("task_id", "labels"):
        value = envelopes[0][key]
        try:
            predictor(evaluation.features[:1], {**coefficients, key: value})
        except ValueError:
            model_rejected = True
        else:
            model_rejected = False
        try:
            predictor(evaluation.features[:1], coefficients, **{key: value})
        except TypeError:
            argument_rejected = True
        else:
            argument_rejected = False
        injection_rejections[key] = {"coefficients": model_rejected, "keyword": argument_rejected}

    row_count, weight_count = len(labels), int(original[1].size)
    same_predictions = all(row == {"logit_match_count": row_count, "weight_match_count": weight_count}
                           for row in matches.values())
    rejected = all(all(row.values()) for row in injection_rejections.values())
    return {"pass": same_predictions and rejected, "examples_checked_elementwise": row_count,
            "weights_checked_elementwise": weight_count, "matches": matches, "injection_rejections": injection_rejections}


def _route_ratios(weights):
    active = np.count_nonzero(weights[:, 1:], axis=1)
    return {"base_fallback_rate": float(np.mean(active == 0)), "one_active_expert_rate": float(np.mean(active == 1)),
            "multiple_active_experts_rate": float(np.mean(active >= 2)),
            "full_expert_top1_rate": float(np.mean((active == 1) & (weights[:, 0] == 0.0))),
            "mean_base_weight": float(weights[:, 0].mean()), "mean_expert_weights": weights[:, 1:].mean(axis=0).tolist(),
            "dominant_slot_ratios": (np.bincount(weights.argmax(axis=1), minlength=weights.shape[1]) / len(weights)).tolist()}


def _routing_metrics(evaluation, weights, prefix):
    task_count = len(evaluation.tasks)
    active_stop = evaluation.slices[prefix].stop
    shifted_start = evaluation.slices[task_count + 1].start
    shifted_stop = evaluation.slices[task_count + prefix].stop
    unseen_sections = evaluation.slices[1 + 2 * task_count:]
    by_role = {"old_probe": _route_ratios(weights[evaluation.slices[0]]),
               "target_prefix": _route_ratios(weights[evaluation.slices[1].start:active_stop]),
               "shifted_prefix": _route_ratios(weights[shifted_start:shifted_stop]),
               "unseen_all": _route_ratios(weights[unseen_sections[0].start:])}
    by_pair = {f"{a}-{b}": _route_ratios(weights[section])
               for (a, b), section in zip(v2._UNSEEN_PAIRS, unseen_sections, strict=True)}
    return {"route_semantics": "feature_only_expert_slots", "route_ratios": _route_ratios(weights),
            "route_ratios_by_role": by_role, "route_ratios_by_unseen_pair": by_pair,
            "router_old_fallback_rate": by_role["old_probe"]["base_fallback_rate"],
            "router_unseen_fallback_rate": by_role["unseen_all"]["base_fallback_rate"]}


def _static_routing_metrics(trace):
    assignments = trace["assignments"]
    task_assignments = Counter(row["task_index"] for row in assignments)
    block_assignments = Counter(row["block"] for row in assignments)
    return {"route_semantics": "static_block_assignments", "static_block_assignments": assignments,
            "route_ratios": {"assignment_count": len(assignments),
                             "by_task": {str(i): count / len(assignments) for i, count in task_assignments.items()},
                             "by_block": {str(i): count / len(assignments) for i, count in block_assignments.items()}}}


def _accuracy_metrics(evaluation, reference, logits, prefix, method):
    batches = (evaluation.old, *evaluation.tasks, *evaluation.shifted, *evaluation.unseen)
    old_section = evaluation.slices[0]
    task_count = len(evaluation.tasks)
    acc = [v2._accuracy(logits[section], batch.y) for section, batch in zip(evaluation.slices, batches, strict=True)]
    base_acc = [v2._accuracy(reference[section], batch.y) for section, batch in zip(evaluation.slices, batches, strict=True)]
    old_drop = (base_acc[0] - acc[0] if method == V1
                else v2._accuracy_drop(reference[old_section], logits[old_section], evaluation.old.y))
    kl = v1._logit_kl(reference[old_section], logits[old_section])
    merged_acc = float(np.mean(acc[1:prefix + 1]))
    base_merged_acc = float(np.mean(base_acc[1:prefix + 1]))
    start_unseen = 1 + 2 * task_count
    unseen_acc = acc[start_unseen:]
    unseen_by_pair = {f"{a}-{b}": rate for (a, b), rate in zip(v2._UNSEEN_PAIRS, unseen_acc, strict=True)}
    two_acc = [unseen_by_pair[f"{a}-{b}"] for a, b in TWO_UNSEEN_PAIRS]
    collapse = check_thresholds(old_drop, kl)
    return {"prefix": prefix, "tasks": prefix, "task_count": prefix, "task_acc": acc[1:task_count + 1],
            "merged_task_mean_acc": merged_acc, "base_merged_task_mean_acc": base_merged_acc,
            "merged_task_gain_vs_base": merged_acc - base_merged_acc,
            "all_task_mean_acc": float(np.mean(acc[1:task_count + 1])),
            "shifted_merged_task_mean_acc": float(np.mean(acc[task_count + 1:task_count + prefix + 1])),
            "base_old_capability_acc": base_acc[0], "old_capability_acc": acc[0], "old_capability_drop": old_drop,
            "logit_kl": kl, "collapsed": collapse["collapsed"], "collapse_threshold_result": collapse,
            "unseen_combo_acc": float(np.mean(unseen_acc)), "unseen_combo_task_acc": unseen_acc,
            "base_unseen_combo_acc": float(np.mean(base_acc[start_unseen:])), "unseen_accuracy_by_pair": unseen_by_pair,
            "two_unseen_combo_acc": float(np.mean(two_acc)), "two_unseen_combo_task_acc": two_acc}


def _score_candidate(name, prefix, state, data, evaluation, reference):
    base = data.v1_support.world.base
    features = evaluation.features
    new_method = name in (SOFT, TOPK)
    predictor = coefficients = weights = None
    calibration_queries = 0
    if name == V1:
        candidate = state["methods"][V1][prefix - 1]
        blocks, shared = v1._candidate(candidate)
        start = perf_counter_ns()
        logits = v1._logits(features, shared)
        elapsed = perf_counter_ns() - start
        routes = _static_routing_metrics(state["v1_routing"][prefix - 1])
        budget = v1.check_edit_budget(base, shared, blocks, k=v1._SYNTH_K, target_norm=v1._SYNTH_NORM)
        costs = {"router_fit_examples": 0, "router_inference_queries": 0, "expert_logit_queries": 0}
        inference_entry = "editing._logits on editing._synthesis_candidates block_routed_synthesis"
    else:
        candidate = state["methods"][HARD][prefix - 1]
        updates = v2._expand_slots(candidate["slots"])
        calibration = state["calibration"][prefix - 1]
        if new_method:
            predictor = predict_soft_temp_mixture if name == SOFT else predict_topk_confidence_mix
            coefficients = mixture_coefficients(base, candidate, calibration)
            start = perf_counter_ns()
            logits, weights = predictor(features, coefficients)
            elapsed = perf_counter_ns() - start
            calibration_queries = calibration["calibration_examples"]
            inference_entry = predictor.__name__
        else:
            start = perf_counter_ns()
            choices = v2.predict_router(features, candidate["router"])
            logits = v2._routed_logits(features, base, updates, choices)
            elapsed = perf_counter_ns() - start
            weights = np.eye(len(updates) + 1)[choices]
            inference_entry = "synthesis_v2.predict_router + synthesis_v2._routed_logits"
        routes = _routing_metrics(evaluation, weights, prefix)
        routes["expert_groups"] = candidate["groups"]
        budget = v2.check_write_budget(base, base, v1._SYNTH_NORM * math.sqrt(len(updates)), expert_updates=updates)
        budget["pass"] = (budget["pass"] and budget["shared_base_write_norm"] == 0.0
                          and all(norm <= v1._SYNTH_NORM + v1._NORM_ATOL for norm in budget["expert_write_norms"])
                          and all(len(slot["blocks"]) == v1._SYNTH_K for slot in candidate["slots"]))
        costs = {"router_fit_examples": len(data.router_old.x) + sum(len(batch.x) for batch in data.router_tasks[:prefix]),
                 "router_inference_queries": len(features), "router_classes_per_example": len(updates) + 1,
                 "expert_logit_queries": int(np.count_nonzero(weights[:, 1:]))}
    costs.update({"calibration_router_queries": calibration_queries, "evaluation_candidate_examples": len(features),
                  "evaluation_reference_examples": len(reference), "base_or_shared_logit_queries": len(features)})
    parameters = v2._count_parameters(candidate)
    parameters["calibration_extra_params"] = 2 if new_method else 0
    parameters["extra_params"] += parameters["calibration_extra_params"]
    row = {**_accuracy_metrics(evaluation, reference, logits, prefix, name), **parameters, **routes,
           "base_params": int(base.size), "actual_write_norm": budget["actual_write_norm"],
           "actual_written_parameter_count": budget["actual_written_parameter_count"],
           "router_inference_queries": costs["router_inference_queries"], "costs": costs,
           "inference_entry": inference_entry, "inference_ms": elapsed / 1e6,
           "inference_ms_per_example": elapsed / len(features) / 1e6}
    if new_method:
        row["calibration"] = calibration
    audits = {"actual_write_budget": budget}
    if weights is not None:
        audits["mixture_simplex"] = check_mixture_weights(weights)
    if new_method:
        audits["router_metadata_isolation"] = check_metadata_invariance(predictor, evaluation, coefficients, (logits, weights))
    return row, audits


def _anchor_parity(anchored, expected, data, bases, evaluation, reference, methods):
    support = data.v1_support
    world = support.world
    truth_v1 = v1._synthesis_scores(world, evaluation.old, evaluation.tasks, anchored, anchored, bases, defaultdict(list))
    checked = []
    scalar_fields = ("merged_task_mean_acc", "all_task_mean_acc", "old_capability_acc", "old_capability_drop",
                     "logit_kl", "collapse_rate", "actual_write_norm")
    for name in (V1, HARD):
        collapse_count = 0
        for prefix, actual in enumerate(methods[name]["prefixes"], 1):
            if name == V1:
                truth = truth_v1[v2.V1_METHODS[V1]]["prefixes"][prefix - 1]
                fields = scalar_fields
            else:
                model = expected["methods"][HARD][prefix - 1]
                truth = v2._candidate_scores(v2.ISOLATED, prefix, model, evaluation, reference, support, defaultdict(list))
                collapse_count += truth["collapsed"]
                truth["collapse_rate"] = collapse_count / prefix
                fields = (*scalar_fields, "unseen_combo_acc", "router_old_fallback_rate", "router_unseen_fallback_rate")
            error = max(abs(actual[field] - truth[field]) for field in fields)
            exact = all(actual[field] == truth[field] for field in ("collapsed", "task_acc", "actual_written_parameter_count"))
            checked.append({"pass": exact and error <= 1e-12, "method": name, "prefix": prefix,
                            "maximum_absolute_metric_error": error})
    return {"pass": all(row["pass"] for row in checked), "check_count": len(checked), "checks": checked}


def score_seed(seed: int, evaluation_key: str, state: dict) -> dict:
    """Rebuild the world and support, then score the frozen plan on keyed evaluations."""
    if not isinstance(evaluation_key, str) or not evaluation_key or not isinstance(state, dict):
        raise ValueError("a nonempty evaluation key and frozen candidate dictionary are required")
    seed = int(seed)
    data = v2._training_data(seed)
    anchored, bases = v2._v1_candidates(seed, data.v1_support)
    expected = _plan_from_data(seed, data, anchored)
    replay = check_frozen_state(state, expected)

    world = data.v1_support.world
    evaluation = v2._evaluation_data(seed, evaluation_key, world)
    evaluation_records = _evaluation_records(evaluation)
    reference = v1._logits(evaluation.features, world.base)
    methods, audits = {}, defaultdict(list)
    for name in METHODS:
        rows, collapse_count = [], 0
        for prefix in range(1, len(v1._EDIT_PAIRS) + 1):
            row, checks = _score_candidate(name, prefix, state, data, evaluation, reference)
            collapsed = int(row["collapsed"])
            collapse_count += collapsed
            rows.append({**row, "round_collapse_count": collapsed, "collapse_count": collapse_count,
                         "cumulative_collapse_count": collapse_count, "collapse_rate": collapse_count / prefix})
            for gate, evidence in checks.items():
                audits[gate].append({**evidence, "method": name, "prefix": prefix})
        methods[name] = {**rows[-1], "prefixes": rows}

    support_records = state.get("records", [])
    gates = {"common_initialization": {"pass": state.get("base_sha256") == expected["base_sha256"],
                                       "base_sha256": expected["base_sha256"]},
             "frozen_support_candidate_replay": replay,
             "support_evaluation_isolation": v1._record_gate(support_records, expected["records"], evaluation_records),
             "unseen_combo_isolation": check_unseen_isolation(support_records, evaluation_records,
                                                              expected_training_records=expected["records"]),
             "collapse_threshold_boundaries": check_threshold_contract(),
             "anchor_parity": _anchor_parity(anchored, expected, data, bases, evaluation, reference, methods),
             **{name: {"pass": all(row["pass"] for row in checks), "check_count": len(checks), "checks": checks}
                for name, checks in audits.items()}}
    protocol = {"task_pairs": [list(pair) for pair in v1._EDIT_PAIRS],
                "unseen_pair_order": [list(pair) for pair in v2._UNSEEN_PAIRS],
                "two_reported_unseen_pairs": [list(pair) for pair in TWO_UNSEEN_PAIRS],
                "two_pair_selection": "first two in the original V2 lexicographic pair order, fixed before scoring",
                "evaluation_generator": "synthesis_v2._evaluation_data (V1 old/target/shift + V2 unseen)",
                "old_probe_examples": len(evaluation.old.x), "evaluation_examples": len(evaluation.features),
                "training_records": len(support_records), "evaluation_records": len(evaluation_records),
                "collapse_thresholds": {"old_capability_drop_gte": 0.15, "logit_kl_gte": 0.075},
                "calibration_source": _settings(), "calibration_is_support_only": True,
                "soft_route_rule": "softmax over base and all experts after old-margin and absolute-score rejection",
                "topk_route_rule": "on acceptance, expert posterior >= 0.90 uses Top1; otherwise normalize Top2",
                "hard_anchor": v2.ISOLATED, "hard_and_mixtures_share_experts": True,
                "input_sha256": "canonical JSON features only; text-request records use the original content hash",
                "inference_timing_scope": "one CPU inference batch including feature routing and logits where applicable"}
    return {"methods": methods, "gates": gates, "records": evaluation_records, "protocol": protocol}
