"""Support-only V1 readout diagnostics and fixed-expert CREST/ICER routing."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from . import editing as v1
from . import soft_route_v2 as soft_v2
from . import synthesis_v2 as v2
from .benchmark_gates import canonical_json, sha256
from .soft_route_v2 import check_mixture_weights, check_threshold_contract

INTERFACE_METHODS = tuple(v2.V1_METHODS)
HARD = "v2_hard_top1_anchor"
CREST = "crest_cosine_multiprototype"
ICER = "crest_plus_icer_inhibition"
MARGIN = "crest_margin_baseline"
COMPOSITION = "crest_icer_compositional"
ROUTING_METHODS = (HARD, CREST, ICER, MARGIN, COMPOSITION)
_MODULE = "three_interface_crest_icer"
_SHAPE = (v1._BLOCKS, v1._WIDTH)
_QUERY_DIM = 2 * v1._BLOCKS
_PROTOTYPES = 3
_PROTOTYPE_STEPS = 8
_NEGATIVES_PER_SOURCE = 88
_FIT_STEPS = 80
_FIT_LR = 0.08
_FIT_L2 = 0.01
_FIT_SHARPNESS = 8.0
_INITIAL_PENALTY = 0.05
_COMPOSITION_TEMPERATURE = 0.08
_READOUT_RIDGE = 0.10
_PREFIX_COUNT = len(v1._EDIT_PAIRS)
_REPAIR_ROLE = v2._REPAIR_OLD_ROLE
_SETTINGS = {
    "prototypes_per_slot_including_old": _PROTOTYPES,
    "spherical_cluster_iterations": _PROTOTYPE_STEPS,
    "negative_limit_per_slot_per_source": _NEGATIVES_PER_SOURCE,
    "inhibition_iterations": _FIT_STEPS,
    "inhibition_learning_rate": _FIT_LR,
    "inhibition_l2": _FIT_L2,
    "inhibition_logistic_sharpness": _FIT_SHARPNESS,
    "initial_penalty": _INITIAL_PENALTY,
    "composition_temperature": _COMPOSITION_TEMPERATURE,
    "readout_ridge": _READOUT_RIDGE,
}


def _check_frozen_array(before, after, *, expected_shape=None):
    first, second = np.asarray(before), np.asarray(after)
    valid = (first.shape == second.shape and first.dtype == second.dtype
             and first.dtype == np.float64 and np.isfinite(first).all() and np.isfinite(second).all()
             and (expected_shape is None or first.shape == expected_shape))
    first_bytes, second_bytes = first.tobytes(), second.tobytes()
    changed = (sum(a != b for a, b in zip(first_bytes, second_bytes, strict=True))
               if len(first_bytes) == len(second_bytes) else None)
    return {"pass": bool(valid and changed == 0), "changed_bytes": changed,
            "compared_bytes": len(first_bytes), "before_sha256": sha256(first_bytes),
            "after_sha256": sha256(second_bytes)}


def check_frozen_trunk(before, after) -> dict:
    """Compare snapshots of one actual V1 trunk before and after readout fitting."""
    return _check_frozen_array(before, after, expected_shape=_SHAPE)


def check_frozen_encoder(before, after) -> dict:
    """Compare all fixed CREST query directions, including individual float64 bits."""
    return _check_frozen_array(before, after, expected_shape=_SHAPE)


def _flip_bit(array):
    changed = np.array(array, copy=True, order="C")
    changed.view(np.uint8).flat[0] ^= 1
    return changed


def _audit_freeze(checker, before, after):
    observed = checker(before, after)
    injected = checker(before, _flip_bit(before))
    return {**observed, "pass": observed["pass"] and not injected["pass"] and injected["changed_bytes"] == 1,
            "one_bit_rejected": not injected["pass"], "injected_changed_bytes": injected["changed_bytes"]}


def _block_representation(x, trunk):
    # Each coordinate is the dot product of a fixed V1 block, in physical block order.
    blocks = np.einsum("nbd,bd->nb", x, trunk)
    original = v1._logits(x, trunk)
    # Preserve V1's reduction order to the last bit through one arithmetic sidecar.
    # Its size is bounded independently during scoring by a floating-point dot-product bound.
    correction = original - blocks.sum(axis=1)
    return blocks, correction


def _block_sum(blocks, correction):
    return blocks.sum(axis=1) + correction


def _block_parity(x, trunk, blocks, correction, logits):
    direct = v1._logits(x, trunk)
    bound = 4 * trunk.size * np.finfo(np.float64).eps * np.einsum("nbd,bd->n", np.abs(x), np.abs(trunk))
    rounding_excess = int(np.count_nonzero(np.abs(correction) > bound))
    logit_mismatches = int(np.count_nonzero(direct.view(np.uint64) != logits.view(np.uint64)))
    decision_mismatches = int(np.count_nonzero((direct >= 0) != (blocks.sum(axis=1) >= 0)))
    return {"pass": rounding_excess == logit_mismatches == decision_mismatches == 0,
            "examples": len(x), "logit_bit_mismatches": logit_mismatches,
            "unreconciled_decision_mismatches": decision_mismatches, "rows_exceeding_roundoff_bound": rounding_excess,
            "maximum_absolute_roundoff": float(np.max(np.abs(correction))),
            "maximum_absolute_logit_error": float(np.max(np.abs(direct - logits)))}


def _normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, np.finfo(np.float64).tiny)


def _fit_ridge(design, targets):
    return np.linalg.solve(design.T @ design / len(design) + _READOUT_RIDGE * np.eye(design.shape[1]),
                           design.T @ targets / len(design))


def _class_centers(features, labels):
    return _normalize(np.stack([features[labels == label].mean(axis=0) for label in (-1, 1)]))


def _center_logits(features, centers):
    cosine = np.einsum("nb,kb->nk", _normalize(features), centers)
    return cosine[:, 1] - cosine[:, 0]


def _fit_interfaces(trunk, old, direction):
    before = trunk.copy()
    trunk.setflags(write=False)
    features, correction = _block_representation(old.x, trunk)
    residual = old.y - _block_sum(features, correction)
    readout = _fit_ridge(features, residual)
    # Exactly eight learned coefficients. The common right factor is regenerated from V1 base row zero.
    hidden_features = np.einsum("nbd,d->nb", old.x, direction)
    hidden = _fit_ridge(hidden_features, residual)
    centers = _class_centers(features, old.y)
    return {"readout_coefficients": (1.0 + readout).tolist(), "hidden_coefficients": hidden.tolist(),
            "class_centers": centers.tolist(), "trunk_freeze": _audit_freeze(check_frozen_trunk, before, trunk)}


def _query(x, encoder):
    projection = np.einsum("nbd,bd->nb", x, encoder)
    energy = np.einsum("nbd,nbd->nb", x, x) - projection**2
    orthogonal_rms = np.sqrt(np.maximum(energy, 0.0) / (v1._WIDTH - 1))
    return _normalize(np.concatenate((np.abs(projection), orthogonal_rms), axis=1))


def _fit_prototypes(q):
    selected = [int(np.argmax(q @ _normalize(q.mean(axis=0))))]
    while len(selected) < _PROTOTYPES:
        coverage = np.max(q @ q[selected].T, axis=1)
        coverage[selected] = np.inf
        selected.append(int(np.argmin(coverage)))
    centers = q[selected].copy()
    for _ in range(_PROTOTYPE_STEPS):
        assignments = (q @ centers.T).argmax(axis=1)
        for index, center in enumerate(centers):
            points = q[assignments == index]
            if len(points):
                center[:] = _normalize(points.mean(axis=0))
    return centers


def _cosine_scores(q, prototypes):
    return np.einsum("nq,skq->nsk", q, prototypes).max(axis=2)


def _penalty(linear, softplus):
    return np.logaddexp(0.0, linear) if softplus else np.maximum(0.0, linear)


def _fit_suppression(q, score_margin, positive_count, *, softplus):
    negative_count = len(q) - positive_count
    targets = np.r_[np.ones(positive_count), np.zeros(negative_count)]
    balanced = np.where(targets == 1, 0.5 / positive_count, 0.5 / negative_count)
    w = np.zeros(_QUERY_DIM)
    c = float(np.log(np.expm1(_INITIAL_PENALTY))) if softplus else _INITIAL_PENALTY
    for _ in range(_FIT_STEPS):
        linear = q @ w + c
        probability = v1._sigmoid(_FIT_SHARPNESS * (score_margin - _penalty(linear, softplus)))
        slope = v1._sigmoid(linear) if softplus else linear > 0.0
        grad = -_FIT_SHARPNESS * balanced * (probability - targets) * slope
        w -= _FIT_LR * (q.T @ grad + _FIT_L2 * w)
        c -= _FIT_LR * float(grad.sum())
    return {"w": w.tolist(), "c": c}


def _fit_prefix_routing(hard, old_q, task_q, old_prototypes, timings):
    queries = [old_q, *[np.concatenate([task_q[task] for task in group]) for group in hard["groups"]]]
    old_ids = [f"old:{i}" for i in range(len(old_q))]
    expert_ids = [[f"{task}:{i}" for task in group for i in range(len(task_q[task]))] for group in hard["groups"]]
    prototypes = np.stack([old_prototypes, *[_fit_prototypes(q) for q in queries[1:]]])
    prototypes_before = prototypes.copy()
    prototypes.setflags(write=False)
    q = np.concatenate(queries)
    ids = old_ids + [sample for group in expert_ids for sample in group]
    membership = np.repeat(np.arange(len(queries)), list(map(len, queries)))
    scores = _cosine_scores(q, prototypes)
    fitted, budgets = {ICER: [], MARGIN: []}, []
    for slot in range(1, len(queries)):
        margin = scores[:, slot] - scores[:, 0]
        positive = np.flatnonzero(membership == slot)
        old = np.flatnonzero(membership == 0)
        foreign = np.flatnonzero((membership != 0) & (membership != slot))
        old = old[np.argsort(-margin[old], kind="stable")[:_NEGATIVES_PER_SOURCE]]
        foreign_risk = scores[foreign, slot] - np.maximum(scores[foreign, 0], scores[foreign, membership[foreign]])
        foreign = foreign[np.argsort(-foreign_risk, kind="stable")[:_NEGATIVES_PER_SOURCE]]
        selected = np.r_[positive, old, foreign]
        budgets.append({"slot": slot, "positive_examples": len(positive), "old_negative_examples": len(old),
                        "other_slot_hard_negative_examples": len(foreign),
                        "ordered_support_selection_sha256": v1._sha([ids[i] for i in selected])})
        for method in (ICER, MARGIN):
            start = perf_counter_ns()
            fitted[method].append(_fit_suppression(q[selected], margin[selected], len(positive),
                                                   softplus=method == ICER))
            timings[method] += perf_counter_ns() - start
    return {"hard": hard, "prototypes": prototypes.tolist(), "inhibition": fitted, "fit_budgets": budgets,
            "prototype_freeze": _check_frozen_array(prototypes_before, prototypes)}


def _records_with_groups(records):
    result = []
    for record in records:
        segments = record["id"].split(":")
        segments[2] = _MODULE
        result.append({**record, "id": ":".join(segments), "group": segments[4]})
    return result


def _build_plan(seed, data, upstream):
    base = data.v1_support.world.base
    direction = _normalize(base[0])
    encoder = _normalize(base)
    encoder_before = encoder.copy()
    encoder.setflags(write=False)
    interfaces = {
        name: [{**row, **_fit_interfaces(v1._candidate(row)[1], data.repair_old, direction)}
               for row in upstream["methods"][name]]
        for name in INTERFACE_METHODS
    }
    old_q = _query(data.router_old.x, encoder)
    task_q = [_query(task.x, encoder) for task in data.router_tasks]
    old_prototypes = _fit_prototypes(old_q)
    routing, timings = [], []
    for hard in upstream["methods"][v2.ISOLATED]:
        timing = Counter()
        routing.append(_fit_prefix_routing(hard, old_q, task_q, old_prototypes, timing))
        timings.append(dict(timing))
    return {"seed": seed, "schema_version": 1, "base_sha256": v1._base_digest(base),
            "encoder": encoder.tolist(), "encoder_fit_freeze": _audit_freeze(check_frozen_encoder, encoder_before, encoder),
            "settings": dict(_SETTINGS), "interfaces": interfaces, "routing": routing,
            "records": _records_with_groups(soft_v2._support_records(data))}, timings


def _public_support(seed):
    data = v2._training_data(seed)
    anchored, _ = v2._v1_candidates(seed, data.v1_support)
    return data, v2._plan_from_data(seed, data, anchored)


def plan_seed(seed: int) -> dict:
    """Fit deterministic candidates and serialize the support ledger before key access."""
    seed = int(seed)
    data, upstream = _public_support(seed)
    return _build_plan(seed, data, upstream)[0]


def check_unseen_isolation(training_records, evaluation_records, *, expected_training_records=None) -> dict:
    """Reject overlap by original ID, role-free content, or raw input, including all eight groups."""
    check = soft_v2.check_unseen_isolation(training_records, evaluation_records,
                                           expected_training_records=expected_training_records)
    if "invalid_ledger_count" in check:
        return check
    groups = Counter(row["group"] for row in evaluation_records
                     if row["role"] == "eval_unseen_combo" and isinstance(row.get("group"), str))
    expected = {f"{a}-{b}": 320 for a, b in v2._UNSEEN_PAIRS}
    missing_fingerprints = sum("input_sha256" not in row or len(row["input_sha256"]) != 64
                               for row in training_records + evaluation_records if "_request" not in row["role"])
    return {**check, "pass": check["pass"] and groups == expected and missing_fingerprints == 0,
            "evaluation_unseen_groups": dict(groups), "missing_input_fingerprints": missing_fingerprints}


def _check_isolation_probes(support, evaluation):
    unseen = next(row for row in evaluation if row["role"] == "eval_unseen_combo")
    background = support[0]
    probes = {field: check_unseen_isolation([{**background, field: unseen[field]}, *support[1:]], evaluation)
              for field in ("id", "content_sha256", "input_sha256")}
    overlaps = {"id": probes["id"]["id_overlap"], "content_sha256": probes["content_sha256"]["content_overlap"],
                "input_sha256": probes["input_sha256"]["input_overlap"]}
    return {"pass": all(not probes[field]["pass"] and overlaps[field] == 1 for field in probes),
            "injected_overlap_counts": overlaps}


def _check_repair_isolation(support, evaluation):
    repair = [row for row in support if row["role"] == _REPAIR_ROLE]
    other = [row for row in support if row["role"] != _REPAIR_ROLE]
    check = v2.check_repair_support_isolation(repair, evaluation, other)
    repair_inputs = {row["input_sha256"] for row in repair}
    eval_overlap, other_overlap = (len(repair_inputs & {row.get("input_sha256") for row in rows})
                                   for rows in (evaluation, other))
    return {**check, "pass": check["pass"] and eval_overlap == other_overlap == 0,
            "evaluation_input_overlap": eval_overlap, "other_support_input_overlap": other_overlap}


def _route_coefficients(base, encoder, candidate, method):
    hard = candidate["hard"]
    coefficients = {"base": base, "expert_updates": v2._expand_slots(hard["slots"])}
    if method == HARD:
        return {**coefficients, "router": hard["router"]}
    prototypes = np.asarray(candidate["prototypes"], dtype=np.float64)
    prototypes.setflags(write=False)
    coefficients.update({"encoder": encoder, "prototypes": prototypes})
    if method in (ICER, MARGIN, COMPOSITION):
        fit = candidate["inhibition"][MARGIN if method == MARGIN else ICER]
        coefficients.update({"w": [row["w"] for row in fit], "c": [row["c"] for row in fit]})
    return coefficients


def predict_route(x, coefficients, method, /):
    """Return feature-only logits and executed base/expert weights, with strict input fields."""
    if method not in ROUTING_METHODS:
        raise ValueError("unknown route method")
    fields = {"base", "expert_updates"}
    fields |= {"router"} if method == HARD else {"encoder", "prototypes"}
    if method in (ICER, MARGIN, COMPOSITION):
        fields |= {"w", "c"}
    if not isinstance(coefficients, dict) or coefficients.keys() != fields:
        raise ValueError("unexpected or missing routing coefficient fields")
    x = np.asarray(x, dtype=np.float64)
    base, updates = (np.asarray(coefficients[key], dtype=np.float64) for key in ("base", "expert_updates"))
    if (x.ndim != 3 or x.shape[1:] != _SHAPE or base.shape != _SHAPE or updates.ndim != 3
            or updates.shape[1:] != _SHAPE or not 0 < len(updates) <= _PREFIX_COUNT
            or not all(np.isfinite(value).all() for value in (x, base, updates))):
        raise ValueError("invalid feature tensor or expert coefficients")
    slots = len(updates)
    if method == HARD:
        routes = v2.predict_router(x, coefficients["router"])
        if len(coefficients["router"]["offsets"]) != slots + 1:
            raise ValueError("hard router and expert count disagree")
        return v2._routed_logits(x, base, updates, routes), np.eye(slots + 1)[routes]

    encoder, prototypes = (np.asarray(coefficients[key], dtype=np.float64)
                           for key in ("encoder", "prototypes"))
    if (encoder.shape != _SHAPE or prototypes.shape != (slots + 1, _PROTOTYPES, _QUERY_DIM)
            or not np.isfinite(encoder).all() or not np.isfinite(prototypes).all()):
        raise ValueError("invalid fixed encoder or prototypes")
    q = _query(x, encoder)
    scores = _cosine_scores(q, prototypes)
    old = scores[:, 0]
    experts = scores[:, 1:]
    if method in (ICER, MARGIN, COMPOSITION):
        w, c = (np.asarray(coefficients[key], dtype=np.float64) for key in ("w", "c"))
        if (w.shape != (slots, _QUERY_DIM) or c.shape != (slots,)
                or not np.isfinite(w).all() or not np.isfinite(c).all()):
            raise ValueError("invalid inhibition coefficients")
        experts = experts - _penalty(np.einsum("nq,sq->ns", q, w) + c, method != MARGIN)

    rows = np.arange(len(x))
    best = experts.argmax(axis=1)
    accepted = experts[rows, best] > old
    if method != COMPOSITION or slots < 2:
        routes = np.where(accepted, best + 1, 0)
        return v2._routed_logits(x, base, updates, routes), np.eye(slots + 1)[routes]

    second_scores = experts.copy()
    second_scores[rows, best] = -np.inf
    second = second_scores.argmax(axis=1)
    best_share = v1._sigmoid((experts[rows, best] - experts[rows, second]) / _COMPOSITION_TEMPERATURE)
    # Compose only if both slots clear the same fixed old fallback.
    mix = accepted & (experts[rows, second] > old)
    weights = np.zeros_like(scores)
    weights[~accepted, 0] = 1.0
    weights[accepted, best[accepted] + 1] = np.where(mix, best_share, 1.0)[accepted]
    weights[mix, second[mix] + 1] = 1.0 - best_share[mix]
    logits = v1._logits(x, base)
    for slot, update in enumerate(updates, 1):
        active = weights[:, slot] > 0.0
        logits[active] += weights[active, slot] * v1._logits(x[active], update)
    return logits, weights


def check_metadata_invariance(predictor, evaluation, coefficients, original=None) -> dict:
    """Audit the production predictor after stripping, changing, reordering and injecting metadata."""
    result = soft_v2.check_metadata_invariance(predictor, evaluation, coefficients, original)
    x = evaluation.features[:1]
    try:
        predictor({"x": x, "labels": [1], "task_id": [0]}, coefficients)
    except (TypeError, ValueError):
        rejected = True
    else:
        rejected = False
    return {**result, "pass": result["pass"] and rejected, "input_envelope_rejected": rejected}


def _accuracy_metrics(evaluation, reference, logits, prefix, *, original_v1=False):
    existing = soft_v2._accuracy_metrics(evaluation, reference, logits, prefix, soft_v2.V1 if original_v1 else HARD)
    return {name: value for name, value in existing.items()
            if name not in ("two_unseen_combo_acc", "two_unseen_combo_task_acc")}


def _score_interfaces(state, data, evaluation, reference, audits):
    base, old = data.v1_support.world.base, data.repair_old
    direction = _normalize(base[0])
    base_support, _ = _block_representation(old.x, base)
    base_centers = _class_centers(base_support, old.y)
    baseline_features, _ = _block_representation(evaluation.features, base)
    baseline_logits = _center_logits(baseline_features, base_centers)
    methods = {}
    for name in INTERFACE_METHODS:
        prefixes = []
        for prefix, row in enumerate(state["interfaces"][name], 1):
            blocks, trunk = v1._candidate(row)
            x = evaluation.features
            features, correction = _block_representation(x, trunk)
            original = _block_sum(features, correction)
            readout = np.asarray(row["readout_coefficients"])
            head_logits = np.einsum("nb,b->n", features, readout) + correction
            centers = np.asarray(row["class_centers"])
            separability = _center_logits(features, centers)
            hidden = np.asarray(row["hidden_coefficients"])
            delta = np.outer(hidden, direction)
            hidden_logits = v1._logits(x, trunk + delta)
            visible_rank = int(np.linalg.matrix_rank(delta))
            measured_parity = _block_parity(x, trunk, features, correction, original)
            audits["v1_block_logit_parity"].append({"method": name, "prefix": prefix, **measured_parity})
            audits["fixed_trunk_bytes"].append({"method": name, "prefix": prefix, **row["trunk_freeze"]})
            audits["p03_equal_budget"].append({
                "pass": readout.size == hidden.size == v1._BLOCKS and visible_rank == 1,
                "method": name, "prefix": prefix, "readout_fit_params": int(readout.size),
                "hidden_fit_params": int(hidden.size), "actual_hidden_rank": visible_rank,
                "readout_fit_examples": len(old.x), "hidden_fit_examples": len(old.x)})
            scored = {key: _accuracy_metrics(evaluation, reference, logits, prefix, original_v1=key == "original")
                      for key, logits in (("original", original), ("fixed_trunk_head", head_logits),
                                          ("separability", separability), ("p03_hidden", hidden_logits),
                                          ("unedited_separability", baseline_logits))}
            prefixes.append({"prefix": prefix, **scored, "selected_blocks": list(blocks),
                             "fixed_head_parameters": readout.tolist(), "hidden_fit_parameters": hidden.tolist(),
                             "class_centers": centers.tolist(), "separability_reference_acc_delta":
                                 scored["separability"]["old_capability_acc"]
                                 - scored["unedited_separability"]["old_capability_acc"],
                             "p03": {"hidden_rank": visible_rank, "hidden_matrix_norm": float(np.linalg.norm(delta)),
                                     "hidden_fit_params": int(hidden.size), "readout_fit_params": int(readout.size),
                                     "extra_direction_storage_scalars": 0, "support_examples_per_fit": len(old.x),
                                     "readout_minus_hidden_old_acc": scored["fixed_trunk_head"]["old_capability_acc"]
                                     - scored["p03_hidden"]["old_capability_acc"]}})
        methods[name] = {**prefixes[-1], "prefixes": prefixes}
    return methods


def _routing_metrics(evaluation, hard, weights):
    expected = v2._expected_routes(evaluation, hard["groups"])
    dominant = weights.argmax(axis=1)
    active = expected > 0
    old = evaluation.slices[0]
    unseen = slice(evaluation.slices[-len(evaluation.unseen)].start, None)
    count = int(active.sum())
    correct = int(np.count_nonzero(dominant[active] == expected[active]))
    other_slot = int(np.count_nonzero((dominant[active] > 0) & (dominant[active] != expected[active])))
    old_ftr = int(np.count_nonzero(dominant[old]))
    return {"correct_route_recall": correct / count, "correct_route_count": correct,
            "active_task_examples": count, "task_wrong_expert_rate": other_slot / count,
            "task_wrong_expert_count": other_slot, "task_fallback_rate": float(np.mean(dominant[active] == 0)),
            "task_expected_slot_membership_recall": float(np.mean(weights[active, expected[active]] > 0)),
            "old_false_trigger_rate": old_ftr / len(evaluation.old.y), "old_false_trigger_count": old_ftr,
            "old_examples": len(evaluation.old.y), "router_old_fallback_rate": float(np.mean(dominant[old] == 0)),
            "router_unseen_fallback_rate": float(np.mean(dominant[unseen] == 0)),
            "multi_expert_rate": float(np.mean(np.count_nonzero(weights[:, 1:], axis=1) > 1)),
            "unseen_multi_expert_rate": float(np.mean(np.count_nonzero(weights[unseen, 1:], axis=1) > 1)),
            "expert_logit_queries": int(np.count_nonzero(weights[:, 1:]))}


def _fit_cost(candidate, method, prefix, timings):
    routed_support = v2._OLD_SUPPORT_COUNT + prefix * v2._ROUTER_COUNT
    fit_method = ICER if method in (ICER, COMPOSITION) else method
    if fit_method not in (ICER, MARGIN):
        return {"unique_fit_support_examples": routed_support, "inhibition_fit_parameters": 0}
    budgets = candidate["fit_budgets"]
    draws = sum(row["positive_examples"] + row["old_negative_examples"] + row["other_slot_hard_negative_examples"]
                for row in budgets)
    return {"unique_fit_support_examples": routed_support, "inhibition_fit_parameters": len(budgets) * (_QUERY_DIM + 1),
            "inhibition_examples_per_iteration": draws, "inhibition_sample_steps": draws * _FIT_STEPS,
            "inhibition_iterations_per_slot": _FIT_STEPS, "inhibition_fit_cpu_ms": timings[fit_method] / 1e6,
            "inhibition_examples_by_slot": budgets, "reuses_icer_fit": method == COMPOSITION}


def _score_routing(state, data, evaluation, reference, timings, audits):
    base = data.v1_support.world.base
    encoder = np.asarray(state["encoder"])
    encoder_before = encoder.copy()
    encoder.setflags(write=False)
    methods = {}
    old_prototypes = np.asarray(state["routing"][0]["prototypes"])[0]
    for method in ROUTING_METHODS:
        prefixes, collapsed = [], 0
        for prefix, candidate in enumerate(state["routing"], 1):
            hard = candidate["hard"]
            coefficients = _route_coefficients(base, encoder, candidate, method)
            prototype_before = coefficients["prototypes"].copy() if method != HARD else None
            start = perf_counter_ns()
            logits, weights = predict_route(evaluation.features, coefficients, method)
            elapsed = perf_counter_ns() - start
            predictor = lambda x, coeffs: predict_route(x, coeffs, method)
            metadata = check_metadata_invariance(predictor, evaluation, coefficients, (logits, weights))
            simplex = check_mixture_weights(weights)
            max_active = int(np.count_nonzero(weights[:, 1:], axis=1).max())
            simplex["pass"] = simplex["pass"] and max_active <= (2 if method == COMPOSITION else 1)
            audits["route_metadata_and_whitelist"].append({"method": method, "prefix": prefix, **metadata})
            audits["route_simplex"].append({"method": method, "prefix": prefix, **simplex, "max_experts": max_active})
            accuracy = _accuracy_metrics(evaluation, reference, logits, prefix)
            collapsed += int(accuracy["collapsed"])
            experts = v2._count_parameters(hard)["expert_extra_params"]
            routing_params = (v2._count_parameters(hard)["router_extra_params"] if method == HARD else
                              sum(int(np.size(coefficients[field])) for field in coefficients.keys()
                                  - {"base", "expert_updates"}))
            prefixes.append({**accuracy, **_routing_metrics(evaluation, hard, weights),
                             "collapse_count": collapsed, "collapse_rate": collapsed / prefix,
                             "collapse_evaluated_prefixes": prefix, "router_extra_params": routing_params,
                             "router_storage_bytes_float64": routing_params * 8, "expert_extra_params": experts,
                             "base_params": int(base.size), "extra_params": routing_params + experts,
                             "expert_groups": hard["groups"], "inference_batch_examples": len(evaluation.features),
                             "inference_ms": elapsed / 1e6,
                             "training_cost": _fit_cost(candidate, method, prefix, timings[prefix - 1])})
            if method == HARD:
                routes = v2.predict_router(evaluation.features, hard["router"])
                direct = v2._routed_logits(evaluation.features, base, v2._expand_slots(hard["slots"]), routes)
                matches = int(np.count_nonzero(direct.view(np.uint64) == logits.view(np.uint64)))
                route_matches = int(np.count_nonzero(routes == weights.argmax(axis=1)))
                audits["v2_hard_entry_parity"].append({"pass": matches == route_matches == len(logits),
                                                       "prefix": prefix, "logit_bit_matches": matches,
                                                       "route_matches": route_matches, "examples": len(logits)})
            else:
                fixed = _check_frozen_array(prototype_before, coefficients["prototypes"])
                fallback = _check_frozen_array(old_prototypes, coefficients["prototypes"][0])
                audits["fixed_prototype_bytes"].append({"method": method, "prefix": prefix,
                                                       **fixed, "pass": fixed["pass"] and fallback["pass"],
                                                       "fixed_old_fallback_bytes": fallback["changed_bytes"]})
            expert_delta = np.asarray(v2._expand_slots(hard["slots"]))
            expert_check = _check_frozen_array(expert_delta, np.stack(coefficients["expert_updates"]))
            audits["same_expert_slot_bytes"].append({"method": method, "prefix": prefix, **expert_check})
        methods[method] = {**prefixes[-1], "prefixes": prefixes}
    for prefix, candidate in enumerate(state["routing"], 1):
        audits["fixed_prototype_bytes"].append({"prefix": prefix, "phase": "inhibition fit",
                                               **candidate["prototype_freeze"]})
        ic, ma = (methods[method]["prefixes"][prefix - 1]["training_cost"] for method in (ICER, MARGIN))
        comparable = ("unique_fit_support_examples", "inhibition_fit_parameters", "inhibition_examples_per_iteration",
                      "inhibition_sample_steps", "inhibition_iterations_per_slot", "inhibition_examples_by_slot")
        audits["inhibition_equal_fit_budget"].append({
            "pass": all(ic[field] == ma[field] for field in comparable), "prefix": prefix,
            "examples_per_iteration": ic["inhibition_examples_per_iteration"],
            "fit_parameters": ic["inhibition_fit_parameters"], "sample_steps": ic["inhibition_sample_steps"],
            "iterations_per_slot": ic["inhibition_iterations_per_slot"],
        })
    audits["fixed_encoder_bytes"].extend([state["encoder_fit_freeze"],
                                          _audit_freeze(check_frozen_encoder, encoder_before, encoder)])
    return methods


def _historical_manifests(seed, records, history, namespace):
    grouped = defaultdict(list)
    for row in records:
        historical_id = row["id"].replace(f":{_MODULE}:", f":{namespace}:", 1)
        grouped[row["role"]].append((historical_id, row["content_sha256"]))
    observed = {role: (len(rows), sha256(canonical_json(sorted(rows)))) for role, rows in grouped.items()}
    gate = "record_isolation" if namespace == "synthesis_v2" else "soft_route_v2.record_isolation"
    expected = {row["role"]: (row["count"], row["sha256"])
                for row in history["gates"]["checks"][gate]["roles"]
                if row["phase"] == "evaluation" and row["seed"] == seed and row["module"] == namespace}
    differences = sorted(role for role in expected.keys() | observed.keys()
                         if observed.get(role) != expected.get(role))
    return len(expected), differences


def _compare_published_rows(actual, historical):
    fields = ("merged_task_mean_acc", "all_task_mean_acc", "task_acc", "old_capability_acc", "old_capability_drop",
              "logit_kl", "collapsed", "collapse_rate", "unseen_combo_acc", "unseen_combo_task_acc")
    differences, compared = [], 0
    for name, old_rows in historical.items():
        for prefix, (before, now) in enumerate(zip(old_rows, actual[name], strict=True), 1):
            for field in fields:
                compared += 1
                left, right = before[field], now[field]
                if (left != right and (type(left) not in (float, int) or type(right) not in (float, int)
                                       or abs(left - right) > 1e-12)):
                    differences.append([name, prefix, field, left, right])
    return compared, differences


def _check_historical_replay(seed, key, records, interfaces, routing):
    root = Path(__file__).resolve().parents[2]
    key_hash = sha256(key.encode())
    actual = {name: [] for name in INTERFACE_METHODS}
    for name in INTERFACE_METHODS:
        collapsed = 0
        for prefix, row in enumerate(interfaces[name]["prefixes"], 1):
            original = row["original"]
            collapsed += int(original["collapsed"])
            actual[name].append({**original, "collapse_rate": collapsed / prefix})
    actual[HARD] = routing[HARD]["prefixes"]
    checks = []
    for namespace in ("synthesis_v2", "soft_route_v2"):
        path = root / "runs" / ("v2_followup" if namespace == "soft_route_v2" else namespace) / "results.json"
        if not path.is_file():
            continue
        history = json.loads(path.read_bytes())
        meta = history["meta"]
        key_meta = meta["evaluation_keys"][namespace] if namespace == "soft_route_v2" else meta
        if key_meta["evaluation_key_sha256"] != key_hash or seed not in meta["seeds"]:
            continue
        manifests, manifest_differences = _historical_manifests(seed, records, history, namespace)
        if namespace == "synthesis_v2":
            archived = history["methods_summary"]
            historical = {name: archived[name]["by_seed"][str(seed)] for name in INTERFACE_METHODS}
            historical[HARD] = archived[v2.ISOLATED]["by_seed"][str(seed)]
        else:
            row = next(row for row in history["exp_soft_route_v2"]["seed_runs"] if row["seed"] == seed)
            historical = {HARD: row["methods"][soft_v2.HARD]["prefixes"],
                          soft_v2.V1: row["methods"][soft_v2.V1]["prefixes"]}
        compared, differences = _compare_published_rows(actual, historical)
        checks.append({"pass": bool(manifests and compared) and not (differences or manifest_differences),
                       "archive": str(path.relative_to(root)), "metrics_compared": compared,
                       "evaluation_role_manifests_compared": manifests, "metric_differences": differences,
                       "manifest_differences": manifest_differences})
    return {"pass": all(row["pass"] for row in checks), "archive_count": len(checks), "checks": checks}


def score_seed(seed: int, evaluation_key: str, state: dict) -> dict:
    """Replay candidate training from public support, then evaluate a trusted snapshot."""
    if not isinstance(evaluation_key, str) or not evaluation_key or not isinstance(state, dict):
        raise ValueError("a nonempty evaluation key and frozen candidate dictionary are required")
    seed = int(seed)
    data, upstream = _public_support(seed)
    expected, timings = _build_plan(seed, data, upstream)
    actual_sha, expected_sha = (sha256(canonical_json(value)) for value in (state, expected))
    if actual_sha != expected_sha:
        raise ValueError("frozen candidate differs from the separately rebuilt public-support snapshot")

    base = data.v1_support.world.base
    base.setflags(write=False)
    evaluation = v2._evaluation_data(seed, evaluation_key, data.v1_support.world)
    records = _records_with_groups(soft_v2._evaluation_records(evaluation))
    training_records = state["records"]
    reference = v1._logits(evaluation.features, base)
    audits = defaultdict(list)
    interfaces = _score_interfaces(state, data, evaluation, reference, audits)
    routing = _score_routing(state, data, evaluation, reference, timings, audits)
    gates = {
        "frozen_candidate_replay": {"pass": True, "actual_sha256": actual_sha, "expected_sha256": expected_sha,
                                    "compared_snapshot_bytes": len(canonical_json(state))},
        "frozen_base": {"pass": v1._base_digest(base) == state["base_sha256"], "base_params": int(base.size),
                        "base_sha256": state["base_sha256"]},
        "repair_support_isolation": _check_repair_isolation(training_records, records),
        "unseen_isolation": check_unseen_isolation(training_records, records, expected_training_records=expected["records"]),
        "unseen_leak_injection": _check_isolation_probes(training_records, records),
        "collapse_threshold_boundaries": check_threshold_contract(),
        "historical_anchor_replay": _check_historical_replay(seed, evaluation_key, records, interfaces, routing),
        **{name: {"pass": all(row["pass"] for row in rows), "checks": rows, "check_count": len(rows)}
           for name, rows in audits.items()},
    }
    common_protocol = {"evaluation_generator": "synthesis_v2._evaluation_data",
                       "eval_examples": len(evaluation.features), "old_eval_examples": len(evaluation.old.x),
                       "train_records": len(training_records), "eval_records": len(records),
                       "task_pairs": [list(pair) for pair in v1._EDIT_PAIRS],
                       "unseen_pairs": [list(pair) for pair in v2._UNSEEN_PAIRS],
                       "collapse_thresholds": {"old_capability_drop_gte": 0.15, "logit_kl_gte": 0.075},
                       "support_and_keyed_evaluation_ledgers_shared_between_experiments": True}
    interface_protocol = {
        **common_protocol,
        "scope": "仅诊断 V1 合成线性模型的物理块标量贡献。深层网络表征在此实验范围之外。",
        "frozen_representation": "按物理顺序的八个固定权重块点积与一个仅用于复现原归约舍入的标量",
        "frozen_representation_dims": v1._BLOCKS, "exact_sum_roundoff_sidecar_dims": 1,
        "original_feature_dims": int(base.size), "main_representation_compression_ratio": int(base.size) / v1._BLOCKS,
        "exact_forward_storage_compression_ratio": int(base.size) / (v1._BLOCKS + 1),
        "original_score": "八块标量求和后加浮点舍入修正。对实测样本逐位比对 V1 前向，并检验修正在舍入界内。",
        "readout_score": "沿用八块贡献和数值修正，岭回归拟合八个读出系数，回归目标为旧样本标签减去原输出。",
        "separability_score": "归一化的八块贡献到正负旧支持类中心的余弦差。以同一支持拟合未编辑底座的类中心作对照。",
        "separability_class_center_storage_scalars": 2 * v1._BLOCKS,
        "separability_fitted_discriminative_readout_params": 0,
        "separability_kl_scope": "余弦差为分类诊断分数，KL 同时受分数尺度影响。",
        "p03_hidden_score": "用底座第零物理块的单位方向构造共享右因子，岭回归拟合八个左系数并实际物化外积。",
        "p03_direction_regenerated_from_base": True, "p03_fit_parameters_per_arm": v1._BLOCKS,
        "p03_ridge": _READOUT_RIDGE, "repair_support_role": _REPAIR_ROLE,
        "repair_support_examples_per_fit": len(data.repair_old.x),
        "repair_support_examples_unique_across_interfaces_and_prefixes": len(data.repair_old.x),
    }
    routing_protocol = {
        **common_protocol, **_SETTINGS, "prefix_count": _PREFIX_COUNT,
        "planned_seeds": [0, 1, 2], "formal_collapse_denominator": 3 * _PREFIX_COUNT,
        "collapse_aggregation": "跨正式三种子求和各自四前缀的坍塌数，分母为 12。",
        "hard_anchor": "synthesis_v2._plan_from_data 的隔离专家与 predict_router + _routed_logits",
        "shared_experts": True,
        "query_features": "逐块底座单位方向上的绝对投影和正交 RMS，拼接后单位化。",
        "query_dims": _QUERY_DIM,
        "routing_score": "单槽分数为各余弦原型相似度最大值，专家最高分须严格超过固定旧槽分数。",
        "fit_objective": "在每槽等权重正负组上拟合带 L2 的二元 logistic 损失，负例取高基线误路由风险样本。",
        "icer_rule": "s_i - softplus(w_i.T @ q + c_i)",
        "ordinary_margin_rule": "s_i - max(0, w_i.T @ q + c_i)",
        "composition_rule": "两个槽均超过旧槽时按两分数温度 softmax 加权，否则保留单槽或回退。",
        "correct_route_recall_denominator": "当前前缀的全部目标样本与对应移位样本，按权重最大槽判断。",
        "task_wrong_expert_rate_denominator": "当前前缀的全部目标与移位样本，分子为最大权重落于错误专家的样本。",
        "old_false_trigger_rate_denominator": "全部旧探针，分子为离开底座回退的旧样本。",
        "fit_timing_scope": "评分进程内公开支持重放时两法独立拟合抑制参数的 CPU 耗时。",
        "inference_timing_scope": "单次完整 CPU 批次，包括参数校验、路由、专家组合及输出。",
    }
    return {"seed": seed, "gates": gates, "records": records,
            "exp_three_interface": {"methods": interfaces, "protocol": interface_protocol},
            "exp_crest_icer_routing": {"methods": routing, "protocol": routing_protocol}}
