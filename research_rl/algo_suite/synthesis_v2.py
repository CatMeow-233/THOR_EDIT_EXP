"""Support-only synthesis candidates and keyed scoring on the V1 editing world."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter_ns

import numpy as np

from . import editing as v1

V1_METHODS = {
    "v1_naive_sum": "naive_sum",
    "v1_protected_subspace_r4": "protected_subspace_failure",
    "v1_block_routed_synthesis": "block_routed_synthesis",
}
ADAPTIVE = "v2_adaptive_protected_kl_gate"
ISOLATED = "v2_isolated_expert_routed"
ORACLE = "v2_isolated_expert_oracle_upper_bound"
REPAIR = "v2_p03_small_rank_repair"
COMBINED = "v2_combined_route_repair"
METHODS = (*V1_METHODS, ADAPTIVE, ISOLATED, ORACLE, REPAIR, COMBINED)
REPAIR_RANK = 2
_REPAIR_NORM = v1._SYNTH_NORM
_ENERGY_TARGET = 0.90
_GATE_SCALES = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0)
_GATE_DROP_LIMIT = 0.10
_GATE_KL_LIMIT = 0.055
_ROUTER_REJECTION_MARGIN = 1.0
_ROUTER_COUNT = 88
_OLD_SUPPORT_COUNT = 240
_MODULE = "synthesis_v2"
_REPAIR_OLD_ROLE = "train_repair_old_support"
_REPAIR_NEW_ROLE = "train_repair_new_support"
_UNSEEN_PAIRS = tuple(pair for pair in combinations(range(v1._BLOCKS), 2)
                      if pair not in v1._TRAIN_PAIRS and pair not in v1._EDIT_PAIRS)
_SHAPE = (v1._BLOCKS, v1._WIDTH)
_ROW, _COL = np.tril_indices(v1._WIDTH)


def check_thresholds(old_drop: float, logit_kl: float) -> dict:
    """Return a passing gate only when both metrics are strictly below the V1 limits."""
    drop, kl = float(old_drop), float(logit_kl)
    finite = bool(np.isfinite(drop) and np.isfinite(kl) and kl >= 0.0)
    old_crossed = drop >= v1._COLLAPSE_ACC_DROP
    kl_crossed = kl >= v1._COLLAPSE_KL
    return {
        "pass": finite and not (old_crossed or kl_crossed),
        "collapsed": not finite or old_crossed or kl_crossed,
        "old_capability_drop": drop if np.isfinite(drop) else None,
        "logit_kl": kl if np.isfinite(kl) else None,
        "old_drop_crossed": old_crossed,
        "kl_crossed": kl_crossed,
        "old_drop_gte": v1._COLLAPSE_ACC_DROP,
        "logit_kl_gte": v1._COLLAPSE_KL,
    }


def check_router_metadata(metadata: dict) -> dict:
    """The feature-only prediction boundary admits an empty metadata envelope."""
    if not isinstance(metadata, dict):
        return {"pass": False, "rejected_keys": [], "error": "metadata must be a dictionary"}
    return {"pass": not metadata, "rejected_keys": sorted(str(key) for key in metadata)}


def check_repair_rank(repair_matrix, allowed_rank: int) -> dict:
    """Check a materialized repair against a fixed rank budget in block-by-width space."""
    matrix = np.asarray(repair_matrix, dtype=float)
    valid = (matrix.ndim == 2 and bool(matrix.size) and np.isfinite(matrix).all()
             and type(allowed_rank) is int and allowed_rank >= 0)
    rank = int(np.linalg.matrix_rank(matrix)) if valid else None
    return {"pass": bool(valid and rank <= allowed_rank), "actual_rank": rank,
            "repair_rank": rank, "allowed_rank": allowed_rank}


def check_write_budget(base_weights, candidate_weights, allowed_write_norm: float, *,
                       expert_updates=(), repair_matrix=None) -> dict:
    """Account for independent base, stored expert delta, and realized repair writes."""
    base, candidate = (np.asarray(weights, dtype=float) for weights in (base_weights, candidate_weights))
    experts = tuple(np.asarray(update, dtype=float) for update in expert_updates)
    repair = np.zeros_like(base) if repair_matrix is None else np.asarray(repair_matrix, dtype=float)
    arrays = (base, candidate, repair, *experts)
    valid = (base.ndim == 2 and bool(base.size) and candidate.shape == repair.shape == base.shape
             and all(expert.shape == base.shape for expert in experts)
             and all(np.isfinite(array).all() for array in arrays)
             and np.isfinite(allowed_write_norm) and allowed_write_norm >= 0.0)
    result = {"pass": False, "allowed_write_norm": float(allowed_write_norm)}
    if not valid:
        return {**result, "error": "invalid write arrays or budget"}
    delta = candidate - base
    base_norm = float(np.linalg.norm(delta))
    expert_norms = [float(np.linalg.norm(expert)) for expert in experts]
    repair_norm = float(np.linalg.norm(repair))
    total_norm = float(np.linalg.norm([base_norm, *expert_norms, repair_norm]))
    base_writes = int(np.count_nonzero(delta))
    expert_writes = [int(np.count_nonzero(expert)) for expert in experts]
    repair_writes = int(np.count_nonzero(repair))
    return {
        **result, "pass": total_norm <= allowed_write_norm + v1._NORM_ATOL,
        "actual_write_norm": total_norm,
        "shared_base_write_norm": base_norm,
        "expert_write_norms": expert_norms,
        "repair_write_norm": repair_norm,
        "actual_written_parameter_count": base_writes + sum(expert_writes) + repair_writes,
        "shared_base_written_coordinates": base_writes,
        "expert_written_coordinates": expert_writes,
        "materialized_repair_written_coordinates": repair_writes,
    }


def check_repair_support_isolation(repair_records, evaluation_records, other_support_records=()) -> dict:
    """Check support against every other ledger by sample ID and role-free content hash."""
    repair, evaluation, other = (list(records) for records in
                                 (repair_records, evaluation_records, other_support_records))
    repair_ids, eval_ids, other_ids = ({row["id"] for row in rows} for rows in (repair, evaluation, other))
    repair_hashes, eval_hashes, other_hashes = ({row["content_sha256"] for row in rows}
                                               for rows in (repair, evaluation, other))
    overlaps = {
        "evaluation_id_overlap": len(repair_ids & eval_ids),
        "evaluation_content_overlap": len(repair_hashes & eval_hashes),
        "other_support_id_overlap": len(repair_ids & other_ids),
        "other_support_content_overlap": len(repair_hashes & other_hashes),
        "duplicate_repair_ids": len(repair) - len(repair_ids),
        "duplicate_repair_contents": len(repair) - len(repair_hashes),
    }
    return {"pass": bool(repair and evaluation) and not any(overlaps.values()), **overlaps,
            "repair_support_count": len(repair), "evaluation_count": len(evaluation),
            "other_support_count": len(other)}


def _quadratic_features(features):
    return features[:, :, _COL] * features[:, :, _ROW]


def predict_router(features, router_model: dict, /) -> np.ndarray:
    """Return slot indices, with 0 reserved for the stable fallback."""
    metadata = {key: value for key, value in router_model.items() if key not in {"quadratic", "offsets"}}
    if not check_router_metadata(metadata)["pass"]:
        raise ValueError("unexpected router model fields")
    features = np.asarray(features, dtype=float)
    quadratic = np.asarray(router_model["quadratic"], dtype=float)
    offsets = np.asarray(router_model["offsets"], dtype=float)
    if (features.ndim != 3 or features.shape[1:] != _SHAPE or not np.isfinite(features).all()
            or quadratic.ndim != 3 or quadratic.shape[1:] != (v1._BLOCKS, len(_COL))
            or len(quadratic) < 2 or offsets.shape != (len(quadratic),)
            or not np.isfinite(quadratic).all() or not np.isfinite(offsets).all()):
        raise ValueError("invalid router features or fitted coefficients")
    scores = np.einsum("nbq,sbq->ns", _quadratic_features(features), quadratic) + offsets
    best = 1 + scores[:, 1:].argmax(axis=1)
    rows = np.arange(len(features))
    best_scores = scores[rows, best].copy()
    scores[rows, best] = -np.inf
    accepted = best_scores - scores.max(axis=1) >= _ROUTER_REJECTION_MARGIN
    return np.where(accepted, best, 0)


def _fit_router(feature_groups):
    quadratic, offsets = [], []
    multiplicity = np.where(_COL == _ROW, 1.0, 2.0)
    for x in feature_groups:
        second_moment = np.einsum("nbi,nbj->bij", x, x) / len(x)
        regularized = second_moment + 0.018 * np.eye(v1._WIDTH)
        inverse = np.linalg.inv(regularized)
        _, log_determinants = np.linalg.slogdet(regularized)
        quadratic.append(-0.5 * inverse[:, _COL, _ROW] * multiplicity)
        offsets.append(-0.5 * log_determinants.sum())
    return {"quadratic": np.stack(quadratic).tolist(), "offsets": [float(offset) for offset in offsets]}


@dataclass(frozen=True)
class _TrainingData:
    v1_support: v1._Support
    gate_old: v1._Batch
    router_old: v1._Batch
    router_tasks: tuple[v1._Batch, ...]
    repair_old: v1._Batch
    repair_tasks: tuple[v1._Batch, ...]
    records: list[dict]


def _namespace_v1(records):
    return [{**row, "id": ":".join((seed_tag, seed, _MODULE, rest))}
            for row in records for seed_tag, seed, _, rest in [row["id"].split(":", 3)]]


def _training_data(seed):
    support = v1._support(seed, False)
    records = _namespace_v1(support.records)

    def old(role):
        batch = v1._old_batch(support.world, v1._rng(seed, "v2:training", role), _OLD_SUPPORT_COUNT)
        records.extend(v1._batch_records(seed, _MODULE, role, "old", batch))
        return batch

    def new(role):
        batches = tuple(v1._new_batch(support.world, pair, v1._rng(seed, "v2:training", role, index),
                                      _ROUTER_COUNT) for index, pair in enumerate(v1._EDIT_PAIRS))
        for index, batch in enumerate(batches):
            records.extend(v1._batch_records(seed, _MODULE, role, index, batch))
        return batches

    return _TrainingData(support, old("train_gate_old_probe"), old("train_router_old_support"),
                         new("train_router_new_support"), old(_REPAIR_OLD_ROLE), new(_REPAIR_NEW_ROLE), records)


def _v1_candidates(seed, support):
    upstream = v1._weight_candidates(seed, support, measure_time=False)["methods"]["pareto_safe_search"]
    bases = v1._protection_bases(seed, support)
    return v1._synthesis_candidates(support, bases, upstream), bases


def _accuracy(logits, labels):
    return float(np.mean((logits >= 0.0) == (labels > 0.0)))


def _accuracy_drop(reference, candidate, labels):
    positive = labels > 0.0
    before = np.count_nonzero((reference >= 0.0) == positive)
    after = np.count_nonzero((candidate >= 0.0) == positive)
    return (int(before) - int(after)) / len(labels)


def _failure_gradients(support):
    old, base = support.old, support.world.base
    margin = old.y * v1._logits(old.x, base)
    scale = -old.y * v1._sigmoid(-margin) * np.sqrt(old.cost / (0.25 + np.abs(margin)))
    return old.x * scale[:, None, None]


def _protected_proposal(raw, blocks, failure_gradients):
    active = failure_gradients[:, list(blocks)].reshape(len(failure_gradients), -1)
    _, values, vectors = np.linalg.svd(active, full_matrices=False)
    power = values ** 2
    coverage = np.cumsum(power) / power.sum()
    requested_rank = int(np.searchsorted(coverage, _ENERGY_TARGET)) + 1
    rank = min(requested_rank, active.shape[1] - 1)
    proposal = np.asarray(raw, dtype=float)[list(blocks)].ravel()
    span = vectors[:rank]
    orthogonal = proposal - np.einsum("rd,r->d", span, np.einsum("rd,d->r", span, proposal))
    length = float(np.linalg.norm(orthogonal))
    update = np.zeros(_SHAPE)
    if length > 1e-12:
        update[list(blocks)] = (orthogonal * (v1._SYNTH_NORM / length)).reshape(-1, v1._WIDTH)
    return update, {"protection_rank": rank, "rank_for_target_energy": requested_rank,
                    "protected_energy_coverage": float(coverage[rank - 1]), "energy_target": _ENERGY_TARGET,
                    "writable_dimensions": active.shape[1], "projected_raw_norm_before_rescale": length,
                    "restricted_r4_energy_coverage": float(coverage[v1._RANK - 1]),
                    "protected_residual_norm_at_proposed_step": float(np.linalg.norm(
                        np.einsum("rd,d->r", span, update[list(blocks)].ravel())))}


def _preflight(base, probe, proposed_old_logits):
    reference = v1._logits(probe.x, base)
    shift = proposed_old_logits - reference
    trials = []
    for scale in _GATE_SCALES:
        candidate = reference + scale * shift
        old_acc = _accuracy(candidate, probe.y)
        old_drop = _accuracy_drop(reference, candidate, probe.y)
        kl = v1._logit_kl(reference, candidate)
        fixed_limits = check_thresholds(old_drop, kl)
        accepted = fixed_limits["pass"] and old_drop < _GATE_DROP_LIMIT and kl < _GATE_KL_LIMIT
        trials.append({"scale": scale, "old_capability_acc": old_acc, "old_capability_drop": old_drop,
                       "logit_kl": kl, "passes_fixed_collapse_threshold": fixed_limits["pass"],
                       "accepted": accepted})
        if accepted:
            break
    return {"step_scale": scale, "step_shrink_count": len(trials) - 1,
            "decision_queries": len(trials), "allowed_decision_queries": len(_GATE_SCALES),
            "reference_queries": 1, "decision_examples_per_query": len(probe.y),
            "actual_candidate_example_queries": len(trials) * len(probe.y),
            "allowed_candidate_example_queries": len(_GATE_SCALES) * len(probe.y),
            "old_drop_guard_lt": _GATE_DROP_LIMIT, "kl_guard_lt": _GATE_KL_LIMIT,
            "proposal_nonzero": bool(np.any(shift)), "trials": trials}


def _group_compatible_tasks(base, old, raw):
    _, block_checks, pair_checks = v1._routing_inputs(base, old, raw)
    influential = [set(v1._top(np.linalg.norm(delta, axis=1), v1._EDIT_K)) for delta in raw]
    pair_table = {}
    trace = []
    for evidence in pair_checks:
        first, second = evidence["task_indices"]
        overlap = sorted(influential[first] & influential[second])
        block_evidence = [{"block": block, **block_checks[first, second][block]} for block in overlap]
        conflict = evidence["high_conflict"] or any(row["high_conflict"] for row in block_evidence)
        pair_table[first, second] = conflict
        trace.append({**evidence, "jointly_influential_blocks": block_evidence,
                      "requires_isolation": conflict})
    groups = []
    for task in range(len(raw)):
        group = next((group for group in groups if all(not pair_table[other, task] for other in group)), None)
        if group is None:
            groups.append([task])
        else:
            group.append(task)
    return groups, trace


def _slots_for_groups(raw, groups, failure_gradients):
    slots, protected_slots = [], []
    for group in groups:
        proposals = raw[group]
        raw_sum = proposals.sum(axis=0)
        blocks = v1._top(np.linalg.norm(proposals, axis=2).sum(axis=0), v1._SYNTH_K)
        plain = v1._mask_and_rescale(raw_sum, blocks, v1._SYNTH_NORM)
        protected, evidence = _protected_proposal(raw_sum, blocks, failure_gradients)
        slots.append({"blocks": list(blocks), "update": plain[list(blocks)].tolist()})
        protected_slots.append({"blocks": list(blocks), "update": protected[list(blocks)].tolist(),
                                "protection": evidence})
    return slots, protected_slots


def _expand_slots(slots):
    updates = []
    for slot in slots:
        blocks = v1._block_indices(slot["blocks"], v1._BLOCKS)
        update = np.zeros(_SHAPE)
        update[blocks] = slot["update"]
        updates.append(update)
    return updates


def _routed_logits(features, shared, updates, routes, repair=None):
    logits = v1._logits(features, shared)
    if repair is not None:
        logits += v1._logits(features, repair)
    for slot, update in enumerate(updates, start=1):
        selected = routes == slot
        logits[selected] += v1._logits(features[selected], update)
    return logits


def _fit_repair(base, shared, old, tasks, *, router=None, slots=()):
    batches = (old, *tasks)
    features = np.concatenate([batch.x for batch in batches])
    if router is None:
        fitted_logits = v1._logits(features, shared)
    else:
        fitted_logits = _routed_logits(features, shared, slots, predict_router(features, router))
    old_reference = v1._logits(old.x, base)
    targets = np.concatenate([old_reference, *(0.90 * batch.y for batch in tasks)])
    old_margin = old.y * old_reference
    importance = old.cost / (0.25 + np.abs(old_margin))
    weights = np.concatenate([3.5 * importance / (importance.sum()),
                              np.full(len(features) - len(old.y), 1.0 / (len(features) - len(old.y)))])
    x = features.reshape(len(features), -1)
    system = np.einsum("n,ni,nj->ij", weights, x, x) + 0.14 * np.eye(base.size)
    right = np.einsum("n,ni,n->i", weights, x, targets - fitted_logits)
    unconstrained = np.linalg.solve(system, right).reshape(base.shape)
    left, singular, right = np.linalg.svd(unconstrained, full_matrices=False)
    singular = singular[:REPAIR_RANK]
    cap_scale = min(1.0, _REPAIR_NORM / float(np.linalg.norm(singular))) if np.any(singular) else 1.0
    root = np.sqrt(singular * cap_scale)
    return {"left": (left[:, :REPAIR_RANK] * root).tolist(),
            "right": (right[:REPAIR_RANK] * root[:, None]).tolist()}


def _repair_matrix(factors):
    return np.einsum("br,rd->bd", np.asarray(factors["left"]), np.asarray(factors["right"]))


def _scale_slots(slots, scale):
    return [{**slot, "update": (scale * np.asarray(slot["update"])).tolist()} for slot in slots]


def _scale_repair(repair, scale):
    return {"left": (np.sqrt(scale) * np.asarray(repair["left"])).tolist(),
            "right": (np.sqrt(scale) * np.asarray(repair["right"])).tolist()}


def plan_seed(seed: int) -> dict:
    """Freeze the V1 candidates and V2 fits for one seed without an evaluation key."""
    seed = int(seed)
    data = _training_data(seed)
    v1_synthesis, _ = _v1_candidates(seed, data.v1_support)
    return _plan_from_data(seed, data, v1_synthesis)


def _plan_from_data(seed, data, v1_synthesis):
    support = data.v1_support
    base, raw = support.world.base, v1._task_updates(support)
    failure_gradients = _failure_gradients(support)
    methods = {name: v1_synthesis["methods"][v1_name] for name, v1_name in V1_METHODS.items()}
    methods.update({name: [] for name in (ADAPTIVE, ISOLATED, REPAIR, COMBINED)})
    conflict_by_prefix = []

    for prefix in range(1, len(raw) + 1):
        proposed = raw[:prefix]
        groups, pair_checks = _group_compatible_tasks(base, support.old, proposed)
        conflict_by_prefix.append({"prefix": prefix, "groups": groups, "pairs": pair_checks})
        naive = methods["v1_naive_sum"][prefix - 1]
        shared = np.asarray(naive["weights"])
        protected, protection = _protected_proposal(proposed.sum(axis=0), naive["blocks"], failure_gradients)
        adaptive_gate = _preflight(base, data.gate_old, v1._logits(data.gate_old.x, base + protected))
        adaptive = v1._write(base, adaptive_gate["step_scale"] * protected, naive["blocks"])
        methods[ADAPTIVE].append({"weights": adaptive.tolist(), "blocks": naive["blocks"],
                                  "protection": protection, "preflight": adaptive_gate})

        groups_x = [np.concatenate([data.router_tasks[task].x for task in group]) for group in groups]
        router = _fit_router([data.router_old.x, *groups_x])
        slots, protected_slots = _slots_for_groups(proposed, groups, failure_gradients)
        methods[ISOLATED].append({"slots": slots, "router": router, "groups": groups})

        repair_tasks = data.repair_tasks[:prefix]
        repair = _fit_repair(base, shared, data.repair_old, repair_tasks)
        methods[REPAIR].append({"weights": naive["weights"], "blocks": naive["blocks"], "repair": repair})

        expanded = _expand_slots(protected_slots)
        combined_repair = _fit_repair(base, base, data.repair_old, repair_tasks, router=router, slots=expanded)
        gate_routes = predict_router(data.gate_old.x, router)
        gate_logits = _routed_logits(data.gate_old.x, base, expanded, gate_routes, _repair_matrix(combined_repair))
        joint_gate = _preflight(base, data.gate_old, gate_logits)
        scale = joint_gate["step_scale"]
        methods[COMBINED].append({"slots": _scale_slots(protected_slots, scale), "router": router, "groups": groups,
                                  "repair": _scale_repair(combined_repair, scale), "preflight": joint_gate})

    return {"schema_version": 1, "seed": seed, "base_sha256": v1._base_digest(base), "methods": methods,
            "records": data.records, "compatibility": conflict_by_prefix}


@dataclass(frozen=True)
class _EvaluationData:
    old: v1._Batch
    tasks: tuple[v1._Batch, ...]
    shifted: tuple[v1._Batch, ...]
    unseen: tuple[v1._Batch, ...]
    features: np.ndarray
    slices: tuple[slice, ...]
    records: list[dict]


def _evaluation_data(seed, key, world):
    old, tasks, shifted, _, v1_records = v1._evaluation(seed, key, False, world)
    records = _namespace_v1(v1_records)
    unseen = tuple(v1._new_batch(world, pair, v1._rng(seed, "v2:verification:unseen", key, *pair), 320)
                   for pair in _UNSEEN_PAIRS)
    for pair, batch in zip(_UNSEEN_PAIRS, unseen, strict=True):
        records.extend(v1._batch_records(seed, _MODULE, "eval_unseen_combo", f"{pair[0]}-{pair[1]}", batch))
    batches = (old, *tasks, *shifted, *unseen)
    boundaries = np.cumsum([0, *(len(batch.y) for batch in batches)])
    slices = tuple(slice(start, stop) for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True))
    return _EvaluationData(old, tuple(tasks), tuple(shifted), unseen,
                           np.concatenate([batch.x for batch in batches]), slices, records)


def _router_metadata_audit(evaluation, router, original):
    # Perturb scorer-owned metadata and ordering before extracting the same feature rows.
    labelled = [(sample.copy(), {"label": int(label), "task_id": task, "index": index})
                for task, batch in enumerate((evaluation.old, *evaluation.tasks, *evaluation.shifted,
                                              *evaluation.unseen))
                for index, (sample, label) in enumerate(zip(batch.x, batch.y, strict=True))]
    removed = np.stack([features for features, _ in labelled])
    modified = [(features, {"label": -meta["label"], "task_id": -1, "index": -meta["index"] - 1})
                for features, meta in reversed(labelled)]
    removed_routes = predict_router(removed, router)
    modified_routes = predict_router(np.stack([features for features, _ in modified]), router)[::-1]
    removed_match = int(np.count_nonzero(original == removed_routes))
    modified_match = int(np.count_nonzero(original == modified_routes))
    accepted_empty = check_router_metadata({})["pass"]
    rejected_original = not check_router_metadata(labelled[0][1])["pass"]
    rejected_modified = not check_router_metadata(modified[0][1])["pass"]
    try:
        predict_router(removed[:1], {**router, **labelled[0][1]})
    except ValueError:
        model_rejects_injection = True
    else:
        model_rejects_injection = False
    return {"pass": removed_match == modified_match == len(original) and accepted_empty
                    and rejected_original and rejected_modified and model_rejects_injection,
            "examples_checked_elementwise": len(original), "metadata_removed_match_count": removed_match,
            "metadata_modified_and_reordered_match_count": modified_match, "empty_metadata_accepted": accepted_empty,
            "label_task_id_index_rejected": rejected_original and rejected_modified,
            "prediction_model_rejects_injected_fields": model_rejects_injection}


def _expected_routes(evaluation, groups):
    expected = np.zeros(len(evaluation.features), dtype=np.intp)
    task_count = len(evaluation.tasks)
    for slot, tasks in enumerate(groups, start=1):
        for task in tasks:
            expected[evaluation.slices[task + 1]] = slot
            expected[evaluation.slices[task_count + task + 1]] = slot
    return expected


def _route_metrics(evaluation, model, oracle):
    router = model["router"]
    expected = _expected_routes(evaluation, model["groups"])
    inference_examples = len(expected)
    if oracle:
        routes = expected
        elapsed_ms = 0.0
    else:
        start = perf_counter_ns()
        routes = predict_router(evaluation.features, router)
        elapsed_ms = (perf_counter_ns() - start) / 1e6
    routed = expected > 0
    old_slice = evaluation.slices[0]
    unseen_slice = slice(evaluation.slices[-len(evaluation.unseen)].start, None)
    prefix = sum(map(len, model["groups"]))
    targets = slice(evaluation.slices[1].start, evaluation.slices[prefix].stop)
    classes = len(router["offsets"])
    quadratic_terms = v1._BLOCKS * len(_COL)
    slots = len(model["slots"])
    return routes, {
        "router_acc": float(np.mean(routes[targets] == expected[targets])),
        "router_shifted_and_target_acc": float(np.mean(routes[routed] == expected[routed])),
        "router_old_fallback_rate": float(np.mean(routes[old_slice] == 0)),
        "router_unseen_fallback_rate": float(np.mean(routes[unseen_slice] == 0)),
        "router_ms": elapsed_ms,
        "router_ms_per_example": elapsed_ms / inference_examples,
        "router_examples": inference_examples,
        "router_inference_queries": 0 if oracle else inference_examples,
        "router_classes_scored_per_example": 0 if oracle else classes,
        "router_decision_budget": {"maximum_slot_writes_used_per_example": 1,
                                   "fallback_slot": 0, "slots_available": slots,
                                   "quadratic_feature_products_per_example": 0 if oracle else quadratic_terms,
                                   "class_multiply_accumulate_terms_per_example": 0 if oracle else classes * quadratic_terms,
                                   "expert_slots_applied_on_evaluation_examples": int(np.count_nonzero(routes)),
                                   "oracle_gold_route_lookups": inference_examples if oracle else 0,
                                   "oracle_expert_assignments": int(np.count_nonzero(routed)) if oracle else 0},
        "router_fit_examples": _OLD_SUPPORT_COUNT + prefix * _ROUTER_COUNT,
        "oracle_gold_route": oracle,
        "oracle_scope": ("已合成任务使用预期专家，旧样本、待合成任务和封存组合走回退。"
                         "保留真实路由器的参数账本，实测预测不调用它。") if oracle else None,
    }


def _fit_costs(name, model, prefix, support):
    preflight = model.get("preflight")
    details = {"v1_old_support_rows": len(support.old.y),
               "v1_task_support_rows": sum(len(task.y) for task in support.new_tasks[:prefix]),
               "safety_probe_reference_example_queries": 0, "safety_probe_analytic_candidate_example_queries": 0,
               "safety_probe_allowed_candidate_example_queries": 0, "safety_probe_full_step_example_queries": 0,
               "safety_probe_router_queries": 0, "repair_fit_old_reference_example_queries": 0,
               "repair_fit_candidate_example_queries": 0, "repair_fit_router_queries": 0}
    if preflight is not None:
        count = preflight["decision_examples_per_query"]
        details.update({"safety_probe_reference_example_queries": preflight["reference_queries"] * count,
                        "safety_probe_analytic_candidate_example_queries": preflight["actual_candidate_example_queries"],
                        "safety_probe_allowed_candidate_example_queries": preflight["allowed_candidate_example_queries"],
                        "safety_probe_full_step_example_queries": count,
                        "safety_probe_router_queries": count if name == COMBINED else 0})
    if "repair" in model:
        count = _OLD_SUPPORT_COUNT + _ROUTER_COUNT * prefix
        details.update({"repair_fit_old_reference_example_queries": _OLD_SUPPORT_COUNT,
                        "repair_fit_candidate_example_queries": count,
                        "repair_fit_router_queries": count if name == COMBINED else 0})
    return details


def _count_parameters(model):
    expert_params = sum(np.size(slot["update"]) for slot in model.get("slots", ()))
    router = model.get("router")
    router_params = sum(np.size(value) for value in router.values()) if router else 0
    factors = model.get("repair")
    repair_params = sum(np.size(value) for value in factors.values()) if factors else 0
    factor_norm = float(np.linalg.norm([np.linalg.norm(value) for value in factors.values()])) if factors else 0.0
    router_norm = float(np.linalg.norm([np.linalg.norm(value) for value in router.values()])) if router else 0.0
    return {"extra_params": int(expert_params + router_params + repair_params),
            "expert_extra_params": int(expert_params), "router_extra_params": int(router_params),
            "repair_extra_params": int(repair_params), "repair_factor_storage_norm": factor_norm,
            "router_parameter_storage_norm": router_norm}


def _candidate_logits(features, shared, updates, routes, repair):
    if routes is None:
        return v1._logits(features, shared if repair is None else shared + repair)
    return _routed_logits(features, shared, updates, routes, repair)


def _candidate_scores(name, prefix, model, evaluation, reference, support, audits):
    base = support.world.base
    shared = np.asarray(model.get("weights", base))
    repair = _repair_matrix(model["repair"]) if "repair" in model else None
    updates = _expand_slots(model.get("slots", ()))
    has_router = "router" in model
    routes, router_metrics = _route_metrics(evaluation, model, name == ORACLE) if has_router else (None, {})
    if name in (ISOLATED, COMBINED):
        audit = _router_metadata_audit(evaluation, model["router"], routes)
        audits["router_metadata_isolation"].append({"method": name, "prefix": prefix, **audit})

    repair_budget = _REPAIR_NORM if repair is not None else 0.0
    shared_budget = v1._SYNTH_NORM if "weights" in model else 0.0
    expert_budgets = [v1._SYNTH_NORM] * len(updates)
    allowed = float(np.linalg.norm([shared_budget, *expert_budgets, repair_budget]))
    budget = check_write_budget(base, shared, allowed, expert_updates=updates, repair_matrix=repair)
    budget_pass = (budget["pass"] and budget["shared_base_write_norm"] <= shared_budget + v1._NORM_ATOL
                   and all(norm <= cap + v1._NORM_ATOL for norm, cap in zip(budget["expert_write_norms"],
                                                                            expert_budgets, strict=True))
                   and budget["repair_write_norm"] <= repair_budget + v1._NORM_ATOL)
    if "blocks" in model:
        frozen = v1.check_frozen_blocks(base, shared, model["blocks"])
        budget_pass = budget_pass and frozen["pass"] and len(model["blocks"]) == v1._SYNTH_K
    if name in V1_METHODS:
        budget_pass = budget_pass and v1.check_edit_budget(base, shared, model["blocks"], k=v1._SYNTH_K,
                                                            target_norm=v1._SYNTH_NORM)["pass"]
    budget_pass = budget_pass and all(len(slot["blocks"]) == v1._SYNTH_K for slot in model.get("slots", ()))
    audits["actual_write_budget"].append({**budget, "pass": bool(budget_pass), "method": name, "prefix": prefix,
                                         "shared_norm_limit": shared_budget, "expert_norm_limits": expert_budgets,
                                         "repair_norm_limit": repair_budget})
    repair_metrics = {}
    if repair is not None:
        rank_gate = check_repair_rank(repair, REPAIR_RANK)
        shape_valid = np.shape(model["repair"]["left"]) == (_SHAPE[0], REPAIR_RANK) and np.shape(
            model["repair"]["right"]) == (REPAIR_RANK, _SHAPE[1])
        audits["repair_rank_budget"].append({**rank_gate, "pass": rank_gate["pass"] and shape_valid,
                                             "fixed_factor_shapes": shape_valid, "method": name, "prefix": prefix})
        repair_metrics = {"repair_rank": rank_gate["actual_rank"], "repair_allowed_rank": REPAIR_RANK,
                          "repair_shared_across_old_new_unseen": True,
                          "repair_fit_examples": _OLD_SUPPORT_COUNT + _ROUTER_COUNT * prefix}

    logits = _candidate_logits(evaluation.features, shared, updates, routes, repair)
    batches = (evaluation.old, *evaluation.tasks, *evaluation.shifted, *evaluation.unseen)
    acc = [_accuracy(logits[section], batch.y) for section, batch in zip(evaluation.slices, batches, strict=True)]
    base_acc = [_accuracy(reference[section], batch.y)
                for section, batch in zip(evaluation.slices, batches, strict=True)]
    old_slice = evaluation.slices[0]
    n_tasks = len(evaluation.tasks)
    merged_acc = float(np.mean(acc[1:prefix + 1]))
    base_merged_acc = float(np.mean(base_acc[1:prefix + 1]))
    old_drop = _accuracy_drop(reference[old_slice], logits[old_slice], evaluation.old.y)
    kl = v1._logit_kl(reference[old_slice], logits[old_slice])
    parameters = _count_parameters(model)
    storage_norm = float(np.linalg.norm([budget["shared_base_write_norm"], *budget["expert_write_norms"],
                                        parameters["router_parameter_storage_norm"],
                                        parameters["repair_factor_storage_norm"]]))
    row = {"prefix": prefix, "task_count": prefix, "tasks": prefix,
           "merged_task_mean_acc": merged_acc, "merged_task_gain_vs_base": merged_acc - base_merged_acc,
           "base_merged_task_mean_acc": base_merged_acc, "all_task_mean_acc": float(np.mean(acc[1:n_tasks + 1])),
           "task_acc": acc[1:n_tasks + 1], "shifted_merged_task_mean_acc": float(np.mean(acc[n_tasks + 1:n_tasks + prefix + 1])),
           "base_old_capability_acc": base_acc[0], "old_capability_acc": acc[0], "old_capability_drop": old_drop,
           "logit_kl": kl, "collapsed": check_thresholds(old_drop, kl)["collapsed"],
           "unseen_combo_acc": float(np.mean(acc[2 * n_tasks + 1:])), "unseen_combo_task_acc": acc[2 * n_tasks + 1:],
           "base_unseen_combo_acc": float(np.mean(base_acc[2 * n_tasks + 1:])),
           "base_params": int(base.size), "actual_write_norm": budget["actual_write_norm"],
           "allowed_write_norm": allowed, "shared_base_write_norm": budget["shared_base_write_norm"],
           "expert_write_norms": budget["expert_write_norms"], "repair_write_norm": budget["repair_write_norm"],
           "actual_written_parameter_count": budget["actual_written_parameter_count"],
           "shared_base_written_coordinates": budget["shared_base_written_coordinates"],
           "expert_written_coordinates": budget["expert_written_coordinates"],
           "materialized_repair_written_coordinates": budget["materialized_repair_written_coordinates"],
           "parameter_storage_write_norm": storage_norm, "costs": _fit_costs(name, model, prefix, support),
           **parameters, **router_metrics, **repair_metrics}
    row["costs"].update({"evaluation_reference_examples": len(reference),
                         "evaluation_candidate_examples": len(logits),
                         "evaluation_router_queries": router_metrics.get("router_inference_queries", 0)})
    if "preflight" in model:
        preflight = model["preflight"]
        trial = preflight["trials"][-1]
        audit = {"pass": bool(trial["accepted"] and preflight["decision_queries"] <= preflight["allowed_decision_queries"]),
                 "method": name, "prefix": prefix, "step_scale": preflight["step_scale"],
                 "decision_queries": preflight["decision_queries"], "allowed_decision_queries": preflight["allowed_decision_queries"]}
        audits["support_probe_preflight"].append(audit)
        support_accuracies = []
        for task in support.new_tasks[:prefix]:
            support_routes = predict_router(task.x, model["router"]) if has_router else None
            support_logits = _candidate_logits(task.x, shared, updates, support_routes, repair)
            support_accuracies.append(_accuracy(support_logits, task.y))
        row.update({"step_scale": preflight["step_scale"], "step_shrink_count": preflight["step_shrink_count"],
                    "decision_queries": preflight["decision_queries"], "allowed_decision_queries": preflight["allowed_decision_queries"],
                    "support_task_mean_acc": float(np.mean(support_accuracies)),
                    "effective_write_and_target_gain": budget["actual_write_norm"] > 0.0 and merged_acc > base_merged_acc,
                    "preflight": preflight})
    if "protection" in model:
        row.update(model["protection"])
    if name == COMBINED:
        row["expert_protection"] = [slot["protection"] for slot in model["slots"]]
    return row


def _repair_isolation_gate(support_records, evaluation_records):
    repair_roles = {_REPAIR_OLD_ROLE, _REPAIR_NEW_ROLE}
    repair = [row for row in support_records if row["role"] in repair_roles]
    other_support = [row for row in support_records if row["role"] not in repair_roles]
    positive = check_repair_support_isolation(repair, evaluation_records, other_support)
    if not repair or not evaluation_records:
        return positive
    example_by_role = {row["role"]: row for row in evaluation_records}
    injected_pairs = list(zip(repair[:len(example_by_role)], example_by_role.values(), strict=True))
    with_id = [{**row, "id": forbidden["id"]} for row, forbidden in injected_pairs] + repair[len(injected_pairs):]
    with_content = [{**row, "content_sha256": forbidden["content_sha256"]}
                    for row, forbidden in injected_pairs] + repair[len(injected_pairs):]
    id_check = check_repair_support_isolation(with_id, evaluation_records, other_support)
    content_check = check_repair_support_isolation(with_content, evaluation_records, other_support)
    id_rejected = not id_check["pass"] and id_check["evaluation_id_overlap"] == len(injected_pairs)
    content_rejected = not content_check["pass"] and content_check["evaluation_content_overlap"] == len(injected_pairs)
    return {**positive, "pass": positive["pass"] and id_rejected and content_rejected,
            "positive_case_passed": positive["pass"], "injected_eval_id_rejected": id_rejected,
            "renamed_eval_content_rejected": content_rejected,
            "injected_eval_id_count": id_check["evaluation_id_overlap"],
            "injected_eval_content_count": content_check["evaluation_content_overlap"],
            "checked_evaluation_roles": sorted(example_by_role)}


def _isolation_by_conflict(state):
    checks = []
    for prefix, (compat, isolated, combined) in enumerate(zip(state["compatibility"],
            state["methods"][ISOLATED], state["methods"][COMBINED], strict=True), start=1):
        locations = {task: slot for slot, group in enumerate(isolated["groups"]) for task in group}
        conflicts = [row["task_indices"] for row in compat["pairs"] if row["requires_isolation"]]
        separated = all(locations[first] != locations[second] for first, second in conflicts)
        groups_valid = (sorted(task for group in isolated["groups"] for task in group) == list(range(prefix))
                        and len(isolated["groups"]) == len(isolated["slots"]) == len(combined["slots"])
                        and isolated["groups"] == combined["groups"] == compat["groups"])
        checks.append({"prefix": prefix, "pass": bool(separated and groups_valid),
                       "separated_conflicting_pairs": sum(locations[a] != locations[b] for a, b in conflicts),
                       "conflicting_pairs": len(conflicts), "physically_stored_slot_count": len(isolated["slots"])})
    return checks


def _protection_gate(state, support):
    gradients = _failure_gradients(support)
    base = support.world.base
    checks = []
    for name in (ADAPTIVE, COMBINED):
        for prefix, model in enumerate(state["methods"][name], start=1):
            if name == ADAPTIVE:
                updates = [np.asarray(model["weights"]) - base]
                parts = [model]
            else:
                updates = _expand_slots(model["slots"])
                parts = model["slots"]
            for index, (part, update) in enumerate(zip(parts, updates, strict=True), start=1):
                blocks, claimed = part["blocks"], part["protection"]
                active = gradients[:, blocks].reshape(len(gradients), -1)
                _, singular, vectors = np.linalg.svd(active, full_matrices=False)
                energies = np.cumsum(singular ** 2) / np.sum(singular ** 2)
                rank = claimed["protection_rank"]
                required = int(np.searchsorted(energies, _ENERGY_TARGET)) + 1
                max_rank = active.shape[1] - 1
                valid_rank = rank == min(required, max_rank)
                energy = float(energies[rank - 1])
                residual = float(np.linalg.norm(np.einsum("rd,d->r", vectors[:rank], update[blocks].ravel())))
                passes = (valid_rank and (energy >= _ENERGY_TARGET or rank == max_rank)
                          and np.isclose(energy, claimed["protected_energy_coverage"], rtol=0.0, atol=1e-12)
                          and residual < v1._RESIDUAL_ATOL)
                checks.append({"method": name, "prefix": prefix, "slot": index, "pass": bool(passes),
                               "rank": rank, "actual_energy_coverage": energy, "energy_target": _ENERGY_TARGET,
                               "actual_protected_residual_norm": residual})
    return checks


def _v1_parity(world, evaluation, methods, anchored, bases):
    truth = v1._synthesis_scores(world, evaluation.old, evaluation.tasks, anchored, anchored, bases, defaultdict(list))
    numeric = ("merged_task_mean_acc", "all_task_mean_acc", "old_capability_acc", "old_capability_drop",
               "logit_kl", "collapse_rate", "actual_write_norm")
    checks = []
    for name, anchor in V1_METHODS.items():
        for prefix, (actual, expected) in enumerate(zip(methods[name], truth[anchor]["prefixes"], strict=True), start=1):
            maximum = max(abs(actual[field] - expected[field]) for field in numeric)
            exact = all(actual[field] == expected[field] for field in ("collapsed", "task_acc", "actual_written_parameter_count"))
            checks.append({"method": name, "prefix": prefix, "pass": exact and maximum <= 1e-12,
                           "maximum_absolute_metric_error": maximum, "collapse_matches_v1": actual["collapsed"] == expected["collapsed"]})
    return checks


def _same_direction_norm_sweep(base, evaluation, reference, methods):
    old_slice = evaluation.slices[0]
    base_old = reference[old_slice]
    actual_labels = evaluation.old.y
    base_correct = (base_old >= 0.0) == (actual_labels > 0.0)
    sweeps = []
    for name in V1_METHODS:
        for prefix, row in enumerate(methods[name], start=1):
            delta = np.asarray(row["weights"]) - base
            shift = v1._logits(evaluation.features, delta)
            points = []
            for scale in (1.0, 0.75, 0.5, 0.25, 0.0):
                logits = reference + scale * shift
                old = logits[old_slice]
                correct = (old >= 0.0) == (actual_labels > 0.0)
                acc = float(np.mean(correct))
                old_drop = _accuracy_drop(base_old, old, actual_labels)
                kl = v1._logit_kl(base_old, old)
                new_acc = [_accuracy(logits[evaluation.slices[index + 1]], batch.y)
                           for index, batch in enumerate(evaluation.tasks[:prefix])]
                points.append({"scale": scale, "actual_write_norm": float(np.linalg.norm(scale * delta)),
                               "old_capability_acc": acc, "old_capability_drop": old_drop, "logit_kl": kl,
                               "newly_wrong_old_examples": int(np.count_nonzero(base_correct & ~correct)),
                               "newly_correct_old_examples": int(np.count_nonzero(~base_correct & correct)),
                               "merged_task_mean_acc": float(np.mean(new_acc)),
                               "collapsed": check_thresholds(old_drop, kl)["collapsed"]})
            sweeps.append({"method": name, "prefix": prefix, "points": points})
    return sweeps


def _conflict_effects(support, compatibility):
    base, old = support.world.base, support.old
    raw = v1._task_updates(support)
    _, block_checks, _ = v1._routing_inputs(base, old, raw)
    baseline_old_acc = v1._accuracy(old, base)
    rows = []
    for pair in compatibility[-1]["pairs"]:
        first, second = pair["task_indices"]
        blocks = [{"block": block, **check} for block, check in enumerate(block_checks[first, second])]
        controls = []
        for delta in (raw[first], raw[second], raw[first] + raw[second]):
            written = base + delta * (v1._SYNTH_NORM / np.linalg.norm(delta))
            controls.append({"old_accuracy_drop": baseline_old_acc - v1._accuracy(old, written),
                             "old_logit_kl": v1._logit_kl(v1._logits(old.x, base), v1._logits(old.x, written)),
                             "first_task_support_acc": v1._accuracy(support.new_tasks[first], written),
                             "second_task_support_acc": v1._accuracy(support.new_tasks[second], written)})
        rows.append({**pair, "all_blocks": blocks, "matched_write_norm_probe": {
            "actual_write_norm": v1._SYNTH_NORM, "first_separate": controls[0], "second_separate": controls[1],
            "joint": controls[2], "joint_minus_best_separate_old_drop":
                controls[2]["old_accuracy_drop"] - min(c["old_accuracy_drop"] for c in controls[:2]),
            "joint_minus_individual_target_mean_acc": float(np.mean([
                controls[2]["first_task_support_acc"] - controls[0]["first_task_support_acc"],
                controls[2]["second_task_support_acc"] - controls[1]["second_task_support_acc"]]))}})
    pair_count = sum(row["requires_isolation"] for row in rows)
    blocks = [block for row in rows for block in row["all_blocks"]]
    block_count = sum(row["high_conflict"] for row in blocks)
    influential = [block for row in rows for block in row["jointly_influential_blocks"]]
    influential_count = sum(row["high_conflict"] for row in influential)
    return {"pair_count": len(rows), "conflicting_pair_count": pair_count,
            "compatible_pair_count": len(rows) - pair_count, "block_check_count": len(blocks),
            "conflicting_block_check_count": block_count, "compatible_block_check_count": len(blocks) - block_count,
            "jointly_influential_block_check_count": len(influential),
            "conflicting_jointly_influential_block_check_count": influential_count,
            "update_cosine_conflict_lt": v1._CONFLICT_COSINE,
            "logit_kl_interaction_conflict_gt": v1._CONFLICT_KL_INTERACTION,
            "scope": "V1 training-side old probe, raw task proposals and V1 block-unit proposals", "pairs": rows,
            "by_prefix": [{"prefix": row["prefix"], "expert_groups": row["groups"],
                           "conflicting_pair_count": sum(pair["requires_isolation"] for pair in row["pairs"]),
                           "compatible_pair_count": sum(not pair["requires_isolation"] for pair in row["pairs"])}
                          for row in compatibility]}


def _diagnosis(state, evaluation, reference, support, v1_bases, scored):
    gradients = _failure_gradients(support).reshape(len(support.old.y), -1)
    singular = np.linalg.svd(gradients, compute_uv=False)
    power = singular ** 2
    r4_count = v1._RANK
    coverage = float(power[:r4_count].sum() / power.sum())
    sweeps = _same_direction_norm_sweep(support.world.base, evaluation, reference, state["methods"])
    conflicts = _conflict_effects(support, state["compatibility"])
    v1_rows = [row for name in V1_METHODS for row in scored[name]]
    thresholds = [check_thresholds(row["old_capability_drop"], row["logit_kl"]) for row in v1_rows]
    causes = {"old_drop_only": sum(row["old_drop_crossed"] and not row["kl_crossed"] for row in thresholds),
              "kl_only": sum(row["kl_crossed"] and not row["old_drop_crossed"] for row in thresholds),
              "both": sum(row["old_drop_crossed"] and row["kl_crossed"] for row in thresholds),
              "total_collapsed": sum(row["collapsed"] for row in thresholds)}
    recovered = {str(scale): sum(row["points"][0]["collapsed"] and not row["points"][index]["collapsed"]
                                 for row in sweeps) for index, scale in enumerate((0.75, 0.5, 0.25), start=1)}
    relative_spectrum = (power / power.sum()).tolist()
    if causes["old_drop_only"] > max(causes["kl_only"], causes["both"]):
        primary = (f"V1 的 {causes['total_collapsed']} 次坍塌中，{causes['old_drop_only']} 次仅由旧能力准确率下降触发。"
                   f"固定更新方向并把范数减半或减至四分之一，分别挽回 {recovered['0.5']} 和 {recovered['0.25']} 个前缀。")
    else:
        primary = (f"V1 的 {causes['total_collapsed']} 次坍塌按触发阈值分为旧准确率 {causes['old_drop_only']} 次、"
                   f"KL {causes['kl_only']} 次、同时触发 {causes['both']} 次。"
                   f"固定方向并把范数减半挽回 {recovered['0.5']} 个前缀。")
    projected_power = float(np.sum(np.einsum("nd,dr->nr", gradients, v1_bases["protected_subspace_failure"]) ** 2)
                            / power.sum())
    return {"r4_failure_spectrum_coverage": coverage, "v1_failure_basis_actual_energy_coverage": projected_power,
            "failure_gradient_relative_spectrum": relative_spectrum,
            "r4_writable_energy_coverage_by_prefix": [row["restricted_r4_energy_coverage"] for row in scored[ADAPTIVE]],
            "adaptive_writable_energy_coverage_by_prefix": [row["protected_energy_coverage"] for row in scored[ADAPTIVE]],
            "same_model_norm_sweep": sweeps, "collapse_threshold_triggers": causes,
            "half_norm_recovers_collapsed_prefixes": recovered["0.5"], "nonzero_norm_recoveries": recovered,
            "conflict_and_compatibility": conflicts,
            "main_finding": primary,
            "causal_scope": "同方向缩放只识别这些权重方向上的步长效应。谱覆盖、写入方向和任务冲突同时变化，现有对照无法分别归因。",
            "readout_scope": "V1 分数对权重线性，任务更新的 logit 位移可相加。准确率的判别阈值与 Bernoulli logit KL 的读出非线性。",
            "cost_scope": {
                "actual_write_norm": "共享基座增量、独立专家增量、修复矩阵的范数按平方和开根合计。",
                "parameter_storage_write_norm": "按实际保存的共享写入、专家增量、路由系数和修复因子合计。",
                "extra_params": "每个专家的实际分块存储、路由器二次项与偏置、共享修复器两个因子的浮点数数量。",
                "router_ms": "实测特征路由器批量推理时间，特征乘积、类打分、分数差比较及回退均计入。",
                "decision_queries": "每次尝试检查训练旧探针的准确率下降和 KL，步长变化按线性分数位移重算。",
            },
            "unseen_combo_pairs": [list(pair) for pair in _UNSEEN_PAIRS],
            "unseen_combos_used_for_method_selection_or_fit": False}


def _audited(checks):
    return {"pass": bool(checks) and all(check["pass"] for check in checks), "checks": checks}


def score_seed(seed: int, evaluation_key: str, state: dict) -> dict:
    """Rebuild public data, audit the frozen candidates, and score common keyed evaluation batches."""
    if not isinstance(evaluation_key, str) or not evaluation_key:
        raise ValueError("a nonempty evaluation key is required")
    if not isinstance(state, dict):
        raise ValueError("state must be a dictionary returned by plan_seed")
    data = _training_data(int(seed))
    support = data.v1_support
    world = support.world
    anchored, bases = _v1_candidates(int(seed), support)
    expected = _plan_from_data(int(seed), data, anchored)
    try:
        fields = ("methods", "compatibility")
        observed_sha = v1._sha([state.get(field) for field in fields])
        expected_sha = v1._sha([expected[field] for field in fields])
    except (ValueError, TypeError, OverflowError) as exc:
        replay = {"pass": False, "error": str(exc)}
    else:
        replay = {"pass": observed_sha == expected_sha, "public_support_only": True,
                  "expected_candidate_sha256": expected_sha, "observed_candidate_sha256": observed_sha}

    # The sealed evaluation key enters data generation only after support replay has finished.
    evaluation = _evaluation_data(int(seed), evaluation_key, world)
    reference = v1._logits(evaluation.features, world.base)
    audits = defaultdict(list)
    methods = {}
    for name in METHODS:
        frozen = state["methods"][ISOLATED if name == ORACLE else name]
        rows = []
        collapse_count = 0
        for prefix, model in enumerate(frozen, start=1):
            row = _candidate_scores(name, prefix, model, evaluation, reference, support, audits)
            collapse_count += row["collapsed"]
            rows.append({**row, "collapse_count": collapse_count, "collapse_rate": collapse_count / prefix})
        methods[name] = rows

    positive = check_thresholds(np.nextafter(v1._COLLAPSE_ACC_DROP, 0.0), np.nextafter(v1._COLLAPSE_KL, 0.0))["pass"]
    old_negative = check_thresholds(v1._COLLAPSE_ACC_DROP, 0.0)["collapsed"]
    kl_negative = check_thresholds(0.0, v1._COLLAPSE_KL)["collapsed"]
    support_ledger = state.get("records", [])
    start_match = state.get("base_sha256") == expected["base_sha256"] and state.get("seed") == expected["seed"]
    router_checks = [{"prefix": prefix, "pass": isolated["router"] == combined["router"]}
                     for prefix, (isolated, combined) in enumerate(zip(state["methods"][ISOLATED],
                        state["methods"][COMBINED], strict=True), start=1)]
    gates = {"common_initialization": {"pass": start_match, "base_sha256": expected["base_sha256"]},
             "frozen_support_candidate_replay": replay,
             "support_evaluation_isolation": v1._record_gate(support_ledger, expected["records"], evaluation.records),
             "repair_support_isolation": _repair_isolation_gate(support_ledger, evaluation.records),
             "collapse_threshold_boundaries": {"pass": positive and old_negative and kl_negative,
                                               "strictly_below_both_passes": positive,
                                               "exact_old_drop_collapses": old_negative,
                                               "exact_kl_collapses": kl_negative},
             "v1_anchor_parity": _audited(_v1_parity(world, evaluation, methods, anchored, bases)),
             "expert_conflict_isolation": _audited(_isolation_by_conflict(state)),
             "combined_uses_same_feature_router": _audited(router_checks),
             "adaptive_protection": _audited(_protection_gate(state, support)),
             "unseen_combo_isolation": {"pass": not bool(set(_UNSEEN_PAIRS) & set((*v1._TRAIN_PAIRS, *v1._EDIT_PAIRS))),
                                        "unseen_pair_count": len(_UNSEEN_PAIRS),
                                        "evaluated_examples": sum(len(batch.y) for batch in evaluation.unseen)},
             **{name: _audited(checks) for name, checks in audits.items()}}
    return {"methods": methods, "diagnosis": _diagnosis(state, evaluation, reference, support, bases, methods),
            "gates": gates, "records": evaluation.records}
