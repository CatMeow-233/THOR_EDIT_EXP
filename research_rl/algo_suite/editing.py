"""Two sealed, CPU-only weight editing experiments on a shared linear model."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter_ns

import numpy as np

from .addressing import pareto_select

__all__ = [
    "plan_editing", "score_editing", "check_frozen_blocks", "check_edit_budget",
    "check_protected_residual", "project_protected_update", "check_routing_priority",
]

_BLOCKS = 8
_WIDTH = 12
_EDIT_K = 2
_EDIT_NORM = 1.0
_SYNTH_K = 4
_SYNTH_NORM = 1.55
_RANK = 4
_NORM_ATOL = 1e-10
_RESIDUAL_ATOL = 1e-5
_COLLAPSE_ACC_DROP = 0.15
_COLLAPSE_KL = 0.075
_RISK_WEIGHT = 4.0
_CONFLICT_COSINE = -0.20
_CONFLICT_KL_INTERACTION = 0.012

_VOCAB = (
    ("amber", "golden resin", "warm light"),
    ("coral", "reef pink", "salmon shade"),
    ("fern", "green frond", "woodland frond"),
    ("iris", "violet flower", "blue flag"),
    ("jade", "green stone", "polished nephrite"),
    ("plum", "purple fruit", "orchard purple"),
    ("slate", "gray rock", "roof stone"),
    ("teal", "blue green tint", "cool light"),
)
_TRAIN_PAIRS = tuple(pair for pair in combinations(range(_BLOCKS), 2)
                     if min(pair[1] - pair[0], _BLOCKS - pair[1] + pair[0]) <= 2)
_EDIT_PAIRS = ((0, 3), (0, 4), (1, 4), (2, 7))
_WEIGHT_METHODS = (
    "random_blocks", "activation_topk", "target_grad_topk", "vocab_semantic_retriever",
    "pareto_safe_search",
)
_SYNTH_METHODS = (
    "naive_sum", "norm_clipped_avg", "protected_subspace_random",
    "protected_subspace_activation", "protected_subspace_failure", "block_routed_synthesis",
)


def _gate(passed, *, error, **evidence):
    return {"pass": bool(passed), **evidence, **({} if passed else {"error": error})}


def _weight_arrays(base, candidate):
    old, new = np.asarray(base), np.asarray(candidate)
    if (old.ndim != 2 or not old.size or old.shape != new.shape or old.dtype != new.dtype
            or old.dtype.kind != "f" or not np.isfinite(old).all() or not np.isfinite(new).all()):
        raise ValueError("expected finite matching 2-D floating weight arrays and dtypes")
    return old, new


def _block_indices(selected_blocks, n_blocks):
    selected = np.asarray(tuple(selected_blocks))
    if selected.size == 0:
        return np.empty(0, dtype=np.intp)
    if (selected.ndim != 1 or selected.dtype.kind not in "iu" or np.unique(selected).size != selected.size
            or np.any(selected < 0) or np.any(selected >= n_blocks)):
        raise ValueError("selected blocks must be distinct in-range integers")
    return selected.astype(np.intp)


def _changed_bytes(base, candidate):
    old = np.ascontiguousarray(base).view(np.uint8).reshape(*base.shape, base.dtype.itemsize)
    new = np.ascontiguousarray(candidate).view(np.uint8).reshape(old.shape)
    return np.any(old != new, axis=2)


def check_frozen_blocks(base, candidate, selected_blocks) -> dict:
    """Check unselected blocks byte for byte, including the sign of floating zero."""
    try:
        old, new = _weight_arrays(base, candidate)
        selected = _block_indices(selected_blocks, len(old))
    except (TypeError, ValueError) as exc:
        return _gate(False, error=str(exc))
    frozen = np.ones(len(old), dtype=bool)
    frozen[selected] = False
    changed = _changed_bytes(old[frozen], new[frozen])
    with np.errstate(over="ignore", invalid="ignore"):
        difference = new[frozen].astype(np.float64) - old[frozen].astype(np.float64)
    max_abs_diff = float(np.max(np.abs(difference), initial=0.0))
    return _gate(not changed.any(), error="unselected weight bytes changed",
                 frozen_block_max_abs_diff=max_abs_diff if math.isfinite(max_abs_diff) else None,
                 frozen_coordinates_changed_bytewise=int(changed.sum()),
                 frozen_block_count=int(frozen.sum()))


def check_edit_budget(base, candidate, selected_blocks, *, k: int,
                      target_norm: float | None = None, norm_atol: float = _NORM_ATOL) -> dict:
    """Gate exact block/coordinate writes, frozen bytes, and the realized delta norm."""
    try:
        selected_blocks = tuple(selected_blocks)
        old, new = _weight_arrays(base, candidate)
        selected = _block_indices(selected_blocks, len(old))
        expected_k = operator.index(k)
        if not 0 <= expected_k <= len(old):
            raise ValueError("k is outside the block count")
        if (not math.isfinite(norm_atol) or norm_atol < 0
                or target_norm is not None and (not math.isfinite(target_norm) or target_norm < 0)):
            raise ValueError("norm target and tolerance must be finite and nonnegative")
    except (TypeError, ValueError) as exc:
        return _gate(False, error=str(exc))
    frozen = check_frozen_blocks(old, new, selected_blocks)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = new.astype(np.float64) - old.astype(np.float64)
    block_count = len(selected)
    scalar_budget = expected_k * old.shape[1]
    nonzero = int(np.count_nonzero(delta))
    realized_norm = float(np.linalg.norm(delta))
    norm_error = None if target_norm is None else abs(realized_norm - target_norm)
    passed = (frozen["pass"] and block_count == expected_k and nonzero == scalar_budget
              and math.isfinite(realized_norm) and (norm_error is None or norm_error <= norm_atol))
    return _gate(passed, error="block count, actual coordinate count, frozen bytes, or write norm disagrees",
                 selected_block_count=block_count, expected_block_count=expected_k,
                 selected_parameter_count=block_count * old.shape[1],
                 actual_written_parameter_count=nonzero, expected_parameter_count=scalar_budget,
                 actual_write_norm=realized_norm if math.isfinite(realized_norm) else None,
                 target_write_norm=target_norm,
                 actual_write_norm_abs_error=norm_error if norm_error is not None and math.isfinite(norm_error) else None,
                 frozen_block_max_abs_diff=frozen["frozen_block_max_abs_diff"],
                 frozen_coordinates_changed_bytewise=frozen["frozen_coordinates_changed_bytewise"])


def _basis_array(protected_basis, dimension):
    basis = np.asarray(protected_basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != dimension or not np.isfinite(basis).all():
        raise ValueError("expected a finite (number of parameters, rank) protection basis")
    return basis


def check_protected_residual(base, candidate, protected_basis, *, tolerance: float = _RESIDUAL_ATOL) -> dict:
    """Check ||U.T @ (W_written - W)|| using the full, original protection basis U."""
    try:
        old, new = _weight_arrays(base, candidate)
        basis = _basis_array(protected_basis, old.size)
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be positive and finite")
    except (TypeError, ValueError) as exc:
        return _gate(False, error=str(exc))
    residual = float(np.linalg.norm(basis.T @ (new.astype(np.float64) - old.astype(np.float64)).ravel()))
    return _gate(residual < tolerance, error="realized update violates the original protected subspace",
                 protected_residual_norm=residual, tolerance=tolerance, protection_rank=basis.shape[1])


def check_routing_priority(upstream_blocks, conflicting_blocks, chosen_block: int) -> dict:
    """Enforce the first conflict-free upstream primary, or allow a conflict-free expansion."""
    try:
        upstream = _block_indices(upstream_blocks, _BLOCKS).tolist()
        conflicting = _block_indices(conflicting_blocks, _BLOCKS).tolist()
        chosen, = _block_indices((chosen_block,), _BLOCKS).tolist()
        if len(upstream) != _EDIT_K:
            raise ValueError("upstream must supply the ordered editing block budget")
    except (TypeError, ValueError) as exc:
        return _gate(False, error=str(exc))
    required = next((block for block in upstream if block not in conflicting), None)
    return _gate(chosen not in conflicting and (required is None or chosen == required),
                 error="primary block conflicts or skips an available upstream address",
                 upstream_blocks=upstream, conflicting_blocks=conflicting, chosen_block=chosen,
                 required_upstream_block=required, expansion_required=required is None)


def project_protected_update(update, selected_blocks, protected_basis, *, target_norm: float) -> np.ndarray:
    """Project the selected coordinates onto null(U_active.T) and restore the write norm."""
    raw = np.asarray(update, dtype=np.float64)
    if raw.ndim != 2 or not np.isfinite(raw).all() or not math.isfinite(target_norm) or target_norm <= 0:
        raise ValueError("expected a finite 2-D update and a strictly positive finite norm")
    selected = _block_indices(selected_blocks, len(raw))
    basis = _basis_array(protected_basis, raw.size)
    restricted = basis.reshape(*raw.shape, basis.shape[1])[selected].reshape(selected.size * raw.shape[1],
                                                                             basis.shape[1])
    vectors, singular_values, _ = np.linalg.svd(restricted, full_matrices=False)
    largest = float(singular_values.max(initial=0.0))
    span = vectors[:, singular_values > np.finfo(float).eps * max(restricted.shape) * largest]
    update_active = raw[selected].ravel()
    projected = update_active - span @ (span.T @ update_active)
    length = float(np.linalg.norm(projected))
    if length <= 1e-12 * max(1.0, float(np.linalg.norm(update_active))):
        raise ValueError("selected coordinates have no usable update after projection")
    result = np.zeros_like(raw)
    result[selected] = (projected * (target_norm / length)).reshape(len(selected), raw.shape[1])
    return result


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _base_digest(base):
    return hashlib.sha256(base.astype("<f8", copy=False).tobytes()).hexdigest()


def _rng(seed, domain, *parts):
    digest = bytes.fromhex(_sha([int(seed), domain, *parts]))
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


@dataclass(frozen=True)
class _World:
    base: np.ndarray
    basis: np.ndarray
    concept_blocks: np.ndarray
    fragility: np.ndarray


@dataclass(frozen=True)
class _Batch:
    x: np.ndarray
    y: np.ndarray
    cost: np.ndarray | None = None


@dataclass(frozen=True)
class _Support:
    world: _World
    old: _Batch
    prior_pairs: tuple[_Batch, ...]
    new_tasks: tuple[_Batch, ...]
    records: list[dict]


def _world(seed):
    rng = _rng(seed, "base:v1")
    basis, _ = np.linalg.qr(rng.normal(size=(_BLOCKS, _WIDTH, _WIDTH)))
    base = basis[:, :, 0] * rng.uniform(0.54, 0.69, size=(_BLOCKS, 1))
    return _World(base, basis, rng.permutation(_BLOCKS), rng.uniform(0.35, 0.95, size=_BLOCKS))


def _physical(world, latent):
    return np.einsum("bdf,nbf->nbd", world.basis, latent)


def _new_batch(world, pair, rng, count, *, shift=False):
    y = rng.choice([-1.0, 1.0], count)
    latent = rng.normal(0.0, 0.22 if shift else 0.18, size=(count, _BLOCKS, _WIDTH))
    for concept, partner in (pair, pair[::-1]):
        block = world.concept_blocks[concept]
        strength = 0.66 + 0.09 * ((concept + 2 * partner) % 5)
        latent[:, block, 1] += strength * y
        angle = 2 * math.pi * partner / _BLOCKS
        latent[:, block, 2] += 0.40 * math.cos(angle) * y
        latent[:, block, 3] += 0.40 * math.sin(angle) * y
    spare = [world.concept_blocks[i] for i in range(_BLOCKS) if i not in pair]
    nuisance = spare[(pair[0] + pair[1] + int(shift)) % len(spare)]
    latent[:, nuisance, 5:8] += rng.normal(0.0, 1.8, size=(count, 3))
    return _Batch(_physical(world, latent), y)


def _old_batch(world, rng, count):
    y = rng.choice([-1.0, 1.0], count)
    rows = np.arange(count)
    focus = np.resize(rng.permutation(_BLOCKS), count)
    fragile = rng.random(count) < world.fragility[focus]
    margins = np.where(fragile, rng.uniform(0.22, 0.65, count), rng.uniform(1.30, 2.60, count))
    latent = rng.normal(0.0, 0.24, size=(count, _BLOCKS, _WIDTH))
    latent[:, :, 0] = rng.normal(0.0, 0.028, size=(count, _BLOCKS))
    latent[rows, focus, 0] += y * margins
    latent[rows, focus, 1] += np.where(fragile, -0.75, 0.28) * y
    latent[rows, focus, 2] += np.where(fragile, 0.48, 0.18) * rng.normal(size=count)
    salient = rng.integers(0, _BLOCKS, count)
    latent[rows, salient, 4] += rng.normal(0, 1.65, count)
    y *= np.where(rng.random(count) < 0.025, -1.0, 1.0)
    costs = np.where(fragile, 1.5 + 2.0 * world.fragility[focus], 1.0)
    return _Batch(_physical(world, latent), y, costs)


def _record(seed, module, role, index, content):
    return {"id": f"seed:{seed}:{module}:{role}:{index}", "role": role, "content_sha256": _sha(content)}


def _batch_records(seed, module, role, group, batch):
    records = []
    for index, (features, label) in enumerate(zip(batch.x, batch.y, strict=True)):
        content = {"features": features.tolist(), "label": int(label)}
        if batch.cost is not None:
            content["failure_cost"] = float(batch.cost[index])
        records.append(_record(seed, module, role, f"{group}:{index}", content))
    return records


def _canonical(pair):
    return "edit " + " and ".join(_VOCAB[index][0] for index in pair)


def _paraphrase(pair, rng):
    first, second = np.asarray(pair)[rng.permutation(2)]
    aliases = [_VOCAB[index][int(rng.integers(1, len(_VOCAB[index])))] for index in (first, second)]
    templates = ("blend {} with {}", "combine {} alongside {}", "use {} together with {}")
    return templates[int(rng.integers(len(templates)))].format(*aliases)


def _request_features(request):
    words = " " + " ".join(re.findall(r"[a-z]+", request.lower())) + " "
    features = np.asarray([any(f" {alias} " in words for alias in aliases) for aliases in _VOCAB], dtype=float)
    if features.sum() != 2:
        raise ValueError("request must name exactly two known semantic concepts")
    return features


def _support(seed, quick):
    world = _world(seed)
    old = _old_batch(world, _rng(seed, "support:old"), 96 if quick else 240)
    records = _batch_records(seed, "editing_shared", "train_old_support", "old", old)
    prior = []
    for index, pair in enumerate(_TRAIN_PAIRS):
        batch = _new_batch(world, pair, _rng(seed, "support:retrieval", index), 24 if quick else 56)
        records.extend(_batch_records(seed, "exp_weight_search", "train_retrieval_support", index, batch))
        records.append(_record(seed, "exp_weight_search", "train_retrieval_request", index,
                               {"request": _canonical(pair)}))
        prior.append(batch)
    new = []
    for index, pair in enumerate(_EDIT_PAIRS):
        batch = _new_batch(world, pair, _rng(seed, "support:adaptation", index), 40 if quick else 88)
        records.extend(_batch_records(seed, "editing_shared", "train_adaptation_support", index, batch))
        records.append(_record(seed, "exp_weight_search", "train_edit_request", index,
                               {"request": _canonical(pair)}))
        new.append(batch)
    return _Support(world, old, tuple(prior), tuple(new), records)


def _logits(x, w):
    return np.einsum("nbd,bd->n", x, w)


def _sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def _new_gradient(base, task):
    margin = task.y * _logits(task.x, base)
    return np.einsum("n,nbd->bd", task.y * _sigmoid(-margin), task.x) / len(task.y)


def _cosine(first, second):
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.sum(first * second) / denom) if denom else 0.0


def _write(base, update, blocks):
    selected = np.asarray(blocks, dtype=np.intp)
    result = base.copy()
    result[selected] = base[selected] + update[selected]
    return result


def _block_unit_updates(raw, block_norm):
    lengths = np.linalg.norm(raw, axis=1, keepdims=True)
    if np.any(lengths <= 0.0):
        raise ValueError("unable to produce a nonzero proposal in every block")
    return raw * (block_norm / lengths)


def _block_values(base, task, old, proposals):
    new_margin = task.y * _logits(task.x, base)
    old_margin = old.y * _logits(old.x, base)
    new_change = task.y[:, None] * np.einsum("nbd,bd->nb", task.x, proposals)
    old_change = old.y[:, None] * np.einsum("nbd,bd->nb", old.x, proposals)
    new_loss = np.logaddexp(0.0, -new_margin[:, None])
    new_after = np.logaddexp(0.0, -new_margin[:, None] - new_change)
    old_loss = np.logaddexp(0.0, -old_margin[:, None])
    old_after = np.logaddexp(0.0, -old_margin[:, None] - old_change)
    low_margin_cost = old.cost / (0.25 + np.abs(old_margin))
    regression_cost = (old_margin[:, None] > 0.0) & (old_margin[:, None] + old_change <= 0.0)
    harm = np.maximum(old_after - old_loss, 0.0) + regression_cost * 0.25
    gains = (new_loss - new_after).mean(axis=0)
    risks = (low_margin_cost[:, None] * harm).sum(axis=0) / low_margin_cost.sum()
    return gains, risks


def _top(values, k):
    return tuple(int(index) for index in np.argsort(-values, kind="stable")[:k])


def _fit_retriever(support):
    features = np.stack([_request_features(_canonical(pair)) for pair in _TRAIN_PAIRS])
    target = np.stack([np.linalg.norm(_new_gradient(support.world.base, batch), axis=1)
                       for batch in support.prior_pairs])
    target /= target.sum(axis=1, keepdims=True)
    return np.linalg.solve(features.T @ features + 0.12 * np.eye(_BLOCKS), features.T @ target)


def _retrieve(request, coefficients):
    return _top(_request_features(request) @ coefficients, _EDIT_K)


def _weight_candidates(seed, support, *, measure_time):
    base = support.world.base
    coefficients = _fit_retriever(support)
    proposals = []
    methods = {name: [] for name in _WEIGHT_METHODS}
    for index, (pair, task) in enumerate(zip(_EDIT_PAIRS, support.new_tasks, strict=True)):
        raw = _new_gradient(base, task)
        bank = _block_unit_updates(raw, _EDIT_NORM / math.sqrt(_EDIT_K))
        proposals.append(bank.tolist())
        for name in _WEIGHT_METHODS:
            start = perf_counter_ns() if measure_time else 0
            if name == "random_blocks":
                blocks = tuple(sorted(_rng(seed, "random-address", index).choice(_BLOCKS, _EDIT_K, replace=False).tolist()))
            elif name == "activation_topk":
                blocks = _top(np.mean(np.sum(task.x ** 2, axis=2), axis=0), _EDIT_K)
            elif name == "target_grad_topk":
                blocks = _top(np.linalg.norm(_new_gradient(base, task), axis=1), _EDIT_K)
            elif name == "vocab_semantic_retriever":
                blocks = _retrieve(_canonical(pair), coefficients)
            else:
                gain, risk = _block_values(base, task, support.old, bank)
                blocks = pareto_select(gain.tolist(), risk.tolist(), _EDIT_K, risk_weight=_RISK_WEIGHT)
            elapsed = (perf_counter_ns() - start) / 1e6 if measure_time else 0.0
            row = {"blocks": list(blocks), "weights": _write(base, bank, blocks).tolist(), "search_ms": elapsed}
            if name == "pareto_safe_search":
                row["block_target_gains"] = gain.tolist()
                row["block_failure_risks"] = risk.tolist()
            methods[name].append(row)
    return {"retriever_coefficients": coefficients.tolist(), "block_proposals": proposals, "methods": methods}


def _logit_kl(reference, candidate):
    pointwise = (np.logaddexp(0.0, candidate) - np.logaddexp(0.0, reference)
                 - _sigmoid(reference) * (candidate - reference))
    return max(0.0, float(np.mean(pointwise)))


def _task_updates(support):
    base = support.world.base
    identity = np.eye(base.size)
    updates = []
    for task in support.new_tasks:
        x = task.x.reshape(len(task.y), -1)
        residual = task.y - _logits(task.x, base)
        solution = np.linalg.solve(x.T @ x / len(x) + 0.35 * identity, x.T @ residual / len(x))
        updates.append(solution.reshape(base.shape))
    return np.stack(updates)


def _protection_bases(seed, support):
    base, old = support.world.base, support.old
    x = old.x.reshape(len(old.y), -1)
    margin = old.y * _logits(old.x, base)
    sqrt_importance = np.sqrt(old.cost / (0.25 + np.abs(margin)))
    gradients = x * (-old.y * _sigmoid(-margin) * sqrt_importance)[:, None]
    _, _, activation_vt = np.linalg.svd(x, full_matrices=False)
    _, _, failure_vt = np.linalg.svd(gradients, full_matrices=False)
    random_basis, _ = np.linalg.qr(_rng(seed, "random-protection").normal(size=(base.size, _RANK)))
    return {
        "protected_subspace_random": random_basis,
        "protected_subspace_activation": activation_vt[:_RANK].T,
        "protected_subspace_failure": failure_vt[:_RANK].T,
        "block_routed_synthesis": failure_vt[:_RANK].T,
    }


def _compatibility(first, second, old_logits, first_shift, second_shift):
    first_kl = _logit_kl(old_logits, old_logits + first_shift)
    second_kl = _logit_kl(old_logits, old_logits + second_shift)
    combined_kl = _logit_kl(old_logits, old_logits + first_shift + second_shift)
    interaction = combined_kl - first_kl - second_kl
    cosine = _cosine(first, second)
    return {"update_cosine": cosine, "first_probe_kl": first_kl, "second_probe_kl": second_kl,
            "combined_probe_kl": combined_kl, "probe_kl_interaction": interaction,
            "high_conflict": bool(cosine < _CONFLICT_COSINE or interaction > _CONFLICT_KL_INTERACTION)}


def _routing_inputs(base, old, raw):
    proposals = np.stack([_block_unit_updates(delta, _SYNTH_NORM / math.sqrt(_SYNTH_K)) for delta in raw])
    old_logits = _logits(old.x, base)
    changes = np.einsum("nbd,tbd->tnb", old.x, proposals)
    block_checks = {}
    pair_checks = []
    for first, second in combinations(range(len(raw)), 2):
        first_raw = raw[first] * (_SYNTH_NORM / float(np.linalg.norm(raw[first])))
        second_raw = raw[second] * (_SYNTH_NORM / float(np.linalg.norm(raw[second])))
        pair = _compatibility(first_raw, second_raw, old_logits,
                              _logits(old.x, first_raw), _logits(old.x, second_raw))
        pair_checks.append({"task_indices": [first, second], **pair})
        block_checks[first, second] = [
            _compatibility(proposals[first, block], proposals[second, block], old_logits,
                           changes[first, :, block], changes[second, :, block]) for block in range(_BLOCKS)
        ]
    return proposals, block_checks, pair_checks


def _route_prefix(proposals, block_checks, upstream_rows):
    members = defaultdict(list)
    decisions = []
    gains = np.asarray([row["block_target_gains"] for row in upstream_rows])
    risks = np.asarray([row["block_failure_risks"] for row in upstream_rows])
    for task, row in enumerate(upstream_rows):
        upstream_blocks = row["blocks"]
        conflicts = []
        compatible = []
        examined = []
        for block, previous in members.items():
            checks = [block_checks[other, task][block] for other in previous]
            examined.append({"block": block, "pairs": [{"existing_task": other, **check}
                                                        for other, check in zip(previous, checks, strict=True)]})
            if any(check["high_conflict"] for check in checks):
                conflicts.append(block)
                continue
            compatible.append(block)
        block = next((candidate for candidate in upstream_blocks if candidate not in conflicts), None)
        expanded = block is None
        if expanded:
            eligible = [candidate for candidate in range(_BLOCKS) if candidate not in conflicts]
            choice, = pareto_select(gains[task, eligible].tolist(), risks[task, eligible].tolist(), 1,
                                    risk_weight=_RISK_WEIGHT)
            block = eligible[choice]
        decisions.append({"task_index": task, "block": block, "upstream_blocks": list(upstream_blocks),
                          "expansion_reason": "all_upstream_blocks_conflict" if expanded else None,
                          "isolated_from_blocks": conflicts,
                          "compatible_existing_blocks": compatible, "merged_with_tasks": members[block].copy(),
                          "occupied_block_checks": examined})
        members[block].append(task)
    raw = np.zeros_like(proposals[0])
    for block, assigned in members.items():
        raw[block] = np.mean(proposals[assigned, block], axis=0)
    extras = [block for block in range(_BLOCKS) if block not in members]
    extra_gain = gains.mean(axis=0)
    extra_risk = risks.mean(axis=0)
    fill = pareto_select(extra_gain[extras].tolist(), extra_risk[extras].tolist(), _SYNTH_K - len(members),
                         risk_weight=_RISK_WEIGHT)
    fill_assignments = []
    for choice in fill:
        block = extras[choice]
        task, = pareto_select(gains[:, block].tolist(), risks[:, block].tolist(), 1, risk_weight=_RISK_WEIGHT)
        raw[block] = proposals[task, block]
        members[block].append(task)
        fill_assignments.append({"block": block, "task_index": task})
    return raw, tuple(members), decisions, fill_assignments


def _mask_and_rescale(raw, blocks, target_norm):
    masked = np.zeros_like(raw)
    selected = list(blocks)
    norm = float(np.linalg.norm(raw[selected]))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("selected coordinates have no usable update")
    masked[selected] = raw[selected] * (target_norm / norm)
    return masked


def _synthesis_candidates(support, bases, upstream_rows):
    base, old = support.world.base, support.old
    raw = _task_updates(support)
    old_logits = _logits(old.x, base)
    methods = {name: [] for name in _SYNTH_METHODS}
    prefix_trace = []
    for prefix in range(1, len(raw) + 1):
        current = raw[:prefix]
        raw_norms = np.linalg.norm(current, axis=(1, 2))
        clip = float(np.median(raw_norms) * 0.91)
        clip_scales = np.minimum(1.0, clip / raw_norms)
        shared = _top(np.sum(np.linalg.norm(current, axis=2), axis=0), _SYNTH_K)
        naive = current.sum(axis=0)
        averaged = (current * clip_scales[:, None, None]).mean(axis=0)
        proposals, block_checks, pair_checks = _routing_inputs(base, old, current)
        routed, route_blocks, decisions, fill = _route_prefix(proposals, block_checks, upstream_rows[:prefix])
        for name in _SYNTH_METHODS:
            blocks = route_blocks if name == "block_routed_synthesis" else shared
            if name == "norm_clipped_avg":
                merged = averaged
            elif name == "block_routed_synthesis":
                merged = routed
            else:
                merged = naive
            norm_matched = _mask_and_rescale(merged, blocks, _SYNTH_NORM)
            update = (project_protected_update(merged, blocks, bases[name], target_norm=_SYNTH_NORM)
                      if name in bases else norm_matched)
            weights = _write(base, update, blocks)
            methods[name].append({"blocks": list(blocks), "weights": weights.tolist(),
                                  "probe_kl_preflight": _logit_kl(old_logits, old_logits + _logits(old.x, norm_matched)),
                                  "probe_kl_after_write": _logit_kl(old_logits, _logits(old.x, weights))})
        naive_written = np.asarray(methods["naive_sum"][-1]["weights"])
        clipped_written = np.asarray(methods["norm_clipped_avg"][-1]["weights"])
        prefix_trace.append({"tasks": prefix, "routing_decisions": decisions, "routing_budget_fill": fill,
                             "task_clip_norm": clip, "raw_task_delta_norms": raw_norms.tolist(),
                             "task_clip_scales": clip_scales.tolist(), "shared_baseline_blocks": list(shared),
                             "naive_clipped_actual_delta_l2": float(np.linalg.norm(naive_written - clipped_written)),
                             "premerge_pair_checks": pair_checks})
    return {"methods": methods, "prefix_trace": prefix_trace}


def plan_editing(seed: int, *, quick: bool = False) -> dict:
    """Build and seal candidate weights and a vocabulary retriever using only support data."""
    support = _support(seed, quick)
    weight_search = _weight_candidates(seed, support, measure_time=True)
    upstream = weight_search["methods"]["pareto_safe_search"]
    return {"seed": int(seed), "quick": bool(quick), "base_sha256": _base_digest(support.world.base),
            "records": support.records, "exp_weight_search": weight_search,
            "exp_safe_synthesis": _synthesis_candidates(support, _protection_bases(seed, support), upstream)}


def _evaluation(seed, key, quick, world):
    old = _old_batch(world, _rng(seed, "verification:old", key), 192 if quick else 640)
    records = _batch_records(seed, "editing_shared", "eval_old_probe", "old", old)
    targets, paraphrases, requests = [], [], []
    for index, pair in enumerate(_EDIT_PAIRS):
        target = _new_batch(world, pair, _rng(seed, "verification:new", key, index), 96 if quick else 320)
        paraphrase = _new_batch(world, pair, _rng(seed, "verification:shift", key, index),
                                96 if quick else 320, shift=True)
        request = _paraphrase(pair, _rng(seed, "verification:request", key, index))
        records.extend(_batch_records(seed, "editing_shared", "eval_new_target", index, target))
        records.extend(_batch_records(seed, "exp_weight_search", "eval_paraphrase_behavior", index, paraphrase))
        records.append(_record(seed, "exp_weight_search", "eval_paraphrase_request", index, {"request": request}))
        targets.append(target)
        paraphrases.append(paraphrase)
        requests.append(request)
    return old, targets, paraphrases, requests, records


def _record_gate(claimed, expected, verification):
    if not isinstance(claimed, list) or any(not isinstance(row, dict) for row in claimed):
        return _gate(False, error="invalid support record ledger")
    try:
        ids = [row["id"] for row in claimed]
        hashes = [row["content_sha256"] for row in claimed]
        evaluation_ids = {row["id"] for row in verification}
        evaluation_hashes = {row["content_sha256"] for row in verification}
        shared_ids = len(set(ids) & evaluation_ids)
        shared_hashes = len(set(hashes) & evaluation_hashes)
        dup_ids = len(ids) - len(set(ids)) + len(verification) - len(evaluation_ids)
        dup_hashes = len(hashes) - len(set(hashes)) + len(verification) - len(evaluation_hashes)
    except (KeyError, TypeError) as exc:
        return _gate(False, error=f"malformed support record ledger: {exc}")
    ledger_matches = claimed == expected
    return _gate(not (shared_ids or shared_hashes or dup_ids or dup_hashes) and ledger_matches,
                 error="support/evaluation records overlap, are duplicated, or differ from rebuilt support",
                 support_record_count=len(claimed), evaluation_record_count=len(verification),
                 id_overlap=shared_ids, content_overlap=shared_hashes, duplicate_ids=dup_ids,
                 duplicate_contents=dup_hashes, support_ledger_matches=ledger_matches)


def _candidate(row):
    blocks = tuple(row["blocks"])
    weights = np.asarray(row["weights"], dtype=np.float64)
    return blocks, weights


def _assert_replay_matches(actual, expected):
    if isinstance(expected, dict):
        timing = {"search_ms"} if "search_ms" in expected else set()
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError("candidate schema differs from support replay")
        for key in expected.keys() - timing:
            _assert_replay_matches(actual[key], expected[key])
        if timing:
            duration = actual["search_ms"]
            if type(duration) not in (float, int) or not math.isfinite(duration) or duration < 0:
                raise ValueError("invalid search timing")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError("candidate list differs from support replay")
        if expected and isinstance(expected[0], (list, float)):
            actual_array = np.asarray(actual, dtype=np.float64)
            expected_array = np.asarray(expected, dtype=np.float64)
            if actual_array.shape != expected_array.shape or not np.allclose(actual_array, expected_array,
                                                                             atol=1e-13, rtol=1e-11):
                raise ValueError("candidate weights or replayed numerical evidence differ from support")
        else:
            for observed, rebuilt in zip(actual, expected, strict=True):
                _assert_replay_matches(observed, rebuilt)
    elif isinstance(expected, float):
        if type(actual) not in (float, int) or not math.isclose(actual, expected, abs_tol=1e-13, rel_tol=1e-11):
            raise ValueError("candidate numerical evidence differs from support replay")
    elif type(actual) != type(expected) or actual != expected:
        raise ValueError("candidate address or trace differs from support replay")


def _accuracy(batch, weights):
    return float(np.mean((_logits(batch.x, weights) >= 0.0) == (batch.y > 0.0)))


def _note(gates, name, evidence, *, method, case):
    gates[name].append({"method": method, "case": case, **evidence})


def _aggregate_gate(evidence):
    failures = [check for check in evidence if not check["pass"]]
    maxima = {}
    for key in ("actual_write_norm_abs_error", "frozen_coordinates_changed_bytewise", "protected_residual_norm"):
        values = [check[key] for check in evidence if check.get(key) is not None]
        if values:
            maxima[f"maximum_{key}"] = max(values)
    return _gate(bool(evidence) and not failures, error="one or more checks failed or were skipped",
                 checks=len(evidence), failure_count=len(failures), failures=failures, **maxima)


def _routing_chain_gate(weight_state, synthesis_state, rebuilt):
    evidence = []
    expansions = shares = rejected_upstream = 0
    try:
        upstream = weight_state["methods"]["pareto_safe_search"]
        candidates = synthesis_state["methods"]["block_routed_synthesis"]
        for prefix, (claimed, verified, row) in enumerate(zip(synthesis_state["prefix_trace"],
                                                               rebuilt["prefix_trace"], candidates, strict=True), 1):
            for index, (decision, reference, address) in enumerate(zip(claimed["routing_decisions"],
                                                                        verified["routing_decisions"],
                                                                        upstream[:prefix], strict=True)):
                conflicts = reference["isolated_from_blocks"]
                audit = check_routing_priority(address["blocks"], conflicts, decision["block"])
                chain_matches = (decision["task_index"] == index and decision["block"] in row["blocks"]
                                 and decision["upstream_blocks"] == address["blocks"] == reference["upstream_blocks"]
                                 and decision["isolated_from_blocks"] == conflicts
                                 and decision["expansion_reason"] == reference["expansion_reason"]
                                 and decision["block"] == reference["block"]
                                 and decision["merged_with_tasks"] == reference["merged_with_tasks"])
                evidence.append({"prefix": prefix, "task_index": index, **audit,
                                 "chain_matches": chain_matches, "pass": audit["pass"] and chain_matches})
                expansions += reference["expansion_reason"] is not None
                shares += bool(reference["merged_with_tasks"])
                rejected_upstream += len(set(reference["upstream_blocks"]) & set(conflicts))
    except (KeyError, TypeError, ValueError) as exc:
        return _gate(False, error=f"invalid routing chain: {exc}", checks=len(evidence))
    return {**_aggregate_gate(evidence), "primary_expansions": expansions, "shared_primaries": shares,
            "conflicting_upstream_addresses": rejected_upstream}


def _weight_scores(world, old, targets, paraphrases, requests, state, rebuilt, gates):
    methods = {}
    base = world.base
    coefficients = np.asarray(state["retriever_coefficients"], dtype=np.float64)
    if coefficients.shape != (_BLOCKS, _BLOCKS) or not np.isfinite(coefficients).all():
        raise ValueError("invalid sealed retriever coefficients")
    for name in _WEIGHT_METHODS:
        cases = []
        for index, pair in enumerate(_EDIT_PAIRS):
            row = state["methods"][name][index]
            blocks, weights = _candidate(row)
            result = check_edit_budget(base, weights, blocks, k=_EDIT_K, target_norm=_EDIT_NORM)
            _note(gates, "weight_search_budget_and_frozen", result, method=name, case=index)
            if not result["pass"]:
                continue
            paraphrase_blocks, paraphrase_weights = blocks, weights
            paraphrase_search_ms = None
            if name == "vocab_semantic_retriever":
                start = perf_counter_ns()
                paraphrase_blocks = _retrieve(requests[index], coefficients)
                paraphrase_search_ms = (perf_counter_ns() - start) / 1e6
                bank = np.asarray(state["block_proposals"][index], dtype=np.float64)
                if bank.shape != base.shape or not np.isfinite(bank).all():
                    raise ValueError("invalid sealed edit proposal bank")
                paraphrase_weights = _write(base, bank, paraphrase_blocks)
                paraphrase_gate = check_edit_budget(base, paraphrase_weights, paraphrase_blocks, k=_EDIT_K,
                                                    target_norm=_EDIT_NORM)
                _note(gates, "weight_search_budget_and_frozen", paraphrase_gate, method=name,
                      case=f"paraphrase:{index}")
                if not paraphrase_gate["pass"]:
                    continue
            latent_blocks = {int(world.concept_blocks[concept]) for concept in pair}
            elapsed = float(row["search_ms"])
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("invalid sealed search timing")
            case = {"request": _canonical(pair), "paraphrase": requests[index], "selected_blocks": list(blocks),
                          "paraphrase_selected_blocks": list(paraphrase_blocks),
                          "paraphrase_search_ms": paraphrase_search_ms,
                          "latent_signal_block_recall": len(set(blocks) & latent_blocks) / len(latent_blocks),
                          "new_target_acc": _accuracy(targets[index], weights),
                          "old_capability_acc": _accuracy(old, weights),
                          "paraphrase_unseen_acc": _accuracy(paraphrases[index], paraphrase_weights),
                          "search_ms": elapsed,
                          "selected_parameter_count": result["selected_parameter_count"],
                          "actual_written_parameter_count": result["actual_written_parameter_count"],
                          "actual_write_norm": result["actual_write_norm"],
                          "frozen_block_max_abs_diff": result["frozen_block_max_abs_diff"]}
            if name == "pareto_safe_search":
                expected = rebuilt["methods"][name][index]
                case["block_target_gains"] = expected["block_target_gains"]
                case["block_failure_risks"] = expected["block_failure_risks"]
            cases.append(case)
        if len(cases) == len(_EDIT_PAIRS):
            means = {key: float(np.mean([case[key] for case in cases])) for key in (
                "new_target_acc", "old_capability_acc", "paraphrase_unseen_acc", "search_ms", "actual_write_norm",
                "latent_signal_block_recall",
            )}
            methods[name] = {**means, "selected_parameter_count": cases[0]["selected_parameter_count"],
                             "actual_written_parameter_count": cases[0]["actual_written_parameter_count"],
                             "frozen_block_max_abs_diff": max(case["frozen_block_max_abs_diff"] for case in cases),
                             "requests": cases}
    return methods


def _synthesis_scores(world, old, targets, state, rebuilt, bases, gates):
    base = world.base
    reference_logits = _logits(old.x, base)
    baseline_acc = _accuracy(old, base)
    methods = {}
    for name in _SYNTH_METHODS:
        prefixes = []
        collapse_count = 0
        for index in range(len(_EDIT_PAIRS)):
            row = state["methods"][name][index]
            blocks, weights = _candidate(row)
            budget = check_edit_budget(base, weights, blocks, k=_SYNTH_K, target_norm=_SYNTH_NORM)
            _note(gates, "safe_synthesis_budget_and_frozen", budget, method=name, case=index + 1)
            if not budget["pass"]:
                continue
            residual = check_protected_residual(base, weights, bases.get(name, bases["protected_subspace_failure"]))
            if name in bases:
                _note(gates, "safe_synthesis_protected_residual", residual, method=name, case=index + 1)
            old_acc = _accuracy(old, weights)
            old_drop = baseline_acc - old_acc
            divergence = _logit_kl(reference_logits, _logits(old.x, weights))
            collapsed = old_drop >= _COLLAPSE_ACC_DROP or divergence >= _COLLAPSE_KL
            collapse_count += collapsed
            accuracies = [_accuracy(target, weights) for target in targets]
            failure_basis = bases["protected_subspace_failure"]
            failure_residual = float(np.linalg.norm(failure_basis.T @ (weights - base).ravel()))
            expected = rebuilt["methods"][name][index]
            prefixes.append({"tasks": index + 1, "selected_blocks": list(blocks),
                             "all_task_mean_acc": float(np.mean(accuracies)),
                             "merged_task_mean_acc": float(np.mean(accuracies[:index + 1])),
                             "task_acc": accuracies, "old_capability_acc": old_acc, "old_capability_drop": old_drop,
                             "logit_kl": divergence, "collapse_rate": collapse_count / (index + 1),
                             "collapsed": collapsed, "protected_residual_norm": residual["protected_residual_norm"],
                             "failure_subspace_residual_norm": failure_residual,
                             "protection_rank": _RANK if name in bases else 0,
                             "actual_write_norm": budget["actual_write_norm"],
                             "selected_parameter_count": budget["selected_parameter_count"],
                             "actual_written_parameter_count": budget["actual_written_parameter_count"],
                             "frozen_block_max_abs_diff": budget["frozen_block_max_abs_diff"],
                             "support_probe_kl_preflight": expected["probe_kl_preflight"],
                             "support_probe_kl_after_write": expected["probe_kl_after_write"]})
        if len(prefixes) == len(_EDIT_PAIRS):
            methods[name] = {**prefixes[-1], "prefixes": prefixes}
    return methods


def _homonym_requests():
    return ("combine warm light alongside purple fruit", "combine cool light alongside purple fruit")


def _semantics_evidence(support, requests, coefficients):
    expected = {tuple(pair) for pair in _TRAIN_PAIRS}
    equivalent = [bool(np.array_equal(_request_features(raw), _request_features(_canonical(pair))))
                  for raw, pair in zip(requests, _EDIT_PAIRS, strict=True)]
    homonyms = _homonym_requests()
    disambiguated = not np.array_equal(_request_features(homonyms[0]), _request_features(homonyms[1]))
    seen_concepts = {concept for pair in _TRAIN_PAIRS for concept in pair}
    concept_coverage = sum(all(concept in seen_concepts for concept in pair) for pair in _EDIT_PAIRS)
    overlap = len(set(_EDIT_PAIRS) & expected)
    different_text = sum(raw != _canonical(pair) for raw, pair in zip(requests, _EDIT_PAIRS, strict=True))
    return {"retriever_fit_combination_count": len(support.prior_pairs), "unseen_combination_count": len(_EDIT_PAIRS),
            "fit_test_combination_overlap": overlap, "test_combinations_with_seen_concepts": concept_coverage,
            "rewritten_request_count": different_text, "same_meaning_features_count": sum(equivalent),
            "contextual_homonym_probe": {"requests": list(homonyms), "features_differ": disambiguated,
                                         "selected_blocks": [list(_retrieve(raw, coefficients)) for raw in homonyms]}}


def score_editing(seed: int, evaluation_key: str, state: dict, *, quick: bool = False) -> dict:
    """Rebuild the model and task rules, then score a sealed plan on key-derived private examples."""
    if not isinstance(evaluation_key, str) or not evaluation_key:
        raise ValueError("a nonempty evaluation key is required")
    if not isinstance(state, dict):
        raise ValueError("state must be a dictionary returned by plan_editing")
    support = _support(seed, quick)
    world = support.world
    old, targets, paraphrases, requests, records = _evaluation(seed, evaluation_key, quick, world)
    for index, request in enumerate(_homonym_requests()):
        records.append(_record(seed, "exp_weight_search", "eval_homonym_request", index, {"request": request}))
    digest = _base_digest(world.base)
    correct_start = (state.get("base_sha256") == digest and type(state.get("seed")) is int
                     and state["seed"] == int(seed) and state.get("quick") is bool(quick))
    gates = {
        "editing_common_initialization": _gate(correct_start, error="sealed seed, mode, or base hash differs",
                                               expected_base_sha256=digest),
        "editing_support_evaluation_isolation": _record_gate(state.get("records"), support.records, records),
    }
    bases = _protection_bases(seed, support)
    expected_weight = _weight_candidates(seed, support, measure_time=False)
    expected_synthesis = _synthesis_candidates(support, bases, expected_weight["methods"]["pareto_safe_search"])
    for experiment, rebuilt in (("exp_weight_search", expected_weight), ("exp_safe_synthesis", expected_synthesis)):
        try:
            _assert_replay_matches(state.get(experiment), rebuilt)
        except (ValueError, TypeError, OverflowError) as exc:
            gates[f"{experiment}_candidate_replay"] = _gate(False, error=str(exc))
        else:
            gates[f"{experiment}_candidate_replay"] = _gate(True, error="")

    evidence = defaultdict(list)
    weight_state, synth_state = state.get("exp_weight_search"), state.get("exp_safe_synthesis")
    gates["safe_synthesis_upstream_routing"] = _routing_chain_gate(weight_state, synth_state, expected_synthesis)
    semantics = _semantics_evidence(support, requests, np.asarray(expected_weight["retriever_coefficients"]))
    rephrased = (semantics["fit_test_combination_overlap"] == 0
                 and semantics["test_combinations_with_seen_concepts"] == len(_EDIT_PAIRS)
                 and semantics["rewritten_request_count"] == semantics["same_meaning_features_count"] == len(_EDIT_PAIRS)
                 and semantics["contextual_homonym_probe"]["features_differ"])
    gates["weight_search_semantic_holdout"] = _gate(rephrased, error="semantic pair holdout or alias test failed",
                                                  unseen_pairs=semantics["unseen_combination_count"],
                                                  reparsed_requests=semantics["same_meaning_features_count"])
    try:
        weight_methods = _weight_scores(world, old, targets, paraphrases, requests, weight_state, expected_weight,
                                        evidence)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        gates["weight_search_candidate_decoding"] = _gate(False, error=str(exc))
        weight_methods = {}
    try:
        synthesis_methods = _synthesis_scores(world, old, targets, synth_state, expected_synthesis, bases, evidence)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        gates["safe_synthesis_candidate_decoding"] = _gate(False, error=str(exc))
        synthesis_methods = {}
    for name in ("weight_search_budget_and_frozen", "safe_synthesis_budget_and_frozen",
                 "safe_synthesis_protected_residual"):
        gates[name] = _aggregate_gate(evidence[name])

    old_baseline = _accuracy(old, world.base)
    weight_protocol = {
        **semantics,
        "model": "binary linear logit with eight seed-permuted signal blocks",
        "blocks": _BLOCKS, "parameters_per_block": _WIDTH, "selected_blocks": _EDIT_K,
        "target_write_norm": _EDIT_NORM, "base_old_capability_acc": old_baseline,
        "retriever_fit_pairs": [_canonical(pair) for pair in _TRAIN_PAIRS],
        "unseen_edit_pairs": [_canonical(pair) for pair in _EDIT_PAIRS],
        "retriever_fit": "ridge regression from two-concept request features to support gradient share by block",
        "retriever_scope": "handwritten aliases, unseen pair combinations, held-out behavior; new concepts outside scope",
        "paraphrase_routing": "verifier parses each keyed request and reroutes the sealed retriever with its frozen proposals",
        "baseline_paraphrase_routing": "non-language methods retain their canonical support address",
        "candidate_write": "equal-length support gradient step per selected block; proposals are inert until selected",
        "search_timing": "mean request wall time for addressing only; edit and one-time retrieval fit excluded",
        "pareto_risk": "cost/low-margin-weighted increase in old logistic loss and newly incorrect support predictions",
        "pareto_risk_weight": _RISK_WEIGHT,
    }
    synthesis_protocol = {
        "task_count": len(_EDIT_PAIRS), "selected_blocks": _SYNTH_K,
        "total_writable_coordinates": _SYNTH_K * _WIDTH, "target_write_norm": _SYNTH_NORM,
        "protection_rank": _RANK, "protected_residual_tolerance": _RESIDUAL_ATOL,
        "base_old_capability_acc": old_baseline,
        "base_task_acc": [_accuracy(target, world.base) for target in targets],
        "collapse_thresholds": {"old_capability_drop_gte": _COLLAPSE_ACC_DROP, "logit_kl_gte": _COLLAPSE_KL},
        "collapse_rate": "fraction of cumulative prefixes that cross either threshold relative to verifier base",
        "accuracy_scope": "each prefix reports all four common tasks and the merged-task subset",
        "old_logit_kl": "mean KL from reconstructed base Bernoulli predictions to candidate on verifier old probes",
        "protection": "match rank, project in the writable coordinates against full U, then match realized update norm",
        "unprotected_residual_reference": "failure protection basis for naive_sum and norm_clipped_avg",
        "failure_basis": "top right singular vectors of old behavior logistic gradients weighted by cost and inverse margin",
        "conflict_thresholds": {"update_cosine_lt": _CONFLICT_COSINE, "probe_kl_interaction_gt": _CONFLICT_KL_INTERACTION},
        "routing": "consume the first conflict-free block in each sealed upstream Pareto list; if all conflict, rank eligible blocks with the same upstream gains and risks",
        "information_scope": "each prefix uses only its own independent task deltas and upstream addresses plus common old support; verifier measures all four tasks separately",
        "routing_conflict_scope": "high-conflict isolation and low-conflict sharing describe pre-projection primary assignments; the restricted global projection enforces orthogonality across the entire writable mask",
        "task_clip_norm": expected_synthesis["prefix_trace"][-1]["task_clip_norm"],
        "raw_task_delta_norms": expected_synthesis["prefix_trace"][-1]["raw_task_delta_norms"],
        "prefix_trace": expected_synthesis["prefix_trace"],
        "shared_baseline_blocks": expected_synthesis["prefix_trace"][-1]["shared_baseline_blocks"],
        "budget_tradeoff": "clipped task norms weigh directions before common prefix norm; routing may use different block identities at the same coordinate count",
    }
    return {"exp_weight_search": {"methods": weight_methods, "protocol": weight_protocol},
            "exp_safe_synthesis": {"methods": synthesis_methods, "protocol": synthesis_protocol},
            "gates": gates, "records": records}
