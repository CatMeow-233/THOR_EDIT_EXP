"""Sealed V3 comparisons of event commits in semantic editing and block RL."""

from __future__ import annotations

import hmac
import math
from collections import Counter
from dataclasses import asdict

import numpy as np
import torch

from . import block_rl as rl
from . import block_rl_v2 as rl_v2
from . import editing as edit
from . import synthesis_v2 as edit_v2
from .benchmark_gates import canonical_json, check_record_isolation, sha256

METHODS = (
    "direct_write", "hard_rollback", "soft_kl_scale", "epd_full",
    "epd_no_accum", "epd_random_release", "epd_no_reset",
)
_MODULE = "epd_commit"
_BETA = 0.8
_TOPK_DIVISOR = 4
_EDIT_BLOCKS = (0, 1, 2, 3, 4, 5)
_EDIT_RANK = edit._RANK
_EDIT_OLD_SUPPORT_N = 240
_EDIT_TASK_SUPPORT_N = 88
_EDIT_OLD_EVAL_N = 640
_EDIT_TASK_EVAL_N = 320
_RL_TRIALS = 1 + rl_v2._MAX_BACKTRACKS
_RL_PADDING_SCALES = tuple(2.0 ** -n for n in range(1, _RL_TRIALS))
_RTOL = 1e-12


def _flat(value):
    array = np.asarray(value, dtype=np.float64 if isinstance(value, (list, tuple)) else None)
    if array.ndim != 1 or array.dtype != np.float64 or not np.isfinite(array).all():
        raise ValueError("expected a finite float64 vector")
    return array


def _mask(value, *, shape):
    mask = np.asarray(value)
    if mask.shape != shape or mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError("expected a one-dimensional Boolean mask matching theta")
    return mask


def _limits(top_k, max_write_norm):
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if max_write_norm is not None and (not math.isfinite(max_write_norm) or max_write_norm <= 0):
        raise ValueError("max_write_norm must be finite and positive")


def _topk(accumulated, available, k):
    order = np.argsort(-np.abs(accumulated[available]), kind="stable")
    return np.sort(available[order[:k]])


def _norm(vector):
    return float(np.linalg.norm(vector))


def _write(theta, source, selected, *, scale=1.0):
    after = theta.copy()
    delta = source[selected]
    after[selected] += delta if scale == 1.0 else scale * delta
    return after


def _write_scale(vector, max_write_norm):
    if max_write_norm is None:
        return 1.0
    length = _norm(vector)
    if length > max_write_norm:
        return max_write_norm / length
    return 1.0


def _byte_mismatches(first, second):
    return int(np.count_nonzero(first.view(np.uint64) != second.view(np.uint64)))


class EPDController:
    """Release up to K nonzero entries of beta*z+u on each nonzero proposal.

    Theta is a float64 vector and only selected indices are assigned. Exact
    magnitude ties go to the lower index. Missing, masked-out and all-zero
    proposals decay the accumulator without triggering a commit. The formal
    experiments add the full accumulated values. An optional cap for other uses
    scales the released vector and still clears the full selected residual.
    """

    def __init__(self, editable_mask, *, top_k, beta=0.8, release="topk", reset=True,
                 random_seed=0, max_write_norm=None):
        _limits(top_k, max_write_norm)
        if not 0 <= beta <= 1 or release not in ("topk", "random"):
            raise ValueError("expected 0 <= beta <= 1 and release='topk' or 'random'")
        self.editable_mask = _mask(editable_mask, shape=np.shape(editable_mask)).copy()
        self.editable_mask.flags.writeable = False
        self.z = np.zeros(self.editable_mask.shape, dtype=np.float64)
        self.top_k = top_k
        self.beta = beta
        self.release = release
        self.reset = reset
        self.max_write_norm = max_write_norm
        self._rng = np.random.default_rng(random_seed) if release == "random" else None

    def step(self, theta, candidate):
        theta = _flat(theta)
        if theta.shape != self.z.shape:
            raise ValueError("theta shape differs from controller mask")
        accumulated = self.beta * self.z
        new_candidate = False
        if candidate is not None:
            candidate = _flat(candidate)
            if candidate.shape != theta.shape:
                raise ValueError("candidate shape differs from theta")
            signal = self.editable_mask & (candidate != 0)
            new_candidate = bool(np.any(signal))
            accumulated[signal] += candidate[signal]
        if not np.isfinite(accumulated).all():
            raise ValueError("nonfinite accumulation")
        available = np.flatnonzero(self.editable_mask & (accumulated != 0))
        count = min(self.top_k, len(available)) if new_candidate else 0
        if self._rng is not None and count:
            selected = np.sort(self._rng.choice(available, size=count, replace=False))
        else:
            selected = _topk(accumulated, available, count)
        scale = _write_scale(accumulated[selected], self.max_write_norm)
        after = _write(theta, accumulated, selected, scale=scale)
        if not np.isfinite(after).all():
            raise ValueError("nonfinite commit")
        self.z = accumulated.copy()
        if self.reset:
            self.z[selected] = 0.0
        return after, {"accumulated": accumulated, "released": selected.tolist(),
                       "write_scale": scale, "new_candidate": new_candidate}


def _write_checks(before, after, source, indices, editable_mask, scale, max_write_norm):
    selected = np.zeros(before.shape, dtype=bool)
    selected[indices] = True
    locked = ~editable_mask
    checked = ~selected
    expected = before[indices] + source[indices] if scale == 1.0 else before[indices] + scale * source[indices]
    selected_error = _byte_mismatches(after[indices], expected)
    changed_unselected = _byte_mismatches(before[checked], after[checked])
    changed_locked = _byte_mismatches(before[locked], after[locked])
    max_diff = _norm(after - before)
    return {
        "actual_write": {"pass": selected_error == 0, "wrong_selected_entries": selected_error},
        "unselected_bytes": {"pass": changed_unselected == 0, "changed_entries": changed_unselected,
                             "bytes_checked": int(checked.sum()) * before.itemsize},
        "locked_bytes": {"pass": changed_locked == 0, "changed_entries": changed_locked,
                         "bytes_checked": int(locked.sum()) * before.itemsize},
        "write_budget": {"pass": max_write_norm is None or max_diff <= max_write_norm + _RTOL,
                         "effective_write_norm": max_diff, "max_write_norm": max_write_norm},
    }


def epd_step_gate(before, after, accumulated, residual, released, editable_mask, *, top_k,
                  max_write_norm=None, new_candidate=True, release="topk", reset=True) -> dict:
    """Audit a controller step by exact float64 bytes, including positive zero."""
    try:
        before, after, accumulated, residual = map(_flat, (before, after, accumulated, residual))
        editable_mask = _mask(editable_mask, shape=before.shape)
        _limits(top_k, max_write_norm)
        raw_indices = list(released)
        valid_indices = (all(isinstance(i, (int, np.integer)) and not isinstance(i, bool)
                             and 0 <= i < len(before) for i in raw_indices)
                         and raw_indices == sorted(set(raw_indices)))
        if (not valid_indices or release not in ("topk", "random")
                or any(vector.shape != before.shape for vector in (after, accumulated, residual))):
            raise ValueError("invalid indices, policy or vector shapes")
    except (TypeError, ValueError, OverflowError):
        return {"pass": False, "valid_input": 0}
    indices = np.asarray(raw_indices, dtype=np.intp)
    available = np.flatnonzero(editable_mask & (accumulated != 0))
    count = min(top_k, len(available)) if new_candidate else 0
    expected = _topk(accumulated, available, count) if release == "topk" else None
    scale = _write_scale(accumulated[indices], max_write_norm)
    checks = _write_checks(before, after, accumulated, indices, editable_mask, scale, max_write_norm)
    checks["release_mask"] = {
        "pass": (len(indices) == count and bool(np.isin(indices, available).all())
                 and (expected is None or np.array_equal(expected, indices))),
        "expected_count": count, "released_count": len(indices),
        "available_count": len(available), "locked_release_count": int((~editable_mask[indices]).sum()),
    }
    expected_z = accumulated.copy()
    if reset:
        expected_z[indices] = 0.0
    residual_errors = _byte_mismatches(residual, expected_z)
    locked_z = int(np.count_nonzero(accumulated[~editable_mask]) + np.count_nonzero(residual[~editable_mask]))
    selected_nonzero_bytes = int(np.count_nonzero(residual[indices].view(np.uint64)))
    checks["residual"] = {"pass": residual_errors == locked_z == 0,
                          "incorrect_z_entries": residual_errors, "nonzero_locked_entries": locked_z}
    checks["selected_exact_zero"] = {
        "pass": not reset or selected_nonzero_bytes == 0,
        "required": bool(reset), "nonzero_selected_byte_patterns": selected_nonzero_bytes,
    }
    return {"pass": all(check["pass"] for check in checks.values()), "valid_input": 1, **checks}


def epd_negative_controls() -> dict:
    """Exercise the step checker, including an accumulated release above unit norm."""
    mask = np.array([True, True, True, False])
    theta = np.array([0.0, -0.0, 0.0, -0.0])
    signal = np.array([-2.0, 2.0, 1.0, 99.0])
    full = EPDController(mask, top_k=1, max_write_norm=1.0)
    no_reset = EPDController(mask, top_k=1, reset=False, max_write_norm=1.0)

    def gate(before, after, event, residual):
        return epd_step_gate(before, after, event["accumulated"], residual, event["released"],
                             mask, top_k=1, max_write_norm=1.0, new_candidate=event["new_candidate"])

    after, event = full.step(theta, signal)
    good = gate(theta, after, event, full.z)
    corrupt_after = after.copy()
    corrupt_after[-1] = 0.0  # The scalar is equal and its bytes differ.
    frozen = gate(theta, corrupt_after, event, full.z)
    no_reset_after, no_reset_event = no_reset.step(theta, signal)
    skipped = gate(theta, no_reset_after, no_reset_event, no_reset.z)
    prior = full.z.copy()
    idle_after, idle_event = full.step(after, None)
    idle = gate(after, idle_after, idle_event, full.z)
    decays = _byte_mismatches(full.z, full.beta * prior) == 0
    zero_after, zero_event = full.step(after, np.zeros_like(theta))
    zero = gate(after, zero_after, zero_event, full.z)

    uncapped = _controller(0, "edit", "epd_full", mask)
    before_release, _ = uncapped.step(theta, np.array([0.8, 0.6, 0.0, 0.0]))
    after_release, release = uncapped.step(before_release, np.array([0.0, 1.0, 0.0, 0.0]))
    released = release["released"]
    released_norm = _norm(release["accumulated"][released])
    full_write = epd_step_gate(before_release, after_release, release["accumulated"], uncapped.z, released,
                               mask, top_k=1)
    clipped_after = before_release.copy()
    clipped_after[1] += 1.0
    clipped_write = epd_step_gate(before_release, clipped_after, release["accumulated"], uncapped.z, released,
                                  mask, top_k=1)
    uncapped_check = {
        "pass": (released == [1] and released_norm > 1.0 and release["write_scale"] == 1.0
                 and full_write["pass"] and not clipped_write["pass"] and not clipped_write["actual_write"]["pass"]),
        "released_accumulated_norm": released_norm, "full_write": full_write, "clipped_write": clipped_write,
    }
    return {
        "pass": (good["pass"] and not frozen["pass"] and not frozen["locked_bytes"]["pass"]
                 and not skipped["pass"] and not skipped["selected_exact_zero"]["pass"]
                 and event["released"] == [0] and event["write_scale"] == 0.5 and idle["pass"]
                 and zero["pass"] and decays and not idle_event["released"] and not zero_event["released"]
                 and uncapped_check["pass"]),
        "positive": good, "missing_reset": skipped, "mutated_frozen_coordinate": frozen,
        "idle": idle, "zero_signal": zero, "idle_residual_decay_exact": bool(decays),
        "tied_release": event["released"], "capped_write_scale": event["write_scale"],
        "uncapped_accumulation": uncapped_check,
    }


def _controller(seed, scope, method, mask):
    if method not in METHODS[3:]:
        return None
    return EPDController(mask, top_k=max(1, int(mask.sum()) // _TOPK_DIVISOR),
                         beta=0.0 if method == "epd_no_accum" else _BETA,
                         release="random" if method == "epd_random_release" else "topk",
                         reset=method != "epd_no_reset",
                         random_seed=rl._seed(seed, f"epd:{scope}:release"))


def _commit(theta, candidate, method, controller, mask, *, scale, baseline_cap):
    candidate_indices = np.flatnonzero(mask & (candidate != 0))
    if controller is None:
        indices = candidate_indices if scale > 0 else candidate_indices[:0]
        after = _write(theta, candidate, indices, scale=scale)
        checks = _write_checks(theta, after, candidate, indices, mask, scale, baseline_cap)
        residual_norm = residual_drift = accumulated_norm = 0.0
        selected_z_residue = 0
    else:
        previous = controller.z
        after, event = controller.step(theta, candidate)
        scale = event["write_scale"] if event["released"] else 0.0
        indices = np.asarray(event["released"], dtype=np.intp)
        checks = epd_step_gate(theta, after, event["accumulated"], controller.z, indices, mask,
                               top_k=controller.top_k,
                               new_candidate=event["new_candidate"], release=controller.release,
                               reset=controller.reset)
        checks = {key: item for key, item in checks.items() if isinstance(item, dict)}
        expected = controller.beta * previous
        signal = mask & (candidate != 0)
        expected[signal] += candidate[signal]
        recurrence_errors = _byte_mismatches(event["accumulated"], expected)
        checks["recurrence"] = {"pass": recurrence_errors == 0, "incorrect_z_entries": recurrence_errors}
        residual_norm = _norm(controller.z)
        residual_drift = _norm(controller.z - previous)
        accumulated_norm = _norm(event["accumulated"])
        selected_z_residue = checks["selected_exact_zero"]["nonzero_selected_byte_patterns"]
    if not len(candidate_indices):
        status = "zero_candidate"
    elif not len(indices):
        status = "kl_rejected" if method in ("hard_rollback", "soft_kl_scale") else "no_release"
    elif scale < 1.0:
        status = "scaled"
    else:
        status = "applied"
    row = {
        "status": status, "released_coordinates": indices.tolist(),
        "effective_write_entries": _byte_mismatches(theta, after), "write_scale": scale if len(indices) else 0.0,
        "candidate_nonzero_coordinates": len(candidate_indices), "candidate_norm": _norm(candidate),
        "effective_write_norm": checks["write_budget"]["effective_write_norm"],
        "accumulated_norm": accumulated_norm, "residual_norm": residual_norm, "residual_drift": residual_drift,
        "selected_z_nonzero_byte_patterns": selected_z_residue,
        "checks": {key: value["pass"] for key, value in checks.items()},
    }
    return after, row


def _controller_cost(controller):
    if controller is None:
        return {"controller_residual_bytes": 0, "controller_mask_bytes": 0, "rng_state_json_bytes": 0}
    rng = controller._rng
    return {"controller_residual_bytes": controller.z.nbytes, "controller_mask_bytes": controller.editable_mask.nbytes,
            "rng_state_json_bytes": len(canonical_json(rng.bit_generator.state)) if rng is not None else 0}


def _edit_records(seed, role, task, batch):
    records = edit._batch_records(seed, _MODULE, role, task, batch)
    return [{**row, "group": f"edit:{task}"} for row in records]


def _edit_support(seed, world):
    old = edit._old_batch(world, edit._rng(seed, "support:old"), _EDIT_OLD_SUPPORT_N)
    tasks = tuple(edit._new_batch(world, pair, edit._rng(seed, "support:adaptation", index), _EDIT_TASK_SUPPORT_N)
                  for index, pair in enumerate(edit._EDIT_PAIRS))
    records = _edit_records(seed, "train_edit_old_support", "old", old)
    for index, task in enumerate(tasks):
        records.extend(_edit_records(seed, "train_edit_target_support", index, task))
    return old, tasks, records


def _edit_eval(seed, key, world):
    def rng(role, index):
        message = f"epd_commit:edit:{seed}:{role}:{index}".encode()
        digest = hmac.digest(key.encode(), message, "sha256")
        return np.random.default_rng(int.from_bytes(digest[:16], "big"))

    old = edit._old_batch(world, rng("old", 0), _EDIT_OLD_EVAL_N)
    records = _edit_records(seed, "eval_edit_old_capability", "old", old)
    targets, shifts = [], []
    for index, pair in enumerate(edit._EDIT_PAIRS):
        target = edit._new_batch(world, pair, rng("target", index), _EDIT_TASK_EVAL_N)
        shift = edit._new_batch(world, pair, rng("ood", index), _EDIT_TASK_EVAL_N, shift=True)
        targets.append(target)
        shifts.append(shift)
        records.extend(_edit_records(seed, "eval_edit_targets", index, target))
        records.extend(_edit_records(seed, "eval_edit_ood", index, shift))
    return old, targets, shifts, records


def _edit_mask(world):
    mask = np.zeros(world.base.shape, dtype=bool)
    mask[list(_EDIT_BLOCKS), :_EDIT_RANK] = True
    return mask.ravel()


def _edit_weights(world, theta):
    rows = list(_EDIT_BLOCKS)
    coefficients = theta.reshape(world.base.shape)[rows, :_EDIT_RANK]
    weights = world.base.copy()
    weights[rows] += np.einsum("bdk,bk->bd", world.basis[rows, :, :_EDIT_RANK], coefficients)
    return weights


def _edit_policy(world, old, tasks, seed, method):
    theta = np.zeros(world.base.size, dtype=np.float64)
    mask = _edit_mask(world)
    proposal_norm = edit._EDIT_NORM
    controller = _controller(seed, "edit", method, mask)
    reference = edit._logits(old.x, world.base)
    old_acc = edit_v2._accuracy(reference, old.y)
    trace, prefixes = [], []
    for index, task in enumerate(tasks):
        gradient = edit._new_gradient(_edit_weights(world, theta), task)
        candidate = np.einsum("bdk,bd->bk", world.basis, gradient).ravel()
        candidate[~mask] = 0.0
        length = _norm(candidate)
        if length:
            candidate *= proposal_norm / length
        all_indices = np.flatnonzero(mask & (candidate != 0))

        shadow = []
        for scale in edit_v2._GATE_SCALES:
            trial_theta = _write(theta, candidate, all_indices, scale=scale) if scale else theta
            logits = edit._logits(old.x, _edit_weights(world, trial_theta))
            drop = old_acc - edit_v2._accuracy(logits, old.y)
            kl = edit._logit_kl(reference, logits)
            safe = (drop < edit_v2._GATE_DROP_LIMIT and kl < edit_v2._GATE_KL_LIMIT
                    and edit_v2.check_thresholds(drop, kl)["pass"])
            shadow.append({"scale": scale, "old_drop": drop, "kl": kl, "safe": bool(safe)})

        scale = 1.0
        if method == "hard_rollback":
            scale = float(shadow[0]["safe"])
        elif method == "soft_kl_scale":
            scale = next((row["scale"] for row in shadow if row["safe"]), 0.0)
        theta, row = _commit(theta, candidate, method, controller, mask, scale=scale, baseline_cap=proposal_norm)
        weights = _edit_weights(world, theta)
        delta = weights - world.base
        basis = world.basis[:, :, :_EDIT_RANK]
        projected = np.einsum("bdk,bk->bd", basis, np.einsum("bdk,bd->bk", basis, delta))
        span_residual = _norm(delta - projected)
        logits = edit._logits(old.x, weights)
        committed_kl = edit._logit_kl(reference, logits)
        committed_drop = old_acc - edit_v2._accuracy(logits, old.y)
        row["checks"].update({
            "frozen_physical_blocks": edit.check_frozen_blocks(world.base, weights, _EDIT_BLOCKS)["pass"],
            "fixed_rank_subspace": span_residual <= _RTOL,
            "kl_decision": (method not in ("hard_rollback", "soft_kl_scale")
                            or row["write_scale"] == 0.0
                            or (committed_drop < edit_v2._GATE_DROP_LIMIT and committed_kl < edit_v2._GATE_KL_LIMIT)),
        })
        trace.append({**row, "round": index + 1, "concept_pair": list(edit._EDIT_PAIRS[index]),
                      "candidate_calls": 1, "gradient_evaluations": 1,
                      "old_probe_calls": len(shadow) + 1, "old_probe_examples": (len(shadow) + 1) * len(old.y),
                      "old_probe_kl": committed_kl, "old_probe_accuracy_drop": committed_drop,
                      "fixed_subspace_residual": span_residual, "shadow": shadow})
        prefixes.append(theta.tolist())
    return {"prefixes": prefixes, "trace": trace, "controller_cost": _controller_cost(controller)}


def _rl_records(data):
    records = []
    for sample in rl._records(data):
        records.append({**sample, "id": sample["id"].replace(":block_rl:", f":{_MODULE}:rl:", 1), "group": "rl"})
    return records


def _rl_vector(blocks):
    return np.concatenate([block.numpy().ravel() for block in blocks])


def _rl_blocks(vector):
    offset = 0
    blocks = []
    for shape in rl.BLOCK_SHAPES:
        count = math.prod(shape)
        blocks.append(torch.from_numpy(vector[offset:offset + count].reshape(shape)))
        offset += count
    return tuple(blocks)


def _rl_mask(selected):
    return np.repeat(np.isin(np.arange(len(rl.BLOCK_SHAPES)), selected),
                     [math.prod(shape) for shape in rl.BLOCK_SHAPES])


@torch.no_grad()
def _rl_shadow_padding(blocks, candidate, selected, old_obs, reference, budget, count):
    if count == 0:
        return []
    scales = torch.tensor(_RL_PADDING_SCALES[:count], dtype=torch.float64).reshape(-1, 1, 1)
    batched = [block.expand(count, -1, -1) for block in blocks]
    for index in selected:
        batched[index] = batched[index] + scales * (candidate[index] - blocks[index])
    logits = torch.vmap(lambda *weights: rl._logits(weights, old_obs))(*batched)
    old_log_prob = logits.log_softmax(-1)
    kl = (reference.exp() * (reference - old_log_prob)).sum(-1).mean(-1).clamp_min(0)
    budget.old_probe_calls += count
    budget.old_probe_examples += count * len(old_obs)
    return kl.tolist()


def _rl_policy(seed, method, base, data, old, reference, selected, search_budget):
    mask = _rl_mask(selected)
    controller = _controller(seed, "rl", method, mask)
    rng = torch.Generator().manual_seed(rl._seed(seed, "train-actions"))
    budget = rl._Budget(**search_budget)
    blocks = base
    theta = _rl_vector(base)
    styles = rl._training_styles(seed, len(data["train"]), True)
    trace = []
    old_kl = 0.0
    for sample, style in zip(data["train"], styles, strict=True):
        rollout = rl._rollout(blocks, sample.problem, style, rng, budget)
        advantages = rl._advantages(rollout.rewards)
        nonzero = int(torch.count_nonzero(advantages).item())
        # Three real autograd epochs for all methods, including zero-advantage batches.
        proposal, clipped = rl._policy_update(blocks, selected, rollout, advantages, clipped=True)
        upstream_delta = _rl_vector(proposal) - theta
        full_vector = _write(theta, upstream_delta, np.flatnonzero(mask & (upstream_delta != 0)))
        full = _rl_blocks(full_vector)
        candidate = full_vector - theta

        scale, comparisons = 1.0, 1
        if method == "soft_kl_scale":
            accepted, _, scale, proposal_kl, accepted_kl, comparisons = rl_v2._accept_step(
                blocks, full, selected, old_kl, old, reference, budget)
        else:
            proposal_kl = rl_v2._measure_old_kl(full, old, reference, budget)
            if method == "hard_rollback":
                scale = float(proposal_kl <= rl._OLD_KL_LIMIT)
        padding = _rl_shadow_padding(blocks, full, selected, old, reference, budget, _RL_TRIALS - comparisons)
        theta, row = _commit(theta, candidate, method, controller, mask, scale=scale, baseline_cap=None)
        blocks = _rl_blocks(theta)
        old_kl = rl_v2._measure_old_kl(blocks, old, reference, budget)
        row["checks"].update({
            "finite_old_probes": (math.isfinite(old_kl) and proposal_kl is not None and math.isfinite(proposal_kl)
                                  and all(math.isfinite(value) for value in padding)),
            "kl_decision": method not in ("hard_rollback", "soft_kl_scale") or old_kl <= rl._OLD_KL_LIMIT,
            "v2_realized_scale": (method != "soft_kl_scale"
                                  or (_byte_mismatches(_rl_vector(accepted), theta) == 0 and old_kl == accepted_kl)),
        })
        trace.append({**row, "id": sample.id.replace(":block_rl:", f":{_MODULE}:rl:", 1), "style": style,
                      "candidate_calls": 1, "gradient_evaluations": rl._EPOCHS,
                      "nonzero_advantages": nonzero, "clipped_action_ratios": clipped,
                      "mean_reward": rollout.rewards.mean().item(), "candidate_old_kl": proposal_kl,
                      "old_probe_kl": old_kl, "unbatched_kl_trials": comparisons,
                      "batched_shadow_trials": len(padding), "shadow_max_kl": max(padding, default=None)})
    return {
        "blocks": [block.tolist() for block in blocks], "trace": trace, "budget": asdict(budget),
        "frozen_block_audit": rl.frozen_block_gate(base, blocks, selected),
        "controller_cost": _controller_cost(controller),
    }


def _public_support(seed):
    world = edit._world(seed)
    old, tasks, edit_records = _edit_support(seed, world)
    base = rl._base(seed)
    rl_data = rl._support(seed, rl._config(quick=False))
    return world, old, tasks, base, rl_data, [*edit_records, *_rl_records(rl_data)]


def _plan(seed, world, edit_old, tasks, base, rl_data, records):
    budget = rl._Budget()
    old = rl._old_contexts(rl_data["old_probe"])
    search, reference = rl._search(seed, base, rl_data["search"], old, budget)
    selected = tuple(search["selected_blocks"])
    search_budget = asdict(budget)
    candidates = {}
    for method in METHODS:
        candidates[method] = {
            "edit": _edit_policy(world, edit_old, tasks, seed, method),
            "rl": _rl_policy(seed, method, base, rl_data, old[0], reference, selected, search_budget),
        }
    return {
        "schema_version": 1, "seed": seed, "records": records, "candidates": candidates,
        "edit_base_sha256": edit._base_digest(world.base), "edit_basis_sha256": edit._base_digest(world.basis),
        "rl_base_sha256": rl_v2._base_digest(base), "rl_search": search, "rl_search_budget": search_budget,
    }


def plan_seed(seed: int) -> dict:
    """Train the seven controllers and return a JSON snapshot using public support only."""
    return _plan(seed, *_public_support(seed))


def _digest(snapshot):
    try:
        return sha256(canonical_json(snapshot))
    except (TypeError, ValueError, OverflowError):
        return None


def _snapshot_gate(state, trusted):
    header = {key: value for key, value in state.items() if key != "candidates"}
    expected_header = {key: value for key, value in trusted.items() if key != "candidates"}
    header_match = _digest(header) == _digest(expected_header)
    claimed = state.get("candidates")
    claimed = claimed if isinstance(claimed, dict) else {}
    method_set_matches = set(claimed) == set(METHODS)
    evidence = {}
    for method, reference in trusted["candidates"].items():
        actual_digest = _digest(claimed.get(method))
        expected_digest = _digest(reference)
        evidence[method] = {"pass": actual_digest == expected_digest, "expected_sha256": expected_digest,
                            "observed_sha256": actual_digest}
    return {"pass": header_match and method_set_matches and all(row["pass"] for row in evidence.values()),
            "public_header_matches": header_match, "method_set_matches": method_set_matches, "methods": evidence}


def _trace_summary(policy, mask):
    trace = policy["trace"]
    count = len(trace)
    editable = int(mask.sum())
    coordinates = sum(len(row["released_coordinates"]) for row in trace)
    events = sum(bool(row["released_coordinates"]) for row in trace)
    status = dict(Counter(row["status"] for row in trace))
    return {
        "nominal_candidate_calls": sum(row["candidate_calls"] for row in trace),
        "gradient_evaluations": sum(row["gradient_evaluations"] for row in trace),
        "commit_events": events, "effective_commit_events": sum(row["effective_write_entries"] > 0 for row in trace),
        "released_coordinate_entries": coordinates,
        "effective_write_entries": sum(row["effective_write_entries"] for row in trace),
        "locked_coordinates": np.flatnonzero(~mask).tolist(), "editable_coordinate_count": editable,
        "release_ratio": coordinates / (count * editable),
        "release_ratio_per_commit": coordinates / (events * editable) if events else 0.0,
        "remaining_accumulated_norm": trace[-1]["residual_norm"],
        "max_remaining_accumulated_norm": max(row["residual_norm"] for row in trace),
        "total_residual_drift": sum(row["residual_drift"] for row in trace),
        "selected_z_nonzero_byte_patterns": sum(row["selected_z_nonzero_byte_patterns"] for row in trace),
        "sum_effective_write_norm": sum(row["effective_write_norm"] for row in trace),
        "max_effective_write_norm": max(row["effective_write_norm"] for row in trace),
        "min_nonzero_write_scale": min((row["write_scale"] for row in trace if row["write_scale"]), default=None),
        "max_committed_support_old_kl": max(row["old_probe_kl"] for row in trace),
        "step_status_counts": status,
        "overhead": {**policy["controller_cost"], "audit_trace_json_bytes": len(canonical_json(trace)),
                     "locked_parameter_bytes_checked_across_steps": int((~mask).sum()) * np.dtype(np.float64).itemsize * count,
                     "step_gate_assertions": sum(len(row["checks"]) for row in trace)},
    }


def _accuracy_loss(batch, weights):
    logits = edit._logits(batch.x, weights)
    return {"acc": edit_v2._accuracy(logits, batch.y),
            "loss": float(np.logaddexp(0.0, -batch.y * logits).mean())}


def _score_edit(world, old, targets, shifts, policy):
    base_old = edit._logits(old.x, world.base)
    base_acc = edit_v2._accuracy(base_old, old.y)
    rounds = []
    for index, (theta, row) in enumerate(zip(policy["prefixes"], policy["trace"], strict=True)):
        weights = _edit_weights(world, np.asarray(theta))
        target_metrics = [_accuracy_loss(batch, weights) for batch in targets[:index + 1]]
        shifted_metrics = [_accuracy_loss(batch, weights) for batch in shifts[:index + 1]]
        measured = edit._logits(old.x, weights)
        old_acc = edit_v2._accuracy(measured, old.y)
        rounds.append({
            **row, "new_target_acc": target_metrics[-1]["acc"], "new_target_loss": target_metrics[-1]["loss"],
            "old_capability_acc": old_acc, "old_capability_drop": base_acc - old_acc,
            "old_capability_kl": edit._logit_kl(base_old, measured),
            "old_capability_loss": float(np.logaddexp(0.0, -old.y * measured).mean()),
            "history_retention_acc": (sum(row["acc"] for row in target_metrics[:-1]) / index if index else None),
            "seen_task_acc": [row["acc"] for row in target_metrics],
            "ood_loss": sum(row["loss"] for row in shifted_metrics) / len(shifted_metrics),
            "new_target_ood_loss": shifted_metrics[-1]["loss"], "new_target_ood_acc": shifted_metrics[-1]["acc"],
        })
    trace = policy["trace"]
    return {
        **_trace_summary(policy, _edit_mask(world)), "rounds": rounds,
        "mean_new_target_acc": sum(row["new_target_acc"] for row in rounds) / len(rounds),
        **{f"final_{key}": rounds[-1][key] for key in (
            "old_capability_acc", "old_capability_drop", "old_capability_kl", "history_retention_acc", "ood_loss")},
        "budget": {"old_probe_calls": 1 + sum(row["old_probe_calls"] for row in trace),
                   "old_probe_examples": _EDIT_OLD_SUPPORT_N + sum(row["old_probe_examples"] for row in trace),
                   "target_gradient_examples": len(trace) * _EDIT_TASK_SUPPORT_N},
    }


def _score_rl(policy, evaluation, base_metrics, selected, search_budget):
    blocks = tuple(rl._decode_block(block) for block in policy["blocks"])
    metrics = rl._evaluate(blocks, evaluation)
    trace = policy["trace"]
    return {
        **metrics, **_trace_summary(policy, _rl_mask(selected)), "per_update": trace,
        "accuracy_delta_from_base": {key: metrics[key] - base_metrics[key] for key in rl._EVAL_METRIC.values()},
        "budget": policy["budget"], "search_budget": search_budget, "search_gradient_evaluations": 1,
        "policy_gradient_forward_action_positions": len(trace) * rl._EPOCHS * rl._ROLLOUTS * rl._STEPS,
        "old_probe_backend_calls": (search_budget["old_probe_calls"]
                                    + sum(row["unbatched_kl_trials"] + bool(row["batched_shadow_trials"]) + 1
                                          for row in trace)),
        "zero_advantage_steps": sum(row["nonzero_advantages"] == 0 for row in trace),
        "mean_training_reward": sum(row["mean_reward"] for row in trace) / len(trace),
        "frozen_block_audit": policy["frozen_block_audit"],
    }


def _step_gate(candidates, scope):
    methods = {}
    for method, candidate in candidates.items():
        trace = candidate[scope]["trace"]
        checks = Counter(key for row in trace for key, passed in row["checks"].items() if not passed)
        frozen = scope != "rl" or candidate[scope]["frozen_block_audit"]["pass"]
        methods[method] = {"pass": not checks and frozen, "steps": len(trace), "failures": dict(checks),
                           "frozen_endpoint_pass": frozen,
                           "released_entries": sum(len(row["released_coordinates"]) for row in trace)}
    return {"pass": all(item["pass"] for item in methods.values()), "methods": methods}


def _budget_gate(candidates, search_budget):
    cfg = rl._config(quick=False)
    expected_search, expected_rl = rl._expected_budget(cfg)
    per_update_old_calls = _RL_TRIALS + 1
    expected_rl["old_probe_calls"] = expected_search["old_probe_calls"] + cfg.updates * per_update_old_calls
    expected_rl["old_probe_examples"] = expected_rl["old_probe_calls"] * cfg.old_probes * rl._STEPS
    expected_edit = {"old_probe_calls": len(edit_v2._GATE_SCALES) + 1,
                     "old_probe_examples": (len(edit_v2._GATE_SCALES) + 1) * _EDIT_OLD_SUPPORT_N,
                     "candidate_calls": 1, "gradient_evaluations": 1}
    methods = {}
    for method, candidate in candidates.items():
        rl_trace, edit_trace = candidate["rl"]["trace"], candidate["edit"]["trace"]
        rl_mismatches = sum(not (row["candidate_calls"] == 1 and row["gradient_evaluations"] == rl._EPOCHS
                                and row["unbatched_kl_trials"] + row["batched_shadow_trials"] == _RL_TRIALS
                                and (row["nonzero_advantages"] > 0 or row["candidate_nonzero_coordinates"] == 0))
                            for row in rl_trace)
        edit_mismatches = sum(row["candidate_norm"] > edit._EDIT_NORM + _RTOL
                              or any(row[key] != number for key, number in expected_edit.items()) for row in edit_trace)
        rl_budget = candidate["rl"]["budget"]
        methods[method] = {
            "pass": (len(rl_trace) == cfg.updates and len(edit_trace) == len(edit._EDIT_PAIRS)
                     and not (rl_mismatches or edit_mismatches) and rl_budget == expected_rl),
            "rl_budget": rl_budget, "rl_invalid_update_count": rl_mismatches, "edit_invalid_round_count": edit_mismatches,
            "rl_actual_gradient_evaluations": sum(row["gradient_evaluations"] for row in rl_trace),
            "edit_actual_gradient_evaluations": sum(row["gradient_evaluations"] for row in edit_trace),
        }
    return {"pass": search_budget == expected_search and all(row["pass"] for row in methods.values()),
            "expected_rl_per_method": expected_rl, "expected_search": expected_search,
            "shared_search_physical": search_budget, "expected_edit_per_round": expected_edit,
            "edit_candidate_norm_limit": edit._EDIT_NORM, "methods": methods}


def _ablation_gate(candidates):
    evidence = {}
    for scope in ("edit", "rl"):
        full = candidates["epd_full"][scope]["trace"]
        evidence[scope] = {}
        for method in METHODS[4:]:
            ablated = candidates[method][scope]["trace"]
            releases_changed = sum(a["released_coordinates"] != b["released_coordinates"]
                                   for a, b in zip(full, ablated, strict=True))
            residual_changed = sum(a["residual_norm"] != b["residual_norm"]
                                   for a, b in zip(full, ablated, strict=True))
            write_norm_changed = sum(a["effective_write_norm"] != b["effective_write_norm"]
                                     for a, b in zip(full, ablated, strict=True))
            nonzero_selected_z = sum(row["selected_z_nonzero_byte_patterns"] for row in ablated)
            effective_difference = releases_changed > 0 or write_norm_changed > 0
            exercised = (nonzero_selected_z > 0 if method == "epd_no_reset" else
                         releases_changed > 0 if method == "epd_random_release" else residual_changed > 0)
            evidence[scope][method] = {"pass": exercised and effective_difference, "changed_release_steps": releases_changed,
                                       "changed_residual_steps": residual_changed, "changed_write_norm_steps": write_norm_changed,
                                       "nonzero_selected_z_entries": nonzero_selected_z}
    return {"pass": all(item["pass"] for rows in evidence.values() for item in rows.values()), **evidence}


def _protocol(world, selected, search, base_metrics, eval_data):
    return {
        "controller": {
            "beta": _BETA, "beta_no_accum": 0.0, "top_k_rule": "max(1, floor(editable_dimensions / 4))",
            "top_k_by_scope": {"edit": int(_edit_mask(world).sum()) // _TOPK_DIVISOR,
                               "rl": int(_rl_mask(selected).sum()) // _TOPK_DIVISOR},
            "trigger": "every nonzero candidate on editable coordinates, up to K nonzero accumulated entries",
            "idle_residual": "z := beta * z, no commit for None, all-zero or only locked signal",
            "tie_break": "lower flattened index first", "random_release": "uniform without replacement on the same support",
            "random_seed_domain": "V1 deterministic seed stream epd:{edit|rl}:release",
            "write_rule": "theta' = theta + mask * accumulated, with the full selected values",
            "reset": "released z is set to positive float64 zero except in epd_no_reset",
            "release_ratio_denominator": "editable coordinates times nominal candidate calls",
            "candidate_computation": "all methods evaluate the full upstream candidate every nominal step",
            "cost_scope": "array payload and serialized audit sizes, no sparse compute speedup inference",
        },
        "edit": {
            "source": "V1 semantic world, old and adaptation support, four ordered edit pairs and shifted feature generator",
            "editable_blocks": list(_EDIT_BLOCKS), "basis_columns": list(range(_EDIT_RANK)),
            "basis": "fixed V1 synthetic world basis; theta is the flattened block coefficient vector",
            "target_direction": "V1 logistic ascent gradient at the retained prefix, projected and L2 normalized",
            "proposal_norm": edit._EDIT_NORM, "baseline_write_norm_cap": edit._EDIT_NORM, "epd_write_norm_cap": None,
            "soft_scale_grid": list(edit_v2._GATE_SCALES),
            "support_old_drop_guard_lt": edit_v2._GATE_DROP_LIMIT, "support_old_kl_guard_lt": edit_v2._GATE_KL_LIMIT,
            "guard_baseline": "unedited world; both rollback and soft use the same V2 synthesis preflight thresholds",
            "ood_loss": "mean logistic loss on V1 shifted draws of each task in the seen prefix",
            "rounds": len(edit._EDIT_PAIRS), "task_pairs": [list(pair) for pair in edit._EDIT_PAIRS],
        },
        "rl": {
            "source": "formal V1 block RL: same base, support, shared search, environment, verifier and anti-overfit curriculum",
            "selected_blocks": list(selected), "selected_block_names": [rl.BLOCK_NAMES[i] for i in selected],
            "common_search": search, "evaluation_counts": {role: len(data) for role, data in eval_data.items()},
            "base_metrics": base_metrics, "old_kl_limit_lte": rl._OLD_KL_LIMIT, "kl_trial_slots_per_update": _RL_TRIALS,
            "old_commit_audit_queries_per_update": 1,
            "shadow_queries": "V2 actual nonlinear backtracking for soft; all remaining slots filled by fixed batch shadow probes",
            "fixed_shadow_padding_scales": list(_RL_PADDING_SCALES),
            "gradient_budget": "V1 clipped policy gradient, three actual epochs per update including zero advantage, no V2 KL gradient penalty",
            "policy_context": "controller transplant on matched upstream; historical whole-policy strategies use different training rules",
            "rollout_seed": "shared initial V1 training RNG per method, with on-policy trajectory divergence",
        },
    }


def score_seed(seed: int, evaluation_key: str, state: dict) -> dict:
    """Rebuild public support, validate the snapshot, then score keyed samples."""
    if not isinstance(evaluation_key, str) or not evaluation_key:
        raise ValueError("a nonempty evaluation key is required")
    if not isinstance(state, dict):
        raise ValueError("expected a JSON snapshot returned by plan_seed")
    support = _public_support(seed)
    world, _, _, base, rl_data, _ = support
    trusted = _plan(seed, *support)
    seal = _snapshot_gate(state, trusted)
    candidates = trusted["candidates"]

    old, targets, shifts, records = _edit_eval(seed, evaluation_key, world)
    rl_eval = rl._evaluation(seed, evaluation_key, rl._config(quick=False), rl_data)
    records.extend(_rl_records(rl_eval))
    isolation = check_record_isolation([
        ("support", _MODULE, seed, state.get("records")), ("evaluation", _MODULE, seed, records),
    ])
    base_metrics = rl._evaluate(base, rl_eval)
    search = trusted["rl_search"]
    selected = tuple(search["selected_blocks"])
    search_budget = trusted["rl_search_budget"]
    methods = {}
    for method in METHODS:
        if seal["public_header_matches"] and seal["method_set_matches"] and seal["methods"][method]["pass"] and isolation["pass"]:
            methods[method] = {
                "edit": _score_edit(world, old, targets, shifts, candidates[method]["edit"]),
                "rl": _score_rl(candidates[method]["rl"], rl_eval, base_metrics, selected, search_budget),
            }
        else:
            methods[method] = {"snapshot_valid": False}
    return {
        "gates": {
            "epd_snapshot_replay": seal, "epd_record_isolation": isolation, "epd_negative_controls": epd_negative_controls(),
            "epd_edit_step_invariants": _step_gate(candidates, "edit"), "epd_rl_step_invariants": _step_gate(candidates, "rl"),
            "epd_equal_query_and_gradient_budget": _budget_gate(candidates, search_budget),
            "epd_ablation_exercised": _ablation_gate(candidates),
            "epd_rl_counterfactual_oracle": rl._counterfactual_gate(rl_eval["counterfactual_eval"]),
        },
        "records": records,
        "exp_epd_commit": {"methods": methods, "protocol": _protocol(world, selected, search, base_metrics, rl_eval)},
    }
