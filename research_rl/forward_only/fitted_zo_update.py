"""Paired forward-only optimization of the shared synthetic causal LM on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import marshal
import math
import statistics
import sys
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from functools import partial
from numbers import Integral

import torch

from research_rl.optim_lab.lm_tasks import (
    BatchRecord,
    BatchStream,
    LMConfig,
    _batch_order_hash,
    _cross_entropy,
    _sample_hashes,
    check_isolation,
    check_shared_inputs,
    fingerprint_tensors,
    make_batches,
    make_model,
)

from .guards import AuditViolation, ForwardBudget, ForwardEvent, ZeroBackpropGuard, check_disjoint, check_frozen, fingerprint_tree


_BARE = "mezo_spsa"
_CLIP = "spsa_scalar_moment_clip"
_VAR = "zo_variance_adaptive"
_FITTED = "fitted_zo_controller"
_BP = "backprop_adamw_ref"
_ZO_METHODS = (_BARE, _CLIP, _VAR, _FITTED)
_EPS = 0.001
_SPIKE_FACTOR = 128.0
_FIT_SEEDS = (19201, 19202)
_DEV_SEEDS = (19301, 19302)
_QUAL_SEEDS = (19401, 19402)
_SMALL = LMConfig(dim=64, layers=2, seq_len=8)
_LARGE = LMConfig(dim=128, layers=4, seq_len=8)
_BATCH_SIZE = 2
_EVAL_BATCH_SIZE = 4
_EVAL_STEPS = 6
_OVER_UPDATE_RATIO = 0.25
_MIN_STRESS_DEGRADATION = 0.02


@dataclass(frozen=True, slots=True)
class _Recipe:
    lr: float
    decay: float = 0.9
    clip: float = 2.5
    momentum: float = 0.65
    variance_power: float = 0.25
    floor: float = 1.0


# Separate registrations. The controller formulation and all variants in this
# screen precede the outer fit. The subsequent dev search only selects its LR.
_FIT_RECIPES = (
    _Recipe(0.00040, 0.90, 2.0, 0.65, 0.25, 1.0),
    _Recipe(0.00055, 0.96, 3.0, 0.75, 0.0, 1.0),
    _Recipe(0.00055, 0.92, 2.5, 0.50, 0.5, 1.0),
    _Recipe(0.00080, 0.96, 2.0, 0.85, 0.25, 1.5),
)
_DEV_RECIPES = {
    _BARE: tuple(_Recipe(lr) for lr in (0.00008, 0.00018, 0.00040, 0.00080)),
    _CLIP: tuple(_Recipe(lr, decay, clip) for lr, decay, clip in (
        (0.00018, 0.90, 2.0), (0.00040, 0.95, 2.5), (0.00080, 0.95, 3.0), (0.00140, 0.95, 2.0),
    )),
    _VAR: tuple(_Recipe(lr, decay, floor=floor) for lr, decay, floor in (
        (0.00030, 0.9, 1.0), (0.00070, 0.90, 1.0), (0.00140, 0.95, 1.0), (0.00240, 0.97, 1.5),
    )),
    _BP: tuple(_Recipe(lr) for lr in (0.00030, 0.001, 0.003, 0.010)),
}
_FITTED_DEV_LR_MULTIPLIERS = (0.50, 0.80, 1.25, 2.00)
_METHOD_CALLS = {"target": 2, "rule": 1}
_ACTIVE_ZO_BUDGET = ContextVar("active_zo_budget", default=None)


class _ZOBudget(ForwardBudget):
    @contextmanager
    def observe_rules(self):
        with self:
            token = _ACTIVE_ZO_BUDGET.set(self)
            try:
                yield
            finally:
                _ACTIVE_ZO_BUDGET.reset(token)

    @contextmanager
    def rule_entry(self, method):
        # Use the same sequence, phase and validation as the shared model observer.
        self._require_active()
        sequence = self._next_sequence()
        phase, step = self._phase
        start = time.perf_counter()
        ok = False
        try:
            yield
            ok = True
        finally:
            self._events.append(ForwardEvent(sequence, "rule", f"rule.entry:{method}", phase, step,
                                             time.perf_counter() - start, ok))


def _observe_rule(method):
    budget = _ACTIVE_ZO_BUDGET.get()
    return nullcontext() if budget is None else budget.rule_entry(method)


@dataclass(slots=True)
class _State:
    mean: float = 0.0
    second: float = 0.0
    momentum: torch.Tensor | None = None


def _bare(recipe, state, weights, direction, projection):
    with _observe_rule(_BARE):
        gain = -recipe.lr * projection
        weights.add_(direction, alpha=gain)
    return direction, gain


def _clip(recipe, state, weights, direction, projection):
    with _observe_rule(_CLIP):
        scale = math.sqrt(max(recipe.floor**2, state.second - state.mean**2))
        lo = state.mean - recipe.clip * scale
        hi = state.mean + recipe.clip * scale
        scalar = min(max(projection, lo), hi)
        state.mean = recipe.decay * state.mean + (1.0 - recipe.decay) * scalar
        state.second = recipe.decay * state.second + (1.0 - recipe.decay) * scalar**2
        gain = -recipe.lr * scalar
        weights.add_(direction, alpha=gain)
    return direction, gain


def _variance(recipe, state, weights, direction, projection):
    with _observe_rule(_VAR):
        state.second = recipe.decay * state.second + (1.0 - recipe.decay) * projection**2
        gain = -recipe.lr * projection / math.sqrt(max(recipe.floor**2, state.second))
        weights.add_(direction, alpha=gain)
    return direction, gain


def _fitted(recipe, state, weights, direction, projection):
    with _observe_rule(_FITTED):
        scale = max(recipe.floor**2, state.second)
        limit = recipe.clip * math.sqrt(scale)
        scalar = min(max(projection, -limit), limit)
        state.second = recipe.decay * state.second + (1.0 - recipe.decay) * scalar**2
        if state.momentum is None:
            state.momentum = torch.zeros_like(direction)
        gain = -(1.0 - recipe.momentum) * scalar / scale**recipe.variance_power
        state.momentum.mul_(recipe.momentum).add_(direction, alpha=gain)
        weights.add_(state.momentum, alpha=recipe.lr)
    return state.momentum, recipe.lr


_RULES = {_BARE: _bare, _CLIP: _clip, _VAR: _variance, _FITTED: _fitted}


def _seed(task_id: str, purpose: str) -> int:
    digest = hashlib.sha256(f"fitted-zo/lm/v1/{task_id}/{purpose}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63)


def _raw_view(tensor):
    return memoryview(tensor.detach().numpy()).cast("B")


def _raw_hash(view) -> str:
    return hashlib.sha256(view).hexdigest()


def _order(hashes) -> str:
    return fingerprint_tensors(tuple(hashes))


def _stream(config, seed, task_id, name, permutation, *, steps, batch_size):
    batch_stream = make_batches(config, seed, f"{task_id}/{name}", "old" if name == "old" else "new",
                                steps=steps, batch_size=batch_size)
    batches = tuple((permutation[x], permutation[y]) for x, y in batch_stream)
    records = tuple(BatchRecord(record_id, content_hash) for record_id, content_hash in
                    zip(batch_stream.record_ids, _sample_hashes(batches), strict=True))
    return BatchStream(batches, records, seed, batch_stream.shard, batch_stream.kind, _batch_order_hash(batches))


@dataclass(frozen=True, slots=True)
class _Task:
    task_id: str
    seed: int
    config: LMConfig
    permutation_hash: str
    train: BatchStream
    old: BatchStream
    new: BatchStream

    @property
    def model_seed(self):
        return _seed(self.task_id, "weights")

    @property
    def direction_seed(self):
        return _seed(self.task_id, "direction")

    @property
    def manifest(self):
        return {
            "task_id": self.task_id, "seed": self.seed, "model_seed": self.model_seed,
            "direction_seed": self.direction_seed, "config": asdict(self.config),
            "grammar_permutation_hash": self.permutation_hash,
            "streams": {name: getattr(self, name).summary for name in ("train", "old", "new")},
        }

    @property
    def input_hash(self):
        return fingerprint_tree({"manifest": self.manifest, "live_batch_order": {
            name: _batch_order_hash(getattr(self, name)) for name in ("train", "old", "new")
        }})


def _make_task(phase, seed, config, steps):
    task_id = f"{phase}/{seed}/{config.layers}x{config.dim}"
    rng = torch.Generator(device="cpu").manual_seed(_seed(task_id, "grammar"))
    permutation = torch.randperm(config.vocab_size, generator=rng)
    gen = partial(_stream, config, seed, task_id, permutation=permutation)
    return _Task(task_id, seed, config, fingerprint_tree(permutation),
                 gen("train", steps=steps, batch_size=_BATCH_SIZE),
                 gen("old", steps=_EVAL_STEPS, batch_size=_EVAL_BATCH_SIZE),
                 gen("new", steps=_EVAL_STEPS, batch_size=_EVAL_BATCH_SIZE))


def _schedule(steps, stressed):
    return {"steps": list(range(3, steps + 1, 7)) if stressed else [],
            "factor": _SPIKE_FACTOR if stressed else None}


def _flat_model(task):
    model = make_model(task.config, task.model_seed).eval()
    params = tuple(model.parameters())
    with torch.no_grad():
        flat = torch.nn.utils.parameters_to_vector(params).detach()
        torch.nn.utils.vector_to_parameters(flat, params)
    return model, flat


def _storage_bytes(tensors):
    sizes = {}
    for tensor in tensors:
        if tensor is not None:
            storage = tensor.untyped_storage()
            sizes[storage.data_ptr()] = storage.nbytes()
    return sum(sizes.values())


def _shared_flat_storage(model, flat):
    offset = 0
    address = flat.data_ptr()
    for param in model.parameters():
        if (not param.is_contiguous() or param.dtype != torch.float32
                or param.data_ptr() != address + offset * flat.element_size()):
            raise AuditViolation("flat parameter buffer differs from live model storage")
        offset += param.numel()
    if offset != flat.numel():
        raise AuditViolation("flat parameter count differs from live model")


@dataclass(slots=True)
class _TokenEmbeddingAudit:
    phase: str
    calls: int = 0
    matched_model_calls: int = 0
    _entry_count: int | None = None

    def _model_start(self, _module, _inputs):
        if self._entry_count is not None:
            raise AuditViolation(f"{self.phase}: nested or unfinished TinyCausalLM call")
        self._entry_count = self.calls

    def _embedding_start(self, _module, _inputs):
        self.calls += 1

    def _model_end(self, _module, _inputs, _output):
        calls = self.calls - self._entry_count
        self._entry_count = None
        if calls != 1:
            raise AuditViolation(f"{self.phase}: TinyCausalLM call executed token_embedding {calls} times, expected 1")
        self.matched_model_calls += 1

    @contextmanager
    def observe(self, model):
        # A prebound TinyCausalLM.forward still invokes this actual submodule.
        hooks = (model.register_forward_pre_hook(self._model_start),
                 model.token_embedding.register_forward_pre_hook(self._embedding_start),
                 model.register_forward_hook(self._model_end))
        try:
            yield
        finally:
            for hook in hooks:
                hook.remove()

    def check(self, expected):
        if self.calls != expected or self.matched_model_calls != expected or self._entry_count is not None:
            raise AuditViolation(f"{self.phase}: observed {self.calls} token_embedding calls and "
                                 f"{self.matched_model_calls} matched TinyCausalLM calls, expected {expected} of each")

    def report(self, expected):
        self.check(expected)
        return {"phase": self.phase, "source": "token_embedding.forward_pre_hook", "expected": expected,
                "observed": self.calls, "matched_model_calls": self.matched_model_calls}


def _scores(model, task):
    results = {}
    with torch.no_grad():
        for split in ("old", "new"):
            forwards = 0

            def observe(_module, inputs):
                nonlocal forwards
                if inputs[0] is not current_x:
                    raise AuditViolation("evaluation model did not receive live batch tokens")
                forwards += 1

            hook = model.register_forward_pre_hook(observe)
            hashes = []
            nlls = []
            tokens = 0
            try:
                for current_x, y in getattr(task, split):
                    hashes.append(fingerprint_tensors((current_x, y)))
                    nlls.append(_cross_entropy(model, current_x, y, reduction="sum").item())
                    tokens += y.numel()
            finally:
                hook.remove()
            order = _order(hashes)
            if order != getattr(task, split).batch_order_hash or forwards != len(hashes):
                raise AuditViolation("evaluation batch order or forward count differs")
            nll = sum(nlls) / tokens
            ppl = None
            if math.isfinite(nll):
                try:
                    ppl = math.exp(nll)
                except OverflowError:
                    pass
            results[split] = {"nll": nll if math.isfinite(nll) else None,
                              "ppl": ppl,
                              "forwards": forwards, "tokens": tokens, "batch_order_hash": order}
    return results


def _guarded_scores(model, task, checkpoint):
    expected = len(task.old) + len(task.new)
    budget = _ZOBudget({"heldout": expected}, require_claims=True)
    budget.observe(model, kind="heldout")
    guard = ZeroBackpropGuard(model)
    embeddings = _TokenEmbeddingAudit(checkpoint)
    with guard, embeddings.observe(model), budget.observe_rules(), budget.phase(checkpoint):
        scores = _scores(model, task)
        budget.record("heldout", expected)
    return scores, {"forward_budget": budget.report(), "gradient_guard": guard.report(),
                    "token_embedding_audit": embeddings.report(expected)}


def _trial_header(task, model, stressed):
    return {"initial_state_hash": fingerprint_tensors(model.state_dict()),
            "batch_order_hash": task.train.batch_order_hash,
            "eval_batch_order_hash": fingerprint_tree((task.old.batch_order_hash, task.new.batch_order_hash)),
            "spike_schedule": _schedule(len(task.train), stressed)}


def _has_valid_scores(result):
    return all(row["nll"] is not None and row["ppl"] is not None for row in result.values())


def _final_eval_status(final):
    if any(row["nll"] is None for row in final.values()):
        return "nonfinite_final_nll"
    if any(row["ppl"] is None for row in final.values()):
        return "ppl_overflow"
    return "ok"


def _state_storage(state):
    return {"tensor_bytes": _storage_bytes((state.momentum,)),
            "python_state_bytes_excluding_tensor": sys.getsizeof(state) + sys.getsizeof(state.mean)
            + (sys.getsizeof(state.second) if state.second is not state.mean else 0)}


def _run_zo_trial(method, recipe, task, stressed, *, hash_points):
    wall_start = time.perf_counter()
    model, weights = _flat_model(task)
    _shared_flat_storage(model, weights)
    header = _trial_header(task, model, stressed)
    eval_start = time.perf_counter()
    initial, initial_audit = _guarded_scores(model, task, "initial")
    eval_seconds = time.perf_counter() - eval_start
    state = _State()
    before_storage = _state_storage(state)
    peak_storage = before_storage.copy()
    center = torch.empty_like(weights)
    direction = torch.empty_like(weights)
    common_workspace = _storage_bytes((center, direction))
    weight_bytes = _storage_bytes((weights,))
    rng = torch.Generator(device="cpu").manual_seed(task.direction_seed)
    weight_view, center_view, direction_view = map(_raw_view, (weights, center, direction))
    weight_bits, center_bits = (tensor.view(torch.uint8) for tensor in (weights, center))
    initial_flat_hash = _raw_hash(weight_view)

    budget = _ZOBudget()
    budget.observe(model, kind="target")
    embeddings = _TokenEmbeddingAudit("probe")
    apply_rule = _RULES[method]
    guard = ZeroBackpropGuard(model, weights, center, direction)
    spikes = set(header["spike_schedule"]["steps"])
    consumed = []
    applied_spikes = []
    events = []
    step_counts = []
    order_log = []
    query_order = hashlib.sha256()
    direction_hashes = []
    unscaled_projections = []
    spike_projections = []
    training_seconds = audit_seconds = rule_seconds = 0.0
    completed = 0
    status = "ok" if _has_valid_scores(initial) else "invalid_initial_eval"
    pending_sign = None
    pending_x = None
    active_step = 0

    def observe_point(_module, inputs):
        nonlocal audit_seconds
        start = time.perf_counter()
        if inputs[0] is not pending_x or pending_sign is None:
            raise AuditViolation("objective forward used an undeclared point or token batch")
        order_log.append(pending_sign)
        if hash_points:
            query_order.update(bytes.fromhex(_raw_hash(weight_view)))
        audit_seconds += time.perf_counter() - start

    hook = model.register_forward_pre_hook(observe_point)
    try:
        with guard, embeddings.observe(model), budget.observe_rules():
            for active_step, (x, y) in enumerate(task.train, start=1):
                if status != "ok":
                    break
                step_start = time.perf_counter()
                audit_before = audit_seconds
                embeddings_before = embeddings.calls
                audit_start = time.perf_counter()
                consumed.append(fingerprint_tensors((x, y)))
                audit_seconds += time.perf_counter() - audit_start

                center.copy_(weights)
                direction.normal_(generator=rng)
                phase_before = len(order_log)
                pending_x = x
                center_norm = torch.linalg.vector_norm(center).item()
                if hash_points:
                    audit_start = time.perf_counter()
                    direction_hash = _raw_hash(direction_view)
                    direction_hashes.append(direction_hash)
                    query_order.update(active_step.to_bytes(4, "big"))
                    query_order.update(bytes.fromhex(consumed[-1]))
                    query_order.update(bytes.fromhex(_raw_hash(center_view)))
                    query_order.update(bytes.fromhex(direction_hash))
                    audit_seconds += time.perf_counter() - audit_start
                try:
                    with budget.phase("probe", step=active_step - 1):
                        pending_sign = "+"
                        weights.copy_(center).add_(direction, alpha=_EPS)
                        positive = _cross_entropy(model, x, y).item()
                        pending_sign = "-"
                        weights.copy_(center).add_(direction, alpha=-_EPS)
                        negative = _cross_entropy(model, x, y).item()
                    budget.record("target", 2)
                finally:
                    weights.copy_(center)
                    pending_x = pending_sign = None
                audit_start = time.perf_counter()
                if not torch.equal(center_bits, weight_bits) or order_log[phase_before:] != ["+", "-"]:
                    raise AuditViolation("two-point order or exact bytewise center restoration failed")
                audit_seconds += time.perf_counter() - audit_start

                measurement = (positive - negative) / (2.0 * _EPS)
                spike = active_step in spikes
                observed = measurement * _SPIKE_FACTOR if spike else measurement
                if spike:
                    applied_spikes.append(active_step)
                effective_norm = None
                if not math.isfinite(observed):
                    status = "nonfinite_two_point_loss"
                else:
                    unscaled_projections.append(abs(measurement))
                    if spike:
                        spike_projections.append(abs(observed))
                    rule_start = time.perf_counter()
                    with budget.phase("step", step=active_step - 1):
                        update_vector, gain = apply_rule(recipe, state, weights, direction, observed)
                    budget.record("rule")
                    rule_seconds += time.perf_counter() - rule_start
                    step_counts.append(3)
                    completed += 1
                    update_norm = abs(gain) * torch.linalg.vector_norm(update_vector).item()
                    weight_norm = torch.linalg.vector_norm(weights).item()
                    if math.isfinite(update_norm) and math.isfinite(weight_norm):
                        effective_norm = update_norm / max(center_norm, 1e-12)
                    if effective_norm is None or not math.isfinite(effective_norm):
                        effective_norm = None
                        status = "nonfinite_parameter_or_update"
                if status == "nonfinite_two_point_loss":
                    step_counts.append(2)
                audit_start = time.perf_counter()
                embeddings.check(2 * active_step)
                step_embedding_calls = embeddings.calls - embeddings_before
                new_storage = _state_storage(state)
                for key, value in new_storage.items():
                    peak_storage[key] = max(peak_storage[key], value)
                if hash_points:
                    query_order.update(bytes.fromhex(_raw_hash(weight_view)))
                audit_seconds += time.perf_counter() - audit_start
                step_elapsed = time.perf_counter() - step_start
                training_seconds += step_elapsed - (audit_seconds - audit_before)
                events.append({"step": active_step, "status": status, "spike": spike,
                               "relative_update_l2": effective_norm, "token_embedding_calls": step_embedding_calls,
                               "elapsed_ms": step_elapsed * 1000})
            if events:
                budget.check_formal(k=1, steps=len(events), common_queries=0, total_budget=2 * len(events),
                                    step_forwards=0, expected_other={"rule": completed})
    finally:
        hook.remove()

    # An intentionally retained divergent trial can have two queries and no rule
    # at its last attempted step. Audit the executed operations in either case.
    attempted = len(events)
    actual_sequence = [(event.step, event.kind, event.source) for event in budget.events]
    expected_sequence = [(index, "rule", f"rule.entry:{method}") if slot == 2 else (index, "target", "model.forward")
                         for index, count in enumerate(step_counts) for slot in range(count)]
    if actual_sequence != expected_sequence:
        raise AuditViolation("observed operation order differs from two objective forwards then one real update rule")
    if status == "ok" and (completed != len(task.train) or any(count != 3 for count in step_counts)):
        raise AuditViolation("formal update did not finish its fixed two-plus-one budget")
    _shared_flat_storage(model, weights)
    if any(param.grad is not None for param in model.parameters()):
        raise AuditViolation("pure forward model carries a gradient")
    expected_order = _batch_order_hash(task.train[:attempted])
    consumed_hash = _order(consumed)
    if consumed_hash != expected_order:
        raise AuditViolation("actually consumed target batches differ from the planned prefix")
    eval_start = time.perf_counter()
    final, final_audit = _guarded_scores(model, task, "final")
    eval_seconds += time.perf_counter() - eval_start
    if status == "ok":
        status = _final_eval_status(final)
    final_state_hash = fingerprint_tensors(model.state_dict())
    return {
        **header, "status": status, "failed_step": None if status == "ok" else attempted,
        "steps_planned": len(task.train), "steps_completed": completed, "steps_attempted": attempted,
        "applied_spike_steps": applied_spikes, "consumed_batch_order_hash": consumed_hash,
        "initial_state_sha256": header["initial_state_hash"], "final_state_sha256": final_state_hash,
        "initial_flat_sha256": initial_flat_hash, "final_flat_sha256": _raw_hash(weight_view),
        "query_trace_sha256": query_order.hexdigest() if hash_points else None,
        "query_trace_layout": ["step_u32", "batch", "center", "direction", "weights_plus", "weights_minus", "post_update"],
        "direction_content_hashes": direction_hashes if hash_points else None,
        "plus_minus_pairs": len(order_log) // 2, "exact_restorations": attempted,
        "perturbation_epsilon": _EPS, "perturbation_seed": task.direction_seed,
        "training_tokens": sum(y.numel() for _, y in task.train[:attempted]),
        "forward_budget": budget.report(), "forward_calls_per_step": step_counts,
        "forward_main_calls": budget.counts.get("target", 0), "rule_calls": budget.counts.get("rule", 0),
        "training_token_embedding_audit": embeddings.report(2 * attempted),
        "backward_calls": 0, "gradient_guard": guard.report(),
        "heldout_eval_audit": {"initial": initial_audit, "final": final_audit},
        "initial": initial, "final": final, "events": events,
        "projection": {"raw_abs_median": statistics.median(unscaled_projections) if unscaled_projections else None,
                       "spiked_abs_max": max(spike_projections) if spike_projections else None},
        "timing_ms": {"train": training_seconds * 1000, "rule": rule_seconds * 1000,
                      "in_loop_audit": audit_seconds * 1000, "heldout_eval_with_audit": eval_seconds * 1000,
                      "step_with_audit_median": _median_step_ms(events),
                      "wall": (time.perf_counter() - wall_start) * 1000},
        "memory_bytes": {"shared_model_weights": weight_bytes, "common_persistent_scratch": common_workspace,
                         "optimizer_before": before_storage, "optimizer_after": _state_storage(state),
                         "optimizer_peak": peak_storage,
                         "tracked_live_tensor_peak": weight_bytes + common_workspace + peak_storage["tensor_bytes"],
                         "scope": "unique live tensor storage of flat parameters, center, direction and rule state; excludes model forward activations and allocator overhead"},
    }


def _run_reference(recipe, task, stressed):
    wall_start = time.perf_counter()
    model, weights = _flat_model(task)
    params = tuple(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=recipe.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=True)
    header = _trial_header(task, model, stressed)
    eval_start = time.perf_counter()
    initial, initial_audit = _guarded_scores(model, task, "initial")
    eval_seconds = time.perf_counter() - eval_start
    consumed = []
    events = []
    applied_spikes = []
    spikes = set(header["spike_schedule"]["steps"])
    completed = forward_calls = backward_calls = peak_grad_bytes = 0
    training_seconds = audit_seconds = backward_seconds = optimizer_seconds = 0.0
    status = "ok" if _has_valid_scores(initial) else "invalid_initial_eval"
    current_x = None

    def count_forward(_module, inputs):
        nonlocal forward_calls
        if inputs[0] is not current_x:
            raise AuditViolation("reference forward used an undeclared token batch")
        forward_calls += 1

    def count_backward(grad):
        nonlocal backward_calls
        backward_calls += 1
        return grad

    hook = model.register_forward_pre_hook(count_forward)
    try:
        # BP uses an independent one-forward / one-backward budget. A fixed norm
        # clip after any loss scaling is part of the preregistered AdamW reference.
        with torch.enable_grad():
            for step, (current_x, y) in enumerate(task.train, start=1):
                if status != "ok":
                    break
                step_start = audit_start = time.perf_counter()
                consumed.append(fingerprint_tensors((current_x, y)))
                audit_seconds += time.perf_counter() - audit_start
                train_start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                loss = _cross_entropy(model, current_x, y)
                value = loss.detach().item()
                spike = step in spikes
                did_backward = False
                if not math.isfinite(value):
                    status = "nonfinite_train_loss"
                else:
                    if spike:
                        loss = loss * _SPIKE_FACTOR
                        applied_spikes.append(step)
                    loss.register_hook(count_backward)
                    backward_start = time.perf_counter()
                    loss.backward()
                    backward_seconds += time.perf_counter() - backward_start
                    did_backward = True
                    update_start = time.perf_counter()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True).item()
                    if math.isfinite(gradient_norm):
                        optimizer.step()
                        completed += 1
                        if not math.isfinite(torch.linalg.vector_norm(weights).item()):
                            status = "nonfinite_parameter"
                    else:
                        status = "nonfinite_gradient"
                    optimizer_seconds += time.perf_counter() - update_start
                training_seconds += time.perf_counter() - train_start
                audit_start = time.perf_counter()
                peak_grad_bytes = max(peak_grad_bytes, _storage_bytes(param.grad for param in params))
                step_end = time.perf_counter()
                audit_seconds += step_end - audit_start
                events.append({"step": step, "status": status, "spike": spike, "backward": did_backward,
                               "elapsed_ms": (step_end - step_start) * 1000})
    finally:
        hook.remove()
    attempted = len(events)
    if (forward_calls != attempted or backward_calls != sum(event["backward"] for event in events)
            or (status == "ok" and backward_calls != len(task.train))):
        raise AuditViolation("observed AdamW reference operations differ from its declared budget")
    end_state_bytes = _storage_bytes(value for slot in optimizer.state.values()
                                     for value in slot.values() if isinstance(value, torch.Tensor))
    optimizer.zero_grad(set_to_none=True)
    expected_order = _batch_order_hash(task.train[:attempted])
    consumed_hash = _order(consumed)
    if consumed_hash != expected_order:
        raise AuditViolation("reference batch order differs from the planned prefix")
    eval_start = time.perf_counter()
    final, final_audit = _guarded_scores(model, task, "final")
    eval_seconds += time.perf_counter() - eval_start
    if status == "ok":
        status = _final_eval_status(final)
    _shared_flat_storage(model, weights)
    return {
        **header, "status": status, "failed_step": None if status == "ok" else attempted,
        "steps_planned": len(task.train), "steps_completed": completed, "steps_attempted": attempted,
        "applied_spike_steps": applied_spikes, "consumed_batch_order_hash": consumed_hash,
        "initial_state_sha256": header["initial_state_hash"], "final_state_sha256": fingerprint_tensors(model.state_dict()),
        "initial": initial, "final": final, "events": events,
        "heldout_eval_audit": {"initial": initial_audit, "final": final_audit},
        "forward_main_calls": forward_calls, "rule_calls": 0, "backward_calls": backward_calls,
        "training_tokens": sum(y.numel() for _, y in task.train[:attempted]),
        "timing_ms": {"train": training_seconds * 1000, "optimizer": optimizer_seconds * 1000,
                      "backward": backward_seconds * 1000, "in_loop_audit": audit_seconds * 1000,
                      "heldout_eval_with_audit": eval_seconds * 1000,
                      "step_with_audit_median": _median_step_ms(events),
                      "wall": (time.perf_counter() - wall_start) * 1000},
        "memory_bytes": {"shared_model_weights": _storage_bytes((weights,)), "optimizer_tensor_before": 0,
                         "optimizer_tensor_after": end_state_bytes,
                         "optimizer_persistent_tensor_peak": end_state_bytes, "grad_tensor_peak": peak_grad_bytes,
                         "scope": "unique observed parameter, persistent AdamW and gradient storages; excludes activations and foreach scratch"},
    }


def _trial(method, recipe, task, stressed, *, hash_points=False):
    if method == _BP:
        return _run_reference(recipe, task, stressed)
    return _run_zo_trial(method, recipe, task, stressed, hash_points=hash_points)


def _average(values):
    values = tuple(values)
    return statistics.mean(values) if values else None


def _median_step_ms(events):
    samples = [event["elapsed_ms"] for event in events]
    return statistics.median(samples) if samples else None


def _score(row):
    if row["status"] not in ("ok", "ppl_overflow"):
        return None
    return (row["final"]["old"]["nll"] + row["final"]["new"]["nll"]) / 2.0


def _cost(trials):
    return {
        "tested_rollouts": len(trials),
        "planned_updates": sum(row["steps_planned"] for row in trials),
        "completed_updates": sum(row["steps_completed"] for row in trials),
        "objective_forwards": sum(row["forward_main_calls"] for row in trials),
        "rule_calls": sum(row["rule_calls"] for row in trials),
        "backward_calls": sum(row["backward_calls"] for row in trials),
        "heldout_forwards": sum(metrics["forwards"] for row in trials for phase in ("initial", "final")
                                for metrics in row[phase].values()),
        "rollout_wall_ms": sum(row["timing_ms"]["wall"] for row in trials),
        "train_ms": sum(row["timing_ms"]["train"] for row in trials),
    }


def _compact_trial(row, task, stressed):
    return {"task_id": task.task_id, "stressed": stressed, "status": row["status"],
            "failed_step": row["failed_step"], "score": _score(row), "initial": row["initial"], "final": row["final"],
            "initial_state_hash": row["initial_state_hash"], "final_state_hash": row["final_state_sha256"],
            "step_with_audit_median_ms": row["timing_ms"]["step_with_audit_median"],
            "step_timing_samples": row["steps_attempted"],
            "consumed_batch_order_hash": row["consumed_batch_order_hash"], "cost": _cost([row])}


def _screen(method, recipes, tasks):
    start = time.perf_counter()
    candidates = []
    all_trials = []
    for index, recipe in enumerate(recipes):
        trials = []
        rollouts = []
        for task in tasks:
            for stressed in (False, True):
                row = _trial(method, recipe, task, stressed)
                trials.append(row)
                rollouts.append(_compact_trial(row, task, stressed))
        all_trials.extend(trials)
        scores = [_score(row) for row in trials]
        valid = all(score is not None for score in scores)
        candidates.append({"index": index, "recipe": asdict(recipe), "score": _average(scores) if valid else None,
                           "status": "ok" if valid else "failed_rollout", "cost": _cost(trials), "rollouts": rollouts})
    valid = [row for row in candidates if row["score"] is not None]
    chosen = min(valid, key=lambda row: (row["score"], row["index"])) if valid else None
    return (recipes[chosen["index"]] if chosen is not None else None), {
        "selection_objective": "mean final heldout NLL across old/new, clean/stress and independent task seeds",
        "selected": chosen["index"] if chosen is not None else None,
        "status": "ok" if chosen is not None else "no_finite_candidate", "candidates": candidates, "cost": _cost(all_trials),
        "wall_ms": (time.perf_counter() - start) * 1000,
    }


def _qualify_stress(recipe, tasks, quick):
    start = time.perf_counter()
    rows = []
    all_trials = []
    for task in tasks:
        clean = _trial(_BARE, recipe, task, False)
        stress = _trial(_BARE, recipe, task, True)
        all_trials.extend((clean, stress))
        clean_score, stress_score = _score(clean), _score(stress)
        degrade = None if clean_score is None or stress_score is None else stress_score - clean_score
        verified = clean_score is not None and (stress_score is None or degrade >= _MIN_STRESS_DEGRADATION)
        rows.append({"clean": _compact_trial(clean, task, False), "stress": _compact_trial(stress, task, True),
                     "score_degradation_nll": degrade, "stress_update_failed": stress_score is None,
                     "stress_verified": verified})
    passed = all(row["stress_verified"] for row in rows)
    return {"status": "smoke" if quick else ("qualified" if passed else "not_qualified"),
            "criterion": "every independent bare-dev task has finite clean results and degraded spiked results or a failed spiked update",
            "minimum_degradation_nll": _MIN_STRESS_DEGRADATION, "passed": passed, "seeds": [task.seed for task in tasks],
            "rows": rows, "cost": _cost(all_trials), "wall_ms": (time.perf_counter() - start) * 1000}


def _rule_manifest(recipe):
    # Marshal the actual executable code object used by the run; its internal
    # literals are included. Serialize the externally fitted constants separately.
    program = marshal.dumps(_fitted.__code__)
    constants = json.dumps(asdict(recipe), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {"encoding": "Python marshal code object and canonical JSON parameter bytes; standard Torch and math operations provided by runtime",
            "program_sha256": _raw_hash(program), "constants_sha256": _raw_hash(constants),
            "program_bytes": len(program), "constants_bytes": len(constants), "total_bytes": len(program) + len(constants),
            "strictly_under_2kb": len(program) + len(constants) < 2048, "constants": asdict(recipe)}


def _partition_audit(groups):
    streams = {phase: [getattr(task, name) for task in tasks for name in ("train", "old", "new")]
               for phase, tasks in groups.items()}
    seeds = {phase: [task.seed for task in tasks] for phase, tasks in groups.items()}
    result = check_isolation(streams, seeds)
    if not result["passed"]:
        raise AuditViolation("data partition check failed: " + " | ".join(result["errors"][:3]))
    comparisons = {}
    for idx, (left, left_tasks) in enumerate(groups.items()):
        for right, right_tasks in tuple(groups.items())[idx + 1:]:
            comparisons[f"{left}/{right}"] = {
                "task": check_disjoint([task.task_id for task in left_tasks], [task.task_id for task in right_tasks], "task IDs"),
                "grammar": check_disjoint([task.permutation_hash for task in left_tasks],
                                          [task.permutation_hash for task in right_tasks], "grammar permutations"),
                "derived_seed": check_disjoint(
                    [seed for task in left_tasks for seed in (task.model_seed, task.direction_seed)],
                    [seed for task in right_tasks for seed in (task.model_seed, task.direction_seed)], "derived seeds"),
            }
    return {**result, "comparisons": comparisons}


def _paired_inputs(trials):
    signatures = ("initial_state_hash", "batch_order_hash", "eval_batch_order_hash", "spike_schedule")
    values = [tuple(row[name] for name in signatures) for row in trials.values()]
    if not all(value == values[0] for value in values):
        raise AuditViolation("paired methods do not share their initial weights, data and pressure schedule")
    complete = {method: row for method, row in trials.items() if row["steps_completed"] == row["steps_planned"]}
    shared = check_shared_inputs(complete) if len(complete) > 1 else None
    if shared is not None and not shared["passed"]:
        raise AuditViolation("completed paired method did not consume the full shared inputs")
    zo_rows = [trials[method] for method in _ZO_METHODS]
    perturbations = {(row["perturbation_seed"], row["perturbation_epsilon"]) for row in zo_rows}
    if len(perturbations) != 1:
        raise AuditViolation("paired ZO methods differ in perturbation streams or epsilon")
    _check_direction_prefixes(zo_rows)
    return {"shared_declared_inputs": dict(zip(signatures, values[0], strict=True)), "complete_runs_checked": shared,
            "each_consumed_prefix_verified": True, "perturbation_seed_and_epsilon_matched": True,
            "actual_direction_content_prefixes_matched": True}


def _check_direction_prefixes(rows):
    traces = [row["direction_content_hashes"] for row in rows]
    longest = max(traces, key=len)
    if any(trace != longest[:len(trace)] for trace in traces):
        raise AuditViolation("paired ZO methods drew different actual perturbation directions")


def _check_pressure_pair(clean, stress):
    common_fields = ("initial_state_hash", "batch_order_hash", "eval_batch_order_hash")
    for method in (*_ZO_METHODS, _BP):
        left, right = (arm["trials"][method] for arm in (clean, stress))
        if any(left[field] != right[field] for field in common_fields):
            raise AuditViolation("clean and spiked runs differ in model initialization or data")
        if method in _ZO_METHODS:
            _check_direction_prefixes((left, right))


def _run_formal_case(task, selected, stressed):
    trials = {method: _trial(method, selected[method], task, stressed, hash_points=True)
              for method in (*_ZO_METHODS, _BP)}
    paired = _paired_inputs(trials)
    counts = {method: trials[method]["forward_budget"]["observed"] for method in _ZO_METHODS}
    contract = {key: per_step * len(task.train) for key, per_step in _METHOD_CALLS.items()}
    fully_spent = {method: count == contract for method, count in counts.items()}
    return {"task_id": task.task_id, "seed": task.seed, "architecture": f"{task.config.layers}x{task.config.dim}",
            "stressed": stressed, "steps": len(task.train), "trials": trials, "paired_inputs": paired,
            "budget": {"expected_per_method": contract, "observed": counts, "full_budget_spent": fully_spent}}


def _paired_wins(controller, baseline):
    counts = {"wins": 0, "losses": 0, "ties": 0, "both_failed": 0}
    for left, right in zip(controller, baseline, strict=True):
        a, b = _score(left), _score(right)
        if a is None and b is None:
            counts["both_failed"] += 1
        elif b is None or (a is not None and a < b):
            counts["wins"] += 1
        elif a is None or a > b:
            counts["losses"] += 1
        else:
            counts["ties"] += 1
    denominator = counts["wins"] + counts["losses"] + counts["ties"]
    return {**counts, "win_rate": counts["wins"] / denominator if denominator else None}


def _summarize(results):
    summary = {}
    for architecture in dict.fromkeys(case["architecture"] for case in results):
        summary[architecture] = conditions = {}
        for condition, stressed in (("clean", False), ("stress", True)):
            cases = [case for case in results if case["architecture"] == architecture and case["stressed"] == stressed]
            methods = {method: [case["trials"][method] for case in cases] for method in (*_ZO_METHODS, _BP)}
            conditions[condition] = stats = {"steps": cases[0]["steps"], "seeds": [case["seed"] for case in cases],
                                            "methods": {}, "fitted_paired_wins": {}}
            for method, rows in methods.items():
                valid = [row for row in rows if row["status"] == "ok"]
                finite_nll = [row for row in rows if _score(row) is not None]
                stats["methods"][method] = method_stats = {
                    "run_statuses": [row["status"] for row in rows], "failed_runs": len(rows) - len(valid),
                    "failed_seeds": [case["seed"] for case, row in zip(cases, rows, strict=True) if row["status"] != "ok"],
                    "finite_nll_runs": len(finite_nll), "ppl_overflow_runs": sum(row["status"] == "ppl_overflow" for row in rows),
                    "mean_train_ms": _average(row["timing_ms"]["train"] for row in rows),
                    "mean_in_loop_audit_ms": _average(row["timing_ms"]["in_loop_audit"] for row in rows),
                    "mean_rule_ms": _average(row["timing_ms"]["rule"] for row in rows) if method != _BP else None,
                    "pooled_step_with_audit_p50_ms": _median_step_ms(event for row in rows for event in row["events"]),
                    "pooled_step_timing_samples": sum(len(row["events"]) for row in rows),
                    "cost": _cost(rows),
                }
                for split in ("old", "new"):
                    finite_ppl = [row["final"][split]["ppl"] for row in finite_nll if row["final"][split]["ppl"] is not None]
                    method_stats[split] = {
                        "mean_initial_nll": _average(row["initial"][split]["nll"] for row in finite_nll),
                        "mean_final_nll": _average(row["final"][split]["nll"] for row in finite_nll),
                        "mean_nll_delta": _average(row["final"][split]["nll"] - row["initial"][split]["nll"] for row in finite_nll),
                        "mean_initial_ppl": _average(row["initial"][split]["ppl"] for row in finite_nll),
                        "mean_final_ppl": _average(finite_ppl) if len(finite_ppl) == len(finite_nll) else None,
                        "finite_ppl_runs": len(finite_ppl),
                        "nll_delta_per_seed": [row["final"][split]["nll"] - row["initial"][split]["nll"]
                                               if _score(row) is not None else None for row in rows],
                    }
                if method != _BP:
                    norms = [event["relative_update_l2"] for row in rows for event in row["events"]
                             if event["relative_update_l2"] is not None]
                    method_stats["over_updates"] = sum(norm > _OVER_UPDATE_RATIO for norm in norms)
                    method_stats["maximum_relative_update_l2"] = max(norms, default=None)
                if method in (_BARE, _CLIP, _VAR):
                    stats["fitted_paired_wins"][method] = _paired_wins(methods[_FITTED], rows)
    return summary


def _protocol(steps_fit, steps_long, steps_large):
    return {
        "architecture_step_plan": {"fit_dev_qualify_2x64": steps_fit, "formal_2x64": steps_long,
                                   "formal_4x128": steps_large},
        "random_initialization": True, "training_distribution": "new grammar mixture",
        "heldout_distributions": ["old successor-heavy", "new copy-heavy"],
        "task_shift": "independent token permutations of the shared base grammar; the larger architecture is formal-only",
        "sequence_length": _SMALL.seq_len, "train_batch_size": _BATCH_SIZE,
        "eval_batches_per_split_and_checkpoint": _EVAL_STEPS, "eval_batch_size": _EVAL_BATCH_SIZE,
        "forward_only_methods": list(_ZO_METHODS), "reference_method": _BP,
        "shared_epsilon": _EPS, "direction": "one paired FP32 Gaussian vector per update",
        "objective": "same-token cross-entropy at the positive and negative perturbations. A spiked step scales their finite difference by 128",
        "pressure": {"first_step": 3, "interval": 7, "factor": _SPIKE_FACTOR,
                     "separate_signal_only": True, "same_data_and_initialization_as_clean": True},
        "minimum_stress_qualification_degradation_nll": _MIN_STRESS_DEGRADATION,
        "budget_per_zo_real_step": {**_METHOD_CALLS, "total": sum(_METHOD_CALLS.values())},
        "budget_per_heldout_checkpoint": {"heldout": 2 * _EVAL_STEPS},
        "token_embedding_audit": "one observed token_embedding entry per TinyCausalLM call, reconciled per probe step and heldout checkpoint",
        "heldout_scope": "independent initial and final observed model forwards and zero-backprop guards outside the optimization-step budget",
        "budget_per_reference_real_step": {"target": 1, "backward": 1, "adamw_update": 1},
        "reference": "independently tuned AdamW with betas 0.9/0.95, weight decay 0.01, max global gradient norm 1; same initial parameters, data, update count, and spike indices as ZO",
        "old_new_score": "arithmetic mean final old/new NLL, lower wins; BP outside paired win rates",
        "timing": "train includes model queries with their entry hooks, rule evaluation and numerical stability checks; content hashes, exact restoration checks, token embedding reconciliation and memory sampling are timed separately",
        "step_timing": "elapsed_ms is measured across each attempted training step, including its in-loop audit; heldout checkpoints and trial-level checks are outside the step interval. Pooled p50 is the median of individual step durations across seeds within each architecture/condition/method group.",
        "over_update_definition": {"relative_l2_threshold": _OVER_UPDATE_RATIO,
                                    "denominator": "L2 norm of the center parameters before the write",
                                    "numerator": "L2 norm of the exact update vector before FP32 addition rounding"},
        "zo_memory_note": "MeZO/SPSA here names the two-point update family. The exact restoration path retains full-size center and direction buffers; the paper's inference-footprint claim does not apply.",
        "paper": "https://arxiv.org/abs/2305.17333",
    }


def run_zo(seeds, device="cpu", *, quick=False) -> dict:
    """Run one sequential CPU experiment and return a strict-JSON-ready dict.

    ``quick`` checks the same execution paths with four steps per experiment;
    only the default mode estimates long-horizon and held-out-size behavior.
    """
    if torch.device(device).type != "cpu":
        raise ValueError("run_zo supports only the declared eager CPU workspace")
    seeds = tuple(seeds)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) for seed in seeds):
        raise ValueError("seeds must be a nonempty sequence of integers")
    seeds = tuple(map(int, seeds))
    if len(set(seeds)) != len(seeds) or set(seeds) & set((*_FIT_SEEDS, *_DEV_SEEDS, *_QUAL_SEEDS)):
        raise ValueError("formal seeds must be unique and disjoint from fit, dev, and stress qualification seeds")
    start = time.perf_counter()
    previous_threads = torch.get_num_threads()
    if previous_threads != 1:
        torch.set_num_threads(1)
    try:
        result = _run_zo(seeds, quick)
    finally:
        if previous_threads != 1:
            torch.set_num_threads(previous_threads)
    result["wall_seconds"] = time.perf_counter() - start
    # Reject accidental NaN/Infinity in every returned path before it reaches a
    # combined benchmark writer. Completed divergent trials retain their status.
    json.dumps(result, allow_nan=False)
    return result


def _run_zo(seeds, quick):
    short, long, large = (4, 4, 4) if quick else (28, 168, 28)
    protocol = _protocol(short, long, large)
    fit_groups = {
        "fit": tuple(_make_task("fit", seed, _SMALL, short) for seed in _FIT_SEEDS),
        "dev": tuple(_make_task("dev", seed, _SMALL, short) for seed in _DEV_SEEDS),
        "stress_qualification": tuple(_make_task("stress_qualification", seed, _SMALL, short) for seed in _QUAL_SEEDS),
    }
    result = {"status": "running", "quick": quick, "device": "cpu", "torch_version": str(torch.__version__),
              "cpu_threads": torch.get_num_threads(), "seeds": list(seeds), "protocol": protocol, "fit": {}, "dev": {},
              "stress_qualification": {}, "formal": [], "summary": {}, "audit": {}}
    stage = "fit"
    try:
        # Before any rollout, register constants, candidate grids and hashes of
        # the material actually consumed by fit, dev and stress qualification.
        def materials():
            return {"protocol": protocol, "fitting_recipes": [asdict(recipe) for recipe in _FIT_RECIPES],
                    "dev_recipes": {name: [asdict(recipe) for recipe in recipes] for name, recipes in _DEV_RECIPES.items()},
                    "fitted_dev_multipliers": _FITTED_DEV_LR_MULTIPLIERS,
                    "rules": {name: _raw_hash(marshal.dumps(fn.__code__)) for name, fn in _RULES.items()},
                    "input_hashes": {name: [task.input_hash for task in tasks] for name, tasks in fit_groups.items()}}

        freeze_before = fingerprint_tree(materials())
        if any(len(grid) != len(_FITTED_DEV_LR_MULTIPLIERS) for grid in _DEV_RECIPES.values()):
            raise AuditViolation("independent development candidate counts differ")
        if not 3 <= len(_FIT_RECIPES) <= 5:
            raise AuditViolation("outer fit candidate count differs from its contract")
        fitted, fit_stats = _screen(_FITTED, _FIT_RECIPES, fit_groups["fit"])
        result["fit"] = fit_stats
        if fitted is None:
            result["status"] = "no_finite_fit_candidate"
            return result
        result["fit"]["frozen_rule"] = _rule_manifest(fitted)

        stage = "dev"
        dev_grid = {**_DEV_RECIPES, _FITTED: tuple(replace(fitted, lr=fitted.lr * scale)
                                                 for scale in _FITTED_DEV_LR_MULTIPLIERS)}
        selected = {}
        for method in (*_ZO_METHODS, _BP):
            selected[method], result["dev"][method] = _screen(method, dev_grid[method], fit_groups["dev"])
        if any(recipe is None for recipe in selected.values()):
            result["status"] = "no_finite_dev_candidate"
            return result
        selected_parameters = {name: asdict(recipe) for name, recipe in selected.items()}
        result["dev"]["selected_parameters"] = selected_parameters
        dev_walls = [result["dev"][method]["wall_ms"] for method in (*_ZO_METHODS, _BP)]
        result["dev"]["summed_method_wall_ms"] = sum(dev_walls)
        result["dev"]["equal_candidates_per_method"] = len(_FITTED_DEV_LR_MULTIPLIERS)
        final_rule = _rule_manifest(selected[_FITTED])
        if not final_rule["strictly_under_2kb"]:
            raise AuditViolation("frozen controller program plus constants is at least 2 KiB")

        stage = "stress_qualification"
        result["stress_qualification"] = _qualify_stress(selected[_BARE], fit_groups["stress_qualification"], quick)
        check_frozen(materials(), freeze_before, "fit/dev/qualification material after screening")
        freeze_final = fingerprint_tree((selected_parameters, final_rule))

        stage = "formal_setup"
        # Formal sets are first materialized after all fit, tuning and stress
        # qualification choices and their usable rule parameters are frozen.
        formal_tasks = tuple(_make_task("formal", seed, config, steps) for config, steps in ((_SMALL, long), (_LARGE, large))
                             for seed in seeds)
        groups = {**fit_groups, "formal": formal_tasks}
        formal_input_hash = fingerprint_tree([task.input_hash for task in formal_tasks])
        result["audit"] = {"frozen_fit_dev_material_sha256": freeze_before, "frozen_selected_parameters_sha256": freeze_final,
                           "frozen_formal_inputs_sha256": formal_input_hash, "final_rule": final_rule,
                           "partition_isolation": _partition_audit(groups),
                           "task_manifests": {name: [task.manifest for task in tasks] for name, tasks in groups.items()}}

        stage = "formal"
        for task in formal_tasks:
            clean = _run_formal_case(task, selected, False)
            result["formal"].append(clean)
            stress = _run_formal_case(task, selected, True)
            result["formal"].append(stress)
            _check_pressure_pair(clean, stress)
        result["summary"] = _summarize(result["formal"])
        result["formal_cost"] = {method: _cost([case["trials"][method] for case in result["formal"]])
                                 for method in (*_ZO_METHODS, _BP)}
        check_frozen(materials(), freeze_before, "post-formal fit/dev/qualification material")
        check_frozen(({name: asdict(recipe) for name, recipe in selected.items()}, _rule_manifest(selected[_FITTED])),
                     freeze_final, "post-formal selected rules")
        check_frozen([task.input_hash for task in formal_tasks], formal_input_hash, "post-formal inputs")
        result["audit"]["post_formal_freeze_verified"] = True
        result["audit"]["clean_stress_inputs_and_directions_matched"] = True
        result["audit"]["full_formal_budget_spent"] = all(all(case["budget"]["full_budget_spent"].values())
                                                          for case in result["formal"])
        result["status"] = ("stress_not_qualified" if not quick and not result["stress_qualification"]["passed"]
                            else "ok")
    except AuditViolation as exc:
        result["status"] = "failed_audit"
        result["audit"]["violation"] = {"stage": stage, "message": str(exc)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    result = run_zo(args.seeds, quick=args.quick)
    if args.summary_only:
        result = {key: value for key, value in result.items() if key != "formal"}
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
