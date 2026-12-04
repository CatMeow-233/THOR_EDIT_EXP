"""Eager logical tensor-storage instrumentation for three actual update paths."""

from __future__ import annotations

import time
import weakref
from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from research_rl.forward_only.guards import AuditViolation, ForwardBudget, ZeroBackpropGuard
from research_rl.optim_lab.lm_tasks import fingerprint_tensors

from .watchdog_tasks import objective


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _tensors(value)
    elif isinstance(obj, (tuple, list)):
        for value in obj:
            yield from _tensors(value)


def _storage(tensor):
    storage = tensor.untyped_storage()
    return (str(tensor.device), storage._cdata), storage.nbytes()


def _by_device(storages):
    totals = Counter()
    for (device, _), size in storages.items():
        totals[device] += size
    return dict(totals)


def _bytes(obj):
    return _by_device(dict(_storage(tensor) for tensor in _tensors(obj)))


class _Packed:
    def __init__(self, tensor):
        self.tensor = tensor.detach()


class _LiveStorage(TorchDispatchMode):
    def __init__(self, parameters):
        self.active = {}
        self.saved = {}
        self.parameter_storages = {key for key, _ in map(_storage, parameters)}
        self.active_peaks = Counter()
        self.saved_peaks = Counter()
        self.saved_nonparameter_peaks = Counter()
        self.operator_events = 0

    def track(self, obj):
        for tensor in _tensors(obj):
            key = id(tensor)
            if key not in self.active or self.active[key][0]() is None:
                self.active[key] = weakref.ref(tensor), _storage(tensor)

    def _sample(self):
        live = {}
        for identifier, (ref, (key, size)) in tuple(self.active.items()):
            if ref() is None:
                del self.active[identifier]
            else:
                live[key] = size
        saved = {}
        for identifier, (ref, (key, size)) in tuple(self.saved.items()):
            if ref() is None:
                del self.saved[identifier]
            else:
                saved[key] = size
        for peaks, counts in ((self.active_peaks, _by_device(live | saved)),
                              (self.saved_peaks, _by_device(saved)),
                              (self.saved_nonparameter_peaks, _by_device({k: v for k, v in saved.items()
                                                                         if k not in self.parameter_storages}))):
            for device, size in counts.items():
                peaks[device] = max(peaks[device], size)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        self.track((args, kwargs))
        result = func(*args, **kwargs)
        self.operator_events += 1
        self.track(result)
        self._sample()
        return result

    def pack(self, tensor):
        packed = _Packed(tensor)
        self.saved[id(packed)] = weakref.ref(packed), _storage(tensor)
        self._sample()
        return packed

    @staticmethod
    def unpack(packed):
        return packed.tensor


def _local_expert(task, model):
    if task == "mlp":
        return tuple(model.layers[1].parameters()), model.layers[1], True
    block = model.blocks[-1]
    return tuple(p for part in (block.gate, block.up, block.down) for p in part.parameters()), block.ffn_norm, False


def _measure_path(data, path):
    from .hybrid_watchdog import _OptimizerState, _backprop, _flat, _forward_direction, _put, _sync

    model = data.model()
    batch = data.train[0]
    parameters = tuple(model.parameters())
    device = batch.x.device
    budget = ForwardBudget()
    budget.observe(model, "model")
    initial = {id(p): fingerprint_tensors(p) for p in parameters}
    local = path == "isolated_expert_adafactor"
    pure = path == "pure_forward"
    trainable = () if pure else parameters
    observed_prefix = []
    handle, optimizer = None, None
    if local:
        trainable, boundary, pre_hook = _local_expert(data.task, model)
        allowed = {id(p) for p in trainable}
        for parameter in parameters:
            parameter.requires_grad_(id(parameter) in allowed)

        def detached_prefix(value):
            observed_prefix.append({"requires_grad": value.requires_grad, "has_grad_fn": value.grad_fn is not None})
            if value.requires_grad or value.grad_fn is not None:
                raise AuditViolation("frozen expert prefix built a reverse-AD graph")
            return value.detach()

        if pre_hook:
            handle = boundary.register_forward_pre_hook(lambda _, inputs: (detached_prefix(inputs[0]),))
        else:
            handle = boundary.register_forward_hook(lambda _, inputs, output: detached_prefix(output))
        optimizer = torch.optim.Adafactor(trainable, lr=0.1, weight_decay=0, foreach=False)
    tracker = _LiveStorage(parameters)
    tracker.track((parameters, batch.x, batch.y, data.feedback if pure else None))
    tracker._sample()
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    grad_ids = set()
    auxiliary = None
    started = time.perf_counter()
    try:
        with budget, tracker, torch.autograd.graph.saved_tensors_hooks(tracker.pack, tracker.unpack):
            if pure:
                with ZeroBackpropGuard(model), budget.phase("pure_forward", 1):
                    flat = _flat(parameters)
                    rng = torch.Generator().manual_seed(data.direction_seed)
                    direction, state = _forward_direction(data.task, model, parameters, flat, batch, data.feedback,
                                                          _OptimizerState(), rng)
                    _put(parameters, flat - 0.2 * direction)
                    auxiliary = state.anchor
            elif local:
                with budget.phase("local_rescue", 1):
                    loss = objective(model(batch.x), batch)
                    budget.call("backward", loss.backward)
                grad_ids = {id(p) for p in parameters if p.grad is not None}
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                auxiliary = optimizer.state
            else:
                gradient = _backprop(model, parameters, batch, budget, 1)
                _put(parameters, _flat(parameters) - 0.2 * gradient / torch.linalg.vector_norm(gradient).clamp_min(1))
                auxiliary = gradient  # An accepted rescue retains its anchor for later forward steps.
        _sync(device)
    finally:
        if handle is not None:
            handle.remove()
    seconds = time.perf_counter() - started
    trainable_ids = {id(p) for p in trainable}
    changed = {id(p) for p in parameters if fingerprint_tensors(p) != initial[id(p)]}
    if local and (not observed_prefix or grad_ids != trainable_ids or not changed or changed - trainable_ids):
        raise AuditViolation("isolated Adafactor did not update only the declared expert")
    if pure and (budget.counts.get("backward", 0) or any(p.grad is not None for p in parameters)):
        raise AuditViolation("reverse AD occurred during memory sampling of a pure update")
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return {"wall_seconds_instrumented": seconds, "model_forward_calls": budget.counts.get("model", 0),
            "backward_calls": budget.counts.get("backward", 0), "dispatched_operator_events": tracker.operator_events,
            "logical_live_storage_peak_bytes_by_device": dict(tracker.active_peaks),
            "logical_autograd_saved_peak_bytes_by_device": dict(tracker.saved_peaks),
            "logical_autograd_saved_nonparameter_peak_bytes_by_device": dict(tracker.saved_nonparameter_peaks),
            "resident_parameter_bytes_by_device": _bytes(parameters),
            "reverse_trainable_parameter_bytes_by_device": _bytes(trainable),
            "persistent_tensor_auxiliary_bytes_by_device": _bytes(auxiliary),
            "fixed_feedback_bytes_by_device": _bytes(data.feedback) if pure else {},
            "parameter_count": sum(p.numel() for p in parameters),
            "reverse_trainable_parameter_count": sum(p.numel() for p in trainable),
            "changed_parameters": sorted(names[key] for key in changed),
            "local_gradient_parameters": sorted(names[key] for key in grad_ids),
            "expert_prefix_boundary": observed_prefix,
            "cuda_allocator_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "physical_gpu_memory_peak_bytes": None}


def measure_rescue_memory(data):
    return {
        "boundary": ("One update on the same initial model and clean training batch. Unique eager tensor storage "
                     "seen alive at operator/hook boundaries, including model parameters, batch and tracked intermediates. "
                     "Saved tensors use real autograd pack/unpack lifetimes. No watchdog probe, checkpoint, kernel scratch, "
                     "Python overhead, allocator pool or physical GPU VRAM is measured by the logical counters."),
        "paths": {path: _measure_path(data, path) for path in ("pure_forward", "full_model_bp", "isolated_expert_adafactor")},
    }
