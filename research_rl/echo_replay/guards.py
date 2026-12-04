"""Synchronous PyTorch guards for the two manual HEL training phases."""

from collections.abc import Mapping
from contextlib import ExitStack
from time import perf_counter
from weakref import WeakValueDictionary

import torch

from research_rl.forward_only.guards import AuditViolation, ZeroBackpropGuard, fingerprint_tree


def _tensors(values):
    if isinstance(values, torch.Tensor):
        yield values
    elif isinstance(values, Mapping):
        yield from _tensors(tuple(values.values()))
    elif isinstance(values, (tuple, list, set, frozenset)):
        for value in values:
            yield from _tensors(value)


def _grad_snapshot(tensor):
    grad = tensor.grad
    if grad is None:
        return None, None, None
    return grad, None if grad.is_inference() else grad._version, fingerprint_tree(grad)


class PhaseGuard:
    """Reject reverse AD and check live recurrent tensors at cross-step boundaries.

    Register actual model parameters with ``track``. Register produced recurrent
    tensors with ``observe_state`` when they become available. ``observe_retained``
    checks the observed live tensors and any current recurrent buffers or containers
    passed by the caller. The guard keeps weak references to produced states.
    """

    def __init__(self, phase, *, max_trajectory_states, state_bytes_limit=None):
        if max_trajectory_states < 0 or (state_bytes_limit is not None and state_bytes_limit < 0):
            raise ValueError("retention limits must be nonnegative")
        self.phase = phase
        self.max_trajectory_states = max_trajectory_states
        self.state_bytes_limit = state_bytes_limit
        self._backprop = ZeroBackpropGuard()
        self._stack = None
        self._parameters = {}
        self._states = WeakValueDictionary()
        self._violations = []
        self._tracked_count = 0
        self._saved_attempts = 0
        self._observations = 0
        self._peak_states = 0
        self._peak_bytes = 0
        self._audit_seconds = 0.0

    def __enter__(self):
        if self._stack is not None or self._observations or self._parameters or self._violations:
            raise AuditViolation(f"use a fresh guard for {self.phase}")
        with ExitStack() as stack:
            stack.enter_context(self._backprop)
            stack.enter_context(torch.autograd.graph.saved_tensors_hooks(self._reject_saved, lambda value: value))
            self._stack = stack.pop_all()
        return self

    def _reject_saved(self, _tensor):
        self._saved_attempts += 1
        self._reject("autograd saved tensor")

    def _reject(self, message):
        self._violations.append(message)
        raise AuditViolation(f"{self.phase}: {message}")

    def _require_active(self):
        if self._stack is None:
            raise AuditViolation(f"{self.phase}: guard is inactive")

    def track(self, *tensors):
        self._require_active()
        for tensor in _tensors(tensors):
            if id(tensor) not in self._parameters:
                grad, version, digest = _grad_snapshot(tensor)
                self._parameters[id(tensor)] = (tensor, grad, version, digest)
                self._tracked_count += 1
                if grad is not None:
                    self._reject("tracked parameter already has a gradient")

    def observe_state(self, *states):
        self._require_active()
        for tensor in _tensors(states):
            self._states[id(tensor)] = tensor

    def observe_retained(self, *states):
        self._require_active()
        started = perf_counter()
        try:
            live = dict(self._states.items())
            live.update((id(tensor), tensor) for tensor in _tensors(states))
            storage_bytes = {}
            for tensor in live.values():
                if tensor.grad_fn is not None:
                    self._reject("recurrent state carries an autograd graph")
                storage = tensor.untyped_storage()
                storage_bytes[storage._cdata] = storage.nbytes()
            count, byte_count = len(live), sum(storage_bytes.values())
            self._observations += 1
            self._peak_states = max(self._peak_states, count)
            self._peak_bytes = max(self._peak_bytes, byte_count)
            if count > self.max_trajectory_states:
                self._reject(f"retained trajectory has {count} states, limit {self.max_trajectory_states}")
            if self.state_bytes_limit is not None and byte_count > self.state_bytes_limit:
                self._reject(f"retained trajectory has {byte_count} bytes, limit {self.state_bytes_limit}")
        finally:
            self._audit_seconds += perf_counter() - started

    def __exit__(self, exc_type, exc_value, traceback):
        stack, self._stack = self._stack, None
        try:
            for tensor, before, version, digest in self._parameters.values():
                grad, after_version, after_digest = _grad_snapshot(tensor)
                if grad is not before or after_version != version or after_digest != digest:
                    self._reject("tracked gradient state changed")
            if self._violations:
                raise AuditViolation(f"{self.phase}: audit rejected: {', '.join(self._violations)}")
        finally:
            try:
                stack.__exit__(exc_type, exc_value, traceback)
            finally:
                self._parameters.clear()
                self._states.clear()

    def report(self):
        zero_backprop = self._backprop.report()
        return {
            "pass": not (self._violations or zero_backprop["attempts"] or zero_backprop["boundary_failures"]),
            "phase": self.phase,
            "tracked_parameters": self._tracked_count,
            "zero_backprop": zero_backprop,
            "saved_tensor_attempts": self._saved_attempts,
            "retention_violations": list(self._violations),
            "retention_observations": self._observations,
            "peak_retained_states": self._peak_states,
            "peak_retained_state_bytes": self._peak_bytes,
            "max_trajectory_states": self.max_trajectory_states,
            "state_bytes_limit": self.state_bytes_limit,
            "retention_audit_seconds": self._audit_seconds,
        }
