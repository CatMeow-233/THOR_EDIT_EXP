"""Audit Python-level oracle reads along a single feature-only prediction call."""

from __future__ import annotations

import dis
from functools import lru_cache
import inspect
import sys
from typing import Callable, TypeVar

import torch
from torch import Tensor, nn


_Result = TypeVar("_Result")
_ORACLE_FIELDS = frozenset({
    "task_id", "task_ids", "oracle_task", "oracle_task_id", "oracle_labels", "test_labels",
    "eval_labels", "labels", "targets", "test_targets", "eval_targets", "oracle_targets", "ground_truth", "y_true",
})
_ATTR_LOADS = frozenset({"LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"})
_CLOSURE_LOADS = frozenset({"LOAD_DEREF", "LOAD_CLASSDEREF", "LOAD_FROM_DICT_OR_DEREF"})
_GLOBAL_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})
_LOCAL_LOADS = frozenset({"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_BORROW", "LOAD_FAST_LOAD_FAST",
                          "LOAD_FAST_BORROW_LOAD_FAST_BORROW"})


class OracleAccessError(RuntimeError):
    """Predictor attempted to read scoring labels or a task identifier."""


def _named_oracle(value):
    return isinstance(value, str) and value.casefold() in _ORACLE_FIELDS


@lru_cache(maxsize=1024)
def _reads(code):
    """Cache offsets only. Frame values and predictions never persist in this cache."""
    dynamic = bool({"getattr", "__getattribute__"}.intersection(code.co_names))
    relevant = _ATTR_LOADS | _CLOSURE_LOADS | _GLOBAL_LOADS
    if dynamic:
        relevant |= _LOCAL_LOADS | {"LOAD_CONST"}
    return tuple((op.offset, op.opname, op.argval) for op in dis.get_instructions(code) if op.opname in relevant)


def _matches_label(value, labels):
    return isinstance(value, Tensor) and any(
        value is label or (value.shape == label.shape and value.dtype == label.dtype
                           and value.device == label.device and torch.equal(value, label)) for label in labels
    )


def _attribute_values(frame):
    """Inspect plain member storage without invoking descriptors or properties."""
    if not frame.f_code.co_argcount:
        return ()
    owner = frame.f_locals.get(frame.f_code.co_varnames[0])
    try:
        fields = object.__getattribute__(owner, "__dict__")
    except AttributeError:
        return ()
    return fields, fields.get("_buffers") or {}, fields.get("_parameters") or {}


def _guarded_offsets(frame, labels):
    offsets = {}
    reads = _reads(frame.f_code)
    if not reads:
        return offsets
    members = _attribute_values(frame)
    local_values = frame.f_locals
    global_values = frame.f_globals
    dynamic = bool({"getattr", "__getattribute__"}.intersection(frame.f_code.co_names))
    for offset, opcode, name in reads:
        if opcode in _ATTR_LOADS:
            if _named_oracle(name) or any(_matches_label(store.get(name), labels) for store in members):
                offsets[offset] = ("attribute", name)
        elif opcode in _CLOSURE_LOADS or opcode in _GLOBAL_LOADS:
            store = local_values if opcode in _CLOSURE_LOADS else global_values
            value = store.get(name)
            if _named_oracle(name) or _matches_label(value, labels) or (dynamic and _named_oracle(value)):
                offsets[offset] = ("capture", name)
        elif opcode == "LOAD_CONST" and _named_oracle(name):
            offsets[offset] = ("attribute", name)
        elif opcode in _LOCAL_LOADS:
            offsets[offset] = ("dynamic attribute", name)
    return offsets


def task_free_prediction(predictor: Callable[[Tensor], _Result], features: Tensor, *, forbidden=()) -> _Result:
    """Run the real predictor on one tensor, with a current-thread audit until it returns.

    The audit covers Python frames reached by the call, direct named attribute reads,
    plain attributes/captures matching supplied label tensors, and direct getattr
    with a recognizable key. It has no visibility into native or separately threaded
    code, arbitrary containers, or arbitrary computed oracle access.
    """
    callback = predictor.forward if isinstance(predictor, nn.Module) else predictor
    parameters = tuple(inspect.signature(callback).parameters.values())
    if len(parameters) != 1 or parameters[0].kind not in (
            inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
        raise ValueError("prediction accepts a single tensor argument")
    if not isinstance(features, Tensor):
        raise TypeError("prediction accepts only a tensor of features")

    labels = tuple(forbidden)
    previous_trace = sys.gettrace()
    violation = None

    def enter(frame, event, arg):
        delegate = previous_trace(frame, event, arg) if previous_trace is not None else None
        if event != "call":
            return delegate
        offsets = _guarded_offsets(frame, labels)
        if not offsets:
            return delegate
        trace_opcodes = frame.f_trace_opcodes
        def read(active_frame, active_event, active_arg):
            nonlocal delegate, violation
            if active_event == "opcode":
                access = offsets.get(active_frame.f_lasti)
                if access is not None:
                    kind, name = access
                    if kind == "dynamic attribute":
                        names = name if isinstance(name, tuple) else (name,)
                        values = (active_frame.f_locals.get(local) for local in names)
                        name = next((value for value in values if _named_oracle(value)), None)
                    if name is not None:
                        violation = (f"prediction callable could read an evaluation oracle directly through "
                                     f"{kind} {name!r} in {active_frame.f_code.co_name}")
                        raise OracleAccessError(violation)
            if delegate is not None and (active_event != "opcode" or trace_opcodes):
                delegate = delegate(active_frame, active_event, active_arg)
            return read

        # Set the local callback before switching on opcode events. In CPython
        # 3.13, returning the callback alone can miss the first invocation.
        frame.f_trace = read
        frame.f_trace_opcodes = True
        if delegate is None:
            frame.f_trace_lines = False
        return read

    sys.settrace(enter)
    try:
        return predictor(features)
    finally:
        sys.settrace(previous_trace)
        # CPython can disable a raising trace callback. The sticky violation still
        # escapes this boundary if predictor code intercepted the original error.
        if violation is not None:
            raise OracleAccessError(violation) from None
