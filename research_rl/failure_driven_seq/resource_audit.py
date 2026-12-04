"""Observe retained tensor storage and executed arithmetic at the model boundary."""

from collections import deque
from collections.abc import Mapping
from functools import partial
import inspect
from math import prod
from time import perf_counter
from types import FunctionType, MethodType, ModuleType

import torch
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode


_SCALAR_OR_EXTERNAL = (str, int, float, complex, bytes, torch.dtype, torch.device, ModuleType)
_CLASS_NON_DATA = (*_SCALAR_OR_EXTERNAL, staticmethod, classmethod)
_CLASS_METADATA = {
    "__abstractmethods__", "__annotations__", "__classcell__", "__dataclass_fields__",
    "__dataclass_params__", "__dict__", "__doc__", "__module__", "__orig_bases__",
    "__parameters__", "__slots__", "__weakref__", "_abc_impl",
}
_NO_FLOAT_MATH = {
    "_local_scalar_dense", "_to_copy", "_unsafe_view", "alias", "arange", "as_strided", "cat", "clone",
    "constant_pad_nd", "contiguous", "copy_", "detach", "detach_", "empty", "empty_like", "empty_strided", "expand",
    "expand_as", "fill_", "full", "index", "lift_fresh", "masked_fill", "new_empty", "new_zeros",
    "ones", "pad", "permute", "roll", "select", "slice", "split", "split_with_sizes", "squeeze", "stack",
    "t", "transpose", "tril", "unbind", "unfold", "unsqueeze", "view", "zero_", "zeros", "zeros_like",
}


class _FlopLedger(TorchDispatchMode):
    """Count scalar work from the ATen ops actually executed, using their observed dimensions."""

    def __init__(self):
        self.counts: dict[str, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func._schema.name.split("::", maxsplit=1)[1]
        value = out[0] if isinstance(out, tuple) else out
        if name in _NO_FLOAT_MATH or not isinstance(value, Tensor) or not value.is_floating_point():
            return out
        count = self._count(name, args, kwargs, value)
        self.counts[name] = self.counts.get(name, 0) + count
        return out

    @staticmethod
    def _count(name, args, kwargs, out):
        size = out.numel()
        if name == "linear":
            return size * (2 * args[0].shape[-1] - 1 + int(len(args) == 3 and args[2] is not None))
        if name in {"mm", "bmm", "mv", "matmul"}:
            return size * (2 * args[0].shape[-1] - 1)
        if name in {"addmm", "baddbmm"}:
            dot = 2 * args[1].shape[-1] - 1
            alpha_cost = int(kwargs.get("alpha", 1) != 1)
            beta = kwargs.get("beta", 1)
            return size * (dot + alpha_cost + int(beta != 0) + int(beta not in (0, 1)))
        if name in {"add", "sub", "rsub"}:
            return size * (1 + int(kwargs.get("alpha", 1) != 1))
        if name in {"abs", "mul", "div", "neg", "sigmoid", "tanh", "gelu"}:
            return size
        if name in {"sum", "mean"}:
            return args[0].numel() - size + (size if name == "mean" else 0)
        if name in {"cumprod", "cumsum"}:
            return size - size // out.shape[args[1]]
        if name in {"_softmax", "softmax"}:
            return 4 * size - size // out.shape[args[1]]
        if name in {"native_layer_norm", "layer_norm"}:
            width = prod(args[1])
            affine = sum(argument is not None for argument in args[2:4])
            return (5 + affine) * size + 2 * (size // width)
        if name in {"convolution", "conv1d"}:
            weights = args[1]
            bias = args[2] if len(args) >= 3 else None
            dot = 2 * prod(weights.shape[1:]) - 1
            return size * (dot + int(bias is not None))
        if name == "linalg_solve_triangular":
            n = args[0].shape[-1]
            # Each strict lower entry costs one multiply and one subtraction per RHS column.
            return size * (n - 1 + int(not kwargs.get("unitriangular", False)))
        raise RuntimeError(f"unaccounted floating compute in FLOP audit: aten::{name}")

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def _module_attributes(module, *, root=False, layer_list=False):
    yield "__class__", type(module)
    for name, value in vars(module).items():
        if layer_list and name == "_modules":
            continue
        if root and name == "_modules":
            yield name, {key: item for key, item in value.items() if key != "layers"}
        else:
            yield name, value


def _class_data_attributes(cls, seen_fields):
    """Read raw class data across the MRO without binding descriptors or methods."""
    for owner in type.__getattribute__(cls, "__mro__"):
        owner_id = id(owner)
        if owner_id not in seen_fields:
            name = type.__getattribute__(owner, "__qualname__")
            namespace = type.__getattribute__(owner, "__dict__")
            seen_fields[owner_id] = tuple(
                (f"{name}.{key}", value) for key, value in namespace.items()
                if key not in _CLASS_METADATA and value is not None
                and not isinstance(value, _CLASS_NON_DATA)
                and not inspect.isroutine(value) and not inspect.isdatadescriptor(value)
            )
        yield from seen_fields[owner_id]


def _storage_graph(roots, parameters, class_fields):
    found = {}
    visited = set()

    def visit(value, path):
        if value is None or isinstance(value, _SCALAR_OR_EXTERNAL):
            return
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        if isinstance(value, Tensor):
            storage = value.untyped_storage()
            if storage._cdata not in parameters:
                info = found.setdefault(storage._cdata, {"bytes": storage.nbytes(), "paths": []})
                info["paths"].append(path)
            return
        if isinstance(value, type):
            for name, child in _class_data_attributes(value, class_fields):
                visit(child, f"{path}.{name}")
        elif isinstance(value, Mapping):
            for i, (key, child) in enumerate(value.items()):
                label = repr(key) if isinstance(key, (str, int)) else f"item {i}"
                visit(key, f"{path}.keys[{label}]")
                visit(child, f"{path}[{label}]")
        elif isinstance(value, (tuple, list, set, frozenset, deque)):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")
        elif isinstance(value, nn.Module):
            for name, child in _module_attributes(value):
                visit(child, f"{path}.{name}")
        elif inspect.isgenerator(value):
            for name, child in inspect.getgeneratorlocals(value).items():
                visit(child, f"{path}.generator_locals.{name}")
        elif isinstance(value, MethodType):
            visit(value.__self__, f"{path}.__self__")
            visit(value.__func__, f"{path}.__func__")
        elif isinstance(value, FunctionType):
            for name, cell in zip(value.__code__.co_freevars, value.__closure__ or ()):
                if hasattr(cell, "cell_contents"):
                    visit(cell.cell_contents, f"{path}.closure.{name}")
            visit(value.__defaults__, f"{path}.__defaults__")
            visit(value.__kwdefaults__, f"{path}.__kwdefaults__")
        elif isinstance(value, partial):
            visit(value.func, f"{path}.func")
            visit(value.args, f"{path}.args")
            visit(value.keywords, f"{path}.keywords")
        else:
            if hasattr(value, "__dict__"):
                visit(vars(value), f"{path}.__dict__")
            visit(type(value), f"{path}.__class__")
            for cls in type(value).__mro__:
                slots = cls.__dict__.get("__slots__", ())
                for slot in (slots,) if isinstance(slots, str) else slots:
                    slot = f"_{cls.__name__.lstrip('_')}{slot}" if slot.startswith("__") and not slot.endswith("__") else slot
                    if hasattr(value, slot):
                        visit(getattr(value, slot), f"{path}.{slot}")

    for path, root in roots:
        visit(root, path)
    return found


@torch.inference_mode()
def audit_stream(model, features: Tensor, *, cap_bytes: int | None = None, injection=None,
                 fail_on_cap: bool = False, trace: bool = False, measure_training: bool = True) -> dict:
    """Audit persistent state, including private attributes and suspended stream locals.

    Cap is in bytes per example per layer. Reported storage is for the actual batch.
    Time covers the instrumented token loop. Training-forward counts use the sequence path.
    """
    from .super_operator import StateCapExceeded

    model._check_input(features, 3)
    n, length, _ = features.shape
    if cap_bytes is not None and (type(cap_bytes) is not int or cap_bytes < 1):
        raise ValueError("cap_bytes must be a positive integer")
    cap = n * (cap_bytes or model.config.cap_bytes(features.element_size()))
    expected_weights = {p.untyped_storage()._cdata for p in model.parameters()}
    ledger = _FlopLedger()
    stream = model.stream(injection=injection)
    peaks = [0] * len(model.layers)
    peak_total = 0
    peak_inventory = [[] for _ in model.layers]
    timeline = []
    first_breach = None
    next(stream)
    start = perf_counter()
    try:
        for t in range(length):
            token = features[:, t].clone(memory_format=torch.contiguous_format)
            with ledger:
                stream.send(token)
            locals_now = dict(inspect.getgeneratorlocals(stream))
            states = locals_now.pop("layer_states")
            local_cache = locals_now.pop("local_cache")
            invalid_layers = set(local_cache).difference(range(len(states)))
            if invalid_layers:
                raise ValueError(f"injected local cache has unknown layers {invalid_layers}")
            locals_now.pop("self")
            locals_now.pop("injection")  # The test driver resides outside model state.
            class_fields = {}
            observed = []
            sizes = []
            for i, (layer, state) in enumerate(zip(model.layers, states, strict=True)):
                roots = [(f"layer[{i}].state", state), (f"layer[{i}].module", layer),
                         (f"layer[{i}].local_cache", local_cache.get(i))]
                if i == 0:
                    roots.extend((f"model.{name}", value) for name, value in _module_attributes(model, root=True))
                    roots.extend((f"model.layers.{name}", value) for name, value in
                                 _module_attributes(model.layers, layer_list=True))
                    roots.append(("stream.locals", locals_now))
                inventory = _storage_graph(roots, expected_weights, class_fields)
                observed.append(inventory)
                size = sum(row["bytes"] for row in inventory.values())
                sizes.append(size)
                if size > peaks[i]:
                    peaks[i] = size
                    peak_inventory[i] = list(inventory.values())
                if size > cap and first_breach is None:
                    first_breach = {"token": t + 1, "layer": i, "bytes": size, "cap_bytes": cap}
                    if fail_on_cap:
                        raise StateCapExceeded(f"token {t + 1}, layer {i} retained {size} bytes with a cap of {cap}")
            distinct = {key: row["bytes"] for layer in observed for key, row in layer.items()}
            total = sum(distinct.values())
            peak_total = max(peak_total, total)
            if trace:
                timeline.append({"layer_bytes": sizes, "total_bytes": total})
            del roots, state, states, local_cache, locals_now, class_fields, token
    finally:
        stream.close()
    wall = perf_counter() - start
    training_ledger = evidence_ledger = None
    if measure_training:
        training_ledger = _FlopLedger()
        with training_ledger:
            model(features)
        if all(layer.dynamic for layer in model.layers):
            evidence_ledger = _FlopLedger()
            with evidence_ledger:
                model(features, return_evidence=True)
    return {"length": length, "batch": n, "bounded_model": model.bounded,
            "cap_bytes": cap, "cap_bytes_per_example": cap // n, "within_cap": first_breach is None,
            "first_cap_breach": first_breach, "peak_layer_bytes": peaks, "peak_total_bytes": peak_total,
            "peak_layer_storage": peak_inventory, "inference_flops": ledger.total,
            "inference_flops_per_token": ledger.total / (n * length), "inference_ops": ledger.counts,
            "training_forward_flops": training_ledger.total if training_ledger is not None else None,
            "training_forward_ops": training_ledger.counts if training_ledger is not None else None,
            "training_evidence_forward_flops": evidence_ledger.total if evidence_ledger is not None else None,
            "instrumented_stream_seconds": wall,
            "state_scope": "unique live tensor backing storage between token calls from eager model instances, raw class data and suspended stream locals; model parameter storage excluded",
            "flop_scope": "logical arithmetic from executed forward ATen ops and shapes; FMA counts as two, special scalar functions as one; excludes backward, optimizer, copies and comparisons",
            **({"state_by_token": timeline} if trace else {})}


def _tensors(value):
    if isinstance(value, Tensor):
        yield value
    else:
        for child in value:
            yield from _tensors(child)


@torch.inference_mode()
def check_stream_equivalence(model, features: Tensor, *, atol: float = 1e-5, rtol: float = 1e-5) -> dict:
    def compare(actual, expected):
        pairs = list(zip(_tensors(actual), _tensors(expected), strict=True))
        return (all(torch.allclose(a, b, atol=atol, rtol=rtol) for a, b in pairs),
                max((a - b).abs().max().item() for a, b in pairs))

    length = features.shape[1]
    if length == 0:
        raise ValueError("stream equivalence requires nonempty features")
    full, _ = model.sequence_state(features)
    expected = tuple(_tensors(full))
    points = set((1, max(1, length // 2), length))
    state = None
    seen = [[] for _ in expected]
    logits_ok, state_ok, causal_ok = True, True, True
    max_logit_error, max_state_error, max_causal_error = 0.0, 0.0, 0.0
    for t in range(length):
        logits, state = model.step(features[:, t].clone(memory_format=torch.contiguous_format), state)
        for group, logit in zip(seen, _tensors(logits), strict=True):
            group.append(logit)
        prefix_len = t + 1
        if prefix_len in points:
            prefix_logits, prefix_state = model.sequence_state(features[:, :prefix_len])
            ok, error = compare(state, prefix_state)
            state_ok, max_state_error = state_ok and ok, max(max_state_error, error)
            ok, error = compare(prefix_logits, tuple(head[:, :prefix_len] for head in expected))
            causal_ok, max_causal_error = causal_ok and ok, max(max_causal_error, error)
    ok, error = compare(tuple(torch.stack(group, dim=1) for group in seen), expected)
    logits_ok, max_logit_error = logits_ok and ok, max(max_logit_error, error)
    return {"passed": logits_ok and state_ok and causal_ok, "logits_match": logits_ok, "state_match": state_ok,
            "causal_prefix_match": causal_ok, "max_logit_error": max_logit_error, "max_state_error": max_state_error,
            "max_causal_error": max_causal_error, "prefix_lengths": sorted(points), "atol": atol, "rtol": rtol}


def parameter_activity(model, features: Tensor, *, threshold: float = 1e-12) -> dict:
    """Probe each trainable scalar using a position-sensitive loss on real logits."""
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("parameter activity requires trainable parameters")
    with torch.enable_grad():
        logits = tuple(_tensors(model(features)))
        probes = []
        for i, head in enumerate(logits):
            index = torch.arange(head.numel(), device=head.device, dtype=head.dtype).reshape_as(head)
            probes.append((head * torch.sin(0.713 * index + i + 0.37)).sum())
        grads = torch.autograd.grad(sum(probes), [p for _, p in parameters], allow_unused=True)
    rows = {}
    for (name, parameter), grad in zip(parameters, grads, strict=True):
        active = 0 if grad is None else int((torch.isfinite(grad) & (grad.abs() > threshold)).sum().item())
        rows[name] = {"parameters": parameter.numel(), "active": active}
    total = sum(row["parameters"] for row in rows.values())
    active = sum(row["active"] for row in rows.values())
    return {"passed": total == active, "trainable_parameters": total, "active_parameters": active,
            "inactive_parameters": total - active, "threshold": threshold, "by_parameter": rows}
