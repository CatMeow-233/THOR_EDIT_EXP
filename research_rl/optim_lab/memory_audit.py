"""Audit persistent Torch tensor storage reachable from an optimizer."""

import ctypes
import hashlib
import json
import math
import weakref
from collections import ChainMap, OrderedDict, defaultdict, deque
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from functools import lru_cache, partial
from gc import get_referents
from inspect import getattr_static
from numbers import Integral
from types import (
    AsyncGeneratorType, BuiltinFunctionType, CellType, CodeType, CoroutineType,
    FrameType, FunctionType, GeneratorType, MethodType, MethodWrapperType, ModuleType, TracebackType,
)

import torch
from torch import nn


_OPTIMIZER_HOOKS = frozenset({
    "_optimizer_step_pre_hooks", "_optimizer_step_post_hooks",
    "_optimizer_state_dict_pre_hooks", "_optimizer_state_dict_post_hooks",
    "_optimizer_load_state_dict_pre_hooks", "_optimizer_load_state_dict_post_hooks",
})
_MODULE_HOOKS = frozenset({
    "_backward_pre_hooks", "_backward_hooks", "_forward_hooks", "_forward_pre_hooks",
    "_state_dict_hooks", "_state_dict_pre_hooks", "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
})
_STORAGE_TYPES = (torch.UntypedStorage, torch.storage.TypedStorage)
_LEAF_TYPES = (str, bytes, bytearray, memoryview, int, float, complex, range, type(None))
_LEAF_BASES = (type, ModuleType, CodeType, FrameType, TracebackType, weakref.ReferenceType)
_SEQUENCE_TYPES = (tuple, list, set, frozenset, deque)
_PLAIN_TENSORS = (torch.Tensor, nn.Parameter)
_TENSOR_INSTANCE_DICT = torch.Tensor.__dict__["__dict__"]
_HOOK_REGISTRY = "registry"
_HOOK_CAPTURE = "capture"


def _parameter_entries(source):
    if isinstance(source, torch.Tensor):
        source = (source,)
    elif isinstance(source, nn.Module):
        source = source.named_parameters()
    elif isinstance(source, Mapping):
        source = source.items()
    entries = {}
    for index, item in enumerate(source):
        name, tensor = (f"p{index}", item) if isinstance(item, torch.Tensor) else item
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("Expected parameters or (name, parameter) pairs")
        entries.setdefault(id(tensor), (name, tensor))
    return entries


def _group_entries(optimizer):
    for group in getattr(optimizer, "param_groups", ()):
        names = group.get("param_names")
        for index, parameter in enumerate(group["params"]):
            yield (names[index], parameter) if names else parameter


def _tensor_reads(tensor):
    return nullcontext() if type(tensor) in _PLAIN_TENSORS else torch._C.DisableTorchFunctionSubclass()


def _materialized_gradient(tensor):
    # Access existing autograd metadata directly. Reading grad on an ordinary
    # non-leaf can emit a warning and will not reveal a stored gradient.
    with _tensor_reads(tensor):
        if torch.Tensor.is_leaf.__get__(tensor) or torch.Tensor.retains_grad.__get__(tensor):
            return torch.Tensor.grad.__get__(tensor)
    return None


def _storage_parts(tensor):
    """Expose real backing storages, including the index arrays of sparse tensors."""
    with _tensor_reads(tensor):
        layout = torch.Tensor.layout.__get__(tensor)
        if layout == torch.strided:
            yield "", torch.Tensor.untyped_storage(tensor)
        elif layout == torch.sparse_coo:
            yield "._indices", torch.Tensor._indices(tensor).untyped_storage()
            yield "._values", torch.Tensor._values(tensor).untyped_storage()
        elif layout in (torch.sparse_csr, torch.sparse_bsr):
            yield ".crow_indices", torch.Tensor.crow_indices(tensor).untyped_storage()
            yield ".col_indices", torch.Tensor.col_indices(tensor).untyped_storage()
            yield ".values", torch.Tensor.values(tensor).untyped_storage()
        elif layout in (torch.sparse_csc, torch.sparse_bsc):
            yield ".ccol_indices", torch.Tensor.ccol_indices(tensor).untyped_storage()
            yield ".row_indices", torch.Tensor.row_indices(tensor).untyped_storage()
            yield ".values", torch.Tensor.values(tensor).untyped_storage()
        else:
            raise ValueError(f"Unrecognized tensor layout {layout}")


def _storage_details(storage):
    if isinstance(storage, torch.storage.TypedStorage):
        storage = storage.untyped()
    device = str(storage.device)
    if storage.device.type == "meta":
        raise ValueError("Meta storage has no materialized backing allocation")
    size = storage.nbytes()
    pointer = storage.data_ptr() if size else 0
    # Separate wrappers around an identical physical range can have distinct
    # storage handles. Keep a handle only when the backend has no actual pointer.
    identity = (device, pointer, size) if pointer else (device, 0, storage._cdata)
    return identity, device, size


def _key_label(key, index, names):
    if isinstance(key, torch.Tensor):
        return repr(names[id(key)]) if id(key) in names else f"<tensor {index}>"
    if type(key) in (str, int, bool, type(None)):
        return repr(key)
    return f"<{type(key).__name__} {index}>"


def _attribute_leaf(value):
    return type(value) in _LEAF_TYPES or isinstance(value, _LEAF_BASES)


def _items(value):
    if isinstance(value, OrderedDict):
        return OrderedDict.items(value)
    if isinstance(value, dict):
        return dict.items(value)
    return value.items()


def _mapping_items(value, path, names):
    for index, (key, child) in enumerate(_items(value)):
        label = _key_label(key, index, names)
        yield f"{path}.<key {label}>", key
        yield f"{path}[{label}]", child


def _children(value, path, names, optimizer_root, *, hook_capture):
    # ChainMap.map storage is part of the hierarchy, including entries shadowed
    # by an earlier map. Ordinary Mapping keys can also own tensor storage.
    if isinstance(value, Mapping) and not isinstance(value, ChainMap):
        yield from _mapping_items(value, path, names)
        if isinstance(value, defaultdict):
            yield f"{path}.default_factory", defaultdict.default_factory.__get__(value)
    elif isinstance(value, _SEQUENCE_TYPES):
        base = next(cls for cls in _SEQUENCE_TYPES if isinstance(value, cls))
        for index, child in enumerate(base.__iter__(value)):
            yield f"{path}[{index}]", child
    if isinstance(value, partial):
        yield f"{path}.args", value.args
        yield f"{path}.keywords", value.keywords
        yield f"{path}.func", value.func
    elif isinstance(value, MethodType):
        yield f"{path}.__self__", value.__self__
        yield f"{path}.__func__", value.__func__
    elif isinstance(value, (BuiltinFunctionType, MethodWrapperType)):
        if value.__self__ is not None and not isinstance(value.__self__, ModuleType):
            yield f"{path}.__self__", value.__self__
    elif isinstance(value, FunctionType):
        yield f"{path}.__defaults__", value.__defaults__
        yield f"{path}.__kwdefaults__", value.__kwdefaults__
        for name, cell in zip(value.__code__.co_freevars, value.__closure__ or ()):
            yield f"{path}.<closure {name}>", cell
    elif isinstance(value, CellType):
        try:
            yield f"{path}.cell_contents", value.cell_contents
        except ValueError:
            pass  # An empty Python closure cell.
    elif hook_capture and callable(value):
        call = getattr_static(type(value), "__call__", None)
        if isinstance(call, (classmethod, staticmethod)):
            call = call.__func__
        if not isinstance(call, FunctionType):
            raise TypeError(f"Cannot inspect the callable state of {type(value).__qualname__}")
        yield f"{path}.__call__", call
    elif hook_capture and isinstance(value, (GeneratorType, CoroutineType, AsyncGeneratorType)):
        raise TypeError(f"Cannot inspect the suspended state of {type(value).__qualname__}")
    elif hook_capture and isinstance(value, Iterator):
        # Built-in iterators can own a container without exposing an instance attribute.
        for index, child in enumerate(get_referents(value)):
            yield f"{path}.<iterator reference {index}>", child

    # Inspect instance attributes, then slots, without invoking arbitrary
    # properties. Torch-compatible wrappers may expose state/groups as properties.
    try:
        attributes = (
            _TENSOR_INSTANCE_DICT.__get__(value) if isinstance(value, torch.Tensor)
            else object.__getattribute__(value, "__dict__")
        )
    except AttributeError:
        attributes = {}
    is_optimizer = optimizer_root or isinstance(value, torch.optim.Optimizer)
    inspected = set()
    if is_optimizer:
        for name in ("state", "param_groups"):
            child = getattr(value, name, None)
            if child is not None:
                yield f"{path}.{name}", child
                inspected.add(name)
    for name, child in attributes.items():
        if name not in inspected:
            yield f"{path}.{name}", child
            inspected.add(name)
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{cls.__name__.lstrip('_')}{name}"
            if name not in inspected and name not in {"__dict__", "__weakref__"}:
                descriptor = cls.__dict__.get(name)
                if descriptor is not None:
                    try:
                        child = descriptor.__get__(value, type(value))
                    except AttributeError:
                        continue  # An unset slot.
                    yield f"{path}.{name}", child


def _walk(root, path, names, optimizer_root=False, *, group_ids=None, errors=None, hook_paths=None,
          gradient_exclusions=None):
    stack = [(path, root, optimizer_root, None)]
    seen = {}
    while stack:
        current_path, value, optimizer_root, hook_mode = stack.pop()
        is_tensor = isinstance(value, torch.Tensor)
        if is_tensor or isinstance(value, _STORAGE_TYPES):
            yield current_path, value
        key = (id(value), hook_mode)
        if hook_mode == _HOOK_CAPTURE and isinstance(value, (FrameType, TracebackType)):
            if errors is not None:
                errors.append({"path": current_path, "error": "Captured runtime frame is outside the scan scope"})
            continue
        if key in seen or (_attribute_leaf(value) and hook_mode != _HOOK_REGISTRY):
            continue
        # Retain references so temporary values from properties cannot reuse ids.
        seen[key] = value
        children = []
        try:
            if hook_mode == _HOOK_REGISTRY:
                if value is None:
                    continue  # Optional module hook registries can be unset.
                if not isinstance(value, Mapping):
                    raise TypeError("Registered hook storage is not a mapping")
                for index, (hook_id, hook) in enumerate(_items(value)):
                    hook_path = f"{current_path}[{_key_label(hook_id, index, names)}]"
                    if hook_paths is not None:
                        hook_paths.append(hook_path)
                    if not callable(hook) or _attribute_leaf(hook):
                        if errors is not None:
                            errors.append({"path": hook_path, "error": "Registered hook is not an inspectable callable"})
                        continue
                    children.append((hook_path, hook, False, _HOOK_CAPTURE))
            else:
                if is_tensor:
                    if gradient_exclusions is not None and id(value) not in gradient_exclusions:
                        gradient = _materialized_gradient(value)
                        if gradient is not None:
                            children.append((f"{current_path}.grad", gradient, False, hook_mode))
                    if type(value) in _PLAIN_TENSORS and not _TENSOR_INSTANCE_DICT.__get__(value):
                        stack.extend(reversed(children))
                        continue
                is_optimizer = optimizer_root or isinstance(value, torch.optim.Optimizer)
                registered = _OPTIMIZER_HOOKS if is_optimizer else _MODULE_HOOKS if isinstance(value, nn.Module) else ()
                if group_ids is not None and is_optimizer:
                    group_ids.update(_parameter_entries(_group_entries(value)))
                registries = {f"{current_path}.{name}" for name in registered}
                for child_path, child in _children(
                    value, current_path, names, optimizer_root, hook_capture=hook_mode == _HOOK_CAPTURE,
                ):
                    mode = hook_mode
                    if child_path in registries:
                        mode = _HOOK_REGISTRY
                    elif isinstance(value, defaultdict) and child_path == f"{current_path}.default_factory":
                        mode = _HOOK_CAPTURE
                    children.append((child_path, child, False, mode))
        except Exception as exc:
            if errors is not None:
                errors.append({"path": current_path, "error": f"{type(exc).__name__}: {exc}"})
        stack.extend(reversed(children))


def scan_tensor_allocations(root, *, root_path="root", exclude_tensors=(), parameter_names=None):
    """Return per-storage bytes and paths without serializing or moving tensors.

    `exclude_tensors` is for caller-owned native weights and gradients, selected
    by identity in `audit_optimizer`. Views of those allocations remain excluded.
    Local registered callbacks are included through instance-owned references.
    Existing gradients of optimizer-owned tensors count as additional storage.
    Function globals, executable code and class attributes stay out of the scan.
    """
    excluded = set()
    gradient_exclusions = set()
    errors = []
    for tensor in exclude_tensors:
        gradient_exclusions.add(id(tensor))
        try:
            excluded.update(_storage_details(storage)[0] for _, storage in _storage_parts(tensor))
        except Exception as exc:
            errors.append({"path": "<native parameter or gradient>", "error": str(exc)})

    by_storage = {}
    excluded_paths = set()
    hook_paths = []
    for path, value in _walk(
        root, root_path, parameter_names or {}, root_path == "optimizer", errors=errors, hook_paths=hook_paths,
        gradient_exclusions=gradient_exclusions,
    ):
        try:
            if isinstance(value, torch.Tensor):
                parts = _storage_parts(value)
                with _tensor_reads(value):
                    shape = list(torch.Tensor.shape.__get__(value))
                    dtype = str(torch.Tensor.dtype.__get__(value))
            else:
                parts = (("", value),)
                shape, dtype = None, None
            for suffix, storage in parts:
                part_path = f"{path}{suffix}"
                key, device, size = _storage_details(storage)
                if key in excluded:
                    excluded_paths.add(part_path)
                    continue
                row = by_storage.setdefault(key, {
                    "path": part_path, "paths": [], "nbytes": size, "storage_nbytes": size,
                    "device": device, "shape": shape, "dtype": dtype,
                })
                row["paths"].append(part_path)
        except Exception as exc:
            errors.append({"path": path, "error": str(exc)})

    allocations = list(by_storage.values())
    return {
        "status": "incomplete" if errors else "ok",
        "allocations": allocations,
        "tensor_paths": sorted({path for row in allocations for path in row["paths"]}),
        "excluded_tensor_paths": sorted(excluded_paths),
        "registered_hook_paths": sorted(hook_paths),
        "measured_storage_bytes": sum(row["nbytes"] for row in allocations),
        "scan_errors": errors,
    }


def check_budget(actual, baseline, limit=0.5):
    """Compare measured optimizer storage bytes with a positive measured reference."""
    limit = float(limit)
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("Budget limit must be finite and nonnegative")
    for label, count in (("actual", actual), ("baseline", baseline)):
        if count is not None and (isinstance(count, bool) or not isinstance(count, Integral) or count < 0):
            raise ValueError(f"{label} must be a nonnegative integer byte count or None")
    actual = int(actual) if actual is not None else None
    baseline = int(baseline) if baseline is not None else None
    ratio = actual / baseline if actual is not None and baseline else None
    passed = ratio <= limit if ratio is not None else None
    return {
        "status": "not_measured" if passed is None else "passed" if passed else "failed",
        "passed": passed, "actual_bytes": actual, "reference_bytes": baseline,
        "ratio": ratio, "limit": limit,
    }


def audit_optimizer(optimizer, parameters=None, *, reference_bytes=None):
    """Measure optimizer storage after real steps; pass native model parameters explicitly.

    When omitted, native Parameters are inferred from the root param groups.
    Supplying the model or its parameters disambiguates shadow Parameters and
    supports wrappers that expose only their own private proxy param groups.
    Only native Parameters in an optimizer's groups and their gradients are excluded.
    """
    root_entries = _parameter_entries(_group_entries(optimizer))
    entries = root_entries if parameters is None else _parameter_entries(parameters)
    names = {key: name for key, (name, _) in entries.items()}
    group_ids = set(root_entries)
    if not entries.keys() <= group_ids:
        # A wrapper can expose a subset of the optimizer groups at its root.
        for _ in _walk(optimizer, "optimizer", names, optimizer_root=True, group_ids=group_ids):
            pass
    native = []
    for key, (_, parameter) in entries.items():
        if key in group_ids and isinstance(parameter, nn.Parameter):
            native.append(parameter)
            gradient = _materialized_gradient(parameter)
            if gradient is not None:
                native.append(gradient)
    scan = scan_tensor_allocations(
        optimizer, root_path="optimizer", exclude_tensors=native,
        parameter_names=names,
    )
    complete = scan["status"] == "ok"
    actual = scan["measured_storage_bytes"] if complete else None
    count = sum(parameter.numel() for _, parameter in entries.values())
    budget = check_budget(actual, reference_bytes)
    return {
        **scan,
        "actual_optimizer_state_bytes": actual,
        "parameter_count": count,
        "parameter_source": "root_param_groups" if parameters is None else "explicit",
        "bytes_per_param": actual / count if actual is not None and count else None,
        "ratio_vs_adamw_fp32": budget["ratio"],
        "reference_bytes": budget["reference_bytes"],
        "gates": {
            "complete_scan": {"status": "passed" if complete else "failed", "passed": complete},
            "memory_budget": budget,
        },
    }


def fingerprint_tensors(root, *, frozen_only=False):
    """Hash exact tensor values, including frozen auxiliary Parameters and buffers."""
    entries = []
    errors = []
    for path, value in _walk(root, "root", {}, errors=errors):
        if not isinstance(value, torch.Tensor) or (frozen_only and value.requires_grad):
            continue
        try:
            if value.layout != torch.strided or value.device.type == "meta" or value.is_quantized:
                raise ValueError("Fingerprint requires a materialized, dense, unquantized tensor")
            tensor = value.detach().resolve_conj().resolve_neg().cpu().contiguous()
            length = tensor.numel() * tensor.element_size()
            data = ctypes.string_at(tensor.data_ptr(), length) if length else b""
            entries.append({
                "path": path, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
                "sha256": hashlib.sha256(data).hexdigest(),
            })
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            errors.append({"path": path, "error": str(exc)})
    entries.sort(key=lambda entry: entry["path"])
    content = json.dumps(entries, ensure_ascii=True, sort_keys=True).encode()
    return {
        "status": "incomplete" if errors else "ok",
        "sha256": None if errors else hashlib.sha256(content).hexdigest(),
        "tensor_count": len(entries), "tensors": entries, "scan_errors": errors,
    }


def _registered_hook_regression(optimizer, model, reference, clean):
    def closure_holding(cache):
        def callback(*_args):
            assert cache

        return callback

    clones = [parameter.detach().clone() for parameter in model.parameters()]
    handle = optimizer.register_step_pre_hook(closure_holding(clones))
    with_clone = audit_optimizer(optimizer, model, reference_bytes=reference)
    handle.remove()

    backing = model.weight.new_zeros(16)
    aliases = [backing[::2], model.weight.detach(), model.weight.grad.view(-1), iter([backing[3:5]])]
    aliases.append(aliases)

    class BoundHook:
        __slots__ = ("items",)

        def __init__(self, items):
            self.items = items

        def callback(self, _optimizer, _args, _kwargs, positional=backing[:1], *, keyword=backing[1:3]):
            assert self.items and positional.numel() and keyword.numel()

    owner = BoundHook(aliases)
    post = optimizer.register_step_post_hook(partial(owner.callback, keyword=backing[4:8]))
    pre = optimizer.register_step_pre_hook(closure_holding([backing[9:]]))
    with_aliases = audit_optimizer(optimizer, model, reference_bytes=reference)
    pre.remove()
    post.remove()
    restored = audit_optimizer(optimizer, model, reference_bytes=reference)

    @lru_cache(maxsize=1)
    def opaque_callback(*_args):
        return None

    handle = optimizer.register_step_pre_hook(opaque_callback)
    opaque = audit_optimizer(optimizer, model, reference_bytes=reference)
    handle.remove()

    clone_bytes = sum(tensor.untyped_storage().nbytes() for tensor in clones)
    clone_total = with_clone["actual_optimizer_state_bytes"]
    aliased_total = with_aliases["actual_optimizer_state_bytes"]
    clean_total = clean["actual_optimizer_state_bytes"]
    alias_paths = with_aliases["tensor_paths"]
    return {
        "clone_bytes": clone_bytes,
        "with_clone": with_clone,
        "with_aliases": with_aliases,
        "after_remove_bytes": restored["actual_optimizer_state_bytes"],
        "opaque": opaque,
        "gates": {
            "registered_hook_clone_rejected": (
                clean_total is not None and clone_total == clean_total + clone_bytes
                and with_clone["gates"]["memory_budget"]["passed"] is False
                and len(with_clone["registered_hook_paths"]) == 1
            ),
            "hook_aliases_cycles_and_native_storage": (
                clean_total is not None and aliased_total == clean_total + backing.untyped_storage().nbytes()
                and with_aliases["gates"]["memory_budget"]["passed"] is True
                and len(with_aliases["registered_hook_paths"]) == 2
                and all(any(marker in path for path in alias_paths) for marker in (
                    ".__self__.items", ".__defaults__", ".__kwdefaults__", ".keywords", ".<closure cache>",
                    ".<iterator reference ",
                ))
                and sum(".__self__.items" in path for path in with_aliases["excluded_tensor_paths"]) == 2
                and not restored["registered_hook_paths"]
                and restored["actual_optimizer_state_bytes"] == clean_total
            ),
            "opaque_registered_hook_fails_scan": (
                opaque["status"] == "incomplete"
                and opaque["actual_optimizer_state_bytes"] is None
                and opaque["gates"]["complete_scan"]["passed"] is False
                and opaque["gates"]["memory_budget"]["passed"] is None
                and any(error["path"] in opaque["registered_hook_paths"] for error in opaque["scan_errors"])
            ),
        },
    }


def _private_state_regression(optimizer, model, reference, clean):
    def make_factory(cache):
        def factory():
            return cache

        return factory

    clones = [parameter.detach().clone() for parameter in model.parameters()]
    mapping = defaultdict(make_factory(clones))
    optimizer._private_factory_regression = mapping
    with_factory = audit_optimizer(optimizer, model, reference_bytes=reference)
    del optimizer._private_factory_regression

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        predictor = nn.Linear(45, 45)
    predictor.to(model.weight.device)
    predictor(model.weight.new_ones((2, 45))).square().mean().backward()
    optimizer.state[model.weight]["private_predictor_regression"] = {
        "predictor": predictor, "optimizer": optimizer, "canonical_gradient": model.weight.grad.view(-1),
    }
    with_gradients = audit_optimizer(optimizer, model, reference_bytes=reference)
    del optimizer.state[model.weight]["private_predictor_regression"]

    clone_bytes = sum(tensor.untyped_storage().nbytes() for tensor in clones)
    private_weights = sum(parameter.untyped_storage().nbytes() for parameter in predictor.parameters())
    private_gradients = sum(parameter.grad.untyped_storage().nbytes() for parameter in predictor.parameters())
    clean_bytes = clean["actual_optimizer_state_bytes"]
    return {
        "with_factory": with_factory,
        "factory_clone_bytes": clone_bytes,
        "with_gradients": with_gradients,
        "private_weight_bytes": private_weights,
        "private_gradient_bytes": private_gradients,
        "gates": {
            "defaultdict_factory_clone_rejected": (
                clean_bytes is not None and with_factory["actual_optimizer_state_bytes"] == clean_bytes + clone_bytes
                and with_factory["gates"]["memory_budget"]["passed"] is False
                and any(".default_factory.<closure cache>" in path for path in with_factory["tensor_paths"])
                and not mapping
            ),
            "private_predictor_gradients_rejected": (
                clean_bytes is not None and private_gradients > 0
                and with_gradients["actual_optimizer_state_bytes"] == clean_bytes + private_weights + private_gradients
                and with_gradients["gates"]["memory_budget"]["passed"] is False
                and sum(path.endswith(".grad") for path in with_gradients["tensor_paths"]) == 2
                and any("canonical_gradient" in path for path in with_gradients["excluded_tensor_paths"])
            ),
        },
    }


def run_memory_audit_regression(device="cpu"):
    """Exercise materialized state, a same-method negative case, aliases and bit flips."""
    from .baselines import build_baseline
    from .pretrain_opt import PretrainLowmemOptimizer

    device = torch.device(device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        return {"status": "not_measured", "device": str(device), "reason": "MPS is unavailable"}

    def trained(factory):
        # Fork just the CPU generator; copies to MPS are deterministic.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = nn.Linear(64, 64)
        model.to(device)
        optimizer = factory(model)
        features = torch.ones((2, 64), device=device)
        model(features).square().mean().backward()
        optimizer.step()
        return model, optimizer

    def adafactor(model):
        return build_baseline("adafactor_factored", model, 0.01)

    def pretrain_candidate(model):
        return PretrainLowmemOptimizer(model.parameters(), lr=0.01)

    ref_model, ref_optimizer = trained(lambda model: build_baseline("adamw_fp32", model, 0.01))
    reference = audit_optimizer(ref_optimizer, ref_model)["actual_optimizer_state_bytes"]
    clean_model, clean_optimizer = trained(adafactor)
    probe_model, probe_optimizer = trained(adafactor)
    clean = audit_optimizer(clean_optimizer, clean_model, reference_bytes=reference)
    hooks = _registered_hook_regression(clean_optimizer, clean_model, reference, clean)
    private_state = _private_state_regression(clean_optimizer, clean_model, reference, clean)
    before = audit_optimizer(probe_optimizer, probe_model, reference_bytes=reference)
    backing = torch.zeros_like(probe_model.weight)
    probe_optimizer._secret_cache = backing
    hidden = audit_optimizer(probe_optimizer, probe_model, reference_bytes=reference)

    model, optimizer = trained(pretrain_candidate)
    attacked_model, attacked_optimizer = trained(pretrain_candidate)
    candidate_clean = audit_optimizer(optimizer, model, reference_bytes=reference)
    candidate_before = audit_optimizer(attacked_optimizer, attacked_model, reference_bytes=reference)
    attacked_optimizer._secret_cache = torch.zeros_like(attacked_model.weight)
    candidate_hidden = audit_optimizer(attacked_optimizer, attacked_model, reference_bytes=reference)

    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("coefficients", torch.zeros(8, device=device, dtype=torch.int32))
            self.shadow = nn.Parameter(torch.ones(5, device=device), requires_grad=False)

    class Slots:
        __slots__ = ("__predictor", "aliases", "partial_view")

        def __init__(self, predictor):
            self.__predictor = predictor
            self.aliases = [self, predictor.coefficients[1:], predictor.coefficients[:4]]
            self.partial_view = torch.zeros(32, device=device, dtype=torch.float32)[::4]

    predictor = Predictor()
    slots = Slots(predictor)
    clean_optimizer._regression_aux = slots
    clean_optimizer._native_alias = clean_model.weight.detach().view(-1)
    with_aliases = audit_optimizer(clean_optimizer, clean_model, reference_bytes=reference)
    before_fingerprint = fingerprint_tensors(predictor, frozen_only=True)
    predictor.coefficients[0].bitwise_xor_(1)
    after_fingerprint = fingerprint_tensors(predictor, frozen_only=True)

    expected_cache_bytes = backing.untyped_storage().nbytes()

    def required_bytes(audit):
        return audit["actual_optimizer_state_bytes"] or 0

    gates = {
        "equal_adafactor_controls": 0 < required_bytes(before) == required_bytes(clean),
        "clean_adafactor_budget": clean["gates"]["memory_budget"]["passed"] is True,
        "secret_cache_rejected": hidden["gates"]["memory_budget"]["passed"] is False and (
            required_bytes(hidden) - required_bytes(before) == expected_cache_bytes
        ) and "optimizer._secret_cache" in hidden["tensor_paths"],
        "pretrain_candidate_secret_cache_rejected": (
            0 < required_bytes(candidate_clean) == required_bytes(candidate_before)
            and candidate_clean["gates"]["memory_budget"]["passed"] is True
            and candidate_hidden["gates"]["memory_budget"]["passed"] is False
            and required_bytes(candidate_hidden) - required_bytes(candidate_before) == expected_cache_bytes
            and "optimizer._secret_cache" in candidate_hidden["tensor_paths"]
        ),
        "slots_module_aliases_and_cycles": (
            required_bytes(with_aliases) - required_bytes(clean) == (8 + 5 + 32) * 4
        ) and "optimizer._native_alias" in with_aliases["excluded_tensor_paths"],
        "one_bit_change": before_fingerprint["status"] == after_fingerprint["status"] == "ok" and (
            before_fingerprint["sha256"] != after_fingerprint["sha256"]
        ),
        **hooks["gates"],
        **private_state["gates"],
    }
    return {
        "status": "passed" if all(gates.values()) else "failed",
        "device": str(device), "reference_bytes": reference, "clean": clean, "hidden": hidden,
        "pretrain_candidate": {"name": "pretrain_lowmem_skeleton_only", "clean": candidate_clean, "hidden": candidate_hidden},
        "registered_hook_regression": hooks,
        "private_state_regression": private_state,
        "with_aliases": with_aliases, "fingerprints": [before_fingerprint, after_fingerprint],
        "gates": gates,
    }
