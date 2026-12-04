"""Persistent optimizer storage ledgers and offline Qwen layer-0 probes."""

import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from research_rl.optim_lab.memory_audit import _storage_details, _storage_parts, _walk, scan_tensor_allocations

from .tri_hybrid_opt import OPTIMIZER_NAMES, TriHybridOpt, _axis_names, _matrix_shape, make_optimizer


_TENSOR_CONTROLS = {"step", "RMS"}
_LAYER_PREFIX = "model.language_model.layers.0."


def _storage_sizes(tensors):
    sizes = {}
    for tensor in tensors:
        for _, storage in _storage_parts(tensor):
            key, _, size = _storage_details(storage)
            sizes[key] = size
    return sizes


def _python_control_bytes(optimizer):
    """Count shallow object sizes recursively for algorithm control containers.

    The payload scanner separately counts PyTorch backing storage. Python
    controls include container capacity and scalar objects by identity. Tensor
    wrapper headers, framework hook machinery and name strings are excluded.
    """
    seen = set()
    stack = [optimizer.state, optimizer.defaults, optimizer.param_groups]
    stack.extend(
        value for key, value in vars(optimizer).items()
        if key in {"clip_percentile", "clip_window", "clip_warmup", "record_update_evidence", "last_step_evidence"}
    )
    size = 0
    while stack:
        value = stack.pop()
        if id(value) in seen or not isinstance(value, (dict, tuple, list, int, float)):
            continue
        seen.add(id(value))
        size += sys.getsizeof(value)
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, (tuple, list)):
            stack.extend(value)
    return size


def _tri_layout(optimizer, parameters, seen_storage, measured_bytes):
    """Whitelist exactly the axis state used by TriHybridOpt."""
    allowed = set()
    problems = []
    parameter_ids = {id(parameter) for parameter in parameters}
    expected_bytes = 0
    for parameter, state in optimizer.state.items():
        if isinstance(parameter, str) and parameter == "candidate_norm_history":
            if (
                type(state) is not list or len(state) > optimizer.clip_window
                or any(type(norm) is not float or not math.isfinite(norm) or norm < 0 for norm in state)
            ):
                problems.append("Invalid AutoClip history")
            continue
        if id(parameter) not in parameter_ids or not isinstance(state, dict):
            problems.append("Unexpected parameter state")
            continue
        if not state:
            continue
        matrix = parameter.ndim >= 2
        sizes = tuple((axis,) for axis in _matrix_shape(parameter)) if matrix else (tuple(parameter.shape),)
        second, trend = _axis_names(matrix)
        if state.keys() != {"step", "second_mass", *second, *trend}:
            problems.append("Unexpected saved optimizer state keys")
        if type(state.get("step")) is not int or type(state.get("second_mass")) is not float:
            problems.append("Invalid per-parameter normalization scalars")
        for key, shape in zip(second + trend, sizes + sizes, strict=True):
            tensor = state.get(key)
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                problems.append(f"Missing axis tensor {key}")
                continue
            storage = tensor.untyped_storage()
            identity, _, nbytes = _storage_details(storage)
            expected = math.prod(shape) * 4
            if (
                tuple(tensor.shape) != shape or tensor.dtype != torch.float32 or nbytes != expected
                or tensor.storage_offset() != 0 or identity in allowed or identity in seen_storage
            ):
                problems.append(f"Invalid axis allocation {key}")
            expected_bytes += expected
            allowed.add(identity)
    if expected_bytes != measured_bytes:
        problems.append(f"Persistent tensor bytes {measured_bytes} differ from axis allowance {expected_bytes}")
    return expected_bytes, problems


def optimizer_state_ledger(optimizer, *, include_details=True):
    """Read storage, including buffers reachable through optimizer hooks and views."""
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    weights, grads = _storage_sizes(parameters), _storage_sizes(gradients)
    names = {}
    for group in optimizer.param_groups:
        names.update(zip(map(id, group["params"]), group.get("param_names", ())))
    scan = scan_tensor_allocations(
        optimizer, root_path="optimizer", exclude_tensors=(*parameters, *gradients),
        parameter_names=names,
    )
    if scan["status"] != "ok":
        raise AssertionError(f"Incomplete optimizer storage audit: {scan['scan_errors']}")
    total_tensor = scan["measured_storage_bytes"]
    tensor_controls = sum(
        row["nbytes"] for row in scan["allocations"]
        if any(
            path.startswith("optimizer.state[") and path.endswith(f"[{key!r}]")
            for path in row["paths"] for key in _TENSOR_CONTROLS
        )
    )
    python_controls = _python_control_bytes(optimizer)
    evidence = getattr(optimizer, "last_step_evidence", None)
    rows = {
        "persistent_bytes": total_tensor + python_controls,
        "persistent_tensor_bytes": total_tensor,
        "tensor_state_bytes": total_tensor - tensor_controls,
        "control_bytes": tensor_controls + python_controls,
        "tensor_control_bytes": tensor_controls,
        "python_control_bytes": python_controls,
        "parameter_bytes": sum(weights.values()),
        "gradient_bytes": sum(grads.values()),
        "parameter_gradient_shared_bytes": sum(weights[key] for key in weights.keys() & grads.keys()),
        "simultaneous_candidate_storage_bytes": (
            evidence.get("simultaneous_candidate_storage_bytes") if evidence else None
        ),
    }
    if isinstance(optimizer, TriHybridOpt):
        expected, problems = _tri_layout(optimizer, parameters, weights.keys() | grads.keys(), total_tensor)
        rows.update(tri_axis_expected_bytes=expected, tri_layout_violations=problems)
    if include_details:
        rows["allocations"] = scan["allocations"]
        rows["registered_hook_paths"] = scan["registered_hook_paths"]
    return rows


def assert_no_dense_matrix_state(optimizer, *, ledger=None):
    """Reject all storage outside TriHybridOpt's explicit factor/vector state."""
    if not isinstance(optimizer, TriHybridOpt):
        raise TypeError("The row/column layout contract is specific to TriHybridOpt")
    if ledger is None:
        ledger = optimizer_state_ledger(optimizer)
    if ledger["tri_layout_violations"]:
        raise AssertionError("; ".join(ledger["tri_layout_violations"]))
    return ledger


def audit_dense_state_rejection():
    """Exercise direct, registered-hook and one-element view hiding cases."""
    parameter = nn.Parameter(torch.ones(8, 12))
    optimizer = make_optimizer("tri_hybrid_opt", [parameter], lr=0.01)
    parameter.square().sum().backward()
    optimizer.step()
    clean = assert_no_dense_matrix_state(optimizer)
    hidden = torch.zeros_like(parameter)
    handle = optimizer.register_step_post_hook(lambda *_: hidden)
    violations = {}
    try:
        for label in ("registered_hook", "hidden_view", "registered_state"):
            if label == "hidden_view":
                handle.remove()
                optimizer._hidden_view = hidden.view(-1)[:1]
            elif label == "registered_state":
                del optimizer._hidden_view
                optimizer.state[parameter]["hidden"] = hidden.view(-1)[:1]
            ledger = optimizer_state_ledger(optimizer)
            rejected = False
            try:
                assert_no_dense_matrix_state(optimizer, ledger=ledger)
            except AssertionError:
                rejected = True
            violations[label] = dict(
                rejected=rejected,
                extra_storage_bytes=ledger["persistent_tensor_bytes"] - clean["persistent_tensor_bytes"],
                expected_extra_storage_bytes=hidden.untyped_storage().nbytes(),
            )
    finally:
        handle.remove()
    return {
        "passed": all(
            row["rejected"] and row["extra_storage_bytes"] == row["expected_extra_storage_bytes"]
            for row in violations.values()
        ),
        "violations": violations,
    }


def _qwen_layer0_metadata(cache_dir):
    if cache_dir is None:
        default_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        cache_dir = os.environ.get("HF_HUB_CACHE", default_cache)
    model_dir = Path(cache_dir) / "models--Qwen--Qwen3.5-0.8B"
    candidates = sorted((model_dir / "snapshots").glob("*/model.safetensors.index.json"))
    for index_path in candidates:
        index = json.loads(index_path.read_text())
        by_shard = {}
        for name, shard in sorted(index["weight_map"].items()):
            if name.startswith(_LAYER_PREFIX):
                by_shard.setdefault(shard, []).append(name)
        if not by_shard or any(not (index_path.parent / shard).is_file() for shard in by_shard):
            continue
        tensors, metadata = [], []
        for shard, names in by_shard.items():
            with (index_path.parent / shard).open("rb") as file:
                size = struct.unpack("<Q", file.read(8))[0]
                if not 0 < size <= 100_000_000:
                    raise ValueError(f"Invalid safetensors header size in {shard}: {size}")
                raw_header = file.read(size)
            header = json.loads(raw_header)
            metadata.append(dict(shard=shard, header_sha256=hashlib.sha256(raw_header).hexdigest()))
            for name in names:
                row = header[name]
                begin, end = row["data_offsets"]
                tensors.append(dict(name=name, shape=row["shape"], dtype=row["dtype"], source_nbytes=end - begin))
        return {
            "model": "Qwen/Qwen3.5-0.8B",
            "snapshot": index_path.parent.name,
            "index_path": str(index_path),
            "shards": metadata, "tensors": tensors,
        }
    raise FileNotFoundError(f"No cached complete safetensors layer-0 snapshot under {model_dir}")


class _TemporaryStorageTrace(TorchDispatchMode):
    """Sample live tensor output storage at dispatch boundaries without retaining tensors."""

    def __init__(self):
        self._storage = {}
        self._snapshots = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        tensors = result if isinstance(result, (tuple, list)) else (result,)
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                storage = tensor.untyped_storage()
                if storage._cdata not in self._storage:
                    self._storage[storage._cdata] = (StorageWeakRef(storage), storage.nbytes())
        self._snapshots.append(frozenset(
            identity for identity, (reference, _) in self._storage.items() if not reference.expired()
        ))
        return result

    def peak_temporary_bytes(self, optimizer, parameter, gradient):
        excluded = {tensor.untyped_storage()._cdata for tensor in (parameter, gradient)}
        for _, value in _walk(optimizer, "optimizer", {}, optimizer_root=True):
            if isinstance(value, torch.Tensor):
                excluded.update(storage._cdata for _, storage in _storage_parts(value))
        return max(
            (sum(self._storage[key][1] for key in snapshot - excluded) for snapshot in self._snapshots),
            default=0,
        )


@torch.no_grad()
def measure_qwen_layer0_optimizer_states(*, device="cpu", cache_dir=None):
    """Initialize optimizer state by applying actual updates at metadata shapes."""
    metadata = _qwen_layer0_metadata(cache_dir)
    by_method = {method: [] for method in OPTIMIZER_NAMES}
    for source in metadata["tensors"]:
        shape = tuple(source["shape"])
        if len(shape) == 2:
            rows = torch.arange(shape[0], device=device).remainder_(2).mul_(2).sub_(1).float()
            cols = torch.arange(shape[1], device=device).remainder_(3).eq_(0).float().mul_(2).sub_(1)
            gradient = rows[:, None].mul(cols).mul_(0.125)
        else:
            gradient = torch.full(shape, 0.125, device=device, dtype=torch.float32)
        for method in OPTIMIZER_NAMES:
            parameter = nn.Parameter(torch.full(shape, 0.25, device=device, dtype=torch.float32))
            parameter.grad = gradient
            optimizer = make_optimizer(
                method, [(source["name"], parameter)], lr=0.001,
                record_update_evidence=True, muon_rank_one_probe=True,
            )
            with _TemporaryStorageTrace() as trace:
                optimizer.step()
            ledger = optimizer_state_ledger(optimizer, include_details=False)
            if method == "tri_hybrid_opt":
                assert_no_dense_matrix_state(optimizer, ledger=ledger)
            probe_value = parameter.reshape(-1)[0].item()
            if not math.isfinite(probe_value) or not math.isfinite(parameter.norm().item()) or probe_value == 0.25:
                raise AssertionError(f"No finite real update for {method} on {source['name']}")
            by_method[method].append({
                "tensor": source["name"],
                "first_value_after": probe_value,
                "sampled_peak_temporary_tensor_bytes": trace.peak_temporary_bytes(optimizer, parameter, gradient),
                **ledger,
            })
            del optimizer, parameter
    summed_keys = (
        "persistent_bytes", "persistent_tensor_bytes", "tensor_state_bytes", "control_bytes",
        "tensor_control_bytes", "python_control_bytes", "parameter_bytes", "gradient_bytes",
    )
    return {
        **metadata, "device": str(device),
        "scope": "One actual FP32 update per tensor shape and method, with synthetic values and gradients.",
        "aggregation": (
            "Per-method sums of single-tensor optimizers. Global Python controls are instantiated once per "
            "tensor in this probe. Candidate bytes cover staged update directions. Sampled temporary bytes "
            "are the peak live Torch output storage observed at dispatch boundaries, excluding parameters, "
            "gradients and persistent optimizer storage. Internal kernel workspaces and allocator peaks "
            "are outside this measurement."
        ),
        "muon_probe": (
            "Signed constant-magnitude rank-one gradients for 2D weights. The FP32 five-step Muon quintic "
            "acts on their sole singular value, avoiding large Gram matrices. Nonmatrices use AdamW."
        ),
        "by_method": {
            method: {
                **{key: sum(row[key] for row in rows) for key in summed_keys},
                "max_single_tensor_candidate_storage_bytes": max(
                    (row["simultaneous_candidate_storage_bytes"] or 0 for row in rows), default=0,
                ) if method not in {"adamw_ref", "adagrad_baseline"} else None,
                "max_sampled_peak_temporary_tensor_bytes": max(
                    row["sampled_peak_temporary_tensor_bytes"] for row in rows
                ),
                "tensor_count": len(rows), "rows": rows,
            }
            for method, rows in by_method.items()
        },
    }
