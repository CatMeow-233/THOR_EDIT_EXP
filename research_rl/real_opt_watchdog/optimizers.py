"""Four FP32 LoRA optimizer arms and storage accounting for real training."""

import math

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from research_rl.optim_lab.memory_audit import _STORAGE_TYPES, _storage_details, _storage_parts, _walk
from research_rl.wild_path_lab.optimizer_accounting import _storage_sizes, optimizer_state_ledger as _original_ledger
from research_rl.wild_path_lab.tri_hybrid_opt import (
    TriHybridOpt,
    _AdafactorAutoClip,
    _parameter_groups,
    make_optimizer as _make_original,
)


OPTIMIZER_NAMES = ("adamw_ref", "adafactor_autoclip", "tri_hybrid_opt", "tri_hybrid_opt_v2")


class TriHybridOptV2(_AdafactorAutoClip):
    """RMS-relative Adafactor with early averaging and factored confidence.

    Use the original Adafactor axes, epsilon floors and relative step. During
    the short window, average gradient squares over the local step history.
    Then smoothly interpolate the observation weight to the original t**-0.8
    schedule. The signed trend tracks the intrinsically clipped displacement
    in units of the relative step. Axis deviations damp the candidate before
    the inherited global AutoClip and final parameter update.
    """

    def __init__(
        self, params, lr=0.01, weight_decay=0.01, *, short_window=4, transition_steps=12,
        confidence_beta=0.9, confidence_strength=0.25, clip_percentile=90.0,
        clip_window=32, clip_warmup=4, record_update_evidence=False,
    ):
        if any(type(value) is not int or value < 0 for value in (short_window, transition_steps)):
            raise ValueError("Window and transition must be nonnegative integers")
        if not 0 <= confidence_beta < 1 or not math.isfinite(confidence_strength) or confidence_strength < 0:
            raise ValueError("Invalid V2 confidence settings")
        super().__init__(
            params, lr, weight_decay, clip_percentile=clip_percentile, clip_window=clip_window,
            clip_warmup=clip_warmup, record_update_evidence=record_update_evidence,
            short_window=short_window, transition_steps=transition_steps,
            confidence_beta=confidence_beta, confidence_strength=confidence_strength,
        )

    @staticmethod
    def _observation_weight(step, group):
        window, transition = group["short_window"], group["transition_steps"]
        if step <= window:
            return 1.0 / step
        regular = step**-0.8
        if step >= window + transition:
            return regular
        progress = (step - window) / transition
        blend = progress**2 * (3 - 2 * progress)
        return (1 - blend) / step + blend * regular

    @staticmethod
    def _confidence(sample, state, key, group):
        trend = state.get(key)
        if trend is None:
            trend = state[key] = torch.zeros_like(sample)
        trend.lerp_(sample, 1 - group["confidence_beta"])
        return sample.sub_(trend).square_().mul_(group["confidence_strength"]).add_(1).rsqrt_()

    def _candidate(self, parameter, grad, group, state, evidence):
        step = state["step"] = state.get("step", 0) + 1
        observation_weight = self._observation_weight(step, group)
        eps = torch.finfo(parameter.dtype).eps
        param_rms = parameter.norm().item() / math.sqrt(parameter.numel())
        relative_scale = max(0.001, param_rms) * min(group["lr"], step**-0.5)

        factored = grad.ndim >= 2
        if factored:
            row_mean = grad.norm(dim=-1, keepdim=True).square_().div_(grad.size(-1))
            col_mean = grad.norm(dim=-2, keepdim=True).square_().div_(grad.size(-2))
            if step == 1:
                state["row_var"], state["col_var"] = row_mean, col_mean
            else:
                state["row_var"].lerp_(row_mean, observation_weight)
                state["col_var"].lerp_(col_mean, observation_weight)
            row, col = state["row_var"], state["col_var"]
            variance = (row * col).div_(row.mean(dim=-2, keepdim=True).clamp_min_(eps))
        else:
            sample = grad.square()
            if step == 1:
                state["variance"] = sample
            else:
                state["variance"].lerp_(sample, observation_weight)
            variance = state["variance"].clone()

        direction = variance.clamp_min_(eps**2).rsqrt_().mul_(grad)
        direction_norm = direction.norm().item()
        intrinsic_clip = max(1.0, direction_norm / math.sqrt(direction.numel()))
        scale = relative_scale / intrinsic_clip
        if group["confidence_strength"]:
            if factored:
                row_sample = direction.mean(dim=-1, keepdim=True).div_(intrinsic_clip)
                col_sample = direction.mean(dim=-2, keepdim=True).div_(intrinsic_clip)
                row_confidence = self._confidence(row_sample, state, "trend_row", group)
                col_confidence = self._confidence(col_sample, state, "trend_col", group)
                direction.mul_(row_confidence).mul_(col_confidence)
            else:
                sample = direction.mean().div_(intrinsic_clip)
                direction.mul_(self._confidence(sample, state, "trend", group))
        if evidence is not None:
            evidence.update(
                local_step=step, beta2=1 - observation_weight, parameter_rms=param_rms,
                relative_scale=relative_scale, intrinsic_clip=intrinsic_clip,
                pre_trend_candidate_delta_norm=direction_norm * scale,
            )
        return direction, scale


def make_optimizer(
    name, params, *, lr, weight_decay=0.01, clip_percentile=90.0, clip_window=32,
    clip_warmup=4, record_update_evidence=False, **options,
):
    """Build one arm from FP32 parameters, named parameters, groups or a module."""
    if name not in OPTIMIZER_NAMES:
        raise ValueError(f"Unknown optimizer {name!r}")
    clip = dict(
        clip_percentile=clip_percentile, clip_window=clip_window, clip_warmup=clip_warmup,
        record_update_evidence=record_update_evidence,
    )
    if name != "tri_hybrid_opt_v2":
        return _make_original(name, params, lr=lr, weight_decay=weight_decay, **clip, **options)
    if any(not math.isfinite(value) or value < 0 for value in (lr, weight_decay)):
        raise ValueError("Learning rate and weight decay must be finite and nonnegative")
    return TriHybridOptV2(_parameter_groups(params), lr=lr, weight_decay=weight_decay, **clip, **options)


def _v2_layout(optimizer, measured_bytes):
    allowed_storages = set()
    problems = []
    expected_bytes = 0
    groups = {parameter: group for group in optimizer.param_groups for parameter in group["params"]}
    native_storages = _storage_sizes(groups).keys() | _storage_sizes(
        parameter.grad for parameter in groups if parameter.grad is not None
    ).keys()
    for parameter, state in optimizer.state.items():
        if isinstance(parameter, str) and parameter == "candidate_norm_history":
            if (
                type(state) is not list or len(state) > optimizer.clip_window
                or any(type(norm) is not float or not math.isfinite(norm) or norm < 0 for norm in state)
            ):
                problems.append("Invalid V2 AutoClip history")
            continue
        group = groups.get(parameter)
        if group is None or not isinstance(state, dict):
            problems.append("Unexpected V2 parameter state")
            continue
        if not state:
            continue
        shape = tuple(parameter.shape)
        trend = group["confidence_strength"] > 0
        if parameter.ndim >= 2:
            row, col = (*shape[:-1], 1), (*shape[:-2], 1, shape[-1])
            expected = {"row_var": row, "col_var": col}
            if trend:
                expected.update(trend_row=row, trend_col=col)
        else:
            expected = {"variance": shape}
            if trend:
                expected["trend"] = ()
        if state.keys() != {"step", *expected} or type(state.get("step")) is not int or state["step"] < 1:
            problems.append("Unexpected V2 state keys or step counter")
        for key, shape in expected.items():
            expected_size = math.prod(shape) * parameter.element_size()
            expected_bytes += expected_size
            tensor = state.get(key)
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                problems.append(f"Missing V2 tensor {key}")
                continue
            identity, _, size = _storage_details(tensor.untyped_storage())
            if (
                tuple(tensor.shape) != shape or tensor.dtype != parameter.dtype or tensor.device != parameter.device
                or size != expected_size or tensor.storage_offset() != 0
                or identity in allowed_storages or identity in native_storages
            ):
                problems.append(f"Invalid V2 allocation {key}")
            allowed_storages.add(identity)
    if measured_bytes != expected_bytes:
        problems.append(f"V2 persistent tensor bytes {measured_bytes} differ from expected {expected_bytes}")
    return expected_bytes, problems


def optimizer_state_ledger(optimizer, *, include_details=False):
    """Deduplicate backing storages reachable from the optimizer and its hooks."""
    ledger = _original_ledger(optimizer, include_details=include_details)
    # A state read may be for a rejected attempt or a restored checkpoint.
    # Report candidate storage only when this call actually observed a step.
    ledger["simultaneous_candidate_storage_bytes"] = None
    if isinstance(optimizer, TriHybridOptV2):
        expected, problems = _v2_layout(optimizer, ledger["persistent_tensor_bytes"])
        ledger.update(v2_axis_expected_bytes=expected, v2_layout_violations=problems)
    return ledger


def assert_no_dense_matrix_state(optimizer, *, ledger=None):
    """Check every persistent tensor against its declared factor/vector layout."""
    if isinstance(optimizer, TriHybridOptV2):
        key = "v2_layout_violations"
    elif isinstance(optimizer, TriHybridOpt):
        key = "tri_layout_violations"
    else:
        raise TypeError("The factored layout check applies to TriHybridOpt and V2")
    if ledger is None:
        ledger = optimizer_state_ledger(optimizer)
    if ledger[key]:
        raise AssertionError("\n".join(ledger[key]))
    return ledger


class _OptimizerTemporaryStorage(TorchDispatchMode):
    """Sample live output storages while retaining only weak references."""

    def __init__(self):
        self._allocations = {}
        self._live = set()
        self._samples = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        self._live = {key for key in self._live if not self._allocations[key][0].expired()}
        for value in output if isinstance(output, (tuple, list)) else (output,):
            if isinstance(value, torch.Tensor):
                # All outputs of the four arms are strided. The fallback also
                # accounts for nonstrided tensor outputs from registered hooks.
                for _, storage in _storage_parts(value):
                    key = storage._cdata
                    if key not in self._allocations:
                        identity, _, nbytes = _storage_details(storage)
                        self._allocations[key] = (StorageWeakRef(storage), identity, nbytes)
                    self._live.add(key)
        self._samples.append(frozenset(self._live))
        return output

    def peak_bytes(self, excluded):
        peak = 0
        for sample in self._samples:
            by_storage = {}
            for key in sample.difference(excluded):
                _, identity, nbytes = self._allocations[key]
                by_storage[identity] = nbytes
            peak = max(peak, sum(by_storage.values()))
        return peak


def _optimizer_backing_storage_ids(optimizer):
    storages = set()
    # Traverse the same optimizer roots as the persistent ledger. Including
    # materialized gradients here excludes both trainable weights and grads.
    for _, value in _walk(optimizer, "optimizer", {}, optimizer_root=True, gradient_exclusions=set()):
        if isinstance(value, torch.Tensor):
            storages.update(storage._cdata for _, storage in _storage_parts(value))
        elif isinstance(value, _STORAGE_TYPES):
            storage = value.untyped() if isinstance(value, torch.storage.TypedStorage) else value
            storages.add(storage._cdata)
    return storages


def audited_optimizer_step(optimizer, *, include_details=False):
    """Apply one update and report persistent and sampled temporary Torch bytes.

    Time this call inside the same synchronized step as forward and backward.
    Workspace internal to kernels and allocator reserved bytes are outside the
    dispatch-level observation scope.
    """
    before = _optimizer_backing_storage_ids(optimizer)
    with _OptimizerTemporaryStorage() as trace:
        optimizer.step()
    ledger = optimizer_state_ledger(optimizer, include_details=include_details)
    if isinstance(optimizer, (TriHybridOpt, TriHybridOptV2)):
        assert_no_dense_matrix_state(optimizer, ledger=ledger)
    after = _optimizer_backing_storage_ids(optimizer)
    ledger["sampled_peak_temporary_tensor_bytes"] = trace.peak_bytes(before | after)
    evidence = getattr(optimizer, "last_step_evidence", None)
    if evidence is not None:
        ledger["simultaneous_candidate_storage_bytes"] = evidence.get("simultaneous_candidate_storage_bytes", 0)
        ledger["update_evidence"] = {
            key: value for key, value in evidence.items() if key != "parameters"
        }
    return ledger
