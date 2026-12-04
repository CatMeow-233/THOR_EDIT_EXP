"""CPU checks for exact echo gradients, delayed copying, and activation storage."""

from __future__ import annotations

import hashlib
import math
import resource
from statistics import median
import sys
from time import perf_counter
import weakref

import torch
import torch.nn.functional as F

from .hel_dynamics import (
    PARAMETER_NAMES,
    Dynamics,
    EchoStorageAudit,
    Parameters,
    _storage,
    _storage_sizes,
    bptt_gradient,
    free_echo,
    hel_gradient,
    local_eligibility_gradient,
    predict,
)


_EPSILONS = (1e-2, 1e-3, 1e-4)
_HORIZONS = (20, 60, 120, 240)
_MEMORY_HORIZONS = (32, 128, 512)
_DTYPES = (torch.float32, torch.float64)
_ESTIMATORS = ("one_sided", "central")
_CONTROL_NAMES = ("damped", "euler", "non_self_adjoint")
_TRAIN_METHODS = ("hel", "single_step_truncated", "local_eligibility", "full_bptt")
_COSINE_MIN = 0.99
_RELATIVE_L2_MAX = 0.05


def _generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _diagnostic_case(seed, length, dtype, *, batch=3, width=8):
    generator = _generator(seed)

    def sample(*shape):
        # Draw one common FP64 case and cast it to compare precision directly.
        return torch.randn(*shape, generator=generator, dtype=torch.float64).to(dtype)

    p = Parameters(
        0.55 * torch.eye(width, dtype=dtype) + (0.35 / math.sqrt(width)) * sample(width, width),
        0.025 * sample(width), 0.15 * sample(width, 4), 0.28 * sample(5, width), 0.08 * sample(5),
    )
    x = 0.18 * sample(batch, width)
    v = 0.13 * sample(batch, width)
    targets = torch.randint(5, (batch, 1), generator=generator)
    inputs = 0.50 * sample(length, batch, 4)
    return p, x, v, inputs, targets


def _digest(*values):
    result = hashlib.sha256()
    for value in values:
        value = value.detach().contiguous()
        result.update(str((tuple(value.shape), value.dtype)).encode())
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def _finite(value):
    return value if math.isfinite(value) else None


def _pair_metrics(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    norm_a, norm_b = float(a.norm()), float(b.norm())
    cosine = None
    if min(norm_a, norm_b) > 0 and math.isfinite(norm_a * norm_b):
        cosine = max(-1.0, min(1.0, float((a / norm_a) @ (b / norm_b))))
    relative = _finite(float((a - b).norm()) / max(norm_b, 1e-30))
    return {
        "cosine": cosine,
        "relative_l2": relative,
        "hel_l2": _finite(norm_a),
        "bptt_l2": _finite(norm_b),
        "passed": cosine is not None and relative is not None
        and cosine >= _COSINE_MIN and relative <= _RELATIVE_L2_MAX,
    }


def _backtrace(p, x, v, inputs, dynamics):
    rx, rv = free_echo(p, x, v, inputs, dynamics)
    x_error, v_error = rx - x, rv + v
    x_max, v_max = float(x_error.abs().max()), float(v_error.abs().max())
    tolerance = 2e-4 if x.dtype == torch.float32 else 1e-9
    return {
        "x_max_abs": _finite(x_max), "v_max_abs": _finite(v_max),
        "x_relative_l2": _finite(float(x_error.norm() / x.norm())),
        "v_relative_l2": _finite(float(v_error.norm() / v.norm())),
        "max_abs_tolerance": tolerance,
        "passed": x_max <= tolerance and v_max <= tolerance,
    }


def _gradient_row(p, x, v, inputs, targets, dynamics, reference, epsilon, estimator):
    reference_loss, exact = reference
    loss, echo = hel_gradient(p, x, v, inputs, targets, dynamics, epsilon=epsilon, estimator=estimator)
    core = _pair_metrics(torch.cat([g.flatten() for g in echo[:3]]), torch.cat([g.flatten() for g in exact[:3]]))
    full = _pair_metrics(torch.cat([g.flatten() for g in echo]), torch.cat([g.flatten() for g in exact]))
    return {
        "epsilon": epsilon, "estimator": estimator,
        "phase_count": 2 if estimator == "one_sided" else 3,
        "dynamics_steps": (2 if estimator == "one_sided" else 3) * len(inputs),
        "loss_abs_difference": _finite(float((loss - reference_loss).abs())),
        "global": full, "recurrent_global": core,
        "parameters": {name: _pair_metrics(a, b) for name, a, b in zip(PARAMETER_NAMES, echo, exact)},
    }


def _adjoint_residual(p, x, u, dynamics):
    activation = x[0].tanh()
    slope = 1 - activation.square()
    w = dynamics.recurrent(p.w_raw)
    field = w @ activation + p.bias + p.input_weight @ u[0]
    jacobian = -slope[:, None] * w * slope[None, :] + torch.diag(2 * activation * slope * field)
    return float((jacobian - jacobian.T).norm() / jacobian.norm().clamp_min(1e-30))


def _diagnose(seeds, quick):
    horizons = (20,) if quick else _HORIZONS
    extension = horizons[-1] if quick else 512
    epsilons = (1e-3,) if quick else _EPSILONS
    rows, controls, drift, signs = [], [], [], []
    untouched = True
    for seed in seeds:
        for dtype in _DTYPES:
            label = str(dtype).split(".")[-1]
            p, x, v, sequence, targets = _diagnostic_case(seed, extension, dtype)
            before = _digest(*p.tensors(), x, v, sequence, targets)
            dynamics = Dynamics()
            for length in (*horizons, extension) if not quick else horizons:
                inputs = sequence[:length]
                reference = bptt_gradient(p, x, v, inputs, targets, dynamics)
                backtrace = _backtrace(p, x, v, inputs, dynamics)
                comparisons = [
                    _gradient_row(p, x, v, inputs, targets, dynamics, reference, epsilon, estimator)
                    for epsilon in epsilons for estimator in _ESTIMATORS
                ]
                key = {"seed": seed, "dtype": label, "T": length}
                row = {
                    **key, "eps0_backtrace": backtrace, "comparisons": comparisons,
                    "relative_force_jacobian_skew_at_x0": _adjoint_residual(p, x, sequence[0], dynamics),
                }
                drift.append(row)
                if length in horizons:
                    rows.append(row)
                if length == horizons[0] and dtype == torch.float64:
                    _, correct = hel_gradient(
                        p, x, v, inputs, targets, dynamics, epsilon=1e-3, estimator="central",
                    )
                    _, reversed_impulse = hel_gradient(
                        p, x, v, inputs, targets, dynamics, epsilon=-1e-3, estimator="central",
                    )
                    # Flipping both the impulse and its denominator changes no derivative.
                    # Flip just the contrast here to represent the wrong impulse sign.
                    exact = torch.cat([g.flatten() for g in reference[1][:3]])
                    signs.append({
                        **key, "correct_sign": _pair_metrics(torch.cat([g.flatten() for g in correct[:3]]), exact),
                        "wrong_sign_only": _pair_metrics(-torch.cat([g.flatten() for g in reversed_impulse[:3]]), exact),
                    })
                if length in (horizons[-1], extension):
                    for kind in _CONTROL_NAMES:
                        broken = Dynamics(kind=kind)
                        broken_reference = bptt_gradient(p, x, v, inputs, targets, broken)
                        controls.append({
                            **key, "kind": kind, "eps0_backtrace": _backtrace(p, x, v, inputs, broken),
                            "eps0_one_step_backtrace": _backtrace(p, x, v, inputs[:1], broken),
                            "relative_force_jacobian_skew_at_x0": _adjoint_residual(p, x, inputs[0], broken),
                            "comparison": _gradient_row(
                                p, x, v, inputs, targets, broken, broken_reference, 1e-3, "central",
                            ),
                        })
            untouched &= before == _digest(*p.tensors(), x, v, sequence, targets)
            untouched &= all(parameter.grad is None for parameter in p.tensors())
    return rows, controls, drift, signs, untouched


def _count_gradient_thresholds(rows):
    comparisons = [value for row in rows for value in row["comparisons"]]
    fields = ("global", "recurrent_global", *PARAMETER_NAMES)
    counts = {field: 0 for field in fields}
    for row in comparisons:
        for field, metric in {"global": row["global"], "recurrent_global": row["recurrent_global"], **row["parameters"]}.items():
            counts[field] += int(metric["passed"])
    return {"comparisons": len(comparisons), "passed": counts, "eps0_passed": sum(row["eps0_backtrace"]["passed"] for row in rows)}


def _precision_summary(rows):
    summary = {}
    for dtype in ("float32", "float64"):
        by_length = []
        for length in sorted({row["T"] for row in rows}):
            group = [row for row in rows if row["dtype"] == dtype and row["T"] == length]
            valid_errors = [
                value for row in group for value in (row["eps0_backtrace"]["x_max_abs"], row["eps0_backtrace"]["v_max_abs"])
                if value is not None
            ]
            per_estimator = []
            for epsilon, estimator in sorted({(value["epsilon"], value["estimator"]) for row in group for value in row["comparisons"]}):
                gradients = [
                    value["recurrent_global"] for row in group for value in row["comparisons"]
                    if value["epsilon"] == epsilon and value["estimator"] == estimator
                ]
                errors = [metric["relative_l2"] for metric in gradients if metric["relative_l2"] is not None]
                per_estimator.append({
                    "epsilon": epsilon, "estimator": estimator,
                    "recurrent_relative_l2_median": median(errors) if errors else None,
                    "recurrent_threshold_passed": sum(metric["passed"] for metric in gradients),
                    "cases": len(gradients),
                })
            by_length.append({
                "T": length, "worst_finite_roundtrip_max_abs": max(valid_errors, default=None),
                "roundtrip_threshold_passed": sum(row["eps0_backtrace"]["passed"] for row in group),
                "counts": _count_gradient_thresholds(group), "estimator_details": per_estimator,
            })
        summary[dtype] = by_length
    return summary


def _copy_data(generator, count, length, dtype):
    """Copy two 3-bit symbols into two readout slots after a label-free cue."""
    targets = torch.randint(8, (count, 2), generator=generator)
    onset = torch.randint(4, (count,), generator=generator)
    sample = torch.arange(count)
    bits = ((targets.unsqueeze(-1) >> torch.arange(3)) & 1).to(dtype) * 2 - 1
    inputs = torch.zeros(length, count, 8, dtype=dtype)
    inputs[onset, sample, :3] = bits[:, 0]
    inputs[onset + 1, sample, 3:6] = bits[:, 1]
    inputs[onset, sample, 7] = torch.rand(count, generator=generator, dtype=dtype) - 0.5
    inputs[-1, :, 6] = 1
    recovered = ((inputs[onset, sample, :3] > 0) * (2 ** torch.arange(3))).sum(dim=-1)
    recovered_second = ((inputs[onset + 1, sample, 3:6] > 0) * (2 ** torch.arange(3))).sum(dim=-1)
    input_audit = bool(
        torch.equal(recovered, targets[:, 0]) and torch.equal(recovered_second, targets[:, 1])
        and torch.count_nonzero(inputs[5:-1]) == 0 and torch.equal(inputs[-1], inputs[-1, :1].expand_as(inputs[-1]))
        and torch.count_nonzero(inputs[5:, :, :6]) == 0
    )
    return inputs, targets, input_audit


def _copy_parameters(seed, width, dtype):
    generator = _generator(seed + 11_000)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, dtype=dtype)

    return Parameters(
        0.32 * torch.eye(width, dtype=dtype) + 0.045 * sample(width, width),
        torch.zeros(width, dtype=dtype), 0.28 * sample(width, 8),
        0.20 * sample(16, width), torch.zeros(16, dtype=dtype),
    )


class _Adam:
    """Same first and second moment update for every gradient source."""

    def __init__(self, p):
        self.p = p
        self.step = 0
        self.first = tuple(torch.zeros_like(value) for value in p.tensors())
        self.second = tuple(torch.zeros_like(value) for value in p.tensors())

    @torch.no_grad()
    def update(self, gradients, lr):
        self.step += 1
        first_correction = 1 - 0.9 ** self.step
        sqrt_second_correction = math.sqrt(1 - 0.99 ** self.step)
        for value, grad, first, second in zip(self.p.tensors(), gradients, self.first, self.second):
            first.lerp_(grad, 0.1)
            second.mul_(0.99).addcmul_(grad, grad, value=0.01)
            denominator = second.sqrt().div_(sqrt_second_correction).add_(1e-8)
            value.addcdiv_(first, denominator, value=-lr / first_correction)


def _training_gradient(method, p, x, v, inputs, targets, dynamics):
    if method == "hel":
        return hel_gradient(p, x, v, inputs, targets, dynamics, epsilon=0.035, estimator="central")
    if method == "local_eligibility":
        return local_eligibility_gradient(p, x, v, inputs, targets, dynamics)
    return bptt_gradient(p, x, v, inputs, targets, dynamics, truncate=method == "single_step_truncated")


@torch.inference_mode()
def _copy_score(p, x, v, inputs, targets, dynamics):
    logits = predict(p, x, v, inputs, targets, dynamics)
    correct = logits.argmax(dim=-1) == targets
    return {
        "nll": float(F.cross_entropy(logits.flatten(0, 1), targets.flatten())),
        "token_accuracy": float(correct.double().mean()),
        "exact_pattern_accuracy": float(correct.all(dim=-1).double().mean()),
    }


def _timing(seconds, batch):
    return {
        "step_wall_seconds": seconds,
        "wall_seconds_per_sample": [value / batch for value in seconds],
        "step_wall_p50_seconds": median(seconds),
        "peak_step_wall_seconds": max(seconds),
        "total_measured_step_seconds": sum(seconds),
    }


def _copy_run(seeds, quick):
    train_steps, length, width = (4, 10, 8) if quick else (96, 18, 16)
    batch, heldout_count = (12, 32) if quick else (32, 192)
    dtype = torch.float32
    dynamics = Dynamics(dt=0.24)
    runs = []
    for seed in seeds:
        train_generator = _generator(seed + 21_000)
        heldout_generator = _generator(seed + 31_000)
        batches = [_copy_data(train_generator, batch, length, dtype) for _ in range(train_steps)]
        validation, labels, eval_audit = _copy_data(heldout_generator, heldout_count, length, dtype)
        initial = _copy_parameters(seed, width, dtype)
        initial_hash = _digest(*initial.tensors())
        train_hash = _digest(*(value for inputs, targets, _ in batches for value in (inputs, targets)))
        zeros = torch.zeros(batch, width, dtype=dtype)
        eval_zeros = torch.zeros(heldout_count, width, dtype=dtype)
        shuffled = validation.roll(1, dims=1)
        methods = {}
        for method in _TRAIN_METHODS:
            p = Parameters(*(value.clone() for value in initial.tensors()))
            optimizer = _Adam(p)
            starting_hash = _digest(*p.tensors())
            running_losses, wall, readout_gradient_audit = [], [], None
            evaluations = [{"step": 0, **_copy_score(p, eval_zeros, eval_zeros, validation, labels, dynamics)}]
            for step, (inputs, targets, _) in enumerate(batches, 1):
                start = perf_counter()
                loss, gradients = _training_gradient(method, p, zeros, zeros, inputs, targets, dynamics)
                optimizer.update(gradients, 0.018)
                wall.append(perf_counter() - start)
                running_losses.append(float(loss))
                if step == 1:
                    readout_gradient_audit = float(gradients[2][:, :6].norm())
                if step % 16 == 0 or step == train_steps:
                    evaluations.append({"step": step, **_copy_score(p, eval_zeros, eval_zeros, validation, labels, dynamics)})
            changed = torch.cat([(value - origin).flatten() for value, origin in zip(p.tensors(), initial.tensors())])
            methods[method] = {
                "initial_parameters_sha256": starting_hash,
                "final_parameters_sha256": _digest(*p.tensors()),
                "parameter_update_l2": float(changed.norm()), "performed_updates": optimizer.step,
                "first_update_payload_channel_gradient_l2": readout_gradient_audit,
                "training_nll": running_losses, "heldout_curve": evaluations,
                "heldout_final": {key: value for key, value in evaluations[-1].items() if key != "step"},
                "shuffled_payload_probe": _copy_score(p, eval_zeros, eval_zeros, shuffled, labels, dynamics),
                "wall_clock": _timing(wall, batch),
            }
        runs.append({
            "seed": seed, "initial_parameters_sha256": initial_hash,
            "initial_parameters_preserved": initial_hash == _digest(*initial.tensors()),
            "common_training_batches_sha256": train_hash,
            "training_batches_preserved": train_hash == _digest(*(value for inputs, targets, _ in batches for value in (inputs, targets))),
            "heldout_sha256": _digest(validation, labels),
            "label_free_read_and_blank_interval_audited": eval_audit and all(valid for _, _, valid in batches),
            "parameter_count": sum(value.numel() for value in initial.tensors()), "methods": methods,
        })
    return {
        "settings": {
            "task": "Two sequential independently sampled 3-bit symbols; read both with a fixed final cue.",
            "symbol_count": 2, "classes_per_symbol": 8, "time_steps": length,
            "first_symbol_delay_steps": [length - 4, length - 1],
            "second_symbol_delay_steps": [length - 5, length - 2],
            "delay_definition": "Read index minus symbol input index.",
            "random_token_accuracy": 1 / 8, "random_exact_pattern_accuracy": 1 / 64,
            "uniform_random_nll_nats_per_token": math.log(8), "train_steps": train_steps,
            "batch_size": batch, "heldout_sequences_per_seed": heldout_count,
            "heldout_sampling": "Independent RNG stream for payload, onset and continuous write-time nuisance; alphabet shared.",
            "optimizer": "Adam, lr=0.018, beta=(0.9,0.99), eps=1e-8, identical schedule per method.",
            "hel": "FP32, terminal analytic readout, center epsilon=0.035, three passes.",
            "single_step_truncated": "Run prefix without a tape; detach before the last full Verlet step.",
            "local_eligibility": "Causal x/v eligibility through both kicks and drift, retaining only the neuron-local state Jacobian, followed by terminal readout feedback.",
            "read_inputs": "Final fixed cue is shared by every sequence. The recurrent state and fixed cue are the only inputs to the readout path.",
        },
        "runs": runs,
    }


class _SavedTensorAudit:
    def __init__(self, external, inputs):
        self.external = _storage_sizes((*external, inputs))
        self.shared = _storage_sizes(inputs)
        self.saved = {}
        self.packs = 0
        self.unpacks = 0
        self.report = {}

    def pack(self, tensor):
        self.packs += 1
        identity, size, storage = _storage(tensor)
        self.saved[identity] = (size, weakref.ref(storage))
        return tensor.detach()

    def unpack(self, tensor):
        self.unpacks += 1
        return tensor

    def forward_end(self, x, v, logits, loss):
        live = {key: size for key, (size, reference) in self.saved.items() if reference() is not None}
        auxiliary = {key: size for key, size in live.items() if key not in self.external}
        terminal = _storage_sizes((x, v))
        current = auxiliary | terminal | _storage_sizes((logits, loss))
        self.report = {
            "forward_end_live_saved_storage_count": len(live),
            "forward_end_live_saved_storage_bytes": sum(live.values()),
            "forward_end_saved_activation_bytes_excluding_external": sum(auxiliary.values()),
            "forward_end_logical_activation_bytes_with_terminal_and_logits": sum(current.values()),
            "forward_end_logical_bytes_including_external": sum((current | self.external).values()),
            "terminal_bytes": sum(terminal.values()),
            "shared_input_bytes": sum(self.shared.values()),
        }

    def finish(self):
        return {
            **self.report, "saved_tensor_pack_events": self.packs, "saved_tensor_unpack_events": self.unpacks,
            "live_saved_internal_storage_after_gradient_bytes": sum(
                size for key, (size, reference) in self.saved.items() if key not in self.external and reference() is not None
            ),
        }


def _storage_and_time(seeds, quick):
    lengths = (_MEMORY_HORIZONS[0],) if quick else _MEMORY_HORIZONS
    batch, width = 8, 12
    rows = []
    for length in lengths:
        audits = {}
        wall = []
        for seed in seeds:
            p, x, v, inputs, targets = _diagnostic_case(seed, length, torch.float32, batch=batch, width=width)
            dynamics = Dynamics()
            timings = {}
            for method in (*_ESTIMATORS, "full_bptt"):
                seconds = []
                q = Parameters(*(value.clone() for value in p.tensors()))
                adam = _Adam(q)
                for _ in range(1 if quick else 3):
                    started = perf_counter()
                    if method == "full_bptt":
                        _, gradient = bptt_gradient(q, x, v, inputs, targets, dynamics)
                    else:
                        _, gradient = hel_gradient(q, x, v, inputs, targets, dynamics, epsilon=1e-3, estimator=method)
                    adam.update(gradient, 0.001)
                    seconds.append(perf_counter() - started)
                timings[method] = _timing(seconds, batch)
            wall.append({"seed": seed, "methods": timings})
            if seed == seeds[0]:
                external = (*p.tensors(), x, v, targets)
                for estimator in _ESTIMATORS:
                    audit = EchoStorageAudit(external, inputs)
                    hel_gradient(p, x, v, inputs, targets, dynamics, epsilon=1e-3, estimator=estimator, audit=audit)
                    audits[estimator] = audit.report()
                bptt_audit = _SavedTensorAudit(external, inputs)
                with torch.autograd.graph.saved_tensors_hooks(bptt_audit.pack, bptt_audit.unpack):
                    bptt_gradient(p, x, v, inputs, targets, dynamics, forward_end=bptt_audit.forward_end)
                audits["full_bptt"] = bptt_audit.finish()
        element = x.element_size()
        stat_bytes = sum(value.numel() for value in p.tensors()[:3]) * element
        rows.append({
            "T": length, "logical_storage_audit_seed": seeds[0], "logical_storage": audits,
            "theory": {
                "hel_auxiliary_order": "O(batch*width + width^2 + width*input_dim + readout workspace), constant in T",
                "bptt_saved_order": "O(T*batch*width) at fixed parameter shapes",
                "bptt_tanh_storage_lower_bound_bytes": 2 * length * batch * width * element,
                "hel_two_carrying_states_bytes": 2 * batch * width * element,
                "hel_online_accumulator_bytes": {"one_sided": 2 * stat_bytes, "central": 3 * stat_bytes},
                "both_shared_input_bytes": inputs.numel() * inputs.element_size(),
            },
            "wall_clock": wall,
        })
    return {
        "batch_size": batch, "width": width, "rows": rows,
        "methodology": {
            "hel": "Operator-boundary weak references to unique runtime storages, plus step-boundary allowlist of active and phase-fixed storages. Storage capacities include tensor alias backing bytes and omit native kernel workspace.",
            "bptt": "PyTorch saved_tensors_hooks deduplicate live backing storages at forward end. Terminal and logits bytes are counted separately in the combined total. Backward and allocator workspace are not logical activation metrics.",
            "shared_input": "Full externally materialized forward/reverse input sequence is O(T). HEL selects reverse rows using a descending range and verifies their backing storage identity.",
            "timing": "Uninstrumented gradient plus Adam update for each batch, with synchronous CPU wall measurements and per-sample normalization. Production HEL step guards remain active. Torch dispatch and saved-tensor profiling are separate runs.",
        },
    }


def run_hel_negative_control(phase, violation):
    """Inject into the production phase. The production guard must raise."""
    if phase not in (1, 2, 3):
        raise ValueError("phase must be 1, 2 or 3")
    if violation not in {"tensor_backward", "autograd_backward", "autograd_grad", "retain_trajectory", "retain_cloned_trajectory", "swallowed_autograd_grad"}:
        raise ValueError(f"unknown HEL control {violation}")
    p, x, v, inputs, targets = _diagnostic_case(0, 4, torch.float32)
    retained = []

    def inject(current_phase, step, current_x, current_v):
        if current_phase != phase:
            return
        if violation == "retain_trajectory":
            retained.append((current_x, current_v))
        elif violation == "retain_cloned_trajectory":
            retained.append((current_x.clone(), current_v.clone()))
        elif step == 0:
            if violation == "tensor_backward":
                current_x.sum().backward()
            elif violation == "autograd_backward":
                torch.autograd.backward(current_x.sum())
            elif violation == "autograd_grad":
                torch.autograd.grad(current_x.sum(), current_x)
            else:
                try:
                    torch.autograd.grad(current_x.sum(), current_x)
                except RuntimeError:
                    pass

    hel_gradient(p, x, v, inputs, targets, Dynamics(), epsilon=1e-3, estimator="central", step_hook=inject)


def _negative_controls():
    results = []
    for phase in (1, 2):
        for name, expected in (
            ("tensor_backward", "Tensor.backward"), ("autograd_backward", "autograd.backward"),
            ("autograd_grad", "autograd.grad"), ("swallowed_autograd_grad", "autograd.grad"),
            ("retain_trajectory", "retained trajectory"), ("retain_cloned_trajectory", "retained trajectory"),
        ):
            try:
                run_hel_negative_control(phase, name)
            except RuntimeError as error:
                message = str(error)
            else:
                message = ""
            results.append({"phase": phase, "violation": name, "message": message, "passed": expected in message})
    return results


def _process_peak_rss_bytes():
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum if sys.platform == "darwin" else maximum * 1024


def run_hel(seeds=(0, 1, 2), device="cpu", *, quick=False):
    """Run a strict-JSON HEL benchmark in the calling process."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or str(device) != "cpu":
        raise ValueError("run_hel requires distinct seeds and CPU")
    started = perf_counter()
    before_rss = _process_peak_rss_bytes()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    segment_times = {}
    try:
        segment = perf_counter()
        grid, broken, drift, signs, untouched = _diagnose(seeds, quick)
        segment_times["gradient_diagnostics_seconds"] = perf_counter() - segment
        segment = perf_counter()
        copy = _copy_run(seeds, quick)
        segment_times["copy_paste_seconds"] = perf_counter() - segment
        segment = perf_counter()
        memory = _storage_and_time(seeds, quick)
        segment_times["storage_and_step_timing_seconds"] = perf_counter() - segment
        negatives = _negative_controls()
    finally:
        torch.set_num_threads(threads)

    copy_mean = {
        method: {
            score: sum(row["methods"][method]["heldout_final"][score] for row in copy["runs"]) / len(seeds)
            for score in ("nll", "token_accuracy", "exact_pattern_accuracy")
        }
        for method in _TRAIN_METHODS
    }
    storage_rows = memory["rows"]
    selected_central = [
        value for row in grid if row["dtype"] == "float64" for value in row["comparisons"]
        if value["estimator"] == "central" and value["epsilon"] == 1e-3
    ]
    gates = {
        "bptt_reference_leaves_parameters_inputs_and_grad_buffers_untouched": untouched,
        "terminal_impulse_sign_matches_independent_bptt": all(
            row["correct_sign"]["passed"] and row["wrong_sign_only"]["cosine"] < -0.99 for row in signs
        ),
        "float64_central_recurrent_gradients_match_bptt": all(
            row["recurrent_global"]["passed"] and all(metric["passed"] for metric in row["parameters"].values())
            for row in selected_central
        ),
        "unperturbed_verlet_retraces_main_grid": all(
            row["eps0_backtrace"]["passed"] and row["relative_force_jacobian_skew_at_x0"] < 1e-6 for row in grid
        ),
        "non_self_adjoint_force_changes_jacobian_while_step_is_reversible": all(
            row["relative_force_jacobian_skew_at_x0"] > 0.1 and row["eps0_one_step_backtrace"]["passed"]
            and (row["dtype"] != "float64" or row["eps0_backtrace"]["passed"])
            for row in broken if row["kind"] == "non_self_adjoint"
        ),
        "reversibility_breaks_with_damping_and_explicit_euler": all(
            not row["eps0_backtrace"]["passed"] for row in broken if row["kind"] != "non_self_adjoint"
        ),
        "each_broken_dynamics_degrades_recurrent_gradient": all(
            any(not row["comparison"]["recurrent_global"]["passed"] for row in broken if row["kind"] == kind)
            for kind in _CONTROL_NAMES
        ),
        "copy_uses_common_immutable_batches_and_initialization": all(
            row["initial_parameters_preserved"] and row["training_batches_preserved"]
            and all(item["initial_parameters_sha256"] == row["initial_parameters_sha256"] for item in row["methods"].values())
            for row in copy["runs"]
        ),
        "copy_updates_all_methods_and_cue_is_label_free": all(
            row["label_free_read_and_blank_interval_audited"] and row["parameter_count"] < 20_000
            and all(item["parameter_update_l2"] > 0 and item["performed_updates"] == copy["settings"]["train_steps"] for item in row["methods"].values())
            for row in copy["runs"]
        ),
        "copy_truncation_blocks_delayed_input_gradient": all(
            row["methods"]["single_step_truncated"]["first_update_payload_channel_gradient_l2"] == 0
            and row["methods"]["full_bptt"]["first_update_payload_channel_gradient_l2"] > 0
            for row in copy["runs"]
        ),
        "copy_hel_and_bptt_learn_delayed_symbols": bool(quick) or all(
            row["methods"][method]["heldout_final"]["token_accuracy"] >= 0.85
            and row["methods"][method]["shuffled_payload_probe"]["token_accuracy"] <= 0.25
            for row in copy["runs"] for method in ("hel", "full_bptt")
        ),
        "production_phase_guards_reject_backward_and_retention_injections": all(row["passed"] for row in negatives),
        "logical_hel_storage_is_constant_and_reuses_input": all(
            len({row["logical_storage"][estimator]["peak_auxiliary_bytes"] for row in storage_rows}) == 1
            and all(
                row["logical_storage"][estimator]["additional_reverse_input_buffer_bytes"] == 0
                and row["logical_storage"][estimator]["reverse_input_storage_checks"] == row["T"] * (1 if estimator == "one_sided" else 2)
                and row["logical_storage"][estimator]["observed_dynamics_steps"] == row["T"] * (2 if estimator == "one_sided" else 3)
                and all(guard["pass"] for guard in row["logical_storage"][estimator]["phase_guards"])
                for row in storage_rows
            )
            for estimator in _ESTIMATORS
        ),
        "bptt_actually_saves_and_unpacks_a_linear_tape": all(
            row["logical_storage"]["full_bptt"]["forward_end_saved_activation_bytes_excluding_external"] >= row["theory"]["bptt_tanh_storage_lower_bound_bytes"]
            and row["logical_storage"]["full_bptt"]["saved_tensor_unpack_events"] > 0
            and row["logical_storage"]["full_bptt"]["live_saved_internal_storage_after_gradient_bytes"] == 0
            for row in storage_rows
        ),
    }
    elapsed = perf_counter() - started
    return {
        "schema_version": 1, "gates": gates, "seeds": list(seeds), "device": "cpu", "quick": bool(quick),
        "methods": {
            "gradient_grid": grid, "gradient_controls": broken, "precision_drift": drift,
            "terminal_impulse_sign_control": signs, "copy_paste": copy, "activation_storage": memory,
            "production_negative_controls": negatives,
        },
        "summary": {
            "gradient_thresholds": {"cosine_min": _COSINE_MIN, "relative_l2_max": _RELATIVE_L2_MAX},
            "gradient_grid_counts": _count_gradient_thresholds(grid),
            "long_horizon_counts": _count_gradient_thresholds([row for row in drift if row["T"] == 512]),
            "natural_precision_drift_by_dtype_and_horizon": _precision_summary(drift),
            "broken_dynamics_recurrent_passes": {
                kind: {
                    "cases": sum(row["kind"] == kind for row in broken),
                    "passed": sum(row["comparison"]["recurrent_global"]["passed"] for row in broken if row["kind"] == kind),
                    "whole_trajectory_eps0_passed": sum(row["eps0_backtrace"]["passed"] for row in broken if row["kind"] == kind),
                }
                for kind in _CONTROL_NAMES
            },
            "mean_copy_paste_final_heldout": copy_mean,
        },
        "wall_seconds": elapsed,
        "wall_clock": {
            **segment_times, "total_seconds": elapsed, "torch_intraop_threads": 1,
            "scope": "Synchronous CPU perf_counter from run_hel entry, including audits, data setup and heldout evaluation, excluding imports and serialization.",
            "process_peak_rss_before_bytes": before_rss, "process_peak_rss_after_bytes": _process_peak_rss_bytes(),
            "rss_scope": "Cumulative OS process peak RSS, including imported runtime and prior tracks when integrated; separate from logical tensor storage.",
        },
        "paper": {
            "source": "https://arxiv.org/html/2612.01652v1",
            "comparison": "Section 3.1 and Appendix B.1 supply the Hamiltonian and both contrasts. Here a terminal impulse with a minus sign uses echo-minus-baseline for discrete kick statistics. The small CPU delayed-copy task adapts Appendix F.1 rather than replicating its training scale.",
            "controls": "Damping and explicit Euler break velocity-flip reversal. A skew recurrent term is added directly to force, giving a nonsymmetric spatial Jacobian while the two-kick map stays reversible. All controls use their own exact BPTT reference, with the original local contrast as the tested heuristic.",
        },
    }
