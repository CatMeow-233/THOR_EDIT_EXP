"""Two-kick echo learning and independent differentiable Verlet reference."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
import weakref

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from .guards import AuditViolation, PhaseGuard


@dataclass(frozen=True)
class Parameters:
    w_raw: Tensor
    bias: Tensor
    input_weight: Tensor
    read_weight: Tensor
    read_bias: Tensor

    def tensors(self) -> tuple[Tensor, ...]:
        return self.w_raw, self.bias, self.input_weight, self.read_weight, self.read_bias


@dataclass(frozen=True)
class Dynamics:
    dt: float = 0.12
    kind: str = "verlet"
    damping: float = 0.32
    skew: float = 0.75

    def recurrent(self, w_raw: Tensor) -> Tensor:
        symmetric = (w_raw + w_raw.T) * 0.5
        if self.kind == "non_self_adjoint":
            return symmetric + self.skew * (w_raw - w_raw.T)
        return symmetric


PARAMETER_NAMES = ("Wraw", "b", "B", "read_weight", "read_bias")
StepHook = Callable[[int, int, Tensor, Tensor], None]


def hamiltonian(p: Parameters, x: Tensor, v: Tensor, u: Tensor) -> Tensor:
    """Per-example scalar Hamiltonian, including the input at the current kick."""
    activation = x.tanh()
    symmetric = (p.w_raw + p.w_raw.T) * 0.5
    return (
        v.square().sum(dim=-1) * 0.5
        + (activation * (activation @ symmetric.T)).sum(dim=-1) * 0.5
        + activation @ p.bias
        + (activation * (u @ p.input_weight.T)).sum(dim=-1)
    )


def _force(activation: Tensor, recurrent_t: Tensor, offset: Tensor) -> Tensor:
    return (activation.square() - 1) * torch.addmm(offset, activation, recurrent_t)


def _core_step(x, v, u, p, recurrent_t, dynamics):
    dt = dynamics.dt
    half_dt = 0.5 * dt
    offset = torch.addmm(p.bias, u, p.input_weight.T)
    a0 = x.tanh()
    f0 = _force(a0, recurrent_t, offset)
    if dynamics.kind == "euler":
        next_x = torch.add(x, v, alpha=dt)
        return next_x, torch.add(v, f0, alpha=dt), a0, next_x.tanh()
    if dynamics.kind == "damped":
        f0 = torch.add(f0, v, alpha=-dynamics.damping)
    half_v = torch.add(v, f0, alpha=half_dt)
    next_x = torch.add(x, half_v, alpha=dt)
    a1 = next_x.tanh()
    f1 = _force(a1, recurrent_t, offset)
    if dynamics.kind == "damped":
        f1 = torch.add(f1, half_v, alpha=-dynamics.damping)
    return next_x, torch.add(half_v, f1, alpha=half_dt), a0, a1


def _accumulate(sums, a0, a1, u, half_dt):
    # Each kick sees this same input. Wraw differentiates sym(Wraw) in H.
    weight, bias, input_weight = sums
    weight.addmm_(a0.T, a0, alpha=0.5 * half_dt)
    weight.addmm_(a1.T, a1, alpha=0.5 * half_dt)
    endpoints = a0 + a1
    bias.add_(endpoints.sum(dim=0), alpha=half_dt)
    input_weight.addmm_(endpoints.T, u, alpha=half_dt)


def _storage(tensor: Tensor):
    storage = tensor.untyped_storage()
    return storage._cdata, storage.nbytes(), storage


def _storage_sizes(tensors):
    if isinstance(tensors, Tensor):
        tensors = (tensors,)
    sizes = {}
    for tensor in tensors:
        identity, size, _ = _storage(tensor)
        sizes[identity] = size
    return sizes


class EchoStorageAudit(TorchDispatchMode):
    """Track unique live backing storage without retaining tensors or storage.

    At an operator boundary, results and the operand temporaries are both live.
    At a step boundary, only the explicitly passed phase state may be live.
    """

    def __init__(self, external: tuple[Tensor, ...], inputs: Tensor):
        super().__init__()
        self._external = _storage_sizes((*external, inputs))
        self._input = _storage_sizes(inputs)
        self._live = {}
        self._persistent = {}
        self.peak_auxiliary_bytes = 0
        self.peak_temporary_bytes = 0
        self.terminal_bytes = 0
        self.peak_accumulator_bytes = 0
        self.peak_loop_carried_bytes = 0
        self.peak_observed_bytes = 0
        self.reverse_storage_checks = 0
        self.reverse_buffer_bytes = 0
        self.boundary_checks = 0
        self.operators = 0
        self.phase = 0
        self.phase_guards = []

    def _register(self, tensor):
        identity, size, storage = _storage(tensor)
        if identity not in self._external:
            self._live[identity] = (size, weakref.ref(storage))

    def _snapshot(self):
        self._live = {
            identity: record for identity, record in self._live.items() if record[1]() is not None
        }
        return {identity: record[0] for identity, record in self._live.items()}

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        result = function(*args, **(kwargs or {}))
        for item in torch.utils._pytree.tree_leaves(result):
            if isinstance(item, Tensor):
                self._register(item)
        current = self._snapshot()
        total = sum(current.values())
        temporary = sum(size for key, size in current.items() if key not in self._persistent)
        self.peak_auxiliary_bytes = max(self.peak_auxiliary_bytes, total)
        self.peak_temporary_bytes = max(self.peak_temporary_bytes, temporary)
        self.peak_observed_bytes = max(self.peak_observed_bytes, total + sum(self._external.values()))
        self.operators += 1
        return result

    def phase_start(self, phase, x, v, fixed, terminal, accumulators):
        self.phase = phase
        self.terminal_bytes = max(self.terminal_bytes, sum(_storage_sizes(terminal).values()))
        self.peak_accumulator_bytes = max(
            self.peak_accumulator_bytes, sum(_storage_sizes(accumulators).values())
        )
        self.boundary(x, v, fixed)

    def boundary(self, x, v, fixed, step_input=None):
        self.boundary_checks += 1
        if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
            raise RuntimeError(f"HEL Phase {self.phase} autograd tape is enabled")
        if x.requires_grad or v.requires_grad or x.grad_fn is not None or v.grad_fn is not None:
            raise RuntimeError(f"HEL Phase {self.phase} retained autograd graph")
        state = _storage_sizes((x, v))
        self.peak_loop_carried_bytes = max(self.peak_loop_carried_bytes, sum(state.values()))
        self._persistent = _storage_sizes(fixed) | state
        current = self._snapshot()
        unexpected = current.keys() - self._persistent.keys()
        if step_input is not None and self.phase != 1:
            self.reverse_storage_checks += 1
            self.reverse_buffer_bytes = max(
                self.reverse_buffer_bytes,
                sum(size for key, size in _storage_sizes(step_input).items() if key not in self._input),
            )
        if unexpected:
            size = sum(current[key] for key in unexpected)
            raise RuntimeError(f"HEL Phase {self.phase} retained trajectory storage: {size} bytes")

    def report(self):
        return {
            "peak_auxiliary_bytes": self.peak_auxiliary_bytes,
            "peak_operator_temporary_bytes": self.peak_temporary_bytes,
            "terminal_bytes": self.terminal_bytes,
            "peak_online_accumulator_bytes": self.peak_accumulator_bytes,
            "peak_loop_carried_state_bytes": self.peak_loop_carried_bytes,
            "additional_reverse_input_buffer_bytes": self.reverse_buffer_bytes,
            "shared_input_bytes": sum(self._input.values()),
            "external_tensor_bytes_including_shared_input": sum(self._external.values()),
            "peak_observed_tensor_bytes_including_external": self.peak_observed_bytes,
            "boundary_checks": self.boundary_checks,
            "observed_dynamics_steps": sum(row["retention_observations"] for row in self.phase_guards),
            "reverse_input_storage_checks": self.reverse_storage_checks,
            "operators_observed": self.operators,
            "retained_trajectory_bytes": 0,
            "autograd_tape_enabled": False,
            "phase_guards": self.phase_guards,
        }


def _echo_pass(
    p, x, v, inputs, dynamics, recurrent_t, sums, order, *, phase, hook, audit, fixed, guard=None,
):
    for pass_step, source in enumerate(order):
        u = inputs[source]
        x, v, a0, a1 = _core_step(x, v, u, p, recurrent_t, dynamics)
        if sums:
            _accumulate(sums, a0, a1, u, dynamics.dt * 0.5)
        del a0, a1
        if guard is not None:
            guard.observe_state(x, v)
        if hook is not None:
            hook(phase, pass_step, x, v)
        if guard is not None:
            guard.observe_retained(x, v)
        if audit is not None:
            audit.boundary(x, v, fixed, u)
    return x, v


def _new_sums(p):
    return tuple(torch.zeros_like(value) for value in p.tensors()[:3])


def _read_logits(p, x, targets):
    slots, = targets.shape[1:]
    return F.linear(x.tanh(), p.read_weight, p.read_bias).reshape(x.shape[0], slots, -1)


def terminal_readout(p, x, targets):
    """Mean categorical NLL and exact local VJPs into x and the readout."""
    activation = x.tanh()
    logits = F.linear(activation, p.read_weight, p.read_bias)
    slots, = targets.shape[1:]
    log_prob = logits.reshape(x.shape[0], slots, -1).log_softmax(dim=-1)
    labels = targets.unsqueeze(-1)
    loss = -log_prob.gather(-1, labels).mean()
    delta = log_prob.exp()
    delta.scatter_add_(-1, labels, -torch.ones_like(labels, dtype=x.dtype))
    delta = delta.reshape_as(logits) / targets.numel()
    dx = (delta @ p.read_weight) * (1 - activation.square())
    return loss, dx, (delta.T @ activation, delta.sum(dim=0))


def _guarded_pass(p, x, v, inputs, dynamics, recurrent_t, sums, order, *, phase, hook, audit, fixed, targets=None):
    label = f"HEL Phase {phase}"
    guard = PhaseGuard(label, max_trajectory_states=2)
    try:
        with guard:
            guard.track(*p.tensors())
            output = _echo_pass(
                p, x, v, inputs, dynamics, recurrent_t, sums, order,
                phase=phase, hook=hook, audit=audit, fixed=fixed, guard=guard,
            )
            readout = None if targets is None else terminal_readout(p, output[0], targets)
    except AuditViolation as error:
        if str(error).startswith(label):
            raise
        raise AuditViolation(f"{label}: {error}") from error
    if audit is not None:
        audit.phase_guards.append(guard.report())
    return output, readout


def hel_gradient(
    p: Parameters, x0: Tensor, v0: Tensor, inputs: Tensor, targets: Tensor, dynamics: Dynamics,
    *, epsilon: float, estimator: str, step_hook: StepHook | None = None,
    audit: EchoStorageAudit | None = None,
):
    """Return terminal loss and gradients from two or three forward passes."""
    if estimator not in ("one_sided", "central") or epsilon == 0:
        raise ValueError("HEL needs a nonzero epsilon and a supported estimator")
    if step_hook is not None and audit is None:
        audit = EchoStorageAudit((*p.tensors(), x0, v0, targets), inputs)
    reverse = range(len(inputs) - 1, -1, -1)
    with torch.inference_mode(), audit if audit is not None else nullcontext():
        recurrent_t = dynamics.recurrent(p.w_raw).T
        forward_sums = _new_sums(p)
        fixed = (recurrent_t, *forward_sums)
        if audit is not None:
            audit.phase_start(1, x0, v0, fixed, (), forward_sums)
        terminal, (loss, dx, head_gradient) = _guarded_pass(
            p, x0, v0, inputs, dynamics, recurrent_t, forward_sums, range(len(inputs)),
            phase=1, hook=step_hook, audit=audit, fixed=fixed, targets=targets,
        )
        x_t, v_t = terminal
        positive_sums = _new_sums(p)
        echoes = [(2, epsilon, positive_sums)]
        if estimator == "central":
            negative_sums = _new_sums(p)
            echoes.append((3, -epsilon, negative_sums))
        all_sums = (*forward_sums, *positive_sums)
        if estimator == "central":
            all_sums += negative_sums
        fixed = (recurrent_t, loss, dx, *head_gradient, *terminal, *all_sums)
        for phase, perturbation, sums in echoes:
            # p_v(0) = -v_T - epsilon * dL/dx_T. With this sign, the
            # discrete virtual-work contrast is echo minus inference.
            echo_v = torch.add(-v_t, dx, alpha=-perturbation)
            if audit is not None:
                audit.phase_start(phase, x_t, echo_v, fixed, terminal, all_sums)
            _guarded_pass(
                p, x_t, echo_v, inputs, dynamics, recurrent_t, sums, reverse,
                phase=phase, hook=step_hook, audit=audit, fixed=(*fixed, echo_v),
            )
            del echo_v
        if estimator == "central":
            source, scale = negative_sums, 0.5 / epsilon
        else:
            source, scale = forward_sums, 1.0 / epsilon
        core_gradient = tuple(a.sub_(b).mul_(scale) for a, b in zip(positive_sums, source))
        return loss, (*core_gradient, *head_gradient)


@torch.inference_mode()
def free_echo(p, x0, v0, inputs, dynamics):
    """Independent zero-impulse round trip over original input storage."""
    recurrent_t = dynamics.recurrent(p.w_raw).T
    x_t, v_t = _echo_pass(
        p, x0, v0, inputs, dynamics, recurrent_t, (), range(len(inputs)),
        phase=1, hook=None, audit=None, fixed=(),
    )
    return _echo_pass(
        p, x_t, -v_t, inputs, dynamics, recurrent_t, (), range(len(inputs) - 1, -1, -1),
        phase=2, hook=None, audit=None, fixed=(),
    )


def _reference_step(p, x, v, u, w, dynamics):
    """Separate, differentiable equations for the BPTT ground truth."""
    drive = torch.addmm(p.bias, u, p.input_weight.T)

    def acceleration(position, velocity):
        activation = torch.tanh(position)
        force = (activation.square() - 1) * torch.addmm(drive, activation, w.T)
        if dynamics.kind == "damped":
            force = torch.add(force, velocity, alpha=-dynamics.damping)
        return force

    if dynamics.kind == "euler":
        return torch.add(x, v, alpha=dynamics.dt), torch.add(v, acceleration(x, v), alpha=dynamics.dt)
    half = dynamics.dt / 2
    v_half = torch.add(v, acceleration(x, v), alpha=half)
    next_x = torch.add(x, v_half, alpha=dynamics.dt)
    return next_x, torch.add(v_half, acceleration(next_x, v_half), alpha=half)


def bptt_gradient(p, x, v, inputs, targets, dynamics, *, truncate=False, forward_end=None):
    """Exact BPTT or a true single-step detached-state reference."""
    with torch.enable_grad():
        p = Parameters(*(item.detach().requires_grad_() for item in p.tensors()))
        x, v = x.detach(), v.detach()
        if truncate:
            with torch.no_grad():
                w = dynamics.recurrent(p.w_raw)
                for index in range(len(inputs) - 1):
                    x, v = _reference_step(p, x, v, inputs[index], w, dynamics)
        w = dynamics.recurrent(p.w_raw)
        for index in range(len(inputs) - 1 if truncate else 0, len(inputs)):
            x, v = _reference_step(p, x, v, inputs[index], w, dynamics)
        logits = _read_logits(p, x, targets)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if forward_end is not None:
            forward_end(x, v, logits, loss)
        gradients = torch.autograd.grad(loss, p.tensors())
        return loss.detach(), gradients


@torch.inference_mode()
def local_eligibility_gradient(p, x, v, inputs, targets, dynamics):
    """Causal per-neuron two-state eligibility with cross-neuron Jacobian removed."""
    batch, hidden = x.shape
    in_features = inputs.shape[-1]
    x_trace = x.new_zeros(batch, hidden, hidden + 1 + in_features)
    v_trace = torch.zeros_like(x_trace)
    w = dynamics.recurrent(p.w_raw)
    half = 0.5 * dynamics.dt

    def trace_kick(activation, u, offset):
        slope = 1 - activation.square()
        field = torch.addmm(offset, activation, w.T)
        self_jacobian = 2 * activation * slope * field - slope.square() * w.diagonal()
        v_trace.addcmul_(self_jacobian.unsqueeze(-1), x_trace, value=half)
        scaled_slope = -half * slope
        v_trace[:, :, :hidden].addcmul_(scaled_slope.unsqueeze(-1), activation.unsqueeze(1))
        v_trace[:, :, hidden].add_(scaled_slope)
        v_trace[:, :, hidden + 1:].addcmul_(scaled_slope.unsqueeze(-1), u.unsqueeze(1))

    for index in range(len(inputs)):
        u = inputs[index]
        x, v, a0, a1 = _core_step(x, v, u, p, w.T, dynamics)
        offset = torch.addmm(p.bias, u, p.input_weight.T)
        trace_kick(a0, u, offset)
        x_trace.add_(v_trace, alpha=dynamics.dt)
        trace_kick(a1, u, offset)
    loss, dx, head_gradient = terminal_readout(p, x, targets)
    gradients = (dx.unsqueeze(-1) * x_trace).sum(dim=0)
    raw = gradients[:, :hidden]
    return loss, ((raw + raw.T) * 0.5, gradients[:, hidden], gradients[:, hidden + 1:], *head_gradient)


@torch.inference_mode()
def predict(p, x, v, inputs, targets, dynamics):
    recurrent_t = dynamics.recurrent(p.w_raw).T
    x, _ = _echo_pass(
        p, x, v, inputs, dynamics, recurrent_t, (), range(len(inputs)),
        phase=1, hook=None, audit=None, fixed=(),
    )
    return _read_logits(p, x, targets)
