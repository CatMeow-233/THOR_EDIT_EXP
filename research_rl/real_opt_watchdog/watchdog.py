"""Training-only watchdog decisions, checkpoint transactions, and root-forward accounting."""

from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import wraps
from hashlib import sha256
import math
from statistics import median
from time import perf_counter

import numpy as np
import torch


class WatchdogProtocolError(RuntimeError):
    """An action or budget could not be verified."""


@dataclass(frozen=True)
class WatchdogConfig:
    window: int = 16
    min_history: int = 5
    patience: int = 8
    mad_multiplier: float = 6.0
    loss_relative_margin: float = 0.35
    loss_absolute_margin: float = 0.10
    grad_relative_margin: float = 3.0
    grad_absolute_margin: float = 1e-6
    grad_reject_multiplier: float = 3.0
    min_improvement: float = 0.02

    def __post_init__(self):
        if (
            any(type(value) is not int for value in (self.window, self.min_history, self.patience))
            or not 2 <= self.min_history <= self.window or self.patience < 1
        ):
            raise ValueError("Invalid rolling history or rescue patience")
        margins = (
            self.mad_multiplier, self.loss_relative_margin, self.loss_absolute_margin,
            self.grad_relative_margin, self.grad_absolute_margin, self.min_improvement,
        )
        if any(not math.isfinite(value) or value <= 0 for value in margins):
            raise ValueError("Watchdog margins must be positive and finite")
        if not math.isfinite(self.grad_reject_multiplier) or self.grad_reject_multiplier <= 1:
            raise ValueError("The rejection bound must exceed the clipping cap")


@dataclass(frozen=True)
class WatchdogDecision:
    checkpoint_id: int
    action: str
    reason: str
    trigger: str | None
    loss: float | None
    grad_norm: float | None
    history_size: int
    loss_center: float | None
    loss_limit: float | None
    grad_center: float | None
    grad_limit: float | None
    grad_reject_limit: float | None
    grad_cap: float | None
    recovery_loss_limit: float | None
    recovery_misses: int
    recovered: bool
    trusted: bool
    restore_to: int | None
    safe_checkpoint: int | None
    best_checkpoint: int | None
    best_loss: float | None

    def report(self):
        return asdict(self)


def _bounds(values, mad_multiplier, relative, absolute):
    center = median(values)
    mad = median(abs(value - center) for value in values)
    return center, center + max(mad_multiplier * mad, relative * abs(center), absolute)


class ZeroProbeWatchdog:
    """Consume only ordinary training scalars associated with the pre-update state."""

    def __init__(self, config=WatchdogConfig(), *, initial_checkpoint=0):
        if type(initial_checkpoint) is not int or initial_checkpoint < 0:
            raise ValueError("The initial checkpoint ID must be a nonnegative integer")
        self.config = config
        self.initial_checkpoint = initial_checkpoint
        self.safe_checkpoint = None
        self.best_checkpoint = None
        self.best_loss = None
        self._observations = deque(maxlen=config.window)
        self._last_checkpoint_id = initial_checkpoint
        self._recovery_loss_limit = None
        self._misses = 0
        self._stopped = False

    def observe(self, loss, grad_norm, *, checkpoint_id):
        if self._stopped or type(checkpoint_id) is not int or checkpoint_id <= self._last_checkpoint_id:
            raise WatchdogProtocolError("Watchdog observations require new attempts before stop")
        if type(loss) not in (float, int) or type(grad_norm) not in (float, int):
            raise TypeError("The watchdog accepts Python training scalars only")
        self._last_checkpoint_id = checkpoint_id
        config = self.config
        history_size = len(self._observations)
        loss_center = loss_limit = grad_center = grad_limit = reject_limit = None
        if history_size >= config.min_history:
            losses, norms = zip(*self._observations)
            loss_center, loss_limit = _bounds(
                losses, config.mad_multiplier, config.loss_relative_margin, config.loss_absolute_margin,
            )
            grad_center, grad_limit = _bounds(
                norms, config.mad_multiplier, config.grad_relative_margin, config.grad_absolute_margin,
            )
            reject_limit = config.grad_reject_multiplier * grad_limit

        trigger = grad_cap = restore_to = None
        action, reason = "accept", "within_training_bounds"
        if not math.isfinite(loss):
            action, trigger = "reject", "nonfinite_training_loss"
        elif not math.isfinite(grad_norm) or grad_norm < 0:
            action, trigger = "reject", "invalid_gradient_norm"
        elif loss_limit is not None and loss > loss_limit:
            action, trigger = "reject", "training_loss_spike"
        elif reject_limit is not None and grad_norm > reject_limit:
            action, trigger = "reject", "extreme_gradient_norm"
        elif grad_limit is not None and grad_norm > grad_limit:
            action, trigger, grad_cap = "clip", "gradient_norm_spike", grad_limit

        recovered = False
        if action in ("clip", "reject"):
            if self._misses == 0:
                # Freeze the recovery band before the offending observation.
                # A loss spike must come down by at least the configured margin.
                if loss_center is not None:
                    self._recovery_loss_limit = loss_center + config.min_improvement
                    if trigger == "training_loss_spike":
                        self._recovery_loss_limit = min(
                            self._recovery_loss_limit, loss - config.min_improvement,
                        )
            self._misses += 1
            reason = trigger
            if self._misses >= config.patience:
                action, reason, grad_cap = "stop", "rescue_patience_exhausted", None
                restore_to = self.best_checkpoint
                self._stopped = True
            elif action == "reject":
                restore_to = self.safe_checkpoint
            if action in ("reject", "stop") and restore_to is None:
                restore_to = self.initial_checkpoint
        elif self._misses:
            recovered = self._recovery_loss_limit is None or loss <= self._recovery_loss_limit
            if recovered:
                reason = "recovered_training_loss"
                self._misses, self._recovery_loss_limit = 0, None
            else:
                reason = "within_action_bounds_but_outside_recovery_band"
        elif loss_limit is None:
            reason = "warming_training_history"

        trusted = action == "accept" and self._misses == 0
        if trusted:
            self._observations.append((float(loss), float(grad_norm)))
            self.safe_checkpoint = checkpoint_id
            if self.best_loss is None or loss < self.best_loss:
                self.best_checkpoint, self.best_loss = checkpoint_id, float(loss)

        return WatchdogDecision(
            checkpoint_id=checkpoint_id, action=action, reason=reason, trigger=trigger,
            loss=float(loss) if math.isfinite(loss) else None,
            grad_norm=float(grad_norm) if math.isfinite(grad_norm) else None,
            history_size=history_size, loss_center=loss_center, loss_limit=loss_limit,
            grad_center=grad_center, grad_limit=grad_limit, grad_reject_limit=reject_limit,
            grad_cap=grad_cap, recovery_loss_limit=self._recovery_loss_limit, recovery_misses=self._misses,
            recovered=recovered, trusted=trusted, restore_to=restore_to,
            safe_checkpoint=self.safe_checkpoint, best_checkpoint=self.best_checkpoint, best_loss=self.best_loss,
        )


def _digest(value):
    digest = sha256()
    finite = True

    def field(raw):
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)

    def visit(item):
        nonlocal finite
        if isinstance(item, torch.Tensor):
            cpu = item.detach().to("cpu").contiguous()
            field(repr(("tensor", str(item.dtype), tuple(item.shape), str(item.device))).encode())
            field(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
            if cpu.is_floating_point() or cpu.is_complex():
                numeric = cpu.float() if cpu.dtype == torch.bfloat16 else cpu
                finite &= bool(np.isfinite(numeric.numpy()).all())
        elif isinstance(item, Mapping):
            field(repr(("mapping", len(item))).encode())
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            field(repr((type(item).__name__, len(item))).encode())
            for child in item:
                visit(child)
        elif item is None or isinstance(item, (bool, int, float, str, bytes, torch.dtype, torch.device)):
            field(repr((type(item).__name__, item)).encode())
            if isinstance(item, float):
                finite &= math.isfinite(item)
        else:
            raise TypeError(f"Unsupported checkpoint state: {type(item).__name__}")

    visit(value)
    return digest.hexdigest(), finite


@dataclass(frozen=True)
class StateDigest:
    step: int
    model_sha256: str
    optimizer_sha256: str
    scheduler_sha256: str
    rng_sha256: str
    extra_sha256: str
    finite: bool


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: int
    digest: StateDigest
    _state: tuple

    @property
    def step(self):
        return self.digest.step


class CheckpointStore:
    """Checkpoint trainable parameters and all state needed to resume their update."""

    def __init__(self, named_parameters, optimizer, *, scheduler=None, extra_state=None):
        self.parameters = dict(named_parameters)
        if not self.parameters or not all(parameter.requires_grad for parameter in self.parameters.values()):
            raise ValueError("CheckpointStore requires the named trainable parameters")
        saved_ids = [id(parameter) for parameter in self.parameters.values()]
        optimizer_ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
        if len(saved_ids) != len(set(saved_ids)) or sorted(saved_ids) != sorted(optimizer_ids):
            raise ValueError("CheckpointStore parameters must equal the optimizer's parameters")
        self.optimizer, self.scheduler, self.extra_state = optimizer, scheduler, extra_state
        self._evidence = hasattr(optimizer, "last_step_evidence")
        devices = {parameter.device for parameter in self.parameters.values()}
        self._cuda_devices = sorted(device.index for device in devices if device.type == "cuda")
        self._mps = any(device.type == "mps" for device in devices)

    def _get_state(self):
        rng = {"cpu": torch.get_rng_state()}
        if self._mps:
            rng["mps"] = torch.mps.get_rng_state()
        for device in self._cuda_devices:
            rng[f"cuda:{device}"] = torch.cuda.get_rng_state(device)
        diagnostics = self.optimizer.last_step_evidence if self._evidence else None
        return (
            {name: parameter.detach() for name, parameter in self.parameters.items()},
            self.optimizer.state_dict(),
            self.scheduler.state_dict() if self.scheduler is not None else None,
            rng,
            (diagnostics, self.extra_state[0]() if self.extra_state is not None else None),
        )

    @staticmethod
    def _summarize(state, step):
        summaries = [_digest(part) for part in state]
        return StateDigest(step, *(digest for digest, _ in summaries), all(finite for _, finite in summaries))

    def capture(self, checkpoint_id, *, step):
        if type(checkpoint_id) is not int or checkpoint_id < 0 or type(step) is not int or step < 0:
            raise ValueError("A checkpoint requires nonnegative integer attempt and step indices")
        state = deepcopy(self._get_state())
        return Checkpoint(checkpoint_id, self._summarize(state, step), state)

    def digest(self, *, step):
        return self._summarize(self._get_state(), step)

    @torch.no_grad()
    def restore(self, checkpoint):
        if self._summarize(checkpoint._state, checkpoint.step) != checkpoint.digest:
            raise WatchdogProtocolError("Checkpoint contents changed after capture")
        parameters, optimizer, scheduler, rng, extra = deepcopy(checkpoint._state)
        for name, parameter in self.parameters.items():
            parameter.copy_(parameters[name])
            parameter.grad = None
        self.optimizer.load_state_dict(optimizer)
        if self.scheduler is not None:
            self.scheduler.load_state_dict(scheduler)
        if self._evidence:
            self.optimizer.last_step_evidence = extra[0]
        if self.extra_state is not None:
            self.extra_state[1](extra[1])
        torch.set_rng_state(rng["cpu"])
        if self._mps:
            torch.mps.set_rng_state(rng["mps"])
        for device in self._cuda_devices:
            torch.cuda.set_rng_state(rng[f"cuda:{device}"], device)
        return self.verify_restore(checkpoint)

    def verify_restore(self, checkpoint):
        actual = self.digest(step=checkpoint.step)
        if actual != checkpoint.digest or any(p.grad is not None for p in self.parameters.values()):
            raise WatchdogProtocolError("Restored model, optimizer, schedule, RNG or gradients differ")
        return actual


@dataclass(frozen=True)
class ActionReceipt:
    decision: WatchdogDecision
    step: int
    updated: bool
    before: StateDigest
    after: StateDigest
    restored_checkpoint: int | None = None
    restore_verified: bool = False
    applied_grad_norm: float | None = None

    def report(self):
        report = asdict(self)
        report["actual_stop_attempt"] = self.decision.checkpoint_id if self.decision.action == "stop" else None
        report["actual_stop_optimizer_step"] = self.step if self.decision.action == "stop" else None
        return report


def _training_state_equal(left, right):
    # The real training forward and backward may consume RNG before the decision.
    return (
        left.model_sha256, left.optimizer_sha256, left.scheduler_sha256, left.extra_sha256,
    ) == (
        right.model_sha256, right.optimizer_sha256, right.scheduler_sha256, right.extra_sha256,
    )


def _apply_gradient_cap(store, observed_norm, cap):
    if not 0 < cap < observed_norm:
        raise WatchdogProtocolError("A limit action requires a finite active gradient cap")
    parameters = tuple(store.parameters.values())
    prior = torch.nn.utils.clip_grad_norm_(parameters, cap, error_if_nonfinite=True).item()
    after = torch.nn.utils.get_total_norm(
        [parameter.grad for parameter in parameters if parameter.grad is not None], error_if_nonfinite=True,
    ).item()
    if not math.isclose(prior, observed_norm, rel_tol=1e-5, abs_tol=1e-8) or not (
        after < prior and after <= cap + max(1e-8, 1e-5 * cap)
    ):
        raise WatchdogProtocolError("Gradient cap did not match the observed or applied norm")
    return after


def execute_decision(decision, store, checkpoints, *, before, update, grad_norm):
    """Apply exactly one candidate update, or restore and verify a selected checkpoint."""
    if before.checkpoint_id != decision.checkpoint_id:
        raise WatchdogProtocolError("Decision and pre-update snapshot refer to different attempts")
    original = store.digest(step=before.step)
    observed_norm = float(grad_norm) if math.isfinite(grad_norm) else None
    if observed_norm != decision.grad_norm or not _training_state_equal(original, before.digest):
        raise WatchdogProtocolError("Live training state differs from the decision's pre-update state")
    if decision.action in ("reject", "stop"):
        target = checkpoints.get(decision.restore_to)
        if target is None or target.checkpoint_id != decision.restore_to or not target.digest.finite:
            raise WatchdogProtocolError("Rollback requires the selected finite checkpoint")
        selected = decision.best_checkpoint if decision.action == "stop" else decision.safe_checkpoint
        if selected is not None and selected != decision.restore_to:
            raise WatchdogProtocolError("Rollback target differs from the selected checkpoint")
        if target.checkpoint_id >= before.checkpoint_id:
            raise WatchdogProtocolError("Rollback cannot select the current or a future attempt")
        store.restore(target)
        restored = store.verify_restore(target)
        return ActionReceipt(decision, target.step, False, original, restored, target.checkpoint_id, True)
    if decision.action not in ("accept", "clip") or not before.digest.finite:
        raise WatchdogProtocolError("Only an accepted action can update a finite pre-update state")

    optimizer_calls = 0

    def count_update(_optimizer, _args, _kwargs):
        nonlocal optimizer_calls
        optimizer_calls += 1
        if optimizer_calls > 1:
            raise WatchdogProtocolError("An attempt may perform only one optimizer update")

    hook = store.optimizer.register_step_pre_hook(count_update)
    try:
        applied = (
            _apply_gradient_cap(store, grad_norm, decision.grad_cap) if decision.action == "clip"
            else observed_norm
        )
        update()
        step = before.step + 1
        after = store.digest(step=step)
        prior_epoch = before._state[2].get("last_epoch") if store.scheduler is not None else None
        if prior_epoch is not None and store.scheduler.last_epoch != prior_epoch + 1:
            raise WatchdogProtocolError("Candidate scheduler did not advance exactly one step")
        if optimizer_calls != 1 or not after.finite or (
            original.model_sha256 == after.model_sha256 and original.optimizer_sha256 == after.optimizer_sha256
        ):
            raise WatchdogProtocolError("Candidate optimizer update was missing, duplicated, nonfinite or inert")
    except BaseException:
        store.restore(before)
        raise
    finally:
        hook.remove()
    return ActionReceipt(decision, step, True, original, after, applied_grad_norm=applied)


@dataclass
class _ForwardScope:
    phase: str
    label: str | int
    expected: int | None
    forwards: int = 0


class RootForwardLedger:
    """Count calls at the root module's forward, including failed and direct calls."""

    _EVALUATION_PHASES = ("development_evaluation", "public_holdout", "fair_evaluation")

    def __init__(self, root, *, training_forwards=1, synchronize=lambda: None, clock=perf_counter):
        if type(training_forwards) is not int or training_forwards < 1:
            raise ValueError("The bare arm must specify a positive per-attempt forward budget")
        self.root = root
        self.training_forwards, self.synchronize, self.clock = training_forwards, synchronize, clock
        self._active = False
        self._used = False
        self._current = None
        self._last_attempt = 0
        self._violations = []
        self._unscoped = 0
        self._rows = {name: [] for name in ("training", *self._EVALUATION_PHASES)}

    def _violate(self, message):
        self._violations.append(message)
        raise WatchdogProtocolError(message)

    def __enter__(self):
        if self._used or getattr(self.root, "_real_opt_watchdog_ledger", None) is not None:
            self._violate("A root forward ledger can be attached only once at a time")
        previous = self.root.forward
        self._previous_instance_forward = vars(self.root).get("forward")
        self._had_instance_forward = "forward" in vars(self.root)

        @wraps(previous)
        def counted_forward(*args, **kwargs):
            scope = self._current
            if scope is None:
                self._unscoped += 1
                self._violate("Root forward occurred outside an accounting scope")
            scope.forwards += 1
            if scope.expected is not None and scope.forwards > scope.expected:
                self._violate(f"{scope.phase} {scope.label} exceeded its root forward budget")
            if self._violations:
                raise WatchdogProtocolError(self._violations[-1])
            return previous(*args, **kwargs)

        self._counted_forward = counted_forward
        self._wall_start = self.clock()
        self.root.forward = counted_forward
        self.root._real_opt_watchdog_ledger = self
        self._active = self._used = True
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        replaced = self.root.forward is not self._counted_forward
        if self._had_instance_forward:
            self.root.forward = self._previous_instance_forward
        else:
            del self.root.forward
        del self.root._real_opt_watchdog_ledger
        self._active = False
        if replaced:
            self._violations.append("The root forward counter was replaced during accounting")
        if self._violations and exc_type is None:
            raise WatchdogProtocolError(self._violations[-1])

    @contextmanager
    def _scope(self, scope):
        if not self._active or self._current is not None or self._violations:
            self._violate("Forward scopes must be active, disjoint and free of earlier violations")
        if self.root.forward is not self._counted_forward:
            self._violate("The root forward counter is missing before the scope")
        self._current = scope
        start = self.clock()
        completed = False
        try:
            self.synchronize()
            yield
            self.synchronize()
            completed = True
        finally:
            try:
                if not completed:
                    self.synchronize()
            finally:
                end = self.clock()
                violates = scope.expected is not None and scope.forwards != scope.expected
                missing_counter = self.root.forward is not self._counted_forward
                self._current = None
                self._rows[scope.phase].append({
                    "attempt" if scope.phase == "training" else "label": scope.label,
                    "forwards": scope.forwards,
                    "expected_forwards": scope.expected,
                    "completed": completed and not (violates or missing_counter or self._violations),
                    "elapsed_seconds": end - start,
                    "wall_end_seconds": end - self._wall_start,
                })
                if violates:
                    self._violate(
                        f"{scope.phase} {scope.label} counted {scope.forwards} root forwards, "
                        f"expected {scope.expected}"
                    )
                if missing_counter:
                    self._violate("The root forward counter was replaced during the scope")
                if self._violations:
                    raise WatchdogProtocolError(self._violations[-1])

    @contextmanager
    def train_attempt(self, attempt):
        if type(attempt) is not int or attempt <= self._last_attempt:
            self._violate("Training attempts must use strictly increasing IDs, including retries")
        with self._scope(_ForwardScope("training", attempt, self.training_forwards)):
            self._last_attempt = attempt
            yield

    def phase(self, phase, label, *, expected=None):
        if phase not in self._EVALUATION_PHASES or type(label) not in (str, int):
            raise ValueError("Evaluation requires a separate named accounting phase")
        if expected is not None and (type(expected) is not int or expected < 0):
            raise ValueError("An evaluation budget must be a nonnegative integer")
        return self._scope(_ForwardScope(phase, label, expected))

    def report(self):
        rows = deepcopy(self._rows)
        return {
            **rows,
            "training_forwards_per_attempt": self.training_forwards,
            "totals": {phase: sum(row["forwards"] for row in series) for phase, series in rows.items()},
            "unscoped_forwards": self._unscoped,
            "violations": list(self._violations),
            "valid": not self._violations,
        }


def paired_cutoffs(first_training_rows, second_training_rows):
    """Compare genuinely completed attempts and wall-clock checkpoints, without padding."""
    def validate(rows):
        previous_attempt, previous_wall = 0, 0.0
        for row in rows:
            attempt = row["attempt"]
            end, elapsed = row["wall_end_seconds"], row["elapsed_seconds"]
            if (
                type(attempt) is not int or attempt <= previous_attempt
                or not math.isfinite(end) or not math.isfinite(elapsed)
                or end < previous_wall or not 0 <= elapsed <= end - previous_wall + 1e-9
                or row["forwards"] != row["expected_forwards"]
            ):
                raise WatchdogProtocolError("Invalid training timeline or root forward count")
            previous_attempt, previous_wall = attempt, end

    rows_by_arm = tuple(tuple(rows) for rows in (first_training_rows, second_training_rows))
    for rows in rows_by_arm:
        validate(rows)
    common_prefix = []
    for first, second in zip(*rows_by_arm):
        if first["attempt"] != second["attempt"] or not (first["completed"] and second["completed"]):
            break
        if first["forwards"] != second["forwards"]:
            raise WatchdogProtocolError("Paired arms consumed different forwards for an equal attempt")
        common_prefix.append(first["attempt"])
    completed = tuple(tuple(row for row in rows if row["completed"]) for rows in rows_by_arm)
    common_wall = min(rows[-1]["wall_end_seconds"] if rows else 0.0 for rows in completed)
    wall_attempts = [
        next((row["attempt"] for row in reversed(rows) if row["wall_end_seconds"] <= common_wall), None)
        for rows in completed
    ]
    return {
        "equal_completed_attempts": len(common_prefix),
        "equal_attempt": common_prefix[-1] if common_prefix else None,
        "common_wall_seconds": common_wall,
        "wall_attempts": wall_attempts,
        "terminal_attempts": [rows[-1]["attempt"] if rows else None for rows in completed],
        "completed_attempts": [len(rows) for rows in completed],
    }
