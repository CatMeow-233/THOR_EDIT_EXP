"""Runtime audit primitives for single-process forward-only experiments.

Integration contract:
    ZeroBackpropGuard(*modules).check(), .attempts, .report()
    ForwardBudget(expected=None).observe(model, kind="target")
    ForwardBudget.wrap(kind, fn), .call(kind, fn, *args, **kwargs)
    ForwardBudget.record(kind, n=1), .phase(name, step=None), .check(expected=None)
    ForwardBudget.report()
    ForwardBudget.check_formal(k=..., steps=..., common_queries=...,
                               total_budget=..., step_forwards=...)
    fingerprint_tree(tree), check_frozen(tree, expected, label="material")
    check_same(left, right, label="paired material")
    check_disjoint(left, right, label="partition")
    check_partition_disjoint(dev_seeds=..., formal_seeds=..., dev_ids=...,
                             formal_ids=..., dev_samples=..., formal_samples=...)
    check_features(features, allowed, forbidden=None)
    call_proposer(proposer, features, allowed, forbidden=None)
    check_cosines(metrics, output_key="output_cosine", hidden_key="hidden_cosine")

Register observed modules with the budget and run them normally in its context;
use wrap/call for an actual standalone callable. Pass expected counts or record
caller claims separately. Sequential scopes on one budget accumulate events.
Tag actual target calls with phases "probe", "query", and "step" for check_formal.
Use the gradient guard around the complete formal update, including closures.
"""

from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import wraps
import hashlib
import math
from numbers import Integral, Real
import struct
import sys
from threading import RLock
from time import perf_counter

import numpy as np
import torch


class AuditViolation(RuntimeError):
    """The observed update failed an audit contract."""


_MISSING = object()
_ACTIVE_GUARDS = ContextVar("active_forward_only_grad_guards", default=())
_PATCH_LOCK = RLock()
_PATCHES = []
_USERS = 0


def _reject(operation):
    guards = _ACTIVE_GUARDS.get()
    if guards:
        for guard in guards:
            guard._attempts.append(operation)
        raise AuditViolation(f"formal update attempted {operation}")


def _blocked_call(original, operation, *, alias_caller=None):
    @wraps(original)
    def call(*args, **kwargs):
        source = operation
        if alias_caller is not None and sys._getframe(1).f_code is alias_caller:
            source = "Tensor.backward"
        _reject(source)
        return original(*args, **kwargs)

    return call


class _GradDescriptor:
    def __init__(self, original):
        self.original = original

    def __get__(self, tensor, owner=None):
        if tensor is None:
            return self
        return self.original.__get__(tensor, owner)

    def __set__(self, tensor, value):
        _reject("Tensor.grad assignment")
        self.original.__set__(tensor, value)

    def __delete__(self, tensor):
        _reject("Tensor.grad deletion")
        self.original.__delete__(tensor)


class _ExecutionEngine:
    def __init__(self, original):
        self.original = original
        self.run_backward = _blocked_call(
            original.run_backward, "Variable._execution_engine.run_backward"
        )

    def __getattr__(self, name):
        return getattr(self.original, name)


def _patch(owner, name, replacement):
    original = vars(owner).get(name, _MISSING)
    setattr(owner, name, replacement)
    _PATCHES.append((owner, name, original, replacement))


def _restore_patches():
    while _PATCHES:
        owner, name, original, _ = _PATCHES.pop()
        if original is _MISSING:
            if name in vars(owner):
                delattr(owner, name)
        else:
            setattr(owner, name, original)


def _install_patches():
    tensor_backward_code = torch.Tensor.backward.__code__
    backward_apis = (
        (torch.Tensor, "backward", "Tensor.backward"),
        (torch.autograd, "backward", "torch.autograd.backward"),
        (torch.autograd, "grad", "torch.autograd.grad"),
        (torch.autograd, "_engine_run_backward", "torch.autograd engine wrapper"),
        (torch.autograd.graph, "_engine_run_backward", "torch.autograd.graph engine wrapper"),
    )
    for owner, name, operation in backward_apis:
        alias = tensor_backward_code if owner is torch.autograd and name == "backward" else None
        _patch(owner, name, _blocked_call(getattr(owner, name), operation, alias_caller=alias))

    _patch(torch.Tensor, "grad", _GradDescriptor(torch.Tensor.grad))
    _patch(
        torch.autograd.Variable,
        "_execution_engine",
        _ExecutionEngine(torch.autograd.Variable._execution_engine),
    )

    original_set_mode = torch._C._set_grad_enabled
    original_enter = torch.inference_mode.__enter__

    @wraps(original_set_mode)
    def set_grad_mode(mode):
        if mode:
            _reject("enable_grad/set_grad_enabled(True)")
        return original_set_mode(mode)

    @wraps(original_enter)
    def enter_inference_mode(context):
        if context.mode is False:
            _reject("inference_mode(False)")
        return original_enter(context)

    _patch(torch._C, "_set_grad_enabled", set_grad_mode)
    _patch(torch.inference_mode, "__enter__", enter_inference_mode)


def _acquire_patches():
    global _USERS
    with _PATCH_LOCK:
        if not _USERS:
            try:
                _install_patches()
            except BaseException:
                _restore_patches()
                raise
        _USERS += 1


def _release_patches():
    global _USERS
    with _PATCH_LOCK:
        _USERS -= 1
        if not _USERS:
            _restore_patches()


def _tracked_tensors(modules):
    for index, module in enumerate(modules):
        if isinstance(module, torch.Tensor):
            yield f"{index}:tensor", module
            continue
        for kind, named in (
            ("parameter", module.named_parameters()),
            ("buffer", module.named_buffers()),
        ):
            for name, tensor in named:
                yield f"{index}:{kind}:{name}", tensor


def _snapshot_grads(modules):
    snapshot = {}
    for name, tensor in _tracked_tensors(modules):
        grad = tensor.grad
        version = None if grad is None or grad.is_inference() else grad._version
        digest = None if grad is None else fingerprint_tree(grad)
        snapshot[name] = (tensor, grad, version, digest)
    return snapshot


class ZeroBackpropGuard:
    """Reject reverse AD and public grad writes in a synchronous Torch scope.

    Enter separately in any worker thread. Prebound raw C++ engine and mode
    methods, native extensions, compiled graphs and direct TensorBase
    descriptor calls are outside the Python patches. Grad snapshots detect
    lasting changes to tracked parameters and buffers, including raw writes.
    Prebound Python aliases are intercepted when they reach a patched call.
    """

    def __init__(self, *modules):
        self._modules = modules
        self._attempts = []
        self._boundary_failures = set()
        self._token = None
        self._before = None

    @property
    def attempts(self):
        return tuple(self._attempts)

    def __enter__(self):
        if self._token is not None:
            raise AuditViolation("use a separate guard instance for a nested update")
        self._attempts.clear()
        self._boundary_failures.clear()
        self._before = _snapshot_grads(self._modules)
        self._no_grad = torch.no_grad()
        _acquire_patches()
        try:
            self._no_grad.__enter__()
            self._token = _ACTIVE_GUARDS.set((*_ACTIVE_GUARDS.get(), self))
        except BaseException:
            _release_patches()
            raise
        return self

    def check(self):
        """Reject any attempt, including one caught by an update closure."""
        if self._token is not None:
            if torch.is_grad_enabled():
                self._boundary_failures.add("grad mode enabled at audit boundary")
            with _PATCH_LOCK:
                for owner, name, _, replacement in _PATCHES:
                    if vars(owner).get(name) is not replacement:
                        self._boundary_failures.add(f"audit patch replaced: {owner.__name__}.{name}")
            after = _snapshot_grads(self._modules)
            if self._before.keys() != after.keys():
                self._boundary_failures.add("tracked parameter/buffer names changed")
            for name in self._before.keys() & after.keys():
                original_tensor, original_grad, version, digest = self._before[name]
                tensor, grad, after_version, after_digest = after[name]
                if (
                    tensor is not original_tensor or grad is not original_grad
                    or version != after_version or digest != after_digest
                ):
                    self._boundary_failures.add(f"tracked gradient state changed: {name}")
        errors = (*self.attempts, *sorted(self._boundary_failures))
        if errors:
            raise AuditViolation("zero-backprop audit rejected: " + ", ".join(errors))
        return self.report()

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.check()
        finally:
            _ACTIVE_GUARDS.reset(self._token)
            self._token = None
            try:
                self._no_grad.__exit__(exc_type, exc_value, traceback)
            finally:
                _release_patches()

    def report(self):
        return {
            "attempts": list(self._attempts),
            "attempt_counts": dict(Counter(self._attempts)),
            "boundary_failures": sorted(self._boundary_failures),
            "tracked_tensors": 0 if self._before is None else len(self._before),
            "covered": [
                "Tensor.backward", "torch.autograd.backward", "torch.autograd.grad",
                "Python engine wrappers", "Variable._execution_engine.run_backward",
                "Tensor.grad assignment/deletion", "parameter/buffer grad snapshots",
                "torch.no_grad", "public grad-mode re-enable paths",
            ],
            "limitations": [
                "unscoped threads and interleaved async scopes",
                "prebound Python aliases that fail before reaching a patched call",
                "prebound raw C++ methods, native extensions and compiled graphs",
                "direct TensorBase descriptor writes without detectable grad residue",
            ],
        }


@dataclass(frozen=True)
class ForwardEvent:
    sequence: int
    kind: str
    source: str
    phase: str | None
    step: int | None
    seconds: float
    ok: bool


@dataclass
class _ForwardObserver:
    original_attribute: object
    wrapper: Callable
    users: int = 1


_ACTIVE_BUDGETS = ContextVar("active_forward_only_budgets", default=())
_OBSERVERS = {}


def _observe_call(watchers, source, fn, args, kwargs):
    if not watchers:
        return fn(*args, **kwargs)
    watches = [
        (budget, budget._next_sequence(), kind, *budget._phase)
        for budget, kind in watchers
    ]
    started = perf_counter()
    ok = False
    try:
        result = fn(*args, **kwargs)
        ok = True
        return result
    finally:
        duration = perf_counter() - started
        for budget, sequence, kind, phase, step in watches:
            budget._events.append(ForwardEvent(sequence, kind, source, phase, step, duration, ok))


def _acquire_forward(model):
    identifier = id(model)
    with _PATCH_LOCK:
        observer = _OBSERVERS.get(identifier)
        if observer is not None:
            if vars(model).get("forward") is not observer.wrapper:
                raise AuditViolation("model.forward observer was replaced")
            observer.users += 1
            return

        original_attribute = vars(model).get("forward", _MISSING)
        forward = model.forward

        @wraps(forward)
        def observed_forward(*args, **kwargs):
            watchers = [
                (budget, budget._models[identifier][1])
                for budget in _ACTIVE_BUDGETS.get()
                if identifier in budget._models
            ]
            return _observe_call(watchers, "model.forward", forward, args, kwargs)

        model.forward = observed_forward
        _OBSERVERS[identifier] = _ForwardObserver(original_attribute, observed_forward)


def _release_forward(model):
    with _PATCH_LOCK:
        identifier = id(model)
        observer = _OBSERVERS[identifier]
        observer.users -= 1
        if observer.users:
            return
        if observer.original_attribute is _MISSING:
            if "forward" in vars(model):
                delattr(model, "forward")
        else:
            model.forward = observer.original_attribute
        del _OBSERVERS[identifier]


def _nonnegative(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise AuditViolation(f"{name} must be a nonnegative integer")
    return int(value)


def _name(value):
    if not isinstance(value, str) or not value:
        raise AuditViolation("audit names must be nonempty strings")
    return value


def _contract(counts):
    if counts is None:
        return None
    return {
        _name(kind): _nonnegative(kind, count)
        for kind, count in counts.items()
    }


class ForwardBudget:
    """Compare independently observed executions against caller claims.

    Observe eager module instances before invocation. Direct calls to an
    instance's current forward are covered. Prebound forwards, compiled and
    native calls, and calls outside the active scope bypass this observer.
    Wrap an actual standalone operation with call/wrap. Timings are inclusive.
    Sequential scopes accumulate a ledger. If claims are used they must cover
    the ledger. An explicit expected contract also checks unclaimed ledgers.
    """

    def __init__(self, expected=None, *, require_claims=None):
        self._expected = _contract(expected)
        self._require_claims = require_claims
        self._models = {}
        self._claimed = Counter()
        self._events = []
        self._sequence = 0
        self._phase = (None, None)
        self._token = None
        self._formal = None

    def _next_sequence(self):
        self._sequence += 1
        return self._sequence

    def __enter__(self):
        if self._token is not None:
            raise AuditViolation("use a separate budget instance for each scope")
        acquired = []
        try:
            for model, _ in self._models.values():
                _acquire_forward(model)
                acquired.append(model)
            self._token = _ACTIVE_BUDGETS.set((*_ACTIVE_BUDGETS.get(), self))
        except BaseException:
            for model in reversed(acquired):
                _release_forward(model)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                if self._formal is None:
                    self.check()
                else:
                    self.check_formal(**self._formal)
        finally:
            _ACTIVE_BUDGETS.reset(self._token)
            self._token = None
            for model, _ in reversed(self._models.values()):
                _release_forward(model)

    def _require_active(self):
        if self not in _ACTIVE_BUDGETS.get():
            raise AuditViolation("the forward budget is not active in this scope")

    def observe(self, model, kind="target"):
        """Observe eager calls to an instance's forward. Return the model."""
        if not isinstance(model, torch.nn.Module):
            raise TypeError("observe expects a torch.nn.Module; use wrap for a callable")
        kind = _name(kind)
        identifier = id(model)
        if identifier in self._models:
            raise AuditViolation("model already registered in this budget")
        if self._token is not None:
            self._require_active()
            _acquire_forward(model)
        self._models[identifier] = (model, kind)
        return model

    def wrap(self, kind, fn):
        """Return a counted standalone evaluation callable."""
        kind = _name(kind)
        if not callable(fn):
            raise TypeError("wrap expects a callable")

        @wraps(fn)
        def counted(*args, **kwargs):
            self._require_active()
            return _observe_call(((self, kind),), "callable", fn, args, kwargs)

        return counted

    def call(self, kind, fn, /, *args, **kwargs):
        self._require_active()
        return _observe_call(((self, _name(kind)),), "callable", fn, args, kwargs)

    def record(self, kind, n=1):
        """Claim a count independently of the observation path."""
        self._require_active()
        self._claimed[_name(kind)] += _nonnegative("claimed count", n)

    @contextmanager
    def phase(self, name, step=None):
        """Label observed executions in a probe, common query or update step."""
        self._require_active()
        previous = self._phase
        self._phase = (_name(name), None if step is None else _nonnegative("step index", step))
        try:
            yield
        finally:
            self._phase = previous

    @property
    def events(self):
        return tuple(sorted(self._events, key=lambda event: event.sequence))

    @property
    def counts(self):
        return dict(Counter(event.kind for event in self._events))

    @property
    def claimed(self):
        return dict(self._claimed)

    @property
    def seconds(self):
        result = {}
        for event in self._events:
            result[event.kind] = result.get(event.kind, 0.0) + event.seconds
        return result

    def check(self, expected=None, *, require_claims=None):
        """Require matching claims, contract counts and successful evaluations."""
        if self._token is not None:
            self._require_active()
            with _PATCH_LOCK:
                for identifier, (model, _) in self._models.items():
                    if vars(model).get("forward") is not _OBSERVERS[identifier].wrapper:
                        raise AuditViolation("model.forward observer was replaced")
        failed = [f"{event.kind}#{event.sequence}" for event in self._events if not event.ok]
        if failed:
            raise AuditViolation("observed evaluation failed: " + ", ".join(failed))
        observed = Counter(self.counts)
        if require_claims is None:
            require_claims = bool(self._claimed) if self._require_claims is None else self._require_claims
        if require_claims and observed != self._claimed:
            raise AuditViolation(f"forward claims {self.claimed} differ from observed {self.counts}")
        expected = self._expected if expected is None else _contract(expected)
        if expected is not None and observed != Counter(expected):
            raise AuditViolation(f"forward contract {expected} differs from observed {self.counts}")
        return self.report()

    def check_formal(
        self, *, k, steps, common_queries, total_budget, step_forwards=None,
        target="target", expected_other=None, require_phases=True, require_claims=None,
    ):
        """Require fixed target budget and the actual formal phase counts."""
        k = _nonnegative("k", k)
        steps = _nonnegative("steps", steps)
        common_queries = _nonnegative("common_queries", common_queries)
        total_budget = _nonnegative("total_budget", total_budget)
        step_forwards = steps if step_forwards is None else _nonnegative(
            "step_forwards", step_forwards
        )
        target = _name(target)
        other = _contract(expected_other)
        self._formal = {
            "k": k, "steps": steps, "common_queries": common_queries,
            "total_budget": total_budget, "step_forwards": step_forwards, "target": target,
            "expected_other": other, "require_phases": require_phases,
            "require_claims": require_claims,
        }
        phases = Counter(probe=2 * k * steps, query=common_queries, step=step_forwards)
        if sum(phases.values()) != total_budget:
            raise AuditViolation(f"formal phase contract {dict(phases)} differs from B={total_budget}")
        target_events = [event for event in self._events if event.kind == target]
        if len(target_events) != total_budget:
            raise AuditViolation(f"formal target observed {len(target_events)} executions, B={total_budget}")
        if require_phases:
            actual = Counter(event.phase for event in target_events)
            if actual != phases:
                raise AuditViolation(f"formal target phases {dict(actual)} differ from {dict(phases)}")
            for phase, per_step in (("probe", 2 * k), ("step", 1)):
                indices = [event.step for event in target_events if event.phase == phase]
                if any(index is not None for index in indices):
                    if Counter(indices) != Counter({index: per_step for index in range(steps)}):
                        raise AuditViolation(f"formal {phase} counts differ by step: {dict(Counter(indices))}")
        expected = None
        if other is not None:
            if target in other:
                raise AuditViolation("expected_other must omit the formal target kind")
            expected = {target: total_budget, **other}
        if expected is not None and self._expected is not None:
            self.check(self._expected, require_claims=require_claims)
        return self.check(expected, require_claims=require_claims)

    def report(self):
        """Return an ordered, JSON-ready execution ledger."""
        return {
            "observed": self.counts,
            "claimed": self.claimed,
            "seconds": self.seconds,
            "expected": self._expected,
            "formal": self._formal,
            "events": [asdict(event) for event in self.events],
        }


def _hash_blob(hasher, tag, value):
    hasher.update(tag)
    hasher.update(struct.pack(">Q", len(value)))
    hasher.update(value)


def _hash_tree(hasher, tree):
    if tree is None:
        hasher.update(b"N")
    elif isinstance(tree, torch.Tensor):
        if tree.layout != torch.strided or tree.is_quantized:
            raise TypeError("fingerprint_tree requires dense, non-quantized tensors")
        tensor = tree.detach().cpu().resolve_conj().resolve_neg().contiguous()
        _hash_blob(hasher, b"T", str(tensor.dtype).encode())
        _hash_tree(hasher, tuple(tensor.shape))
        _hash_blob(hasher, b"D", tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(tree, (np.ndarray, np.generic)):
        array = np.asarray(tree)
        if array.dtype.hasobject or array.dtype.fields:
            raise TypeError("fingerprint_tree requires plain non-object NumPy arrays")
        _hash_blob(hasher, b"A", array.dtype.str.encode())
        _hash_tree(hasher, array.shape)
        _hash_blob(hasher, b"D", array.tobytes(order="C"))
    elif isinstance(tree, bool):
        hasher.update(b"B1" if tree else b"B0")
    elif isinstance(tree, int):
        _hash_blob(hasher, b"I", str(tree).encode())
    elif isinstance(tree, float):
        _hash_blob(hasher, b"F", struct.pack(">d", tree))
    elif isinstance(tree, complex):
        _hash_blob(hasher, b"Z", struct.pack(">dd", tree.real, tree.imag))
    elif isinstance(tree, str):
        _hash_blob(hasher, b"S", tree.encode())
    elif isinstance(tree, (bytes, bytearray, memoryview)):
        _hash_blob(hasher, b"Y", bytes(tree))
    elif isinstance(tree, Mapping):
        pairs = [(fingerprint_tree(key), value) for key, value in tree.items()]
        hasher.update(b"M" + struct.pack(">Q", len(pairs)))
        for key, value in sorted(pairs, key=lambda pair: pair[0]):
            hasher.update(bytes.fromhex(key))
            _hash_tree(hasher, value)
    elif isinstance(tree, (tuple, list)):
        hasher.update((b"U" if isinstance(tree, tuple) else b"L") + struct.pack(">Q", len(tree)))
        for value in tree:
            _hash_tree(hasher, value)
    else:
        raise TypeError(f"unsupported fingerprint leaf: {type(tree).__qualname__}")


def fingerprint_tree(tree):
    """SHA-256 over a typed tree of scalar values and dense tensor contents.

    Device, stride and tensor storage identity do not affect the digest. The
    dtype, shape, logical element bytes and scalar threshold bits do.
    """
    hasher = hashlib.sha256()
    _hash_tree(hasher, tree)
    return hasher.hexdigest()


def check_frozen(tree, expected, label="material"):
    actual = fingerprint_tree(tree)
    if actual != expected:
        raise AuditViolation(f"{label} fingerprint changed: {expected} -> {actual}")
    return actual


def check_same(left, right, label="paired material"):
    """Check actual initialization or batch contents against a paired run."""
    return check_frozen(right, fingerprint_tree(left), label)


def check_disjoint(left, right, label="partition"):
    """Reject identical typed records between two iterable partitions."""
    left_hashes = {fingerprint_tree(value) for value in left}
    right_hashes = {fingerprint_tree(value) for value in right}
    overlap = left_hashes & right_hashes
    if overlap:
        example = min(overlap)
        raise AuditViolation(f"{label} overlap: {len(overlap)} values, example SHA-256 {example}")
    return {"left_unique": len(left_hashes), "right_unique": len(right_hashes), "overlap": 0}


def check_partition_disjoint(
    *, dev_seeds, formal_seeds, dev_ids, formal_ids, dev_samples, formal_samples,
):
    """Require disjoint seeds, identifiers and raw sample contents.

    Supply individual sample contents independently of record identifiers.
    Use the same representations for the two partitions.
    """
    return {
        "seed": check_disjoint(dev_seeds, formal_seeds, "dev/formal seeds"),
        "id": check_disjoint(dev_ids, formal_ids, "dev/formal IDs"),
        "content": check_disjoint(dev_samples, formal_samples, "dev/formal contents"),
    }


_DIAGNOSTIC_NAMES = frozenset((
    "true_grad", "true_gradient", "exact_grad", "exact_gradient",
    "oracle_grad", "oracle_gradient", "diagnostic_grad", "diagnostic_gradient",
    "autograd", "backprop",
))


def _diagnostic_name(key):
    normalized = key.casefold().replace("-", "_").replace(" ", "_")
    return any(normalized == name or normalized.startswith(name + "_") for name in _DIAGNOSTIC_NAMES)


def _feature_leaves(tree, path):
    if isinstance(tree, Mapping):
        for key, value in tree.items():
            key = _name(key)
            if _diagnostic_name(key):
                raise AuditViolation(f"diagnostic proposer feature: {path}.{key}")
            yield from _feature_leaves(value, f"{path}.{key}")
    elif isinstance(tree, (tuple, list)):
        for index, value in enumerate(tree):
            yield from _feature_leaves(value, f"{path}[{index}]")
    else:
        yield path, tree


def check_features(features, allowed, *, forbidden=None):
    """Validate explicit inputs at the proposer boundary.

    Optional forbidden values are diagnostic leaves to compare by content, so
    copying a known gradient under an allowed name still fails. This boundary
    checks passed inputs. Closure/global isolation belongs to the caller.
    """
    if not isinstance(features, Mapping) or isinstance(allowed, str):
        raise TypeError("expected a feature mapping and an iterable allowlist")
    allowed = frozenset(_name(name) for name in allowed)
    unknown = {_name(name) for name in features} - allowed
    if unknown:
        raise AuditViolation("unapproved proposer features: " + ", ".join(sorted(unknown)))
    digests = set()
    if forbidden is not None:
        digests = {fingerprint_tree(leaf) for leaf in forbidden}
    for path, leaf in _feature_leaves(features, "features"):
        if leaf is not None and not isinstance(
            leaf, (torch.Tensor, np.ndarray, np.generic, bool, int, float, complex, str, bytes)
        ):
            raise AuditViolation(f"unsupported proposer feature type at {path}: {type(leaf).__qualname__}")
        if isinstance(leaf, torch.Tensor) and leaf.requires_grad:
            raise AuditViolation(f"proposer feature is attached to autograd: {path}")
        if isinstance(leaf, (np.ndarray, np.generic)) and leaf.dtype.hasobject:
            raise AuditViolation(f"proposer feature contains an object array: {path}")
        if digests and fingerprint_tree(leaf) in digests:
            raise AuditViolation(f"proposer feature contains forbidden diagnostic content: {path}")
    return {"allowed": sorted(allowed), "provided": sorted(features)}


def call_proposer(proposer, features, allowed, *, forbidden=None):
    """Validate before invocation and pass only the explicit feature fields."""
    payload = dict(features)
    check_features(payload, allowed, forbidden=forbidden)
    return proposer(**payload)


def check_cosines(metrics, output_key="output_cosine", hidden_key="hidden_cosine"):
    """Require separate output and hidden cosine entries and finite values."""
    if output_key == hidden_key:
        raise AuditViolation("cosine output and hidden keys must differ")
    result = {}
    for key in (output_key, hidden_key):
        if key not in metrics:
            raise AuditViolation(f"missing layer cosine: {key}")
        value = metrics[key]
        if value is None and metrics.get(f"{key}_status") in (
            "undefined_zero_norm", "not_available", "not_applicable",
        ):
            result[key] = None
            result[f"{key}_status"] = metrics[f"{key}_status"]
            continue
        if (
            isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or not -1 <= value <= 1
        ):
            raise AuditViolation(f"invalid layer cosine: {key}")
        result[key] = float(value)
    return result


def _smoke_budget(target, proposer, x, *, omit_claim=None, omit_call=None):
    expected = {"target": 7, "proposer": 2, "policy": 2, "control": 1}
    budget = ForwardBudget(expected, require_claims=True)
    budget.observe(target)
    budget.observe(proposer, "proposer")
    guard = ZeroBackpropGuard(target, proposer)
    with guard, budget:
        with budget.phase("query"):
            initial = target(x)
        for step in range(2):
            with budget.phase("probe", step):
                negative = target(x - 0.01)
                if omit_call != "target" or step:
                    positive = target.forward(x + 0.01)
                else:
                    positive = negative
            with budget.phase("step", step):
                center = target(x)
                features = {"center": center}
                if omit_call != "proposer" or step:
                    proposal = call_proposer(
                        lambda center: proposer(center), features, {"center"}
                    )
                else:
                    proposal = torch.zeros_like(center)
                direction = ((positive - negative) * proposal).reshape_as(target.weight)
                new_weight = budget.call("policy", torch.add, target.weight, direction, alpha=-0.1)
                target.weight.copy_(new_weight)
        budget.call("control", torch.linalg.vector_norm, initial)
        for kind, count in expected.items():
            budget.record(kind, count - int(kind == omit_claim))
        budget.check_formal(
            k=1, steps=2, common_queries=1, total_budget=7,
            expected_other={"proposer": 2, "policy": 2, "control": 1},
        )
    return {"budget": budget.report(), "grad": guard.report()}


def _smoke_workers(target, x):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2, timeout=5)

    def worker():
        budget = ForwardBudget({"target": 1})
        budget.observe(target)
        with ZeroBackpropGuard(target), budget:
            barrier.wait()
            out = target(x)
            assert not out.requires_grad
        return budget.counts["target"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: worker(), range(2)))
    assert results == [1, 1]
    return results


def _smoke_main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Exercise the real Torch audit boundaries.")
    parser.add_argument("--inject", help="run one named negative case and propagate its rejection")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    started = perf_counter()
    target = torch.nn.Linear(1, 1)
    proposer = torch.nn.Linear(1, 1)
    buffer = torch.ones(1, requires_grad=True)
    target.register_buffer("audit_buffer", buffer)
    x = torch.ones(1, 1)
    p = target.weight
    loss = target(x).sum() + buffer.sum()
    p.grad = torch.ones_like(p)
    raw_grad = torch.Tensor.grad
    tensor_backward = torch.Tensor.backward
    grad_alias = torch.autograd.grad
    mode_alias = torch.enable_grad
    engine = torch.autograd.Variable._execution_engine
    optimizer = torch.optim.SGD(target.parameters(), lr=0.01)

    def guard_rejection(operation, *, swallow=False):
        with ZeroBackpropGuard(target):
            try:
                operation()
            except AuditViolation:
                if not swallow:
                    raise

    def nested():
        outer, inner = ZeroBackpropGuard(target), ZeroBackpropGuard(proposer)
        try:
            with outer:
                try:
                    with inner:
                        loss.backward()
                except AuditViolation:
                    assert inner.attempts == ("Tensor.backward",)
                assert not torch.is_grad_enabled()
        finally:
            assert outer.attempts == ("Tensor.backward",)

    def default_closure():
        optimizer.step(lambda: loss.backward())

    def forbidden_feature():
        call_proposer(proposer, {"input": p.grad.clone()}, {"input"}, forbidden=[p.grad])

    def buffer_grad_write():
        try:
            guard_rejection(lambda: raw_grad.__set__(buffer, torch.ones_like(buffer)))
        finally:
            buffer.grad = None

    material = {"threshold": 0.2, "tensor": x}
    frozen = fingerprint_tree(material)
    cases = {
        "tensor_backward": ("Tensor.backward", lambda: guard_rejection(lambda: loss.backward(), swallow=True)),
        "tensor_backward_alias": (
            "Tensor.backward", lambda: guard_rejection(lambda: tensor_backward(loss))
        ),
        "autograd_grad": (
            "torch.autograd.grad", lambda: guard_rejection(lambda: torch.autograd.grad(loss, p))
        ),
        "autograd_grad_alias": ("engine wrapper", lambda: guard_rejection(lambda: grad_alias(loss, p))),
        "engine": (
            "run_backward", lambda: guard_rejection(lambda: torch.autograd.Variable._execution_engine.run_backward())
        ),
        "grad_assignment": ("assignment", lambda: guard_rejection(lambda: setattr(p, "grad", None))),
        "grad_inplace": (
            "tracked gradient state changed", lambda: guard_rejection(lambda: p.grad.add_(1))
        ),
        "buffer_raw_grad": ("tracked gradient state changed", buffer_grad_write),
        "grad_mode_alias": ("enable_grad", lambda: guard_rejection(lambda: mode_alias().__enter__())),
        "optimizer_closure": ("enable_grad", lambda: guard_rejection(default_closure, swallow=True)),
        "nested": ("Tensor.backward", nested),
        "target_claim": ("claims", lambda: _smoke_budget(target, proposer, x, omit_claim="target")),
        "proposer_claim": ("claims", lambda: _smoke_budget(target, proposer, x, omit_claim="proposer")),
        "target_missing": ("formal target observed", lambda: _smoke_budget(target, proposer, x, omit_call="target")),
        "proposer_missing": ("claims", lambda: _smoke_budget(target, proposer, x, omit_call="proposer")),
        "threshold_mutation": (
            "fingerprint changed", lambda: check_frozen({**material, "threshold": 0.21}, frozen)
        ),
        "tensor_mutation": ("fingerprint changed", lambda: check_frozen({**material, "tensor": x + 1}, frozen)),
        "partition_copy": ("overlap", lambda: check_disjoint([x], [x.clone()])),
        "forbidden_feature": ("forbidden diagnostic content", forbidden_feature),
        "missing_cosine": ("missing layer cosine", lambda: check_cosines({"output_cosine": -0.5})),
    }
    if args.inject:
        if args.inject not in cases:
            parser.error("unknown injection, choose from " + ", ".join(cases))
        cases[args.inject][1]()
        raise AssertionError("injection unexpectedly passed")

    positive = _smoke_budget(target, proposer, x)
    parallel = _smoke_workers(target, x)
    check_frozen(material, frozen)
    sample_report = check_partition_disjoint(
        dev_seeds=[10], formal_seeds=[0, 1, 2], dev_ids=["dev"], formal_ids=["formal"],
        dev_samples=[x], formal_samples=[x + 1],
    )
    cosines = check_cosines({"output_cosine": -0.5, "hidden_cosine": 0.25})
    negatives = {}
    for name, (match, operation) in cases.items():
        try:
            operation()
        except AuditViolation as exc:
            assert match in str(exc), (name, str(exc))
            negatives[name] = str(exc)
        else:
            raise AssertionError(f"injection unexpectedly passed: {name}")
    assert torch.Tensor.grad is raw_grad and torch.Tensor.backward is tensor_backward
    assert torch.autograd.grad is grad_alias and torch.autograd.Variable._execution_engine is engine
    assert torch.is_grad_enabled()
    print(json.dumps({
        **positive, "parallel_target_counts": parallel, "partition": sample_report,
        "cosines": cosines, "rejections": negatives, "seconds": perf_counter() - started,
    }, allow_nan=False))


if __name__ == "__main__":
    _smoke_main()
