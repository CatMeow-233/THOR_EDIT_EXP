"""Budget-matched forward-only direction search on a three-layer tanh MLP."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time
from types import MappingProxyType
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import guards


_METHODS = (
    "random_zo_k",
    "orthogonal_random_k",
    "momentum_subspace_zo",
    "learned_grad_searcher",
)
_CASES = ("unseen_iid", "fresh_downstream", "hidden_2x")
_FEATURE_NAMES = ("x", "a1", "a2", "residual", "history", "centre_nll")
_FEATURES = frozenset(_FEATURE_NAMES)
_DEV_RATES = (0.35, 0.90, 1.75)
_FIT_SEEDS = tuple(range(11001, 11009))
_DEV_SEEDS = (21001, 21002)
_K = 4
_N_INPUT = 6
_N_CLASSES = 3
_CHANNELS = 4
_WIDTH = 8
_BATCH = 16
_EVAL_ROWS = 64
_DTYPE = torch.float64
_ACTIVE_EPISODE = ContextVar("grad_search_episode", default=None)
_FORWARD_FAILURES = ContextVar("grad_search_forward_failures", default=None)


def _digest(*values):
    result = hashlib.sha256()
    for value in values:
        if isinstance(value, torch.Tensor):
            array = value.detach().contiguous().numpy()
            result.update(json.dumps((array.dtype.str, array.shape)).encode("ascii"))
            result.update(array.tobytes())
        else:
            result.update(json.dumps(value, sort_keys=True, allow_nan=False).encode())
        result.update(b"\x00")
    return result.hexdigest()


def _stream_id(*parts):
    return int(_digest(parts)[:15], 16)


def _rng(*parts):
    return torch.Generator(device="cpu").manual_seed(_stream_id(*parts))


def _normal(shape, rng):
    return torch.randn(shape, dtype=_DTYPE, generator=rng)


@dataclass(frozen=True)
class _HistorySeal:
    step: int
    tensor: torch.Tensor
    sha256: str

    def matches(self, step, tensor):
        return self.step == step and self.tensor is tensor and _digest(tensor) == self.sha256


class _EpisodeAudit:
    """Enforce ordered call slots and attest the runner's own forward-only state."""

    def __init__(self, method, steps):
        self.method = method
        self.steps = steps
        self.learned = method == "learned_grad_searcher"
        self._plan = (
            ("evaluation_initial", None),
            *((phase, step) for step in range(steps) for phase in ("step", "proposal", "probe")),
            ("evaluation_final", None),
        )
        self._slots = {
            "evaluation_initial": {"evaluation": 1},
            "step": {"main": 1},
            "proposal": {"proposal": 1, **({"learned_map": 1} if self.learned else {})},
            "probe": {"main": 2 * _K},
            "evaluation_final": {"evaluation": 1},
        }
        self._index = 0
        self._phase = None
        self._used = Counter()
        self._stack = []
        self._events = []
        self._attempts = []
        self._features = None
        self._outputs = {}
        self._history = None
        self._history_chain = []
        self._reads = Counter()

    def reject(self, reason):
        self._attempts.append(reason)
        failures = _FORWARD_FAILURES.get()
        if failures is not None:
            failures.append(reason)
        raise guards.AuditViolation(reason)

    @contextmanager
    def phase(self, name, step=None):
        slot = (name, step)
        if self._phase is not None or self._index >= len(self._plan) or self._plan[self._index] != slot:
            self.reject(f"unallocated episode phase {slot!r}")
        if name != "evaluation_initial" and name != "evaluation_final":
            self.history(step)
        self._phase = slot
        self._used.clear()
        try:
            yield
            if self._attempts:
                self.reject("episode phase contains a rejected computation")
            if dict(self._used) != self._slots[name]:
                self.reject(f"episode phase {slot!r} executed {dict(self._used)}, expected {self._slots[name]}")
            if name == "proposal":
                self._check_feature_contents()
            self._index += 1
        finally:
            self._phase = None
            self._features = None
            self._outputs.clear()

    @contextmanager
    def enter(self, kernel):
        if not guards._ACTIVE_GUARDS.get() or torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
            self.reject(f"{kernel} computation escaped the zero-backprop guard")
        if self._phase is None:
            self.reject(f"unallocated {kernel} computation outside an episode phase")
        phase, step = self._phase
        kind = "evaluation" if kernel == "mlp" and phase.startswith("evaluation_") else kernel
        if kind == "mlp":
            kind = "main"
        if kind == "learned_map" and self._stack != ["proposal"]:
            self.reject("learned_map requires an active semantic proposal")
        if self._used[kind] >= self._slots[phase].get(kind, 0):
            self.reject(f"extra or unallocated {kind} computation in phase {phase}, step {step}")
        self._used[kind] += 1
        self._stack.append(kind)
        sequence = len(self._events) + len(self._stack)
        started = time.perf_counter()
        ok = False
        try:
            yield
            ok = True
        finally:
            self._stack.pop()
            self._events.append(guards.ForwardEvent(
                sequence, kind, kernel + ".implementation", phase, step,
                time.perf_counter() - started, ok,
            ))

    def initialize_history(self, theta):
        initial = torch.zeros_like(theta)
        if self._history is not None or self._phase is not None or self._index:
            self.reject("history initialization is only permitted before the episode")
        initial_hash = _digest(initial)
        self._history = _HistorySeal(0, initial, initial_hash)
        self._history_chain.append(initial_hash)

    def history(self, step):
        seal = self._history
        if seal is None or not seal.matches(step, seal.tensor):
            self.reject(f"invalid runner history at step {step}")
        return seal.tensor

    def commit_history(self, step, before, after):
        if self._phase is not None or not self._index or self._plan[self._index - 1] != ("probe", step):
            self.reject(f"history commit requires completed probes at step {step}")
        history = self.history(step)
        applied_delta = after - before
        updated = 0.8 * history + 0.2 * applied_delta
        updated_sha256 = _digest(updated)
        self._history = _HistorySeal(step + 1, updated, updated_sha256)
        self._history_chain.append(_digest(
            self._history_chain[-1], step, before, after, applied_delta, updated_sha256,
        ))
        return applied_delta

    def seal_features(self, x, a1, a2, residual, centre_nll):
        if self._phase is None or self._phase[0] != "proposal" or self._features is not None:
            self.reject("feature signing requires an unused proposal phase")
        history = self.history(self._phase[1])
        tensors = (x, a1, a2, residual, history, centre_nll)
        self._features = {key: (tensor, _digest(tensor)) for key, tensor in zip(_FEATURE_NAMES, tensors)}

    def _check_feature_contents(self):
        if self._features is None:
            self.reject("proposal features have no runner seal")
        for key, (tensor, sha256) in self._features.items():
            if _digest(tensor) != sha256:
                self.reject(f"sealed proposal feature {key} changed in place")

    def verify_features(self, consumer, payload):
        if self._features is None or payload.keys() != _FEATURES:
            self.reject("proposal features do not match the runner seal")
        for key, (tensor, _) in self._features.items():
            if payload[key] is not tensor:
                self.reject(f"proposal feature {key} is not the runner-sealed object")
        self._check_feature_contents()
        self._reads[consumer] += 1

    def seal_output(self, kind, output, sha256):
        self._outputs[kind] = (output, sha256)

    def verify_output(self, kind, output, sha256):
        expected = self._outputs.get(kind)
        if expected is None or output is not expected[0] or sha256 != expected[1]:
            self.reject(f"{kind} returned a substituted computation artifact")

    def report(self):
        if self._attempts or self._index != len(self._plan):
            self.reject("episode did not complete the authorized computation sequence")
        used = Counter(event.kind for event in self._events)
        map_count = self.steps if self.learned else 0
        if self._reads != Counter(proposal=self.steps, learned_map=map_count):
            self.reject("episode did not consume only runner-sealed proposal histories")
        expected = {"main": self.steps * (2 * _K + 1), "proposal": self.steps, "evaluation": 2}
        if used != Counter(**expected, learned_map=map_count) or not all(event.ok for event in self._events):
            self.reject("episode real compute counts do not match the fixed budget")
        events = sorted(self._events, key=lambda event: event.sequence)
        map_events = [event for event in events if event.kind == "learned_map"]
        semantic_events = [event for event in events if event.kind != "learned_map"]
        seconds = {kind: sum(event.seconds for event in semantic_events if event.kind == kind) for kind in expected}
        return {
            "status": "passed",
            "observed": {kind: used[kind] for kind in expected},
            "claimed": dict(expected),
            "expected": expected,
            "seconds": seconds,
            "phase_step_verified": True,
            "all_entries_under_zero_backprop_guard": True,
            "events": [asdict(event) for event in semantic_events],
            "learned_map": {
                "observed": used["learned_map"], "expected": map_count,
                "seconds": sum(event.seconds for event in map_events),
                "events": [asdict(event) for event in map_events],
            },
        }

    def final_history(self):
        self.history(self.steps)
        seal = self._history
        return seal, {
            "verified": True,
            "runner_issued_states": len(self._history_chain),
            "verified_proposal_reads": self._reads["proposal"],
            "verified_learned_map_reads": self._reads["learned_map"],
            "final_history_sha256": seal.sha256,
            "commit_chain_sha256": self._history_chain[-1],
        }


@contextmanager
def _kernel_entry(kernel):
    audit = _ACTIVE_EPISODE.get()
    if audit is not None:
        with audit.enter(kernel):
            yield audit
        return
    failures = _FORWARD_FAILURES.get()
    if kernel == "mlp" and failures is None:
        # Explicit exact fit and post-optimization diagnostic calls use independent copies.
        yield None
        return
    reason = f"unallocated {kernel} computation outside an active episode"
    if failures is not None:
        failures.append(reason)
    raise guards.AuditViolation(reason)


@dataclass(frozen=True)
class _Layout:
    width: int

    @property
    def shapes(self):
        return (
            (self.width, _N_INPUT + 1),
            (self.width, self.width + 1),
            (_N_CLASSES, self.width + 1),
        )

    @property
    def sizes(self):
        return tuple(rows * cols for rows, cols in self.shapes)

    @property
    def dimensions(self):
        return sum(self.sizes)

    def split(self, theta):
        return tuple(
            block.reshape(shape) for block, shape in zip(theta.split(self.sizes), self.shapes)
        )


def _mlp(layout, theta, x):
    with _kernel_entry("mlp"):
        first, second, output = layout.split(theta)
        a1 = F.linear(x, first[:, :-1], first[:, -1]).tanh()
        a2 = F.linear(a1, second[:, :-1], second[:, -1]).tanh()
        logits = F.linear(a2, output[:, :-1], output[:, -1])
        return logits, a1, a2


def _nll(logits, labels):
    return F.cross_entropy(logits, labels)


def _initial_weights(layout, phase, seed, case):
    width = layout.width
    rng = _rng(phase, seed, "parameters", width)
    t = torch.arange(width) % _CHANNELS
    first = _normal(layout.shapes[0], rng) / math.sqrt(_N_INPUT + 1)
    second = _normal(layout.shapes[1], rng) * (0.62 / math.sqrt(width))
    output = _normal(layout.shapes[2], rng) * (0.62 / math.sqrt(width))
    second[:, :-1] += (t[:, None] == t[None, :]) * (1.65 / math.sqrt(width))
    second[:, -1] *= 0.25
    channel_means = torch.tensor(
        [[0.8, -0.3, -0.5], [-0.4, 0.9, -0.5], [-0.5, -0.4, 0.9], [0.5, 0.5, -1.0]],
        dtype=_DTYPE,
    )
    output[:, :-1] += channel_means[t].T * (1.45 / math.sqrt(width))
    output[:, -1] *= 0.25
    if case == "fresh_downstream":
        shifted = _normal((_N_CLASSES, width), _rng(phase, seed, "fresh-downstream"))
        # Hold each output row's scale fixed while replacing its sensitive directions.
        output[:, :-1] = F.normalize(shifted, dim=1) * output[:, :-1].norm(dim=1, keepdim=True)
    return torch.cat(tuple(block.flatten() for block in (first, second, output)))


@dataclass(frozen=True)
class _Data:
    x: torch.Tensor
    labels: torch.Tensor
    teacher_hash: str
    sample_hashes: tuple
    batch_hashes: tuple
    evaluation_hash: str

    def batch(self, step):
        rows = slice(step * _BATCH, (step + 1) * _BATCH)
        return self.x[rows], self.labels[rows]

    def evaluation(self):
        return self.x[-_EVAL_ROWS:], self.labels[-_EVAL_ROWS:]


def _data(phase, seed, steps):
    teacher_rng = _rng(phase, seed, "teacher")
    teacher_in = _normal((7, _N_INPUT), teacher_rng) / math.sqrt(_N_INPUT)
    teacher_out = _normal((_N_CLASSES, 7), teacher_rng) / math.sqrt(7)
    teacher_bias = _normal((_N_CLASSES,), teacher_rng) * 0.12
    rng = _rng(phase, seed, "samples")
    x = _normal((steps * _BATCH + _EVAL_ROWS, _N_INPUT), rng)
    hidden = (x @ teacher_in.T).tanh()
    labels = (hidden @ teacher_out.T + teacher_bias + _normal((len(x), _N_CLASSES), rng) * 0.14)
    labels = labels.argmax(dim=-1)
    sample_hashes = tuple(_digest(row) for row in x)
    batch_hashes = tuple(
        _digest(x[start:start + _BATCH], labels[start:start + _BATCH])
        for start in range(0, steps * _BATCH, _BATCH)
    )
    return _Data(
        x, labels, _digest(teacher_in, teacher_out, teacher_bias), sample_hashes,
        batch_hashes, _digest(x[-_EVAL_ROWS:], labels[-_EVAL_ROWS:]),
    )


@dataclass(frozen=True)
class _Episode:
    phase: str
    seed: int
    case: str
    layout: _Layout
    theta: torch.Tensor
    data: _Data

    def manifest(self):
        first, second, output = self.layout.split(self.theta)
        return {
            "seed": self.seed,
            "case": self.case,
            "task_content_hash": _digest(self.data.teacher_hash, self.theta),
            "teacher_hash": self.data.teacher_hash,
            "initial_theta_hash": _digest(self.theta),
            "initial_layer_hashes": [_digest(first), _digest(second), _digest(output)],
            "initial_downstream_matrix_hash": _digest(output[:, :-1]),
            "input_and_labels_hash": _digest(self.data.x, self.data.labels),
            "sample_hashes": list(self.data.sample_hashes),
            "batch_hashes": list(self.data.batch_hashes),
            "evaluation_hash": self.data.evaluation_hash,
        }


def _episodes(phase, seeds, cases, steps):
    episodes = []
    for seed in seeds:
        data = _data(phase, seed, steps)
        for case in cases:
            layout = _Layout(_WIDTH * (2 if case == "hidden_2x" else 1))
            theta = _initial_weights(layout, phase, seed, case)
            episodes.append(_Episode(phase, seed, case, layout, theta, data))
    return tuple(episodes)


def _assert_independent(left, right):
    for field in ("seed", "task_content_hash", "teacher_hash", "initial_theta_hash", "initial_downstream_matrix_hash"):
        guards.check_disjoint(
            {row[field] for row in left}, {row[field] for row in right}, label=field,
        )
    guards.check_disjoint(
        {item for row in left for item in row["sample_hashes"]},
        {item for row in right for item in row["sample_hashes"]},
        label="actual input rows",
    )


def _feature_map(x, a1, a2, residual, history, centre_nll):
    return MappingProxyType({
        "x": x,
        "a1": a1,
        "a2": a2,
        "residual": residual,
        "history": history,
        "centre_nll": centre_nll,
    })


def _clamped_residual(residual):
    # This transform also prevents the output block from computing the exact CE gradient.
    return residual / (1.0 + 0.50 * residual.abs())


def _predictor_design(features):
    residual = _clamped_residual(features["residual"])
    a1, a2 = features["a1"], features["a2"]
    first = _local_design(features["x"], 1.0 - a1.square(), residual)
    second = _local_design(a1, 1.0 - a2.square(), residual)
    output = _local_design(a2, torch.ones_like(residual), residual)
    return first, second, output


def _local_design(upstream, gate, residual):
    augmented = torch.cat((upstream, torch.ones_like(upstream[:, :1])), dim=1)
    return torch.einsum("bn,bi,bc->nic", gate, augmented, residual) / len(upstream)


@dataclass(frozen=True)
class _Predictor:
    coefficients: tuple
    history_gain: float

    def map(self, *, x, a1, a2, residual, history, centre_nll):
        """A frozen forward-feature map with no model parameter or gradient input."""
        with _kernel_entry("learned_map") as audit:
            features = dict(zip(_FEATURE_NAMES, (x, a1, a2, residual, history, centre_nll)))
            audit.verify_features("learned_map", features)
            if any(value.requires_grad or value.grad_fn is not None for value in features.values()):
                audit.reject("forward feature tensors must have no autograd state")
            blocks = []
            for design, coefficient in zip(_predictor_design(features), self.coefficients):
                row_types = torch.arange(len(design)) % len(coefficient)
                blocks.append((design * coefficient[row_types, None, :]).sum(dim=-1).flatten())
            result = torch.cat(blocks) - self.history_gain * history
            audit.seal_output("learned_map", result, _digest(result))
            return result

    def fingerprint(self):
        return _digest(*self.coefficients, self.history_gain)


def _exact(layout, theta, x, labels):
    if torch.is_inference_mode_enabled():
        raise RuntimeError("exact reference phase cannot run inside inference mode")
    with torch.enable_grad():
        leaf = theta.detach().clone().requires_grad_(True)
        x_copy = x.detach().clone()
        labels_copy = labels.detach().clone()
        if any(
            source.data_ptr() == clone.data_ptr()
            for source, clone in ((theta, leaf), (x, x_copy), (labels, labels_copy))
        ):
            raise RuntimeError("exact reference must use independent storage")
        logits, a1, a2 = _mlp(layout, leaf, x_copy)
        nll = _nll(logits, labels_copy)
        target, = torch.autograd.grad(nll, leaf)
    return nll.detach(), logits.detach(), a1.detach(), a2.detach(), target.detach()


def _fit(episodes, steps):
    start = time.perf_counter()
    fit_rec = []
    gram = tuple(torch.zeros((groups, _N_CLASSES, _N_CLASSES), dtype=_DTYPE)
                 for groups in (_CHANNELS, _CHANNELS, _N_CLASSES))
    rhs = tuple(torch.zeros((len(block), _N_CLASSES), dtype=_DTYPE) for block in gram)
    history_cross = tuple(torch.zeros_like(block) for block in rhs)
    history_numerator = 0.0
    history_denominator = 0.0
    bp_count = 0
    supervised_s = 0.0
    for episode in episodes:
        theta = episode.theta.clone()
        history = torch.zeros_like(theta)
        for step in range(steps):
            x, labels = episode.data.batch(step)
            reference_start = time.perf_counter()
            nll, logits, a1, a2, gradient = _exact(episode.layout, theta, x, labels)
            supervised_s += time.perf_counter() - reference_start
            bp_count += 1
            residual = logits.softmax(-1) - F.one_hot(labels, _N_CLASSES)
            features = _feature_map(x, a1, a2, residual, history, nll)
            for design, target, previous, block, cross, h_cross in zip(
                _predictor_design(features), episode.layout.split(gradient),
                episode.layout.split(-history), gram, rhs, history_cross,
            ):
                types = torch.arange(len(design)) % len(block)
                for group in range(len(block)):
                    rows = design[types == group].reshape(-1, _N_CLASSES)
                    values = target[types == group].flatten()
                    block[group].add_(rows.T @ rows)
                    cross[group].add_(rows.T @ values)
                    h_cross[group].add_(rows.T @ previous[types == group].flatten())
            history_numerator -= float(history @ gradient)
            history_denominator += float(history @ history)
            fit_rec.append({
                "seed": episode.seed,
                "step": step,
                "batch_hash": _digest(x, labels),
                "theta_hash": _digest(theta),
                "features_hash": _digest(*features.values()),
            })
            change = -0.22 * gradient
            theta = theta + change
            history = 0.8 * history + 0.2 * change
    ridge = 0.025
    regularized = tuple(block + ridge * torch.eye(_N_CLASSES, dtype=_DTYPE) for block in gram)
    fitted = tuple(torch.linalg.solve(block, cross) for block, cross in zip(regularized, rhs))
    history_fit = tuple(torch.linalg.solve(block, cross) for block, cross in zip(regularized, history_cross))
    history_numerator -= sum(float((cross * coef).sum()) for cross, coef in zip(history_cross, fitted))
    history_denominator -= sum(float((cross * coef).sum()) for cross, coef in zip(history_cross, history_fit))
    history_gain = max(0.0, min(0.30, history_numerator / (history_denominator + ridge)))
    fitted = tuple(coef - history_gain * prior for coef, prior in zip(fitted, history_fit))
    predictor = _Predictor(fitted, history_gain)
    return predictor, {
        "supervision": "isolated fit-only exact torch.autograd.grad, one copy per fit batch",
        "forward_count": bp_count,
        "backprop_count": bp_count,
        "supervised_forward_and_backprop_seconds": supervised_s,
        "total_seconds": time.perf_counter() - start,
        "ridge": ridge,
        "coefficients": [block.tolist() for block in predictor.coefficients],
        "coefficient_shapes": [list(block.shape) for block in predictor.coefficients],
        "history_gain": history_gain,
        "predictor_hash": predictor.fingerprint(),
        "fit_records": fit_rec,
    }


@dataclass(frozen=True)
class _Proposal:
    directions: torch.Tensor
    prior: torch.Tensor | None
    raw_hash: str
    qr_calls: int
    qr_seconds: float

    def content_hash(self):
        return _digest(
            self.directions, None if self.prior is None else _digest(self.prior),
            self.raw_hash, self.qr_calls, self.qr_seconds,
        )


def _propose(method, predictor, rng, features):
    with _kernel_entry("proposal") as audit:
        if method != audit.method:
            audit.reject("proposal method differs from the episode contract")
        audit.verify_features("proposal", features)
        prior = None
        if method == "learned_grad_searcher":
            prior = guards.call_proposer(predictor.map, features, _FEATURES)
            audit.verify_output("learned_map", prior, _digest(prior))
        elif method == "momentum_subspace_zo":
            prior = -features["history"]
        if prior is not None and float(prior.norm()) < 1e-12:
            prior = None
        dimension = features["history"].numel()
        random_columns = _normal((dimension, _K - int(prior is not None)), rng)
        raw = random_columns if prior is None else torch.column_stack((prior, random_columns))
        raw_hash = _digest(random_columns)
        if method == "random_zo_k":
            result = _Proposal(F.normalize(raw, dim=0), prior, raw_hash, 0, 0.0)
        else:
            start = time.perf_counter()
            directions, triangular = torch.linalg.qr(raw, mode="reduced")
            directions = directions * torch.sign(triangular.diag())
            result = _Proposal(directions, prior, raw_hash, 1, time.perf_counter() - start)
        audit.seal_output("proposal", result, result.content_hash())
        return result


@dataclass(frozen=True)
class _Snapshot:
    step: int
    theta: torch.Tensor
    x: torch.Tensor
    labels: torch.Tensor
    estimate: torch.Tensor
    proposal: _Proposal
    centre_nll: float
    step_record: dict

    def content_hash(self):
        return _digest(
            self.step, self.theta, self.x, self.labels, self.estimate, self.proposal.directions,
            None if self.proposal.prior is None else _digest(self.proposal.prior),
            self.centre_nll, self.step_record,
        )


@dataclass(frozen=True)
class _RunArtifacts:
    snapshots: tuple
    final_theta: torch.Tensor
    final_history: torch.Tensor
    history_seal: _HistorySeal

    def verify_history(self, step, sha256):
        if not self.history_seal.matches(step, self.final_history) or self.history_seal.sha256 != sha256:
            raise guards.AuditViolation("sealed final history artifact was replaced")

    def content_hash(self):
        return _digest(
            [snapshot.content_hash() for snapshot in self.snapshots],
            self.final_theta, self.final_history,
        )


def _run_episode(episode, method, predictor, rate, steps, *, candidate=None, details=False):
    if _FORWARD_FAILURES.get() is None or not guards._ACTIVE_GUARDS.get() or not torch.is_inference_mode_enabled():
        raise guards.AuditViolation("episode requires the active forward-only guard for evaluations and updates")
    if _ACTIVE_EPISODE.get() is not None:
        _ACTIVE_EPISODE.get().reject("nested forward episode")
    audit = _EpisodeAudit(method, steps)
    token = _ACTIVE_EPISODE.set(audit)
    try:
        return _execute_episode(episode, method, predictor, rate, steps, audit, candidate, details)
    finally:
        _ACTIVE_EPISODE.reset(token)


def _execute_episode(episode, method, predictor, rate, steps, audit, candidate, details):
    started = time.perf_counter()
    layout, data = episode.layout, episode.data
    theta = episode.theta.clone()
    audit.initialize_history(theta)
    rng = _rng(episode.phase, episode.seed, episode.case, method, candidate, "proposal")
    xs_val, ys_val = data.evaluation()
    actual_evaluation_hash = _digest(xs_val, ys_val)
    if actual_evaluation_hash != data.evaluation_hash:
        raise RuntimeError("evaluation input differs from frozen plan")
    records = []
    snapshots = []
    timings = dict.fromkeys(("centre_seconds", "probe_seconds", "proposal_seconds", "qr_seconds",
                             "evaluation_seconds"), 0.0)
    orthogonal_calls = 0
    prior_uses = 0
    max_offdiag = 0.0
    max_norm_error = 0.0
    start_eval = time.perf_counter()
    with audit.phase("evaluation_initial"):
        initial_nll = float(_nll(_mlp(layout, theta, xs_val)[0], ys_val))
    timings["evaluation_seconds"] += time.perf_counter() - start_eval
    for step in range(steps):
        x, labels = data.batch(step)
        batch_hash = _digest(x, labels)
        if batch_hash != data.batch_hashes[step]:
            raise RuntimeError("training input differs from frozen plan")
        last_theta, last_history = theta, audit.history(step)

        centre_started = time.perf_counter()
        with audit.phase("step", step=step):
            logits, a1, a2 = _mlp(layout, theta, x)
        centre = _nll(logits, labels)
        centre_nll = float(centre)
        if not math.isfinite(centre_nll):
            raise FloatingPointError("non-finite centre NLL")
        residual = logits.softmax(-1) - F.one_hot(labels, _N_CLASSES)
        # The measured centre loss governs both the common probe radius and the update gain.
        centre_scale = math.sqrt(1.0 + centre_nll)
        radius = 0.003 * centre_scale
        timings["centre_seconds"] += time.perf_counter() - centre_started

        proposal_started = time.perf_counter()
        with audit.phase("proposal", step=step):
            audit.seal_features(x, a1, a2, residual, centre)
            features = _feature_map(x, a1, a2, residual, last_history, centre)
            proposal = _propose(method, predictor, rng, features)
            audit.verify_output("proposal", proposal, proposal.content_hash())
        timings["proposal_seconds"] += time.perf_counter() - proposal_started
        timings["qr_seconds"] += proposal.qr_seconds
        orthogonal_calls += proposal.qr_calls
        prior_uses += int(proposal.prior is not None)

        directions = proposal.directions
        gram = directions.T @ directions
        norms_error = float((gram.diag() - 1.0).abs().max())
        offdiag = float((gram - gram.diag().diag()).abs().max())
        max_offdiag = max(max_offdiag, offdiag)
        max_norm_error = max(max_norm_error, norms_error)

        probe_started = time.perf_counter()
        scores = []
        with audit.phase("probe", step=step):
            for direction in directions.unbind(dim=1):
                positive = _nll(_mlp(layout, theta + radius * direction, x)[0], labels)
                negative = _nll(_mlp(layout, theta - radius * direction, x)[0], labels)
                scores.append((positive - negative) / (2.0 * radius))
        scores = torch.stack(scores)
        estimate = (layout.dimensions / _K) * (directions @ scores)
        estimate_norm = float(estimate.norm())
        if not math.isfinite(estimate_norm):
            raise FloatingPointError("non-finite finite-difference estimate")
        timings["probe_seconds"] += time.perf_counter() - probe_started

        delta = -(rate / (centre_scale * max(1.0, estimate_norm))) * estimate
        theta = theta + delta
        applied_delta = audit.commit_history(step, last_theta, theta)
        history = audit.history(step + 1)
        record = {
            "step": step,
            "batch_hash": batch_hash,
            "theta_before_hash": _digest(last_theta),
            "theta_after_hash": _digest(theta),
            "history_before_hash": _digest(last_history),
            "history_after_hash": _digest(history),
            "candidate_hash": _digest(directions),
            "random_draw_hash": proposal.raw_hash,
            "prior_hash": None if proposal.prior is None else _digest(proposal.prior),
            "centre_features_hash": _digest(*features.values()),
            "estimate_hash": _digest(estimate),
            "apply_delta_hash": _digest(applied_delta),
            "applied_delta_norm": float(applied_delta.norm()),
            "centre_nll": centre_nll,
            "fd_radius": radius,
            "candidate_offdiag_max": offdiag,
            "candidate_norm_error": norms_error,
            "qr_calls": proposal.qr_calls,
        }
        records.append(record)
        if details and step in {0, steps // 2, steps - 1}:
            snapshots.append(_Snapshot(step, last_theta, x, labels, estimate, proposal, centre_nll, record))

    eval_started = time.perf_counter()
    with audit.phase("evaluation_final"):
        final_nll = float(_nll(_mlp(layout, theta, xs_val)[0], ys_val))
    timings["evaluation_seconds"] += time.perf_counter() - eval_started
    if not all(map(math.isfinite, (initial_nll, final_nll))):
        raise FloatingPointError("non-finite held-out NLL")
    budget_report = audit.report()
    history_seal, history_provenance = audit.final_history()
    if not details:
        del budget_report["events"]
        del budget_report["learned_map"]["events"]
    if max_norm_error > 1e-12 or (method != "random_zo_k" and max_offdiag > 1e-12):
        raise RuntimeError("candidate normality or orthogonality check failed")
    expected_qr = 0 if method == "random_zo_k" else steps
    if orthogonal_calls != expected_qr:
        raise RuntimeError("proposal QR count differs from method contract")
    if method == "momentum_subspace_zo" and prior_uses != steps - 1:
        raise RuntimeError("momentum baseline did not use all available nonzero history")

    report = {
        "seed": episode.seed,
        "case": episode.case,
        "method": method,
        "dimensions": layout.dimensions,
        "rate": rate,
        "initial_nll": initial_nll,
        "final_nll": final_nll,
        "nll_improvement": initial_nll - final_nll,
        "evaluation_input_hash": actual_evaluation_hash,
        "initial_theta_hash": records[0]["theta_before_hash"],
        "final_theta_hash": _digest(theta),
        "final_history_hash": _digest(history),
        "proposal_rng_seed": _stream_id(episode.phase, episode.seed, episode.case, method, candidate, "proposal"),
        "orthogonal_qr_calls": orthogonal_calls,
        "structured_prior_uses": prior_uses,
        "candidate_max_abs_offdiag": max_offdiag,
        "candidate_max_norm_error": max_norm_error,
        "budget": budget_report,
        "history_provenance": history_provenance,
        "learned_map_seconds": budget_report["learned_map"]["seconds"],
        **timings,
        "runtime_seconds": time.perf_counter() - started,
    }
    if details:
        report["steps"] = records
    state = _RunArtifacts(tuple(snapshots), theta, history, history_seal)
    state.verify_history(steps, report["final_history_hash"])
    return report, state


@contextmanager
def _forward_scope(tracked, aliases):
    def block(name):
        def deny(*args, **kwargs):
            aliases.append(name)
            raise guards.AuditViolation(f"forward-only phase attempted {name}")
        return deny

    alias_apis = (
        (torch.Tensor, "requires_grad_"),
        (torch.Tensor, "retain_grad"),
        (torch.autograd.forward_ad, "make_dual"),
        (torch.func, "grad"),
        (torch.func, "grad_and_value"),
        (torch.func, "vjp"),
        (torch.func, "jvp"),
        (torch.func, "jacfwd"),
        (torch.func, "jacrev"),
        (torch.func, "hessian"),
    )
    with torch.inference_mode(), guards.ZeroBackpropGuard(*tracked) as guard, ExitStack() as stack:
        for owner, name in alias_apis:
            stack.enter_context(patch.object(owner, name, new=block(f"{owner.__name__}.{name}")))
        stack.enter_context(patch.object(torch.Tensor, "_grad", new=property(
            getattr(torch.Tensor, "_grad").__get__,
            block("Tensor._grad assignment"),
            block("Tensor._grad deletion"),
        )))
        stack.enter_context(patch.object(torch.Tensor, "requires_grad", new=property(
            getattr(torch.Tensor, "requires_grad").__get__,
            block("Tensor.requires_grad assignment"),
        )))
        failures = []
        token = _FORWARD_FAILURES.set(failures)
        try:
            yield guard
            if aliases:
                raise guards.AuditViolation("forward-only alias audit rejected: " + ", ".join(aliases))
            if failures:
                raise guards.AuditViolation("forward-only episode audit rejected: " + ", ".join(failures))
        finally:
            _FORWARD_FAILURES.reset(token)


def _guard_negative_controls(predictor):
    tracked = torch.zeros(4, dtype=_DTYPE)
    attacks = {
        "tensor_backward": lambda: tracked.backward(),
        "autograd_grad": lambda: torch.autograd.grad(tracked.sum(), tracked),
        "autograd_backward": lambda: torch.autograd.backward(tracked.sum()),
        "grad_assignment": lambda: setattr(tracked, "grad", tracked.clone()),
        "grad_alias_assignment": lambda: setattr(tracked, "_grad", tracked.clone()),
        "requires_grad_alias": lambda: tracked.requires_grad_(True),
        "requires_grad_assignment": lambda: setattr(tracked, "requires_grad", True),
        "enable_grad": lambda: _enter_test_context(torch.enable_grad()),
        "disable_inference": lambda: _enter_test_context(torch.inference_mode(False)),
        "func_grad": lambda: torch.func.grad(torch.sum)(tracked),
        "func_jvp": lambda: torch.func.jvp(torch.sum, (tracked,), (tracked,)),
    }
    results = {}
    for name, attack in attacks.items():
        alias_attempts = []
        try:
            with _forward_scope((tracked,), alias_attempts) as guard:
                try:
                    attack()
                except guards.AuditViolation:
                    # The enclosing scope must reject even if its caller swallows the violation.
                    pass
        except guards.AuditViolation:
            results[name] = list(guard.attempts) + alias_attempts
            if not results[name]:
                raise RuntimeError(f"{name} failed without a recorded attack")
        else:
            raise RuntimeError(f"guard permitted attack {name}")
    x = torch.zeros((_BATCH, _N_INPUT), dtype=_DTYPE)
    hidden = torch.zeros((_BATCH, _WIDTH), dtype=_DTYPE)
    residual = torch.zeros((_BATCH, _N_CLASSES), dtype=_DTYPE)
    layout = _Layout(_WIDTH)
    features = dict(_feature_map(x, hidden, hidden, residual, torch.zeros(layout.dimensions), torch.zeros(())))
    features["grad"] = tracked
    try:
        predictor.map(**features)
    except TypeError as error:
        results["predictor_grad_input"] = [str(error)]
    else:
        raise RuntimeError("learned predictor accepted a gradient key")
    return results


def _enter_test_context(context):
    with context:
        return None


def _dev_search(episodes, predictor, steps):
    attempts = []
    trials = {}
    rates = {}
    with _forward_scope(tuple(episode.theta for episode in episodes), attempts) as guard:
        for method in _METHODS:
            candidates = []
            for index, rate in enumerate(_DEV_RATES):
                rows = []
                for episode in episodes:
                    row, artifacts = _run_episode(episode, method, predictor, rate, steps, candidate=index)
                    artifacts.verify_history(steps, row["history_provenance"]["final_history_sha256"])
                    row["run_state_hash"] = artifacts.content_hash()
                    rows.append(row)
                avg = sum(row["final_nll"] for row in rows) / len(rows)
                candidates.append({"candidate": index, "rate": rate, "mean_final_nll": avg, "runs": rows})
            trials[method] = candidates
            rates[method] = min(candidates, key=lambda row: (row["mean_final_nll"], row["candidate"]))["rate"]
    return rates, {
        "selection": "lowest mean held-out development NLL, then earlier candidate",
        "candidates_per_method": len(_DEV_RATES),
        "candidates": trials,
        "selected_rates": dict(rates),
        "guard": {**guard.report(), "alias_attempts": attempts},
    }


def _block_metrics(estimate, reference):
    pred_norm = float(estimate.norm())
    ref_norm = float(reference.norm())
    defined = pred_norm > 1e-12 and ref_norm > 1e-12
    cosine = float(estimate @ reference) / (pred_norm * ref_norm) if defined else None
    return {
        "status": "ok" if defined else "undefined_zero_norm",
        "cosine": min(1.0, max(-1.0, cosine)) if defined else None,
        "estimate_norm": pred_norm,
        "reference_norm": ref_norm,
        "norm_ratio": pred_norm / ref_norm if ref_norm > 1e-12 else None,
    }


def _layer_metrics(layout, candidate, reference):
    offsets = (0, layout.sizes[0], sum(layout.sizes[:2]), layout.dimensions)
    sections = {
        "global": slice(None),
        "hidden_combined": slice(None, offsets[2]),
        "hidden_one": slice(None, offsets[1]),
        "hidden_two": slice(offsets[1], offsets[2]),
        "output": slice(offsets[2], None),
    }
    metrics = {
        name: _block_metrics(candidate[section], reference[section])
        for name, section in sections.items()
    }
    guards.check_cosines({
        "output_cosine": metrics["output"]["cosine"],
        "output_cosine_status": metrics["output"]["status"],
        "hidden_cosine": metrics["hidden_combined"]["cosine"],
        "hidden_cosine_status": metrics["hidden_combined"]["status"],
    })
    return metrics


def _diagnose(episodes, forward_runs, artifacts):
    if _ACTIVE_EPISODE.get() is not None or _FORWARD_FAILURES.get() is not None:
        raise guards.AuditViolation("exact diagnostics require the sealed episode scope to have closed")
    start = time.perf_counter()
    by_case = {(episode.seed, episode.case): episode for episode in episodes}
    results = []
    exact_calls = 0
    for row, state in zip(forward_runs, artifacts, strict=True):
        layout = by_case[row["seed"], row["case"]].layout
        measurements = []
        for snapshot in state.snapshots:
            reference_nll, _, _, _, true_grad = _exact(layout, snapshot.theta, snapshot.x, snapshot.labels)
            exact_calls += 1
            if abs(float(reference_nll) - snapshot.centre_nll) > 1e-12:
                raise RuntimeError("diagnostic theta or batch differs from observed centre")
            metrics = {
                "step": snapshot.step,
                "snapshot_hash": snapshot.content_hash(),
                "theta_hash": _digest(snapshot.theta),
                "batch_hash": _digest(snapshot.x, snapshot.labels),
                "reference_hash": _digest(true_grad),
                "centre_nll": snapshot.centre_nll,
                "reference_nll": float(reference_nll),
                "applied_delta_norm": snapshot.step_record["applied_delta_norm"],
                "estimate": _layer_metrics(layout, snapshot.estimate, true_grad),
                "proposal_first_direction": _layer_metrics(layout, snapshot.proposal.directions[:, 0], true_grad),
                "structured_prior": None,
            }
            if snapshot.proposal.prior is not None:
                metrics["structured_prior"] = _layer_metrics(layout, snapshot.proposal.prior, true_grad)
            measurements.append(metrics)
        results.append({
            "seed": row["seed"], "case": row["case"], "method": row["method"], "checkpoints": measurements,
        })
    return results, {
        "phase": "isolated_exact_backprop_diagnostics_after_all_forward_updates_sealed",
        "private_clone_storage": True,
        "forward_count": exact_calls,
        "backprop_count": exact_calls,
        "runtime_seconds": time.perf_counter() - start,
    }


def _mean(values):
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


def _summary(runs, diagnostics):
    summary = {}
    for case in _CASES:
        summary[case] = {}
        for method in _METHODS:
            rows = [row for row in runs if row["case"] == case and row["method"] == method]
            matching = [row for row in diagnostics if row["case"] == case and row["method"] == method]
            blocks = matching[0]["checkpoints"][0]["estimate"].keys()
            initial = [row["checkpoints"][0] for row in matching]
            later = [diag for row in matching for diag in row["checkpoints"][1:]]
            summary[case][method] = {
                "n": len(rows),
                "mean_initial_validation_nll": _mean(row["initial_nll"] for row in rows),
                "mean_final_validation_nll": _mean(row["final_nll"] for row in rows),
                "mean_validation_nll_improvement": _mean(row["nll_improvement"] for row in rows),
                "same_theta_initial_centre_nll": _mean(check["centre_nll"] for check in initial),
                "same_theta_initial_estimate_cosines": {
                    key: _mean(check["estimate"][key]["cosine"] for check in initial) for key in blocks
                },
                "same_theta_initial_estimate_norms": {
                    key: _mean(check["estimate"][key]["estimate_norm"] for check in initial) for key in blocks
                },
                "same_theta_initial_reference_norms": {
                    key: _mean(check["estimate"][key]["reference_norm"] for check in initial) for key in blocks
                },
                "same_theta_initial_structured_prior_cosines": {
                    key: _mean(check["structured_prior"][key]["cosine"] for check in initial if check["structured_prior"])
                    for key in blocks
                },
                "own_trajectory_later_estimate_cosines": {
                    key: _mean(check["estimate"][key]["cosine"] for check in later) for key in blocks
                },
                "mean_runtime_seconds": _mean(row["runtime_seconds"] for row in rows),
                "mean_proposal_seconds": _mean(row["proposal_seconds"] for row in rows),
                "mean_qr_seconds": _mean(row["qr_seconds"] for row in rows),
                "mean_learned_map_seconds": _mean(row["learned_map_seconds"] for row in rows),
            }
    return summary


def _run_grad_search(seeds, quick):
    start = time.perf_counter()
    fit_steps, dev_steps, steps = (3, 4, 6) if quick else (8, 18, 36)
    fit_seeds = _FIT_SEEDS[:3] if quick else _FIT_SEEDS
    setup_start = time.perf_counter()
    fit_episodes = _episodes("fit", fit_seeds, ("unseen_iid",), fit_steps)
    dev_episodes = _episodes("dev", _DEV_SEEDS, ("unseen_iid",), dev_steps)
    fit_plan = [episode.manifest() for episode in fit_episodes]
    dev_plan = [episode.manifest() for episode in dev_episodes]
    fit_plan_hash, dev_plan_hash = _digest(fit_plan), _digest(dev_plan)
    _assert_independent(fit_plan, dev_plan)
    setup_seconds = time.perf_counter() - setup_start

    predictor, fit = _fit(fit_episodes, fit_steps)
    for row in fit["fit_records"]:
        matching = next(item for item in fit_plan if item["seed"] == row["seed"])
        if row["batch_hash"] != matching["batch_hashes"][row["step"]]:
            raise RuntimeError("fit consumed a batch outside the predeclared plan")
        if row["step"] == 0 and row["theta_hash"] != matching["initial_theta_hash"]:
            raise RuntimeError("fit initialization differs from its plan")
    dev_start = time.perf_counter()
    rates, dev = _dev_search(dev_episodes, predictor, dev_steps)
    dev_seconds = time.perf_counter() - dev_start
    for method in _METHODS:
        for candidate in dev["candidates"][method]:
            for row in candidate["runs"]:
                matching = next(item for item in dev_plan if item["seed"] == row["seed"])
                if (row["initial_theta_hash"] != matching["initial_theta_hash"]
                        or row["evaluation_input_hash"] != matching["evaluation_hash"]):
                    raise RuntimeError("development run did not consume its declared plan")
    frozen_hash = _digest(fit_plan, dev_plan, fit["fit_records"], predictor.fingerprint(), rates, dev["candidates"])
    negative_control_start = time.perf_counter()
    negative_controls = _guard_negative_controls(predictor)
    negative_control_seconds = time.perf_counter() - negative_control_start

    formal_setup_start = time.perf_counter()
    episodes = _episodes("formal", seeds, _CASES, steps)
    plans = [episode.manifest() for episode in episodes]
    formal_plan_hash = _digest(plans)
    _assert_independent(fit_plan, plans)
    _assert_independent(dev_plan, plans)
    for seed in seeds:
        iid, shifted, wide = (item for item in plans if item["seed"] == seed)
        if iid["initial_layer_hashes"][:2] != shifted["initial_layer_hashes"][:2]:
            raise RuntimeError("downstream shift changed upstream weights")
        if len({row["initial_downstream_matrix_hash"] for row in (iid, shifted, wide)}) != len(_CASES):
            raise RuntimeError("formal cases reused an output matrix")
        if len({row["input_and_labels_hash"] for row in (iid, shifted, wide)}) != 1:
            raise RuntimeError("formal controls require a common data set")
    formal_setup_seconds = time.perf_counter() - formal_setup_start

    formal_start = time.perf_counter()
    rows = []
    artifacts = []
    aliases = []
    with _forward_scope(tuple(episode.theta for episode in episodes), aliases) as guard:
        for episode, plan in zip(episodes, plans, strict=True):
            for method in _METHODS:
                row, state = _run_episode(episode, method, predictor, rates[method], steps, details=True)
                state.verify_history(steps, row["history_provenance"]["final_history_sha256"])
                if row["initial_theta_hash"] != plan["initial_theta_hash"] or row["evaluation_input_hash"] != plan["evaluation_hash"]:
                    raise RuntimeError("formal run did not consume its frozen episode")
                row["formal_state_hash"] = state.content_hash()
                rows.append(row)
                artifacts.append(state)
    formal_seconds = time.perf_counter() - formal_start
    formal_hash = _digest(rows)
    formal_behavior_hash = _digest([
        [row["formal_state_hash"], row["steps"], row["budget"]["observed"]]
        for row in rows
    ])
    diagnostic_rows, diagnostic_phase = _diagnose(episodes, rows, artifacts)
    for episode in episodes:
        initial = [
            diagnostic["checkpoints"][0]
            for diagnostic in diagnostic_rows
            if (diagnostic["seed"], diagnostic["case"]) == (episode.seed, episode.case)
        ]
        if len(initial) != len(_METHODS) or any(
            len({check[key] for check in initial}) != 1
            for key in ("theta_hash", "batch_hash", "reference_hash", "reference_nll")
        ):
            raise RuntimeError("initial diagnostic comparison was not paired")
    if _digest(rows) != formal_hash or any(
        state.content_hash() != row["formal_state_hash"]
        for row, state in zip(rows, artifacts, strict=True)
    ):
        raise RuntimeError("diagnostics mutated sealed formal results or state")
    if (
        _digest([episode.manifest() for episode in fit_episodes]) != fit_plan_hash
        or _digest([episode.manifest() for episode in dev_episodes]) != dev_plan_hash
        or _digest([episode.manifest() for episode in episodes]) != formal_plan_hash
        or _digest(fit_plan, dev_plan, fit["fit_records"], predictor.fingerprint(), rates, dev["candidates"]) != frozen_hash
    ):
        raise RuntimeError("fit, development, or formal material changed across the evaluation boundary")
    gates = {
        "real_compute_entry_budget": all(row["budget"]["phase_step_verified"] for row in rows),
        "learned_map_inner_budget": all(
            row["budget"]["learned_map"]["observed"] == row["budget"]["learned_map"]["expected"]
            and [event["step"] for event in row["budget"]["learned_map"]["events"]]
            == list(range(steps if row["method"] == "learned_grad_searcher" else 0))
            for row in rows
        ),
        "runner_owned_history_provenance": all(
            row["history_provenance"]["verified"]
            and row["history_provenance"]["runner_issued_states"] == steps + 1
            and row["history_provenance"]["verified_proposal_reads"] == steps
            and row["history_provenance"]["verified_learned_map_reads"] == row["budget"]["learned_map"]["observed"]
            and row["history_provenance"]["final_history_sha256"] == row["final_history_hash"]
            for row in rows
        ),
        "evaluation_inside_zero_backprop_guard": all(
            row["budget"]["all_entries_under_zero_backprop_guard"]
            and [event["phase"] for event in row["budget"]["events"] if event["kind"] == "evaluation"]
            == ["evaluation_initial", "evaluation_final"]
            for row in rows
        ),
    }
    if not all(gates.values()):
        raise guards.AuditViolation("formal compute or history provenance gates failed")
    result = {
        "status": "completed",
        "methods": list(_METHODS),
        "gates": gates,
        "protocol": {
            "model": "biased linear → tanh → biased linear → tanh → biased linear, multiclass CE",
            "dtype": str(_DTYPE),
            "seeds": list(seeds),
            "quick": quick,
            "k": _K,
            "batch_size": _BATCH,
            "held_out_evaluation_rows_per_case": _EVAL_ROWS,
            "fit_seeds": list(fit_seeds),
            "dev_seeds": list(_DEV_SEEDS),
            "fit_steps": fit_steps,
            "dev_steps": dev_steps,
            "formal_steps": steps,
            "per_step_main_forwards": 2 * _K + 1,
            "per_step_proposal_calls": 1,
            "per_step_learned_map_calls_inside_proposal": 1,
            "outer_evaluation_calls_per_run": 2,
            "fit_and_diagnostics_can_backprop": True,
            "formal_backprop_count": 0,
            "formal_proposer_allowed_keys": sorted(_FEATURES),
            "formal_proposer_history_source": "runner-issued EMA of committed zero-order parameter deltas, checked by object identity and content SHA-256",
            "main_centre_use": "measured loss sets sqrt(1+NLL) common radius and step normalization and supplies recorded residual/activations",
            "normal_baseline": "independent isotropic standard Gaussian columns normalized for equal-radius probes, no QR",
            "orthogonal_baseline": "reduced signed QR of K independent Gaussian columns",
            "momentum_baseline": "EMA of realized parameter deltas, first column negative EMA and remaining columns a Gaussian QR complement; zero history uses K random columns",
            "learned_proposal": "first column from ridge-fitted residual and activation map with a history term, Gaussian QR complement; no model weights supplied",
            "estimate": "D/K times sum of unit probe directions weighted by measured symmetric loss difference",
            "case_definitions": {
                "unseen_iid": "fresh teacher, inputs and actual weights; W2/W3 share the public generator channel means with fit",
                "fresh_downstream": "same formal teacher, data and upstream weights as IID; independently Gaussian W3 directions with each output-row norm and bias preserved",
                "hidden_2x": "fresh widened weights, both hidden layers 8→16; same formal teacher/data, matched public channel rules and fan-in scaling",
            },
            "diagnostic_pairing": "step 0 has identical theta and batch across all four methods in each seed/case; later checkpoints use each own theta and the same scheduled batches",
            "limits": [
                "synthetic classifier with structured initialization and no external dataset",
                "layer sizes 8 and 16, K=4, three seeds in the formal preset",
                "eager CPU, no evidence for larger or deeper networks",
            ],
        },
        "fit": {**fit, "plan": fit_plan},
        "dev": {**dev, "plan": dev_plan},
        "runs": rows,
        "diagnostics": {**diagnostic_phase, "runs": diagnostic_rows},
        "summary": _summary(rows, diagnostic_rows),
        "audit": {
            "fit_plan_hash": fit_plan_hash,
            "dev_plan_hash": dev_plan_hash,
            "fit_dev_frozen_hash": frozen_hash,
            "formal_plan_hash": formal_plan_hash,
            "formal_runs_frozen_hash": formal_hash,
            "formal_behavior_hash_without_timing": formal_behavior_hash,
            "formal_plan": plans,
            "content_partitions_disjoint_by_seed_teacher_theta_downstream_and_inputs": True,
            "frozen_material_rechecked_after_diagnostics": True,
            "initial_theta_batch_and_reference_paired": True,
            "formal_zero_backprop": {**guard.report(), "alias_attempts": aliases},
            "blocked_negative_controls": negative_controls,
        },
        "runtime": {
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "torch_version": str(torch.__version__),
            "compile_status": "eager_no_compilation",
            "compile_seconds": 0.0,
            "initial_setup_seconds": setup_seconds,
            "fit_seconds": fit["total_seconds"],
            "dev_seconds": dev_seconds,
            "negative_controls_seconds": negative_control_seconds,
            "formal_setup_seconds": formal_setup_seconds,
            "formal_seconds": formal_seconds,
            "diagnostics_seconds": diagnostic_phase["runtime_seconds"],
            "total_seconds": time.perf_counter() - start,
        },
    }
    json.dumps(result, allow_nan=False)
    result["runtime"]["total_seconds"] = time.perf_counter() - start
    return result


def run_grad_search(seeds: Iterable[int], device: str = "cpu", *, quick: bool = False) -> dict:
    """Run the budget-matched experiment sequentially and return strict JSON data."""
    if torch.device(device) != torch.device("cpu"):
        raise ValueError("grad_search supports the single-threaded CPU protocol")
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int for seed in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError("formal seeds must be nonempty distinct Python integers")
    guards.check_disjoint(set(seeds), set(_FIT_SEEDS) | set(_DEV_SEEDS), label="reserved seeds")
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _run_grad_search(seeds, quick)
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--json", action="store_true", help="print the complete audit data")
    arguments = parser.parse_args()
    try:
        output = run_grad_search(arguments.seeds, quick=arguments.quick)
    except (RuntimeError, ValueError) as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error)}))
        raise SystemExit(1) from error
    if not arguments.json:
        output = {key: output[key] for key in ("status", "summary", "runtime")}
    print(json.dumps(output, allow_nan=False, indent=2))
