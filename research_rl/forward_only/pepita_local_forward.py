"""Paired CPU benchmark for local two-pass PEPITA-style training.

The two passes use identical weights and the residual is softmax(logits)-onehot.
The presynaptic factors come from the normal pass, the variant described in
Dellaferrera and Kreiman (ICML 2022), sec. 3.2:
https://proceedings.mlr.press/v162/dellaferrera22a.html
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .guards import AuditViolation, ForwardBudget, ZeroBackpropGuard, check_disjoint, check_frozen, fingerprint_tree

_INPUTS = 12
_CLASSES = 4
_BATCH = 48
_SUPPORT = 384
_HELDOUT = 768
_FIT_WIDTH = (20, 16)
_DEV_WIDTH = (28, 20)
_FIT_IDS = (701, 709)
_DEV_IDS = (811, 821)
_METHODS = ("spsa", "spsa_mom_clip", "pepita_vanilla", "pepita_fitted", "sgd_backprop")
_SPSA_METHODS = _METHODS[:2]
_PERTURBATION_SCALES = (0.01, 0.035)
_SPSA_MOMENTUM = 0.9
_SPSA_SCALAR_CLIP = 0.75
_CLIP_STEP_NORM = 2.0
_MAX_WEIGHT_NORM = 1000.0
_ACTIVE_KERNEL_COUNTS = ContextVar("pepita_kernel_counts", default=None)


@contextmanager
def _track_kernels():
    counts = Counter()
    token = _ACTIVE_KERNEL_COUNTS.set(counts)
    try:
        yield counts
    finally:
        _ACTIVE_KERNEL_COUNTS.reset(token)


def _count_kernel(kind: str) -> None:
    counts = _ACTIVE_KERNEL_COUNTS.get()
    if counts is not None:
        counts[kind] += 1


@dataclass(frozen=True)
class _Rule:
    early_gain: float = 1.0
    late_gain: float = 1.0
    activity_damping: float = 0.0
    feedback_damping: float = 0.0


_VANILLA = _Rule()
_FIT_RULES = (
    _VANILLA,  # Untuned control, measured in the fit partition and excluded from the fitted search.
    _Rule(0.35, 0.70, 0.25, 0.75),
    _Rule(0.70, 0.35, 0.75, 0.25),
    _Rule(0.75, 0.75, 0.50, 0.50),
    _Rule(1.00, 1.00, 1.00, 0.75),
    _Rule(1.50, 1.25, 0.50, 1.00),
    _Rule(1.25, 1.50, 1.00, 0.50),
    _Rule(1.75, 1.75, 0.75, 0.75),
    _Rule(0.50, 0.50, 1.00, 1.00),
)


@dataclass(frozen=True)
class _Hyperparameters:
    lr: float
    scale: float = 0.0  # SPSA perturbation c or PEPITA input modulation multiplier.


_PEPITA_GRID = tuple(_Hyperparameters(lr, scale) for lr in (0.04, 0.16, 0.55) for scale in (0.5, 1.0))
_DEV_GRID = {
    "spsa": tuple(_Hyperparameters(lr, c) for lr in (0.001, 0.006, 0.035) for c in _PERTURBATION_SCALES),
    "spsa_mom_clip": tuple(_Hyperparameters(lr, c) for lr in (0.035, 0.105, 0.315) for c in _PERTURBATION_SCALES),
    "pepita_vanilla": _PEPITA_GRID,
    "pepita_fitted": _PEPITA_GRID,
    "sgd_backprop": tuple(_Hyperparameters(lr) for lr in (0.015, 0.04, 0.08, 0.16, 0.32, 0.64)),
}


def _seed(phase: str, task_id: int, purpose: str) -> int:
    digest = hashlib.sha256(f"pepita-v2/{phase}/{task_id}/{purpose}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63)


def _rng(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _append_batch_digest(digest, x: Tensor, y: Tensor) -> None:
    for tensor in (x, y):
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.numpy().tobytes())


@dataclass(frozen=True)
class _Task:
    phase: str
    task_id: int
    teacher: Tensor
    support_x: Tensor
    support_y: Tensor
    heldout_x: Tensor
    heldout_y: Tensor
    order: Tensor

    def seed(self, purpose: str) -> int:
        return _seed(self.phase, self.task_id, purpose)

    def manifest(self) -> dict:
        return {
            "task": f"{self.phase}:{self.task_id}",
            "teacher_sha256": fingerprint_tree(self.teacher),
            "seeds": {purpose: self.seed(purpose) for purpose in
                      ("teacher", "support", "heldout", "order", "weights", "feedback", "perturbation")},
            "support_pair_sha256": fingerprint_tree((self.support_x, self.support_y)),
            "heldout_pair_sha256": fingerprint_tree((self.heldout_x, self.heldout_y)),
            "support_examples": len(self.support_y),
            "heldout_examples": len(self.heldout_y),
            "support_class_counts": self.support_y.bincount(minlength=_CLASSES).tolist(),
            "heldout_class_counts": self.heldout_y.bincount(minlength=_CLASSES).tolist(),
            "heldout_majority_accuracy": float(self.heldout_y.bincount().max() / len(self.heldout_y)),
            "order_sha256": fingerprint_tree(self.order),
        }


def _make_task(phase: str, task_id: int, steps: int) -> _Task:
    rotation = torch.randn((_INPUTS, _INPUTS), dtype=torch.float32, generator=_rng(_seed(phase, task_id, "teacher")))
    teacher, _ = torch.linalg.qr(rotation)

    def sample(purpose: str, size: int) -> tuple[Tensor, Tensor]:
        x = torch.randn((size, _INPUTS), dtype=torch.float32, generator=_rng(_seed(phase, task_id, purpose)))
        linear, periodic, interaction = (x @ teacher).chunk(3, dim=1)
        logits = 0.78 * linear + 0.78 * torch.sin(1.4 * periodic) + 0.55 * linear * interaction
        return x, logits.argmax(dim=1)

    support_x, support_y = sample("support", _SUPPORT)
    heldout_x, heldout_y = sample("heldout", _HELDOUT)
    order_rng = _rng(_seed(phase, task_id, "order"))
    epochs = math.ceil(steps * _BATCH / _SUPPORT)
    order = torch.cat([torch.randperm(_SUPPORT, generator=order_rng) for _ in range(epochs)])
    return _Task(phase, task_id, teacher, support_x, support_y, heldout_x, heldout_y,
                 order.view(-1, _BATCH)[:steps])


class _MLP(nn.Module):
    """Three affine layers with tanh between them and a flat parameter buffer."""

    def __init__(self, widths: tuple[int, int], seed: int) -> None:
        super().__init__()
        dims = (_INPUTS, *widths, _CLASSES)
        self.shapes = tuple((d_out, d_in) for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.sizes = tuple(d_out * (d_in + 1) for d_out, d_in in self.shapes)
        generator = _rng(seed)
        parts = []
        for d_out, d_in in self.shapes:
            limit = math.sqrt(6.0 / (d_in + d_out))
            weight = torch.empty((d_out, d_in), dtype=torch.float32).uniform_(-limit, limit, generator=generator)
            parts.extend((weight.flatten(), torch.zeros(d_out, dtype=torch.float32)))
        self.weights = nn.Parameter(torch.cat(parts))

    def forward(self, x: Tensor, offset: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        _count_kernel("target")
        weights = self.weights if offset is None else self.weights + offset
        activations = []
        for index, ((d_out, d_in), packed) in enumerate(zip(self.shapes, weights.split(self.sizes))):
            w, b = packed.split((d_out * d_in, d_out))
            x = F.linear(x, w.view(d_out, d_in), b)
            if index < 2:
                x = x.tanh()
            activations.append(x)
        return activations[0], activations[1], activations[2]


def _pack_local(previous: Tensor, post: Tensor) -> Tensor:
    weight = (post.T @ previous).flatten() / len(previous)
    return torch.cat((weight, post.mean(dim=0)))


def _pepita_direction(x: Tensor, clean: tuple, modulated: tuple, error: Tensor, rule: _Rule) -> Tensor:
    _count_kernel("rule")
    h1, h2, _ = clean
    changed_h1, changed_h2, _ = modulated
    difference1, difference2 = h1 - changed_h1, h2 - changed_h2
    if rule != _VANILLA:
        residual_size = error.square().sum(dim=1, keepdim=True)
        feedback_gain = (1 + rule.feedback_damping * residual_size).reciprocal()
        for difference, activity, gain in ((difference1, h1, rule.early_gain),
                                           (difference2, h2, rule.late_gain)):
            activity_size = activity.square().mean(dim=1, keepdim=True)
            difference.mul_(gain * feedback_gain / (1 + rule.activity_damping * activity_size))
    return torch.cat((_pack_local(x, difference1), _pack_local(h1, difference2), _pack_local(h2, error)))


class _SPSARule:
    def __init__(self, weights: Tensor, use_momentum: bool) -> None:
        self.velocity = torch.zeros_like(weights) if use_momentum else None
        self.scalar_clipped_steps = 0
        self.nonzero_momentum_steps = 0
        self.nonzero_momentum_carry_steps = 0

    def __call__(self, positive: Tensor, negative: Tensor, signs: Tensor, scale: float) -> Tensor:
        _count_kernel("rule")
        scalar = (positive - negative) / (2 * scale)
        if self.velocity is None:
            return scalar * signs
        self.scalar_clipped_steps += int(scalar.abs() > _SPSA_SCALAR_CLIP)
        scalar = scalar.clamp(-_SPSA_SCALAR_CLIP, _SPSA_SCALAR_CLIP)
        self.velocity.mul_(_SPSA_MOMENTUM)
        self.nonzero_momentum_carry_steps += int(torch.count_nonzero(self.velocity) != 0)
        self.velocity.add_(scalar * signs, alpha=1 - _SPSA_MOMENTUM)
        self.nonzero_momentum_steps += int(torch.count_nonzero(self.velocity) != 0)
        return self.velocity


def _finite(number: float) -> float | None:
    return number if math.isfinite(number) else None


def _commit(model: _MLP, direction: Tensor, lr: float) -> tuple[str, tuple[float, ...]]:
    """Apply the common global L2 step cap. Reject unusable updates atomically."""
    update = -lr * direction
    size = float(torch.linalg.vector_norm(update))
    if not math.isfinite(size):
        return "nonfinite_update", ()
    clipped = size > _CLIP_STEP_NORM
    if clipped:
        update.mul_(_CLIP_STEP_NORM / size)
    candidate = model.weights + update
    candidate_norm = float(torch.linalg.vector_norm(candidate))
    if not math.isfinite(candidate_norm) or candidate_norm > _MAX_WEIGHT_NORM:
        return "weight_norm_guard", ()
    committed = candidate - model.weights
    by_layer = tuple(torch.linalg.vector_norm(part[:d_out * d_in])
                     for part, (d_out, d_in) in zip(committed.split(model.sizes), model.shapes))
    model.weights.copy_(candidate)
    return ("clipped" if clipped else "applied"), tuple(float(value) for value in by_layer)


@torch.no_grad()
def _evaluate(model: _MLP, x: Tensor, y: Tensor) -> dict:
    logits = model(x)[-1]
    loss = _finite(float(F.cross_entropy(logits, y)))
    return {"loss": loss, "accuracy": None if loss is None else float((logits.argmax(1) == y).double().mean())}


def _aux_memory(model: _MLP, method: str) -> dict:
    """Logical float32 workspace estimate, excluding data and model weights."""
    params = model.weights.numel()
    d1, d2 = model.shapes[0][0], model.shapes[1][0]
    acts = _BATCH * (d1 + d2 + _CLASSES)
    if method.startswith("pepita"):
        persistent = _INPUTS * _CLASSES
        scratch = 2 * acts + _BATCH * (_INPUTS + 2 * _CLASSES + d1 + d2 + 5) + 5 * params
    elif method in _SPSA_METHODS:
        persistent = params if method == "spsa_mom_clip" else 0
        scratch = acts + 8 * params  # includes integer/float signs and full parameter perturbations
    else:
        persistent = 0
        scratch = 2 * acts + _BATCH * (_CLASSES + d1 + d2) + 5 * params
    return {"parameter_bytes": 4 * params, "persistent_bytes": 4 * persistent,
            "workspace_estimate_bytes": 4 * (persistent + scratch),
            "kind": "logical training tensors, excludes dataset, parameters, allocator and library workspace"}


def _trial(task: _Task, widths: tuple[int, int], steps: int, method: str,
           hp: _Hyperparameters, rule: _Rule, *, detailed_audit: bool = False) -> dict:
    model = _MLP(widths, task.seed("weights"))
    feedback = None
    random_signs = None
    spsa_rule = None
    if method.startswith("pepita"):
        feedback = torch.randn((_INPUTS, _CLASSES), dtype=torch.float32, generator=_rng(task.seed("feedback")))
        feedback.mul_(math.sqrt(2 / _INPUTS) * hp.scale)
    elif method in _SPSA_METHODS:
        random_signs = _rng(task.seed("perturbation"))
        spsa_rule = _SPSARule(model.weights, method == "spsa_mom_clip")

    initial_weights = model.weights.detach().clone()
    initial_sha = fingerprint_tree(model.weights.detach())
    feedback_sha = None if feedback is None else fingerprint_tree(feedback)
    guard = None if method == "sgd_backprop" else ZeroBackpropGuard(model)
    budget = ForwardBudget()
    budget.observe(model, kind="target")
    with budget, _track_kernels() as actual_kernels, (guard if guard is not None else nullcontext()):
        with budget.phase("eval"):
            eval_started = time.perf_counter()
            initial_metrics = _evaluate(model, task.heldout_x, task.heldout_y)
            initial_eval_seconds = time.perf_counter() - eval_started
        digest = hashlib.sha256()
        attempted = applied = clipped = backward_calls = 0
        layer_write_counts = [0, 0, 0]
        status = "ok"
        highest_loss = last_loss = None
        started = time.perf_counter()
        with torch.no_grad():
            for step, indices in enumerate(task.order[:steps]):
                x, y = task.support_x[indices], task.support_y[indices]
                _append_batch_digest(digest, x, y)
                attempted += 1
                with budget.phase("step", step=step):
                    if feedback is not None:
                        clean = model(x)
                        error = clean[-1].softmax(dim=1)
                        error.scatter_add_(1, y[:, None], -torch.ones_like(error[:, :1]))
                        modulated = model(x + error @ feedback.T)
                        direction = budget.call("rule", _pepita_direction, x, clean, modulated, error, rule)
                        loss = F.cross_entropy(clean[-1], y)
                    elif spsa_rule is not None:
                        signs = torch.randint(2, model.weights.shape, generator=random_signs, dtype=torch.int8)
                        signs = signs.float().mul_(2).sub_(1)
                        offset = hp.scale * signs
                        positive = F.cross_entropy(model(x, offset)[-1], y)
                        negative = F.cross_entropy(model(x, -offset)[-1], y)
                        direction = budget.call("rule", spsa_rule, positive, negative, signs, hp.scale)
                        loss = 0.5 * (positive + negative)
                    else:
                        with torch.enable_grad():
                            loss = F.cross_entropy(model(x)[-1], y)
                            direction, = torch.autograd.grad(loss, (model.weights,))
                            backward_calls += 1
                last_loss = _finite(float(loss.detach()))
                if last_loss is None:
                    status = "nonfinite_training_loss"
                    break
                highest_loss = last_loss if highest_loss is None else max(highest_loss, last_loss)
                outcome, written_norms = _commit(model, direction, hp.lr)
                if not written_norms:
                    status = outcome
                    break
                applied += 1
                clipped += int(outcome == "clipped")
                for index, norm in enumerate(written_norms):
                    layer_write_counts[index] += int(norm > 0)
        train_seconds = time.perf_counter() - started

        train_forwards = attempted if guard is None else 2 * attempted
        rule_evals = 0 if guard is None else attempted
        with budget.phase("eval"):
            eval_started = time.perf_counter()
            final_metrics = _evaluate(model, task.heldout_x, task.heldout_y)
            final_eval_seconds = time.perf_counter() - eval_started
        expected = {"target": train_forwards + 2, "rule": rule_evals}
        if actual_kernels != Counter(expected):
            raise AuditViolation(f"PEPITA kernel executions {dict(actual_kernels)} differ from expected {expected}")
        for kind, count in expected.items():
            budget.record(kind, count)
        budget.check(expected)
        if detailed_audit:
            observed = Counter((event.phase, event.step, event.kind) for event in budget.events)
            declared = Counter({("eval", None, "target"): 2})
            for step in range(attempted):
                declared["step", step, "target"] = 1 if guard is None else 2
                if guard is not None:
                    declared["step", step, "rule"] = 1
            if observed != declared:
                raise RuntimeError(f"Observed forward counts differ from the per-step protocol for {method}")
    if final_metrics["loss"] is None and status == "ok":
        status = "nonfinite_evaluation"
    if feedback is not None:
        check_frozen(feedback, feedback_sha, label="fixed input feedback")
    weight_differences = (model.weights.detach() - initial_weights).split(model.sizes)
    result = {
        "method": method, "status": status, "hyperparameters": asdict(hp),
        "initial_metrics": initial_metrics, "loss": final_metrics["loss"], "accuracy": final_metrics["accuracy"],
        "steps_requested": steps, "steps_attempted": attempted, "steps_applied": applied,
        "steps_clipped": clipped, "steps_rejected": attempted - applied,
        "per_layer_nonzero_write_steps": layer_write_counts,
        "per_layer_parameter_delta_l2": [_finite(float(part.norm())) for part in weight_differences],
        "final_parameter_l2": _finite(float(model.weights.detach().norm())),
        "training_loss_observation": "mean of the two perturbed losses" if spsa_rule else "normal forward",
        "max_observed_train_loss": highest_loss, "last_observed_train_loss": last_loss,
        "main_forwards": train_forwards, "rule_evals": rule_evals, "eval_forwards": 2,
        "backprop_calls": backward_calls, "train_seconds": train_seconds,
        "eval_seconds": initial_eval_seconds + final_eval_seconds,
        "task": f"{task.phase}:{task.task_id}",
        "initial_parameter_sha256": initial_sha, "ordered_training_pairs_sha256": digest.hexdigest(),
        "final_parameter_sha256": fingerprint_tree(model.weights.detach()), "feedback_sha256": feedback_sha,
    }
    if detailed_audit:
        result.update({
            "runtime_gradient_guard": None if guard is None else guard.report(),
            "runtime_forward_budget": {**budget.report(), "kernel_observed": dict(actual_kernels)},
            "aux_memory": _aux_memory(model, method),
        })
    if spsa_rule is not None and spsa_rule.velocity is not None:
        result["spsa_mom_clip"] = {
            "scalar_clipped_steps": spsa_rule.scalar_clipped_steps,
            "nonzero_momentum_steps": spsa_rule.nonzero_momentum_steps,
            "nonzero_momentum_carry_steps": spsa_rule.nonzero_momentum_carry_steps,
        }
    return result


def _budget_totals(rows: Iterable[dict]) -> dict:
    fields = ("steps_requested", "steps_attempted", "steps_applied", "main_forwards", "rule_evals",
              "eval_forwards", "backprop_calls", "train_seconds", "eval_seconds")
    rows = tuple(rows)
    return {field: sum(row[field] for row in rows) for field in fields}


def _candidate_score(rows: list[dict]) -> tuple[float, float] | None:
    if any(row["status"] != "ok" for row in rows):
        return None
    return (sum(row["loss"] for row in rows) / len(rows), -sum(row["accuracy"] for row in rows) / len(rows))


def _select(candidates: list[dict]) -> int:
    valid = [(tuple(row["score"]), index) for index, row in enumerate(candidates) if row["score"] is not None]
    if not valid:
        return 0  # Preserve the failed trials and carry the registered fallback into the evaluation.
    return min(valid)[1]


def _fit_rule(tasks: tuple[_Task, ...], steps: int) -> tuple[_Rule, dict]:
    started = time.perf_counter()
    pairing = _Pairing(tasks, _FIT_WIDTH, steps)
    hp = _Hyperparameters(0.20, 1.0)
    table = []
    for rule in _FIT_RULES:
        rows = [_trial(task, _FIT_WIDTH, steps, "pepita_fitted", hp, rule) for task in tasks]
        for task, row in zip(tasks, rows):
            pairing.check(task, row)
        score = _candidate_score(rows)
        table.append({"rule": asdict(rule), "score": score, "rows": rows})
    selected = 1 + _select(table[1:])
    return _FIT_RULES[selected], {
        "status": "ok" if table[selected]["score"] is not None else "no_valid_candidate_fallback",
        "search": "finite pre-registered black-box joint grid; mean heldout cross-entropy, then accuracy",
        "unfitted_control_index": 0,
        "width": list(_FIT_WIDTH), "steps": steps, "fixed_hyperparameters": asdict(hp),
        "tasks": [f"{task.phase}:{task.task_id}" for task in tasks], "selected_index": selected, "candidates": table,
        "budget": _budget_totals(row for candidate in table for row in candidate["rows"]),
        "seconds": time.perf_counter() - started,
    }


def _select_configs(tasks: tuple[_Task, ...], steps: int, fitted: _Rule) -> tuple[dict, dict]:
    started = time.perf_counter()
    pairing = _Pairing(tasks, _DEV_WIDTH, steps)
    selected = {}
    table = {}
    for method, grid in _DEV_GRID.items():
        rule = fitted if method == "pepita_fitted" else _VANILLA
        candidates = []
        for hp in grid:
            rows = [_trial(task, _DEV_WIDTH, steps, method, hp, rule) for task in tasks]
            for task, row in zip(tasks, rows):
                pairing.check(task, row)
            candidates.append({"hyperparameters": asdict(hp), "score": _candidate_score(rows), "rows": rows})
        index = _select(candidates)
        selected[method] = grid[index]
        table[method] = {
            "status": "ok" if candidates[index]["score"] is not None else "no_valid_candidate_fallback",
            "selected_index": index, "candidates": candidates,
            "budget": _budget_totals(row for candidate in candidates for row in candidate["rows"]),
        }
    return selected, {
        "search": "independent training from the same init per candidate; mean dev cross-entropy, then accuracy",
        "width": list(_DEV_WIDTH), "steps": steps, "tasks": [f"{task.phase}:{task.task_id}" for task in tasks],
        "candidates_per_method": len(_PEPITA_GRID), "by_method": table,
        "budget": _budget_totals(row for result in table.values() for candidate in result["candidates"]
                                 for row in candidate["rows"]),
        "seconds": time.perf_counter() - started,
    }


def _audit_partitions(tasks: tuple[_Task, ...], manifests: list[dict]) -> int:
    sample_hashes: set[bytes] = set()
    generator_seeds: set[int] = set()
    teacher_hashes: set[str] = set()
    for task, manifest in zip(tasks, manifests):
        teacher_hash = manifest["teacher_sha256"]
        check_disjoint(teacher_hashes, (teacher_hash,), label="task teacher content")
        teacher_hashes.add(teacher_hash)
        new_seeds = tuple(manifest["seeds"].values())
        if len(set(new_seeds)) != len(new_seeds):
            raise RuntimeError(f"Duplicate generator seeds in {manifest['task']}")
        check_disjoint(generator_seeds, new_seeds, label="generator seeds")
        generator_seeds.update(new_seeds)
        for part in (task.support_x, task.heldout_x):
            new_samples = tuple(hashlib.sha256(row.tobytes()).digest() for row in part.numpy())
            if len(set(new_samples)) != len(new_samples):
                raise RuntimeError(f"Duplicate sample content in {manifest['task']}")
            check_disjoint(sample_hashes, new_samples, label="sample input content")
            sample_hashes.update(new_samples)
    return len(sample_hashes)


def _ordered_digest(task: _Task, steps: int) -> str:
    digest = hashlib.sha256()
    for ids in task.order[:steps]:
        _append_batch_digest(digest, task.support_x[ids], task.support_y[ids])
    return digest.hexdigest()


class _Pairing:
    def __init__(self, tasks: tuple[_Task, ...], widths: tuple[int, int], steps: int) -> None:
        self.initial = {task.task_id: fingerprint_tree(_MLP(widths, task.seed("weights")).weights.detach())
                        for task in tasks}
        self.inputs = {(task.task_id, steps): _ordered_digest(task, steps) for task in tasks}

    def check(self, task: _Task, row: dict) -> None:
        key = (task.task_id, row["steps_attempted"])
        if key not in self.inputs:
            self.inputs[key] = _ordered_digest(task, key[1])
        if row["initial_parameter_sha256"] != self.initial[task.task_id]:
            raise RuntimeError(f"Unpaired initial parameters for {row['method']}/{row['task']}")
        if row["ordered_training_pairs_sha256"] != self.inputs[key]:
            raise RuntimeError(f"Unpaired ordered training samples for {row['method']}/{row['task']}")
        row["expected_ordered_training_pairs_sha256"] = self.inputs[key]


def _summarize(rows: list[dict], scenarios: tuple) -> dict:
    summary = {}
    for name, *_ in scenarios:
        group = summary[name] = {}
        for method in _METHODS:
            matching = [row for row in rows if row["scenario"] == name and row["method"] == method]
            finite = [row for row in matching if row["loss"] is not None]
            group[method] = {
                "mean_loss": sum(row["loss"] for row in finite) / len(finite) if finite else None,
                "mean_accuracy": sum(row["accuracy"] for row in finite) / len(finite) if finite else None,
                "finite_runs": len(finite), "completed_runs": sum(row["status"] == "ok" for row in matching),
                "runs": len(matching), "steps_clipped": sum(row["steps_clipped"] for row in matching),
                "steps_rejected": sum(row["steps_rejected"] for row in matching),
                "train_seconds": sum(row["train_seconds"] for row in matching),
            }
    return summary


def _run(seeds: tuple[int, ...], quick: bool) -> dict:
    started = time.perf_counter()
    base_steps, long_steps, wide_steps = (3, 8, 4) if quick else (24, 144, 48)
    fit_steps = 5 if quick else 32
    scenarios = (("base", (32, 24), base_steps, 1.0), ("long_high_lr", (32, 24), long_steps, 3.0),
                 ("wide", (64, 48), wide_steps, 1.0))
    fit_tasks = tuple(_make_task("fit", task_id, fit_steps) for task_id in _FIT_IDS)
    dev_tasks = tuple(_make_task("dev", task_id, base_steps) for task_id in _DEV_IDS)
    fit_dev_manifests = [task.manifest() for task in (*fit_tasks, *dev_tasks)]
    frozen_material = fingerprint_tree(fit_dev_manifests)
    fitted, fit = _fit_rule(fit_tasks, fit_steps)
    fitted_sha = fingerprint_tree(asdict(fitted))
    choices, dev = _select_configs(dev_tasks, base_steps, fitted)
    choices_sha = fingerprint_tree({method: asdict(hp) for method, hp in choices.items()})

    # Build formal data only after fit and dev selection have ended.
    test_phase = "smoke" if quick else "formal"
    formal_tasks = tuple(_make_task(test_phase, seed, long_steps) for seed in seeds)
    formal_manifests = [task.manifest() for task in formal_tasks]
    formal_material = fingerprint_tree(formal_manifests)
    manifests = [*fit_dev_manifests, *formal_manifests]
    sample_count = _audit_partitions((*fit_tasks, *dev_tasks, *formal_tasks), manifests)
    rows = []
    for task, manifest in zip(formal_tasks, formal_manifests):
        for scenario, widths, steps, lr_factor in scenarios:
            pairing = _Pairing((task,), widths, steps)
            order_sha = fingerprint_tree(task.order[:steps])
            for method in _METHODS:
                hp = choices[method]
                effective_hp = _Hyperparameters(hp.lr * lr_factor, hp.scale)
                rule = fitted if method == "pepita_fitted" else _VANILLA
                row = _trial(task, widths, steps, method, effective_hp, rule, detailed_audit=True)
                pairing.check(task, row)
                row.update({
                    "seed": task.task_id, "scenario": scenario,
                    "model_shape": [_INPUTS, *widths, _CLASSES], "order_indices_sha256": order_sha,
                    "support_pair_sha256": manifest["support_pair_sha256"],
                    "test_pair_sha256": manifest["heldout_pair_sha256"],
                    "rule_sha256": fingerprint_tree(asdict(rule)) if method.startswith("pepita") else None,
                })
                rows.append(row)

    check_frozen(asdict(fitted), fitted_sha, label="fitted rule")
    check_frozen({method: asdict(hp) for method, hp in choices.items()}, choices_sha, label="dev choices")
    check_frozen([task.manifest() for task in (*fit_tasks, *dev_tasks)], frozen_material, label="fit/dev material")
    check_frozen([task.manifest() for task in formal_tasks], formal_material, label="formal material")
    return {
        "status": "ok" if (all(row["status"] == "ok" for row in rows) and fit["status"] == "ok"
                           and all(search["status"] == "ok" for search in dev["by_method"].values()))
        else "completed_with_failed_trials",
        "mode": "quick" if quick else "formal", "device": "cpu", "torch_threads": torch.get_num_threads(),
        "seeds": list(seeds), "rows": rows, "summary": _summarize(rows, scenarios), "fit": fit, "dev": dev,
        "protocol": {
            "teacher": "argmax(0.78*z0 + 0.78*sin(1.4*z1) + 0.55*z0*z2), z=x@Q in three class-sized blocks",
            "training": "fixed paired initialization, ordered support minibatches, full heldout evaluation",
            "model": "three biased affine layers, tanh hidden activations, four-class cross-entropy",
            "pepita_reference": "https://proceedings.mlr.press/v162/dellaferrera22a.html",
            "pepita_protocol": "e=softmax(logits)-onehot; x_mod=x+B@e per example with the same weights; "
                               "subtract lr times mean outer(h_clean-h_mod,h_prev_clean) for hidden weights, "
                               "mean outer(e,h_last_clean) for output weights; biases use mean post factors. "
                               "Standard-pass presynaptic activations are the section 3.2 variant.",
            "fitted_protocol": "per-example hidden gain g / ((1+k*sum(e^2))*(1+a*mean(h_clean^2))); "
                               "same raw residual, feedback matrix distribution, and output rule",
            "spsa_mom_clip": {
                "direction": "g=clip((loss_plus-loss_minus)/(2*c), -tau, tau)*signs; "
                             "v=beta*v+(1-beta)*g from v=0; pass v to the common update guard",
                "momentum_beta": _SPSA_MOMENTUM, "scalar_clip_threshold": _SPSA_SCALAR_CLIP,
                "threshold_selection": "fixed before dev and formal; dev selects lr and c",
            },
            "kernel_audit": "dispatch ledger and independent counters at the model and update-rule entry points",
            "zero_backprop_guard_scope": "initial heldout evaluation, training, and final heldout evaluation "
                                         "for the four forward-only methods",
            "write_metrics": "per-step counts track actual nonzero weight writes, excluding bias-only changes",
            "update_guard": {"global_l2_clip": _CLIP_STEP_NORM, "absolute_weight_l2_limit": _MAX_WEIGHT_NORM,
                             "nonfinite_or_limit_violation": "stop and retain last committed weights; record status"},
            "scenarios": [{"name": name, "width": list(width), "steps": steps, "dev_lr_factor": factor}
                          for name, width, steps, factor in scenarios],
        },
        "audit": {
            "manifests": manifests, "distinct_sample_inputs": sample_count, "sample_overlap": 0,
            "fit_dev_material_sha256": frozen_material, "formal_material_sha256": formal_material,
            "fitted_rule_sha256": fitted_sha, "selected_dev_parameters_sha256": choices_sha,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "frozen_and_paired_checks_passed": True,
        },
        "budget": {
            "unit": "one main-model minibatch evaluation or one standalone update-rule evaluation",
            "pure_forward_step": {"main_forwards": 2, "rule_evals": 1},
            "reference_step": {"main_forwards": 1, "backprop_calls": 1},
            "eval_per_trial": {"main_forwards": 2, "batch_examples": _HELDOUT},
            "train_batch_examples": _BATCH,
            "formal_forward_only": _budget_totals(row for row in rows if row["method"] != "sgd_backprop"),
            "formal_reference": _budget_totals(row for row in rows if row["method"] == "sgd_backprop"),
            "fit": fit["budget"], "dev": dev["budget"],
        },
        "seconds": time.perf_counter() - started,
    }


def run_pepita(seeds: Iterable[int], device: str = "cpu", *, quick: bool = False) -> dict:
    """Return strict-JSON-compatible per-seed rows and disjoint fit/dev/formal audits."""
    if torch.device(device).type != "cpu":
        return {"status": "unsupported_device", "device": str(device), "rows": [], "summary": {},
                "audit": {}, "budget": {}, "seconds": 0.0}
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain distinct nonnegative Python integers")
    distinct = (*_FIT_IDS, *_DEV_IDS, *seeds)
    if len(set(distinct)) != len(distinct):
        raise ValueError("fit, dev and formal task IDs must be disjoint")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _run(seeds, quick)
    finally:
        torch.set_num_threads(previous_threads)
