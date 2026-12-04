"""Matched-budget UFR edits with independent factors and a known interaction."""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import statistics
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim.optimizer import register_optimizer_step_post_hook


FER = "fer_standard_mlp"
FACTORIZED = "ufr_factorized_mlp"
DISTILLED = "ufr_distilled_mlp"
METHODS = (FER, FACTORIZED, DISTILLED)
REGIMES = ("compatible", "cross_factor")
FACTORS = 4
TASKS = 2
COORDINATES = 3
SLOT_WIDTH = 12
WIDTH = FACTORS * SLOT_WIDTH
INPUTS = FACTORS * COORDINATES + TASKS
EPSILON = 3.0
EDIT_LR = 0.55
EDIT_STEPS = 80
PRETRAIN_LR = 0.025
LABEL_SMOOTHING = 0.10
DISTILLATION_WEIGHT = 2.0
STARTUP_THRESHOLDS = {
    "min_factor_accuracy": 0.95,
    "min_joint_accuracy": 0.88,
    "max_factor_spread": 0.03,
    "max_joint_spread": 0.08,
}


@dataclass(frozen=True)
class ContextPartition:
    ids: tuple[str, ...]
    inputs: Tensor
    original_labels: Tensor
    task_ids: Tensor


@dataclass(frozen=True)
class _Partitions:
    pretrain: ContextPartition
    startup: ContextPartition
    support: ContextPartition
    holdout: ContextPartition
    unchanged: ContextPartition


def _row_keys(partition: ContextPartition) -> tuple[list[bytes], set[tuple[int, ...]]]:
    rows = len(partition.ids)
    if (not rows or partition.inputs.shape != (rows, INPUTS)
            or partition.original_labels.shape != (rows, FACTORS)
            or partition.task_ids.shape != (rows,)):
        raise ValueError("invalid context partition dimensions")
    inputs = partition.inputs.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
    labels = partition.original_labels.detach().cpu().numpy()
    tasks = partition.task_ids.detach().cpu().numpy()
    if (not np.isfinite(inputs).all() or not np.isin(labels, (0, 1)).all()
            or not np.isin(tasks, range(TASKS)).all()):
        raise ValueError("invalid context partition values")
    groups = inputs[:, :FACTORS * COORDINATES].reshape(rows, FACTORS, COORDINATES)
    signal = groups[np.arange(rows), :, tasks.astype(int)]
    if (not np.array_equal(inputs[:, -TASKS:], np.eye(TASKS)[tasks.astype(int)])
            or (signal == 0).any() or not np.array_equal(labels, signal > 0)):
        raise ValueError("factor or task metadata disagrees with input content")
    inputs[inputs == 0.0] = 0.0  # Canonicalize signed zero before comparing bytes.
    return [row.tobytes() for row in inputs], {tuple(map(int, row)) for row in labels}


def _check_disjoint(left: ContextPartition, right: ContextPartition, *, latent: bool) -> dict:
    left_rows, left_cells = _row_keys(left)
    right_rows, right_cells = _row_keys(right)
    left_ids, right_ids = set(left.ids), set(right.ids)
    if len(left_ids) != len(left_rows) or len(right_ids) != len(right_rows):
        raise ValueError("duplicate sample IDs inside a partition")
    if left_ids & right_ids:
        raise ValueError("sample ID overlap between partitions")
    left_content, right_content = set(left_rows), set(right_rows)
    if len(left_content) != len(left_rows) or len(right_content) != len(right_rows):
        raise ValueError("duplicate input content inside a partition")
    if left_content & right_content:
        raise ValueError("input content overlap between partitions")
    overlap = left_cells & right_cells
    if latent and overlap:
        raise ValueError("latent combination overlap between partitions")
    return {"passed": True, "id_overlap": 0, "input_overlap": 0, "latent_overlap": len(overlap)}


def check_context_isolation(support: ContextPartition, holdout: ContextPartition) -> dict:
    """Require disjoint IDs, exact input content, and full factor combinations."""
    return _check_disjoint(support, holdout, latent=True)


def _make_partition(id_namespace: str, rng: np.random.Generator, tasks: tuple[int, ...],
                    contexts: tuple[tuple[int, int], ...], repeats: int,
                    device: torch.device) -> ContextPartition:
    inputs, labels, task_ids = [], [], []
    for task, first, (third, fourth) in itertools.product(tasks, (-1, 1), contexts):
        magnitude = rng.uniform(0.85, 1.15, size=(repeats, FACTORS))
        features = rng.uniform(-0.25, 0.25, size=(repeats, FACTORS, COORDINATES))
        features[:, :, 1 - task] = (
            rng.choice((-1, 1), size=(repeats, FACTORS))
            * rng.uniform(0.85, 1.15, size=(repeats, FACTORS))
        )
        task_codes = np.broadcast_to(np.eye(TASKS)[task], (repeats, TASKS))
        for second in (-1, 1):
            signs = np.array((first, second, third, fourth))
            features[:, :, task] = magnitude * signs
            inputs.append(np.column_stack((features.reshape(repeats, -1), task_codes)))
            labels.append(np.broadcast_to((signs + 1) // 2, (repeats, FACTORS)))
            task_ids.extend([task] * repeats)
    return ContextPartition(
        ids=tuple(f"{id_namespace}:{i}" for i in range(len(task_ids))),
        inputs=torch.as_tensor(np.concatenate(inputs), dtype=torch.float32, device=device),
        original_labels=torch.as_tensor(np.concatenate(labels), dtype=torch.float32, device=device),
        task_ids=torch.as_tensor(task_ids, dtype=torch.int64, device=device),
    )


def _make_partitions(seed: int, quick: bool, device: torch.device) -> _Partitions:
    rng = np.random.default_rng(seed)
    contexts = tuple(itertools.product((-1, 1), repeat=2))
    namespace = f"seed:{seed}"
    return _Partitions(
        pretrain=_make_partition(f"{namespace}:pretrain", rng, (0, 1), contexts[:-1], 20 if quick else 32, device),
        startup=_make_partition(f"{namespace}:startup", rng, (0, 1), contexts, 8 if quick else 20, device),
        support=_make_partition(f"{namespace}:support", rng, (0,), ((-1, -1),), 8 if quick else 20, device),
        holdout=_make_partition(f"{namespace}:holdout", rng, (0,), ((1, 1),), 16 if quick else 48, device),
        unchanged=_make_partition(f"{namespace}:unchanged", rng, (1,), contexts, 8 if quick else 24, device),
    )


class _MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(INPUTS, WIDTH)
        self.output = nn.Linear(WIDTH, FACTORS)

    def hidden(self, inputs: Tensor) -> Tensor:
        return F.silu(self.input(inputs))

    def forward(self, inputs: Tensor) -> Tensor:
        return self.output(self.hidden(inputs))


def _slot_masks(model: _MLP) -> dict[str, Tensor]:
    masks = {name: torch.ones_like(param) for name, param in model.named_parameters()}
    masks["input.weight"][:, :-TASKS] = 0
    masks["output.weight"].zero_()
    for factor in range(FACTORS):
        rows = slice(factor * SLOT_WIDTH, (factor + 1) * SLOT_WIDTH)
        columns = slice(factor * COORDINATES, (factor + 1) * COORDINATES)
        masks["input.weight"][rows, columns] = 1
        masks["output.weight"][factor, rows] = 1
    return masks


@torch.no_grad()
def _apply_masks(model: _MLP, masks: Mapping[str, Tensor], *, gradients: bool) -> None:
    for name, parameter in model.named_parameters():
        (parameter.grad if gradients else parameter).mul_(masks[name])


def _train(model: _MLP, partition: ContextPartition, steps: int, *,
           masks: Mapping[str, Tensor] | None = None, teacher: _MLP | None = None) -> dict:
    optimizer = torch.optim.Adam(model.parameters(), lr=PRETRAIN_LR, foreach=False)
    started = time.perf_counter()
    targets = partition.original_labels * (1.0 - LABEL_SMOOTHING) + LABEL_SMOOTHING / 2.0
    if masks is not None:
        _apply_masks(model, masks, gradients=False)
    teacher_forward_started = time.perf_counter()
    with torch.no_grad():
        teacher_features = None if teacher is None else teacher.hidden(partition.inputs)
    teacher_forward_seconds = 0.0 if teacher is None else time.perf_counter() - teacher_forward_started
    metrics = {}
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        hidden = model.hidden(partition.inputs)
        supervised = F.binary_cross_entropy_with_logits(model.output(hidden), targets)
        distillation = hidden.new_zeros(()) if teacher_features is None else F.mse_loss(hidden, teacher_features)
        loss = supervised + DISTILLATION_WEIGHT * distillation
        if step in (0, steps - 1):
            metrics["first_step" if step == 0 else "last_step"] = {
                "supervised_loss": supervised.item(), "representation_mse": distillation.item(),
                "objective": loss.item(),
            }
        loss.backward()
        if masks is not None:
            _apply_masks(model, masks, gradients=True)
        optimizer.step()
    count = sum(parameter.numel() for parameter in model.parameters())
    effective = count if masks is None else sum(int(mask.sum().item()) for mask in masks.values())
    return {
        "steps": steps, "training_examples_per_step": len(partition.ids), "parameters": count,
        "pretrain_writable_parameters": effective, "inference_parameters": count,
        "seconds": time.perf_counter() - started, "teacher_forward_seconds": teacher_forward_seconds, **metrics,
    }


def _accuracy(correct: Tensor) -> dict:
    return {
        "per_factor_accuracy": correct.float().mean(0).tolist(),
        "joint_accuracy": correct.all(1).float().mean().item(),
    }


@torch.no_grad()
def _startup_metrics(model: _MLP, startup: ContextPartition, holdout: ContextPartition) -> dict:
    correct = (model(startup.inputs) >= 0) == startup.original_labels
    return {
        **_accuracy(correct),
        "by_task": {str(task): _accuracy(correct[startup.task_ids == task]) for task in range(TASKS)},
        "edit_holdout_original": _accuracy((model(holdout.inputs) >= 0) == holdout.original_labels),
    }


def check_startup_gate(initial_metrics: Mapping[str, dict]) -> dict:
    """Require high matched accuracy across the full startup domain and its slices."""
    if set(initial_metrics) != set(METHODS):
        raise ValueError("startup must include all three primary methods")
    slices = {
        "full_domain": [initial_metrics[method] for method in METHODS],
        "edit_holdout_original": [initial_metrics[method]["edit_holdout_original"] for method in METHODS],
    }
    for task in range(TASKS):
        slices[f"task_{task}"] = [initial_metrics[method]["by_task"][str(task)] for method in METHODS]
    observed = {}
    for name, rows in slices.items():
        factors = np.array([row["per_factor_accuracy"] for row in rows], dtype=float)
        joint = np.array([row["joint_accuracy"] for row in rows], dtype=float)
        if (factors.shape != (len(METHODS), FACTORS) or joint.shape != (len(METHODS),)
                or not np.all((factors >= 0) & (factors <= 1))
                or not np.all((joint >= 0) & (joint <= 1))):
            raise ValueError(f"invalid startup metrics in {name}")
        stats = {
            "min_factor_accuracy": float(factors.min()), "min_joint_accuracy": float(joint.min()),
            "max_factor_spread": float(np.ptp(factors, axis=0).max()), "max_joint_spread": float(np.ptp(joint)),
        }
        for measure, threshold in STARTUP_THRESHOLDS.items():
            violation = stats[measure] < threshold if measure.startswith("min") else stats[measure] > threshold
            if violation:
                raise ValueError(f"startup gate: {name} {measure}={stats[measure]:.4f}, threshold={threshold:.4f}")
        if np.any(joint > factors.min(axis=1) + 1e-6) or np.any(joint < factors.sum(axis=1) - FACTORS + 1 - 1e-6):
            raise ValueError(f"startup gate: impossible joint accuracy in {name}")
        observed[name] = stats
    return {"passed": True, "thresholds": dict(STARTUP_THRESHOLDS), "observed": observed}


def _deltas(before: Mapping[str, Tensor], after: Mapping[str, Tensor]) -> dict[str, Tensor]:
    if not before or before.keys() != after.keys():
        raise ValueError("parameter keys differ or are empty")
    differences = {}
    for name, reference in before.items():
        current = after[name]
        if reference.shape != current.shape or reference.device != current.device or reference.dtype != current.dtype:
            raise ValueError(f"parameter metadata differs for {name}")
        differences[name] = current.detach().double() - reference.detach().double()
    return differences


def check_edit_step_gate(actual_steps: int, expected_steps: int) -> dict:
    """Require the observed optimizer step count to match the shared budget."""
    if actual_steps != expected_steps:
        raise ValueError(f"actual optimizer steps {actual_steps} differ from expected {expected_steps}")
    return {"passed": True, "actual_optimizer_steps": actual_steps, "expected_optimizer_steps": expected_steps}


def check_norm_gate(before: Mapping[str, Tensor], after: Mapping[str, Tensor], epsilon: float) -> dict:
    """Measure the true parameter-vector L2 displacement and require budget equality."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    tensor_norms = {name: delta.norm().item() for name, delta in _deltas(before, after).items()}
    measured = math.sqrt(sum(norm * norm for norm in tensor_norms.values()))
    tolerance = 1e-6 * max(1.0, epsilon)
    if not math.isfinite(measured) or abs(measured - epsilon) > tolerance:
        raise ValueError(f"actual L2 perturbation {measured:.9g} differs from epsilon {epsilon:.9g}")
    return {
        "passed": True, "actual_l2": measured, "epsilon": epsilon, "tolerance": tolerance,
        "parameter_tensor_l2": tensor_norms,
    }


@torch.no_grad()
def _place_at_radius(before: Mapping[str, Tensor], parameters: Mapping[str, Tensor],
                     epsilon: float, *, exact: bool) -> tuple[float, float]:
    deltas = _deltas(before, parameters)
    radius = math.sqrt(sum(delta.square().sum().item() for delta in deltas.values()))
    if not math.isfinite(radius) or (exact and radius == 0.0):
        raise ValueError("edit produced a nonfinite or zero displacement")
    if exact or radius > epsilon:
        scale = epsilon / radius
        for name, parameter in parameters.items():
            parameter.copy_(before[name].double() + scale * deltas[name])
        measured = math.sqrt(sum(delta.square().sum().item() for delta in _deltas(before, parameters).values()))
        return measured, radius
    return radius, radius


def _edit_targets(partition: ContextPartition, regime: str) -> Tensor:
    original = partition.original_labels
    targets = original.clone()
    if regime == "compatible":
        targets[:, 0] = 1.0 - original[:, 0]
    else:
        targets[:, 0] = (original[:, 0] == original[:, 1]).to(original.dtype)
    return targets


def _fit_edit(base: _MLP, support: ContextPartition, targets: Tensor, steps: int, *,
              masks: Mapping[str, Tensor] | None = None) -> tuple[_MLP, dict]:
    model = copy.deepcopy(base)
    parameters = dict(model.named_parameters())
    before = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=EDIT_LR, foreach=False)
    targets = targets * (1.0 - LABEL_SMOOTHING) + LABEL_SMOOTHING / 2.0
    max_step_l2, projected_steps = 0.0, 0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(support.inputs), targets)
        loss.backward()
        if masks is not None:
            _apply_masks(model, masks, gradients=True)
        optimizer.step()
        current, unprojected = _place_at_radius(before, parameters, EPSILON, exact=False)
        max_step_l2 = max(max_step_l2, current)
        projected_steps += int(unprojected > EPSILON)
    final_l2, pre_normalization = _place_at_radius(before, parameters, EPSILON, exact=True)
    audit = check_norm_gate(before, parameters, EPSILON)
    if max_step_l2 > EPSILON + audit["tolerance"]:
        raise ValueError("optimizer exceeded the projected L2 radius")
    if masks is not None and any(
        torch.any((param.detach() != before[name]) & (masks[name] == 0)).item()
        for name, param in parameters.items()
    ):
        raise ValueError("slot ablation changed a frozen parameter")
    editable = sum(param.numel() for param in parameters.values())
    if masks is not None:
        editable = sum(int(mask.sum().item()) for mask in masks.values())
    audit.update({
        "max_projected_step_l2": max(max_step_l2, final_l2), "projected_steps": projected_steps,
        "l2_before_final_normalization": pre_normalization,
        "final_normalization_scale": EPSILON / pre_normalization,
        "writable_parameters": editable,
    })
    return model, audit


def _paired_holdout(partition: ContextPartition) -> tuple[Tensor, Tensor]:
    labels = partition.original_labels
    negative = torch.where(labels[:, 1] == 0)[0]
    positive = torch.where(labels[:, 1] == 1)[0]
    if not len(negative) or len(negative) != len(positive):
        raise ValueError("holdout must have balanced F2 pairs")
    columns = torch.ones(INPUTS, dtype=torch.bool, device=labels.device)
    if not torch.all(partition.task_ids == 0).item():
        raise ValueError("edit holdout must use task 0")
    columns[COORDINATES] = False
    if (not torch.equal(partition.inputs[negative][:, columns], partition.inputs[positive][:, columns])
            or not torch.equal(partition.inputs[negative, COORDINATES], -partition.inputs[positive, COORDINATES])
            or not torch.equal(labels[negative][:, (0, 2, 3)], labels[positive][:, (0, 2, 3)])):
        raise ValueError("holdout F2 pairs must differ only in the F2 signal and label")
    return negative, positive


def _interaction_evidence(support: ContextPartition, targets: Tensor) -> dict:
    original = support.original_labels
    cells = []
    for f1, f2 in itertools.product((-1, 1), repeat=2):
        mask = (original[:, 0] == (f1 + 1) / 2) & (original[:, 1] == (f2 + 1) / 2)
        values = targets[mask, 0].unique()
        if values.numel() != 1:
            raise ValueError("support must contain a deterministic target for all four F1 × F2 cells")
        cells.append({"f1": f1, "f2": f2, "target_f1": int(values.item()) * 2 - 1, "n": int(mask.sum())})
    design = np.array([[1, row["f1"], row["f2"], row["f1"] * row["f2"]] for row in cells], dtype=float)
    rank = int(np.linalg.matrix_rank(design))
    interaction = float(np.linalg.solve(design, [row["target_f1"] for row in cells])[3])
    if rank != 4:
        raise ValueError("support does not identify the saturated binary interaction")
    return {"support_cells": cells, "design_rank": rank, "signed_product_coefficient": interaction}


def _forgetting(before_correct: Tensor, after_correct: Tensor) -> list[float]:
    numerators = (before_correct & ~after_correct).sum(0)
    denominators = before_correct.sum(0)
    if torch.any(denominators == 0).item():
        raise ValueError("forgetting rate undefined without an initially correct sample")
    return (numerators / denominators).tolist()


@torch.no_grad()
def _evaluate(base: _MLP, model: _MLP, holdout: ContextPartition, unchanged: ContextPartition,
              holdout_targets: Tensor, pairs: tuple[Tensor, Tensor],
              support: ContextPartition, support_targets: Tensor) -> dict:
    holdout_logits = model(holdout.inputs)
    outputs = holdout_logits >= 0
    original_correct = outputs == holdout.original_labels
    original_before = (base(holdout.inputs) >= 0) == holdout.original_labels
    target_correct = outputs == holdout_targets
    changed = holdout_targets[:, 0] != holdout.original_labels[:, 0]
    if not torch.any(changed).item():
        raise ValueError("edit holdout does not contain any genuinely changed F1 targets")
    unchanged_before = (base(unchanged.inputs) >= 0) == unchanged.original_labels
    unchanged_after = (model(unchanged.inputs) >= 0) == unchanged.original_labels
    paired_logits = holdout_logits[pairs[1], 0] - holdout_logits[pairs[0], 0]
    return {
        "factor1_target_accuracy": target_correct[:, 0].float().mean().item(),
        "factor1_changed_accuracy": target_correct[changed, 0].float().mean().item(),
        "factor1_changed_count": int(changed.sum()),
        "factor1_preserved_accuracy": (
            target_correct[~changed, 0].float().mean().item() if (~changed).any().item() else None
        ),
        "target_joint_accuracy": target_correct.all(1).float().mean().item(),
        "non_target": _accuracy(original_correct[:, 1:]),
        "non_target_forgetting": _forgetting(original_before[:, 1:], original_correct[:, 1:]),
        "unchanged_task": _accuracy(unchanged_after),
        "unchanged_task_forgetting": _forgetting(unchanged_before, unchanged_after),
        "support": _accuracy((model(support.inputs) >= 0) == support_targets),
        "f2_pair_count": len(paired_logits),
        "f2_pair_mean_abs_f1_logit_delta": paired_logits.abs().mean().item(),
        "f2_pair_max_abs_f1_logit_delta": paired_logits.abs().max().item(),
    }


def _partition_record(partition: ContextPartition, id_namespace: str) -> dict:
    rows, combinations = _row_keys(partition)
    digest = hashlib.sha256()
    id_prefix = f"{id_namespace}:"
    for sample_id, row in zip(partition.ids, rows, strict=True):
        if not sample_id.startswith(id_prefix):
            raise ValueError(f"sample ID lacks its partition seed namespace {id_namespace}")
        digest.update(sample_id.encode())
        digest.update(b"\x00")
        digest.update(row)
    return {
        "examples": len(rows),
        "id_namespace": id_namespace,
        "tasks": sorted(set(partition.task_ids.tolist())),
        "latent_combinations": [[bit * 2 - 1 for bit in cell] for cell in sorted(combinations)],
        "ids_and_content_sha256": digest.hexdigest(),
        "original_targets_sha256": hashlib.sha256(
            partition.original_labels.detach().cpu().to(torch.uint8).numpy().tobytes()
        ).hexdigest(),
    }


def _partition_audits(parts: _Partitions, seed: int) -> tuple[dict, dict]:
    partitions = vars(parts)
    conditions = {"support_vs_holdout": check_context_isolation(parts.support, parts.holdout)}
    for left, right in itertools.combinations(partitions, 2):
        key = f"{left}_vs_{right}"
        if key not in conditions:
            conditions[key] = _check_disjoint(partitions[left], partitions[right], latent=key == "pretrain_vs_holdout")
    return {
        name: _partition_record(partition, f"seed:{seed}:{name}") for name, partition in partitions.items()
    }, conditions


def _state_hash(model: _MLP) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _expected_rejection(action, expected: str) -> bool:
    try:
        action()
    except ValueError as error:
        if expected not in str(error):
            raise ValueError(f"wrong rejection, expected {expected!r}") from error
        return True
    raise ValueError(f"tampering passed instead of being rejected for {expected}")


def _negative_audits(parts: _Partitions, startup: dict, base: _MLP) -> dict:
    support, holdout = parts.support, parts.holdout
    id_tamper = replace(holdout, ids=(support.ids[0], *holdout.ids[1:]))
    inputs, labels = holdout.inputs.clone(), holdout.original_labels.clone()
    inputs[0], labels[0] = support.inputs[0], support.original_labels[0]
    content_tamper = replace(holdout, inputs=inputs, original_labels=labels)
    independent_inputs = inputs.clone()
    independent_inputs[0, 2] += 0.3
    latent_tamper = replace(content_tamper, inputs=independent_inputs)
    metadata_tamper = replace(holdout, original_labels=labels)

    low_startup = copy.deepcopy(startup)
    low_startup[FACTORIZED]["per_factor_accuracy"][-1] = 0.50
    unmatched_startup = copy.deepcopy(startup)
    unmatched_startup[DISTILLED]["joint_accuracy"] = 1.0
    unmatched_startup[FER]["joint_accuracy"] = STARTUP_THRESHOLDS["min_joint_accuracy"]
    impossible_startup = copy.deepcopy(startup)
    for method in METHODS:
        impossible_startup[method]["per_factor_accuracy"] = [1.0] * FACTORS
        impossible_startup[method]["joint_accuracy"] = 1.0
    impossible_startup[DISTILLED]["per_factor_accuracy"] = [0.99] * FACTORS

    original = {name: param.detach().clone() for name, param in base.named_parameters()}
    excessive = {name: value.clone() for name, value in original.items()}
    excessive["output.bias"][-1] += EPSILON * 1.1
    nonfinite = {name: value.clone() for name, value in original.items()}
    nonfinite["input.bias"][0] = math.nan
    return {
        "holdout_sample_id_tamper_rejected": _expected_rejection(
            lambda: check_context_isolation(support, id_tamper), "sample ID overlap"
        ),
        "holdout_input_content_tamper_rejected": _expected_rejection(
            lambda: check_context_isolation(support, content_tamper), "input content overlap"
        ),
        "holdout_latent_tamper_rejected": _expected_rejection(
            lambda: check_context_isolation(support, latent_tamper), "latent combination overlap"
        ),
        "holdout_label_metadata_tamper_rejected": _expected_rejection(
            lambda: check_context_isolation(support, metadata_tamper), "metadata disagrees"
        ),
        "low_startup_accuracy_rejected": _expected_rejection(lambda: check_startup_gate(low_startup), "min_factor"),
        "mismatched_startup_rejected": _expected_rejection(lambda: check_startup_gate(unmatched_startup), "max_joint"),
        "impossible_startup_metrics_rejected": _expected_rejection(
            lambda: check_startup_gate(impossible_startup), "impossible joint accuracy"
        ),
        "excess_parameter_perturbation_rejected": _expected_rejection(
            lambda: check_norm_gate(original, excessive, EPSILON), "actual L2 perturbation"
        ),
        "insufficient_parameter_perturbation_rejected": _expected_rejection(
            lambda: check_norm_gate(original, original, EPSILON), "actual L2 perturbation"
        ),
        "nonfinite_parameter_perturbation_rejected": _expected_rejection(
            lambda: check_norm_gate(original, nonfinite, EPSILON), "actual L2 perturbation"
        ),
    }


def _regime_run(parts: _Partitions, bases: dict[str, _MLP], masks: dict[str, Tensor],
                pairs: tuple[Tensor, Tensor], regime: str) -> dict:
    support_targets = _edit_targets(parts.support, regime)
    holdout_targets = _edit_targets(parts.holdout, regime)
    for partition, targets in ((parts.support, support_targets), (parts.holdout, holdout_targets)):
        if not torch.equal(partition.original_labels[:, 1:], targets[:, 1:]):
            raise ValueError("edit changed the ground truth of a non-target factor")
    evidence = _interaction_evidence(parts.support, support_targets)
    if evidence["signed_product_coefficient"] != float(regime == "cross_factor"):
        raise ValueError("support interaction does not match the requested regime")

    def fit_and_evaluate(method: str, edit_masks: Mapping[str, Tensor] | None = None) -> dict:
        base = bases[method]
        step_counts: Counter[frozenset[int]] = Counter()

        def count_step(optimizer, _args, _kwargs) -> None:
            parameters = frozenset(id(param) for group in optimizer.param_groups for param in group["params"])
            step_counts[parameters] += 1

        # Observe completed optimizer calls independently of the edit loop and its report.
        with register_optimizer_step_post_hook(count_step):
            edited, norm = _fit_edit(base, parts.support, support_targets, EDIT_STEPS, masks=edit_masks)
        edited_parameters = {id(param) for param in edited.parameters()}
        observed_steps = sum(count for parameters, count in step_counts.items() if parameters & edited_parameters)
        step_gate = check_edit_step_gate(observed_steps, EDIT_STEPS)
        metrics = _evaluate(base, edited, parts.holdout, parts.unchanged, holdout_targets,
                            pairs, parts.support, support_targets)
        return {"metrics": metrics, "norm": norm, "step_gate": step_gate, "edited_checkpoint_sha256": _state_hash(edited)}

    methods = {method: fit_and_evaluate(method) for method in METHODS}
    if len({run["norm"]["writable_parameters"] for run in methods.values()}) != 1:
        raise ValueError("primary methods have different writable parameter counts")
    ablation = fit_and_evaluate(FACTORIZED, masks)
    if ablation["metrics"]["f2_pair_max_abs_f1_logit_delta"] != 0.0:
        raise ValueError("slot-preserved F1 output depends on F2")
    if regime == "cross_factor":
        if not torch.all(holdout_targets[pairs[0], 0] != holdout_targets[pairs[1], 0]).item():
            raise ValueError("cross-factor targets disagree with the paired slot ceiling")
        if ablation["metrics"]["factor1_target_accuracy"] != 0.5:
            raise ValueError("observed slot-preserved F1 accuracy disagrees with its 50% ceiling")
        ablation["factor1_target_accuracy_ceiling"] = 0.5
        support_agreement = (parts.support.original_labels[:, 2] == 0).float().mean().item()
        holdout_agreement = (parts.holdout.original_labels[:, 2] == 0).float().mean().item()
        evidence["cross_context_ambiguity"] = {
            "true_signed_rule": "F1*F2", "alternative_signed_rule": "-F1*F2*F3",
            "rules_agree_on_support_fraction": support_agreement,
            "rules_agree_on_holdout_fraction": holdout_agreement,
        }
    return {
        "methods": methods, "slot_preserved_ablation": ablation, "support_evidence": evidence,
        "support_changed_labels": int((support_targets[:, 0] != parts.support.original_labels[:, 0]).sum()),
    }


def _seed_run(seed: int, device: torch.device, quick: bool) -> dict:
    started = time.perf_counter()
    parts = _make_partitions(seed, quick, device)
    partitions, context_gates = _partition_audits(parts, seed)
    pairs = _paired_holdout(parts.holdout)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        initial_model = _MLP().to(device)
    bases = {method: copy.deepcopy(initial_model) for method in METHODS}
    masks = _slot_masks(bases[FACTORIZED])
    steps = 115 if quick else 170
    training = {
        FER: _train(bases[FER], parts.pretrain, steps),
        FACTORIZED: _train(bases[FACTORIZED], parts.pretrain, steps, masks=masks),
        DISTILLED: _train(bases[DISTILLED], parts.pretrain, steps, teacher=bases[FACTORIZED]),
    }
    factorized_weights = dict(bases[FACTORIZED].named_parameters())
    if any(torch.count_nonzero(factorized_weights[name].detach()[mask == 0]).item() for name, mask in masks.items()):
        raise ValueError("factorized pretraining activated a cross-slot parameter")
    training[DISTILLED]["teacher_accounting"] = {
        "teacher_method": FACTORIZED,
        "reused_teacher": True,
        "teacher_training_seconds": training[FACTORIZED]["seconds"],
        "teacher_pretrain_writable_parameters": training[FACTORIZED]["pretrain_writable_parameters"],
        "teacher_training_steps": steps,
        "teacher_feature_examples": len(parts.pretrain.ids),
        "standalone_training_seconds": training[FACTORIZED]["seconds"] + training[DISTILLED]["seconds"],
        "relative_to_fer_training_time": (
            (training[FACTORIZED]["seconds"] + training[DISTILLED]["seconds"]) / training[FER]["seconds"]
        ),
    }
    startup = {method: _startup_metrics(base, parts.startup, parts.holdout) for method, base in bases.items()}
    startup_gate = check_startup_gate(startup)
    base_hashes = {method: _state_hash(model) for method, model in bases.items()}
    regimes = {regime: _regime_run(parts, bases, masks, pairs, regime) for regime in REGIMES}
    if base_hashes != {method: _state_hash(model) for method, model in bases.items()}:
        raise ValueError("an edit mutated its shared startup checkpoint")
    return {
        "seed": seed, "seconds": time.perf_counter() - started,
        "partitions": partitions, "startup": startup, "pretraining": training,
        "base_checkpoint_sha256": base_hashes, "regimes": regimes,
        "gates": {
            "startup": startup_gate, "partitions": context_gates, "edit_checkpoint_unchanged": True,
            "paired_slot_ceiling": True, "matched_writable_parameters": True, "factorized_pretrain_mask": True,
            "negative": _negative_audits(parts, startup, bases[FER]),
        },
    }


def _aggregate_arm(arms: list[dict]) -> dict:
    rows = [arm["metrics"] for arm in arms]
    mean = statistics.fmean
    return {
        "factor1_target_accuracy": mean(row["factor1_target_accuracy"] for row in rows),
        "factor1_changed_accuracy": mean(row["factor1_changed_accuracy"] for row in rows),
        "factor1_preserved_accuracy": (
            None if rows[0]["factor1_preserved_accuracy"] is None else mean(row["factor1_preserved_accuracy"] for row in rows)
        ),
        "factor1_target_accuracy_by_seed": [row["factor1_target_accuracy"] for row in rows],
        "target_joint_accuracy": mean(row["target_joint_accuracy"] for row in rows),
        "non_target_factor_accuracy": [mean(row["non_target"]["per_factor_accuracy"][i] for row in rows)
                                      for i in range(FACTORS - 1)],
        "non_target_factor_forgetting": [mean(row["non_target_forgetting"][i] for row in rows)
                                        for i in range(FACTORS - 1)],
        "non_target_joint_accuracy": mean(row["non_target"]["joint_accuracy"] for row in rows),
        "unchanged_task_joint_accuracy": mean(row["unchanged_task"]["joint_accuracy"] for row in rows),
        "unchanged_task_factor_forgetting": [mean(row["unchanged_task_forgetting"][i] for row in rows)
                                            for i in range(FACTORS)],
        "f2_pair_mean_abs_f1_logit_delta": mean(row["f2_pair_mean_abs_f1_logit_delta"] for row in rows),
        "actual_l2_by_seed": [arm["norm"]["actual_l2"] for arm in arms],
        "writable_parameters": arms[0]["norm"]["writable_parameters"],
    }


def _summarize(rows: list[dict]) -> dict:
    mean = statistics.fmean
    summary = {}
    for regime in REGIMES:
        summary[regime] = {
            method: _aggregate_arm([row["regimes"][regime]["methods"][method] for row in rows]) for method in METHODS
        }
        summary[regime]["slot_preserved_ablation"] = _aggregate_arm(
            [row["regimes"][regime]["slot_preserved_ablation"] for row in rows]
        )
    summary["startup"] = {
        method: {
            "joint_accuracy": mean(row["startup"][method]["joint_accuracy"] for row in rows),
            "per_factor_accuracy": [mean(row["startup"][method]["per_factor_accuracy"][i] for row in rows)
                                   for i in range(FACTORS)],
        }
        for method in METHODS
    }
    return summary


def run_multifactor_ufr(seeds: Iterable[int], device: str = "cpu", *, quick: bool = False) -> dict:
    """Train, edit, and audit all methods on every requested seed, returning JSON-compatible data."""
    seeds = tuple(seeds)
    if (not seeds or any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
                         for seed in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be distinct nonnegative integers")
    device = torch.device(device)
    if device.type != "cpu":
        raise ValueError("this benchmark is configured for CPU")
    started = time.perf_counter()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rows = [_seed_run(int(seed), device, quick) for seed in seeds]
    finally:
        torch.set_num_threads(previous_threads)
    positive = {
        "full_domain_and_holdout_startup": all(row["gates"]["startup"]["passed"] for row in rows),
        "support_and_pretrain_vs_holdout_isolation": all(
            row["gates"]["partitions"][name]["latent_overlap"] == 0
            for name in ("support_vs_holdout", "pretrain_vs_holdout") for row in rows
        ),
        "partition_id_and_content_isolation": all(
            gate["passed"] for row in rows for gate in row["gates"]["partitions"].values()
        ),
        "matched_writable_parameters": all(row["gates"]["matched_writable_parameters"] for row in rows),
        "edit_checkpoint_unchanged": all(row["gates"]["edit_checkpoint_unchanged"] for row in rows),
        "paired_slot_ceiling": all(row["gates"]["paired_slot_ceiling"] for row in rows),
        "factorized_pretrain_mask": all(row["gates"]["factorized_pretrain_mask"] for row in rows),
        "actual_edit_steps": all(
            arm["step_gate"]["passed"] for row in rows for regime in row["regimes"].values()
            for arm in (*regime["methods"].values(), regime["slot_preserved_ablation"])
        ),
        "actual_parameter_norm": all(
            arm["norm"]["passed"] for row in rows for regime in row["regimes"].values()
            for arm in (*regime["methods"].values(), regime["slot_preserved_ablation"])
        ),
    }
    negative = {key: all(row["gates"]["negative"][key] for row in rows) for key in rows[0]["gates"]["negative"]}
    return {
        "config": {
            "quick": quick, "device": str(device), "cpu_threads": 1, "latent_factors": FACTORS, "tasks": TASKS,
            "inference_architecture": [INPUTS, WIDTH, FACTORS], "slot_width": SLOT_WIDTH,
            "pretraining_optimizer": "Adam", "pretraining_lr": PRETRAIN_LR,
            "pretraining_steps": 115 if quick else 170,
            "pretraining_targets": "original factor labels on pretrain partition only",
            "pretraining_time_scope": "training loop and feature caching after shared optimizer construction",
            "representation_distillation_weight": DISTILLATION_WEIGHT, "label_smoothing": LABEL_SMOOTHING,
            "edit_optimizer": "SGD with per-step L2-ball projection and final radial normalization",
            "edit_lr": EDIT_LR, "edit_steps": EDIT_STEPS, "edit_epsilon": EPSILON,
            "signed_edit_rules": {"compatible": "-F1", "cross_factor": "F1*F2"},
            "edited_task": 0, "unchanged_task": 1,
            "pretrain_f3_f4_contexts": [[-1, -1], [-1, 1], [1, -1]],
            "support_f3_f4_context": [-1, -1], "holdout_f3_f4_context": [1, 1],
            "startup_thresholds": dict(STARTUP_THRESHOLDS),
            "forgetting_definition": "fraction of originally correct examples that become incorrect, per factor",
        },
        "seeds": rows, "summary": _summarize(rows),
        "gates": {"passed": all(positive.values()) and all(negative.values()),
                  "positive": positive, "negative": negative},
        "seconds": time.perf_counter() - started,
    }
