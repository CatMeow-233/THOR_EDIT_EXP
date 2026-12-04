"""Compare scalar positive-only and informed edits after matched FER/UFR pretraining."""

from __future__ import annotations

import hashlib
import math
import platform
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from operator import index

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters


METHODS = ("fer_standard_relu", "ufr_factored_arch", "ufr_reg_or_distilled")
WIDTH = 8
REGULARIZATION_WEIGHT = 0.25
INITIAL_MSE_MAX = 1e-5
INITIAL_MSE_SPREAD_MAX = 5e-6
EDIT_RADIUS = 0.45
EDIT_LR = 0.12
NORM_TOLERANCE = 1e-12


@dataclass(frozen=True)
class _Protocol:
    training_points_per_side: int
    support_points: int
    initial_points_per_side: int
    scoring_points_per_side: int
    training_steps_per_phase: int
    edit_steps: int
    sealed_spawn_index: int


_FORMAL = _Protocol(192, 64, 2048, 2048, 450, 120, sealed_spawn_index=0)
_QUICK = _Protocol(192, 32, 256, 256, 400, 80, sealed_spawn_index=1)
_PRETRAIN_LRS = (0.02, 0.005, 0.001)
_PARTITIONS = (
    "pretrain", "edit_support", "sealed_initial", "sealed_edit", "initialization", "informed_support", "sealed_informed",
)
_PAIRED_PARTITIONS = frozenset({"pretrain", "informed_support", "sealed_informed"})


class _ScalarMLP(nn.Module):
    def __init__(self, initial: tuple[torch.Tensor, ...], *, factored: bool) -> None:
        super().__init__()
        self.hidden_weight = nn.Parameter(initial[0].clone())
        self.hidden_bias = nn.Parameter(initial[1].clone())
        self.output_weight = nn.Parameter(initial[2].clone())
        self.output_bias = nn.Parameter(initial[3].clone())
        self.factored = factored

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.factored:
            x = x.abs()
        hidden = F.relu(F.linear(x, self.hidden_weight, self.hidden_bias))
        return F.linear(hidden, self.output_weight, self.output_bias)


def check_positive_support(x: object) -> bool:
    """Accept finite, nonempty real support with every sample strictly above zero."""
    try:
        values = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("scalar edit support must contain real numbers") from exc
    if values.numel() == 0 or values.is_complex() or values.dtype == torch.bool:
        raise ValueError("scalar edit support must contain real numbers")
    values = values.to(torch.float64)
    if not bool((torch.isfinite(values) & (values > 0)).all()):
        raise ValueError("scalar edit support requires finite x > 0 for every point")
    return True


def check_initial_mse_alignment(initial_mse: Mapping[str, float]) -> bool:
    """Require absolute sealed accuracy and a small absolute spread across methods."""
    if set(initial_mse) != set(METHODS):
        raise ValueError("sealed initial MSE must cover exactly the three scalar methods")
    try:
        values = [float(initial_mse[name]) for name in METHODS]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("sealed initial MSE values must be real numbers") from exc
    if any(not math.isfinite(value) or not 0.0 <= value <= INITIAL_MSE_MAX for value in values):
        raise ValueError(f"sealed initial MSE exceeds the absolute accuracy gate: {dict(initial_mse)}")
    if max(values) - min(values) > INITIAL_MSE_SPREAD_MAX:
        raise ValueError(f"sealed initial MSE exceeds the alignment spread gate: {dict(initial_mse)}")
    return True


def _sha256(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        values = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f8")
        digest.update(np.asarray((values.ndim, *values.shape), dtype="<u8").tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _domain(
    rng: np.random.Generator, points_per_side: int, device: torch.device
) -> torch.Tensor:
    epsilon = np.finfo(np.float64).eps
    magnitude = rng.uniform(epsilon, 1.0, (2, points_per_side, 1))
    return torch.as_tensor(np.concatenate((magnitude[0], -magnitude[1])), device=device)


def _paired_domain(rng: np.random.Generator, points_per_side: int, device: torch.device) -> torch.Tensor:
    positive = rng.uniform(np.finfo(np.float64).eps, 1.0, (points_per_side, 1))
    return torch.as_tensor(np.concatenate((positive, -positive)), device=device)


def _check_pairs(x: torch.Tensor) -> int:
    half = x.shape[0] // 2
    if half == 0 or x.shape[0] != 2 * half or not torch.equal(x[:half], -x[half:]):
        raise ValueError("paired scalar inputs require exact positive/negative magnitude pairs")
    check_positive_support(x[:half])
    return half


def _partition_data(
    seed: int, protocol: _Protocol, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[str, ...]], dict[str, list[int]], int]:
    children = np.random.SeedSequence(seed).spawn(len(_PARTITIONS))
    partitions = dict(zip(_PARTITIONS, children))
    # The matched-training protocol reserves fresh scoring streams for each mode.
    for name in ("sealed_initial", "sealed_edit", "sealed_informed"):
        partitions[name] = partitions[name].spawn(4)[2 + protocol.sealed_spawn_index]
    inputs = {
        "pretrain": _paired_domain(
            np.random.default_rng(partitions["pretrain"]), protocol.training_points_per_side, device
        ),
        "edit_support": torch.as_tensor(
            np.random.default_rng(partitions["edit_support"]).uniform(
                np.finfo(np.float64).eps, 1.0, (protocol.support_points, 1)
            ),
            device=device,
        ),
        "sealed_initial": _domain(
            np.random.default_rng(partitions["sealed_initial"]), protocol.initial_points_per_side, device
        ),
        "sealed_edit": _domain(
            np.random.default_rng(partitions["sealed_edit"]), protocol.scoring_points_per_side, device
        ),
        "informed_support": _paired_domain(
            np.random.default_rng(partitions["informed_support"]), protocol.support_points // 2, device
        ),
        "sealed_informed": _paired_domain(
            np.random.default_rng(partitions["sealed_informed"]), protocol.scoring_points_per_side, device
        ),
    }
    streams = {name: list(child.spawn_key) for name, child in partitions.items()}
    initialization_seed = int(partitions["initialization"].generate_state(1, np.uint64)[0])
    record_ids = {}
    for name, x in inputs.items():
        stream = "-".join(str(part) for part in streams[name])
        record_ids[name] = tuple(f"{seed}/{stream}/{i}" for i in range(x.numel()))
    return inputs, record_ids, streams, initialization_seed


def _check_disjoint_inputs(inputs: Mapping[str, torch.Tensor]) -> None:
    magnitudes = []
    for name, points in inputs.items():
        if name == "edit_support":
            check_positive_support(points)
        if (
            points.ndim != 2 or points.shape[1] != 1
            or not bool((torch.isfinite(points) & (points.abs() <= 1) & (points != 0)).all())
        ):
            raise ValueError("scalar partitions require finite inputs within [-1, 1]")
        # One magnitude per declared pair is intentional. Across partitions it would leak into abs(x).
        unique_points = points[: _check_pairs(points)] if name in _PAIRED_PARTITIONS else points
        magnitudes.append(unique_points.abs().reshape(-1))
    values = torch.cat(magnitudes)
    if torch.unique(values).numel() != values.numel():
        raise ValueError("scalar input partitions must contain distinct nonzero magnitudes")


def _check_disjoint_ids(record_ids: Mapping[str, tuple[str, ...]], inputs: Mapping[str, torch.Tensor]) -> None:
    if set(record_ids) != set(inputs) or any(len(record_ids[name]) != x.numel() for name, x in inputs.items()):
        raise ValueError("scalar record IDs must match input partitions and counts")
    identifiers = [record_id for ids in record_ids.values() for record_id in ids]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("scalar record ID overlap across or within partitions")


def _support_eval_isolation(
    support: str, evaluation: str, inputs: Mapping[str, torch.Tensor], record_ids: Mapping[str, tuple[str, ...]]
) -> dict[str, int]:
    support_x, eval_x = (inputs[name].detach().cpu().numpy().reshape(-1) for name in (support, evaluation))
    overlap = {
        "id_overlap": len(set(record_ids[support]) & set(record_ids[evaluation])),
        "input_overlap": int(np.intersect1d(support_x, eval_x).size),
        "magnitude_overlap": int(np.intersect1d(np.abs(support_x), np.abs(eval_x)).size),
    }
    if any(overlap.values()):
        raise ValueError(f"scalar support/eval isolation failed for {support} and {evaluation}: {overlap}")
    return overlap


def _record_ids_sha256(identifiers: tuple[str, ...]) -> str:
    return hashlib.sha256("\n".join(identifiers).encode()).hexdigest()


def _asymmetric_target(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, 2.0 * x, -x)


def _initialize(seed: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(seed)
    bound = math.sqrt(6 / (1 + WIDTH))
    # Give both sides initial active units. All weights and biases still train.
    hidden = torch.empty((WIDTH, 1), dtype=torch.float64, device=device)
    hidden.uniform_(bound / 2, bound, generator=generator)
    hidden[WIDTH // 2 :] *= -1
    return (
        hidden,
        torch.zeros(WIDTH, dtype=torch.float64, device=device),
        torch.empty((1, WIDTH), dtype=torch.float64, device=device).uniform_(
            -bound / 10, bound / 10, generator=generator
        ),
        torch.zeros(1, dtype=torch.float64, device=device),
    )


def _pretrain(
    model: _ScalarMLP,
    method: str,
    x: torch.Tensor,
    y: torch.Tensor,
    protocol: _Protocol,
) -> dict:
    regularized = method == "ufr_reg_or_distilled"
    optimizer = torch.optim.Adam(model.parameters(), lr=_PRETRAIN_LRS[0])
    pair_count = _check_pairs(x)
    with torch.no_grad():
        untrained_mse = float(F.mse_loss(model(x), y))
    forward_points = 0
    steps = 0
    for lr in _PRETRAIN_LRS:
        optimizer.param_groups[0]["lr"] = lr
        for _ in range(protocol.training_steps_per_phase):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = F.mse_loss(prediction, y)
            forward_points += prediction.numel()
            if regularized:
                loss = loss + REGULARIZATION_WEIGHT * F.mse_loss(prediction[:pair_count], prediction[pair_count:])
            loss.backward()
            optimizer.step()
            steps += 1
    with torch.no_grad():
        training_mse = float(F.mse_loss(model(x), y))
    return {
        "optimizer": "Adam",
        "steps": steps,
        "steps_per_phase": protocol.training_steps_per_phase,
        "learning_rates": list(_PRETRAIN_LRS),
        "batch_points": x.numel(),
        "training_batch_sha256": _sha256(x, y),
        "supervised_point_presentations": steps * x.numel(),
        "symmetry_regularizer_pair_presentations": steps * pair_count if regularized else 0,
        "additional_unlabeled_reflection_point_presentations": 0,
        "training_forward_point_evaluations": forward_points,
        "training_backward_passes": steps,
        "diagnostic_fit_point_evaluations": 2 * x.numel(),
        "learned_teacher_forward_point_evaluations": 0,
        "learned_teacher_training_steps": 0,
        "untrained_mse": untrained_mse,
        "training_mse": training_mse,
    }


def _edit(
    model: _ScalarMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    initial: torch.Tensor,
    protocol: _Protocol,
) -> dict:
    check_positive_support(x)
    if not torch.equal(y, 2.0 * x):
        raise ValueError("the two outcomes must share positive support labels 2x")
    return _projected_edit(model, x, y, initial, protocol)


def _edit_informed(
    model: _ScalarMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    initial: torch.Tensor,
    protocol: _Protocol,
) -> dict:
    _check_pairs(x)
    if not torch.equal(y, _asymmetric_target(x)):
        raise ValueError("informed scalar support must reveal both sides of the asymmetric target")
    return _projected_edit(model, x, y, initial, protocol)


def _projected_edit(
    model: _ScalarMLP, x: torch.Tensor, y: torch.Tensor, initial: torch.Tensor, protocol: _Protocol
) -> dict:
    optimizer = torch.optim.SGD(model.parameters(), lr=EDIT_LR)
    steps = 0
    max_step_norm = 0.0
    for _ in range(protocol.edit_steps):
        optimizer.zero_grad(set_to_none=True)
        F.mse_loss(model(x), y).backward()
        optimizer.step()
        steps += 1
        with torch.no_grad():
            delta = parameters_to_vector(model.parameters()) - initial
            step_norm = float(torch.linalg.vector_norm(delta))
            if not math.isfinite(step_norm) or step_norm == 0.0:
                raise ValueError("scalar edit cannot project a nonfinite or zero perturbation to the fixed radius")
            vector_to_parameters(initial + delta * (EDIT_RADIUS / step_norm), model.parameters())
            step_norm = float(torch.linalg.vector_norm(parameters_to_vector(model.parameters()) - initial))
            if not math.isclose(step_norm, EDIT_RADIUS, rel_tol=0.0, abs_tol=NORM_TOLERANCE):
                raise ValueError("scalar edit missed its fixed per-step L2 radius")
            max_step_norm = max(max_step_norm, step_norm)

    with torch.no_grad():
        support_mse = float(F.mse_loss(model(x), y))
    return {
        "optimizer": "fixed-radius projected SGD",
        "steps": steps,
        "learning_rate": EDIT_LR,
        "supervised_point_presentations": steps * x.numel(),
        "support_points": x.numel(),
        "support_sha256": _sha256(x, y),
        "support_mse": support_mse,
        "l2_radius": EDIT_RADIUS,
        "maximum_post_projection_step_l2": max_step_norm,
        "projection_count": steps,
    }


def _audit_edit_budget(
    edits: Mapping[str, dict], expected_support_hash: str, expected_steps: int, *, informed: bool = False
) -> bool:
    observed_norms = []
    for edit in edits.values():
        if edit["steps"] != expected_steps or edit["support_sha256"] != expected_support_hash:
            arm = "informed" if informed else "positive"
            raise ValueError(f"scalar methods must edit for equal steps on common {arm} support")
        norm = edit["delta_l2"]
        maximum = edit["maximum_post_projection_step_l2"]
        if not math.isclose(norm, EDIT_RADIUS, rel_tol=0.0, abs_tol=NORM_TOLERANCE):
            raise ValueError("independent scalar edit L2 budget audit failed")
        if not norm <= maximum + NORM_TOLERANCE or not maximum <= EDIT_RADIUS + NORM_TOLERANCE:
            raise ValueError("scalar edit trajectory and independent final L2 audit disagree")
        observed_norms.append(norm)
    if max(observed_norms) - min(observed_norms) > NORM_TOLERANCE:
        raise ValueError("scalar methods must have equal observed final L2")
    return True


def _mse_by_side(prediction: torch.Tensor, target: torch.Tensor, x: torch.Tensor) -> dict[str, float]:
    squared_error = (prediction - target).square()
    result = {
        "full_domain_mse": float(squared_error.mean()),
        "positive_mse": float(squared_error[x > 0].mean()),
        "negative_mse": float(squared_error[x < 0].mean()),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("nonfinite scalar scoring metrics")
    return result


def _audit_pretraining_budget(rows: Mapping[str, dict], x: torch.Tensor, y: torch.Tensor, protocol: _Protocol) -> None:
    steps = len(_PRETRAIN_LRS) * protocol.training_steps_per_phase
    expected = {
        "steps": steps,
        "batch_points": 2 * protocol.training_points_per_side,
        "training_batch_sha256": _sha256(x, y),
        "supervised_point_presentations": steps * x.numel(),
        "training_forward_point_evaluations": steps * x.numel(),
        "training_backward_passes": steps,
        "additional_unlabeled_reflection_point_presentations": 0,
        "learned_teacher_forward_point_evaluations": 0,
        "learned_teacher_training_steps": 0,
    }
    for row in rows.values():
        if any(row["pretraining"][key] != value for key, value in expected.items()):
            raise ValueError("scalar methods must pretrain on the same supervised batch and forward-point budget")


def _run_edit_arm(
    edit: Callable[..., dict], model: _ScalarMLP, x: torch.Tensor, y: torch.Tensor,
    checkpoint: torch.Tensor, protocol: _Protocol, evaluation: torch.Tensor,
) -> tuple[dict, torch.Tensor, float]:
    with torch.no_grad():
        before = parameters_to_vector(model.parameters())
    if not torch.equal(before, checkpoint):
        raise ValueError("scalar edit arms must start from the same pretraining checkpoint")
    report = edit(model, x, y, checkpoint, protocol)
    with torch.no_grad():
        after = parameters_to_vector(model.parameters())
        prediction = model(evaluation)
        mirror_error = float((prediction - model(-evaluation)).abs().max())
    report["delta_l2"] = float(np.linalg.norm(after.cpu().numpy() - before.cpu().numpy()))
    report["pre_edit_parameters_sha256"] = _sha256(before)
    report["post_edit_parameters_sha256"] = _sha256(after)
    report["shared_sealed_prediction_sha256"] = _sha256(prediction)
    return report, prediction, mirror_error


def _run_seed(seed: int, protocol: _Protocol, device: torch.device) -> dict:
    x, record_ids, streams, initialization_seed = _partition_data(seed, protocol, device)
    _check_disjoint_inputs(x)
    check_positive_support(x["edit_support"])
    _check_disjoint_ids(record_ids, x)
    positive_isolation = _support_eval_isolation("edit_support", "sealed_edit", x, record_ids)
    informed_isolation = _support_eval_isolation("informed_support", "sealed_informed", x, record_ids)

    train_x = x["pretrain"]
    train_y = train_x.abs()
    support_x = x["edit_support"]
    support_y = 2.0 * support_x
    support_hash = _sha256(support_x, support_y)
    informed_x = x["informed_support"]
    informed_y = _asymmetric_target(informed_x)
    informed_hash = _sha256(informed_x, informed_y)
    if support_x.numel() != informed_x.numel() or support_x.numel() != protocol.support_points:
        raise ValueError("scalar arms must use equal configured support counts")
    initial_x = x["sealed_initial"]
    initial_y = initial_x.abs()
    edit_x = x["sealed_edit"]
    compatible_y = 2.0 * edit_x.abs()
    incompatible_y = _asymmetric_target(edit_x)
    informed_eval_x = x["sealed_informed"]
    informed_eval_y = _asymmetric_target(informed_eval_x)
    half = _check_pairs(informed_eval_x)
    if half != protocol.scoring_points_per_side:
        raise ValueError("scalar informed evaluation must use the configured pair count")
    # With paired labels 2s and s, any common prediction has pair-mean MSE >= s²/4.
    even_mse_floor = float((informed_eval_x[:half].square() / 4.0).mean())
    positive = edit_x > 0
    if not torch.equal(compatible_y[positive], incompatible_y[positive]):
        raise ValueError("the two scalar tasks must agree on the positive side")

    initial_parameters = _initialize(initialization_seed, device)
    models = {
        name: _ScalarMLP(initial_parameters, factored=(name == "ufr_factored_arch"))
        for name in METHODS
    }
    methods: dict[str, dict] = {}
    for name, model in models.items():
        pretraining = _pretrain(model, name, train_x, train_y, protocol)
        with torch.no_grad():
            initial_metrics = _mse_by_side(model(initial_x), initial_y, initial_x)
        methods[name] = {
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "pretraining": pretraining,
            "sealed_initial": initial_metrics,
        }
    check_initial_mse_alignment({name: row["sealed_initial"]["full_domain_mse"] for name, row in methods.items()})
    _audit_pretraining_budget(methods, train_x, train_y, protocol)
    if len({row["parameter_count"] for row in methods.values()}) != 1:
        raise ValueError("scalar methods must have equal trainable parameter counts")

    for name, model in models.items():
        row = methods[name]
        with torch.no_grad():
            checkpoint = parameters_to_vector(model.parameters())
            pre_edit_prediction = model(edit_x)
        row["pre_edit_on_sealed_edit"] = {
            "compatible": _mse_by_side(pre_edit_prediction, compatible_y, edit_x),
            "incompatible": _mse_by_side(pre_edit_prediction, incompatible_y, edit_x),
        }
        edit, prediction, mirror_error = _run_edit_arm(
            _edit, model, support_x, support_y, checkpoint, protocol, edit_x
        )
        row["edit"] = edit
        row["compatible"] = _mse_by_side(prediction, compatible_y, edit_x)
        row["incompatible"] = _mse_by_side(prediction, incompatible_y, edit_x)
        row["maximum_mirror_prediction_error"] = mirror_error
        if row["compatible"]["positive_mse"] != row["incompatible"]["positive_mse"]:
            raise ValueError("both scalar outcomes must reuse the same positive predictions")
        with torch.no_grad():
            vector_to_parameters(checkpoint.clone(), model.parameters())
        informed_edit, prediction, mirror_error = _run_edit_arm(
            _edit_informed, model, informed_x, informed_y, checkpoint, protocol, informed_eval_x
        )
        if edit["pre_edit_parameters_sha256"] != informed_edit["pre_edit_parameters_sha256"]:
            raise ValueError("scalar edit arm checkpoint digests disagree")
        row["informed_asymmetric"] = {
            **_mse_by_side(prediction, informed_eval_y, informed_eval_x),
            "edit": informed_edit,
            "maximum_mirror_prediction_error": mirror_error,
        }

    factored = methods["ufr_factored_arch"]
    informed_factored = factored["informed_asymmetric"]
    if factored["maximum_mirror_prediction_error"] != 0.0 or informed_factored["maximum_mirror_prediction_error"] != 0.0:
        raise ValueError("the factored function must be even on both sealed edit partitions")
    if informed_factored["full_domain_mse"] < even_mse_floor - NORM_TOLERANCE:
        raise ValueError("the factored function violated its paired held-out representation bound")
    _audit_edit_budget(
        {name: row["edit"] for name, row in methods.items()}, support_hash, protocol.edit_steps
    )
    _audit_edit_budget(
        {name: row["informed_asymmetric"]["edit"] for name, row in methods.items()},
        informed_hash, protocol.edit_steps, informed=True,
    )
    norms = [edit["delta_l2"] for row in methods.values() for edit in (row["edit"], row["informed_asymmetric"]["edit"])]
    if max(norms) - min(norms) > NORM_TOLERANCE:
        raise ValueError("both scalar edit arms must share the same observed final L2")
    ids_sha = {name: _record_ids_sha256(ids) for name, ids in record_ids.items()}
    return {
        "seed": seed,
        "seed_streams": {**streams, "torch_initialization_seed": str(initialization_seed)},
        "initialization_sha256": _sha256(*initial_parameters),
        "informed_even_full_domain_mse_floor": even_mse_floor,
        "partitions": {
            "pretrain": {"points": train_x.numel(), "sha256": _sha256(train_x, train_y), "record_ids_sha256": ids_sha["pretrain"]},
            "edit_support": {
                "points": support_x.numel(),
                "minimum_x": float(support_x.min()),
                "maximum_x": float(support_x.max()),
                "sha256": support_hash,
                "record_ids_sha256": ids_sha["edit_support"],
                "support_vs_eval": positive_isolation,
            },
            "sealed_initial": {
                "points_per_side": protocol.initial_points_per_side,
                "sha256": _sha256(initial_x, initial_y),
                "record_ids_sha256": ids_sha["sealed_initial"],
            },
            "sealed_edit": {
                "points_per_side": protocol.scoring_points_per_side,
                "compatible_sha256": _sha256(edit_x, compatible_y),
                "incompatible_sha256": _sha256(edit_x, incompatible_y),
                "positive_inputs_and_targets_sha256": _sha256(edit_x[positive], compatible_y[positive]),
                "record_ids_sha256": ids_sha["sealed_edit"],
            },
            "informed_support": {
                "points": informed_x.numel(),
                "pairs": informed_x.numel() // 2,
                "sha256": informed_hash,
                "record_ids_sha256": ids_sha["informed_support"],
                "support_vs_eval": informed_isolation,
            },
            "sealed_informed": {
                "points_per_side": half,
                "sha256": _sha256(informed_eval_x, informed_eval_y),
                "record_ids_sha256": ids_sha["sealed_informed"],
            },
        },
        "gates": {
            "passed": True,
            "sealed_initial_mse_alignment": True,
            "finite_strictly_positive_support": True,
            "partitions_disjoint": True,
            "equal_parameter_counts": True,
            "equal_pretraining_budget": True,
            "positive_support_and_eval_isolated": True,
            "informed_asymmetric_support_and_eval_isolated": True,
            "same_checkpoints_for_both_edits": True,
            "all_edits_match_final_l2": True,
            "same_edit_support_steps_and_l2_cap": True,
            "equal_observed_final_l2": True,
            "one_edit_reused_for_both_targets": True,
            "factored_sealed_predictions_are_even": True,
            "informed_factored_respects_even_mse_floor": True,
        },
        "methods": methods,
    }


def run_scalar_ufr(
    seeds: Iterable[int], device: str | torch.device = "cpu", *, quick: bool = False
) -> dict:
    """Run the paired scalar experiment and return JSON-compatible FP64 results."""
    device = torch.device(device)
    if device.type != "cpu":
        raise ValueError("the scalar UFR experiment requires CPU FP64")
    seeds = [index(seed) for seed in seeds]
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("provide one or more distinct nonnegative integer seeds")
    protocol = _QUICK if quick else _FORMAL
    per_seed = [_run_seed(seed, protocol, device) for seed in seeds]
    return {
        "experiment": "scalar_ufr_editability",
        "mode": "quick" if quick else "formal",
        "device": str(device),
        "dtype": "float64",
        "software_versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        "seeds": seeds,
        "protocol": {
            "pretraining_target": "abs(x)",
            "compatible_target": "2 * abs(x)",
            "incompatible_target": "2 * x for x > 0 and -x for x < 0",
            "informed_asymmetric_target": "The same asymmetric target, now revealed on independently sampled +/- support pairs",
            "domain": "Uniform within each side of [-1, 1], with equal positive and negative weights in scoring",
            "initialization": "Shared sign-balanced random hidden weights, small centered random output weights, and zero biases",
            "fer_standard_relu": "Trainable affine-ReLU-affine network on x",
            "ufr_factored_arch": "Same trainable network on abs(x), sharing parameters across signs",
            "ufr_reg_or_distilled": "FER inference network trained with a symmetry penalty on the shared batch predictions",
            "regularization_weight": REGULARIZATION_WEIGHT,
            "training_budget": (
                "Every method uses the same supervised +/- batch and one network forward per step. The regularizer "
                "adds paired loss arithmetic to the shared predictions."
            ),
            "teacher_cost": "All methods share analytic initial labels. The regularized method uses no learned teacher.",
            "sealed_initial_full_domain_mse_max": INITIAL_MSE_MAX,
            "sealed_initial_cross_method_mse_spread_max": INITIAL_MSE_SPREAD_MAX,
            "edit_l2_radius": EDIT_RADIUS,
            "l2_gate_tolerance": NORM_TOLERANCE,
            "edit_steps": protocol.edit_steps,
            "support_points_per_seed": protocol.support_points,
            "edit_arms": ["positive_only", "informed_asymmetric"],
            "edit_projection": "Each SGD step is projected to exactly the configured L2 radius from its own checkpoint",
            "partition_rng": (
                "NumPy PCG64 with SeedSequence spawn keys recorded per seed, plus a separate torch initialization "
                "seed stored as a decimal uint64 string"
            ),
            "hash_encoding": "SHA-256 over each tensor's little-endian uint64 ndim and shape, then contiguous little-endian float64 values",
            "record_id_encoding": "SHA-256 over newline-separated UTF-8 seed/spawn-key/input-index IDs in sample order",
            "identification_limit": (
                "The positive-only arm uses one edit for both targets because positive support leaves the negative-side "
                "requirement unidentified. The informed arm reveals the asymmetric labels on both sides. The even "
                "factored model still has a paired held-out full-domain MSE floor of mean(x^2)/4."
            ),
        },
        "gates": {
            "passed": all(row["gates"]["passed"] for row in per_seed),
            "equal_observed_final_l2_for_all_seeds": all(row["gates"]["equal_observed_final_l2"] for row in per_seed),
            **{
                name: all(row["gates"][name] for row in per_seed)
                for name in (
                    "equal_pretraining_budget", "positive_support_and_eval_isolated",
                    "informed_asymmetric_support_and_eval_isolated", "same_checkpoints_for_both_edits",
                    "all_edits_match_final_l2", "informed_factored_respects_even_mse_floor",
                )
            },
        },
        "per_seed": per_seed,
    }
