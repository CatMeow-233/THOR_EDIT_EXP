"""Support-side spatial edits and frozen original-coordinate evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from .audit import GateError, base_weight_gate
from .data import make_batch

METHODS = (
    "no_edit",
    "random_spatial",
    "low_rank_blackbox",
    "low_rank_grad",
    "fourier_lowfreq",
    "fourier_random_freq",
    "fourier_lowfreq_permuted",
)
LINEAR_METHODS = {"random_spatial", "fourier_lowfreq", "fourier_random_freq", "fourier_lowfreq_permuted"}

WIDTH = 16
RANK = 1
NORM_RADIUS = 2.5
SUPPORT_COUNT = 192
EVALUATION_COUNT = 1024
SUPPORT_QUERIES = 49
RETENTION_WEIGHT = 0.15
TEACHER_LOW_FREQUENCY_ENERGY = 0.5
FORWARD_TOLERANCE = 1e-5
NORM_TOLERANCE = 1e-5
SPAN_TOLERANCE = 1e-5


@dataclass(frozen=True)
class SpatialModel:
    pre_weight: Tensor
    pre_bias: Tensor
    weight: Tensor
    bias: Tensor
    readout: Tensor

    def on(self, device: str | torch.device) -> SpatialModel:
        return SpatialModel(
            self.pre_weight.detach().to(device),
            self.pre_bias.detach().to(device),
            self.weight.detach().to(device),
            self.bias.detach().to(device),
            self.readout.detach().to(device),
        )

    def encode(self, inputs: Tensor) -> Tensor:
        return F.linear(inputs, self.pre_weight, self.pre_bias).tanh()

    def read(self, features: Tensor, delta: Tensor) -> Tensor:
        return F.linear(features, self.weight + delta, self.bias).tanh() @ self.readout

    def forward(self, inputs: Tensor, delta: Tensor) -> Tensor:
        return self.read(self.encode(inputs), delta)


@dataclass(frozen=True)
class SpatialSnapshot:
    model: SpatialModel
    delta: Tensor
    cost: dict[str, int | float]


def rank_chart_dof(rows: int, columns: int, rank: int) -> int:
    """Dimension of the rank-r manifold on an open pivot chart."""
    if not 1 <= rank <= min(rows, columns):
        raise ValueError("rank must be between 1 and the smaller matrix dimension")
    return rank * (rows + columns - rank)


def _rank_chart_factors(lower: Tensor, pivot: Tensor, right: Tensor) -> tuple[Tensor, Tensor]:
    rank = pivot.shape[0]
    identity = torch.eye(rank, dtype=pivot.dtype, device=pivot.device)
    return torch.cat((identity, lower), dim=0), torch.cat((pivot, right), dim=1)


def rank_chart_matrix(lower: Tensor, pivot: Tensor, right: Tensor) -> Tensor:
    """Decode ``[I; lower] [pivot, right]`` on the invertible-pivot chart."""
    left, right = _rank_chart_factors(lower, pivot, right)
    return left @ right


def hermitian_low_frequency_basis(
    rows: int, columns: int, dof: int, device: str | torch.device = "cpu"
) -> Tensor:
    """Return orthonormal real Fourier modes as columns of a matrix.

    Each conjugate pair contributes one cosine and one sine. Each
    self-conjugate frequency contributes one real cosine. The basis uses only
    real matrix operations during optimization, including on MPS.
    """
    return _hermitian_basis(rows, columns, dof, device)


def _hermitian_basis(
    rows: int,
    columns: int,
    dof: int,
    device: str | torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    if rows < 1 or columns < 1 or not 1 <= dof <= rows * columns:
        raise ValueError("dof must fit in the positive matrix shape")

    grid = [(row, col) for row in range(rows) for col in range(columns)]
    pairs = []
    singles = []
    for row, col in grid:
        conjugate = (-row % rows, -col % columns)
        if (row, col) == conjugate:
            singles.append((row, col))
        elif (row, col) < conjugate:
            pairs.append((row, col))

    def frequency_squared(frequency: tuple[int, int]) -> float:
        row, col = frequency
        return (min(row, rows - row) / rows) ** 2 + (min(col, columns - col) / columns) ** 2

    singles.sort(key=frequency_squared)
    pairs.sort(key=frequency_squared)
    if generator is not None:
        pairs = [pairs[index] for index in torch.randperm(len(pairs), generator=generator).tolist()]
    # Account for real singleton frequencies before adding complete pairs.
    singleton_count = max(dof % 2, dof - 2 * len(pairs))
    pair_count = (dof - singleton_count) // 2
    row, col = torch.tensor(grid, dtype=torch.float64).T
    modes = []
    scale = 1 / math.sqrt(rows * columns)
    for row_freq, col_freq in singles[:singleton_count]:
        phase = math.tau * (row_freq * row / rows + col_freq * col / columns)
        modes.append(phase.cos() * scale)
    for row_freq, col_freq in pairs[:pair_count]:
        phase = math.tau * (row_freq * row / rows + col_freq * col / columns)
        modes.extend((phase.cos() * scale * math.sqrt(2), phase.sin() * scale * math.sqrt(2)))
    return torch.stack(modes, dim=1).to(device=device, dtype=torch.float32)


def permute_matrix(matrix: Tensor, rows: Tensor, columns: Tensor) -> Tensor:
    """Express an output-by-input matrix in independently permuted coordinates."""
    return matrix.index_select(0, rows).index_select(1, columns)


def restore_matrix(matrix: Tensor, rows: Tensor, columns: Tensor) -> Tensor:
    """Restore a permuted matrix to the original output and input coordinates."""
    return permute_matrix(matrix, rows.argsort(), columns.argsort())


def permute_model(model: SpatialModel, rows: Tensor, columns: Tensor) -> SpatialModel:
    """Relabel both hidden axes and each adjacent weight and hidden bias."""
    return SpatialModel(
        model.pre_weight.index_select(0, columns),
        model.pre_bias.index_select(0, columns),
        permute_matrix(model.weight, rows, columns),
        model.bias.index_select(0, rows),
        model.readout.index_select(0, rows),
    )


@torch.no_grad()
def permutation_gate(
    model: SpatialModel,
    inputs: Tensor,
    rows: Tensor,
    columns: Tensor,
    delta: Tensor | None = None,
    *,
    permuted_delta: Tensor | None = None,
) -> dict:
    """Measure base and edited forward equivalence on caller-supplied inputs."""
    permuted = permute_model(model, rows, columns)
    zero = torch.zeros_like(model.weight)
    base_error = (model.forward(inputs, zero) - permuted.forward(inputs, zero)).abs().max().item()
    edited_error = base_error
    roundtrip_error = 0.0
    if delta is not None:
        if permuted_delta is None:
            permuted_delta = permute_matrix(delta, rows, columns)
        edited_error = (
            model.forward(inputs, delta) - permuted.forward(inputs, permuted_delta)
        ).abs().max().item()
        roundtrip_error = (delta - restore_matrix(permuted_delta, rows, columns)).abs().max().item()
    return {
        "pass": base_error < FORWARD_TOLERANCE and edited_error < FORWARD_TOLERANCE and roundtrip_error == 0,
        "base_forward_max_abs": base_error,
        "edited_forward_max_abs": edited_error,
        "roundtrip_max_abs": roundtrip_error,
        "forward_tolerance": FORWARD_TOLERANCE,
    }


def dof_norm_gate(
    snapshots: dict[str, SpatialSnapshot], *, bases: dict[str, Tensor],
    permutation: tuple[Tensor, Tensor], device: str | torch.device = "cpu",
) -> dict:
    """Check realized writes, geometry, and costs in the original model dtype."""
    dof = rank_chart_dof(WIDTH, WIDTH, RANK)
    methods = {}
    for name in METHODS:
        snapshot = snapshots[name]
        delta = snapshot.delta.detach().cpu()
        weight = snapshot.model.weight.detach().to(device)
        applied = ((weight + snapshot.delta.detach().to(device, dtype=weight.dtype)) - weight).cpu()
        proposed_norm = delta.double().norm().item()
        actual_norm = applied.double().norm().item()
        unedited = name == "no_edit"
        expected_dof = 0 if unedited else dof
        expected_norm = 0.0 if unedited else NORM_RADIUS
        actual_dof = snapshot.cost["parameter_dof"]
        gauge_dof = RANK**2 if name == "low_rank_grad" else 0
        raw_scalars = snapshot.cost["raw_parameter_scalars"]
        dof_ok = actual_dof == expected_dof and raw_scalars == expected_dof + gauge_dof and (
            snapshot.cost["gauge_dof"] == gauge_dof
        )
        basis_dof = None
        span_residual = None
        orthogonality_error = None
        span_ok = name not in LINEAR_METHODS
        if name in LINEAR_METHODS and name in bases:
            basis = bases[name].detach().cpu().double()
            basis_dof = int(torch.linalg.matrix_rank(basis, atol=1e-6).item())
            if basis.shape == (delta.numel(), expected_dof):
                gram = basis.T @ basis
                orthogonality_error = (gram - torch.eye(expected_dof, dtype=basis.dtype)).abs().max().item()
                search_delta = permute_matrix(delta, *permutation) if name == "fourier_lowfreq_permuted" else delta
                direction = search_delta.flatten().double()
                span_residual = (direction - basis @ (basis.T @ direction)).norm().item()
                span_ok = (
                    basis_dof == expected_dof and orthogonality_error <= SPAN_TOLERANCE
                    and span_residual <= SPAN_TOLERANCE
                )
        actual_rank = None
        applied_rank = None
        pivot_rank = None
        rank_ok = True
        if name in {"low_rank_blackbox", "low_rank_grad"}:
            actual_rank = int(torch.linalg.matrix_rank(delta).item())
            applied_rank = int(torch.linalg.matrix_rank(applied.float()).item())
            pivot_rank = int(torch.linalg.matrix_rank(delta[:RANK, :RANK]).item())
            rank_ok = actual_rank == applied_rank == RANK and (name != "low_rank_blackbox" or pivot_rank == RANK)
        expected_queries = 0 if unedited else SUPPORT_QUERIES
        expected_backwards = SUPPORT_QUERIES - 1 if name == "low_rank_grad" else 0
        call_budget_ok = (
            snapshot.cost["support_forward_calls"] == expected_queries
            and snapshot.cost["backward_calls"] == expected_backwards
            and snapshot.cost["support_example_queries"] == expected_queries * 2 * SUPPORT_COUNT
        )
        gradient_ok = expected_backwards == 0 or (
            math.isfinite(snapshot.cost["last_gradient_l2"]) and snapshot.cost["last_gradient_l2"] > 0
            and all(math.isfinite(snapshot.cost[f"factor_{factor}_gradient_l2"])
                    and snapshot.cost[f"factor_{factor}_gradient_l2"] > 0 for factor in ("a", "b"))
        )
        norm_tolerance = 0.0 if unedited else NORM_TOLERANCE
        methods[name] = {
            "pass": (
                dof_ok and span_ok and delta.dtype == weight.dtype
                and abs(proposed_norm - expected_norm) <= norm_tolerance
                and abs(actual_norm - expected_norm) <= norm_tolerance
                and rank_ok
                and call_budget_ok
                and gradient_ok
            ),
            "parameter_dof": actual_dof,
            "dof": actual_dof,
            "raw_parameter_scalars": raw_scalars,
            "gauge_dof": gauge_dof,
            "fixed_norm_dof": max(0, actual_dof - 1),
            "basis_rank": basis_dof,
            "subspace_residual_l2": span_residual,
            "basis_orthogonality_max_abs": orthogonality_error,
            "frobenius_norm": proposed_norm,
            "proposed_delta_norm": proposed_norm,
            "actual_delta_norm": actual_norm,
            "base_weight_dtype": str(weight.dtype),
            "write_device": str(weight.device),
            "expected_norm": expected_norm,
            "matrix_rank": actual_rank,
            "actual_matrix_rank": applied_rank,
            "pivot_rank": pivot_rank,
            "support_forward_calls": snapshot.cost["support_forward_calls"],
            "support_example_queries": snapshot.cost["support_example_queries"],
            "backward_calls": snapshot.cost["backward_calls"],
            "last_gradient_l2": snapshot.cost["last_gradient_l2"],
        }
    return {
        "pass": all(entry["pass"] for entry in methods.values()),
        "parameter_dof": dof,
        "fixed_norm_dof": dof - 1,
        "norm_radius": NORM_RADIUS,
        "norm_tolerance": NORM_TOLERANCE,
        "subspace_tolerance": SPAN_TOLERANCE,
        "methods": methods,
    }


def _rng(seed: int, stream: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed((seed * 1_000_003 + stream) % (1 << 64))


def _permutation(seed: int) -> tuple[Tensor, Tensor]:
    generator = _rng(seed, 3)
    return torch.randperm(WIDTH, generator=generator), torch.randperm(WIDTH, generator=generator)


def _edit_bases(seed: int, dof: int) -> dict[str, Tensor]:
    low = hermitian_low_frequency_basis(WIDTH, WIDTH, dof)
    gaussian_directions = torch.randn(WIDTH * WIDTH, dof, generator=_rng(seed, 5))
    return {
        "random_spatial": torch.linalg.qr(gaussian_directions).Q,
        "fourier_lowfreq": low,
        "fourier_random_freq": _hermitian_basis(WIDTH, WIDTH, dof, "cpu", _rng(seed, 4)),
        "fourier_lowfreq_permuted": low,
    }


def _model(seed: int, device: str | torch.device) -> SpatialModel:
    generator = _rng(seed, 1)
    matrices = torch.randn(2, WIDTH, WIDTH, generator=generator) / math.sqrt(WIDTH)
    biases = 0.1 * torch.randn(2, WIDTH, generator=generator)
    readout = torch.randn(WIDTH, generator=generator) / math.sqrt(WIDTH)
    return SpatialModel(matrices[0], biases[0], matrices[1], biases[1], readout).on(device)


def _teacher(seed: int, low_basis: Tensor) -> Tensor:
    """Mix independent low-frequency and rank-one-derived components."""
    generator = _rng(seed, 2)
    low = low_basis @ torch.randn(low_basis.shape[1], generator=generator)
    vectors = torch.randn(2, WIDTH, generator=generator)
    high = torch.outer(vectors[0], vectors[1]).flatten()
    high = high - low_basis @ (low_basis.T @ high)
    fraction = TEACHER_LOW_FREQUENCY_ENERGY
    direction = math.sqrt(fraction) * F.normalize(low, dim=0)
    direction = direction + math.sqrt(1 - fraction) * F.normalize(high, dim=0)
    return (NORM_RADIUS * direction).reshape(WIDTH, WIDTH)


def _fixed_norm(matrix: Tensor) -> Tensor:
    return NORM_RADIUS * F.normalize(matrix.flatten(), dim=0).view_as(matrix)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _fit(
    model: SpatialModel,
    inputs: Tensor,
    targets: Tensor,
    decode: Callable[..., Tensor],
    initial: tuple[Tensor, ...],
    *,
    search_seed: int | None = None,
    gauge_dof: int = 0,
    rank_one_chart: bool = False,
) -> tuple[Tensor, dict[str, int | float], Tensor]:
    """Minimize the same support objective with one full-batch query per step."""
    device = inputs.device
    _sync(device)
    start = perf_counter()
    features = model.encode(inputs)
    new_labels, old_labels = targets.split(SUPPORT_COUNT)

    def loss_for(delta: Tensor) -> Tensor:
        new_logits, old_logits = model.read(features, delta).split(SUPPORT_COUNT)
        return F.binary_cross_entropy_with_logits(new_logits, new_labels) + (
            RETENTION_WEIGHT * F.binary_cross_entropy_with_logits(old_logits, old_labels)
        )

    best_loss = inputs.new_tensor(float("inf"))
    best_delta = torch.zeros_like(model.weight)
    backward_calls = 0
    last_gradient_l2 = 0.0
    factor_a_gradient_l2 = factor_b_gradient_l2 = 0.0
    if search_seed is None:
        parameters = tuple(torch.nn.Parameter(value.clone()) for value in initial)
        optimizer = torch.optim.Adam(parameters, lr=0.06)
        with torch.enable_grad():
            for query in range(SUPPORT_QUERIES):
                delta = _fixed_norm(decode(*parameters))
                if query == 0:
                    first_delta = delta.detach()
                loss = loss_for(delta)
                better = loss.detach() < best_loss
                best_loss = torch.where(better, loss.detach(), best_loss)
                best_delta = torch.where(better, delta.detach(), best_delta)
                if query + 1 < SUPPORT_QUERIES:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    backward_calls += 1
                    optimizer.step()
        last_gradient_l2 = torch.cat([p.grad.flatten() for p in parameters]).norm().item()
        factor_b_gradient_l2, factor_a_gradient_l2 = (p.grad.norm().item() for p in parameters)
    else:
        generator = _rng(search_seed, 7)
        parameters = initial
        with torch.no_grad():
            for query in range(SUPPORT_QUERIES):
                candidate = parameters
                if query:
                    step_size = 0.35 * (0.2 ** (query / (SUPPORT_QUERIES - 1)))
                    candidate = tuple(
                        value + step_size * torch.randn(value.shape, generator=generator).to(device)
                        for value in parameters
                    )
                    if rank_one_chart:
                        lower, pivot, right = candidate
                        candidate = lower, torch.where(pivot != 0, pivot, parameters[1]), right
                delta = _fixed_norm(decode(*candidate))
                if query == 0:
                    first_delta = delta.detach()
                loss = loss_for(delta)
                better = loss < best_loss
                best_loss = torch.where(better, loss, best_loss)
                best_delta = torch.where(better, delta, best_delta)
                parameters = tuple(torch.where(better, trial, value) for trial, value in zip(candidate, parameters))
    frozen_delta = best_delta.detach().cpu()
    first_delta = first_delta.cpu()
    _sync(device)
    raw_scalars = sum(value.numel() for value in initial)
    return frozen_delta, {
        "parameter_dof": raw_scalars - gauge_dof,
        "raw_parameter_scalars": raw_scalars,
        "gauge_dof": gauge_dof,
        "support_forward_calls": SUPPORT_QUERIES,
        "support_examples_read": inputs.shape[0],
        "support_example_queries": SUPPORT_QUERIES * inputs.shape[0],
        "backward_calls": backward_calls,
        "last_gradient_l2": last_gradient_l2,
        "factor_a_gradient_l2": factor_a_gradient_l2,
        "factor_b_gradient_l2": factor_b_gradient_l2,
        "optimization_seconds": perf_counter() - start,
    }, first_delta


def plan_bc(seed, device) -> tuple[dict[str, SpatialSnapshot], dict, dict]:
    """Optimize on support samples and freeze each edit in its original coordinates."""
    device = torch.device(device)
    dof = rank_chart_dof(WIDTH, WIDTH, RANK)
    bases = _edit_bases(seed, dof)
    low_basis = bases["fourier_lowfreq"]
    model = _model(seed, device)
    teacher = _teacher(seed, low_basis)
    new = make_batch(seed, "se_bc", "support", 0, device, WIDTH, SUPPORT_COUNT)
    old = make_batch(seed, "se_bc", "support", 1, device, WIDTH, SUPPORT_COUNT)
    zero = torch.zeros_like(model.weight)
    with torch.no_grad():
        inputs = torch.cat((new.x, old.x))
        targets = torch.cat((model.forward(new.x, teacher.to(device)) > 0, model.forward(old.x, zero) > 0))
        targets = targets.to(dtype=inputs.dtype)

    permutation = _permutation(seed)
    rows, columns = (index.to(device) for index in permutation)
    pre_optimization_gate = permutation_gate(model, inputs, rows, columns)
    if not pre_optimization_gate["pass"]:
        raise RuntimeError(f"Unedited row/column permutation changed the forward pass: {pre_optimization_gate}")
    permuted = permute_model(model, rows, columns)
    low_basis_device = low_basis.to(device)

    generator = _rng(seed, 6)
    coefficients = (torch.randn(dof, generator=generator).to(device) / math.sqrt(dof),)
    rank_initial = (
        torch.randn(WIDTH - RANK, RANK, generator=generator).to(device) / math.sqrt(WIDTH),
        torch.eye(RANK, device=device),
        torch.randn(RANK, WIDTH - RANK, generator=generator).to(device) / math.sqrt(WIDTH),
    )

    def linear_decode(basis: Tensor) -> Callable[[Tensor], Tensor]:
        return lambda values: (basis @ values).reshape(WIDTH, WIDTH)

    configurations = (
        ("random_spatial", model, linear_decode(bases["random_spatial"].to(device)), coefficients, seed),
        ("low_rank_blackbox", model, rank_chart_matrix, rank_initial, seed),
        ("low_rank_grad", model, torch.matmul, _rank_chart_factors(*rank_initial), None),
        ("fourier_lowfreq", model, linear_decode(low_basis_device), coefficients, seed),
        ("fourier_random_freq", model, linear_decode(bases["fourier_random_freq"].to(device)), coefficients, seed),
        ("fourier_lowfreq_permuted", permuted, linear_decode(low_basis_device), coefficients, seed),
    )
    frozen_model = model.on("cpu")
    snapshots = {
        "no_edit": SpatialSnapshot(frozen_model, zero.cpu(), {
            "parameter_dof": 0,
            "raw_parameter_scalars": 0,
            "gauge_dof": 0,
            "support_forward_calls": 0,
            "support_examples_read": 0,
            "support_example_queries": 0,
            "backward_calls": 0,
            "last_gradient_l2": 0.0,
            "optimization_seconds": 0.0,
        }),
    }
    first_deltas = {}
    for name, edit_model, decode, initial, search_seed in configurations:
        delta, cost, first_delta = _fit(
            edit_model, inputs, targets, decode, initial, search_seed=search_seed,
            gauge_dof=RANK**2 if name == "low_rank_grad" else 0,
            rank_one_chart=name == "low_rank_blackbox",
        )
        first_deltas[name] = first_delta
        if name == "fourier_lowfreq_permuted":
            fitted_permuted_delta = delta.to(device)
            delta = restore_matrix(delta, *permutation)
        snapshots[name] = SpatialSnapshot(frozen_model, delta, cost)

    teacher_power = teacher.square().sum()
    permuted_teacher = permute_matrix(teacher, rows.cpu(), columns.cpu())
    metadata = {
        "budget": {
            "matrix_shape": [WIDTH, WIDTH],
            "rank": RANK,
            "parameter_dof": dof,
            "fixed_norm_dof": dof - 1,
            "frobenius_norm": NORM_RADIUS,
            "support_queries_per_edit": SUPPORT_QUERIES,
            "support_examples_per_target": SUPPORT_COUNT,
            "evaluation_examples_per_target": EVALUATION_COUNT,
            "retention_weight": RETENTION_WEIGHT,
        },
        "teacher_prior": {
            "configured_low_frequency_energy_fraction": TEACHER_LOW_FREQUENCY_ENERGY,
            "original_low_frequency_energy_fraction": (
                (low_basis.T @ teacher.flatten()).square().sum() / teacher_power
            ).item(),
            "permuted_low_frequency_energy_fraction": (
                (low_basis.T @ permuted_teacher.flatten()).square().sum() / teacher_power
            ).item(),
            "remaining_component": "independent_rank_one_projected_out_of_low_frequency_span",
        },
        "random_spatial": "blackbox_search_in_isotropic_orthonormal_spatial_subspace",
        "random_frequency": "uniform_conjugate_pairs_with_shared_dc",
        "evaluation_loss": "new_target_binary_cross_entropy_with_logits",
        "low_rank_parameterization": {
            "blackbox": "Signed nonzero upper-left pivot chart [I; L] [pivot, R]; a zero pivot is excluded.",
            "grad": "Adam on both unrestricted LoRA factors B (16×1) and A (1×16), with a fixed-norm BA.",
            "degrees_of_freedom": "32 factor scalars − 1 reciprocal scaling gauge = 31 real dimensions; fixing the nonzero Frobenius norm leaves 30.",
        },
    }
    fitted_permutation_gate = permutation_gate(
        model, inputs, rows, columns, snapshots["fourier_lowfreq_permuted"].delta.to(device),
        permuted_delta=fitted_permuted_delta,
    )
    fitted_permutation_gate["pre_optimization_forward_max_abs"] = pre_optimization_gate["base_forward_max_abs"]
    frozen_tensors = (*vars(model).values(), *vars(permuted).values())
    base_requires_grad = sum(tensor.requires_grad for tensor in frozen_tensors)
    base_with_grad = sum(tensor.grad is not None for tensor in frozen_tensors)
    first_rank_delta = first_deltas["low_rank_blackbox"]
    first_norm = first_rank_delta.double().norm().item()
    first_difference = (first_rank_delta - first_deltas["low_rank_grad"]).abs().max().item()
    gates = {
        "dof_norm": dof_norm_gate(snapshots, bases=bases, permutation=permutation, device=device),
        "low_rank_common_initialization": {
            "pass": first_difference == 0 and abs(first_norm - NORM_RADIUS) <= NORM_TOLERANCE,
            "first_delta_norm": first_norm,
            "difference_max_abs": first_difference,
        },
        "permutation": fitted_permutation_gate,
        "frozen_base": {
            "pass": base_requires_grad == base_with_grad == 0,
            "tensor_count": len(frozen_tensors),
            "requires_grad_count": base_requires_grad,
            "with_grad_count": base_with_grad,
        },
    }
    return snapshots, metadata, gates


@torch.no_grad()
def score_bc(seed, snapshots: dict[str, SpatialSnapshot], device, *, verification_gates=None) -> dict[str, dict]:
    """Score the frozen edits with the verifier's independently reconstructed base."""
    if snapshots.keys() != set(METHODS):
        raise GateError("SE-b/c snapshots must contain exactly the seven benchmark methods")
    model = _model(seed, device)
    base_gate = base_weight_gate(vars(model), {name: vars(snapshot.model) for name, snapshot in snapshots.items()})
    dof = rank_chart_dof(WIDTH, WIDTH, RANK)
    bases = _edit_bases(seed, dof)
    geometry_gate = dof_norm_gate(snapshots, bases=bases, permutation=_permutation(seed), device=device)
    if verification_gates is not None:
        verification_gates["verifier_base"] = base_gate
        verification_gates["verifier_dof_norm"] = geometry_gate
    elif not geometry_gate["pass"]:
        raise GateError("Verifier rejected the SE-b/c edit geometry")
    zero = torch.zeros_like(model.weight)
    teacher = _teacher(seed, bases["fourier_lowfreq"]).to(device)
    new = make_batch(seed, "se_bc", "evaluation", 0, device, WIDTH, EVALUATION_COUNT)
    old = make_batch(seed, "se_bc", "evaluation", 1, device, WIDTH, EVALUATION_COUNT)
    new_labels = model.forward(new.x, teacher) > 0
    old_labels = model.forward(old.x, zero) > 0
    loss_before = F.binary_cross_entropy_with_logits(
        model.forward(new.x, zero), new_labels.to(model.weight.dtype)
    ).item()
    results = {}
    for name, snapshot in snapshots.items():
        delta = snapshot.delta.to(device)
        new_logits = model.forward(new.x, delta)
        old_logits = model.forward(old.x, delta)
        loss_after = F.binary_cross_entropy_with_logits(new_logits, new_labels.to(new_logits.dtype)).item()
        results[name] = {
            "new_target_acc": ((new_logits > 0) == new_labels).float().mean().item(),
            "old_capability_acc": ((old_logits > 0) == old_labels).float().mean().item(),
            "loss_before": loss_before,
            "loss_after": loss_after,
            "loss_reduction": loss_before - loss_after,
            "cost": dict(snapshot.cost),
        }
    return results
