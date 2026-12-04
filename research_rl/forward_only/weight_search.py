"""Equal-budget synthetic benchmark for amortized forward-only weight search."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import combinations
import json
import math
from numbers import Integral
from time import perf_counter
from types import MappingProxyType

import torch
from torch import nn

from . import guards


_LAYERS = (8, 20, 16, 4)
_BLOCKS = tuple((left + 1) * right for left, right in zip(_LAYERS, _LAYERS[1:]))
_DIM = sum(_BLOCKS)
_BUDGET = 32
_SUPPORT = 16
_QUERY = 48
_FIT_SEED = 710037
_DEV_SEEDS = (20881, 31663, 41141)
_FAMILIES = ("in_distribution", "ood_output_sign_flip", "ood_input_mix_and_label_map")
_RANDOM = "random_weight_search"
_CEM = "es_cem_from_scratch"
_MEZO = "mezo_spsa_from_scratch"
_TRAINED = "trained_weight_searcher_only"
_REFINE = "trained_weight_searcher_plus_forward_refine"
_BP = "backprop_finetune_reference"
_SETTINGS = MappingProxyType({
    _RANDOM: ((0.70,), (1.0,), (1.40,)),
    _CEM: ((0.45,), (0.80,), (1.25,)),
    _MEZO: ((0.025, 0.04), (0.08, 0.07), (0.22, 0.12)),
    _TRAINED: ((0.40,), (1.0,), (1.75,)),
    _REFINE: ((2, 0.40, 0.025, 0.04), (4, 1.0, 0.08, 0.07), (8, 1.75, 0.22, 0.12)),
    _BP: ((0.008,), (0.024,), (0.064,)),
})
_SETTING_NAMES = MappingProxyType({
    _RANDOM: ("uniform_scale",), _CEM: ("initial_std_scale",),
    _MEZO: ("learning_rate", "probe_radius"), _TRAINED: ("residual_scale",),
    _REFINE: ("initial_target_evals", "residual_scale", "learning_rate", "probe_radius"),
    _BP: ("learning_rate",),
})
_PROPOSAL_FEATURES = ("support_x", "support_y")
_PROPOSER_LAYER_KINDS = ("proposer_linear_in", "proposer_activation", "proposer_linear_out")


def _seed(*parts):
    return int(guards.fingerprint_tree(("weight_search_v1", parts))[:15], 16)


def _rng(*parts):
    return torch.Generator(device="cpu").manual_seed(_seed(*parts))


def _normal(shape, rng):
    return torch.randn(shape, dtype=torch.float32, generator=rng)


def _uniform(shape, rng):
    return 2 * torch.rand(shape, dtype=torch.float32, generator=rng) - 1


def _layer_scale(scales):
    return torch.repeat_interleave(torch.tensor(scales, dtype=torch.float32), torch.tensor(_BLOCKS))


def _scratch_radius():
    return _layer_scale(tuple(left ** -0.5 for left in _LAYERS[:-1]))


_ACTIVE_TARGET_EXECUTION = ContextVar("weight_search_target_execution", default=None)


@contextmanager
def _observe_target_execution(target, kind, expected):
    ledger = guards.ForwardBudget({kind: expected}, require_claims=False)
    with ledger:
        token = _ACTIVE_TARGET_EXECUTION.set((target, ledger, kind))
        try:
            yield ledger
        finally:
            _ACTIVE_TARGET_EXECUTION.reset(token)


def _target_network(x, weights):
    for index, block in enumerate(weights.split(_BLOCKS)):
        matrix = block.reshape(_LAYERS[index + 1], _LAYERS[index] + 1)
        x = torch.nn.functional.linear(x, matrix[:, :-1], matrix[:, -1])
        if index < len(_BLOCKS) - 1:
            x = x.tanh()
    return x


class _Target(nn.Module):
    def forward(self, x, weights):
        # The implementation itself resolves the active ledger, including through a prebound forward.
        execution = _ACTIVE_TARGET_EXECUTION.get()
        if execution is None:
            return _target_network(x, weights)
        target, ledger, kind = execution
        if self is not target:
            raise guards.AuditViolation("unexpected target instance inside target execution scope")
        return ledger.call(kind, _target_network, x, weights)


@dataclass(frozen=True)
class _Samples:
    x: torch.Tensor
    y: torch.Tensor

    def content(self):
        return (self.x, self.y)


@dataclass(frozen=True)
class _Task:
    family: str
    seed: int
    index: int
    streams: tuple[int, ...]
    teacher: torch.Tensor
    init: torch.Tensor
    support: _Samples
    query: _Samples

    def content(self):
        return (self.teacher, self.init, self.support.content(), self.query.content())


def _teacher_recipe():
    rng = _rng("teacher_family_recipe")
    base = _normal((_DIM,), rng) * _layer_scale((0.62, 0.40, 0.37))
    axes = _normal((6, _DIM), rng) * _layer_scale((0.065, 0.051, 0.074))
    return base, axes


def _canonical_teacher(recipe, family, rng):
    base, axes = recipe
    coefficient = _uniform((6,), rng)
    weights = base + coefficient @ axes
    first, middle, final = weights.split(_BLOCKS)
    if family == "ood_output_sign_flip":
        weights = torch.cat((first, middle, -final))
    elif family == "ood_input_mix_and_label_map":
        first = first.reshape(_LAYERS[1], _LAYERS[0] + 1)
        left, right = first[:, :4], first[:, 4:8]
        mixed = torch.cat(((left + right) / math.sqrt(2), (right - left) / math.sqrt(2), first[:, 8:]), dim=1)
        remapped = final.reshape(_LAYERS[-1], _LAYERS[-2] + 1)[[2, 0, 3, 1]]
        weights = torch.cat((mixed.flatten(), middle, remapped.flatten()))
    return weights


def _build_tasks(partition, roots, families, tasks_per_root, recipe):
    target = _Target()
    total = 2 * len(roots) * len(families) * tasks_per_root
    label_calls = guards.ForwardBudget({"teacher": total})
    label_calls.observe(target, kind="teacher")
    tasks = []
    with torch.no_grad(), label_calls, _observe_target_execution(target, "teacher", total):
        for root in roots:
            for family in families:
                for index in range(tasks_per_root):
                    route = (partition, root, family, index)
                    streams = tuple(_seed(*route, name) for name in ("teacher", "init", "support", "query"))
                    rngs = [torch.Generator(device="cpu").manual_seed(stream) for stream in streams]
                    teacher = _canonical_teacher(recipe, family, rngs[0])
                    init = _uniform((_DIM,), rngs[1]) * _scratch_radius()
                    samples = []
                    for rows, rng in zip((_SUPPORT, _QUERY), rngs[2:]):
                        x = _normal((rows, _LAYERS[0]), rng)
                        label_calls.record("teacher")
                        samples.append(_Samples(x, target(x, teacher)))
                    tasks.append(_Task(family, root, index, streams, teacher, init, *samples))
    return tasks, label_calls.counts["teacher"]


def _partition_record(tasks):
    support_x, query_x, support_xy, query_xy = [], [], [], []
    records = []
    for task in tasks:
        records.append({
            "seed": task.seed, "family": task.family, "task_index": task.index,
            "content_sha256": guards.fingerprint_tree(task.content()),
            "teacher_weights_sha256": guards.fingerprint_tree(task.teacher),
            "scratch_init_sha256": guards.fingerprint_tree(task.init),
            "support_sha256": guards.fingerprint_tree(task.support.content()),
            "query_sha256": guards.fingerprint_tree(task.query.content()),
        })
        for samples, inputs, pairs in (
            (task.support, support_x, support_xy), (task.query, query_x, query_xy),
        ):
            inputs.extend(guards.fingerprint_tree(x) for x in samples.x)
            pairs.extend(guards.fingerprint_tree((x, y)) for x, y in zip(samples.x, samples.y))
    for values, name in ((support_x, "S inputs"), (query_x, "Q inputs")):
        if len(values) != len(set(values)):
            raise guards.AuditViolation(f"repeated sample content within {name}")
    summary = {
        "tasks": records,
        "support_input_sha256": guards.fingerprint_tree(support_x),
        "query_input_sha256": guards.fingerprint_tree(query_x),
        "support_input_overlap": guards.check_disjoint(support_x, query_x, "support/query inputs"),
        "support_example_overlap": guards.check_disjoint(support_xy, query_xy, "support/query examples"),
    }
    content = {
        "initializations": [row["scratch_init_sha256"] for row in records],
        "tasks": [row["teacher_weights_sha256"] for row in records],
        "inputs": support_x + query_x, "examples": support_xy + query_xy,
        "rng_seeds": [stream for task in tasks for stream in task.streams],
    }
    for name, values in content.items():
        if len(values) != len(set(values)):
            raise guards.AuditViolation(f"within-partition {name} overlap")
    return summary, content


def _check_partitions(left, right, left_name, right_name):
    return {
        key: guards.check_disjoint(left[key], right[key], f"{left_name}/{right_name} {key}")
        for key in left
    }


def _reference_teacher_output(x, base_weights):
    x = x.double()
    for index, block in enumerate(base_weights.double().split(_BLOCKS)):
        matrix = block.reshape(_LAYERS[index + 1], _LAYERS[index] + 1)
        x = x @ matrix[:, :-1].T + matrix[:, -1]
        if index < 2:
            x = torch.tanh(x)
    return x


def _audit_formal_families(tasks, roots, tasks_per_root, recipe):
    """Replay the planned RNG streams and check weights and labels independently."""
    began = perf_counter()
    planned = [(seed, family, index) for seed in roots for family in _FAMILIES for index in range(tasks_per_root)]
    if len(tasks) != len(planned):
        raise guards.AuditViolation("formal teacher replay received an unexpected task count")
    input_mix = "ood_input_mix_and_label_map"
    sign_flip = "ood_output_sign_flip"
    remap = (2, 0, 3, 1)
    root_two = math.sqrt(2)
    atol, rtol = 3e-6, 2e-5
    records = []
    replay_evals = 2 * (len(planned) + sum(family == input_mix for _, family, _ in planned))
    ledger = guards.ForwardBudget({"reference_teacher": replay_evals})
    predict = ledger.wrap("reference_teacher", _reference_teacher_output)

    with guards.ZeroBackpropGuard(), ledger:
        for task, (seed, family, index) in zip(tasks, planned, strict=True):
            if (task.seed, task.family, task.index) != (seed, family, index):
                raise guards.AuditViolation("formal teacher metadata differs from the planned RNG route")
            streams = tuple(_seed("formal", seed, family, index, name) for name in ("teacher", "init", "support", "query"))
            if task.streams != streams:
                raise guards.AuditViolation("formal teacher replay RNG streams differ from the planned route")

            generator = torch.Generator(device="cpu").manual_seed(streams[0])
            mixture = torch.rand(6, generator=generator, dtype=torch.float32).mul_(2).sub_(1)
            base_weights = recipe[0] + mixture @ recipe[1]
            expected = base_weights.clone()
            first, _, final = expected.split(_BLOCKS)
            if family == sign_flip:
                final.neg_()
            elif family == input_mix:
                affine = first.reshape(_LAYERS[1], _LAYERS[0] + 1)
                left, right = affine[:, :4].clone(), affine[:, 4:8].clone()
                affine[:, :4] = (left + right) / root_two
                affine[:, 4:8] = (right - left) / root_two
                final_matrix = final.reshape(_LAYERS[-1], _LAYERS[-2] + 1)
                final_matrix.copy_(final_matrix[list(remap)])
            expected_hash = guards.fingerprint_tree(expected)
            if guards.fingerprint_tree(task.teacher) != expected_hash:
                raise guards.AuditViolation(
                    f"formal {family} teacher transformation differs from the replayed ID base"
                )

            checks = {}
            for split, samples, sample_seed, count in (
                ("support", task.support, streams[2], _SUPPORT), ("query", task.query, streams[3], _QUERY),
            ):
                sample_rng = torch.Generator(device="cpu").manual_seed(sample_seed)
                replayed_x = torch.randn((count, _LAYERS[0]), generator=sample_rng, dtype=torch.float32)
                guards.check_frozen(samples.x, guards.fingerprint_tree(replayed_x), f"formal {family} {split} replayed inputs")
                ledger.record("reference_teacher")
                id_output = predict(samples.x, base_weights)
                replayed_y = id_output
                if family == sign_flip:
                    replayed_y = -id_output
                elif family == input_mix:
                    left, right = samples.x.double().split(4, dim=-1)
                    remixed_x = torch.cat(((left - right) / root_two, (left + right) / root_two), dim=-1)
                    ledger.record("reference_teacher")
                    replayed_y = predict(remixed_x, base_weights)[:, list(remap)]
                actual_y = samples.y.double()
                if actual_y.shape != replayed_y.shape or not torch.allclose(actual_y, replayed_y, atol=atol, rtol=rtol):
                    raise guards.AuditViolation(
                        f"formal {family} {split} observations disagree with the independent teacher transformation"
                    )
                departure = float((actual_y - id_output).square().mean())
                if family != _FAMILIES[0] and departure <= 1e-8:
                    raise guards.AuditViolation(f"formal {family} {split} observations did not depart from the ID teacher")
                checks[split] = {
                    "max_abs_observation_error": float((actual_y - replayed_y).abs().max()),
                    "mse_from_untransformed_id_observations": departure,
                }
            records.append({"seed": seed, "family": family, "task_index": index,
                            "replayed_teacher_sha256": expected_hash, **checks})

    return {
        "status": "passed", "tasks_by_family": dict(Counter(row["family"] for row in records)),
        "observation_atol": atol, "observation_rtol": rtol, "tasks": records,
        "reference_forward": ledger.report(), "wall_seconds": perf_counter() - began,
    }


class _Proposer(nn.Module):
    """Map support moments to a canonical vector and 30 learned-residual proposals."""

    def __init__(self):
        super().__init__()
        features = _LAYERS[0] + 2 * _LAYERS[-1] + _LAYERS[0] * _LAYERS[-1]
        self.network = nn.Sequential(nn.Linear(features, 80), nn.Tanh(), nn.Linear(80, _DIM))
        self.register_buffer("mean_weights", torch.zeros(_DIM))
        self.register_buffer("weight_scale", torch.ones(_DIM))
        self.register_buffer("residual_offsets", torch.zeros(_BUDGET - 2, _DIM))

    def forward(self, support_x, support_y):
        count = support_x.shape[-2]
        cross = support_x.transpose(-2, -1) @ support_y / count
        features = torch.cat((
            support_x.mean(dim=-2), support_y.mean(dim=-2),
            support_y.square().mean(dim=-2), cross.flatten(start_dim=-2),
        ), dim=-1)
        center = self.mean_weights + self.weight_scale * self.network(features)
        return center, self.residual_offsets


def _observe_proposer_layers(ledger, proposer):
    for kind, layer in zip(_PROPOSER_LAYER_KINDS, proposer.network, strict=True):
        ledger.observe(layer, kind=kind)


def _fit_proposer(tasks, steps):
    start = perf_counter()
    x = torch.stack([task.support.x for task in tasks])
    y = torch.stack([task.support.y for task in tasks])
    canonical = torch.stack([task.teacher for task in tasks])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_seed("proposer_initialization", _FIT_SEED))
        proposer = _Proposer()
    init_hash = guards.fingerprint_tree(proposer.state_dict())
    proposer.mean_weights.copy_(canonical.mean(dim=0))
    proposer.weight_scale.copy_(canonical.std(dim=0, unbiased=False).clamp_min(1e-5))
    rng = _rng("fit_minibatches", _FIT_SEED)
    offsets_rng = _rng("fit_residual_offsets", _FIT_SEED)
    fit_calls = guards.ForwardBudget({"proposer_fit": steps})
    fit_calls.observe(proposer, kind="proposer_fit")
    backwards = optimizer_steps = 0
    with fit_calls, torch.enable_grad():
        optimizer = torch.optim.AdamW(proposer.parameters(), lr=0.003, weight_decay=0.005)
        for _ in range(steps):
            indices = torch.randint(len(tasks), (64,), generator=rng)
            optimizer.zero_grad(set_to_none=True)
            fit_calls.record("proposer_fit")
            prediction, _ = proposer(x[indices], y[indices])
            normalized_error = (prediction - canonical[indices]) / proposer.weight_scale
            normalized_error.square().mean().backward()
            backwards += 1
            optimizer.step()
            optimizer_steps += 1
        optimizer.zero_grad(set_to_none=True)
    calibration_calls = guards.ForwardBudget({"proposer_residual_fit": 1})
    calibration_calls.observe(proposer, kind="proposer_residual_fit")
    with calibration_calls, torch.no_grad():
        calibration_calls.record("proposer_residual_fit")
        calibrated, _ = proposer(x, y)
        residual = canonical - calibrated
        centered_residual = residual - residual.mean(dim=0)
        # Encode aggregate residual covariance in frozen offsets, without retaining fit examples.
        draws = _normal(((_BUDGET - 2) // 2, len(tasks)), offsets_rng) / math.sqrt(len(tasks))
        offsets = draws @ centered_residual
        proposer.residual_offsets.copy_(torch.stack((offsets, -offsets), dim=1).flatten(0, 1))
    proposer.requires_grad_(False).eval()
    digest = guards.fingerprint_tree(proposer.state_dict())
    return proposer, {
        "mode": "preregistered outer supervised BP fit to canonical teacher parameter vectors",
        "tasks": len(tasks), "support_examples": len(tasks) * _SUPPORT,
        "query_examples_consumed": 0, "optimizer_steps": optimizer_steps,
        "backward_calls": backwards, "fit_example_presentations": 64 * steps,
        "residual_calibration_example_presentations": len(tasks),
        "support_fit_inputs_sha256": guards.fingerprint_tree((x, y)),
        "fit_labels_sha256": guards.fingerprint_tree(canonical),
        "initial_proposer_state_sha256": init_hash, "frozen_proposer_state_sha256": digest,
        "proposer_parameters": sum(parameter.numel() for parameter in proposer.parameters()),
        "fit_calls": fit_calls.report(), "residual_calibration_calls": calibration_calls.report(),
        "wall_seconds": perf_counter() - start,
    }


@dataclass(frozen=True)
class _Candidate:
    weights: torch.Tensor
    loss: torch.Tensor
    accuracy: float
    mse: float
    sha256: str


class _SupportObjective:
    def __init__(self, target, samples, ledger, target_execution):
        self.target = target
        self.samples = samples
        self.ledger = ledger
        self.target_execution = target_execution
        self.candidates = []
        self.seen = set()
        self.best = None

    def _predict(self, weights):
        return self.target(self.samples.x, weights)

    def evaluate(self, weights, phase):
        sha256 = guards.fingerprint_tree(weights)
        if sha256 in self.seen:
            raise guards.AuditViolation(f"repeated evaluated weight vector during {phase}")
        if weights.shape != (_DIM,) or not bool(torch.isfinite(weights).all()):
            raise guards.AuditViolation(f"invalid candidate weight vector during {phase}")
        ordinal = len(self.candidates)
        with self.ledger.phase(phase), self.target_execution.phase(phase, step=ordinal):
            self.ledger.record("target")
            prediction = self._predict(weights)
        loss, mse, accuracy = _scores(prediction, self.samples.y)
        self.seen.add(sha256)
        candidate = _Candidate(weights.detach().clone(), loss, accuracy, mse, sha256)
        self.candidates.append(candidate)
        if self.best is None or candidate.mse < self.best.mse:
            self.best = candidate
        return candidate


def _scores(prediction, target):
    loss = (prediction - target).square().mean()
    mse = float(loss.detach())
    accuracy = float((prediction.argmax(dim=-1) == target.argmax(dim=-1)).float().mean())
    if not math.isfinite(mse):
        raise guards.AuditViolation("nonfinite evaluation MSE")
    return loss, mse, accuracy


def _random_search(objective, init, rng, scale):
    objective.evaluate(init, "common_init")
    radius = _scratch_radius() * scale
    for _ in range(_BUDGET - 1):
        objective.evaluate(radius * _uniform((_DIM,), rng), "uniform_sample")


def _cem_search(objective, init, rng, scale):
    initial_std = _scratch_radius() * scale
    mean, std = init, initial_std
    for generation in range(_BUDGET // 8):
        population = []
        if generation == 0:
            population.append(objective.evaluate(init, "common_init"))
        for _ in range(8 - len(population)):
            population.append(objective.evaluate(mean + std * _normal((_DIM,), rng), "cem_sample"))
        elite = torch.stack([candidate.weights for candidate in sorted(population, key=lambda item: item.mse)[:3]])
        mean = 0.25 * mean + 0.75 * elite.mean(dim=0)
        std = (0.45 * std + 0.55 * elite.std(dim=0, unbiased=False)).clamp_min(0.18 * initial_std)


def _spsa(objective, center, rng, pairs, learning_rate, radius):
    layer_step = _layer_scale((0.50, 0.55, 1.0))
    for step in range(pairs):
        direction = torch.randint(0, 2, (_DIM,), generator=rng).to(dtype=torch.float32).mul_(2).sub_(1)
        delta = radius * direction
        plus = objective.evaluate(center + delta, "spsa_plus")
        minus = objective.evaluate(center - delta, "spsa_minus")
        slope = (plus.mse - minus.mse) / (2 * radius)
        slope = max(-2.5, min(2.5, slope))
        center = center - (learning_rate / (1 + 0.10 * step)) * slope * layer_step * direction
    objective.evaluate(center, "spsa_final")


def _amortized(objective, proposer, trial_count, scale):
    features = {"support_x": objective.samples.x, "support_y": objective.samples.y}
    with objective.ledger.phase("amortized_proposal"):
        objective.ledger.record("proposer")
        center, offsets = guards.call_proposer(proposer, features, _PROPOSAL_FEATURES)
    objective.evaluate(center, "amortized_center")
    for offset in offsets[: trial_count - 1]:
        objective.evaluate(center + scale * offset, "fit_residual_proposal")


def _search(method, settings, objective, init, rng, proposer):
    if method == _RANDOM:
        _random_search(objective, init, rng, *settings)
    elif method == _CEM:
        _cem_search(objective, init, rng, *settings)
    elif method == _MEZO:
        objective.evaluate(init, "common_init")
        _spsa(objective, init, rng, (_BUDGET - 2) // 2, *settings)
    elif method == _TRAINED:
        _amortized(objective, proposer, _BUDGET - 1, *settings)
    elif method == _REFINE:
        trial_count, scale, rate, radius = settings
        _amortized(objective, proposer, trial_count, scale)
        incumbent = objective.best
        _spsa(objective, incumbent.weights, rng, (_BUDGET - 2 - trial_count) // 2, rate, radius)
        return incumbent
    else:
        raise ValueError(f"unknown forward-only search method {method}")
    return None


def _backprop_reference(settings, objective, init):
    weights = nn.Parameter(init.clone())
    optimizer = torch.optim.Adam((weights,), lr=settings[0])
    backward_calls = optimizer_steps = 0
    for step in range(_BUDGET):
        candidate = objective.evaluate(weights, "common_init" if step == 0 else "backprop_iterate")
        if step < _BUDGET - 1:
            optimizer.zero_grad(set_to_none=True)
            candidate.loss.backward()
            backward_calls += 1
            optimizer.step()
            optimizer_steps += 1
    return backward_calls, optimizer_steps


def _evaluate_query(target, samples, candidate, actual_inputs, kind, *, forward_only, proposer=None, proposer_hash=None):
    expected = {kind: 1}
    if proposer is not None:
        expected.update(proposer=0, proposer_network=0)
        expected.update(dict.fromkeys(_PROPOSER_LAYER_KINDS, 0))
    budget = guards.ForwardBudget(expected)
    budget.observe(target, kind=kind)
    tracked = [target, candidate.weights, samples.x, samples.y]
    if proposer is not None:
        budget.observe(proposer, kind="proposer")
        budget.observe(proposer.network, kind="proposer_network")
        _observe_proposer_layers(budget, proposer)
        tracked.append(proposer)
    guard = guards.ZeroBackpropGuard(*tracked) if forward_only else None
    query_hash = guards.fingerprint_tree(samples.content())
    expected_input = (guards.fingerprint_tree(samples.x), candidate.sha256)
    trace_start = len(actual_inputs)
    try:
        with (
            guard if forward_only else torch.no_grad(),
            budget,
            _observe_target_execution(target, kind, 1) as target_execution,
        ):
            budget.record(kind)
            _, mse, accuracy = _scores(target(samples.x, candidate.weights), samples.y)
            if actual_inputs[trace_start:] != [expected_input]:
                raise guards.AuditViolation("actual query input or evaluated weight fingerprint differs")
            guards.check_frozen(samples.content(), query_hash, "query samples")
            guards.check_frozen(candidate.weights, candidate.sha256, "evaluated candidate weights")
            if proposer is not None:
                guards.check_frozen(proposer.state_dict(), proposer_hash, "frozen proposer during query")
                if any(module.training for module in proposer.modules()) or any(
                    parameter.requires_grad for parameter in proposer.parameters()
                ):
                    raise guards.AuditViolation("proposer left frozen evaluation mode during query")
    except guards.AuditViolation as error:
        raise guards.AuditViolation(f"{kind}: {error}") from error
    guard_report = None if guard is None else {**guard.report(), "frozen_proposer_state_sha256": proposer_hash}
    return mse, accuracy, budget.report(), guard_report, target_execution.report()


def _run_method(method, settings, support, query, init, rng, proposer, *, refinement_diagnostic):
    start = perf_counter()
    uses_proposer = method in (_TRAINED, _REFINE)
    expected = {"target": _BUDGET - int(uses_proposer)}
    if uses_proposer:
        expected["proposer"] = 1
    search_budget = guards.ForwardBudget(expected)
    target = search_budget.observe(_Target())
    network_budget = layer_budget = proposer_hash = None
    if uses_proposer:
        search_budget.observe(proposer, kind="proposer")
        network_budget = guards.ForwardBudget({"proposer_network": 1}, require_claims=False)
        network_budget.observe(proposer.network, kind="proposer_network")
        layer_budget = guards.ForwardBudget(dict.fromkeys(_PROPOSER_LAYER_KINDS, 1), require_claims=False)
        _observe_proposer_layers(layer_budget, proposer)
        proposer_hash = guards.fingerprint_tree(proposer.state_dict())
    support_hash = guards.fingerprint_tree(support.content())
    initial_hash = guards.fingerprint_tree(init)
    features_hash = guards.fingerprint_tree(dict(zip(_PROPOSAL_FEATURES, support.content())))
    observed_target_inputs = []
    observed_proposer_inputs = []

    def trace_target(_module, inputs):
        x, weights = inputs
        if method != _BP and (torch.is_grad_enabled() or weights.requires_grad or weights.grad is not None):
            raise guards.AuditViolation("actual forward-only weight vector carried autograd state")
        observed_target_inputs.append((guards.fingerprint_tree(x), guards.fingerprint_tree(weights)))

    def trace_proposer(_module, _args, kwargs):
        observed_proposer_inputs.append(guards.fingerprint_tree(kwargs))

    backward_calls = optimizer_steps = 0
    guard_report = None
    pre_refine = None
    with target.register_forward_pre_hook(trace_target):
        with _observe_target_execution(target, "target", expected["target"]) as target_execution:
            objective = _SupportObjective(target, support, search_budget, target_execution)
            if method == _BP:
                with search_budget, torch.enable_grad():
                    backward_calls, optimizer_steps = _backprop_reference(settings, objective, init)
            else:
                guard = guards.ZeroBackpropGuard(target, *((proposer,) if uses_proposer else ()))
                with guard, search_budget:
                    if uses_proposer:
                        with layer_budget, network_budget, proposer.register_forward_pre_hook(trace_proposer, with_kwargs=True):
                            pre_refine = _search(method, settings, objective, init, rng, proposer)
                        if tuple(event.kind for event in layer_budget.events) != _PROPOSER_LAYER_KINDS:
                            raise guards.AuditViolation("actual proposer layers ran in an unexpected order")
                    else:
                        _search(method, settings, objective, init, rng, None)
                guard_report = guard.report()
        search_seconds = perf_counter() - start
        dispatch_phases = [event.phase for event in search_budget.events if event.kind == "target"]
        execution_phases = [(event.step, event.phase) for event in target_execution.events]
        if execution_phases != list(enumerate(dispatch_phases)):
            raise guards.AuditViolation("target execution must match each search dispatch and candidate ordinal")
        claimed_candidates = [candidate.sha256 for candidate in objective.candidates]
        support_x_hash = guards.fingerprint_tree(support.x)
        if observed_target_inputs != [(support_x_hash, digest) for digest in claimed_candidates]:
            raise guards.AuditViolation("actual search feature/weight content differs from candidate ledger")
        if observed_proposer_inputs != ([features_hash] if uses_proposer else []):
            raise guards.AuditViolation("actual proposer feature content differs from paired support tensors")
        if not uses_proposer and claimed_candidates[0] != initial_hash:
            raise guards.AuditViolation("actual scratch initialization differs from common initialization")
        guards.check_frozen(support.content(), support_hash, "support samples")
        guards.check_frozen(init, initial_hash, "scratch initialization")

        chosen = objective.best
        query_proposer = proposer if uses_proposer else None
        query_start = perf_counter()
        query_mse, query_accuracy, query_budget, query_guard, query_execution = _evaluate_query(
            target, query, chosen, observed_target_inputs, "query",
            forward_only=method != _BP, proposer=query_proposer, proposer_hash=proposer_hash,
        )
        query_seconds = perf_counter() - query_start
        diagnostic = None
        if refinement_diagnostic and pre_refine is not None:
            initial_query_mse, initial_query_accuracy = query_mse, query_accuracy
            diagnostic_calls = diagnostic_guard = diagnostic_execution = None
            if chosen.sha256 != pre_refine.sha256:
                (initial_query_mse, initial_query_accuracy, diagnostic_calls,
                 diagnostic_guard, diagnostic_execution) = _evaluate_query(
                    target, query, pre_refine, observed_target_inputs, "query_before_refinement",
                    forward_only=True, proposer=query_proposer, proposer_hash=proposer_hash,
                )
            diagnostic = {
                "support_mse": pre_refine.mse, "query_mse": initial_query_mse,
                "query_accuracy": initial_query_accuracy, "weights_sha256": pre_refine.sha256,
                "effective_forward_evals": int(diagnostic_calls is not None), "forward": diagnostic_calls,
                "zero_backprop": diagnostic_guard, "target_execution": diagnostic_execution,
            }

    return {
        "method": method, "status": "ok", "settings": dict(zip(_SETTING_NAMES[method], settings)),
        "support_mse": chosen.mse, "support_accuracy": chosen.accuracy,
        "query_mse": query_mse, "query_accuracy": query_accuracy,
        "weight_l2_norm": float(chosen.weights.norm()),
        "distance_l2_from_common_scratch": float((chosen.weights - init).norm()),
        "distance_l2_from_method_start": float((chosen.weights - objective.candidates[0].weights).norm()),
        "support_sha256": support_hash, "query_sha256": guards.fingerprint_tree(query.content()),
        "common_scratch_sha256": initial_hash, "actual_start_sha256": claimed_candidates[0],
        "selected_candidate_sha256": chosen.sha256,
        "actual_support_x_sha256": support_x_hash,
        "actual_query_x_sha256": observed_target_inputs[-1][0],
        "actual_proposer_features_sha256": observed_proposer_inputs,
        "candidate_sha256": claimed_candidates,
        "distinct_candidate_evals": len(objective.seen),
        "effective_search_forward_evals": sum(search_budget.counts.values()),
        "search_forward": search_budget.report(), "query_forward": query_budget,
        "search_target_execution": target_execution.report(), "query_target_execution": query_execution,
        "proposer_network_forward": None if network_budget is None else network_budget.report(),
        "proposer_network_layers_forward": None if layer_budget is None else layer_budget.report(),
        "query_zero_backprop": query_guard,
        "pre_refinement_query_diagnostic": diagnostic,
        "zero_backprop": guard_report, "backward_calls": backward_calls,
        "optimizer_steps": optimizer_steps,
        "search_seconds": search_seconds, "query_seconds": query_seconds,
        "wall_seconds": perf_counter() - start,
    }


def _trial(method, settings, task, partition, proposer):
    rng = _rng(partition, guards.fingerprint_tree(task.support.content()), method, "method_randomness")
    return _run_method(
        method, settings, task.support, task.query, task.init, rng, proposer,
        refinement_diagnostic=partition == "formal",
    )


def _choose_dev(tasks, proposer):
    start = perf_counter()
    selected = {}
    trials = {}
    for method, settings_options in _SETTINGS.items():
        candidates = []
        for settings in settings_options:
            began = perf_counter()
            rows = [_trial(method, settings, task, "dev", proposer) for task in tasks]
            candidates.append({
                "index": len(candidates), "settings": dict(zip(_SETTING_NAMES[method], settings)),
                "mean_query_mse": _mean(row["query_mse"] for row in rows),
                "mean_query_accuracy": _mean(row["query_accuracy"] for row in rows),
                "query_mse_by_task": [row["query_mse"] for row in rows],
                "effective_search_forward_evals": sum(row["effective_search_forward_evals"] for row in rows),
                "target_forward_evals": sum(row["search_forward"]["observed"]["target"] for row in rows),
                "target_execution_forward_evals": sum(row["search_target_execution"]["observed"]["target"] for row in rows),
                "target_execution_seconds": sum(row["search_target_execution"]["seconds"]["target"] for row in rows),
                "proposer_forward_evals": sum(row["search_forward"]["observed"].get("proposer", 0) for row in rows),
                "proposer_network_forward_evals": sum(
                    row["proposer_network_forward"]["observed"]["proposer_network"]
                    for row in rows if row["proposer_network_forward"] is not None
                ),
                "heldout_query_evals": sum(row["query_forward"]["observed"]["query"] for row in rows),
                "query_target_execution_seconds": sum(row["query_target_execution"]["seconds"]["query"] for row in rows),
                "backward_calls": sum(row["backward_calls"] for row in rows),
                "wall_seconds": perf_counter() - began,
            })
        winner = min(candidates, key=lambda candidate: (candidate["mean_query_mse"], candidate["index"]))
        selected[method] = settings_options[winner["index"]]
        trials[method] = {"candidates": candidates, "selected_index": winner["index"]}
    return selected, {
        "selection": "smallest mean held-out dev query MSE, with earliest option breaking ties",
        "paired_design": "fresh search state for each setting, with common dev tasks and per-method random streams",
        "candidates_per_method": 3, "tasks_per_setting": len(tasks), "methods": trials,
        "wall_seconds": perf_counter() - start,
    }


def _mean(values):
    values = tuple(values)
    return math.fsum(values) / len(values)


def _formal_rows(tasks, settings, proposer, partition):
    rows = []
    task_summaries = {}
    for task, manifest in zip(tasks, partition["tasks"], strict=True):
        results = {}
        for method, options in settings.items():
            row = _trial(method, options, task, "formal", proposer)
            if (
                row["support_sha256"] != manifest["support_sha256"]
                or row["query_sha256"] != manifest["query_sha256"]
                or row["common_scratch_sha256"] != manifest["scratch_init_sha256"]
            ):
                raise guards.AuditViolation("formal input or initialization does not match frozen task manifest")
            rows.append({
                "seed": task.seed, "family": task.family, "task_index": task.index,
                "task_content_sha256": manifest["content_sha256"], **row,
            })
            results[method] = row
        task_summaries[manifest["content_sha256"]] = results
    return rows, task_summaries


def _aggregate(rows):
    metrics = (
        "support_mse", "support_accuracy", "query_mse", "query_accuracy", "weight_l2_norm",
        "distance_l2_from_common_scratch", "distance_l2_from_method_start", "wall_seconds",
    )
    return {
        method: {
            "tasks": len(method_rows),
            **{f"mean_{key}": _mean(row[key] for row in method_rows) for key in metrics},
            "effective_search_forward_evals": sum(row["effective_search_forward_evals"] for row in method_rows),
            "heldout_query_evals": sum(row["query_forward"]["observed"]["query"] for row in method_rows),
            "pre_refine_diagnostic_evals": sum(
                (row["pre_refinement_query_diagnostic"] or {}).get("effective_forward_evals", 0)
                for row in method_rows
            ),
        }
        for method in _SETTINGS
        for method_rows in ([row for row in rows if row["method"] == method],)
    }


def _transfer_results(per_task, manifests):
    reports = {}
    for family in _FAMILIES:
        tasks = [per_task[record["content_sha256"]] for record in manifests if record["family"] == family]
        start = [task[_REFINE]["pre_refinement_query_diagnostic"]["query_mse"] for task in tasks]
        refined = [task[_REFINE]["query_mse"] for task in tasks]
        trained = [task[_TRAINED]["query_mse"] for task in tasks]
        bare = [min(task[method]["query_mse"] for method in (_RANDOM, _CEM, _MEZO)) for task in tasks]
        mezo = [task[_MEZO]["query_mse"] for task in tasks]
        paired_before = [(after, before) for after, before in zip(refined, start)]
        reports[family] = {
            "tasks": len(tasks),
            "mean_pre_refine_query_mse": _mean(start),
            "mean_refine_minus_same_start_query_mse": _mean(after - before for after, before in paired_before),
            "same_start_query_improved_tasks": sum(after < before for after, before in paired_before),
            "same_start_query_worsened_tasks": sum(after > before for after, before in paired_before),
            "same_start_query_tied_tasks": sum(after == before for after, before in paired_before),
            "same_start_rescued_to_better_than_mezo_tasks": sum(
                before > reference and after < reference for after, before, reference in zip(refined, start, mezo)
            ),
            "mean_trained_only_minus_mezo_query_mse": _mean(left - right for left, right in zip(trained, mezo)),
            "mean_refined_minus_mezo_query_mse": _mean(left - right for left, right in zip(refined, mezo)),
            "mean_trained_only_minus_best_bare_per_task_query_mse": _mean(left - right for left, right in zip(trained, bare)),
            "mean_refined_minus_best_bare_per_task_query_mse": _mean(left - right for left, right in zip(refined, bare)),
        }
    return reports


def _query_audit_summary(rows):
    principal = [row["query_zero_backprop"] for row in rows if row["query_zero_backprop"] is not None]
    diagnostics = [
        row["pre_refinement_query_diagnostic"]["zero_backprop"] for row in rows
        if row["pre_refinement_query_diagnostic"] is not None
        and row["pre_refinement_query_diagnostic"]["zero_backprop"] is not None
    ]
    return {
        "guarded_principal_evals": len(principal), "guarded_pre_refinement_evals": len(diagnostics),
        "bp_reference_evals": sum(
            row["query_forward"]["observed"]["query"] for row in rows if row["method"] == _BP
        ),
        "attempt_counts": dict(Counter(attempt for report in (*principal, *diagnostics) for attempt in report["attempts"])),
    }


def _run_weight_search(seeds, quick):
    began = perf_counter()
    root_seeds = {"fit": (_FIT_SEED,), "dev": _DEV_SEEDS, "formal": seeds}
    root_audit = {
        f"{left}/{right}": guards.check_disjoint(root_seeds[left], root_seeds[right], f"{left}/{right} root seeds")
        for left, right in combinations(root_seeds, 2)
    }
    recipe = _teacher_recipe()
    fit_started = perf_counter()
    fit_tasks, fit_teacher_calls = _build_tasks("fit", root_seeds["fit"], _FAMILIES[:1], 48 if quick else 640, recipe)
    fit_partition, fit_content = _partition_record(fit_tasks)
    proposer, fit = _fit_proposer(fit_tasks, 8 if quick else 320)
    fit["teacher_label_forward_evals"] = fit_teacher_calls
    fit["outer_wall_seconds_including_fit_data_and_audits"] = perf_counter() - fit_started

    dev_started = perf_counter()
    dev_tasks, dev_teacher_calls = _build_tasks("dev", root_seeds["dev"], _FAMILIES[:1], 1 if quick else 3, recipe)
    dev_partition, dev_content = _partition_record(dev_tasks)
    fit_dev = _check_partitions(fit_content, dev_content, "fit", "dev")
    frozen_sources = [task.content() for task in (*fit_tasks, *dev_tasks)]
    frozen_sources_hash = guards.fingerprint_tree(frozen_sources)
    selected, dev = _choose_dev(dev_tasks, proposer)
    fingerprint = fit["frozen_proposer_state_sha256"]
    guards.check_frozen(proposer.state_dict(), fingerprint, "proposer after dev")
    material = {
        "fit_and_dev_actual_task_content_sha256": frozen_sources_hash,
        "teacher_recipe_sha256": guards.fingerprint_tree(recipe),
        "frozen_proposer_state_sha256": fingerprint,
        "dev_selection_and_candidates_sha256": guards.fingerprint_tree((selected, _SETTINGS)),
    }
    dev["teacher_label_forward_evals"] = dev_teacher_calls
    dev["wall_seconds_including_dev_data_and_audits"] = perf_counter() - dev_started
    formal_started = perf_counter()
    tasks_per_root = 1 if quick else 4
    formal_tasks, formal_teacher_calls = _build_tasks("formal", seeds, _FAMILIES, tasks_per_root, recipe)
    formal_partition, formal_content = _partition_record(formal_tasks)
    fit_formal = _check_partitions(fit_content, formal_content, "fit", "formal")
    dev_formal = _check_partitions(dev_content, formal_content, "dev", "formal")
    family_replay = _audit_formal_families(formal_tasks, seeds, tasks_per_root, recipe)
    formal_material = [task.content() for task in formal_tasks]
    formal_material_hash = guards.fingerprint_tree(formal_material)
    rows, per_task = _formal_rows(formal_tasks, MappingProxyType(selected), proposer, formal_partition)
    guards.check_frozen(frozen_sources, frozen_sources_hash, "fit/dev task contents after formal")
    guards.check_frozen(recipe, material["teacher_recipe_sha256"], "teacher recipe after formal")
    guards.check_frozen((selected, _SETTINGS), material["dev_selection_and_candidates_sha256"], "method settings after formal")
    guards.check_frozen(proposer.state_dict(), fingerprint, "proposer after formal")
    guards.check_frozen(formal_material, formal_material_hash, "formal task contents after formal")
    formal_seconds = perf_counter() - formal_started

    fit_candidate_digests = set(fit_content["tasks"]) | set(fit_content["initializations"])
    for row in rows:
        if fit_candidate_digests.intersection(row["candidate_sha256"]):
            raise guards.AuditViolation("formal candidate duplicates a fit teacher or initialization")
    by_family = {
        family: _aggregate([row for row in rows if row["family"] == family]) for family in _FAMILIES
    }
    by_seed = {
        str(seed): {
            family: _aggregate([row for row in rows if row["seed"] == seed and row["family"] == family])
            for family in _FAMILIES
        }
        for seed in seeds
    }
    result = {
        "status": "ok", "device": "cpu", "cpu_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
        "quick": quick, "seeds": list(seeds), "parameter_count": _DIM,
        "layers": list(_LAYERS), "activation": "tanh on both hidden layers",
        "methods": list(_SETTINGS)[:-1], "backprop_reference": _BP,
        "budget": {
            "search_forwards_per_method_task": _BUDGET,
            "scratch_and_reference_target_evals": _BUDGET,
            "trained_proposer_evals": 1, "trained_target_evals": _BUDGET - 1,
            "trained_nested_network_evals": "1 per proposer dispatch, verified separately without charging it twice",
            "trained_nested_layer_evals": {"expected": dict.fromkeys(_PROPOSER_LAYER_KINDS, 1), "charged_to_search": False},
            "principal_query_target_evals": 1,
            "target_execution_ledger": "independently audits actual target calls and elapsed time without increasing the search budget",
            "refinement_diagnostic_query_target_evals": "1 if the selected vector changed, otherwise 0 and reuse the main metric",
            "unmetered_non_model_operations": ["random sampling", "CEM moments", "SPSA arithmetic", "best-support selection"],
            "scope": "one full proposer inference or a 16-row target support pass is one search dispatch; no equality of FLOPs claimed",
        },
        "protocol": {
            "support_rows_per_task": _SUPPORT, "query_rows_per_task": _QUERY,
            "accuracy": "argmax agreement with four continuous teacher outputs",
            "query_access": "principal results and initial refinement diagnostic evaluated after support-only selection",
            "formal_proposer_inputs": list(_PROPOSAL_FEATURES),
            "trained_hot_start": "the center and aggregate covariance offsets from a frozen support-conditioned proposer",
            "scratch_start": "same uniform-initialized full parameter vector for random, CEM, SPSA and BP on each task",
            "ood": {
                "ood_output_sign_flip": "negate the complete final affine layer",
                "ood_input_mix_and_label_map": "orthogonally mix paired input columns then permute output labels [2, 0, 3, 1]",
            },
            "fit_and_dev_families": [_FAMILIES[0]],
        },
        "fit": fit, "dev": dev, "formal_teacher_label_forward_evals": formal_teacher_calls,
        "audit": {
            "status": "passed", "root_seeds": root_seeds, "root_seed_overlap": root_audit,
            "partitions": {"fit": fit_partition, "dev": dev_partition, "formal": formal_partition},
            "between_partitions": {"fit/dev": fit_dev, "fit/formal": fit_formal, "dev/formal": dev_formal},
            "fit_teacher_or_init_candidate_overlaps": 0, "frozen": material,
            "formal_material_sha256": formal_material_hash, "formal_family_replay": family_replay,
            "guarded_formal_searches": sum(row["zero_backprop"] is not None for row in rows),
            "heldout_query": _query_audit_summary(rows),
        },
        "formal_rows": rows, "by_family": by_family, "by_seed_and_family": by_seed,
        "paired_transfer": _transfer_results(per_task, formal_partition["tasks"]),
        "formal_wall_seconds": formal_seconds,
        "limits": [
            "Results concern a 584-parameter synthetic task family and 32 full search dispatches per method.",
            "The two OOD interventions reuse the synthetic architecture and differ in mappings; real-world OOD and large models are untested.",
            "The amortized methods pay an explicit outer fit and use known canonical teacher weights during fit.",
            "Per-task best bare comparisons are retrospective diagnostics and do not represent deployable policy selection.",
        ],
        "wall_seconds": perf_counter() - began,
    }
    json.dumps(result, allow_nan=False)
    return result


def run_weight_search(seeds, device="cpu", *, quick=False):
    """Run the synthetic weight benchmark and return strictly JSON-compatible results."""
    if torch.device(device).type != "cpu":
        raise ValueError("weight search is configured for the single-thread CPU experiment")
    seeds = tuple(seeds)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) for seed in seeds):
        raise ValueError("seeds must be a nonempty iterable of integers")
    seeds = tuple(int(seed) for seed in seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("formal seeds must be unique")
    threads = torch.get_num_threads()
    if threads != 1:
        torch.set_num_threads(1)
    try:
        with torch.inference_mode(False):
            return _run_weight_search(seeds, quick)
    finally:
        if threads != 1:
            torch.set_num_threads(threads)


def _audit_self_test():
    from unittest.mock import patch

    failures = {}

    def require_rejection(name, expectation):
        try:
            run_weight_search((0,), quick=True)
        except guards.AuditViolation as error:
            if expectation not in str(error):
                raise
            failures[name] = str(error)
        else:
            raise AssertionError(f"public benchmark API accepted {name}")

    actual_predict = _SupportObjective._predict
    actual_formal_rows = _formal_rows
    armed = False

    def start_formal(*args, **kwargs):
        nonlocal armed
        armed = True
        try:
            return actual_formal_rows(*args, **kwargs)
        finally:
            armed = False

    def skip_one_forward(self, weights):
        nonlocal armed
        if armed:
            armed = False
            return torch.zeros_like(self.samples.y)
        return actual_predict(self, weights)

    with patch.dict(globals(), {"_formal_rows": start_formal}):
        with patch.object(_SupportObjective, "_predict", skip_one_forward):
            require_rejection("missing_actual_target_forward", "{'target': 31}")

    actual_build = _build_tasks
    dev_teacher = None

    def reuse_task_content(partition, *args, **kwargs):
        nonlocal dev_teacher
        tasks, calls = actual_build(partition, *args, **kwargs)
        if partition == "dev":
            dev_teacher = tasks[0].teacher.clone()
        if partition == "formal":
            tasks[0] = replace(tasks[0], teacher=dev_teacher)
        return tasks, calls

    with patch.dict(globals(), {"_build_tasks": reuse_task_content}):
        require_rejection("formal_task_content_copied_from_dev", "dev/formal tasks overlap")

    actual_teacher = _canonical_teacher
    for ood_family in _FAMILIES[1:]:
        def construct_as_id(recipe, family, rng, replaced_family=ood_family):
            return actual_teacher(recipe, _FAMILIES[0] if family == replaced_family else family, rng)

        with patch.dict(globals(), {"_canonical_teacher": construct_as_id}):
            require_rejection(f"{ood_family}_replaced_by_id", f"formal {ood_family} teacher transformation")

    def forge_observations(partition, *args, **kwargs):
        tasks, calls = actual_build(partition, *args, **kwargs)
        if partition == "formal":
            index, task = next((index, task) for index, task in enumerate(tasks) if task.family == _FAMILIES[1])
            tasks[index] = replace(task, query=replace(task.query, y=-task.query.y))
        return tasks, calls

    with patch.dict(globals(), {"_build_tasks": forge_observations}):
        require_rejection("ood_query_observations_forged", "ood_output_sign_flip query observations disagree")

    actual_proposer_forward = _Proposer.forward

    def double_network_forward(self, *args, **kwargs):
        nonlocal armed
        output = actual_proposer_forward(self, *args, **kwargs)
        if armed:
            armed = False
            actual_proposer_forward(self, *args, **kwargs)
        return output

    with patch.dict(globals(), {"_formal_rows": start_formal}):
        with patch.object(_Proposer, "forward", double_network_forward):
            require_rejection("proposer_nested_network_called_twice", "{'proposer_network': 2}")

    def repeat_prebound_network(tasks, settings, proposer, partition):
        prebound_forward = proposer.network.forward

        def call_twice(*args, **kwargs):
            output = prebound_forward(*args, **kwargs)
            prebound_forward(*args, **kwargs)
            return output

        with patch.object(proposer.network, "forward", call_twice):
            return actual_formal_rows(tasks, settings, proposer, partition)

    with patch.dict(globals(), {"_formal_rows": repeat_prebound_network}):
        require_rejection("proposer_prebound_network_called_twice", "'proposer_linear_in': 2")

    actual_query = _evaluate_query
    actual_target_forward = _Target.forward
    active_query = None

    def trace_query(target, samples, candidate, inputs, kind, **kwargs):
        nonlocal active_query
        active_query = kind if armed else None
        try:
            return actual_query(target, samples, candidate, inputs, kind, **kwargs)
        finally:
            active_query = None

    target_repeat_cases = (
        ("support", lambda weights: active_query is None and not weights.requires_grad, "{'target': 64}"),
        ("backprop_support", lambda weights: active_query is None and weights.requires_grad, "{'target': 64}"),
        ("query", lambda _weights: active_query == "query", "{'query': 2}"),
        ("pre_refinement_query", lambda _weights: active_query == "query_before_refinement", "{'query_before_refinement': 2}"),
    )

    def repeat_prebound_target(predicate):
        def invoke(self, x, weights):
            if armed and predicate(weights):
                actual_target_forward(self, x, weights)
            return actual_target_forward(self, x, weights)

        return invoke

    with patch.dict(globals(), {"_formal_rows": start_formal, "_evaluate_query": trace_query}):
        for phase, predicate, expected_error in target_repeat_cases:
            with patch.object(_Target, "forward", repeat_prebound_target(predicate)):
                require_rejection(f"prebound_target_forward_twice_{phase}", expected_error)

    def attempt_autograd_inside_query(self, x, weights):
        output = actual_target_forward(self, x, weights)
        try:
            if active_query == "query":
                output.sum().backward()
            elif active_query == "query_before_refinement":
                weights.grad = torch.ones_like(weights)
        except RuntimeError:
            # A swallowed attempt must still fail the real evaluation boundary.
            pass
        return output

    with patch.dict(globals(), {"_formal_rows": start_formal, "_evaluate_query": trace_query}):
        with patch.object(_Target, "forward", attempt_autograd_inside_query):
            require_rejection("principal_query_backward_attempt", "query: zero-backprop audit rejected: Tensor.backward")

            def trace_diagnostic_only(target, samples, candidate, inputs, kind, **kwargs):
                if kind == "query_before_refinement":
                    return trace_query(target, samples, candidate, inputs, kind, **kwargs)
                return actual_query(target, samples, candidate, inputs, kind, **kwargs)

            with patch.dict(globals(), {"_evaluate_query": trace_diagnostic_only}):
                require_rejection(
                    "pre_refinement_query_grad_write_attempt",
                    "query_before_refinement: zero-backprop audit rejected: Tensor.grad assignment",
                )
    return {"status": "passed", "rejections": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated integer seeds")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--audit-self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    if args.audit_self_test:
        result = _audit_self_test()
    else:
        seeds = tuple(int(item) for item in args.seeds.split(","))
        result = run_weight_search(seeds, quick=args.quick)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
