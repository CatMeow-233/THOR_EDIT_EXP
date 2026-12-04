"""Causal CPU step controllers for a shared, independently owned optimizer."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from research_rl.optim_lab import memory_audit
from research_rl.optim_lab.loss_predictor_opt import (
    DELTA_CLIP, DELTA_MIX, SHRINK, coefficients_sha256, controller_parameters_sha256,
)


BARE = "bare"
GLOBAL_CLIP = "global_grad_clip"
AUTOCLIP = "autoclip_ema"
LEGACY = "linear_64b_predictor"
NEURAL = "layerwise_neural_stabilizer"
METHODS = (BARE, GLOBAL_CLIP, AUTOCLIP, LEGACY, NEURAL)
FEATURES = (
    "log_gradient_rms_to_past_ema",
    "gradient_past_momentum_cosine",
    "log1p_previous_sampled_update_to_weight_rms_over_1e_3",
    "log_current_to_previous_training_loss",
)
MAX_CONTROLLER_BYTES = 2048
_HIDDEN = 8
_SAMPLE_COUNT = 8
_EMA_DECAY = torch.tensor(0.9, dtype=torch.float32).item()
_NEURAL_DEAD_ZONE = 0.1
_MODEL_SHAPES = ((_HIDDEN, len(FEATURES)), (_HIDDEN,), (1, _HIDDEN), (1,))
_HISTORICAL_RESULT = Path(__file__).resolve().parents[2] / "runs/learned_lowmem_optim/results.json"


@dataclass(frozen=True)
class NeuralFit:
    weights: tuple[torch.Tensor, ...]
    scale_config: torch.Tensor
    sha256: str
    fit_seconds: float
    fit_metrics: dict

    @property
    def parameter_bytes(self):
        return sum(weight.numel() * weight.element_size() for weight in self.weights)


@dataclass(frozen=True)
class LegacyFit:
    coefficients: torch.Tensor
    scale_config: torch.Tensor
    sha256: str
    coefficient_sha256: str
    source: str
    fit_seconds: float

    @property
    def parameter_bytes(self):
        return self.coefficients.numel() * self.coefficients.element_size()


@dataclass(frozen=True)
class StepObservation:
    scales: tuple[float, ...]
    features: torch.Tensor | None
    controller_seconds: float
    scoring_seconds: float
    engine_seconds: float
    wall_seconds: float
    layer_names: tuple
    applied_group_lrs: tuple[float, ...]


def _tensor_signature(label, tensors):
    digest = hashlib.sha256(f"next-experiments-controller-v1:{label}\0".encode())
    for tensor in tensors:
        raw = tensor.detach().contiguous()
        digest.update(f"{raw.dtype}:{tuple(raw.shape)}\0".encode())
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def _neural_scores(features, weights, scale_config):
    layer_weights, layer_bias, output_weights, output_bias = weights
    minimum, _, _, dead_zone, strength = scale_config.unbind()
    hidden = torch.tanh(F.linear(features, layer_weights, layer_bias))
    risk = torch.sigmoid(-F.linear(hidden, output_weights, output_bias).squeeze(-1))
    scores = 1.0 - strength * (1.0 - minimum) * ((risk - dead_zone) / (1.0 - dead_zone)).clamp(0.0, 1.0)
    return scores.clamp_min(minimum)


def fit_neural_stabilizer(features, target_scales, *, seed=27183, rounds=160, min_scale=0.10):
    """Fit only the caller-supplied training rows, with balanced clean/shrink error."""
    started = perf_counter()
    if isinstance(features, (tuple, list)) and len(features) and isinstance(features[0], torch.Tensor):
        features = torch.stack(features)
    x = torch.as_tensor(features, dtype=torch.float32, device="cpu").detach()
    y = torch.as_tensor(target_scales, dtype=torch.float32, device="cpu").detach()
    if x.ndim < 2 or x.shape[-1] != len(FEATURES) or x.shape[:-1] != y.shape or not y.numel():
        raise ValueError("Neural fit needs [..., 4] features and matching target scales")
    if not torch.finfo(torch.float32).tiny <= min_scale < 1 or type(rounds) is not int or rounds < 1:
        raise ValueError("Invalid fit configuration")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all() or (y < min_scale).any() or (y > 1).any():
        raise ValueError("Fit rows must be finite and target scales must be in [min_scale, 1]")
    x, y = x.reshape(-1, len(FEATURES)), y.reshape(-1)
    shrink = y < 1
    fraction = shrink.float().mean().item()
    if not 0 < fraction < 1:
        raise ValueError("Fit rows must include both unshrunk and shrunk targets")
    row_weights = torch.where(shrink, 0.5 / fraction, 0.5 / (1.0 - fraction))
    config = torch.tensor((min_scale, _EMA_DECAY, _SAMPLE_COUNT, _NEURAL_DEAD_ZONE, 1.0), dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weights = tuple(nn.Parameter(torch.empty(shape, dtype=torch.float32)) for shape in _MODEL_SHAPES)
    with torch.no_grad():
        weights[0].uniform_(-0.5, 0.5, generator=generator)
        weights[1].zero_()
        weights[2].uniform_(-1 / math.sqrt(_HIDDEN), 1 / math.sqrt(_HIDDEN), generator=generator)
        weights[3].fill_(1.0)
    optimizer = torch.optim.Adam(weights, lr=0.03, foreach=False, fused=False)
    with torch.enable_grad():
        for _ in range(rounds):
            optimizer.zero_grad(set_to_none=True)
            predictions = _neural_scores(x, weights, config)
            ((predictions - y).square() * row_weights).mean().backward()
            optimizer.step()
    frozen = tuple(weight.detach().clone() for weight in weights)
    scores = _neural_scores(x, frozen, config)
    metrics = {
        "observations": y.numel(),
        "shrink_observations": int(shrink.sum().item()),
        "scale_mae": (scores - y).abs().mean().item(),
        "balanced_scale_mse": ((scores - y).square() * row_weights).mean().item(),
        "observed_scale_min": scores.min().item(),
        "observed_scale_max": scores.max().item(),
        "rounds": rounds,
        "seed": seed,
    }
    return NeuralFit(frozen, config, _tensor_signature(NEURAL, (*frozen, config)), perf_counter() - started, metrics)


def load_legacy_predictor(path=None):
    """Load and verify the official frozen linear head, or replay its own fit entry."""
    started = perf_counter()
    path = _HISTORICAL_RESULT if path is None else Path(path)
    historical = {}
    if path.is_file():
        data = path.read_bytes()
        historical = json.loads(data)["exp_finetune_lowmem"]["fit"]
        source = f"official_frozen_result:{path.name}:sha256={hashlib.sha256(data).hexdigest()}"
    if "coefficients" in historical:
        fit = historical
    else:
        from research_rl.optim_lab.ft_experiment import fit_finetune

        fit = fit_finetune("cpu", quick=False)
        source = "replayed_optim_lab.ft_experiment.fit_finetune(cpu,quick=False)"
    coefficients = torch.tensor(fit["coefficients"], dtype=torch.float32)
    controls = (float(fit["threshold"]), SHRINK, DELTA_MIX, DELTA_CLIP, float(fit["fit_metrics"]["loss_delta_unit"]))
    coefficient_hash = coefficients_sha256(coefficients)
    digest = controller_parameters_sha256(coefficients, *controls)
    if (tuple(coefficients.shape) != (2, 8) or not torch.isfinite(coefficients).all()
            or not all(map(math.isfinite, controls)) or controls[-1] <= 0
            or fit.get("coefficient_bytes") != 64 or fit.get("coefficient_sha256") != coefficient_hash
            or fit.get("controller_sha256") != digest or historical.get("controller_sha256", digest) != digest):
        raise RuntimeError("Legacy controller differs from its official frozen fit")
    return LegacyFit(coefficients, torch.tensor(controls, dtype=torch.float64), digest, coefficient_hash,
                     source, perf_counter() - started)


def controller_fingerprint(controller):
    """Hash the currently used weights and scale/threshold configuration, bit for bit."""
    return _tensor_signature(f"{controller.method}:{controller.placement}",
                             (*controller.weights, controller.scale_config))


def verify_frozen_controller(controller, expected):
    actual = controller_fingerprint(controller)
    if actual != expected:
        raise RuntimeError("Frozen controller weights or scale configuration changed")
    return actual


def audit_controller(controller, *, limit=MAX_CONTROLLER_BYTES):
    """Scan actual backing storage reachable through controller attributes and callbacks."""
    scan = memory_audit.scan_tensor_allocations(controller, root_path="controller")
    size = scan["measured_storage_bytes"]
    parameters = sum(weight.numel() * weight.element_size() for weight in controller.weights)
    complete = scan["status"] == "ok"
    passed = complete and size <= limit
    return {
        **scan,
        "passed": passed,
        "trainable_parameter_bytes": parameters,
        "runtime_trainable_parameter_bytes": sum(weight.numel() * weight.element_size()
                                                 for weight in controller.weights if weight.requires_grad),
        "persistent_state_bytes": size,
        "auxiliary_state_bytes": size - parameters,
        "budget_bytes": limit,
    }


def _layer_indices(groups):
    names = tuple(group.get("layer", group.get("layer_name", index)) for index, group in enumerate(groups))
    layers = tuple(dict.fromkeys(names))
    indices = {name: index for index, name in enumerate(layers)}
    return layers, tuple(indices[name] for name in names)


def _momentum_for(parameter, state):
    entry = state.get(parameter, {})
    for key in ("momentum_buffer", "exp_avg", "momentum", "m"):
        buffer = entry.get(key)
        if isinstance(buffer, torch.Tensor) and buffer.shape == parameter.shape:
            return buffer
    return None


def _positive_momentum(group):
    return (group.get("momentum", 0.0) > 0 or group.get("betas", (0.0,))[0] > 0
            or group.get("algorithm") == "muon")


def _measured_coordinates(parameter, count):
    # Midpoints of evenly spaced strata keep every parameter represented.
    if parameter.numel() <= count:
        return parameter.reshape(-1).clone()
    stride = parameter.numel() // count
    start = stride // 2
    if parameter.is_contiguous():
        return parameter.view(-1)[start::stride][:count].clone()
    coordinates = torch.arange(start, start + stride * count, stride)
    return torch.take(parameter, coordinates)


def _gradient_statistics(groups, group_layers, layer_count, state, sample_count=0):
    # Columns are count, gradient energy, paired gradient energy, momentum energy, and dot product.
    statistics = [[0, 0.0, 0.0, 0.0, 0.0] for _ in range(layer_count)]
    samples = []
    for group, layer in zip(groups, group_layers, strict=True):
        row = statistics[layer]
        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is None or not gradient.numel():
                continue
            g2 = torch.linalg.vector_norm(gradient).item() ** 2
            row[0] += parameter.numel()
            row[1] += g2
            momentum = _momentum_for(parameter, state)
            if momentum is not None:
                row[2] += g2
                row[3] += torch.linalg.vector_norm(momentum).item() ** 2
                if gradient.is_contiguous() and momentum.is_contiguous() and gradient.dtype == momentum.dtype:
                    row[4] += torch.dot(gradient.view(-1), momentum.view(-1)).item()
                else:
                    row[4] += torch.einsum("...,...->", gradient, momentum.to(gradient.dtype)).item()
            if sample_count:
                samples.append((layer, parameter, _measured_coordinates(parameter, sample_count)))
    return statistics, samples


def _record_updates(history, samples, count):
    weight_energy = [0.0] * history.size(0)
    update_energy = [0.0] * history.size(0)
    for layer, parameter, before in samples:
        after = _measured_coordinates(parameter, count)
        expansion = parameter.numel() / before.numel()
        weight_energy[layer] += expansion * torch.dot(before, before).item()
        after.sub_(before)
        update_energy[layer] += expansion * torch.dot(after, after).item()
    ratios = [math.sqrt(update / max(weight, 1e-24)) for update, weight in zip(update_energy, weight_energy)]
    history[:, 1] = torch.tensor([min(ratio, 3.0) if math.isfinite(ratio) else 0.0 for ratio in ratios],
                                 dtype=torch.float32)


def _log_ratio(value, reference, epsilon, bound):
    return min(bound, max(-bound, math.log((max(value, 0.0) + epsilon) / (max(reference, 0.0) + epsilon))))


def _native_post_group(optimizer, group, lr, scale):
    if not isinstance(optimizer, torch.optim.Adafactor) or scale == 1.0:
        return lr * scale, group.get("weight_decay")
    caps = set()
    for parameter in group["params"]:
        if parameter.grad is not None:
            previous = optimizer.state.get(parameter, {}).get("step")
            step = 1.0 if previous is None else previous.item() + 1.0
            caps.add(min(lr, step**-0.5))
    if len(caps) > 1:
        raise RuntimeError("Adafactor post scale needs a common capped LR within a parameter group")
    applied = next(iter(caps), lr) * scale
    decay = group["weight_decay"] * lr * scale / applied if applied else group["weight_decay"]
    return applied, decay


class Stabilizer:
    """Own frozen weights and FP32 histories. Missing first moments give cosine zero.

    ``legacy_shrink`` is a deployment setting for the shared-engine comparison.
    It defaults to the setting from the old optimizer's frozen controller.
    """

    def __init__(self, method, *, fitted=None, placement="post", clip_max_norm=1.0,
                 autoclip_threshold=2.0, autoclip_min_scale=1e-6, neural_strength=1.0, legacy_shrink=SHRINK):
        if method not in METHODS or placement not in ("pre", "post") or (placement == "pre" and method != NEURAL):
            raise ValueError("Unknown method or unsupported controller placement")
        self.method = method
        self.placement = placement
        self.weights = ()
        self._layer_names = None
        self._history = None
        self._loss_history = None
        self._global_history = None
        self.runtime_fingerprint_checks = 0
        if method == NEURAL and isinstance(fitted, NeuralFit):
            if not 0 <= neural_strength <= 1:
                raise ValueError("neural_strength must be between zero and one")
            if _tensor_signature(NEURAL, (*fitted.weights, fitted.scale_config)) != fitted.sha256:
                raise RuntimeError("Fitted neural weights or scale configuration changed")
            self.weights = tuple(value.detach().clone() for value in fitted.weights)
            self.scale_config = fitted.scale_config.detach().clone()
            self.scale_config[-1] = neural_strength
        elif method == LEGACY and isinstance(fitted, LegacyFit):
            if not 0 < legacy_shrink <= 1:
                raise ValueError("Legacy deployment shrink must be in (0, 1]")
            if controller_parameters_sha256(fitted.coefficients, *fitted.scale_config.tolist()) != fitted.sha256:
                raise RuntimeError("Fitted legacy weights or scale configuration changed")
            self.weights = (fitted.coefficients.detach().clone(),)
            self.scale_config = fitted.scale_config.detach().clone()
            self.scale_config[1] = legacy_shrink
        elif method in (NEURAL, LEGACY) or fitted is not None:
            raise ValueError("Supply the fitted controller corresponding to the chosen method")
        elif method == GLOBAL_CLIP:
            if not torch.finfo(torch.float32).tiny <= clip_max_norm <= torch.finfo(torch.float32).max:
                raise ValueError("clip_max_norm must be finite and positive")
            self.scale_config = torch.tensor((clip_max_norm,), dtype=torch.float32)
        elif method == AUTOCLIP:
            # Past gradient RMS EMA decay and anomaly threshold (in historical RMS units).
            fp32 = torch.finfo(torch.float32)
            if not (fp32.tiny <= autoclip_threshold <= fp32.max and fp32.tiny <= autoclip_min_scale <= 1):
                raise ValueError("AutoClip needs a positive threshold and min scale in (0, 1]")
            self.scale_config = torch.tensor((_EMA_DECAY, autoclip_threshold, autoclip_min_scale), dtype=torch.float32)
        else:
            self.scale_config = torch.empty(0, dtype=torch.float32)
        self.expected_fingerprint = controller_fingerprint(self)
        self._enforce_budget()

    def audit(self):
        return audit_controller(self)

    def _enforce_budget(self):
        if not self.audit()["passed"]:
            raise RuntimeError("Controller backing storage exceeds the budget or cannot be audited")

    def _init_history(self, layers, *, features):
        if self._layer_names is not None:
            if layers != self._layer_names:
                raise ValueError("Layer grouping changed during the controller trajectory")
            return
        self._layer_names = layers
        if features:
            self._history = torch.zeros((len(layers), 2), dtype=torch.float32)
            self._history[:, 0].fill_(float("nan"))
            self._loss_history = torch.full((), float("nan"), dtype=torch.float32)
        else:
            size = 3 if self.method == LEGACY else 1
            self._global_history = torch.full((size,), float("nan"), dtype=torch.float32)
        self._enforce_budget()

    def _features(self, statistics, loss, decay):
        rows = []
        previous_loss = self._loss_history.item()
        if math.isnan(previous_loss):
            previous_loss = loss
        loss_change = _log_ratio(loss, previous_loss, 1e-9, 4.0) if math.isfinite(loss) else 0.0
        next_rms = []
        for (count, gradient, paired_gradient, momentum, dot), (reference, last_update) in zip(
                statistics, self._history.tolist(), strict=True):
            rms = math.sqrt(gradient / max(count, 1))
            valid = count > 0 and math.isfinite(rms)
            if math.isnan(reference) and valid:
                reference = rms
            cosine = dot / math.sqrt(paired_gradient * momentum) if paired_gradient > 0 and momentum > 0 else 0.0
            rows.append((_log_ratio(rms, reference, 1e-12, 8.0) if valid else 0.0,
                         min(1.0, max(-1.0, cosine)) if math.isfinite(cosine) else 0.0,
                         min(8.0, math.log1p(last_update / 1e-3)), loss_change))
            next_rms.append(decay * reference + (1.0 - decay) * rms if valid else reference)
        self._history[:, 0] = torch.tensor(next_rms, dtype=torch.float32)
        if math.isfinite(loss):
            self._loss_history.fill_(loss)
        return torch.tensor(rows, dtype=torch.float32)

    def _autoclip_scales(self, statistics):
        decay, threshold, minimum = self.scale_config.tolist()
        count = sum(row[0] for row in statistics)
        gradient_energy = sum(row[1] for row in statistics)
        rms = math.sqrt(gradient_energy / max(count, 1))
        if not count or not math.isfinite(rms):
            return 1.0, 1.0
        reference = self._global_history[0].item()
        if math.isnan(reference):
            reference = rms
        gradient_scale = min(1.0, threshold * reference / rms) if rms > 0.0 else 1.0
        self._global_history[0] = decay * reference + (1.0 - decay) * rms
        return gradient_scale, max(gradient_scale, minimum)

    def _legacy_scale(self, statistics, loss, lr):
        count, grad2, _, momentum2, dot = (sum(column) for column in zip(*statistics, strict=True))
        rms = math.sqrt(grad2 / max(count, 1))
        if not count or not math.isfinite(rms):
            return 1.0
        reference = self._global_history[0].item()
        if math.isnan(reference):
            reference = rms
        moment = math.sqrt(momentum2 / max(count, 1))
        cosine = (dot / max(count, 1)) / max(rms * moment, 1e-24)
        if not all(map(math.isfinite, (moment, cosine, loss))):
            return 1.0
        loss_ema, previous_loss = (loss if math.isnan(value) else value for value in self._global_history[1:].tolist())
        log_lr = min(8.0, max(-8.0, math.log(max(lr, 1e-12) / 0.003)))
        grad_ratio = _log_ratio(rms, reference, 1e-12, 12.0)
        row = (grad_ratio, _log_ratio(moment, reference, 1e-12, 12.0), cosine, log_lr,
               math.log((loss + 1e-9) / (loss_ema + 1e-9)), math.log((loss + 1e-9) / (previous_loss + 1e-9)),
               grad_ratio * log_lr, 1.0)
        self._global_history.copy_(torch.tensor((0.9 * reference + 0.1 * rms, 0.9 * loss_ema + 0.1 * loss, loss),
                                               dtype=torch.float32))
        delta, risk = (self.weights[0] @ torch.tensor(row, dtype=torch.float32)).tolist()
        threshold, shrink, mix, clip, _ = self.scale_config.tolist()
        return shrink if risk + mix * min(clip, max(-clip, delta)) >= threshold else 1.0

    @torch.no_grad()
    def step(self, optimizer, loss, *, collect=False, lr=None):
        """Apply one optimizer step using its prepared groups or an explicit base LR."""
        started = perf_counter()
        if collect and self.method not in (BARE, NEURAL):
            raise ValueError("Feature collection is supported for bare and neural only")
        group_lr_override = lr
        if lr is not None and hasattr(optimizer, "prepare"):
            optimizer.prepare(lr)
            group_lr_override = None
        groups, state = optimizer.param_groups, optimizer.state
        layers, group_layers = _layer_indices(groups)
        features, samples, sample_count = None, [], 0
        scores = (1.0,) * len(layers)
        score_seconds = 0.0
        verify_frozen_controller(self, self.expected_fingerprint)
        self.runtime_fingerprint_checks += 1
        if self.placement == "pre":
            hybrid = hasattr(optimizer, "adamw") and hasattr(optimizer, "matrix_parameters")
            if not hybrid and not all(_positive_momentum(group) for group in groups):
                raise ValueError("Pre placement requires a momentum-capable engine")

        if self.method == GLOBAL_CLIP:
            score_started = perf_counter()
            parameters = [parameter for group in groups for parameter in group["params"]]
            clip_norm = self.scale_config[0].item()
            norm = torch.nn.utils.clip_grad_norm_(parameters, clip_norm).item()
            scale = min(1.0, clip_norm / (norm + 1e-6)) if not math.isnan(norm) else 1.0
            scores = (scale,) * len(layers)
            score_seconds = perf_counter() - score_started
        elif self.method != BARE or collect:
            uses_features = collect or self.method == NEURAL
            self._init_history(layers, features=uses_features)
            if self.method == NEURAL:
                decay, count_as_float = self.scale_config[1:3].tolist()
                sample_count = int(count_as_float)
            elif collect:
                decay = _EMA_DECAY
                sample_count = _SAMPLE_COUNT
            gradient_state = {} if self.method == AUTOCLIP else state
            statistics, samples = _gradient_statistics(groups, group_layers, len(layers), gradient_state, sample_count)
            loss_value = float(loss) if self.method != AUTOCLIP else 0.0
            if uses_features:
                features = self._features(statistics, loss_value, decay)
            score_started = perf_counter()
            if self.method == NEURAL:
                scores = tuple(_neural_scores(features, self.weights, self.scale_config).tolist())
            elif self.method == AUTOCLIP:
                gradient_scale, update_scale = self._autoclip_scales(statistics)
                if gradient_scale < 1.0:
                    gradients = [parameter.grad for group in groups for parameter in group["params"]
                                 if parameter.grad is not None]
                    torch._foreach_mul_(gradients, gradient_scale)
                scores = (update_scale,) * len(layers)
            elif self.method == LEGACY:
                if lr is None:
                    counts = [sum(parameter.numel() for parameter in group["params"]) for group in groups]
                    lr_for_scores = sum(group["lr"] * count for group, count in zip(groups, counts, strict=True)) / sum(counts)
                else:
                    lr_for_scores = lr
                scores = (self._legacy_scale(statistics, loss_value, lr_for_scores),) * len(layers)
            score_seconds = perf_counter() - score_started

        if self.placement == "pre":
            for group, layer in zip(groups, group_layers, strict=True):
                if scores[layer] != 1.0:
                    grads = [parameter.grad for parameter in group["params"] if parameter.grad is not None]
                    if grads:
                        torch._foreach_mul_(grads, scores[layer])
        post_scale = self.placement == "post" and self.method in (AUTOCLIP, LEGACY, NEURAL)
        scale_by_group = tuple(scores[layer] if post_scale else 1.0 for layer in group_layers)

        original = tuple((group["lr"], group.get("weight_decay")) for group in groups)
        settings = tuple(_native_post_group(optimizer, group, base_lr if group_lr_override is None else group_lr_override,
                                            scale)
                         for group, (base_lr, _), scale in zip(groups, original, scale_by_group, strict=True))
        applied = tuple(item[0] for item in settings)
        try:
            for group, (applied_lr, decay) in zip(groups, settings, strict=True):
                group["lr"] = applied_lr
                if decay is not None:
                    group["weight_decay"] = decay
            engine_started = perf_counter()
            optimizer.step()
            engine_seconds = perf_counter() - engine_started
        finally:
            for group, (base_lr, decay) in zip(groups, original, strict=True):
                group["lr"] = base_lr
                if decay is not None:
                    group["weight_decay"] = decay

        if samples:
            _record_updates(self._history, samples, sample_count)
        elapsed = perf_counter() - started
        return StepObservation(scores, features if collect else None, elapsed - engine_seconds,
                               score_seconds, engine_seconds, elapsed, layers, applied)


def run_controller_regression():
    """Probe step mechanics, frozen-byte rejection, and recursive storage false negatives."""
    started = perf_counter()
    rows = torch.tensor(((0.0, 0.0, 0.0, 0.0), (0.1, 0.0, 0.0, 0.0),
                         (3.0, 0.0, 0.0, 0.0), (4.0, 0.0, 0.0, 0.0)))
    fitted = fit_neural_stabilizer(rows, (1.0, 1.0, 0.15, 0.15), rounds=80)
    legacy = load_legacy_predictor()

    def trial(controller):
        parameter = nn.Parameter(torch.tensor((1.0, 2.0)))
        optimizer = torch.optim.SGD([{"params": [parameter], "layer": "a"}], lr=0.001, momentum=0.9)
        parameter.grad = torch.tensor((0.5, -1.0))
        first = controller.step(optimizer, torch.tensor(2.0), collect=controller.method in (BARE, NEURAL))
        first_weight = parameter.detach().clone()
        parameter.grad = torch.tensor((10.0, -20.0))
        second = controller.step(optimizer, torch.tensor(3.0), collect=controller.method in (BARE, NEURAL))
        return parameter, optimizer, first, second, first_weight

    bare, base_optimizer, first, second, first_weight = trial(Stabilizer(BARE))
    post_controller = Stabilizer(NEURAL, fitted=fitted)
    post, post_optimizer, _, post_observation, post_weight = trial(post_controller)
    pre, pre_optimizer, pre_first, pre_observation, _ = trial(Stabilizer(NEURAL, fitted=fitted, placement="pre"))
    clip, _, _, clipped, _ = trial(Stabilizer(GLOBAL_CLIP, clip_max_norm=1.0))
    ema, _, ema_first, ema_second, _ = trial(Stabilizer(AUTOCLIP))
    _, _, _, legacy_observation, _ = trial(Stabilizer(LEGACY, fitted=legacy))

    bare_momentum = base_optimizer.state[bare]["momentum_buffer"]
    post_momentum = post_optimizer.state[post]["momentum_buffer"]
    pre_momentum = pre_optimizer.state[pre]["momentum_buffer"]
    expected_post_weight = post_weight.add(bare_momentum, alpha=-0.001 * post_observation.scales[0])
    expected_pre_momentum = torch.tensor((0.5, -1.0)).mul(pre_first.scales[0]).mul_(0.9).add_(
        torch.tensor((10.0, -20.0)), alpha=pre_observation.scales[0],
    )
    update_ratio = (first_weight - torch.tensor((1.0, 2.0))).norm() / math.sqrt(5.0)

    factor = nn.Parameter(torch.tensor((1.0, 2.0)))
    factor_opt = torch.optim.Adafactor([factor], lr=1.5, weight_decay=0.0, foreach=False)
    factor_controller = Stabilizer(NEURAL, fitted=fitted)
    factor.grad = torch.ones_like(factor)
    factor_first = factor_controller.step(factor_opt, 2.0, collect=True)
    factor.grad.mul_(10.0)
    factor_second = factor_controller.step(factor_opt, 2.0, collect=True)
    try:
        Stabilizer(NEURAL, fitted=fitted, placement="pre").step(factor_opt, 2.0)
    except ValueError:
        factor_pre_rejected = True
    else:
        factor_pre_rejected = False

    def rejects_bit_flip(controller, tensor):
        expected = controller_fingerprint(controller)
        tensor.view(-1).view(torch.uint8)[0].bitwise_xor_(1)
        try:
            verify_frozen_controller(controller, expected)
        except RuntimeError:
            pass
        else:
            return False
        try:
            controller.step(base_optimizer, 2.0)
        except RuntimeError as error:
            return "Frozen controller" in str(error)
        return False

    probe = Stabilizer(NEURAL, fitted=fitted)
    bit_flips = {"neural_weight": rejects_bit_flip(probe, probe.weights[0])}
    probe = Stabilizer(NEURAL, fitted=fitted)
    bit_flips["neural_scale"] = rejects_bit_flip(probe, probe.scale_config)
    probe = Stabilizer(LEGACY, fitted=legacy)
    bit_flips["legacy_threshold"] = rejects_bit_flip(probe, probe.scale_config)
    probe = Stabilizer(LEGACY, fitted=legacy)
    bit_flips["legacy_weight"] = rejects_bit_flip(probe, probe.weights[0])

    native_audit = post_controller.audit()
    post_controller.weights[0].requires_grad_(True)
    post_controller.weights[0].grad = torch.zeros_like(post_controller.weights[0])
    gradient_audit = post_controller.audit()
    shadow = torch.zeros(1024, dtype=torch.float32)[:1]
    post_controller._private_probe = lambda: shadow
    shadow_audit = post_controller.audit()

    checks = {
        "true_global_clip": math.isclose(clip.grad.norm().item(), 1.0, rel_tol=1e-6)
        and math.isclose(clipped.scales[0], 1.0 / (math.sqrt(500.0) + 1e-6), rel_tol=1e-6),
        "autoclip_past_ema": ema_first.scales == (1.0,) and math.isclose(ema_second.scales[0], 0.1, rel_tol=1e-6)
        and torch.allclose(ema.grad, bare.grad * 0.1, atol=1e-6),
        "legacy_64b": legacy.parameter_bytes == 64 and legacy_observation.scales in ((1.0,), (SHRINK,)),
        "causal_features": torch.equal(first.features, torch.zeros_like(first.features))
        and torch.allclose(second.features[0], torch.tensor((math.log(20.0), 1.0,
            math.log1p(update_ratio.item() / 1e-3), math.log(1.5))), atol=2e-6),
        "neural_post_preserves_momentum": 0.0 < post_observation.scales[0] < 1.0
        and torch.equal(post_momentum, bare_momentum) and torch.equal(post, expected_post_weight)
        and torch.equal(post.grad, bare.grad) and post_optimizer.param_groups[0]["lr"] == 0.001,
        "neural_pre_changes_momentum": torch.allclose(pre_momentum, expected_pre_momentum, atol=1e-7)
        and not torch.equal(pre_momentum, post_momentum),
        "adafactor_caps_before_scaling_and_has_no_cosine": factor_first.features[0, 1].item() == 0.0
        and factor_second.features[0, 1].item() == 0.0 and factor_pre_rejected
        and math.isclose(factor_second.applied_group_lrs[0], 2**-0.5 * factor_second.scales[0]),
        "full_backing_storage_and_private_closure_detected": not shadow_audit["passed"]
        and shadow_audit["persistent_state_bytes"] - gradient_audit["persistent_state_bytes"] == 4096,
        "materialized_weight_gradient_detected": gradient_audit["persistent_state_bytes"]
        - native_audit["persistent_state_bytes"] == post_controller.weights[0].numel() * 4,
        "fit_stayed_under_budget": native_audit["passed"] and native_audit["trainable_parameter_bytes"] == 196,
        "one_bit_changes_rejected": all(bit_flips.values()),
    }
    return {"passed": all(checks.values()), "checks": checks, "bit_flip_cases": bit_flips,
            "neural_runtime_bytes": native_audit["persistent_state_bytes"],
            "negative_shadow_bytes": shadow_audit["persistent_state_bytes"],
            "legacy_sha256": legacy.sha256, "elapsed_seconds": perf_counter() - started}
