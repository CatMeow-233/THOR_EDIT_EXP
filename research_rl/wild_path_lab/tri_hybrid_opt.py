"""FP32 adaptive optimizers and bounded historical clipping of proposed updates."""

import math
from copy import deepcopy

import torch
from torch import nn

from research_rl.optim_lab.baselines import _embedding_or_output, _special_parameter_ids


OPTIMIZER_NAMES = (
    "adamw_ref", "adagrad_baseline", "adafactor_autoclip", "came_baseline",
    "muon_adamw_autoclip", "tri_hybrid_opt",
)


def _percentile(values, percentile):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


class _CandidateOptimizer(torch.optim.Optimizer):
    """Apply a percentile cap to the global norm of the displacement candidates."""

    def __init__(
        self, params, lr, weight_decay, *, clip_percentile, clip_window, clip_warmup,
        record_update_evidence, **defaults,
    ):
        if not 0 <= clip_percentile <= 100 or not 1 <= clip_warmup <= clip_window:
            raise ValueError("Invalid AutoClip settings")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, **defaults))
        self.clip_percentile = clip_percentile
        self.clip_window = clip_window
        self.clip_warmup = clip_warmup
        self.record_update_evidence = record_update_evidence
        self.last_step_evidence = None

    @property
    def _history(self):
        # Non-parameter keys are supported by Torch state_dict. Keeping the
        # bounded history here also restores AutoClip on checkpoint resume.
        return self.state.get("candidate_norm_history", ())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        candidates = []
        rows = [] if self.record_update_evidence else None
        for group in self.param_groups:
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None or not parameter.numel():
                    continue
                if grad.layout != torch.strided or parameter.dtype != torch.float32:
                    raise ValueError("The benchmark optimizers require dense FP32 parameters and gradients")
                extra = {} if rows is not None else None
                direction, scale = self._candidate(parameter, grad, group, self.state[parameter], extra)
                candidates.append((parameter, direction, scale, group["lr"] * group["weight_decay"]))
                if rows is not None:
                    rows.append(extra)
        if not candidates:
            if rows is not None:
                self.last_step_evidence = {"active_parameters": 0, "history_size": len(self._history)}
            return loss

        # The current, unclipped norm enters the bounded history. A zero
        # candidate is a real step and can still cause pure weight decay.
        norm = math.hypot(*(direction.norm().item() * scale for _, direction, scale, _ in candidates))
        limit, factor = None, 1.0
        if math.isfinite(norm):
            history = self.state.setdefault("candidate_norm_history", [])
            history.append(norm)
            if len(history) > self.clip_window:
                del history[0]
            if len(history) >= self.clip_warmup and self.clip_percentile < 100:
                limit = _percentile(history, self.clip_percentile)
                if norm > limit and norm > 0:
                    factor = limit / norm
        # A nonfinite direction remains observable to the benchmark and
        # never pollutes AutoClip's statistics. No skip is hidden in this arm.
        for index, (parameter, direction, scale, decay) in enumerate(candidates):
            if rows is not None:
                rows[index].update(
                    shape=list(parameter.shape), decay_multiplier=1.0 - decay,
                    decay_delta_norm=parameter.norm().item() * decay,
                    candidate_delta_norm=direction.norm().item() * scale,
                    applied_candidate_delta_norm=direction.norm().item() * scale * factor,
                )
            if decay:
                parameter.mul_(1 - decay)
            parameter.add_(direction, alpha=-scale * factor)
        if rows is not None:
            storages = {
                (str(direction.device), direction.untyped_storage()._cdata): direction.untyped_storage().nbytes()
                for _, direction, _, _ in candidates
            }
            self.last_step_evidence = {
                "active_parameters": len(candidates), "history_size": len(self._history),
                "candidate_delta_norm": norm if math.isfinite(norm) else None,
                "clip_threshold": limit, "clip_factor": factor,
                "applied_candidate_delta_norm": norm * factor if math.isfinite(norm) else None,
                "simultaneous_candidate_storage_bytes": sum(storages.values()),
                "parameters": rows,
            }
        return loss


def _axis_names(matrix):
    if matrix:
        return ("second_row", "second_col"), ("trend_row", "trend_col")
    return ("second",), ("trend",)


def _matrix_shape(parameter):
    # For a convolutional kernel, the output-channel axis is the row axis
    # and the remaining kernel coordinates are columns.
    return (parameter.shape[0], math.prod(parameter.shape[1:]))


class TriHybridOpt(_CandidateOptimizer):
    """Adagrad window, smoothly forgetting second moments, and confidence damping.

    On each supported axis, S = beta2(t)*S + mean(g**2) and
    M = beta2(t)*M + 1. beta2 is 1 in the first W local steps and moves
    to the configured decay by smoothstep over the next T local steps.
    Estimate V from the axis means S/M (a normalized rank-one outer product
    for matrices and exact per-coordinate values for vectors). The numerator
    g/sqrt(V) is scaled by min(t, W)**(-1/2), giving Adagrad's cumulative
    denominator during the first W steps and a fixed scale thereafter.

    For each axis, form the mean of g/sqrt(V), track its signed EMA, and
    damp deviations from that EMA by (1 + strength*residual**2)**(-1/2).
    Row and column confidence factors multiply for matrices. No momentum
    direction is carried forward, so a zero input gradient gives a zero
    candidate, advances the local statistics, and can still cause decay.
    """

    def __init__(
        self, params, lr=0.01, weight_decay=0.01, *, adagrad_steps=4, transition_steps=12,
        beta2=0.98, confidence_beta=0.9, confidence_strength=0.25, eps=1e-8,
        clip_percentile=90.0, clip_window=32, clip_warmup=4, record_update_evidence=False,
    ):
        if adagrad_steps < 1 or transition_steps < 1 or not 0 <= beta2 <= 1:
            raise ValueError("Invalid second-moment schedule")
        if not 0 <= confidence_beta < 1 or not math.isfinite(confidence_strength) or confidence_strength < 0:
            raise ValueError("Invalid confidence settings")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        super().__init__(
            params, lr, weight_decay, clip_percentile=clip_percentile, clip_window=clip_window,
            clip_warmup=clip_warmup, record_update_evidence=record_update_evidence,
            adagrad_steps=adagrad_steps, transition_steps=transition_steps, beta2=beta2,
            confidence_beta=confidence_beta, confidence_strength=confidence_strength, eps=eps,
        )

    def _candidate(self, parameter, grad, group, state, evidence):
        matrix = grad.ndim >= 2
        work = grad.reshape(_matrix_shape(grad)) if matrix else grad
        square = work.square()
        observations = (square.mean(dim=1), square.mean(dim=0)) if matrix else (square,)
        second_names, trend_names = _axis_names(matrix)
        step = state.get("step", 0) + 1
        state["step"] = step
        progress = min(1.0, max(0.0, (step - group["adagrad_steps"]) / group["transition_steps"]))
        beta = 1 - (1 - group["beta2"]) * progress**2 * (3 - 2 * progress)
        mass = state.get("second_mass", 0.0) * beta + 1
        state["second_mass"] = mass
        second = []
        for key, sample in zip(second_names, observations, strict=True):
            if step == 1:
                state[key] = sample
            else:
                state[key].mul_(beta).add_(sample)
            second.append(state[key].div(mass))
        eps2 = group["eps"] ** 2
        if matrix:
            row, col = second
            variance = row[:, None].mul(col).div_(row.mean().clamp_min_(eps2))
        else:
            variance = second[0]
        candidate = variance.clamp_min_(eps2).rsqrt_().mul_(work)
        means = (candidate.mean(dim=1), candidate.mean(dim=0)) if matrix else (candidate,)
        factors = []
        for key, sample in zip(trend_names, means, strict=True):
            trend = state.get(key)
            if trend is None:
                trend = state[key] = torch.zeros_like(sample)
            trend.lerp_(sample, 1 - group["confidence_beta"])
            residual = sample.sub(trend)
            factors.append(residual.square_().mul_(group["confidence_strength"]).add_(1).rsqrt_())
        if evidence is not None:
            evidence.update(
                local_step=step, beta2=beta, normalization_mass=mass,
                confidence_min=math.prod(factor.min().item() for factor in factors),
                pre_confidence_norm=candidate.norm().item(),
            )
        if matrix:
            candidate.mul_(factors[0][:, None]).mul_(factors[1])
        else:
            candidate.mul_(factors[0])
        if evidence is not None:
            evidence["post_confidence_norm"] = candidate.norm().item()
        return candidate.reshape_as(parameter), group["lr"] / math.sqrt(min(step, group["adagrad_steps"]))


class _AdafactorAutoClip(_CandidateOptimizer):
    """PyTorch Adafactor's relative/RMS step and intra-tensor clip, then AutoClip."""

    def _candidate(self, parameter, grad, group, state, _evidence):
        step = state["step"] = state.get("step", 0) + 1
        one_minus_beta = step**-0.8
        eps = torch.finfo(parameter.dtype).eps
        rms = parameter.norm().item() / math.sqrt(parameter.numel())
        alpha = max(0.001, rms) * min(group["lr"], step**-0.5)
        if grad.ndim >= 2:
            row_mean = grad.norm(dim=-1, keepdim=True).square_().div_(grad.size(-1))
            col_mean = grad.norm(dim=-2, keepdim=True).square_().div_(grad.size(-2))
            if step == 1:
                state["row_var"], state["col_var"] = row_mean, col_mean
            else:
                state["row_var"].lerp_(row_mean, one_minus_beta)
                state["col_var"].lerp_(col_mean, one_minus_beta)
            row, col = state["row_var"], state["col_var"]
            variance = (row * col).div_(row.mean(dim=-2, keepdim=True).clamp_min_(eps))
        else:
            sample = grad.square()
            if step == 1:
                state["variance"] = sample
            else:
                state["variance"].lerp_(sample, one_minus_beta)
            variance = state["variance"].clone()
        direction = variance.clamp_min_(eps**2).rsqrt_().mul_(grad)
        rms_limit = max(1.0, direction.norm().item() / math.sqrt(direction.numel()))
        return direction, alpha / rms_limit


def _came_inverse_root(row, col):
    return (row / row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1) * col.rsqrt().unsqueeze(-2)


class _CAME(torch.optim.Optimizer):
    """Luo et al.'s reference CAME with full momentum and two factored moments."""

    def __init__(self, params, lr, weight_decay, record_update_evidence=False):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        self.last_step_evidence = None
        self.record_update_evidence = record_update_evidence

    @staticmethod
    def _factored_ema(state, prefix, sample, beta):
        row, col = sample.mean(dim=-1), sample.mean(dim=-2)
        row_key, col_key = prefix + "_row", prefix + "_col"
        if row_key not in state:
            state[row_key], state[col_key] = row.mul_(1 - beta), col.mul_(1 - beta)
        else:
            state[row_key].lerp_(row, 1 - beta)
            state[col_key].lerp_(col, 1 - beta)
        return _came_inverse_root(state[row_key], state[col_key])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        max_candidate_bytes = 0
        for group in self.param_groups:
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None or not parameter.numel():
                    continue
                if grad.layout != torch.strided or parameter.dtype != torch.float32:
                    raise ValueError("CAME requires dense FP32 parameters and gradients")
                state = self.state[parameter]
                if not state:
                    state.update(step=0, momentum=torch.zeros_like(parameter))
                state["step"] += 1
                state["RMS"] = parameter.norm() / math.sqrt(parameter.numel())
                squared = grad.square().add_(1e-30)
                if grad.ndim >= 2:
                    direction = self._factored_ema(state, "second", squared, 0.999).mul_(grad)
                else:
                    if "second" not in state:
                        state["second"] = squared.mul_(0.001)
                    else:
                        state["second"].lerp_(squared, 0.001)
                    direction = state["second"].rsqrt().mul_(grad)
                direction.div_((direction.norm() / math.sqrt(direction.numel())).clamp_min_(1))
                momentum = state["momentum"].lerp_(direction, 0.1)
                if grad.ndim >= 2:
                    residual = direction.sub(momentum).square_().add_(1e-16)
                    direction = self._factored_ema(state, "instability", residual, 0.9999).mul_(momentum)
                else:
                    direction = momentum.clone()
                if self.record_update_evidence:
                    max_candidate_bytes = max(max_candidate_bytes, direction.untyped_storage().nbytes())
                parameter.mul_(1 - group["lr"] * group["weight_decay"]).add_(direction, alpha=-group["lr"])
        if self.record_update_evidence:
            self.last_step_evidence = {"simultaneous_candidate_storage_bytes": max_candidate_bytes}
        return loss


def _muon_orthogonalize(direction, rank_one_probe):
    # The coefficients and five iterations follow Torch Muon. FP32 arithmetic
    # keeps the benchmark independent of CPU BF16 matrix kernel availability.
    a, b, c = 3.4445, -4.7750, 2.0315
    if rank_one_probe:
        # Only the offline shape probe uses exactly separable, constant-
        # magnitude signed gradients. Check that assumption before reducing
        # the quintic to its scalar action on the sole nonzero singular value.
        if direction.count_nonzero().item() == 0:
            return direction
        row, col = direction[:, 0], direction[0, :]
        pivot = direction[0, 0].item()
        if not pivot or not torch.equal(direction, row[:, None] * col.sign() / math.copysign(1, pivot)):
            raise ValueError("The offline Muon shortcut requires an exact rank-one signed update")
        norm = direction.norm().item()
        singular = norm / max(norm, 1e-7)
        multiplier = 1.0
        for _ in range(5):
            squared = singular**2
            scale = a + b * squared + c * squared**2
            singular *= scale
            multiplier *= scale
        return direction.mul_(multiplier / max(norm, 1e-7))
    transposed = direction.size(0) > direction.size(1)
    work = direction.T if transposed else direction
    work.div_(work.norm().clamp_min_(1e-7))
    for _ in range(5):
        gram = work @ work.T
        polynomial = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        work = torch.addmm(work, polynomial, work, beta=a)
    return work.T if transposed else work


class _MuonAdamWAutoClip(_CandidateOptimizer):
    """Muon on hidden matrices and ordinary AdamW directions elsewhere."""

    def _candidate(self, parameter, grad, group, state, _evidence):
        if group["algorithm"] == "muon":
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(parameter)
            buffer = state["momentum_buffer"].lerp_(grad, 0.05)
            direction = _muon_orthogonalize(grad.lerp(buffer, 0.95), group["rank_one_probe"])
            return direction, group["lr"] * 0.2 * math.sqrt(max(parameter.shape))
        if not state:
            state.update(step=0, exp_avg=torch.zeros_like(parameter), exp_avg_sq=torch.zeros_like(parameter))
        step = state["step"] = state["step"] + 1
        first = state["exp_avg"].lerp_(grad, 0.1)
        second = state["exp_avg_sq"].mul_(0.999).addcmul_(grad, grad, value=0.001)
        denominator = second.sqrt().div_(math.sqrt(1 - 0.999**step)).add_(1e-8)
        return first.div(denominator), group["lr"] / (1 - 0.9**step)


def _parameter_groups(source):
    if isinstance(source, nn.Module):
        source = source.named_parameters()
    if isinstance(source, dict):
        source = source.items()
    entries = list(source)
    groups = entries if entries and isinstance(entries[0], dict) else [{"params": entries}]
    result = []
    for group in groups:
        parameters = list(group["params"])
        names = group.get("param_names")
        if parameters and isinstance(parameters[0], tuple):
            names, parameters = map(list, zip(*parameters, strict=True))
        if any(parameter.dtype != torch.float32 for parameter in parameters):
            raise ValueError("All six benchmark methods require FP32 parameters")
        clean = {**group, "params": parameters}
        if names is not None:
            if len(names) != len(parameters):
                raise ValueError("Expected one name per parameter")
            clean["param_names"] = names
        result.append(clean)
    return result


def make_optimizer(
    name, params, *, lr, weight_decay=0.01, clip_percentile=90.0, clip_window=32,
    clip_warmup=4, record_update_evidence=False, muon_rank_one_probe=False, **tri_options,
):
    """Build one method. Supply a model or named parameters for Muon routing."""
    if name not in OPTIMIZER_NAMES:
        raise ValueError(f"Unknown optimizer {name!r}")
    if any(not math.isfinite(value) or value < 0 for value in (lr, weight_decay)):
        raise ValueError("Learning rate and weight decay must be finite and nonnegative")
    if tri_options and name != "tri_hybrid_opt":
        raise TypeError(f"Unused options for {name}: {sorted(tri_options)}")
    groups = _parameter_groups(params)
    if name == "adamw_ref":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, foreach=False, fused=False)
    if name == "adagrad_baseline":
        return torch.optim.Adagrad(groups, lr=lr, foreach=False, fused=False)
    if name == "came_baseline":
        return _CAME(groups, lr, weight_decay, record_update_evidence)
    clip = dict(
        clip_percentile=clip_percentile, clip_window=clip_window, clip_warmup=clip_warmup,
        record_update_evidence=record_update_evidence,
    )
    if name == "tri_hybrid_opt":
        return TriHybridOpt(groups, lr, weight_decay, **clip, **tri_options)
    if name == "adafactor_autoclip":
        return _AdafactorAutoClip(groups, lr, weight_decay, **clip)
    special_ids = _special_parameter_ids(params)
    routed = []
    for group in groups:
        names = group.get("param_names", [""] * len(group["params"]))
        by_algorithm = {"muon": [], "adamw": []}
        for label, parameter in zip(names, group["params"], strict=True):
            algorithm = "muon" if parameter.ndim == 2 and not _embedding_or_output(
                label, parameter, special_ids,
            ) else "adamw"
            by_algorithm[algorithm].append((label, parameter))
        for algorithm, entries in by_algorithm.items():
            if entries:
                labels, parameters = map(list, zip(*entries, strict=True))
                routed.append({**group, "params": parameters, "param_names": labels, "algorithm": algorithm})
    return _MuonAdamWAutoClip(routed, lr, weight_decay, rank_one_probe=muon_rank_one_probe, **clip)


def _reference_update(previous, gradients, config, history):
    """Direct Python sums for the tiny autograd fixture, independent of Torch kernels."""
    candidates, next_state = [], []
    for old, gradient in zip(previous, gradients, strict=True):
        matrix = gradient.ndim == 2
        grid = gradient.tolist() if matrix else [gradient.tolist()]
        rows, cols = len(grid), len(grid[0])
        step = old["step"] + 1
        fraction = max(0.0, min(1.0, (step - config["adagrad_steps"]) / config["transition_steps"]))
        beta = 1.0 - (1.0 - config["beta2"]) * (3 * fraction**2 - 2 * fraction**3)
        mass = beta * old["mass"] + 1
        squared = [[value**2 for value in row] for row in grid]
        row_mean = [sum(row) / cols for row in squared]
        col_mean = [sum(row[j] for row in squared) / rows for j in range(cols)]
        samples = [row_mean, col_mean] if matrix else [col_mean]
        saved = [
            [beta * a + b for a, b in zip(prior, sample, strict=True)]
            for prior, sample in zip(old["second"], samples, strict=True)
        ]
        moment_mean = sum(saved[0]) / (rows * mass)
        eps2 = config["eps"] ** 2
        variance = (
            [[(saved[0][i] / mass) * (saved[1][j] / mass) / max(eps2, moment_mean) for j in range(cols)]
             for i in range(rows)] if matrix else [[value / mass for value in saved[0]]]
        )
        normalized = [
            [grid[i][j] / math.sqrt(max(eps2, variance[i][j])) for j in range(cols)]
            for i in range(rows)
        ]
        row_direction = [sum(row) / cols for row in normalized]
        col_direction = [sum(row[j] for row in normalized) / rows for j in range(cols)]
        directions = [row_direction, col_direction] if matrix else [col_direction]
        decay = config["confidence_beta"]
        trends = [
            [decay * a + (1 - decay) * b for a, b in zip(prior, sample, strict=True)]
            for prior, sample in zip(old["trend"], directions, strict=True)
        ]
        confidence = [
            [1 / math.sqrt(1 + config["confidence_strength"] * (x - y)**2) for x, y in zip(sample, trend, strict=True)]
            for sample, trend in zip(directions, trends, strict=True)
        ]
        scale = config["lr"] / math.sqrt(min(step, config["adagrad_steps"]))
        candidate = [
            [
                normalized[i][j] * (confidence[0][i] * confidence[1][j] if matrix else confidence[0][j]) * scale
                for j in range(cols)
            ]
            for i in range(rows)
        ]
        candidates.append(candidate if matrix else candidate[0])
        next_state.append({"step": step, "mass": mass, "second": saved, "trend": trends, "beta2": beta})
    directional = [torch.tensor(values, dtype=torch.float64) for values in candidates]
    norm = math.sqrt(sum(direction.square().sum().item() for direction in directional))
    bounded = (*history, norm)[-config["clip_window"]:]
    factor = 1.0
    if len(bounded) >= config["clip_warmup"] and config["clip_percentile"] < 100 and norm:
        ordered = sorted(bounded)
        inverse_cdf = 0.0
        remaining = config["clip_percentile"] * (len(ordered) - 1) / 100
        for index, value in enumerate(ordered):
            inverse_cdf += value * max(0.0, 1 - abs(remaining - index))
        factor = min(1.0, inverse_cdf / norm)
    return directional, next_state, bounded, factor


def audit_tri_hybrid_updates(seeds=(0, 1, 2)):
    """Check real backward passes against hand calculations and optimizer forks."""
    config = dict(
        lr=0.08, weight_decay=0.2, adagrad_steps=2, transition_steps=3, beta2=0.75,
        confidence_beta=0.8, confidence_strength=0.35, eps=1e-8,
        clip_percentile=25.0, clip_window=5, clip_warmup=3,
    )
    seed_rows = []
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        matrix = nn.Parameter(torch.rand((3, 5), generator=generator) + 0.5)
        vector = nn.Parameter(torch.rand(5, generator=generator) + 0.5)
        optimizer = TriHybridOpt([matrix, vector], **config, record_update_evidence=True)
        parameters = (matrix, vector)
        initial = [parameter.detach().clone() for parameter in parameters]
        optimizer.step()
        no_grad_passed = (
            not optimizer.state and optimizer.last_step_evidence["active_parameters"] == 0
            and all(torch.equal(x, y) for x, y in zip(parameters, initial, strict=True))
        )
        history = ()
        reference = [
            {"step": 0, "mass": 0.0, "second": [[0.0] * count for count in axes],
             "trend": [[0.0] * count for count in axes]}
            for axes in ((3, 5), (5,))
        ]
        rows = []
        fork_deltas = {
            "no_confidence": 0.0, "no_forgetting": 0.0, "no_decay": 0.0, "no_clip": 0.0,
            "checkpoint_reload": 0.0, "incorrect_clip_decay": 0.0,
        }
        for index in range(8):
            optimizer.zero_grad(set_to_none=True)
            coefficients = [torch.rand(p.shape, generator=generator) - 0.15 for p in parameters]
            if index == 4:
                coefficients[0][0].mul_(-30)
                coefficients[1].mul_(-10)
            if index == 7:
                for coefficient in coefficients:
                    coefficient.zero_()
            # The coefficients determine an actual differentiable loss with
            # heterogeneous, parameter-dependent matrix/vector gradients.
            loss = sum((p.square() * slope).sum() * 0.5 for p, slope in zip(parameters, coefficients, strict=True))
            loss.backward()
            gradients = [p.grad.detach().clone() for p in parameters]
            before = [p.detach().clone() for p in parameters]
            directions, reference, history, factor = _reference_update(reference, gradients, config, history)
            decay = 1 - config["lr"] * config["weight_decay"]
            expected = [prior * decay - direction * factor for prior, direction in zip(before, directions, strict=True)]
            checkpoint = deepcopy(optimizer.state_dict())
            optimizer.step()
            error = max(
                (p.detach() - result).abs().max().item()
                for p, result in zip(parameters, expected, strict=True)
            )
            vectors = optimizer.state[vector]
            second_error = (vectors["second"].double() - torch.tensor(reference[1]["second"][0], dtype=torch.float64))
            evidence = optimizer.last_step_evidence
            rows.append(dict(
                step=index + 1, gradient_norm=math.sqrt(sum(g.square().sum().item() for g in gradients)),
                max_parameter_error=error, max_vector_moment_error=second_error.abs().max().item(),
                beta2=evidence["parameters"][0]["beta2"], reference_beta2=reference[0]["beta2"],
                mass=evidence["parameters"][0]["normalization_mass"], reference_mass=reference[0]["mass"],
                clip_factor=evidence["clip_factor"], reference_clip_factor=factor,
                confidence_min=min(row["confidence_min"] for row in evidence["parameters"]),
                decay_delta_norm=max(row["decay_delta_norm"] for row in evidence["parameters"]),
                candidate_delta_norm=evidence["candidate_delta_norm"],
                applied_candidate_delta_norm=evidence["applied_candidate_delta_norm"],
            ))
            variants = {
                "no_confidence": ("confidence_strength", 0.0),
                "no_forgetting": ("beta2", 1.0),
                "no_decay": ("weight_decay", 0.0),
                "no_clip": ("clip_percentile", 100.0),
                "checkpoint_reload": None,
            }
            for label, option in variants.items():
                branch_parameters = [nn.Parameter(prior.clone()) for prior in before]
                branch = TriHybridOpt(branch_parameters, **config)
                branch.load_state_dict(deepcopy(checkpoint))
                if option is not None:
                    key, value = option
                    if key == "clip_percentile":
                        branch.clip_percentile = value
                    else:
                        branch.param_groups[0][key] = value
                for target, grad in zip(branch_parameters, gradients, strict=True):
                    target.grad = grad.clone()
                branch.step()
                delta = max(
                    (p.detach() - q.detach()).abs().max().item()
                    for p, q in zip(parameters, branch_parameters, strict=True)
                )
                fork_deltas[label] = max(fork_deltas[label], delta)
            # Common incorrect order that clips the decay displacement too.
            fork_deltas["incorrect_clip_decay"] = max(
                fork_deltas["incorrect_clip_decay"],
                *[
                    (p.detach() - (prior - (direction + prior * (1 - decay)) * factor)).abs().max().item()
                    for p, prior, direction in zip(parameters, before, directions, strict=True)
                ],
            )
        betas = [row["beta2"] for row in rows]
        final = rows[-1]
        checks = {
            "empty_gradient": no_grad_passed,
            "explicit_zero_gradient": (
                final["gradient_norm"] == final["candidate_delta_norm"] == 0.0
                and final["decay_delta_norm"] > 0 and final["step"] == 8
            ),
            "exact_reference": all(
                row["max_parameter_error"] < 3e-7 and row["max_vector_moment_error"] < 2e-5
                and abs(row["beta2"] - row["reference_beta2"]) < 1e-12
                and abs(row["mass"] - row["reference_mass"]) < 1e-12
                and abs(row["clip_factor"] - row["reference_clip_factor"]) < 3e-7
                for row in rows
            ),
            "schedule_and_damping_active": (
                betas[:2] == [1.0, 1.0] and 1.0 > betas[2] > betas[3] > betas[4] == 0.75
                and all(beta == 0.75 for beta in betas[4:])
                and min(row["confidence_min"] for row in rows) < 0.99
            ),
            "post_clip_active": any(
                row["clip_factor"] < 0.95 and row["applied_candidate_delta_norm"] < row["candidate_delta_norm"]
                for row in rows
            ),
            "counterfactuals_differ": all(
                value > 1e-5 for label, value in fork_deltas.items() if label != "checkpoint_reload"
            ),
            "checkpoint_round_trip": fork_deltas["checkpoint_reload"] == 0.0,
        }
        seed_rows.append(dict(seed=int(seed), passed=all(checks.values()), checks=checks, forks=fork_deltas, steps=rows))
    return {"passed": bool(seed_rows) and all(row["passed"] for row in seed_rows), "seeds": seed_rows}
