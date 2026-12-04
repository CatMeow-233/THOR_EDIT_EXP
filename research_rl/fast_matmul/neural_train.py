"""Budgeted float64 tensor fitting and exact projection of random factors."""

import math
from fractions import Fraction
from time import perf_counter

import torch

from .exact_verifier import verify_exact
from .tensor_ops import target_tensor


_METHODS = {
    "continuous_sgd_r7": (7, False, False),
    "discrete_neural_strassennet": (7, True, False),
    "continuous_prune_8to7": (7, False, True),
    "continuous_sgd_r23": (23, False, False),
    "discrete_neural_r23": (23, True, False),
}
_FACTOR_NAMES = ("U", "V", "W")
_DENOMINATORS = (1, 2, 3, 4, 8, 16)
_COEFFICIENT_CAP = 1000
_LOW_MSE = 1e-8
_EXTREME_COEFFICIENT = 10.0
_EXTREME_CANCELLATION = 10.0
_NUM_CHECKPOINTS = 8


def _predict(factors, shape):
    u, v, w = factors
    uv = (u.unsqueeze(2) * v.unsqueeze(1)).flatten(1)
    return (uv.T @ w).reshape(shape)


def _ternary_ste(latent, temperature):
    hard = torch.where(latent.abs() >= 0.5, latent.sign(), 0.0)
    soft = torch.sigmoid((latent - 0.5) / temperature)
    soft = soft - torch.sigmoid((-latent - 0.5) / temperature)
    return hard + (soft - soft.detach())


def _adam_step(factors, moments, step, learning_rate):
    beta1, beta2 = 0.9, 0.999
    step_size = learning_rate / (1.0 - beta1**step)
    variance_scale = math.sqrt(1.0 - beta2**step)
    with torch.no_grad():
        for factor, (mean, variance) in zip(factors, moments):
            gradient = factor.grad
            mean.lerp_(gradient, 1.0 - beta1)
            variance.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
            denominator = variance.sqrt().div_(variance_scale).add_(1e-8)
            factor.addcdiv_(mean, denominator, value=-step_size)
            factor.grad = None


def _moments(factors):
    return [(torch.zeros_like(factor), torch.zeros_like(factor)) for factor in factors]


def _row_norms(factors):
    return torch.stack([torch.linalg.vector_norm(factor, dim=1) for factor in factors])


def _balanced(factors, norms):
    active = (norms > 0).all(dim=0)
    safe_norms = torch.where(active, norms, 1.0)
    geometric_mean = safe_norms.log().mean(dim=0).exp()
    return tuple(
        torch.where(active[:, None], (factor / norm[:, None]) * geometric_mean[:, None], 0.0)
        for factor, norm in zip(factors, safe_norms)
    )


def _max_coefficient(factors):
    return float(torch.stack([factor.abs().max() for factor in factors]).max())


def _diagnostics(factors, target, target_l1):
    norms = _row_norms(factors)
    raw_max = _max_coefficient(factors)
    balanced_max = _max_coefficient(_balanced(factors, norms))
    term_l1 = torch.stack([factor.abs().sum(dim=1) for factor in factors]).prod(dim=0)
    sum_term_l1 = float(term_l1.sum())
    reconstruction_l1 = float(_predict(factors, target.shape).abs().sum())
    # For every tensor entry, (sum of magnitudes - magnitude of sum) / 2 is
    # the mass canceled by contributions of the opposite sign.
    if math.isfinite(sum_term_l1) and math.isfinite(reconstruction_l1):
        canceled_mass = max(0.0, (sum_term_l1 - reconstruction_l1) / 2.0)
        cancellation = canceled_mass / target_l1
    else:
        cancellation = None
    return {
        "max_raw_coefficient": raw_max if math.isfinite(raw_max) else None,
        "max_balanced_coefficient": balanced_max if math.isfinite(balanced_max) else None,
        "sum_term_l1": sum_term_l1 if math.isfinite(sum_term_l1) else None,
        "reconstruction_l1": reconstruction_l1 if math.isfinite(reconstruction_l1) else None,
        "canceled_l1_over_target_l1": cancellation,
        "extreme_raw_coefficient": raw_max >= _EXTREME_COEFFICIENT,
        "extreme_balanced_coefficient": balanced_max >= _EXTREME_COEFFICIENT,
        "extreme_cancellation": cancellation is not None and cancellation >= _EXTREME_CANCELLATION,
    }


def _project(factors, shape, denominator):
    rounded = tuple((factor * denominator).round().tolist() for factor in factors)
    active_rows = [row for row in zip(*rounded) if all(any(vector) for vector in row)]
    if not active_rows:
        return None, "zero_projection"
    limit = denominator * _COEFFICIENT_CAP
    if any(not math.isfinite(value) or abs(value) > limit
           for row in active_rows for vector in row for value in vector):
        return None, "coefficient_cap"
    field = "Z"
    candidate = {"shape": list(shape), "field": field, **{name: [] for name in _FACTOR_NAMES}}
    for row in active_rows:
        for name, vector in zip(_FACTOR_NAMES, row):
            coefficients = []
            for value in vector:
                fraction = Fraction(int(value), denominator)
                if fraction.denominator == 1:
                    coefficients.append(fraction.numerator)
                else:
                    coefficients.append(str(fraction))
                    field = "Q"
            candidate[name].append(coefficients)
    candidate["field"] = field
    return candidate, None


class _ProjectionChecks:
    def __init__(self, shape, target_rank, deadline):
        self.shape = shape
        self.target_rank = target_rank
        self.deadline = deadline
        self.seen = set()
        self.report = {
            "algorithm": None,
            "exact_count": 0,
            "exact_attempts": 0,
            "exact_failures": 0,
            "exact_wall_overruns": 0,
            "rounding_attempts": 0,
            "rounding_successes": 0,
            "rounding_failures": 0,
            "rounding_duplicates": 0,
            "rounding_zero_projections": 0,
            "rounding_coefficient_cap_rejections": 0,
            "rounding_wall_skips": 0,
            "best_rounding": None,
            "exact_verification": None,
            "exact_verification_s": 0.0,
        }

    def check(self, factors, discrete, step, attempt_limit):
        if perf_counter() >= self.deadline:
            return
        report = self.report
        scales = {"raw": factors}
        if not discrete:
            scales["balanced"] = _balanced(factors, _row_norms(factors))
        for denominator in (1,) if discrete else _DENOMINATORS:
            for scale, values in scales.items():
                if perf_counter() >= self.deadline or report["rounding_attempts"] >= attempt_limit:
                    return
                report["rounding_attempts"] += 1
                candidate, error = _project(values, self.shape, denominator)
                if error:
                    report["rounding_failures"] += 1
                    counter = ("rounding_zero_projections" if error == "zero_projection"
                               else "rounding_coefficient_cap_rejections")
                    report[counter] += 1
                    continue
                key = tuple(tuple(tuple(row) for row in candidate[name]) for name in _FACTOR_NAMES)
                if key in self.seen:
                    report["rounding_duplicates"] += 1
                    continue
                if perf_counter() >= self.deadline:
                    report["rounding_wall_skips"] += 1
                    return
                self.seen.add(key)
                report["exact_attempts"] += 1
                verify_started = perf_counter()
                verification = verify_exact(candidate, coefficient_cap=_COEFFICIENT_CAP)
                verify_finished = perf_counter()
                report["exact_verification_s"] += verify_finished - verify_started
                if verify_finished >= self.deadline:
                    report["exact_wall_overruns"] += 1
                    report["rounding_wall_skips"] += 1
                    return
                tensor_error = verification.get("tensor_error")
                if tensor_error is not None:
                    mismatch_count = tensor_error["mismatch_count"]
                    best = report["best_rounding"]
                    if best is None or mismatch_count < best["mismatch_count"]:
                        report["best_rounding"] = {
                            "step": step,
                            "scale": scale,
                            "denominator": denominator,
                            "mismatch_count": mismatch_count,
                            "max_abs_error": tensor_error["max_abs_error"],
                        }
                if verification["pass"] and verification["rank"] <= self.target_rank:
                    report["algorithm"] = candidate
                    report["exact_verification"] = verification
                    report["exact_count"] += 1
                    report["rounding_successes"] += 1
                    return
                report["exact_failures"] += 1
                report["rounding_failures"] += 1


@torch.inference_mode(False)
@torch.enable_grad()
def train(shape, method, seed, *, budget_steps, time_limit_s) -> dict:
    """Fit a full multiplication tensor and return JSON-safe training evidence.

    The step budget caps both optimizer updates and rounding attempts. Exact
    verifications are a subset of rounding attempts. Wall time covers setup,
    training, diagnostics and verification, with checks between atomic operations.
    Any verifier result completed past the deadline is excluded from outcomes.
    """
    started = perf_counter()
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or any(
        type(size) is not int or size < 1 for size in shape
    ):
        raise ValueError("shape must contain three positive Python integers")
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError(f"unsupported neural method: {method!r}")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer in the torch.Generator seed range")
    if type(budget_steps) is not int or budget_steps < 0:
        raise ValueError("budget_steps must be a nonnegative Python integer")
    if type(time_limit_s) not in (float, int) or not math.isfinite(time_limit_s) or time_limit_s < 0:
        raise ValueError("time_limit_s must be finite and nonnegative")

    target_rank, discrete, prune = _METHODS[method]
    starting_rank = target_rank + int(prune)
    deadline = started + time_limit_s
    checks = _ProjectionChecks(shape, target_rank, deadline)
    checkpoint_steps = {(budget_steps * i + _NUM_CHECKPOINTS - 1) // _NUM_CHECKPOINTS
                        for i in range(1, _NUM_CHECKPOINTS + 1)}
    prune_at = min(budget_steps - 1, max(1, 3 * budget_steps // 5)) if prune and budget_steps else None
    verification_steps = sorted(step for step in checkpoint_steps if step > (prune_at or 0))
    verification_limits = {
        step: i * budget_steps // len(verification_steps)
        for i, step in enumerate(verification_steps, 1)
    }
    steps = loss_evaluations = gradient_evaluations = 0
    initial_mse = best_mse = initial_step = best_step = None
    training_initial_mse = final_mse = final_mse_step = None
    best_snapshot = window_snapshot = best_diagnostics = None
    window_mse = window_step = pruned_term = mse_before_pruning = None
    checkpoints = []
    stop_reason = "step_budget" if not budget_steps else "time_limit"
    if budget_steps and perf_counter() < deadline:
        target = torch.from_numpy(target_tensor(shape)).to(dtype=torch.float64)
        target_l1 = math.prod(shape)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        scale = 0.48 if discrete else (target_l1 / (target.numel() * starting_rank))**(1.0 / 6.0)
        factors = tuple(
            (torch.randn(starting_rank, width, generator=generator,
                         device="cpu", dtype=torch.float64) * scale).requires_grad_()
            for width in target.shape
        )
        moments = _moments(factors)
        while perf_counter() < deadline:
            if prune and pruned_term is None and steps == prune_at:
                with torch.no_grad():
                    residual = _predict(factors, target.shape) - target
                    pre_prune_loss = float(residual.square().mean())
                    loss_evaluations += 1
                    if not math.isfinite(pre_prune_loss):
                        stop_reason = "non_finite_loss"
                        break
                    mse_before_pruning = pre_prune_loss
                    if training_initial_mse is None:
                        training_initial_mse = pre_prune_loss
                    strengths = _row_norms(factors).prod(dim=0)
                    pruned_term = int(strengths.argmin())
                    keep = torch.arange(starting_rank, device="cpu") != pruned_term
                    factors = tuple(factor[keep].requires_grad_() for factor in factors)
                moments = _moments(factors)

            progress = steps / budget_steps
            temperature = 0.6 * (0.075 / 0.6)**progress
            effective = tuple(_ternary_ste(factor, temperature) for factor in factors) if discrete else factors
            residual = _predict(effective, target.shape) - target
            loss = residual.square().mean()
            loss_evaluations += 1
            mse = float(loss.detach())
            if not math.isfinite(mse):
                stop_reason = "non_finite_loss"
                break
            if training_initial_mse is None:
                training_initial_mse = mse
            active_rank = len(effective[0])
            at_prune = prune and pruned_term is not None and steps == prune_at
            if active_rank == target_rank:
                if initial_mse is None:
                    initial_mse, initial_step = mse, steps
                final_mse, final_mse_step = mse, steps
                if window_mse is None or mse < window_mse:
                    window_snapshot = tuple(factor.detach().clone() for factor in effective)
                    window_mse, window_step = mse, steps
                if best_mse is None or mse < best_mse:
                    best_mse, best_step, best_snapshot = mse, steps, window_snapshot

            if steps == 0 or steps in checkpoint_steps or at_prune:
                snapshot = tuple(factor.detach() for factor in effective)
                checkpoints.append({
                    "step": steps,
                    "rank": active_rank,
                    "mse": mse,
                    "temperature": temperature if discrete else None,
                    **_diagnostics(snapshot, target, target_l1),
                })
            if steps in verification_limits and window_snapshot is not None:
                checks.check(window_snapshot, discrete, window_step, verification_limits[steps])
                window_snapshot = window_mse = window_step = None
                if checks.report["exact_count"]:
                    stop_reason = "exact_verified"
                    break
            if perf_counter() >= deadline:
                break
            if steps == budget_steps:
                stop_reason = "step_budget"
                break

            rate = (0.035 if discrete else 0.055) * (1.0 - 0.8 * progress)
            if prune and pruned_term is None:
                group_norms = sum(factor.square().sum(dim=1) for factor in factors)
                weight = (0.025 * target_l1 / target.numel()) * (0.25 + 0.75 * steps / prune_at)
                loss = loss + weight * (group_norms + 1e-12).sqrt().mean()
            loss.backward()
            gradient_evaluations += 1
            if perf_counter() >= deadline:
                break
            _adam_step(factors, moments, steps + 1 - (prune_at if pruned_term is not None else 0), rate)
            steps += 1

        if best_snapshot is not None:
            best_diagnostics = _diagnostics(best_snapshot, target, target_l1)

    low_float_loss = best_mse is not None and best_mse <= _LOW_MSE
    relative_drop = None
    if initial_mse is not None and initial_mse > 0:
        relative_drop = (initial_mse - best_mse) / initial_mse
    per_step_drop = None
    if initial_step is not None and best_step > initial_step:
        per_step_drop = (initial_mse - best_mse) / (best_step - initial_step)
    rounding_status = "not_attempted"
    if checks.report["rounding_successes"]:
        rounding_status = "exact_verified"
    elif checks.report["rounding_failures"]:
        rounding_status = "failed"
    elif checks.report["rounding_attempts"]:
        rounding_status = "incomplete"
    extreme_scale = best_diagnostics is not None and (
        best_diagnostics["extreme_raw_coefficient"] or best_diagnostics["extreme_balanced_coefficient"]
        or best_diagnostics["extreme_cancellation"]
    )
    diagnostics_finite = best_diagnostics is not None and all(
        best_diagnostics[key] is not None for key in (
            "max_raw_coefficient", "max_balanced_coefficient", "canceled_l1_over_target_l1"
        )
    )
    elapsed_s = perf_counter() - started
    return {
        "shape": list(shape),
        "method": method,
        "seed": seed,
        "target_rank": target_rank,
        "starting_rank": starting_rank,
        "steps": steps,
        "elapsed_s": elapsed_s,
        "budget_steps": budget_steps,
        "time_limit_s": time_limit_s,
        "rounding_attempt_limit": budget_steps,
        "wall_overrun_s": max(0.0, elapsed_s - time_limit_s),
        "stop_reason": stop_reason,
        "device": "cpu",
        "dtype": "float64",
        "optimizer": "adam",
        "torch_intraop_threads": torch.get_num_threads(),
        "initialization": "independent_seeded_normal",
        "loss_evaluations": loss_evaluations,
        "gradient_evaluations": gradient_evaluations,
        "training_initial_mse": training_initial_mse,
        "initial_mse": initial_mse,
        "initial_mse_step": initial_step,
        "final_mse": final_mse,
        "final_mse_step": final_mse_step,
        "best_mse": best_mse,
        "best_mse_step": best_step,
        "relative_mse_drop": relative_drop,
        "mse_drop_per_step": per_step_drop,
        "low_float_loss": low_float_loss,
        "low_float_loss_threshold": _LOW_MSE,
        "best_float_diagnostics": best_diagnostics,
        "extreme_coefficient_threshold": _EXTREME_COEFFICIENT,
        "extreme_cancellation_threshold": _EXTREME_CANCELLATION,
        "border_rank_established": False,
        "rounding_status": rounding_status,
        "ordinary_rounding_failure": rounding_status == "failed" and diagnostics_finite and not extreme_scale,
        "rounding_denominators": [1] if discrete else list(_DENOMINATORS),
        "rounding_checkpoint_steps": verification_steps,
        "pruned_term": pruned_term,
        "prune_step": prune_at if pruned_term is not None else None,
        "mse_before_pruning": mse_before_pruning,
        "checkpoints": checkpoints,
        **checks.report,
    }
