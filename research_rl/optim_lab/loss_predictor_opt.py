"""A fitted loss controller over a compact momentum optimizer."""

from __future__ import annotations

import hashlib
import math
import struct

import numpy as np
import torch


FEATURES = (
    "log_gradient_rms_ratio",
    "log_momentum_rms_ratio",
    "gradient_momentum_cosine",
    "log_lr_ratio",
    "log_loss_ema_ratio",
    "log_loss_previous_ratio",
    "log_gradient_rms_ratio_x_log_lr_ratio",
)
SHRINK = 0.25
DELTA_MIX = 0.35
DELTA_CLIP = 2.0


def coefficients_sha256(coefficients):
    payload = coefficients.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def controller_parameters_sha256(coefficients, threshold, shrink, delta_mix, delta_clip, loss_delta_unit):
    """Hash exact coefficient storage values and the binary64 controller scalars."""
    scalars = (threshold, shrink, delta_mix, delta_clip, loss_delta_unit)
    if coefficients.dtype != torch.float32 or any(type(value) is not float for value in scalars):
        raise RuntimeError("Frozen controller parameter dtypes changed")
    coefficients = coefficients.detach().cpu().contiguous()
    digest = hashlib.sha256(f"ft-controller-v1:{coefficients.dtype}:{tuple(coefficients.shape)}\0".encode("ascii"))
    digest.update(coefficients.reshape(-1).view(torch.uint8).numpy().tobytes())
    digest.update(struct.pack("<5d", *scalars))
    return digest.hexdigest()


def fit_coefficients(features, next_log_loss_delta, spike_labels):
    """Fit Huber-clipped regression and balanced ridge risk scores on fit data."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(next_log_loss_delta, dtype=np.float64)
    spike = np.asarray(spike_labels, dtype=np.bool_)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or len(x) != len(y) or len(y) != len(spike):
        raise ValueError("Incompatible controller fit arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not spike.any() or spike.all():
        raise ValueError("Controller fit needs finite examples from both spike classes")
    center = x.mean(axis=0)
    spread = x.std(axis=0).clip(min=0.08)
    normalized = (x - center) / spread
    design = np.column_stack((normalized, np.ones(len(x))))
    penalty = np.diag([0.10 * len(x)] * x.shape[1] + [0.0])
    loss_unit = max(0.02, float(np.median(np.abs(y - np.median(y))) * 1.4826))
    scaled_delta = y / loss_unit
    next_weights = np.linalg.solve(design.T @ design + penalty, design.T @ scaled_delta)
    for _ in range(5):
        residual = np.abs(scaled_delta - design @ next_weights)
        robust = 1.5 / np.maximum(1.5, residual)
        weighted = design.T * robust
        next_weights = np.linalg.solve(weighted @ design + penalty, weighted @ scaled_delta)

    positive_fraction = float(spike.mean())
    risk_weights = np.where(spike, 0.5 / positive_fraction, 0.5 / (1.0 - positive_fraction))
    weighted = design.T * risk_weights
    risk = np.linalg.solve(weighted @ design + penalty, weighted @ spike)
    standardized = np.stack((next_weights, risk))
    raw = standardized[:, :-1] / spread
    intercept = standardized[:, -1] - raw @ center
    coefficients = torch.tensor(np.column_stack((raw, intercept)), dtype=torch.float32)
    predictions = np.column_stack((x, np.ones(len(x)))) @ coefficients.numpy().T
    score = predictions[:, 1] + DELTA_MIX * np.clip(predictions[:, 0], -DELTA_CLIP, DELTA_CLIP)
    trials = []
    for threshold in (0.30, 0.45, 0.60, 0.75, 0.90):
        flagged = score >= threshold
        tp = int((flagged & spike).sum())
        fp = int((flagged & ~spike).sum())
        fn = int((~flagged & spike).sum())
        f1 = 2 * tp / (2 * tp + fp + fn)
        trials.append({"threshold": threshold, "fit_f1": f1, "tp": tp, "fp": fp, "fn": fn})
    selected = max(trials, key=lambda trial: (trial["fit_f1"], -trial["fp"]))
    fitted_delta = predictions[:, 0] * loss_unit
    metrics = {
        "observations": len(x),
        "spike_observations": int(spike.sum()),
        "next_log_loss_delta_mae": float(np.abs(fitted_delta - y).mean()),
        "constant_median_next_log_loss_delta_mae": float(np.abs(np.median(y) - y).mean()),
        "same_step_risk_brier": float(np.mean((np.clip(predictions[:, 1], 0, 1) - spike) ** 2)),
        "same_step_risk_constant_brier": positive_fraction * (1.0 - positive_fraction),
        "selection": selected,
        "threshold_trials": trials,
        "loss_delta_unit": loss_unit,
        "step_scale_if_flagged": SHRINK,
    }
    return coefficients, selected["threshold"], metrics


class PredictorMomentum(torch.optim.Optimizer):
    """Shared BF16 momentum and a model-wide bias-corrected second moment."""

    def __init__(self, params, lr, *, coefficients=None, threshold=None, collect=False):
        parameters = list(params)
        if not parameters or any(p.dtype != torch.float32 for p in parameters):
            raise ValueError("PredictorMomentum requires FP32 parameters")
        if (coefficients is None) != (threshold is None):
            raise ValueError("Specify the coefficients and threshold together")
        super().__init__(parameters, {"lr": lr, "controller_threshold": None if threshold is None else float(threshold),
                                      "controller_shrink": SHRINK, "controller_delta_mix": DELTA_MIX,
                                      "controller_delta_clip": DELTA_CLIP, "controller_loss_delta_unit": None})
        self._sizes = tuple(parameter.numel() for parameter in parameters)
        self._collect = collect
        self._loss = None
        self._expected_controller_sha256 = None
        self.controller_runtime_checks = 0
        self.last_features = None
        self.last_loss = None
        self.last_score = None
        self.last_scale = 1.0
        self.last_next_delta_scaled = None
        device = parameters[0].device
        self.state[parameters[0]] = {
            "momentum": torch.zeros(sum(self._sizes), dtype=torch.bfloat16, device=device),
            "variance": torch.zeros((), dtype=torch.float32, device=device),
            "step": 0,
            "history": {"gradient_ema": None, "loss_ema": None, "previous_loss": None},
        }
        if coefficients is not None:
            self.state[parameters[0]]["controller_coefficients"] = coefficients.detach().to(
                device=device, dtype=torch.float32, copy=True,
            )

    def observe_loss(self, loss):
        if self._collect or self.coefficients is not None:
            self._loss = loss.detach()

    @property
    def coefficients(self):
        return self.state[self.param_groups[0]["params"][0]].get("controller_coefficients")

    def _controller_scalars(self):
        group = self.param_groups[0]
        return tuple(group[f"controller_{name}"] for name in ("threshold", "shrink", "delta_mix", "delta_clip", "loss_delta_unit"))

    def _require_controller_sha256(self, coefficients, scalars):
        if coefficients is None:
            raise RuntimeError("Frozen controller coefficients disappeared")
        actual = controller_parameters_sha256(coefficients, *scalars)
        if actual != self._expected_controller_sha256:
            raise RuntimeError("Frozen controller parameters changed")
        return actual

    def bind_frozen_controller(self, expected_sha256, loss_delta_unit):
        self.param_groups[0]["controller_loss_delta_unit"] = loss_delta_unit
        self._expected_controller_sha256 = expected_sha256
        self.controller_runtime_checks = 0
        return self.verify_frozen_controller()

    def verify_frozen_controller(self):
        return self._require_controller_sha256(self.coefficients, self._controller_scalars())

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        parameter = self.param_groups[0]["params"][0]
        source_key = state_dict["param_groups"][0]["params"][0]
        self.state[parameter]["momentum"] = state_dict["state"][source_key]["momentum"].to(
            device=parameter.device, dtype=torch.bfloat16, copy=True,
        )
        self._loss = None

    def _control(self, gradient, momentum, gradient_square, history, coefficients, lr, controls):
        if self._loss is None:
            raise RuntimeError("Supply the current training loss before the optimizer step")
        rms = gradient_square.sqrt()
        momentum_rms = momentum.square().mean().sqrt()
        cosine = (gradient * momentum).mean() / (rms * momentum_rms).clamp_min(1e-24)
        loss = self._loss
        self._loss = None
        observed = torch.stack((rms, momentum_rms, cosine, loss))
        grad_rms, momentum_rms, cosine, loss_value = observed.tolist()
        self.last_loss = loss_value
        self.last_features = self.last_score = self.last_next_delta_scaled = None
        if not all(math.isfinite(value) for value in (grad_rms, momentum_rms, cosine, loss_value)):
            return 1.0
        grad_reference = history["gradient_ema"] if history["gradient_ema"] is not None else grad_rms
        loss_reference = history["loss_ema"] if history["loss_ema"] is not None else loss_value
        previous_loss = history["previous_loss"] if history["previous_loss"] is not None else loss_value
        grad_ratio = min(12.0, max(-12.0, math.log((grad_rms + 1e-12) / (grad_reference + 1e-12))))
        log_lr = min(8.0, max(-8.0, math.log(max(lr, 1e-12) / 0.003)))
        features = (
            grad_ratio,
            min(12.0, max(-12.0, math.log((momentum_rms + 1e-12) / (grad_reference + 1e-12)))),
            cosine,
            log_lr,
            math.log((loss_value + 1e-9) / (loss_reference + 1e-9)),
            math.log((loss_value + 1e-9) / (previous_loss + 1e-9)),
            grad_ratio * log_lr,
        )
        self.last_features = features
        history["gradient_ema"] = 0.90 * grad_reference + 0.10 * grad_rms
        history["loss_ema"] = 0.90 * loss_reference + 0.10 * loss_value
        history["previous_loss"] = loss_value
        if coefficients is None:
            return 1.0
        feature_vector = coefficients.new_tensor((*features, 1.0))
        predicted_delta, risk = (coefficients @ feature_vector).tolist()
        self.last_next_delta_scaled = predicted_delta
        threshold, shrink, delta_mix, delta_clip, _ = controls
        self.last_score = risk + delta_mix * min(delta_clip, max(-delta_clip, predicted_delta))
        return shrink if self.last_score >= threshold else 1.0

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("PredictorMomentum consumes an existing loss and gradient")
        group = self.param_groups[0]
        params = group["params"]
        lr = group["lr"]
        if any(p.grad is None for p in params):
            raise RuntimeError("The benchmark must differentiate every parameter")
        gradient = torch.cat([p.grad.reshape(-1) for p in params])
        state = self.state[params[0]]
        packed_momentum = state["momentum"]
        variance = state["variance"]
        momentum = packed_momentum.float()
        gradient_square = gradient.square().mean()
        self.last_scale = 1.0
        coefficients = state.get("controller_coefficients")
        if self._collect or coefficients is not None or self._expected_controller_sha256 is not None:
            controls = self._controller_scalars()
            if self._expected_controller_sha256 is not None:
                self._require_controller_sha256(coefficients, controls)
                self.controller_runtime_checks += 1
            self.last_scale = self._control(
                gradient, momentum, gradient_square, state["history"], coefficients, lr, controls,
            )
        step = state["step"] = state["step"] + 1
        momentum.lerp_(gradient, 0.1)
        packed_momentum.copy_(momentum)
        variance.mul_(0.98).add_(gradient_square, alpha=0.02)
        denominator = (variance / (1.0 - 0.98**step)).sqrt().add_(1e-7)
        momentum.mul_((-lr * self.last_scale) / (1.0 - 0.9**step)).div_(denominator)
        updates = [part.view_as(parameter) for part, parameter in zip(momentum.split(self._sizes), params)]
        if params[0].device.type == "mps":
            for parameter, update in zip(params, updates):
                parameter.add_(update)
        else:
            torch._foreach_add_(params, updates)


def fit_finetune(device, quick=False):
    """Fit a finite, frozen controller using only the dedicated fitting split."""
    from .ft_experiment import fit_finetune as run_fit

    return run_fit(device, quick=quick)


def run_finetune(seeds=(0, 1, 2), device="cpu", *, quick=False):
    """Run the complete fine-tuning protocol and return a strict-JSON dictionary."""
    from .ft_experiment import run_finetune as run_experiment

    return run_experiment(seeds, device, quick=quick)
