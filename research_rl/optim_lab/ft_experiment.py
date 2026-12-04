"""Disjoint fitting, learning-rate selection, and formal fine-tuning trials."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
import math
from numbers import Integral
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from research_rl.self_edit.spectrum import _cache_roots, _read_matrix

from . import baselines, lm_tasks, memory_audit
from .loss_predictor_opt import (
    DELTA_CLIP, DELTA_MIX, FEATURES, SHRINK, PredictorMomentum, coefficients_sha256,
    controller_parameters_sha256, fit_coefficients,
)


SKELETON = "momentum_no_predictor"
CANDIDATE = "loss_predictor"
BASELINES = ("adamw_fp32", "lion_fp32", "adafactor_factored", "adam_mini_block")
METHODS = (*BASELINES, SKELETON, CANDIDATE)
FIT_SEEDS = (81001, 81002)
DEV_SEED = 82001
BATCH_SIZE = 2
SMALL = lm_tasks.LMConfig(dim=64, layers=2, seq_len=16)
LARGE = lm_tasks.LMConfig(dim=128, layers=4, seq_len=16)
PRETRAIN_LR = 0.004
SEVERE_NLL = 12.0
GRID_MULTIPLIERS = (0.5, 1.0, 2.0)
TARGET_EFFECTIVE_LR_BAND = (0.02, 0.03)
LR_CENTERS = dict(adamw_fp32=0.002, lion_fp32=0.0012, adafactor_factored=0.04, adam_mini_block=0.002,
                  momentum_no_predictor=0.002, loss_predictor=0.002)
FIT_LRS = (0.002, 0.004)


@dataclass(frozen=True)
class Budget:
    pretrain: int
    fit: int
    dev: int
    short: int
    long: int
    cross: int
    validation: int


def _budget(quick):
    return Budget(48, 10, 6, 6, 14, 6, 8) if quick else Budget(64, 48, 24, 48, 336, 48, 8)


def _stress(phase, steps, quick):
    if quick:
        positions = (2, steps - 1)
        factors = ((20.0, 4.0), (1.0, 9.0))
    else:
        positions = {
            "fit": (9, 20, 32, 43), "dev": (4, 9, 15, 21), "short": (7, 16, 29, 40),
            "long_ood": (29, 71, 116, 169, 224, 277, 323), "cross_size": (8, 18, 31, 42),
        }[phase]
        factors = ((20.0, 4.0), (1.0, 9.0), (18.0, 1.0), (28.0, 5.0),
                   (1.0, 12.0), (24.0, 1.0), (32.0, 6.0))
    return dict(zip(positions, factors))


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _device(device):
    device = torch.device(device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("The requested MPS device is unavailable")
    if device.type == "cpu":
        torch.set_num_threads(1)
    return device


class _Ledger:
    def __init__(self, device):
        self.device = device
        self.streams = {}

    def batches(self, stage, config, seed, key, kind, steps):
        shard = f"optim_lab/ft/{stage}/{key}"
        stream = lm_tasks.make_batches(config, seed, shard, kind, steps=steps,
                                       batch_size=BATCH_SIZE, device=self.device)
        index = (stage, seed, key)
        if index in self.streams:
            raise RuntimeError(f"Repeated stream key: {index}")
        self.streams[index] = stream
        return stream

    def audit(self):
        seen_id, seen_content, seed_stage = {}, {}, {}
        id_overlap, content_overlap, seed_overlap = [], [], []
        by_stage, seeds_by_stage = defaultdict(list), defaultdict(set)
        for index, stream in self.streams.items():
            stage, seed, _ = index
            by_stage[stage].append(stream)
            seeds_by_stage[stage].add(seed)
            if seed_stage.setdefault(seed, stage) != stage:
                seed_overlap.append(seed)
            for record_id, content_hash in stream.records:
                if seen_id.setdefault(record_id, index) != index:
                    id_overlap.append(record_id)
                if seen_content.setdefault(content_hash, index) != index:
                    content_overlap.append(content_hash)
        shared = lm_tasks.check_isolation(by_stage, seeds_by_stage) if len(by_stage) > 1 else None
        passed = not (id_overlap or content_overlap or seed_overlap) and (shared is None or shared["passed"])
        return {
            "status": "passed" if passed else "failed",
            "passed": passed,
            "record_id_collisions": len(id_overlap), "content_collisions": len(content_overlap),
            "stage_seed_collisions": len(seed_overlap),
            "sample_collision_hashes": content_overlap[:5],
            "live_stage_isolation": shared,
            "streams": [dict(stage=index[0], purpose=index[2], **stream.summary)
                        for index, stream in self.streams.items()],
        }


@dataclass(frozen=True)
class _FittedController:
    coefficients: torch.Tensor
    threshold: float
    loss_delta_unit: float
    sha256: str


def _controller_inputs(controller):
    if isinstance(controller, _FittedController):
        return controller.coefficients, controller.threshold
    return controller


def _make_optimizer(method, model, lr, controller=None, *, collect=False):
    if method in (SKELETON, CANDIDATE):
        coefficients, threshold = _controller_inputs(controller) if method == CANDIDATE else (None, None)
        return PredictorMomentum(model.parameters(), lr, coefficients=coefficients,
                                 threshold=threshold, collect=collect)
    return baselines.build_baseline(method, model, lr)


def _fit_controller_signature(controller, fit_report):
    coefficients, threshold = _controller_inputs(controller)
    unit = fit_report["fit_metrics"]["loss_delta_unit"]
    digest = controller_parameters_sha256(coefficients, threshold, SHRINK, DELTA_MIX, DELTA_CLIP, unit)
    if isinstance(controller, _FittedController):
        expected = controller.sha256
        if expected != controller_parameters_sha256(coefficients, threshold, SHRINK, DELTA_MIX, DELTA_CLIP,
                                                    controller.loss_delta_unit):
            raise RuntimeError("Frozen fitted controller changed outside the optimizer")
    else:
        expected = digest
    if digest != expected or fit_report.get("controller_sha256", expected) != expected:
        raise RuntimeError("Frozen fitted controller changed outside the optimizer")
    return digest, unit


def _bind_controller(optimizer, controller, fit_report):
    digest, unit = _fit_controller_signature(controller, fit_report)
    return optimizer.bind_frozen_controller(digest, unit)


@dataclass(frozen=True)
class _TrainProtocol:
    batch_order_hash: str
    steps: int
    spikes: tuple[tuple[int, float, float], ...]


def _freeze_protocol(stream, schedule):
    steps = len(stream)
    spikes = tuple((step, float(gradient), float(multiplier))
                   for step, (gradient, multiplier) in sorted(schedule.items()))
    if not steps or any(not 1 <= step <= steps or not all(math.isfinite(f) and f > 0 for f in factors)
                        for step, *factors in spikes):
        raise ValueError("Expected a nonempty training stream and a valid spike schedule")
    return _TrainProtocol(stream.batch_order_hash, steps, spikes)


def _spike_report(events):
    return [{"step": step, "gradient_factor": gradient, "lr_multiplier": multiplier}
            for step, gradient, multiplier in events]


def _finite(value):
    return value if math.isfinite(value) else None


def _finite_parameters(model):
    return bool(torch.isfinite(torch.cat([parameter.detach().flatten()
                                        for parameter in model.parameters()])).all().item())


def _evaluate(model, stream, device):
    return lm_tasks.validation_loss(model, stream, device=device)


def _model_for(config, seed, device, checkpoint=None):
    model = lm_tasks.make_model(config, seed, device).float()
    if checkpoint is not None:
        model.load_state_dict(checkpoint)
    return model


def _train(model, optimizer, stream, lr, schedule, device, *, predictions=False, collect=False,
           measure_first_update=False, protocol=None, record_steps=False):
    """Measure the training steps and independently audit the consumed batches and interventions."""
    protocol = _freeze_protocol(stream, schedule) if protocol is None else protocol
    model.train()
    forward_calls = 0
    actual_inputs = None
    actual_input_version = None
    actual_group_lrs = None
    batch_digests, actual_spikes, step_trace = [], [], []
    observed_lrs, expected_lrs = [], []
    losses, controller_rows, fit_rows = [], [], []
    train_seconds = audit_seconds = 0.0
    train_tokens = 0
    batches_stable = True
    group_count = len(optimizer.param_groups)
    expected_multipliers = {step: multiplier for step, _, multiplier in protocol.spikes}

    def version(tensor):
        return None if tensor.is_inference() else tensor._version

    def record_forward(_model, inputs):
        nonlocal forward_calls, actual_inputs, actual_input_version
        forward_calls += 1
        actual_inputs = inputs[0]
        actual_input_version = version(actual_inputs)

    def record_optimizer_step(instance, _args, _kwargs):
        nonlocal actual_group_lrs
        actual_group_lrs = tuple(group["lr"] for group in instance.param_groups)

    forward_hook = model.register_forward_pre_hook(record_forward)
    optimizer_hook = optimizer.register_step_pre_hook(record_optimizer_step)
    observe_loss = getattr(optimizer, "observe_loss", None)
    parameters = tuple(model.parameters())
    first_update = None
    _sync(device)
    try:
        for step, (tokens, targets) in enumerate(stream, 1):
            step_started = perf_counter()
            event = schedule.get(step)
            grad_factor, multiplier = map(float, event) if event is not None else (1.0, 1.0)
            for group in optimizer.param_groups:
                group["lr"] = lr * multiplier
            optimizer.zero_grad(set_to_none=True)
            before = forward_calls
            actual_inputs = actual_group_lrs = None
            logits = model(tokens)
            target_version = version(targets)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            if step == 1 and any(p.grad is None or p.grad.dtype != torch.float32 or p.grad.device != p.device
                                 for p in parameters):
                raise RuntimeError("Fine-tuning requires on-device FP32 gradients for all parameters")
            if grad_factor != 1.0:
                if device.type == "mps":
                    for parameter in parameters:
                        parameter.grad.mul_(grad_factor)
                else:
                    torch._foreach_mul_([parameter.grad for parameter in parameters], grad_factor)
            if observe_loss is not None:
                observe_loss(loss)
            if measure_first_update and step == 1:
                initial_parameters = torch.cat([p.detach().flatten() for p in parameters])
            optimizer.step()
            if measure_first_update and step == 1:
                updated_parameters = torch.cat([p.detach().flatten() for p in parameters])
                first_update = (torch.linalg.vector_norm(updated_parameters - initial_parameters) /
                                torch.linalg.vector_norm(initial_parameters).clamp_min(1e-12))
            _sync(device)
            step_seconds = perf_counter() - step_started
            train_seconds += step_seconds
            if forward_calls != before + 1:
                raise RuntimeError("Training forward-hook count differs from one")

            audit_started = perf_counter()
            batch_digests.append(lm_tasks.fingerprint_tensors((actual_inputs, targets)))
            batches_stable = batches_stable and (actual_input_version, target_version) == (version(actual_inputs), version(targets))
            if event is not None:
                actual_spikes.append((step, grad_factor, multiplier))
            expected_lr = lr * expected_multipliers.get(step, 1.0)
            observed_lrs.append(actual_group_lrs)
            expected_lrs.append((expected_lr,) * group_count)
            audit_seconds += perf_counter() - audit_started
            train_tokens += targets.numel()
            if record_steps:
                step_trace.append({"step": step, "step_wall_seconds": step_seconds,
                                   "train_seconds": train_seconds, "forward_calls": forward_calls - before,
                                   "train_tokens": targets.numel(), "gradient_factor": grad_factor,
                                   "lr_multiplier": multiplier})
            if predictions or collect:
                losses.append(optimizer.last_loss)
            else:
                losses.append(loss.detach())
            if predictions:
                controller_rows.append((optimizer.last_score, optimizer.last_scale,
                                        optimizer.last_next_delta_scaled))
            if collect:
                fit_rows.append(optimizer.last_features)
    finally:
        forward_hook.remove()
        optimizer_hook.remove()

    audit_started = perf_counter()
    consumed_hash = lm_tasks.fingerprint_tensors(tuple(batch_digests))
    consumed_spikes = tuple(actual_spikes)
    batch_order_matches = (batches_stable and len(batch_digests) == protocol.steps and
                           consumed_hash == protocol.batch_order_hash)
    lr_matches = observed_lrs == expected_lrs
    spike_schedule_matches = consumed_spikes == protocol.spikes and lr_matches
    observed_lr_hash = lm_tasks.fingerprint_tensors(observed_lrs)
    expected_lr_hash = lm_tasks.fingerprint_tensors(expected_lrs)
    consumed_protocol_hash = lm_tasks.fingerprint_tensors((consumed_hash, consumed_spikes, observed_lr_hash))
    canonical_protocol_hash = lm_tasks.fingerprint_tensors((protocol.batch_order_hash, protocol.spikes, expected_lr_hash))
    audit_seconds += perf_counter() - audit_started
    used = len(batch_digests)
    if losses and not predictions and not collect:
        losses = torch.stack(losses).tolist()
    result = {
        "status": "completed" if batch_order_matches and spike_schedule_matches else "protocol_mismatch",
        "steps_completed": used,
        "forward_calls": forward_calls,
        "forward_calls_per_step": forward_calls / used if used else None,
        "train_seconds": train_seconds,
        "seconds_per_train_step": train_seconds / used if used else None,
        "training_protocol_audit_seconds": audit_seconds,
        "train_tokens": train_tokens,
        "batch_order_hash": consumed_hash,
        "consumed_batch_order_hash": consumed_hash,
        "canonical_batch_order_hash": protocol.batch_order_hash,
        "batch_order_matches": batch_order_matches,
        "batch_contents_stable": batches_stable,
        "spike_schedule": _spike_report(consumed_spikes),
        "canonical_spike_schedule": _spike_report(protocol.spikes),
        "spike_schedule_matches": spike_schedule_matches,
        "optimizer_group_lrs_match_canonical_multipliers": lr_matches,
        "optimizer_group_lrs_sha256": observed_lr_hash,
        "canonical_optimizer_group_lrs_sha256": expected_lr_hash,
        "consumed_training_protocol_hash": consumed_protocol_hash,
        "canonical_training_protocol_hash": canonical_protocol_hash,
        "losses": losses,
    }
    if record_steps:
        for row, loss in zip(step_trace, losses, strict=True):
            row["loss"] = _finite(loss)
        result["step_metrics"] = step_trace
    if predictions:
        result["controller_rows"] = controller_rows
    if collect:
        result["fit_rows"] = fit_rows
    if first_update is not None:
        result["first_update_rms_over_weight_rms"] = _finite(float(first_update))
    return result


def _pretrained(ledger, stage, tag, config, seed, budget, device):
    train = ledger.batches(stage, config, seed, f"{tag}/base_train", "old", budget.pretrain)
    val = ledger.batches(stage, config, seed, f"{tag}/base_validation", "old", budget.validation)
    model = _model_for(config, seed, device)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("The fine-tune base must be FP32")
    initial = _evaluate(model, val, device)
    base_lr = PRETRAIN_LR * (SMALL.dim / config.dim) ** 2
    optimizer = _make_optimizer("adamw_fp32", model, base_lr)
    construction = _train(model, optimizer, train, base_lr, {}, device)
    if construction["status"] != "completed":
        raise RuntimeError("Base training consumed a different stream or schedule")
    final = _evaluate(model, val, device)
    checkpoint = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    return checkpoint, {
        "status": "completed" if initial is not None and final is not None else "nonfinite",
        "seed": seed, "precision": "float32", "base_optimizer": "adamw_fp32", "base_lr": base_lr,
        "steps_completed": construction["steps_completed"], "initial_old_nll": initial,
        "final_old_nll": final, "loss_improved": initial is not None and final is not None and final < initial,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": construction["train_seconds"],
        "consumed_training_protocol_hash": construction["consumed_training_protocol_hash"],
        "canonical_training_protocol_hash": construction["canonical_training_protocol_hash"],
        "checkpoint_sha256": lm_tasks.fingerprint_tensors(checkpoint),
    }


def _fit(ledger, budget, device, quick):
    start = perf_counter()
    observations, targets, labels, records = [], [], [], []
    bases = []
    for seed, lr in zip(FIT_SEEDS, FIT_LRS, strict=True):
        checkpoint, base = _pretrained(ledger, "fit", "small", SMALL, seed, budget, device)
        bases.append(base)
        stream = ledger.batches("fit", SMALL, seed, "training", "new", budget.fit)
        for scenario in ("clean", "stress"):
            schedule = _stress("fit", budget.fit, quick) if scenario == "stress" else {}
            model = _model_for(SMALL, seed, device, checkpoint)
            optimizer = _make_optimizer(SKELETON, model, lr, collect=True)
            trace = _train(model, optimizer, stream, lr, schedule, device, collect=True)
            if trace["status"] != "completed":
                raise RuntimeError("Controller fit consumed a different stream or schedule")
            losses = trace.pop("losses")
            features = trace.pop("fit_rows")
            before = len(observations)
            for index, (current, next_loss) in enumerate(zip(losses, losses[1:])):
                if features[index] is not None and math.isfinite(next_loss):
                    observations.append(features[index])
                    targets.append(math.log((next_loss + 1e-9) / (current + 1e-9)))
                    labels.append(index + 1 in schedule)
            records.append(dict(seed=seed, scenario=scenario, lr=lr, is_spike_step_count=len(schedule),
                                eligible_pairs=len(losses) - 1, used_pairs=len(observations) - before, **trace))
    fitting_started = perf_counter()
    coefficients, threshold, metrics = fit_coefficients(observations, targets, labels)
    elapsed = perf_counter() - fitting_started
    coefficient_hash = coefficients_sha256(coefficients)
    report = {
        "status": "completed", "seeds": list(FIT_SEEDS), "features": list(FEATURES),
        "step_budget_per_fit_trajectory": budget.fit,
        "fit_target": "next observed training batch log NLL minus current log NLL",
        "same_step_label": "externally injected fit-only gradient or learning-rate spike",
        "coefficients": coefficients.tolist(), "coefficient_bytes": coefficients.numel() * coefficients.element_size(),
        "coefficient_sha256": coefficient_hash, "threshold": threshold,
        "fit_metrics": metrics, "fit_trajectories": records, "bases": bases,
        "regression_seconds": elapsed, "outer_fit_seconds": perf_counter() - start,
    }
    unit = metrics["loss_delta_unit"]
    signature = controller_parameters_sha256(coefficients, threshold, SHRINK, DELTA_MIX, DELTA_CLIP, unit)
    controller = _FittedController(coefficients, threshold, unit, signature)
    report["controller_sha256"] = signature
    report["controller_parameters"] = {"threshold": threshold, "shrink": SHRINK, "delta_mix": DELTA_MIX,
                                       "delta_clip": DELTA_CLIP, "loss_delta_unit": unit,
                                       "coefficients_dtype": "float32", "scalar_dtype": "float64"}
    return controller, report


def _telemetry(losses, records, schedule):
    finite_scores, selected_scales, residuals = [], [], []
    measurements = Counter()
    events = []
    for index, (score, scale, predicted_delta) in enumerate(records):
        step = index + 1
        spiked = step in schedule
        flagged = scale < 1
        if score is not None and math.isfinite(score):
            finite_scores.append(score)
        else:
            measurements["missing_scores"] += 1
        selected_scales.append(scale)
        measurements[{(True, True): "tp", (True, False): "fn", (False, True): "fp",
                      (False, False): "tn"}[spiked, flagged]] += 1
        if spiked or flagged:
            events.append({"step": step, "score": score, "step_scale": scale, "injected_spike": spiked})
        if index + 1 < len(losses) and predicted_delta is not None:
            current, following = losses[index:index + 2]
            if math.isfinite(current) and math.isfinite(following):
                actual = math.log((following + 1e-9) / (current + 1e-9))
                residuals.append((predicted_delta, actual))
    return {
        **{key: measurements[key] for key in ("tp", "fp", "fn", "tn", "missing_scores")},
        "flagged_steps": measurements["tp"] + measurements["fp"],
        "score_min": min(finite_scores, default=None), "score_max": max(finite_scores, default=None),
        "scale_min": min(selected_scales, default=None),
        "scale_mean": sum(selected_scales) / len(selected_scales) if selected_scales else None,
        "events": events,
    }, residuals


def _trial(config, seed, checkpoint, base_sha, stream, val_old, val_new, method, lr, schedule,
           controller, fit_report, initial, device, *, protocol=None, measure_first_update=False, record_formal=False):
    model = _model_for(config, seed, device, checkpoint)
    model_hash = lm_tasks.fingerprint_tensors(model.state_dict())
    optimizer = _make_optimizer(method, model, lr, controller)
    initial_updated_state = None
    coeff_before = coeff_after = None
    controller_before = controller_after = None
    controller_checks = None
    if isinstance(optimizer, PredictorMomentum):
        state = optimizer.state[next(model.parameters())]
        initial_updated_state = lm_tasks.fingerprint_tensors((state["momentum"], state["variance"]))
        if optimizer.coefficients is not None:
            coeff_before = coefficients_sha256(optimizer.coefficients)
    if method == CANDIDATE:
        controller_before = _bind_controller(optimizer, controller, fit_report)
    trace = _train(model, optimizer, stream, lr, schedule, device, predictions=method == CANDIDATE,
                   measure_first_update=measure_first_update, protocol=protocol, record_steps=record_formal)
    if record_formal:
        trace["memory"] = memory_audit.audit_optimizer(optimizer, model)
    losses = trace.pop("losses")
    train_finite = bool(losses) and all(math.isfinite(loss) for loss in losses)
    train_max = max((_finite(loss) for loss in losses if math.isfinite(loss)), default=None)
    eval_started = perf_counter()
    final = {"old": _evaluate(model, val_old, device), "new": _evaluate(model, val_new, device)}
    eval_seconds = perf_counter() - eval_started
    parameter_finite = _finite_parameters(model)
    nonfinite = not (train_finite and parameter_finite and all(value is not None for value in final.values()))
    severe = any(value is not None and value >= SEVERE_NLL for value in (train_max, *final.values()))
    controller_data = None
    if method == CANDIDATE:
        controller_data, residuals = _telemetry(
            losses, trace.pop("controller_rows"), {event["step"] for event in trace["spike_schedule"]},
        )
        controller_after = optimizer.verify_frozen_controller()
        expected, _ = _fit_controller_signature(controller, fit_report)
        controller_checks = optimizer.controller_runtime_checks
        if not (controller_before == controller_after == expected and controller_checks == trace["steps_completed"]):
            raise RuntimeError("Frozen controller runtime coverage changed")
        unit = optimizer.param_groups[0]["controller_loss_delta_unit"]
        controller_data["next_log_loss_delta_mae"] = (
            sum(abs(predicted * unit - actual) for predicted, actual in residuals) / len(residuals)
            if residuals else None
        )
        coeff_after = coefficients_sha256(optimizer.coefficients)
    status = trace["status"]
    if status == "completed":
        status = "nonfinite" if nonfinite else "severely_diverged" if severe else "completed"
    return {
        **trace, "status": status,
        "method": method, "lr": lr, "seed": seed, "nonfinite": nonfinite, "severe_divergence": severe,
        "all_parameters_finite": parameter_finite, "all_training_losses_finite": train_finite,
        "max_finite_training_nll": train_max, "last_training_nll": _finite(losses[-1]) if losses else None,
        "initial_validation_nll": initial, "final_validation_nll": final,
        "validation_nll_delta": {kind: final[kind] - initial[kind]
                                 if final[kind] is not None and initial[kind] is not None else None
                                 for kind in final},
        "validation_seconds": eval_seconds,
        "initial_checkpoint_sha256": model_hash, "matches_frozen_checkpoint": model_hash == base_sha,
        "initial_momentum_variance_sha256": initial_updated_state,
        "coefficients_sha256_before": coeff_before, "coefficients_sha256_after": coeff_after,
        "controller_sha256_before": controller_before, "controller_sha256_after": controller_after,
        "controller_runtime_checks": controller_checks,
        "controller": controller_data,
    }


def _baseline_validation(config, seed, checkpoint, val_old, val_new, device):
    model = _model_for(config, seed, device, checkpoint)
    return {"old": _evaluate(model, val_old, device), "new": _evaluate(model, val_new, device)}


def _set_memory_reference(method_audits):
    reference = method_audits["adamw_fp32"]["actual_optimizer_state_bytes"]
    for audit in method_audits.values():
        budget = memory_audit.check_budget(audit["actual_optimizer_state_bytes"], reference)
        audit.update(reference_bytes=reference, ratio_vs_adamw_fp32=budget["ratio"])
        audit["gates"]["memory_budget"] = budget
    return reference


def _dev(ledger, budget, device, controller, fit_report, quick):
    seed = DEV_SEED
    train = ledger.batches("dev", SMALL, seed, "training", "new", budget.dev)
    val_old = ledger.batches("dev", SMALL, seed, "validation_old", "old", budget.validation)
    val_new = ledger.batches("dev", SMALL, seed, "validation_new", "new", budget.validation)
    checkpoint, base = _pretrained(ledger, "dev", "small", SMALL, seed, budget, device)
    initial = _baseline_validation(SMALL, seed, checkpoint, val_old, val_new, device)
    schedules = {"clean": {}, "stress": _stress("dev", budget.dev, quick)}
    protocols = {scenario: _freeze_protocol(train, schedule) for scenario, schedule in schedules.items()}
    trials, selected = {}, {}
    for method in METHODS:
        trial_rows = []
        for multiplier in GRID_MULTIPLIERS:
            lr = LR_CENTERS[method] * multiplier
            rows = {}
            for scenario, schedule in schedules.items():
                rows[scenario] = _trial(SMALL, seed, checkpoint, base["checkpoint_sha256"], train,
                                        val_old, val_new, method, lr, schedule, controller, fit_report,
                                        initial, device, protocol=protocols[scenario], measure_first_update=True)
            completed = all(row["status"] == "completed" for row in rows.values())
            losses = [row["final_validation_nll"]["new"] for row in rows.values()]
            score = sum(losses) / len(losses) if completed else None
            trial_rows.append({"lr": lr, "multiplier": multiplier, "score": score, "scenarios": rows})
        successful = [row for row in trial_rows if row["score"] is not None]
        chosen = min(successful, key=lambda row: row["score"]) if successful else None
        selected[method] = chosen["lr"] if chosen is not None else LR_CENTERS[method]
        trials[method] = {"candidates": trial_rows, "selected_lr": selected[method],
                          "status": "selected" if chosen is not None else "fallback_all_diverged"}
    shared_scores = []
    for static_row, candidate_row in zip(trials[SKELETON]["candidates"], trials[CANDIDATE]["candidates"], strict=True):
        if static_row["score"] is not None and candidate_row["score"] is not None:
            shared_scores.append(((static_row["score"] + candidate_row["score"]) / 2, static_row["lr"]))
    shared_lr = min(shared_scores)[1] if shared_scores else LR_CENTERS[SKELETON]
    for method in (SKELETON, CANDIDATE):
        trials[method]["individual_best_lr"] = trials[method]["selected_lr"]
        trials[method]["selected_lr"] = selected[method] = shared_lr
    effective_lr_grid = {method: [item["scenarios"]["clean"]["first_update_rms_over_weight_rms"]
                                  for item in trial["candidates"]] for method, trial in trials.items()}
    finite = [[ratio for ratio in values if ratio is not None] for values in effective_lr_grid.values()]
    common_span = [max(map(min, finite)), min(map(max, finite))] if all(finite) else None
    return selected, {"status": "completed", "seed": seed, "base": base, "grid": trials,
                      "objective": "mean final dev new NLL across clean and stress; exclude diverged trials",
                      "effective_lr": {"metric": "RMS of the first update divided by RMS of the initial weights",
                                       "per_method": effective_lr_grid, "common_span": common_span},
                      "ablation_shared_lr": shared_lr,
                      "ablation_lr_selection": "minimize mean objective across both variants on the same LR grid",
                      "selected_lrs": selected,
                      "fallback": "the predeclared center if all trials for a method diverge"}


def _formal(seeds, ledger, budget, device, controller, fit_report, lrs, quick):
    cases = (("short", SMALL, budget.short), ("long_ood", SMALL, budget.long),
             ("cross_size", LARGE, budget.cross))
    rows, bases, paired_inputs = [], [], []
    for seed in seeds:
        small_base = _pretrained(ledger, "formal", "small", SMALL, seed, budget, device)
        large_base = _pretrained(ledger, "formal", "large", LARGE, seed, budget, device)
        bases.extend((dict(size="small", **small_base[1]), dict(size="large", **large_base[1])))
        for case, config, steps in cases:
            checkpoint, base = large_base if config == LARGE else small_base
            train = ledger.batches("formal", config, seed, f"{case}/training", "new", steps)
            val_old = ledger.batches("formal", config, seed, f"{case}/sealed_old", "old", budget.validation)
            val_new = ledger.batches("formal", config, seed, f"{case}/sealed_new", "new", budget.validation)
            initial = _baseline_validation(config, seed, checkpoint, val_old, val_new, device)
            stress = _stress(case, steps, quick)
            paired = []
            for scenario in ("clean", "stress"):
                schedule = stress if scenario == "stress" else {}
                protocol = _freeze_protocol(train, schedule)
                group = []
                for method in METHODS:
                    row = _trial(config, seed, checkpoint, base["checkpoint_sha256"], train,
                                 val_old, val_new, method, lrs[method], schedule, controller, fit_report,
                                 initial, device, protocol=protocol, record_formal=True)
                    group.append(row)
                    rows.append(dict(case=case, scenario=scenario, **row))
                ablations = [row for row in group if row["method"] in (CANDIDATE, SKELETON)]
                memory_ledgers = {row["method"]: row["memory"] for row in group}
                _set_memory_reference(memory_ledgers)
                candidate_memory = memory_ledgers[CANDIDATE]
                skeleton_memory = memory_ledgers[SKELETON]["actual_optimizer_state_bytes"]
                paired.append({
                    "scenario": scenario,
                    "checkpoint_matches": all(row["matches_frozen_checkpoint"] for row in group),
                    "batch_order_matches": all(row["batch_order_matches"] and
                                               row["consumed_batch_order_hash"] == protocol.batch_order_hash for row in group),
                    "spike_schedule_matches": all(row["spike_schedule_matches"] and
                                                   row["spike_schedule"] == _spike_report(protocol.spikes) for row in group),
                    "ablation_state_matches": len({row["initial_momentum_variance_sha256"] for row in ablations}) == 1,
                    "fixed_steps_completed": all(row["steps_completed"] == steps for row in group),
                    "memory_scans_complete": all(audit["gates"]["complete_scan"]["passed"]
                                                 for audit in memory_ledgers.values()),
                    "candidate_memory_at_most_half_adamw": candidate_memory["gates"]["memory_budget"]["passed"] is True,
                    "controller_state_counted": skeleton_memory is not None and
                        candidate_memory["actual_optimizer_state_bytes"] == skeleton_memory + fit_report["coefficient_bytes"],
                })
            paired_inputs.append({
                "seed": seed, "case": case, "same_checkpoint_and_order": all(
                    all(item[key] for key in ("checkpoint_matches", "batch_order_matches", "spike_schedule_matches",
                                              "ablation_state_matches", "fixed_steps_completed")) for item in paired
                ), "details": paired, "checkpoint_frozen": lm_tasks.fingerprint_tensors(checkpoint) == base["checkpoint_sha256"],
            })
    return {"status": "completed", "bases": bases, "trials": rows, "paired_inputs": paired_inputs}


class _QwenMLP(nn.Module):
    def __init__(self, weights, device):
        super().__init__()
        for name, weight in weights.items():
            layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
            layer.weight = nn.Parameter(weight.to(device=device, dtype=torch.float32, copy=True))
            setattr(self, name, layer)

    def forward(self, inputs):
        return self.down_proj(F.silu(self.gate_proj(inputs)) * self.up_proj(inputs))


def _real_weights():
    directory = "models--Qwen--Qwen3.5-0.8B"
    keys = {"gate_proj": (3584, 1024), "up_proj": (3584, 1024), "down_proj": (1024, 3584)}
    errors = []
    for root in _cache_roots():
        cache = root / directory
        for shard in sorted((cache / "snapshots").glob("*/*.safetensors")):
            try:
                if not shard.resolve(strict=True).is_relative_to(cache.resolve()):
                    raise ValueError("Cache symlink escapes the model directory")
                weights, metadata = {}, []
                for name, shape in keys.items():
                    key = f"model.language_model.layers.0.mlp.{name}.weight"
                    loaded = _read_matrix(shard, (key,))
                    if loaded is None or loaded[0].shape != shape:
                        raise ValueError(f"Missing or mismatched projection: {key}")
                    matrix, details = loaded
                    weights[name] = torch.from_numpy(matrix)
                    metadata.append(details)
                return weights, {"status": "completed", "offline": True, "model": "Qwen/Qwen3.5-0.8B",
                                 "snapshot": shard.parent.name, "shard": shard.name, "layer_index": 0,
                                 "projections": metadata, "structure": "bias-free SwiGLU FFN",
                                 "parameters": sum(weight.numel() for weight in weights.values())}
            except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
                errors.append(f"{shard.parent.name}/{shard.name}: {error}")
    return None, {"status": "skipped_missing_local_weights", "offline": True, "errors": errors}


def _real_audit(controller, fit_report, lrs, device):
    start = perf_counter()
    weights, source = _real_weights()
    if weights is None:
        return {"status": source["status"], "source": source, "methods": {}, "wall_seconds": perf_counter() - start}
    generator = torch.Generator(device="cpu").manual_seed(83001)
    inputs = torch.randn((2, 3, 1024), generator=generator, dtype=torch.float32).to(device)
    targets = torch.randn((2, 3, 1024), generator=generator, dtype=torch.float32).to(device)
    rows = {}
    for method in METHODS:
        model = _QwenMLP(weights, device)
        optimizer = _make_optimizer(method, model, lrs[method], controller)
        loss = F.mse_loss(model(inputs), targets)
        loss.backward()
        gradients = tuple(p.grad for p in model.parameters())
        finite_gradients = all(g is not None and g.dtype == torch.float32 and
                               bool(torch.isfinite(g).all().item()) for g in gradients)
        nonzero_gradients = all(g is not None and bool(torch.count_nonzero(g).item()) for g in gradients)
        before = coefficients_sha256(optimizer.coefficients) if method == CANDIDATE else None
        controller_before = _bind_controller(optimizer, controller, fit_report) if method == CANDIDATE else None
        if isinstance(optimizer, PredictorMomentum):
            optimizer.observe_loss(loss)
        _sync(device)
        step_started = perf_counter()
        optimizer.step()
        _sync(device)
        step_seconds = perf_counter() - step_started
        after = coefficients_sha256(optimizer.coefficients) if method == CANDIDATE else None
        controller_after = optimizer.verify_frozen_controller() if method == CANDIDATE else None
        audit = memory_audit.audit_optimizer(optimizer, model)
        all_changed = all(not torch.equal(layer.weight.detach().cpu(), weights[name])
                          for name, layer in model.named_children())
        finite_weights = _finite_parameters(model)
        rows[method] = {
            "status": "completed" if finite_weights and finite_gradients and nonzero_gradients else "nonfinite",
            "real_fp32_gradient_finite": finite_gradients, "real_fp32_gradient_nonzero": nonzero_gradients,
            "all_projection_weights_finite": finite_weights, "all_projections_updated": all_changed,
            "coefficient_sha256_before": before, "coefficient_sha256_after": after,
            "controller_sha256_before": controller_before, "controller_sha256_after": controller_after,
            "controller_runtime_checks": optimizer.controller_runtime_checks if method == CANDIDATE else None,
            "loss_before_step": _finite(float(loss.detach())), "optimizer_step_seconds": step_seconds,
            "optimizer_state": audit,
        }
    reference = _set_memory_reference({method: row["optimizer_state"] for method, row in rows.items()})
    return {"status": "completed", "source": source, "methods": rows,
            "gradient_objective": "real local FFN FP32 forward/backward MSE with fixed synthetic inputs and targets",
            "adamw_state_bytes": reference, "wall_seconds": perf_counter() - start}


def _mean(values):
    finite = [value for value in values if value is not None]
    return sum(finite) / len(finite) if finite else None


def _summarize(formal):
    groups = defaultdict(list)
    for row in formal["trials"]:
        groups[(row["case"], row["scenario"], row["method"])].append(row)
    metrics = {}
    for (case, scenario, method), rows in groups.items():
        stats = {
            "trials": len(rows), "lr": rows[0]["lr"],
            "nonfinite": sum(row["nonfinite"] for row in rows),
            "severely_diverged": sum(row["severe_divergence"] for row in rows),
            "mean_seconds_per_train_step": _mean(row["seconds_per_train_step"] for row in rows),
            "mean_validation_nll": {kind: _mean(row["final_validation_nll"][kind] for row in rows)
                                    for kind in ("old", "new")},
            "mean_validation_nll_delta": {kind: _mean(row["validation_nll_delta"][kind] for row in rows)
                                          for kind in ("old", "new")},
        }
        if method == CANDIDATE:
            stats["controller"] = {key: sum(row["controller"][key] for row in rows)
                                   for key in ("tp", "fp", "tn", "fn", "missing_scores")}
        metrics.setdefault(case, {}).setdefault(scenario, {})[method] = stats
    return metrics


def _gate(passed):
    return {"passed": passed, "status": "passed" if passed else "failed"}


def run_training_protocol_regression(device="cpu"):
    """Exercise malformed live batches and a one-bit change to the actual threshold."""
    device = torch.device(device)
    config = lm_tasks.LMConfig(dim=16, layers=1, heads=2, vocab_size=24, seq_len=12)
    stream = lm_tasks.make_batches(config, 83011, "optim_lab/ft/protocol_regression", "new", steps=3, device=device)
    schedule = {2: (2.0, 3.0)}
    protocol = _freeze_protocol(stream, schedule)

    class ChangedSchedule(dict):
        def get(self, step, default=None):
            return (4.0, 4.0) if step == 2 else super().get(step, default)

    def measure(batches, actual_schedule, *, mutate_lr=False):
        model = _model_for(config, 83012, device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        observed_inputs = []
        model.register_forward_hook(lambda _model, args, _output: observed_inputs.append(args[0]))
        if mutate_lr:
            def change_lr(optimizer, _args, _kwargs):
                optimizer.param_groups[0]["lr"] *= 2

            optimizer.register_step_pre_hook(change_lr)
        trace = _train(model, optimizer, batches, 0.001, actual_schedule, device, protocol=protocol)
        return {key: trace[key] for key in ("status", "batch_order_matches", "spike_schedule_matches",
                "consumed_batch_order_hash", "canonical_batch_order_hash", "consumed_training_protocol_hash",
                "canonical_training_protocol_hash", "optimizer_group_lrs_sha256",
                "canonical_optimizer_group_lrs_sha256")} | {
                    "model_observed_input_order": lm_tasks.fingerprint_tensors(tuple(observed_inputs)),
                }

    clean = measure(stream, schedule)
    reversed_batches = replace(stream, batches=stream.batches[::-1])
    reordered = measure(reversed_batches, schedule)
    tokens, targets = stream[0]
    target_changed = replace(stream, batches=((tokens, (targets + 1) % config.vocab_size), *stream.batches[1:]))
    changed_targets = measure(target_changed, schedule)
    changed_schedule = measure(stream, ChangedSchedule(schedule))
    changed_lr = measure(stream, schedule, mutate_lr=True)

    def measure_controller(field=None):
        model = _model_for(config, 83012, device)
        coefficients = torch.zeros((2, len(FEATURES) + 1), dtype=torch.float32)
        coefficients[1, -1] = 0.5
        controller = (coefficients, 0.5)
        fit_report = {"fit_metrics": {"loss_delta_unit": 0.02}}
        fit_report["controller_sha256"], _ = _fit_controller_signature(controller, fit_report)
        optimizer = _make_optimizer(CANDIDATE, model, 0.001, controller)
        before = _bind_controller(optimizer, controller, fit_report)
        if field is not None:
            def flip_bit(optimizer, _args, _kwargs):
                if field == "coefficients":
                    optimizer.coefficients.view(torch.int32).reshape(-1)[0].bitwise_xor_(1)
                else:
                    group = optimizer.param_groups[0]
                    group[field] = math.nextafter(group[field], math.inf)

            optimizer.register_step_pre_hook(flip_bit)
        try:
            trace = _train(model, optimizer, stream, 0.001, schedule, device, predictions=True, protocol=protocol)
        except RuntimeError as error:
            if str(error) != "Frozen controller parameters changed":
                raise
            return {"status": "rejected", "reason": str(error), "verified_steps_before_rejection": optimizer.controller_runtime_checks}
        return {"status": trace["status"], "before": before, "after": optimizer.verify_frozen_controller(),
                "step_scale": trace["controller_rows"][0][1], "runtime_checks": optimizer.controller_runtime_checks}

    clean_controller = measure_controller()
    one_bit_faults = {field: measure_controller(field) for field in
                      ("coefficients", "controller_threshold", "controller_shrink")}
    passed = (
        clean["status"] == "completed" and reordered["status"] == changed_targets["status"] == "protocol_mismatch"
        and reordered["consumed_batch_order_hash"] == lm_tasks._batch_order_hash(reversed_batches)
        and changed_targets["consumed_batch_order_hash"] == lm_tasks._batch_order_hash(target_changed)
        and clean["model_observed_input_order"] != reordered["model_observed_input_order"]
        and clean["model_observed_input_order"] == changed_targets["model_observed_input_order"]
        and changed_schedule["status"] == changed_lr["status"] == "protocol_mismatch"
        and changed_schedule["batch_order_matches"] and changed_lr["batch_order_matches"]
        and not any(row["spike_schedule_matches"] for row in (changed_schedule, changed_lr))
        and all(row["consumed_training_protocol_hash"] != row["canonical_training_protocol_hash"]
                for row in (reordered, changed_targets, changed_schedule, changed_lr))
        and clean_controller["before"] == clean_controller["after"]
        and clean_controller["step_scale"] == SHRINK and clean_controller["runtime_checks"] == len(stream)
        and all(row["status"] == "rejected" and row["verified_steps_before_rejection"] == 0
                for row in one_bit_faults.values())
    )
    return {**_gate(passed), "clean": clean, "reversed_batches": reordered, "changed_targets": changed_targets,
            "changed_spike_schedule": changed_schedule, "changed_optimizer_lr": changed_lr,
            "clean_controller": clean_controller, "controller_faults": one_bit_faults}


def fit_finetune(device, quick=False):
    selected = _device(device)
    ledger = _Ledger(selected)
    _, result = _fit(ledger, _budget(quick), selected, quick)
    result["data_isolation"] = ledger.audit()
    json.dumps(result, allow_nan=False)
    return result


def run_finetune(seeds, device, *, quick=False):
    start = perf_counter()
    device = _device(device)
    seeds = tuple(seeds)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) for seed in seeds):
        raise ValueError("Supply one or more integer formal seeds")
    seeds = tuple(int(seed) for seed in seeds)
    if len(set(seeds)) != len(seeds) or set(seeds) & {*FIT_SEEDS, DEV_SEED}:
        raise ValueError("Formal seeds must be unique and distinct from fit and development seeds")
    ledger = _Ledger(device)
    budget = _budget(quick)
    controller, fit = _fit(ledger, budget, device, quick)
    dev_start = perf_counter()
    lrs, dev = _dev(ledger, budget, device, controller, fit, quick)
    dev["wall_seconds"] = perf_counter() - dev_start
    formal_start = perf_counter()
    formal = _formal(seeds, ledger, budget, device, controller, fit, lrs, quick)
    formal["wall_seconds"] = perf_counter() - formal_start
    formal["real_model_memory"] = real = _real_audit(controller, fit, lrs, device)
    isolation = ledger.audit()
    rows = formal["trials"]
    dev_rows = [row for method in dev["grid"].values() for trial in method["candidates"]
                for row in trial["scenarios"].values()]
    candidate_rows = [row for row in (*rows, *dev_rows) if row["method"] == CANDIDATE]
    expected_sha = fit["coefficient_sha256"]
    expected_controller_sha, _ = _fit_controller_signature(controller, fit)
    measured = real["status"] == "completed"
    paired_details = [detail for case in formal["paired_inputs"] for detail in case["details"]]
    gates = {
        "data_isolation": isolation,
        "pretrained_base_improved": _gate(all(base["loss_improved"] for base in
                                               (*fit["bases"], dev["base"], *formal["bases"]))),
        "shared_checkpoints_and_order": _gate(all(row["same_checkpoint_and_order"] and row["checkpoint_frozen"]
                                                  for row in formal["paired_inputs"])),
        "shared_dev_inputs": _gate(all(row["matches_frozen_checkpoint"] and row["batch_order_matches"] and
                                        row["spike_schedule_matches"] for row in dev_rows) and
                                    len({row["consumed_batch_order_hash"] for row in dev_rows}) == 1),
        "actual_training_protocol": _gate(all(row["batch_order_matches"] and row["spike_schedule_matches"] and
                                              row["consumed_training_protocol_hash"] == row["canonical_training_protocol_hash"]
                                              for row in (*rows, *dev_rows, *fit["fit_trajectories"]))),
        "one_forward_per_step": _gate(all(row["forward_calls_per_step"] == 1
                                          for row in (*rows, *dev_rows, *fit["fit_trajectories"]))),
        "coefficients_frozen": _gate(coefficients_sha256(controller.coefficients) == expected_sha and all(
            row["coefficients_sha256_before"] == row["coefficients_sha256_after"] == expected_sha
            for row in candidate_rows
        )),
        "controller_parameters_frozen": _gate(all(
            row["controller_sha256_before"] == row["controller_sha256_after"] == expected_controller_sha
            and row["controller_runtime_checks"] == row["steps_completed"] for row in candidate_rows
        )),
        "small_model_optimizer_memory": _gate(all(
            detail["memory_scans_complete"] and detail["candidate_memory_at_most_half_adamw"] and
            detail["controller_state_counted"] for detail in paired_details
        )),
        "synchronized_step_timing": _gate(all(
            len(row["step_metrics"]) == row["steps_completed"] and row["step_metrics"] and
            row["step_metrics"][-1]["train_seconds"] == row["train_seconds"] and
            all(step["forward_calls"] == 1 and step["step_wall_seconds"] > 0 for step in row["step_metrics"])
            for row in rows
        )),
        "equal_dev_lr_grid": _gate(all(len(method["candidates"]) == len(GRID_MULTIPLIERS)
                                        for method in dev["grid"].values())),
        "training_protocol_negative_controls": run_training_protocol_regression(device),
    }
    span = dev["effective_lr"]["common_span"]
    gates["common_effective_lr_coverage"] = _gate(span is not None and
        max(span[0], TARGET_EFFECTIVE_LR_BAND[0]) < min(span[1], TARGET_EFFECTIVE_LR_BAND[1]))
    formal["numerical_outcomes"] = {
        "all_finite": all(not row["nonfinite"] for row in rows),
        "nonfinite_trials": sum(row["nonfinite"] for row in rows),
        "severely_diverged_trials": sum(row["severe_divergence"] for row in rows),
    }
    if measured:
        actual = real["methods"][CANDIDATE]["optimizer_state"]
        real_candidate = real["methods"][CANDIDATE]
        gates["real_model_optimizer_bytes"] = actual["gates"]["memory_budget"]
        gates["real_model_optimizer_steps"] = _gate(all(
            row["status"] == "completed" and row["all_projections_updated"] and
            row["optimizer_state"]["gates"]["complete_scan"]["passed"] for row in real["methods"].values()
        ))
        gates["real_model_coefficients_counted_and_frozen"] = _gate(
            actual["actual_optimizer_state_bytes"] ==
            real["methods"][SKELETON]["optimizer_state"]["actual_optimizer_state_bytes"] + fit["coefficient_bytes"]
            and real_candidate["coefficient_sha256_before"] == real_candidate["coefficient_sha256_after"] == expected_sha
            and real_candidate["controller_sha256_before"] == real_candidate["controller_sha256_after"] == expected_controller_sha
            and real_candidate["controller_runtime_checks"] == 1
        )
    else:
        for gate in ("real_model_optimizer_bytes", "real_model_optimizer_steps",
                     "real_model_coefficients_counted_and_frozen"):
            gates[gate] = {"passed": None, "status": "not_measured"}
    meta = {
        "status": "completed", "device": str(device), "quick": quick, "seeds": list(seeds),
        "methods": list(METHODS), "budget": asdict(budget), "batch_size": BATCH_SIZE,
        "small_model": asdict(SMALL), "large_model": asdict(LARGE), "precision": "float32",
        "base_lr_rule": "0.004 × (64 / hidden dimension)^2",
        "sealed_validation": ["old", "new"], "severe_nll_threshold": SEVERE_NLL,
        "dev_lr_multipliers": list(GRID_MULTIPLIERS), "dev_lr_centers": LR_CENTERS.copy(),
        "target_effective_lr_band": list(TARGET_EFFECTIVE_LR_BAND),
        "lr_grid_units": "Adafactor LR follows the declared RMS-relative Torch convention; Lion uses sign updates",
        "formal_step_timing": "perf_counter from step setup through on-device optimizer completion; includes the "
                              "controller and its freeze guard and excludes data hashing and evaluation",
        "formal_step_loss": "observed per-batch training NLL before the optimizer update",
        "stress_steps_1_based": {
            phase: [{"step": step, "gradient_factor": factors[0], "lr_multiplier": factors[1]}
                    for step, factors in _stress(phase, steps, quick).items()]
            for phase, steps in (("fit", budget.fit), ("dev", budget.dev), ("short", budget.short),
                                 ("long_ood", budget.long), ("cross_size", budget.cross))
        },
        "wall_seconds": perf_counter() - start,
    }
    summary = _summarize(formal)
    stress_delta = {}
    for case, scenarios in summary.items():
        candidate, ablation = (scenarios["stress"][method]["mean_validation_nll"]["new"]
                               for method in (CANDIDATE, SKELETON))
        stress_delta[case] = candidate - ablation if candidate is not None and ablation is not None else None
    conclusions = {
        "stress_new_nll_candidate_minus_ablation": stress_delta,
        "numerical_outcomes": formal["numerical_outcomes"],
        "scope": "fine-tuning metrics measure the synthetic causal LM; the cached Qwen FFN measures actual optimizer storage",
    }
    result = {"meta": meta, "fit": fit, "dev": dev, "formal": formal, "summary": summary,
              "conclusions": conclusions, "gates": gates}
    json.dumps(result, allow_nan=False)
    return result
