"""Sealed CPU comparison of step stabilizers on a real SwiGLU causal LM."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import defaultdict
from dataclasses import asdict, dataclass
from numbers import Integral
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from research_rl.optim_lab import lm_tasks

from . import neural_stabilizer as controllers
from .stabilizer_engines import AdafactorEngine, MuonAdamWEngine, check_muon_engine, measure_muon_threads


ENGINES = ("adafactor", "muon_adamw")
METHODS = controllers.METHODS
SCENARIOS = ("clean_normal_lr", "aggressive_high_lr", "heterogeneous_spike")
MODEL_CONFIGS = {
    "2x64": lm_tasks.LMConfig(dim=64, layers=2, heads=4, vocab_size=64, seq_len=12),
    "4x128": lm_tasks.LMConfig(dim=128, layers=4, heads=4, vocab_size=64, seq_len=12),
}
MODELS = tuple(MODEL_CONFIGS)
NORMAL_LRS = {"adafactor": (0.035, 0.09, 0.16), "muon_adamw": (0.006, 0.018, 0.04)}
HIGH_LRS = {"adafactor": (0.30, 0.65, 1.20), "muon_adamw": (0.10, 0.25, 0.55)}
POLICY_GRIDS = {
    "global_grad_clip": (0.55, 1.25, 3.0),
    "autoclip_ema": ((1.15, 0.20), (1.60, 0.35), (2.30, 0.55)),
    "linear_64b_predictor": (0.10, 0.25, 0.55),
    "layerwise_neural_stabilizer": (0.45, 0.75, 1.0),
}
SPIKE_FACTORS = (12.0, 32.0, 80.0)
SEVERE_NLL_RISE = 0.50
OSCILLATION_EXCESS = 0.20
FSD_MULTIPLIERS = (1.0, 2.0, 4.0)
INTERVENTION_EPSILON = 1e-6


@dataclass(frozen=True)
class Budget:
    fit_steps: int
    dev_steps: int
    long_steps: int
    wide_steps: int
    fsd_steps: int
    val_sequences: int
    batch_size: int = 1


def _budget(quick):
    if quick:
        return Budget(6, 6, 36, 6, 6, 8)
    return Budget(28, 28, 168, 28, 28, 32)


def _batch_sha(inputs, targets):
    digest = hashlib.sha256()
    for tensor in (inputs, targets):
        if tensor.dtype != torch.int64 or tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise RuntimeError("Expected contiguous CPU int64 token tensors")
        digest.update(struct.pack("<2Q", *tensor.shape))
        digest.update(tensor.detach().numpy())
    return digest.hexdigest()


def _chain_sha(hashes):
    digest = hashlib.sha256()
    for batch_sha in hashes:
        digest.update(bytes.fromhex(batch_sha))
    return digest.hexdigest()


def _events(steps, layers):
    # Fractions keep both OOD sizes exposed to low, medium and high spikes.
    points = sorted({max(2, round(steps * fraction)) for fraction in (0.19, 0.37, 0.56, 0.74, 0.91)})
    return {step: (f"blocks.{index % layers}", SPIKE_FACTORS[index % len(SPIKE_FACTORS)])
            for index, step in enumerate(points)}


class _DataLedger:
    def __init__(self):
        self.partitions = defaultdict(list)

    def make(self, role, config, seed, kind, steps, *, batch_size=1, dirty=False):
        shard = f"stabilizer-v1/{role}"
        stream = lm_tasks.make_batches(config, seed, shard, kind, steps=steps, batch_size=batch_size)
        if dirty:
            rng = np.random.default_rng(seed % 2**64)
            pairs = tuple((inputs, (targets + torch.from_numpy(rng.integers(
                1, config.vocab_size, size=targets.shape, dtype=np.int64))) % config.vocab_size)
                          for inputs, targets in stream)
            if any(torch.any(clean_y == dirty_y) for (_, clean_y), (_, dirty_y) in zip(stream, pairs, strict=True)):
                raise RuntimeError("Dirty batch targets must differ from their source at every position")
            records = tuple(lm_tasks.BatchRecord(record.record_id + ":dirty", content_sha)
                            for record, content_sha in zip(stream.records, lm_tasks._sample_hashes(pairs), strict=True))
            stream = lm_tasks.BatchStream(pairs, records, seed, shard, "random_nonmatching_targets",
                                          lm_tasks._batch_order_hash(pairs))
        self.partitions[role].append(stream)
        return stream

    def audit(self):
        seeds = {role: tuple(stream.seed for stream in streams) for role, streams in self.partitions.items()}
        report = lm_tasks.check_isolation(self.partitions, seeds)
        stream_rows = []
        owners = {"seed": set(), "record_id": set(), "content": set()}
        collisions = dict.fromkeys(owners, 0)
        for role, streams in self.partitions.items():
            for stream in streams:
                fields = {"seed": (stream.seed,), "record_id": stream.record_ids, "content": stream.content_hashes}
                for name, values in fields.items():
                    for value in values:
                        collisions[name] += value in owners[name]
                        owners[name].add(value)
                batches_match = lm_tasks._batch_order_hash(stream) == stream.batch_order_hash
                report["passed"] = report["passed"] and batches_match
                stream_rows.append(dict(role=role, **stream.summary, batches_match=batches_match,
                                        actual_first_xy_sha256=_batch_sha(*stream[0]),
                                        records=tuple(tuple(record) for record in stream.records)))
        report["passed"] = report["passed"] and not any(collisions.values())
        report["status"] = "ok" if report["passed"] else "failed"
        report.update(streams=stream_rows, collisions=collisions)
        return report


@dataclass(frozen=True)
class _Case:
    config: lm_tasks.LMConfig
    seed: int
    model_seed: int
    model_id: str
    scenario: str
    training: tuple
    val_old: tuple
    val_new: tuple
    spike_events: dict
    expected_batch_sha: tuple


def _cases(ledger, stage, model_id, seed, model_seed, data_seed, steps, budget):
    config = MODEL_CONFIGS[model_id]
    events = _events(steps, config.layers)
    label = f"{stage}-{model_id}"
    train = ledger.make(f"{label}-train", config, data_seed, "old", steps, batch_size=budget.batch_size)
    dirty = ledger.make(f"{label}-dirty", config, data_seed + 1, "new", len(events),
                        batch_size=budget.batch_size, dirty=True)
    val_old = ledger.make(f"{label}-val-old", config, data_seed + 2, "old", 1, batch_size=budget.val_sequences)
    val_new = ledger.make(f"{label}-val-new", config, data_seed + 3, "new", 1, batch_size=budget.val_sequences)
    return _case_variants(model_id, seed, model_seed, train, dirty, val_old, val_new, events)


def _case_variants(model_id, seed, model_seed, train, dirty, val_old, val_new, events):
    clean_pairs = tuple(train)
    dirty_at = dict(zip(events, dirty, strict=True))
    dirty_pairs = tuple(dirty_at.get(step, pair) for step, pair in enumerate(train, 1))
    cases = {}
    for scenario in SCENARIOS:
        contaminated = scenario == "heterogeneous_spike"
        pairs = dirty_pairs if contaminated else clean_pairs
        cases[scenario] = _Case(MODEL_CONFIGS[model_id], seed, model_seed, model_id, scenario,
                                pairs, val_old[0], val_new[0], events if contaminated else {},
                                tuple(_batch_sha(*pair) for pair in pairs))
    return cases


class _InvocationAudit:
    """Count invocations on the real model and capture actual minibatch tensors."""

    def __init__(self, model):
        self.model = model
        self.phase = "outside"
        self.forward = self.backward = self.evaluation = self.outside = 0
        self.module_calls = 0
        self.actual_inputs = None
        self.original_forward = model.forward
        self.had_instance_forward = "forward" in vars(model)
        self.instance_forward = vars(model).get("forward")
        model.forward = self._forward
        self.handle = model.register_forward_hook(self._module_forward)

    def _forward(self, *inputs, **kwargs):
        if self.phase == "train":
            self.forward += 1
            self.actual_inputs = inputs[0] if inputs else kwargs["tokens"]
        elif self.phase == "eval":
            self.evaluation += 1
        else:
            self.outside += 1
        logits = self.original_forward(*inputs, **kwargs)
        if self.phase == "train":
            logits.register_hook(self._backward)
        return logits

    def _module_forward(self, _model, _inputs, _logits):
        self.module_calls += 1

    def _backward(self, gradient):
        self.backward += 1

    def batch_sha(self, targets):
        return _batch_sha(self.actual_inputs, targets)

    def require_one_step(self, previous_forward, previous_backward):
        if (self.forward - previous_forward, self.backward - previous_backward) != (1, 1):
            raise RuntimeError("Every training step requires exactly one real model forward and backward")

    def close(self):
        self.handle.remove()
        if self.had_instance_forward:
            self.model.forward = self.instance_forward
        else:
            del self.model.forward


def _evaluate(model, audit, case):
    before = audit.evaluation
    audit.phase = "eval"
    try:
        old_nll = lm_tasks.validation_loss(model, (case.val_old,))
        new_nll = lm_tasks.validation_loss(model, (case.val_new,))
    finally:
        audit.phase = "outside"
    if audit.evaluation - before != 2:
        raise RuntimeError("Independent evaluation must use one real forward per validation stream")
    return {"old_nll": old_nll, "new_nll": new_nll, "old_ppl": lm_tasks._ppl(old_nll),
            "new_ppl": lm_tasks._ppl(new_nll)}


def _groups(model):
    by_layer = defaultdict(list)
    matrices = []
    ordered_layers = ("embedding", *(f"blocks.{index}" for index in range(model.config.layers)), "head")
    for name, parameter in model.named_parameters():
        if name.startswith("blocks."):
            layer = name.rsplit(".", maxsplit=2)[0]
            if parameter.ndim == 2:
                matrices.append(parameter)
        else:
            layer = "embedding" if "embedding" in name else "head"
        by_layer[layer].append(parameter)
    return ordered_layers, tuple(tuple(by_layer[layer]) for layer in ordered_layers), tuple(matrices)


def _norms(parameters):
    return torch.stack(torch._foreach_norm(parameters)).numpy().astype(np.float64, copy=False)


def _tally(labels, predictions):
    labels, predictions = np.asarray(labels, dtype=bool), np.asarray(predictions, dtype=bool)
    tp = int((labels & predictions).sum())
    fp = int((~labels & predictions).sum())
    fn = int((labels & ~predictions).sum())
    tn = int((~labels & ~predictions).sum())
    return _confusion(tp, fp, fn, tn)


def _confusion(tp, fp, fn, tn):
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "tpr": tp / (tp + fn) if tp + fn else None,
            "fpr": fp / (fp + tn) if fp + tn else None, "precision": tp / (tp + fp) if tp + fp else None}


def _finite_mean(values):
    finite = [value for value in values if value is not None and math.isfinite(value)]
    return mean(finite) if finite else None


def _controller(method, candidate, fitted, legacy):
    if method == controllers.GLOBAL_CLIP:
        return controllers.Stabilizer(method, clip_max_norm=candidate)
    if method == controllers.AUTOCLIP:
        threshold, min_scale = candidate
        return controllers.Stabilizer(method, autoclip_threshold=threshold, autoclip_min_scale=min_scale)
    if method == controllers.NEURAL:
        return controllers.Stabilizer(method, fitted=fitted, neural_strength=candidate)
    if method == controllers.LEGACY:
        return controllers.Stabilizer(method, fitted=legacy, legacy_shrink=candidate)
    return controllers.Stabilizer(method)


def _actual_threshold(controller):
    index = {controllers.NEURAL: 3, controllers.LEGACY: 0, controllers.GLOBAL_CLIP: 0,
             controllers.AUTOCLIP: 1}.get(controller.method)
    return None if index is None else controller.scale_config[index].item()


def _finite(value):
    return value if math.isfinite(value) else None


def _oscillation(losses):
    deltas = [abs(after - before) for before, after in zip(losses, losses[1:])
              if before is not None and after is not None]
    tail = deltas[len(deltas) // 3:]
    return float(np.percentile(tail, 90)) if tail else None


def _fsd_scales(step, layer_names):
    pattern = (1.0, 0.12, 1.0, 0.4, 0.7, 1.0)
    return tuple(pattern[(step + index) % len(pattern)] if layer.startswith("blocks.") else 1.0
                 for index, layer in enumerate(layer_names))


def _runtime_storage_report(controller):
    report = controller.audit()
    return {name: report[name] for name in ("passed", "budget_bytes", "trainable_parameter_bytes",
                                             "runtime_trainable_parameter_bytes", "persistent_state_bytes",
                                             "auxiliary_state_bytes", "allocations") if name in report}


def _spike_detection(layer_names, layer_flags, spike_events):
    spike_labels = [step in spike_events for step in range(1, len(layer_flags) + 1)]
    step_flags = [any(flags) for flags in layer_flags]
    by_layer = {}
    for index, layer in enumerate(layer_names):
        labels = [spike_events.get(step, (None,))[0] == layer for step in range(1, len(layer_flags) + 1)]
        flags = [values[index] for values in layer_flags]
        by_layer[layer] = _tally(labels, flags)
    layer_total = _confusion(*(sum(by_layer[layer][key] for layer in layer_names)
                               for key in ("tp", "fp", "fn", "tn")))
    events = []
    for step, (target, factor) in spike_events.items():
        if step > len(layer_flags):
            continue
        active = [layer for layer, flag in zip(layer_names, layer_flags[step - 1], strict=True) if flag]
        events.append({"step": step, "target_layer": target, "gradient_factor": factor,
                       "alerted_layers": active, "target_only": active == [target]})
    return {"step": _tally(spike_labels, step_flags), "layer": layer_total, "by_layer": by_layer,
            "events": events, "exact_localizations": sum(event["target_only"] for event in events),
            "global_alerts_on_spike_steps": sum(len(event["alerted_layers"]) == len(layer_names) for event in events)}


def _run_trial(case, engine_name, method, lr, *, candidate=None, fitted=None, legacy=None,
               collect=False, fsd_position=None, record_train_trace=False, sealed_fingerprint=None):
    started = perf_counter()
    model = lm_tasks.make_model(case.config, case.model_seed)
    initial_hash = lm_tasks.fingerprint_tensors(model.state_dict())
    layer_names, groups, matrices = _groups(model)
    engine = AdafactorEngine(groups) if engine_name == "adafactor" else MuonAdamWEngine(groups, matrices)
    for name, group in zip(layer_names, engine.param_groups, strict=True):
        group["layer"] = name
    layer_parameters = dict(zip(layer_names, groups, strict=True))
    controller = _controller(method, candidate, fitted, legacy)
    audit = _InvocationAudit(model)
    expected_fingerprint = controller.expected_fingerprint if sealed_fingerprint is None else sealed_fingerprint
    expected_threshold = _actual_threshold(controller)
    freeze_checks = {"before_evaluation": 0, "before_update": 0, "at_end": 0}
    fingerprints = {}
    storage_checks = defaultdict(int)
    peak_storage = {"persistent_state_bytes": -1}
    peak_storage_at = None
    train_audit_seconds = 0.0

    def verify(phase):
        observed = controllers.verify_frozen_controller(controller, expected_fingerprint)
        if _actual_threshold(controller) != expected_threshold:
            raise RuntimeError("The threshold used for stepping differs from its frozen value")
        freeze_checks[phase] += 1
        fingerprints[phase] = observed

    event_before_policy = None
    current_step = 0

    def scan_storage(phase):
        nonlocal peak_storage, peak_storage_at
        report = _runtime_storage_report(controller)
        storage_checks[phase] += 1
        if not report["passed"]:
            raise RuntimeError(f"Controller backing storage exceeds the budget or cannot be audited at {phase}, step {current_step}")
        if report["persistent_state_bytes"] > peak_storage["persistent_state_bytes"]:
            peak_storage, peak_storage_at = report, {"phase": phase, "step": current_step}
        return report

    def before_engine_step():
        nonlocal train_audit_seconds
        audit_started = perf_counter()
        verify("before_update")
        scan_storage("before_update")
        if event_before_policy is not None:
            layer_name, post_injection_norm = event_before_policy
            event_gradients = tuple(parameter.grad for parameter in layer_parameters[layer_name])
            post_policy_norm = float(np.linalg.norm(_norms(event_gradients)))
            injected[-1]["observed_target_gradient_scale_at_engine"] = post_policy_norm / post_injection_norm
            injected[-1]["applied_group_lrs_at_engine"] = [group["lr"] for group in engine.param_groups]
        train_audit_seconds += perf_counter() - audit_started

    engine.before_step = before_engine_step
    losses, features, consumed, layer_flags = [], [], [], []
    injected, train_trace = [], []
    train_seconds = controller_seconds = scoring_seconds = engine_seconds = 0.0
    eval_seconds = 0.0
    stopped = False
    try:
        eval_started = perf_counter()
        verify("before_evaluation")
        scan_storage("before_initial_evaluation")
        initial = _evaluate(model, audit, case)
        eval_seconds += perf_counter() - eval_started
        for step, (tokens, targets) in enumerate(case.training, 1):
            current_step = step
            step_started = perf_counter()
            model.zero_grad(set_to_none=True)
            previous_forward, previous_backward = audit.forward, audit.backward
            audit.phase = "train"
            logits = model(tokens)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            audit_started = perf_counter()
            audit.require_one_step(previous_forward, previous_backward)
            actual_batch = audit.batch_sha(targets)
            if actual_batch != case.expected_batch_sha[step - 1]:
                raise RuntimeError(f"Actual model input and loss target differ from the frozen batch at step {step}")
            consumed.append(actual_batch)
            train_audit_seconds += perf_counter() - audit_started
            loss_value = _finite(loss.item())
            losses.append(loss_value)
            if loss_value is None:
                audit.phase = "outside"
                stopped = True
                train_seconds += perf_counter() - step_started
                break
            if step == 1 and any(parameter.grad is None or parameter.grad.dtype != torch.float32
                                 for group in groups for parameter in group):
                raise RuntimeError("The real backward must populate every parameter gradient in FP32")

            event_before_policy = None
            if step in case.spike_events:
                layer, factor = case.spike_events[step]
                grads = tuple(parameter.grad for parameter in layer_parameters[layer])
                audit_started = perf_counter()
                before = np.linalg.norm(_norms(grads))
                train_audit_seconds += perf_counter() - audit_started
                torch._foreach_mul_(grads, factor)
                audit_started = perf_counter()
                after = np.linalg.norm(_norms(grads))
                ratio = after / before if before > 0.0 else float("nan")
                if not math.isclose(ratio, factor, rel_tol=1e-5):
                    raise RuntimeError(f"Failed to realize local gradient multiple at step {step}")
                injected.append({"step": step, "layer": layer, "expected_gradient_factor": factor,
                                 "observed_gradient_factor": float(ratio), "actual_dirty_xy_sha256": actual_batch})
                event_before_policy = (layer, float(after))
                train_audit_seconds += perf_counter() - audit_started

            engine.prepare(lr)
            audit_started = perf_counter()
            scan_storage("before_controller")
            train_audit_seconds += perf_counter() - audit_started
            audit_before_engine = train_audit_seconds
            if fsd_position is None:
                observation = controller.step(engine, loss.detach(), collect=collect)
                if tuple(observation.layer_names) != layer_names:
                    raise RuntimeError("Controller output layer order differs from model layer order")
                scales = observation.scales
                controller_seconds += observation.controller_seconds
                scoring_seconds += observation.scoring_seconds
                engine_seconds += observation.engine_seconds - (train_audit_seconds - audit_before_engine)
                if collect:
                    features.append(observation.features)
                applied_lrs = observation.applied_group_lrs
            else:
                scales = _fsd_scales(step, layer_names)
                engine_started = perf_counter()
                engine.step(scales=scales, fsd_position=fsd_position)
                engine_seconds += perf_counter() - engine_started - (train_audit_seconds - audit_before_engine)
                applied_lrs = tuple(lr * scale if fsd_position == "post" else lr for scale in scales)

            audit_started = perf_counter()
            scan_storage("after_controller")
            audit.require_one_step(previous_forward, previous_backward)
            train_audit_seconds += perf_counter() - audit_started
            audit.phase = "outside"
            elapsed = perf_counter() - step_started
            train_seconds += elapsed
            flags = tuple(scale < 1.0 - INTERVENTION_EPSILON for scale in scales)
            layer_flags.append(flags)
            if record_train_trace:
                train_trace.append({"step": step, "loss": loss_value, "scales": scales, "effective_group_lrs": applied_lrs})

        eval_started = perf_counter()
        verify("before_evaluation")
        scan_storage("before_final_evaluation")
        final = _evaluate(model, audit, case)
        eval_seconds += perf_counter() - eval_started
        verify("at_end")
        final_storage = scan_storage("at_end")
    finally:
        audit.close()

    consumed_steps = len(consumed)
    optimized_steps = len(layer_flags)
    if (audit.forward != consumed_steps or audit.backward != consumed_steps or audit.outside or audit.evaluation != 4
            or audit.module_calls != audit.forward + audit.evaluation):
        raise RuntimeError("Unexpected invocation outside the frozen training and evaluation budget")
    nonfinite_final = any(value is None for value in (final["old_nll"], final["new_nll"]))
    severe = any(final[metric] - initial[metric] >= SEVERE_NLL_RISE
                 for metric in ("old_nll", "new_nll") if final[metric] is not None and initial[metric] is not None)
    metrics = {"initial": initial, "final": final, "val_loss": final["old_nll"], "val_ppl": final["old_ppl"],
               "val_new_loss": final["new_nll"], "val_new_ppl": final["new_ppl"],
               "nonfinite": stopped or nonfinite_final, "severe_nll_regression": severe,
               "diverged_or_severe": stopped or nonfinite_final or severe,
               "training_loss_oscillation_p90": _oscillation(losses),
               "first_train_nll": losses[0], "last_train_nll": losses[-1]}
    budget = {**peak_storage, "peak_storage_at": peak_storage_at, "storage_checks": dict(storage_checks),
              "peak_persistent_state_bytes": peak_storage["persistent_state_bytes"],
              "final_persistent_state_bytes": final_storage["persistent_state_bytes"]}
    budget.update({"forward_calls_per_step": 1, "backward_calls_per_step": 1, "train_forward_calls": audit.forward,
                   "train_backward_calls": audit.backward, "evaluation_forward_calls": audit.evaluation,
                   "outside_forward_calls": audit.outside, "model_module_forward_calls": audit.module_calls,
                   "train_seconds": train_seconds, "train_audit_seconds": train_audit_seconds,
                   "step_ms": (train_seconds - train_audit_seconds) * 1000.0 / consumed_steps,
                   "audit_step_ms": train_audit_seconds * 1000.0 / consumed_steps,
                   "actual_step_ms_with_audit": train_seconds * 1000.0 / consumed_steps,
                   "controller_step_ms": controller_seconds * 1000.0 / max(optimized_steps, 1),
                   "scoring_step_ms": scoring_seconds * 1000.0 / max(optimized_steps, 1),
                   "engine_step_ms": engine_seconds * 1000.0 / max(optimized_steps, 1),
                   "evaluation_seconds": eval_seconds})
    budget["controller_wall_seconds"] = controller_seconds
    data = {"initial_weights_sha256": initial_hash, "first_actual_xy_sha256": consumed[0],
            "first_expected_xy_sha256": case.expected_batch_sha[0],
            "actual_consumed_xy_sha256": _chain_sha(consumed),
            "expected_consumed_xy_sha256": _chain_sha(case.expected_batch_sha[:consumed_steps]),
            "frozen_full_training_xy_sha256": _chain_sha(case.expected_batch_sha),
            "old_validation_xy_sha256": _batch_sha(*case.val_old), "new_validation_xy_sha256": _batch_sha(*case.val_new),
            "injected": injected}
    result = {"seed": case.seed, "model_seed": case.model_seed, "model": case.model_id, "engine": engine_name,
              "scenario": case.scenario, "method": method, "candidate": candidate, "nominal_lr": lr,
              "planned_steps": len(case.training), "executed_steps": consumed_steps, "optimizer_updates": optimized_steps,
              "train_tokens": consumed_steps * case.training[0][1].numel(), "metrics": metrics,
              "spike_detection": _spike_detection(layer_names, layer_flags, case.spike_events),
              "budget": budget, "data": data, "frozen_controller": {"expected_sha256": expected_fingerprint,
                  "actual_sha256": fingerprints, "checks": freeze_checks, "actual_threshold": expected_threshold},
              "outer_seconds": perf_counter() - started}
    if record_train_trace:
        result["train_trace"] = train_trace
    if collect:
        return result, torch.stack(features)
    return result


def _fit_models(ledger, budget, fit_seed, quick):
    started = perf_counter()
    cases = _cases(ledger, "fit", "2x64", fit_seed, fit_seed, 91, budget.fit_steps, budget)
    case = cases["heterogeneous_spike"]
    fitted, reports = {}, {}
    for index, engine in enumerate(ENGINES):
        trajectory, features = _run_trial(case, engine, controllers.BARE, NORMAL_LRS[engine][1], collect=True)
        layers = ("embedding", *(f"blocks.{index}" for index in range(case.config.layers)), "head")
        targets = torch.ones(features.shape[:-1], dtype=torch.float32)
        for step, (layer, factor) in case.spike_events.items():
            targets[step - 1, layers.index(layer)] = max(0.10, factor**-0.5)
        fitted[engine] = controllers.fit_neural_stabilizer(features, targets, seed=27183 + index,
                                                           rounds=45 if quick else 160)
        fit = fitted[engine]
        reports[engine] = {"sha256": fit.sha256, "fit_seconds": fit.fit_seconds, "fit_metrics": fit.fit_metrics,
                           "parameter_bytes": fit.parameter_bytes, "scale_config": fit.scale_config.tolist(),
                           "weights": [tensor.tolist() for tensor in fit.weights],
                           "fit_rows": list(features.shape), "fitting_trajectory": trajectory,
                           "target_rule": "Only the actual injected layer gets max(0.1, 1/sqrt(spike_factor))"}
    legacy = controllers.load_legacy_predictor()
    report = {"seed": fit_seed, "fitting_steps_per_engine": budget.fit_steps, "per_engine": reports,
              "legacy_64b": {"sha256": legacy.sha256, "coefficient_sha256": legacy.coefficient_sha256,
                             "parameter_bytes": legacy.parameter_bytes, "source": legacy.source,
                             "fit_seconds": legacy.fit_seconds, "scale_config": legacy.scale_config.tolist()},
              "outer_seconds": perf_counter() - started}
    return fitted, legacy, report


def _score(row):
    metrics = row["metrics"]
    final = (metrics["final"]["old_nll"], metrics["final"]["new_nll"])
    mean_nll = mean(final) if all(value is not None for value in final) else 100.0
    return mean_nll + 2.0 * metrics["diverged_or_severe"]


def _high_lr_signal(row, base):
    high, reference = row["metrics"], base["metrics"]
    volatility = high["training_loss_oscillation_p90"]
    base_volatility = reference["training_loss_oscillation_p90"]
    extra_oscillation = volatility - base_volatility if base_volatility is not None and volatility is not None else None
    objective_delta = _score(row) - _score(base)
    return {"qualifies": high["nonfinite"] or high["severe_nll_regression"] or objective_delta >= OSCILLATION_EXCESS
            or (extra_oscillation is not None and extra_oscillation >= OSCILLATION_EXCESS
                and volatility >= 1.30 * base_volatility),
            "delta_dev_objective": objective_delta, "extra_loss_jump_p90": extra_oscillation}


def _develop(ledger, budget, dev_seed, fitted, legacy):
    started = perf_counter()
    cases = _cases(ledger, "dev", "2x64", dev_seed, dev_seed, 191, budget.dev_steps, budget)
    results, choices = {}, {}
    for engine in ENGINES:
        base_trials = [_run_trial(cases["clean_normal_lr"], engine, controllers.BARE, lr) for lr in NORMAL_LRS[engine]]
        base = min(base_trials, key=_score)
        base_lr = base["nominal_lr"]
        high_trials = [_run_trial(cases["aggressive_high_lr"], engine, controllers.BARE, lr) for lr in HIGH_LRS[engine]]
        high_screen = [_high_lr_signal(row, base) for row in high_trials]
        qualifying = [index for index, signal in enumerate(high_screen) if signal["qualifies"]]
        if qualifying:
            aggressive_index = qualifying[0]
        else:
            aggressive_index = max(range(len(high_trials)), key=lambda index: _score(high_trials[index]))
        high_lr = high_trials[aggressive_index]["nominal_lr"]
        scenario_lrs = dict(zip(SCENARIOS, (base_lr, high_lr, base_lr), strict=True))

        selected = {controllers.BARE: None}
        methods = {controllers.BARE: [{"candidate": row["nominal_lr"], "objective": _score(row), "rows": [row]}
                                      for row in base_trials]}
        for method, grid in POLICY_GRIDS.items():
            method_trials = []
            for candidate in grid:
                rows = [_run_trial(case, engine, method, scenario_lrs[scenario], candidate=candidate,
                                   fitted=fitted[engine], legacy=legacy) for scenario, case in cases.items()]
                method_trials.append({"candidate": candidate, "objective": mean(map(_score, rows)), "rows": rows})
            selected[method] = min(method_trials, key=lambda row: row["objective"])["candidate"]
            methods[method] = method_trials
        choices[engine] = {"scenario_lrs": scenario_lrs, "methods": selected}
        results[engine] = {"base_lr": base_lr, "aggressive_lr": high_lr, "aggressive_qualified": bool(qualifying),
                           "aggressive_trials": [{**signal, "row": row}
                                                 for signal, row in zip(high_screen, high_trials, strict=True)],
                           "selected": selected, "candidates": methods}
    return choices, {"seed": dev_seed, "steps": budget.dev_steps, "per_engine": results,
                     "candidate_count_per_strategy": len(next(iter(POLICY_GRIDS.values()))),
                     "selection": "Bare selects shared base LR from three candidates on clean development. Each other strategy selects one of three visible knobs by mean unweighted scenario score at shared base/high rates. Score is mean old/new NLL plus two for the frozen severe/nonfinite rule. Aggressive LR is the smallest of three separate bare probes with severe/nonfinite, score gap >= 0.20, or loss-jump p90 >= 1.30x and 0.20 higher than the base.",
                     "outer_seconds": perf_counter() - started}


def _formal_cases(ledger, seeds, budget):
    cases = []
    for seed in seeds:
        for index, (model_id, steps) in enumerate(zip(MODELS, (budget.long_steps, budget.wide_steps), strict=True)):
            cases.extend(_cases(ledger, "formal", model_id, seed, seed, 1000 * seed + 320 + 10 * index,
                                steps, budget).values())
    return cases


def _fsd_cases(ledger, seeds, budget):
    config = MODEL_CONFIGS["2x64"]
    result = []
    for seed in seeds:
        data_seed = 1000 * seed + 440
        batches = ledger.make("fsd-2x64-train", config, data_seed, "old", budget.fsd_steps, batch_size=budget.batch_size)
        old = ledger.make("fsd-2x64-val-old", config, data_seed + 1, "old", 1, batch_size=budget.val_sequences)
        new = ledger.make("fsd-2x64-val-new", config, data_seed + 2, "new", 1, batch_size=budget.val_sequences)
        training = tuple(batches)
        result.append(_Case(config, seed, seed, "2x64", "fsd_momentum_position", training, old[0], new[0], {},
                            tuple(_batch_sha(*batch) for batch in training)))
    return result


def _fsd_experiment(cases, normal_lr):
    rows = []
    for case in cases:
        for multiple in FSD_MULTIPLIERS:
            paired = {position: _run_trial(case, "muon_adamw", controllers.BARE, normal_lr * multiple,
                                           fsd_position=position, record_train_trace=True)
                      for position in ("pre", "post")}
            pre, post = paired.values()
            matched = (pre["data"] == post["data"]
                       and [row["scales"] for row in pre["train_trace"]] == [row["scales"] for row in post["train_trace"]])
            rows.append({"seed": case.seed, "lr_multiplier": multiple, "paired_inputs_and_scales": matched, **paired})
    return {"engine": "muon_adamw", "model": "2x64", "base_lr": normal_lr, "multipliers": FSD_MULTIPLIERS,
            "scale_source": "Identical exogenous layer-shifted periodic scale on Muon blocks for each arm, LR multiplier and seed",
            "placement": {"pre": "Scale raw Muon matrix gradients entering the EMA and Nesterov expression",
                          "post": "Scale the final matrix parameter delta after Nesterov and five Newton–Schulz iterations",
                          "adamw": "Identical unscaled LR on all non-Muon tensors in both arms"}, "rows": rows}


def _sum_confusions(rows, path):
    return _confusion(*(sum(row["spike_detection"][path][key] for row in rows) for key in ("tp", "fp", "fn", "tn")))


def _summarize(formal):
    groups = defaultdict(list)
    for row in formal:
        groups[(row["model"], row["engine"], row["scenario"], row["method"])].append(row)
    results = []
    for (model, engine, scenario, method), rows in groups.items():
        metrics = {name: {key: _finite_mean(row["metrics"][name][key] for row in rows)
                          for key in ("old_nll", "old_ppl", "new_nll", "new_ppl")}
                   for name in ("initial", "final")}
        stability = {f"{key}_rate": mean(row["metrics"][key] for row in rows)
                     for key in ("nonfinite", "severe_nll_regression", "diverged_or_severe")}
        results.append({"model": model, "engine": engine, "scenario": scenario, "method": method,
                        "trials": len(rows), "metrics": metrics, "stability": stability,
                        "spike_detection": {"step": _sum_confusions(rows, "step"),
                                            "layer": _sum_confusions(rows, "layer"),
                                            "exact_localizations": sum(row["spike_detection"]["exact_localizations"] for row in rows),
                                            "global_alerts_on_spike_steps": sum(row["spike_detection"]["global_alerts_on_spike_steps"] for row in rows)},
                        "max_controller_bytes": max(row["budget"]["persistent_state_bytes"] for row in rows),
                        "median_step_ms": median(row["budget"]["step_ms"] for row in rows),
                        "median_audit_step_ms": median(row["budget"]["audit_step_ms"] for row in rows),
                        "median_actual_step_ms_with_audit": median(row["budget"]["actual_step_ms_with_audit"] for row in rows),
                        "median_controller_step_ms": median(row["budget"]["controller_step_ms"] for row in rows),
                        "outer_seconds": sum(row["outer_seconds"] for row in rows)})
    return results


def _head_to_head(formal):
    compared = defaultdict(dict)
    for row in formal:
        if row["method"] in (controllers.NEURAL, controllers.AUTOCLIP):
            compared[(row["model"], row["engine"], row["scenario"], row["seed"])][row["method"]] = row
    paired = defaultdict(list)
    for (model, engine, scenario, seed), methods in compared.items():
        neural, auto = methods[controllers.NEURAL], methods[controllers.AUTOCLIP]
        deltas = {}
        for metric in ("old_nll", "new_nll"):
            n, a = neural["metrics"]["final"][metric], auto["metrics"]["final"][metric]
            deltas[metric + "_delta"] = n - a if n is not None and a is not None else None
        paired[(model, engine, scenario)].append({"seed": seed, **deltas})
    return [{"model": key[0], "engine": key[1], "scenario": key[2], "per_seed": rows,
             "mean_old_nll_delta_neural_minus_autoclip": _finite_mean(row["old_nll_delta"] for row in rows),
             "mean_new_nll_delta_neural_minus_autoclip": _finite_mean(row["new_nll_delta"] for row in rows),
             "neural_old_nll_wins": sum(row["old_nll_delta"] is not None and row["old_nll_delta"] < 0 for row in rows),
             "neural_new_nll_wins": sum(row["new_nll_delta"] is not None and row["new_nll_delta"] < 0 for row in rows)}
            for key, rows in paired.items()]


def _same_case(formal):
    groups = defaultdict(list)
    for row in formal:
        groups[(row["seed"], row["model"], row["scenario"])].append(row)
    keys = ("initial_weights_sha256", "first_actual_xy_sha256", "frozen_full_training_xy_sha256",
            "old_validation_xy_sha256", "new_validation_xy_sha256")
    return all(all(len({row["data"][key] for row in case}) == 1 for key in keys) for case in groups.values())


def _gates(formal, fsd, data, dev, fitted, engine_checks, budget, seeds, quick, choices_unchanged):
    combinations = {(seed, model, engine, scenario, method) for seed in seeds for model in MODELS
                    for engine in ENGINES for scenario in SCENARIOS for method in METHODS}
    actual_combinations = {(row["seed"], row["model"], row["engine"], row["scenario"], row["method"]) for row in formal}
    trial_rows = [*formal, *(pair[position] for pair in fsd["rows"] for position in ("pre", "post"))]
    results = {
        "full_factorial_coverage": len(formal) == len(combinations) and actual_combinations == combinations,
        "live_data_isolation": data["passed"],
        "same_case_initial_weights_and_live_batches": _same_case(formal),
        "one_training_forward_and_backward": all(row["budget"]["train_forward_calls"] == row["executed_steps"]
                                                  == row["budget"]["train_backward_calls"]
                                                  and row["budget"]["evaluation_forward_calls"] == 4
                                                  and row["budget"]["model_module_forward_calls"] == row["executed_steps"] + 4
                                                  and row["budget"]["outside_forward_calls"] == 0 for row in trial_rows),
        "frozen_before_eval_update_and_end": all(row["frozen_controller"]["checks"] == {
            "before_evaluation": 2, "before_update": row["optimizer_updates"], "at_end": 1}
            and set(row["frozen_controller"]["actual_sha256"].values()) == {row["frozen_controller"]["expected_sha256"]}
            for row in trial_rows),
        "recursive_storage_budget": all(row["budget"]["passed"] and row["budget"]["peak_persistent_state_bytes"] <= 2048
                                        and row["budget"]["runtime_trainable_parameter_bytes"] == 0
                                        and row["budget"]["storage_checks"] == {
                                            "before_initial_evaluation": 1, "before_final_evaluation": 1, "at_end": 1,
                                            "before_controller": row["optimizer_updates"], "before_update": row["optimizer_updates"],
                                            "after_controller": row["optimizer_updates"],
                                        } for row in trial_rows),
        "actual_ordered_batch_fingerprints": all(row["data"]["first_actual_xy_sha256"] == row["data"]["first_expected_xy_sha256"]
                                                 and row["data"]["actual_consumed_xy_sha256"] == row["data"]["expected_consumed_xy_sha256"]
                                                 for row in trial_rows),
        "same_learning_rate_per_engine_scenario": all(row["nominal_lr"] == (
            dev["per_engine"][row["engine"]]["aggressive_lr" if row["scenario"] == "aggressive_high_lr" else "base_lr"])
            for row in formal),
        "development_candidates_per_strategy": all(len(candidates) == dev["candidate_count_per_strategy"]
                                                   for report in dev["per_engine"].values()
                                                   for candidates in report["candidates"].values()),
        "aggressive_lr_qualified_on_independent_development": quick or all(
            row["aggressive_qualified"] for row in dev["per_engine"].values()),
        "fit_fingerprints_unchanged": all(controllers.Stabilizer(controllers.NEURAL, fitted=fit).audit()["passed"]
                                          for fit in fitted.values()),
        "selected_controller_recipes_unchanged": choices_unchanged,
        "actual_heterogeneous_spikes_and_local_factors": all(
            len(row["data"]["injected"]) == sum(step <= row["optimizer_updates"] for step in _events(
                row["planned_steps"], MODEL_CONFIGS[row["model"]].layers)) if row["scenario"] == "heterogeneous_spike"
            else not row["data"]["injected"] for row in formal),
        "five_to_seven_times_and_cross_width": 5 <= budget.long_steps / budget.fit_steps <= 7
        and all(row["planned_steps"] == (budget.long_steps if row["model"] == "2x64" else budget.wide_steps) for row in formal),
        "full_trajectory_or_recorded_nonfinite": all(row["planned_steps"] == row["optimizer_updates"]
                                                      or row["metrics"]["nonfinite"] for row in trial_rows),
        "fsd_matched_actual_inputs_and_positions": engine_checks["actual_fsd_positions_passed"]
        and len(fsd["rows"]) == len(seeds) * len(FSD_MULTIPLIERS)
        and all(row["paired_inputs_and_scales"] for row in fsd["rows"]),
        "muon_fp32_quintic_reference": engine_checks["passed"],
        "autoclip_actual_gradient_clip_and_lr_shrink": all(
            any(event["observed_target_gradient_scale_at_engine"] < 1.0 - INTERVENTION_EPSILON
                and all(lr < min(row["nominal_lr"], event["step"]**-0.5) if row["engine"] == "adafactor"
                        else lr < row["nominal_lr"] for lr in event["applied_group_lrs_at_engine"])
                for event in row["data"]["injected"])
            for row in formal if row["method"] == controllers.AUTOCLIP and row["scenario"] == "heterogeneous_spike"
            and not row["metrics"]["nonfinite"]),
    }
    return {"passed": all(results.values()), **results}


def run_stabilizer(seeds, device="cpu", *, quick=False) -> dict:
    """Run and return a JSON-serializable stability experiment with sealed evidence."""
    started = perf_counter()
    seeds = tuple(seeds)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0 for seed in seeds):
        raise ValueError("seeds must be nonempty and contain nonnegative integers")
    seeds = tuple(map(int, seeds))
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    if torch.device(device) != torch.device("cpu"):
        raise ValueError("The stabilizer experiment uses the CPU-only FP32 Muon path")
    budget = _budget(quick)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        engine_checks = check_muon_engine()
        if not engine_checks["passed"]:
            raise RuntimeError(f"CPU Muon reference mismatch: {engine_checks}")
        measurements = measure_muon_threads()
        # Use one thread for the whole experiment. The measurements show the
        # matrix cost at 1, 2 and 4 threads and remain outside timed trials.
        torch.set_num_threads(1)
        ledger = _DataLedger()
        fit_seed = next(seed for seed in range(91001, 91002 + len(seeds)) if seed not in seeds)
        dev_seed = next(seed for seed in range(92001, 92003 + len(seeds)) if seed not in seeds and seed != fit_seed)
        fitted, legacy, fit_report = _fit_models(ledger, budget, fit_seed, quick)
        choices, development = _develop(ledger, budget, dev_seed, fitted, legacy)
        recipe_hashes = {engine: {method: _controller(method, candidate, fitted[engine], legacy).expected_fingerprint
                                  for method, candidate in choice["methods"].items()} for engine, choice in choices.items()}
        development["frozen_recipe_sha256"] = recipe_hashes
        selection_hash = lm_tasks.fingerprint_tensors((choices, recipe_hashes))
        development["frozen_selection_sha256"] = selection_hash
        if not quick and not all(row["aggressive_qualified"] for row in development["per_engine"].values()):
            details = {engine: [(trial["row"]["nominal_lr"], trial["delta_dev_objective"], trial["extra_loss_jump_p90"])
                                for trial in row["aggressive_trials"]] for engine, row in development["per_engine"].items()}
            raise RuntimeError(f"Bare engines did not reach the predeclared aggressive development criterion: {details}")
        cases = _formal_cases(ledger, seeds, budget)
        fsd_cases = _fsd_cases(ledger, seeds, budget)
        isolation_before = ledger.audit()
        if not isolation_before["passed"]:
            raise RuntimeError(f"Live training/validation data were not isolated: {isolation_before['errors']}")

        formal_started = perf_counter()
        formal = []
        for case in cases:
            for engine, choice in choices.items():
                shift = seeds.index(case.seed) % len(METHODS)
                ordered_methods = (*METHODS[shift:], *METHODS[:shift])
                for method in ordered_methods:
                    formal.append(_run_trial(case, engine, method, choice["scenario_lrs"][case.scenario],
                                             candidate=choice["methods"][method], fitted=fitted[engine], legacy=legacy,
                                             sealed_fingerprint=recipe_hashes[engine][method]))
        formal_seconds = perf_counter() - formal_started
        fsd_started = perf_counter()
        fsd = _fsd_experiment(fsd_cases, choices["muon_adamw"]["scenario_lrs"]["clean_normal_lr"])
        fsd["outer_seconds"] = perf_counter() - fsd_started
        isolation_after = ledger.audit()
        isolation_before["matches_at_end"] = isolation_before == isolation_after
        isolation_before["passed"] = isolation_before["passed"] and isolation_before["matches_at_end"]
        choices_unchanged = selection_hash == lm_tasks.fingerprint_tensors((choices, recipe_hashes))
        gates = _gates(formal, fsd, isolation_before, development, fitted, engine_checks, budget, seeds, quick, choices_unchanged)
        return {
            "config": {"device": "cpu", "quick": quick, "seeds": seeds, "budget": asdict(budget),
                       "fit_to_long_ratio": budget.long_steps / budget.fit_steps,
                       "models": {name: asdict(config) for name, config in MODEL_CONFIGS.items()},
                       "engines": ENGINES, "methods": METHODS, "scenarios": SCENARIOS, "torch_threads": 1,
                       "muon_4x128_matrix_only_ms_by_threads": measurements, "muon_reference": engine_checks,
                       "severe_rule": "Nonfinite training/final NLL, or final old or new NLL >= its paired initial NLL + 0.50",
                       "spike_rule": "Deterministic random nonmatching next-token labels on a separate dirty batch and a gradient multiplier on exactly one block at the same step, shared across all methods and widths",
                       "intervention_rule": "Any reported actual policy scale more than 1e-6 below one. Only the injected block is the layer-level positive, and phases without spikes have only negatives.",
                       "momentum_feature_limit": "Adafactor has no first moment, so its momentum cosine is zero. The previous actual update/weight RMS ratio is estimated by eight fixed coordinates per tensor.",
                       "step_time_scope": "step_ms includes the real training forward and backward, spike injection, controller inference and optimizer update. Measured protocol scanning and verification appear separately in audit_step_ms and are included in actual_step_ms_with_audit. Validation and model setup are timed outside training steps.",
                       "unverified": ["Real text and pretrained-model transfer", "Accelerators and production-scale throughput",
                                      "Statistical generalization beyond three seeds and the fixed synthetic regimes"]},
            "gates": gates, "data_isolation": isolation_before, "fit": fit_report, "development": development,
            "formal": formal, "summary": _summarize(formal), "head_to_head": _head_to_head(formal),
            "fsd_momentum": fsd, "formal_seconds": formal_seconds, "outer_seconds": perf_counter() - started,
        }
    finally:
        torch.set_num_threads(previous_threads)
