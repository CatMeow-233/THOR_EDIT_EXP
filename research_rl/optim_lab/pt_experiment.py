"""Isolated fit, development, and out-of-distribution pretraining protocol."""

from __future__ import annotations

import json
import math
import operator
import statistics
from dataclasses import asdict, dataclass
from itertools import combinations
from time import perf_counter

import torch
from torch.nn import functional as F

from .baselines import build_baseline
from .lm_tasks import BatchStream, LMConfig, check_isolation, checkpoint_at_time, fingerprint_tensors, make_batches, make_model
from .memory_audit import audit_optimizer, check_budget
from .pretrain_opt import FIT_CANDIDATES, STATIC_COEFFICIENTS, PretrainLowmemOptimizer


SKELETON = "pretrain_lowmem_skeleton_only"
FITTED = "pretrain_fitted_lowmem_opt"
METHODS = (
    "adamw_fp32", "adafactor_factored", "lion_fp32", "muon_adamw_hybrid",
    SKELETON, FITTED,
)
LR_GRIDS = dict(zip(METHODS, (
    (0.0007, 0.002, 0.005), (0.007, 0.02, 0.06),
    (0.0001, 0.0003, 0.001), (0.001, 0.003, 0.009),
    (0.001, 0.003, 0.009), (0.001, 0.003, 0.009),
), strict=True))
FIT_LR = 0.003
WEIGHT_DECAY = 0.01
BATCH_SIZE = 2
TIME_POINTS = (0.01, 0.02, 0.04, 0.08, 0.12, 0.20, 0.30, 0.45, 0.60, 0.90, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0)
QUICK_TIME_POINTS = (0.0, 0.002, 0.004, 0.006, 0.008) + TIME_POINTS
SAMPLE_MIN_GAP = 0.004
EARLY_PROBE_STEPS = (1, 2, 4, 8)
WIDE_WALL_SECONDS = 0.5
QUICK_WIDE_WALL_SECONDS = 0.25
WIDE_WALL_SAFETY_STEPS = 2048
QUICK_WIDE_WALL_SAFETY_STEPS = 512
WIDE_WALL_EARLY_STEPS = tuple(range(1, 9))
WIDE_WALL_PROBE_STRIDE = 8


def _batch_sha(batches):
    return fingerprint_tensors(tuple(fingerprint_tensors(batch) for batch in batches))


@dataclass(frozen=True)
class Stream(BatchStream):
    batches_rejected: int
    sealed_batch_hashes: tuple[str, ...] = ()

    def audit(self):
        return {
            **self.summary,
            "batches_rejected_for_duplicate_content": self.batches_rejected,
            "record_ids": list(self.record_ids), "content_hashes": list(self.content_hashes),
        }


@dataclass
class TrialData:
    config: LMConfig
    model_seed: int
    train: Stream
    validation: tuple[Stream, ...]
    validation_batches: tuple


class DataLedger:
    """Use independent shared generators and reject exact cross-stream duplicates."""

    def __init__(self, device):
        self.device = device
        self.seen_content = set()
        self.seeds = set()

    def seed(self, namespace, seed=0):
        value = int(fingerprint_tensors(("optim_lab/pretrain", namespace, seed))[:15], 16)
        if value in self.seeds:
            raise RuntimeError("seed collision between independent pretraining streams")
        self.seeds.add(value)
        return value

    def stream(self, config, seed, shard, kind, *, steps):
        batches, records = [], []
        generation, rejected = 0, 0
        while len(batches) < steps:
            generated = make_batches(
                config, seed, f"{shard}/{generation}", kind,
                steps=steps - len(batches), batch_size=BATCH_SIZE,
            )
            for index, (x, y) in enumerate(generated):
                batch_records = generated.records[index * BATCH_SIZE:(index + 1) * BATCH_SIZE]
                hashes = {record.content_hash for record in batch_records}
                if len(hashes) != BATCH_SIZE or hashes & self.seen_content:
                    rejected += 1
                    continue
                self.seen_content.update(hashes)
                batches.append((x, y))
                records.extend(batch_records)
            generation += 1
        inputs, targets = zip(*batches, strict=True)
        device_batches = tuple(zip(
            torch.stack(inputs).to(self.device).unbind(),
            torch.stack(targets).to(self.device).unbind(),
            strict=True,
        ))
        seals = tuple(fingerprint_tensors(batch) for batch in batches)
        return Stream(device_batches, tuple(records), seed, shard, kind, fingerprint_tensors(seals), rejected, seals)

    def trial(self, config, name, kind, *, user_seed=0, steps, val_steps, val_shards=1):
        init_seed = self.seed(f"{name}/init", user_seed)
        train = self.stream(config, self.seed(f"{name}/train", user_seed), f"{name}/train", kind, steps=steps)
        validation = tuple(
            self.stream(
                config, self.seed(f"{name}/val/{shard}", user_seed), f"{name}/val/{shard}",
                kind, steps=val_steps,
            )
            for shard in range(val_shards)
        )
        # Concatenation preserves the original sample dimension and causal boundaries.
        validation_batches = tuple(
            tuple(torch.cat(tensors) for tensors in zip(*stream.batches, strict=True))
            for stream in validation
        )
        return TrialData(config, init_seed, train, validation, validation_batches)


def _data_audit(data):
    return {
        "model_seed": data.model_seed,
        "train": data.train.audit(),
        "validation": [stream.audit() for stream in data.validation],
    }


def _partition_audit(partitions):
    streams, seeds = {}, {}
    for partition, trials in partitions.items():
        for i, trial in enumerate(trials):
            role = f"{partition}/{i}"
            streams[f"{role}/train"] = trial.train
            seeds[f"{role}/train"] = [trial.model_seed, trial.train.seed]
            for shard, stream in enumerate(trial.validation):
                streams[f"{role}/val/{shard}"] = stream
                seeds[f"{role}/val/{shard}"] = [stream.seed]
    isolation = check_isolation(streams, seeds)

    identities = {}
    for name in partitions:
        roles = [role for role in streams if role.startswith(f"{name}/")]
        identities[name] = (
            {seed for role in roles for seed in seeds[role]},
            {record for role in roles for record in streams[role].record_ids},
            {content for role in roles for content in streams[role].content_hashes},
        )
    comparisons = []
    for left, right in combinations(identities, 2):
        overlaps = [len(a & b) for a, b in zip(identities[left], identities[right], strict=True)]
        comparisons.append(dict(left=left, right=right, seed_overlap=overlaps[0], id_overlap=overlaps[1],
                                content_overlap=overlaps[2], passed=not any(overlaps)))
    return {**isolation, "partition_pairs": comparisons}


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def _loss_metrics(per_sequence, severe_loss):
    loss = per_sequence.mean().item()
    if not math.isfinite(loss):
        return dict(status="nonfinite_validation_loss", loss=None, val_ppl=None,
                    loss_se=None, val_ppl_se=None, sequences=per_sequence.numel())
    se = per_sequence.std(unbiased=True).item() / math.sqrt(per_sequence.numel())
    ppl = math.exp(loss) if loss < 709.0 else None
    ppl_se = ppl * se if ppl is not None else None
    return dict(status="severe_validation_loss" if loss > severe_loss else "ok",
                loss=loss, val_ppl=ppl, loss_se=se,
                val_ppl_se=ppl_se if ppl_se is not None and math.isfinite(ppl_se) else None,
                sequences=per_sequence.numel())


@torch.no_grad()
def _evaluate(model, batches, severe_loss, device):
    model.eval()
    per_shard = []
    for inputs, targets in batches:
        logits = model(inputs)
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        per_shard.append(loss.mean(dim=1).cpu().double())
    model.train()
    combined = _loss_metrics(torch.cat(per_shard), severe_loss)
    if len(per_shard) > 1:
        combined["per_shard"] = [_loss_metrics(losses, severe_loss) for losses in per_shard]
    _sync(device)
    return combined


def _optimizer(method, model, lr, coefficients):
    if method in (SKELETON, FITTED):
        recipe = STATIC_COEFFICIENTS if method == SKELETON else coefficients
        return PretrainLowmemOptimizer(model.parameters(), lr, coefficients=recipe, weight_decay=WEIGHT_DECAY)
    return build_baseline(method, model, lr, weight_decay=WEIGHT_DECAY)


class _ForwardAudit:
    def __init__(self):
        self.phase = "outside"
        self.step_calls = 0
        self.eval_calls = 0
        self.outside_calls = 0
        self.eval_passed = True
        self.targets = None
        self.batch_hash = None
        self.batch_hash_seconds = 0.0
        self.calls_per_step = []
        self.consumed_batch_hashes = []

    def count(self, _model, _args):
        if self.phase == "train":
            self.step_calls += 1
        elif self.phase == "validation":
            self.eval_calls += 1
        else:
            self.outside_calls += 1

    def capture_batch(self, _model, args):
        if self.targets is not None and self.batch_hash is None:
            started = perf_counter()
            self.batch_hash = fingerprint_tensors((args[0], self.targets))
            self.batch_hash_seconds += perf_counter() - started

    def checkpoint(self, model, data, severe_loss, device, step, train_seconds):
        before = self.eval_calls
        self.phase = "validation"
        started = perf_counter()
        try:
            measurement = _evaluate(model, data.validation_batches, severe_loss, device)
        finally:
            self.phase = "outside"
        elapsed = perf_counter() - started
        calls = self.eval_calls - before
        if calls != len(data.validation_batches):
            self.eval_passed = False
            measurement.update(status="validation_forward_budget_exceeded", loss=None, val_ppl=None,
                               loss_se=None, val_ppl_se=None)
        return dict(step=step, train_seconds=train_seconds, eval_seconds=elapsed,
                    eval_forward_calls=calls, **measurement)


def _run_trial(data, device, method, lr, coefficients, *, measure_checkpoints=False, wall_budget=None):
    preparation_started = perf_counter() if wall_budget is not None else None
    model = make_model(data.config, data.model_seed, device)
    initial_hash = fingerprint_tensors(model.state_dict())
    validation_hash = _batch_sha(data.validation_batches) if wall_budget is not None else None
    audit = _ForwardAudit()
    with model.register_forward_pre_hook(audit.count, prepend=True):
        optimizer = _optimizer(method, model, lr, coefficients)
        with model.register_forward_pre_hook(audit.capture_batch):
            result = _train_trial(
                model, optimizer, data, device, audit, measure_checkpoints or wall_budget is not None,
                wall_budget=wall_budget, preparation_started=preparation_started,
            )
    if wall_budget is not None:
        result["validation_batches_sha256"] = validation_hash
    return dict(method=method, lr=lr, model_initial_sha256=initial_hash,
                memory=audit_optimizer(optimizer, model), **result)


def _train_trial(model, optimizer, data, device, audit, measure_checkpoints, *, wall_budget, preparation_started):
    lowmem = isinstance(optimizer, PretrainLowmemOptimizer)
    coeff_before = optimizer.coefficient_sha256() if lowmem else None
    severe_loss = max(2 * math.log(data.config.vocab_size), math.log(data.config.vocab_size) + 5)
    checkpoints = []
    train_seconds, eval_seconds = 0.0, 0.0
    next_sample = SAMPLE_MIN_GAP
    status, failure_step = "ok", None
    train_loss = None
    tokens = 0
    step_completion_seconds = []
    _sync(device)
    preparation_seconds = perf_counter() - preparation_started if wall_budget is not None else None
    if audit.outside_calls:
        status, failure_step = "unexpected_forward_outside_training_or_validation", 0
    elif measure_checkpoints and wall_budget is None:
        checkpoint = audit.checkpoint(model, data, severe_loss, device, 0, 0.0)
        eval_seconds += checkpoint["eval_seconds"]
        checkpoints.append(checkpoint)
        if checkpoint["status"] != "ok":
            status, failure_step = checkpoint["status"], 0

    for step, batch in enumerate(data.train.batches, start=1):
        if not audit.eval_passed or audit.outside_calls:
            break
        inputs, targets = batch
        audit.phase = "train"
        audit.step_calls = 0
        audit.batch_hash = None
        hash_seconds_before = audit.batch_hash_seconds
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        audit.targets = targets
        try:
            logits = model(inputs)
        finally:
            audit.targets = None
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()
        _sync(device)
        train_loss = loss.detach().item()
        train_seconds += perf_counter() - started - (audit.batch_hash_seconds - hash_seconds_before)
        audit.phase = "outside"
        audit.calls_per_step.append(audit.step_calls)
        audit.consumed_batch_hashes.append(audit.batch_hash)
        tokens += targets.numel()
        if wall_budget is not None:
            step_completion_seconds.append(train_seconds)
        if audit.step_calls != 1 or audit.batch_hash is None:
            status, failure_step = "forward_budget_exceeded", step
            break
        if not math.isfinite(train_loss):
            if status == "ok":
                status, failure_step = "nonfinite_train_loss", step
            break
        if train_loss > severe_loss and status == "ok":
            status, failure_step = "severe_train_loss", step
        if wall_budget is not None and train_seconds > wall_budget:
            break
        if wall_budget is None:
            sample_step = step in EARLY_PROBE_STEPS
        else:
            sample_step = step in WIDE_WALL_EARLY_STEPS or step % WIDE_WALL_PROBE_STRIDE == 0
        if measure_checkpoints and (sample_step or train_seconds >= next_sample):
            checkpoint = audit.checkpoint(model, data, severe_loss, device, step, train_seconds)
            if wall_budget is not None:
                checkpoint.update(train_tokens=tokens, train_epochs=step / len(data.train))
            eval_seconds += checkpoint["eval_seconds"]
            checkpoints.append(checkpoint)
            if checkpoint["status"] != "ok" and (status == "ok" or not audit.eval_passed):
                status, failure_step = checkpoint["status"], step
            next_sample = train_seconds + min(0.075, max(SAMPLE_MIN_GAP, 0.08 * train_seconds))
        if wall_budget is not None and train_seconds >= wall_budget:
            break

    steps = len(audit.calls_per_step)
    if wall_budget is not None:
        selected = checkpoint_at_time(checkpoints, wall_budget)
        if status == "ok" and train_seconds < wall_budget:
            status, failure_step = "safety_step_cap_reached", steps
        if status == "ok" and selected is None:
            status = "no_positive_checkpoint_at_deadline"
        final = selected if selected is not None else dict(
            status=status, step=None, train_seconds=None, eval_seconds=None, eval_forward_calls=0,
            loss=None, val_ppl=None, val_ppl_se=None,
        )
    elif status in {"forward_budget_exceeded", "unexpected_forward_outside_training_or_validation"}:
        final = dict(status=status, step=steps, train_seconds=train_seconds, eval_seconds=None,
                     eval_forward_calls=0, loss=None, val_ppl=None, val_ppl_se=None)
    elif checkpoints and checkpoints[-1]["step"] == steps:
        final = checkpoints[-1]
    else:
        final = audit.checkpoint(model, data, severe_loss, device, steps, train_seconds)
        eval_seconds += final["eval_seconds"]
        checkpoints.append(final)
    if final["status"] != "ok" and (status == "ok" or not audit.eval_passed):
        status, failure_step = final["status"], steps

    coeff_after = optimizer.coefficient_sha256() if lowmem else None
    result = {
        "status": status, "failure_step": failure_step,
        "budget_train_steps": len(data.train.batches), "train_steps": steps, "train_tokens": tokens,
        "ordered_consumed_batches_sha256": fingerprint_tensors(tuple(audit.consumed_batch_hashes)),
        "forward_calls_per_step": audit.calls_per_step, "eval_forward_calls": audit.eval_calls,
        "outside_forward_calls": audit.outside_calls,
        "forward_audit_passed": audit.eval_passed and audit.outside_calls == 0
        and all(count == 1 for count in audit.calls_per_step)
        and None not in audit.consumed_batch_hashes,
        "train_seconds": train_seconds, "evaluation_seconds": eval_seconds,
        "batch_hash_audit_seconds": audit.batch_hash_seconds,
        "evaluation_count": len(checkpoints),
        "tokens_per_second": tokens / train_seconds if train_seconds else None,
        "last_train_loss": train_loss if train_loss is not None and math.isfinite(train_loss) else None,
        "val_loss": final["loss"], "val_ppl": final["val_ppl"], "val_ppl_se": final["val_ppl_se"],
        "final_validation": final, "time_samples": checkpoints if measure_checkpoints else [],
        "coefficients_tensor_bytes": optimizer.coefficients.untyped_storage().nbytes() if lowmem else None,
        "coefficients_sha256_before": coeff_before, "coefficients_sha256_after": coeff_after,
        "coefficients_frozen": coeff_before == coeff_after if lowmem else None,
    }
    if wall_budget is not None:
        selected_step = final["step"]
        selected_seconds = final["train_seconds"]
        result.update(
            wall_budget_seconds=wall_budget, preparation_seconds=preparation_seconds,
            step_completion_train_seconds=step_completion_seconds,
            train_epochs=steps / len(data.train),
            completion_overshoot_seconds=max(0.0, train_seconds - wall_budget),
            selected_step=selected_step, selected_train_seconds=selected_seconds,
            sampling_lag_seconds=wall_budget - selected_seconds if selected_seconds is not None else None,
            selected_train_tokens=final.get("train_tokens"), selected_epochs=final.get("train_epochs"),
            selected_batch_prefix_sha256=fingerprint_tensors(tuple(audit.consumed_batch_hashes[:selected_step]))
            if selected_step is not None else None,
            stop_reason="wall_budget_reached" if train_seconds >= wall_budget else status,
        )
    return result


def _trial_score(result):
    return result["val_loss"] if result["status"] == "ok" else math.inf


def _fit(data, device):
    trials = []
    for coefficients in FIT_CANDIDATES:
        result = _run_trial(data, device, FITTED, FIT_LR, coefficients)
        trials.append(dict(coefficients=list(coefficients), **result))
    best = min(trials, key=_trial_score)
    status = "ok" if best["status"] == "ok" else "all_trials_unstable"
    return tuple(best["coefficients"]) if status == "ok" else None, {
        "status": status, "configured_lr": FIT_LR,
        "selection_rule": "minimum mean held-out fit-only NLL; ties use listed candidate order",
        "selected_coefficients": best["coefficients"] if status == "ok" else None,
        "selected_coefficients_sha256": best["coefficients_sha256_before"] if status == "ok" else None,
        "data": _data_audit(data), "trials": trials,
    }


def _dev(data, device, coefficients):
    selected, trials = {}, {}
    for method in METHODS:
        if coefficients is None and method == FITTED:
            trials[method] = [dict(lr=lr, status="fit_failed") for lr in LR_GRIDS[method]]
            selected[method] = None
            continue
        trials[method] = [_run_trial(data, device, method, lr, coefficients) for lr in LR_GRIDS[method]]
        best = min(trials[method], key=_trial_score)
        selected[method] = best["lr"] if best["status"] == "ok" else None
    return selected, {
        "status": "ok" if all(lr is not None for lr in selected.values()) else "no_valid_candidate",
        "selection_rule": "minimum mean held-out dev NLL per method; ties use listed candidate order",
        "candidate_count_per_method": len(LR_GRIDS[METHODS[0]]),
        "selected_lr": selected, "data": _data_audit(data), "trials": trials,
    }


def _time_point(runs, target, *, trained_only):
    at_target = {}
    for method, run in runs.items():
        trained = [row for row in run["time_samples"] if row["step"] > 0 and row["status"] == "ok"]
        prefix = checkpoint_at_time(trained if trained_only else run["time_samples"], target)
        first_trained_seconds = trained[0]["train_seconds"] if trained else None
        if prefix is None:
            at_target[method] = {
                "status": "no_trained_checkpoint_at_or_before_target" if trained_only else "no_valid_prior_sample",
                "step": None, "train_seconds": None, "eval_seconds": None, "sampling_lag_seconds": None,
                "loss": None, "val_ppl": None, "val_ppl_se": None,
                "first_trained_checkpoint_seconds": first_trained_seconds,
            }
            continue
        next_checkpoint = next((row for row in trained if row["train_seconds"] > target), None)
        at_target[method] = {
            **prefix, "sampling_lag_seconds": target - prefix["train_seconds"],
            "first_trained_checkpoint_seconds": first_trained_seconds,
            "next_trained_checkpoint_seconds": next_checkpoint["train_seconds"] if next_checkpoint else None,
            "reached_step_cap": prefix["step"] == run["budget_train_steps"],
        }
    status = "ok" if all(row["status"] == "ok" for row in at_target.values()) else "incomplete_checkpoints"
    return dict(status=status, target_train_seconds=target, methods=at_target)


def _wall_clock(runs, time_points):
    if len(runs) != len(METHODS) or any(
        not run.get("forward_audit_passed") or run["train_steps"] != run["budget_train_steps"] for run in runs.values()
    ):
        return dict(status="incomplete_methods", common_train_seconds=None, points=[],
                    endpoint=dict(status="incomplete_methods", target_train_seconds=None, methods={}),
                    step_capped_endpoint=None)
    cap = min(run["train_seconds"] for run in runs.values())
    points = [_time_point(runs, target, trained_only=False) for target in time_points if target <= cap]
    endpoint = _time_point(runs, cap, trained_only=True)
    first_steps = [row["train_seconds"] for run in runs.values() for row in run["time_samples"] if row["step"] == 1]
    step_capped_target = max((cap, *first_steps))
    step_capped_endpoint = (
        _time_point(runs, step_capped_target, trained_only=True) if step_capped_target > cap else None
    )
    return dict(status="ok", common_train_seconds=cap, points=points, endpoint=endpoint,
                step_capped_endpoint=step_capped_endpoint)


def _formal_case(data, device, coefficients, selected, rotation, time_points):
    order = METHODS[rotation:] + METHODS[:rotation]
    runs = {
        method: _run_trial(data, device, method, selected[method], coefficients, measure_checkpoints=True)
        if selected[method] is not None else {
            "method": method, "lr": None, "status": "dev_selection_failed", "val_ppl": None,
            "train_steps": 0, "train_seconds": None, "tokens_per_second": None, "forward_calls_per_step": [],
            "forward_audit_passed": False,
            "model_initial_sha256": None, "ordered_consumed_batches_sha256": None,
        }
        for method in order
    }
    data_summary = _data_audit(data)
    expected_hash = data_summary["train"]["batch_order_hash"]
    initial_hashes = {run["model_initial_sha256"] for run in runs.values()}
    ordered_batch_hashes = {
        method: run["ordered_consumed_batches_sha256"] for method, run in runs.items()
    }
    same_initialization = len(initial_hashes) == 1 and None not in initial_hashes
    same_full_batches = all(batch_hash == expected_hash for batch_hash in ordered_batch_hashes.values())
    forward_audit_passed = all(run["forward_audit_passed"] for run in runs.values())
    if not forward_audit_passed:
        status = "forward_audit_failed"
    elif not (same_initialization and same_full_batches):
        status = "sealed_inputs_mismatch"
    else:
        status = "ok" if all(run["status"] == "ok" for run in runs.values()) else "unstable_or_unavailable"
    ref = runs[METHODS[0]].get("memory", {}).get("actual_optimizer_state_bytes")
    for run in runs.values():
        if "memory" in run:
            memory = run["memory"]
            gate = check_budget(memory["actual_optimizer_state_bytes"], ref)
            memory.update(reference_bytes=ref, ratio_vs_adamw_fp32=gate["ratio"])
            memory["gates"]["memory_budget"] = gate
    skeleton_bytes = runs[SKELETON].get("memory", {}).get("actual_optimizer_state_bytes")
    fitted_bytes = runs[FITTED].get("memory", {}).get("actual_optimizer_state_bytes")
    return {
        "status": status,
        "model": asdict(data.config), "data": data_summary, "method_run_order": list(order),
        "runs": runs, "equal_wall_clock": _wall_clock(runs, time_points),
        "paired_audit": {
            "same_model_initialization": same_initialization,
            "same_full_ordered_batches": same_full_batches,
            "planned_batch_sha256": expected_hash, "consumed_batch_sha256": ordered_batch_hashes,
            "all_step_forward_counts_passed": forward_audit_passed,
        },
        "lowmem_audit": {
            "same_skeleton_and_fitted_state_bytes": skeleton_bytes is not None and skeleton_bytes == fitted_bytes,
            "skeleton_budget": check_budget(skeleton_bytes, ref), "fitted_budget": check_budget(fitted_bytes, ref),
        },
    }


def _wall_run_gates(run, data, wall_budget, fitted_sha):
    completed = run["train_steps"]
    selected = run["selected_step"]
    times = run["step_completion_train_seconds"]
    samples = run["time_samples"]
    seals = data.train.sealed_batch_hashes
    expected_consumed = fingerprint_tensors(seals[:completed])
    expected_selected = fingerprint_tensors(seals[:selected]) if selected is not None else None
    run["expected_consumed_batch_prefix_sha256"] = expected_consumed
    run["expected_selected_batch_prefix_sha256"] = expected_selected
    prefixes_match = (
        len(seals) == len(data.train) and fingerprint_tensors(seals) == data.train.batch_order_hash
        and run["ordered_consumed_batches_sha256"] == expected_consumed
        and expected_selected is not None and run["selected_batch_prefix_sha256"] == expected_selected
    )
    latest = checkpoint_at_time(samples, wall_budget)
    sampled_steps = {sample["step"] for sample in samples}
    required_steps = {
        step for step, t in enumerate(times, 1)
        if t <= wall_budget and (step in WIDE_WALL_EARLY_STEPS or step % WIDE_WALL_PROBE_STRIDE == 0)
    }
    frozen = True
    if run["method"] in (SKELETON, FITTED):
        frozen = run["coefficients_frozen"] is True and run["coefficients_sha256_before"] is not None
        if run["method"] == FITTED:
            frozen = frozen and run["coefficients_sha256_before"] == fitted_sha
    return {
        "one_forward_per_completed_step": run["forward_audit_passed"]
        and completed == len(run["forward_calls_per_step"]) and all(count == 1 for count in run["forward_calls_per_step"]),
        "sealed_training_prefix": prefixes_match,
        "frozen_coefficients": frozen,
        "wall_budget_reached_before_safety_cap": (
            run["status"] == "ok" and len(times) == completed and 0 < completed < len(data.train)
            and times[-1] == run["train_seconds"] >= wall_budget
            and all(t < wall_budget for t in times[:-1])
        ),
        "latest_positive_actual_checkpoint": (
            latest is not None and run["final_validation"] == latest and latest["step"] > 0
            and math.isfinite(latest["val_ppl"]) and required_steps <= sampled_steps
            and all(0 < sample["step"] <= len(times)
                    and sample["train_seconds"] == times[sample["step"] - 1] <= wall_budget for sample in samples)
        ),
    }


def _wide_wall_case(data, device, coefficients, selected, fitted_sha, wall_budget, rotation):
    order = METHODS[rotation:] + METHODS[:rotation]
    validation_sha = _batch_sha(data.validation_batches)
    runs = {}
    for method in order:
        if selected[method] is None:
            runs[method] = {"method": method, "lr": None, "status": "dev_selection_failed",
                            "wall_budget_seconds": wall_budget, "gates": {"selected_lr": False}}
            continue
        run = _run_trial(data, device, method, selected[method], coefficients, wall_budget=wall_budget)
        run["gates"] = _wall_run_gates(run, data, wall_budget, fitted_sha)
        run["gates"]["selected_lr"] = run["lr"] == selected[method]
        runs[method] = run
    initial_hashes = {run.get("model_initial_sha256") for run in runs.values()}
    gates = {
        "same_model_initialization": len(initial_hashes) == 1 and None not in initial_hashes,
        "same_independent_heldout": all(run.get("validation_batches_sha256") == validation_sha for run in runs.values()),
        "all_methods_passed": all(all(run["gates"].values()) for run in runs.values()),
    }
    return {
        "status": "ok" if all(gates.values()) else "failed",
        "model": asdict(data.config), "data": _data_audit(data), "method_run_order": list(order),
        "wall_budget_seconds": wall_budget, "safety_max_steps": len(data.train),
        "heldout_batches_sha256": validation_sha, "gates": gates, "runs": runs,
    }


def _wide_matched_wall(ledger, config, seeds, device, coefficients, selected, fitted_sha, *, quick, val_steps):
    wall_budget = QUICK_WIDE_WALL_SECONDS if quick else WIDE_WALL_SECONDS
    safety_steps = QUICK_WIDE_WALL_SAFETY_STEPS if quick else WIDE_WALL_SAFETY_STEPS
    started = perf_counter()
    trials, cases = [], []
    for index, seed in enumerate(seeds):
        data_started = perf_counter()
        data = ledger.trial(config, "wide_matched_wall", "ood", user_seed=seed,
                            steps=safety_steps, val_steps=val_steps)
        _sync(device)
        data_preparation_seconds = perf_counter() - data_started
        trials.append(data)
        case = _wide_wall_case(data, device, coefficients, selected, fitted_sha, wall_budget, index % len(METHODS))
        cases.append(dict(seed=seed, data_preparation_seconds=data_preparation_seconds, **case))
    return {
        "status": "ok" if all(case["status"] == "ok" for case in cases) else "failed",
        "protocol": "matched_training_wall",
        "model": asdict(config), "wall_budget_seconds": wall_budget, "safety_max_steps": safety_steps,
        "clock": "synchronized forward, backward and optimizer update wall, including optimizer prediction when used; preparation, evaluation, and input hashing are measured separately",
        "checkpoint_selection": "latest positive evaluated checkpoint completed at or before the common deadline",
        "checkpoint_schedule": {
            "early_steps": list(WIDE_WALL_EARLY_STEPS),
            "stride_steps": WIDE_WALL_PROBE_STRIDE,
            "adaptive_train_time_seconds": f"min(0.075, max({SAMPLE_MIN_GAP}, 0.08 * latest_sample_time))",
        },
        "in_flight_policy": "one in-flight step may complete past the deadline without an evaluation",
        "epoch_definition": "fraction of the sealed training stream consumed in one pass",
        "elapsed_seconds": perf_counter() - started,
        "cases": cases,
    }, trials


def _scale_test(coefficients, device):
    generator = torch.Generator().manual_seed(1803)
    reference = torch.randn(4, 256, generator=generator).to(device)
    gradients = [torch.randn(4, 256, generator=generator).to(device) for _ in range(8)]
    expected = torch.nn.Parameter(reference.clone())
    left = PretrainLowmemOptimizer([expected], coefficients=coefficients)
    expected_before = left.coefficient_sha256()
    for gradient in gradients:
        expected.grad = gradient
        left.step()

    factors = (2.0**-8, 2.0**-4, 2.0**4, 2.0**8)
    actual = torch.nn.Parameter(reference.clone())
    right = PretrainLowmemOptimizer([actual], coefficients=coefficients)
    actual_before = right.coefficient_sha256()
    for step, gradient in enumerate(gradients):
        block_factors = torch.tensor(factors, device=device).roll(step).reshape(-1, 1)
        actual.grad = gradient * block_factors
        right.step()
    delta = (expected.detach() - actual.detach()).abs().max().item()
    momentum_delta = (left.state[expected]["ema"].float() - right.state[actual]["ema"].float()).abs().max().item()
    passed = (delta <= 1e-6 and momentum_delta <= 5e-3
              and expected_before == left.coefficient_sha256() == actual_before == right.coefficient_sha256())
    return {
        "status": "ok" if passed else "failed", "passed": passed,
        "factors": list(factors), "steps": len(gradients), "block_size": 256,
        "parameter_absolute_tolerance": 1e-6, "bf16_momentum_absolute_tolerance": 5e-3,
        "max_parameter_absolute_error": delta if math.isfinite(delta) else None,
        "max_bf16_momentum_absolute_error": momentum_delta if math.isfinite(momentum_delta) else None,
    }


def _formal_summary(cases):
    means = {}
    for method in METHODS:
        runs = [case["runs"][method] for case in cases]
        stable = [run for run in runs if run["status"] == "ok"]
        ppls = [run["val_ppl"] for run in stable]
        means[method] = {
            "status": "ok" if len(stable) == len(cases) else "unstable_or_unavailable",
            "stable_seeds": len(stable), "requested_seeds": len(cases),
            "mean_val_ppl": statistics.mean(ppls) if ppls else None,
            "std_val_ppl": statistics.stdev(ppls) if len(ppls) > 1 else None,
            "mean_tokens_per_second": statistics.mean(run["tokens_per_second"] for run in stable) if stable else None,
            "optimizer_state_bytes": [run.get("memory", {}).get("actual_optimizer_state_bytes") for run in runs],
        }
    return means


def _protocol_gates(formal, fit, dev, partition_audit, scaling):
    cases = [case for block in formal.values() for case in block["cases"]]
    dev_runs = [run for trials in dev["trials"].values() for run in trials]
    formal_runs = [run for case in cases for run in case["runs"].values()]
    fitted_runs = [
        *[run for run in dev["trials"][FITTED] if "coefficients_frozen" in run],
        *[case["runs"][FITTED] for case in cases],
    ]
    fit_sha = fit["selected_coefficients_sha256"]
    return {
        "independent_data": partition_audit["passed"],
        "fit_and_dev_complete": fit["status"] == dev["status"] == "ok",
        "observed_forward_budget": all(
            run.get("forward_audit_passed") and len(run["forward_calls_per_step"]) == run["budget_train_steps"]
            for run in [*fit["trials"], *dev_runs, *formal_runs]
        ),
        "outer_fit_wall_measured": fit["wall_seconds"] >= (
            fit["data_preparation_wall_seconds"]
            + sum(run["train_seconds"] + run["evaluation_seconds"] for run in fit["trials"])
        ) > 0,
        "gradient_scale": all(audit["status"] == "ok" for audit in scaling.values()),
        "identical_formal_initialization_and_batches": all(
            case["paired_audit"]["same_model_initialization"] and case["paired_audit"]["same_full_ordered_batches"]
            for case in cases
        ),
        "fitted_coefficients_frozen": fit_sha is not None and all(
            run.get("coefficients_frozen") and run.get("coefficients_sha256_before") == fit_sha
            for run in fitted_runs
        ),
        "same_lowmem_skeleton_and_half_adamw_budget": all(
            audit["same_skeleton_and_fitted_state_bytes"]
            and audit["skeleton_budget"]["passed"] is True
            and audit["fitted_budget"]["passed"] is True
            for audit in (case["lowmem_audit"] for case in cases)
        ),
        "equal_wall_clock_observed": all(case["equal_wall_clock"]["status"] == "ok" for case in cases),
    }


def _conclusions(formal, fit):
    comparisons = {}
    for name, block in formal.items():
        comparisons[name] = {}
        for reference in (SKELETON, "adamw_fp32"):
            paired = []
            for case in block["cases"]:
                control = case["runs"][reference]
                fitted = case["runs"][FITTED]
                delta = fitted["val_ppl"] - control["val_ppl"] if fitted["status"] == control["status"] == "ok" else None
                paired.append({
                    "seed": case["seed"], "val_ppl_difference": delta,
                    "status": "ok" if delta is not None else "unavailable",
                })
            deltas = [pair["val_ppl_difference"] for pair in paired if pair["status"] == "ok"]
            comparisons[name][reference] = {
                "status": "ok" if len(deltas) == len(paired) else "incomplete",
                "mean_fitted_minus_reference_val_ppl": statistics.mean(deltas) if deltas else None,
                "fitted_lower_ppl_seeds": sum(delta < 0 for delta in deltas), "pairs": paired,
            }
    return {
        "scope": "synthetic causal language modeling on the declared grammar shifts",
        "fitted_coefficients_differ_from_static": (
            tuple(fit["selected_coefficients"]) != STATIC_COEFFICIENTS if fit["selected_coefficients"] is not None else None
        ),
        "equal_steps": comparisons,
    }


def run_experiment(seeds, device, *, quick):
    device = torch.device(device)
    if device.type not in {"cpu", "mps"}:
        raise ValueError("pretraining benchmark supports cpu and mps")
    if device.type == "mps" and not torch.backends.mps.is_available():
        return {"status": "device_unavailable", "device": str(device), "quick": quick}
    seeds = tuple(operator.index(seed) for seed in seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("expected at least one seed and no repeated seeds")
    previous_threads = torch.get_num_threads()
    if device.type == "cpu":
        torch.set_num_threads(1)
    started = perf_counter()
    try:
        small = LMConfig(dim=64, layers=2, heads=4, seq_len=12)
        wide = LMConfig(dim=128, layers=4, heads=4, seq_len=12)
        budget = dict(fit_steps=4, dev_steps=4, long_steps=10, wide_steps=6, val_steps=2) if quick else dict(
            fit_steps=48, dev_steps=48, long_steps=336, wide_steps=100, val_steps=12,
        )
        time_points = QUICK_TIME_POINTS if quick else TIME_POINTS
        ledger = DataLedger(device)
        fit_started = perf_counter()
        fit_data = ledger.trial(small, "fit", "iid", steps=budget["fit_steps"], val_steps=budget["val_steps"], val_shards=2)
        fit_prepared = perf_counter()
        coefficients, fit = _fit(fit_data, device)
        fit.update(wall_seconds=perf_counter() - fit_started, data_preparation_wall_seconds=fit_prepared - fit_started)
        dev_data = ledger.trial(small, "dev", "iid", steps=budget["dev_steps"], val_steps=budget["val_steps"])
        selected, dev = _dev(dev_data, device, coefficients)
        formal = {}
        partitions = {"fit": [fit_data], "dev": [dev_data]}
        for size_index, (name, config, steps) in enumerate((
            ("ood_long_2x64", small, budget["long_steps"]),
            ("ood_cross_size_4x128", wide, budget["wide_steps"]),
        )):
            cases = []
            partitions[name] = []
            for seed_index, seed in enumerate(seeds):
                data = ledger.trial(config, name, "ood", user_seed=seed, steps=steps, val_steps=budget["val_steps"])
                partitions[name].append(data)
                rotation = (seed_index + size_index * 3) % len(METHODS)
                cases.append(dict(seed=seed, **_formal_case(data, device, coefficients, selected, rotation, time_points)))
            formal[name] = {"cases": cases, "summary": _formal_summary(cases)}

        wide_matched_wall, partitions["wide_matched_wall"] = _wide_matched_wall(
            ledger, wide, seeds, device, coefficients, selected, fit["selected_coefficients_sha256"],
            quick=quick, val_steps=budget["val_steps"],
        )
        partition_audit = _partition_audit(partitions)
        scaling = {
            "skeleton": _scale_test(STATIC_COEFFICIENTS, device),
            "fitted": _scale_test(coefficients, device) if coefficients is not None else {"status": "fit_failed"},
        }
        gates = _protocol_gates(formal, fit, dev, partition_audit, scaling)
        gates["wide_matched_wall"] = wide_matched_wall["status"] == "ok"
        results = {
            "status": "ok" if all(gates.values()) else "completed_with_failed_gates",
            "device": str(device), "quick": quick, "seeds": list(seeds),
            "methods": list(METHODS), "cpu_threads": torch.get_num_threads() if device.type == "cpu" else None,
            "budget": {**budget, "batch_size": BATCH_SIZE, "sequence_length": small.seq_len},
            "fit": fit, "dev": dev, "formal": formal, "wide_matched_wall": wide_matched_wall,
            "partition_audit": partition_audit,
            "gradient_scale_audit": scaling, "gates": gates,
            "conclusions": _conclusions(formal, fit),
            "stability_rule": "finite train and evaluated held-out mean NLL, with predeclared severe threshold max(2*ln(vocab), ln(vocab)+5)",
            "wall_clock_protocol": {
                "registered_target_train_seconds": list(time_points),
                "registered_early_checkpoint_steps": list(EARLY_PROBE_STEPS),
                "sampling_gap_seconds": f"min(0.075, max({SAMPLE_MIN_GAP}, 0.08 * latest_sample_time))",
                "selection": "latest actually evaluated prefix at or before target, limited by the shortest same-seed method runtime",
                "endpoint": "per-seed minimum final training time across all six methods, using only observed positive-step checkpoints at or before the endpoint",
                "step_capped_endpoint": (
                    "reported when the latest first-step completion exceeds the strict endpoint; at that shared deadline "
                    "all methods retain the same fixed step cap, with finished methods contributing their measured final PPL"
                ),
                "step_zero": "initial validation is available at fixed times only",
                "clock": "summed synchronized training step wall on pre-materialized data, excluding validation and separately timed batch hashing",
                "evaluation_uncertainty": "sequence-level NLL SE and delta-method PPL SE, plus elapsed-time sampling lag",
            },
            "elapsed_seconds": perf_counter() - started,
        }
        json.dumps(results, allow_nan=False)
        return results
    finally:
        if device.type == "cpu":
            torch.set_num_threads(previous_threads)
