"""Paired forward-only, sparse BP and loss-triggered hybrid training experiments."""

from __future__ import annotations

import math
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace

import torch

from research_rl.forward_only.guards import AuditViolation, ForwardBudget, ZeroBackpropGuard
from research_rl.optim_lab.lm_tasks import fingerprint_tensors

from .watchdog_tasks import SCENARIOS, TASKS, make_task, objective, pepita, pulse_proposal, training_stream


PURE = "pure_forward_100pct"
SPARSE = "sparse_backprop_only_20pct"
PERIODIC = "periodic_hybrid_80_20"
WILD = "wild_hybrid_neg_watchdog"
FULL = "full_backprop_100pct_ref"
METHODS = (PURE, SPARSE, PERIODIC, WILD, FULL)
_RESCUE_LIMIT = 2
_PURE_GUARD_REPORT = ZeroBackpropGuard().report()
# Selected on the independent development partition before changing BP accounting.
_PRIOR_SELECTION = {"mlp": (1, 1, 1, 1, 1), "transformer_lm": (1, 0, 1, 1, 1)}
_PRIOR_QUICK_SELECTION = {**_PRIOR_SELECTION, "transformer_lm": (1, 0, 1, 1, 0)}
_PRIOR_DEVELOPMENT_ARTIFACT_SHA256 = {
    "formal": "4b9dd3d04c3eb639bd1d153fb77b1f333387582139a25f3ecf80f25220454064",
    "quick": "6fb5048f63df0c411c83a1d9629535f7c86d669763ea5a91b568997140aa0678",
}


@dataclass(frozen=True)
class WatchdogFaults:
    noop_watchdog: bool = False
    negative_state_write: bool = False
    bad_restore: bool = False
    pure_forward_autograd: str | None = None


@dataclass(frozen=True)
class _Config:
    lr: float
    patience: int
    tolerance: float
    rise: float


@dataclass(frozen=True)
class _OptimizerState:
    anchor: torch.Tensor | None = None
    anchor_step: int | None = None
    zo_moment: float = 0.0

    def digest(self):
        return fingerprint_tensors((self.anchor, self.anchor_step, self.zo_moment))


@dataclass(frozen=True)
class _ControlState:
    trail: tuple[float, ...] = ()
    trial_deltas: tuple[float, ...] = ()
    stagnant: int = 0
    rescue_misses: int = 0
    in_rescue: bool = False
    lr_multiplier: float = 1.0

    def should_rescue(self, config):
        # Only losses from the same visible probe and their recent trend enter here.
        repeated_rise = len(self.trial_deltas) >= 2 and min(self.trial_deltas[-2:]) > config.rise
        return self.in_rescue or (len(self.trail) >= 4 and (self.stagnant >= config.patience or repeated_rise))

    def observe(self, before, after, delta, config, *, rescue, deferred, rejected):
        improved = before - after > config.tolerance
        misses = self.rescue_misses + 1 if rescue and not improved else 0
        # The damping acts on later proposals, outside the candidate transaction.
        damp = max(0.125, self.lr_multiplier * 0.5) if rejected else min(1.0, self.lr_multiplier * 1.1)
        return _ControlState((*self.trail[-3:], after), (*self.trial_deltas[-2:], delta), 0 if improved else self.stagnant + 1,
                             misses, (rescue or deferred) and not improved, damp)


@dataclass(frozen=True)
class _Checkpoint:
    step: int
    flat: torch.Tensor
    optimizer: _OptimizerState
    control: _ControlState
    loss: float | None
    model_sha256: str
    sha256: str


def _checkpoint(step, flat, optimizer, control, loss, *, model_sha256=None):
    model_sha256 = model_sha256 or fingerprint_tensors(flat)
    sha = fingerprint_tensors((step, model_sha256, optimizer.digest(), asdict(control), loss))
    return _Checkpoint(step, flat, optimizer, control, loss, model_sha256, sha)


def _flat(parameters):
    return torch.cat([parameter.detach().reshape(-1) for parameter in parameters])


@torch.no_grad()
def _put(parameters, flat):
    values = flat.split([parameter.numel() for parameter in parameters])
    torch._foreach_copy_(parameters, [value.view_as(parameter) for parameter, value in zip(parameters, values, strict=True)])


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if device.type == "mps":
        torch.mps.synchronize()


def _phase_loss(model, batch, budget, phase, step):
    with torch.no_grad(), budget.phase(phase, step):
        return float(objective(model(batch.x), batch))


def _backprop(model, parameters, batch, budget, step):
    with budget.phase("train_bp", step):
        loss = objective(model(batch.x), batch)
        budget.call("backward", loss.backward)
    gradient = torch.cat([parameter.grad.detach().reshape(-1) for parameter in parameters])
    for parameter in parameters:
        parameter.grad = None
    return gradient


def _forward_direction(task, model, parameters, flat, batch, feedback, state, rng):
    if task == "mlp":
        direction = pepita(model, batch, feedback)
    else:
        radius = 0.004
        signs = torch.randint(0, 2, flat.shape, generator=rng, dtype=torch.int8).to(device=flat.device, dtype=flat.dtype)
        signs.mul_(2).sub_(1)
        _put(parameters, flat + radius * signs)
        try:
            up = objective(model(batch.x), batch)
            _put(parameters, flat - radius * signs)
            down = objective(model(batch.x), batch)
        finally:
            _put(parameters, flat)
        scalar = float((up - down) / (2 * radius))
        moment = 0.9 * state.zo_moment + 0.1 * scalar * scalar
        clip = max(0.025, 2.0 * math.sqrt(moment))
        direction = signs.mul_(max(-clip, min(clip, scalar)))
        state = replace(state, zo_moment=moment)
    # The anchor is a prior exact gradient, never a gradient from this step.
    # Match its norm to the current signal so fully masked training stays inert.
    norm = torch.linalg.vector_norm(direction)
    if state.anchor is not None:
        anchor_scale = norm / torch.linalg.vector_norm(state.anchor).clamp_min(1e-12)
        direction = 0.75 * direction + (0.25 * anchor_scale) * state.anchor
        norm = torch.linalg.vector_norm(direction)
    return direction / norm.clamp_min(1), state


def _inject_autograd(fault, model):
    parameter = next(model.parameters())
    if fault == "tensor_backward":
        parameter.backward()
    elif fault == "autograd_backward":
        torch.autograd.backward(parameter)
    elif fault == "grad_write":
        parameter.grad = torch.zeros_like(parameter)
    else:
        torch.autograd.grad(parameter, parameter)


def _count_ledger(budget):
    counts, seconds = {}, {}
    for event in budget.events:
        kind = "backward" if event.kind == "backward" else event.phase
        counts[kind] = counts.get(kind, 0) + 1
        seconds[kind] = seconds.get(kind, 0.0) + event.seconds
    return counts, seconds


def _backward_cap(method, steps):
    return steps if method == FULL else steps // 5


def _validate_ledger(method, events, budget, cap):
    observed = Counter((event.step, event.kind, event.phase) for event in budget.events)
    actual_bp = 0
    for entry in events:
        step, path = entry["step"], entry["path"]
        expected = {"blank": (0, 0), "pure": (2, 0), "bp": (0, 1), "anchor": (0, 1), "rescue": (0, 1)}
        pure, backward = expected[path]
        actual = (observed[step, "model", "train_forward"], observed[step, "backward", "train_bp"])
        if actual != (pure, backward) or observed[step, "model", "train_bp"] != backward:
            raise AuditViolation(f"unexpected watchdog entry counts at step {step}: {actual}")
        if entry["backward_calls_before"] != actual_bp:
            raise AuditViolation(f"incorrect prior watchdog BP count at step {step}")
        actual_bp += actual[1]
        accrued_cap = min(cap, _backward_cap(method, step))
        if entry["backward_calls_after"] != actual_bp or entry["backward_cap_at_step"] != accrued_cap:
            raise AuditViolation(f"incorrect accrued watchdog BP ledger at step {step}")
        if actual_bp > accrued_cap:
            raise AuditViolation(f"watchdog accrued BP cap exceeded at step {step}: {actual_bp}>{accrued_cap}")
        probe_forwards = sum(observed[step, "model", phase] for phase in ("probe_before", "probe_after"))
        if probe_forwards != (2 if method == WILD else 0):
            raise AuditViolation(f"unexpected watchdog probe count at step {step}")
    if actual_bp != sum(event.kind == "backward" for event in budget.events):
        raise AuditViolation("watchdog BP occurred outside the step ledger")
    return actual_bp


def _step_path(method, step, available, rescue_requested):
    scheduled = step % 5 == 0
    if method == PURE:
        return "pure"
    if method == FULL:
        return "bp"
    if method == SPARSE:
        return "bp" if scheduled else "blank"
    if method == PERIODIC:
        return "anchor" if scheduled else "pure"
    if available > 0:
        if rescue_requested:
            return "rescue"
        # Bootstrap at the old first anchor point. Subsequent optional anchors
        # must leave enough banked credit for two genuinely adjacent rescues.
        if scheduled and (step == 5 or available > _RESCUE_LIMIT):
            return "anchor"
    return "pure"


def _rescue_accounting(events):
    current_deferral = longest_deferral = 0
    for entry in events:
        current_deferral = current_deferral + 1 if entry["rescue_budget_deferred"] else 0
        longest_deferral = max(longest_deferral, current_deferral)
    last = events[-1]
    return {
        "requested_steps": sum(entry["rescue_requested"] for entry in events),
        "executed_steps": sum(entry["path"] == "rescue" for entry in events),
        "improving_steps": sum(entry.get("rescue_improved", False) for entry in events),
        "budget_deferred_steps": sum(entry["rescue_budget_deferred"] for entry in events),
        "longest_deferral_steps": longest_deferral,
        "unserved_at_end": last["rescue_budget_deferred"] and last["rescue_pending_after_step"],
        "adjacent_execution_pairs": sum(a["path"] == b["path"] == "rescue" for a, b in zip(events, events[1:])),
        "anchor_reserve_steps": sum(entry["anchor_credit_reserved"] for entry in events),
    }


def _run_loop(data, train, method, config, *, faults=WatchdogFaults(), halt=True):
    """The controller gets only the visible probe and the observed loss trail."""
    if method not in METHODS:
        raise ValueError(f"unknown watchdog method {method!r}")
    started = time.perf_counter()
    model = data.model()
    if tuple(model.buffers()):
        raise AuditViolation("mutable model buffers require extending the watchdog checkpoint")
    parameters = tuple(model.parameters())
    budget = ForwardBudget()
    budget.observe(model, "model")
    events, timeline = [], []
    optimizer, control = _OptimizerState(), _ControlState()
    step_cap = _backward_cap(method, len(train))
    spent, updates = 0, 0
    stopped = False
    with budget:
        _sync(data.control.x.device)
        start_loop = time.perf_counter()
        first_loss = _phase_loss(model, data.control, budget, "probe_initial", 0) if method == WILD else None
        if first_loss is not None:
            control = replace(control, trail=(first_loss,))
        initial = _checkpoint(0, _flat(parameters), optimizer, control, first_loss)
        live = best = initial
        timeline.append((0.0, 0, initial))
        for step, batch in enumerate(train, 1):
            prior = live
            accrued_cap = min(step_cap, _backward_cap(method, step))
            available = accrued_cap - spent
            rescue_requested = method == WILD and control.should_rescue(config)
            deferred = rescue_requested and available == 0
            path = _step_path(method, step, available, rescue_requested)
            do_bp, rescue = path in {"bp", "anchor", "rescue"}, path == "rescue"
            if do_bp and available <= 0:
                raise AuditViolation(f"watchdog scheduled a BP without accrued credit at step {step}")
            entry = {"step": step, "path": path, "prior_parameter_sha256": prior.model_sha256,
                     "prior_checkpoint_sha256": prior.sha256, "accepted": False, "updated": False,
                     "backward_cap_at_step": accrued_cap, "backward_calls_before": spent,
                     "rescue_requested": rescue_requested, "rescue_budget_deferred": deferred,
                     "anchor_credit_reserved": method == WILD and available > 0 and step % 5 == 0 and path == "pure",
                     "anchor_source_step": optimizer.anchor_step if path == "pure" else None}
            if path != "blank":
                with ZeroBackpropGuard(model) if not do_bp else nullcontext():
                    if not do_bp and faults.pure_forward_autograd:
                        _inject_autograd(faults.pure_forward_autograd, model)
                    before = _phase_loss(model, data.control, budget, "probe_before", step) if method == WILD else None
                    if do_bp:
                        direction = _backprop(model, parameters, batch, budget, step)
                        spent += 1
                        entry["bp_gradient_sha256"] = fingerprint_tensors(direction)
                        next_optimizer = (replace(optimizer, anchor=direction, anchor_step=step)
                                          if path in {"anchor", "rescue"} else optimizer)
                        direction = direction / torch.linalg.vector_norm(direction).clamp_min(1)
                    else:
                        rng = torch.Generator().manual_seed((data.direction_seed + step) % 2**63)
                        with budget.phase("train_forward", step):
                            direction, next_optimizer = _forward_direction(data.task, model, parameters, prior.flat,
                                                                           batch, data.feedback, optimizer, rng)
                    lr = config.lr * control.lr_multiplier
                    candidate = prior.flat - lr * direction
                    with torch.no_grad():
                        pulse_proposal(data.task, candidate, batch.proposal_pulse)
                    _put(parameters, candidate)
                    after = _phase_loss(model, data.control, budget, "probe_after", step) if method == WILD else None
                    if after is not None and (not math.isfinite(before) or not math.isfinite(after)):
                        raise AuditViolation("nonfinite visible loss in watchdog trial")
                    delta = None if after is None else after - before
                    negative = delta is not None and delta > 0
                    rejected = negative and not faults.noop_watchdog
                    candidate_sha = fingerprint_tensors(candidate)
                    entry.update(candidate_parameter_sha256=candidate_sha, visible_before=before, visible_trial=after,
                                 visible_delta=delta, negative=negative, rejected=rejected, lr=lr,
                                 candidate_optimizer_sha256=next_optimizer.digest())
                    if rejected:
                        if not faults.negative_state_write:
                            _put(parameters, prior.flat)
                        restored = fingerprint_tensors(_flat(parameters))
                        if restored != prior.model_sha256 or optimizer.digest() != prior.optimizer.digest():
                            raise AuditViolation("rejected watchdog proposal changed live state")
                        entry.update(reject_restore_parameter_sha256=restored,
                                     reject_restore_optimizer_sha256=optimizer.digest())
                        after = before
                    else:
                        optimizer = next_optimizer
                        entry["accepted"] = True
                        entry["updated"] = candidate_sha != prior.model_sha256
                        updates += int(entry["updated"])
                    if negative and not rejected:
                        raise AuditViolation("watchdog accepted a probe-increasing proposal")
                if method == WILD:
                    control = control.observe(before, after, delta, config, rescue=rescue, deferred=deferred,
                                              rejected=rejected)
                model_sha = prior.model_sha256 if rejected else candidate_sha
                live = _checkpoint(step, prior.flat if rejected else candidate, optimizer, control, after,
                                   model_sha256=model_sha)
                if method == WILD and live.loss < best.loss:
                    best = live
                entry.update(visible_committed=after, lr_multiplier_after=control.lr_multiplier,
                             consecutive_rescue_misses=control.rescue_misses,
                             rescue_pending_after_step=control.in_rescue,
                             rescue_improved=rescue and control.rescue_misses == 0,
                             committed_anchor_step=optimizer.anchor_step)
                if rescue and control.rescue_misses >= _RESCUE_LIMIT:
                    entry["loss_stop_triggered"] = True
                    if halt:
                        _put(parameters, best.flat)
                        if faults.bad_restore:
                            with torch.no_grad():
                                parameters[0].view(-1)[0].add_(1)
                        optimizer, control = best.optimizer, best.control
                        live = _checkpoint(best.step, _flat(parameters), optimizer, control, best.loss)
                        if live.sha256 != best.sha256:
                            raise AuditViolation("watchdog best checkpoint restore hash mismatch")
                        entry.update(rollback_target_step=best.step, rollback_expected_sha256=best.sha256,
                                     rollback_actual_sha256=live.sha256, rollback_parameter_sha256=live.model_sha256,
                                     rollback_optimizer_sha256=optimizer.digest())
                        stopped = True
            _sync(data.control.x.device)
            elapsed = time.perf_counter() - start_loop
            timeline.append((elapsed, updates, live))
            entry.update(post_parameter_sha256=live.model_sha256, post_checkpoint_sha256=live.sha256,
                         backward_calls_after=spent, actual_accepted_updates=updates, elapsed_seconds=elapsed)
            events.append(entry)
            if stopped:
                break
        loop_seconds = time.perf_counter() - start_loop
    actual_bp = _validate_ledger(method, events, budget, step_cap)
    counts, seconds = _count_ledger(budget)
    phases = ("train_forward", "train_bp", "probe_initial", "probe_before", "probe_after")
    result = {
        "task": data.task, "seed": data.seed, "method": method,
        "planned_steps": len(train), "walked_steps": len(events), "updates": updates, "stopped": stopped,
        "backward_calls": actual_bp, "backward_cap": step_cap, "bp_fraction_planned": actual_bp / len(train),
        "backward_cap_walked": _backward_cap(method, len(events)),
        "bp_fraction_walked": actual_bp / len(events), "pure_steps": sum(e["path"] == "pure" for e in events),
        "blank_steps": sum(e["path"] == "blank" for e in events), "loop_seconds": loop_seconds,
        "total_seconds_before_evaluation": time.perf_counter() - started,
        "events": events, "forward_counts": {phase: counts.get(phase, 0) for phase in phases},
        "entry_ledger": [asdict(event) for event in budget.events],
        "entry_seconds": seconds, "initial_parameter_sha256": initial.model_sha256,
        "final_parameter_sha256": live.model_sha256, "final_checkpoint_sha256": live.sha256,
        "best_visible_loss": best.loss if method == WILD else None,
        "initial_visible_loss": first_loss,
    }
    if method == WILD:
        result["rescue_accounting"] = _rescue_accounting(events)
    return result, timeline


def _score(data, checkpoint, kind):
    started = time.perf_counter()
    model = data.model()
    parameters = tuple(model.parameters())
    _put(parameters, checkpoint.flat)
    if fingerprint_tensors(_flat(parameters)) != checkpoint.model_sha256:
        raise AuditViolation("watchdog evaluation loaded an incorrect checkpoint")
    budget = ForwardBudget(expected={"model": 1})
    budget.observe(model, "model")
    with budget, torch.no_grad(), budget.phase(kind, checkpoint.step):
        logits = model(data.score.x)
        loss = float(objective(logits, data.score))
        accuracy = float((logits.argmax(dim=-1) == data.score.y).float().mean())
    _sync(data.score.x.device)
    return {"loss": loss, "accuracy": accuracy, "checkpoint_step": checkpoint.step,
            "parameter_sha256": checkpoint.model_sha256, "checkpoint_sha256": checkpoint.sha256,
            "forward_calls": len(budget.events), "forward_seconds": budget.seconds["model"],
            "seconds": time.perf_counter() - started}


def _candidate_configs(task, method):
    rates = {"mlp": {PURE: (0.18, 0.40), SPARSE: (0.22, 0.50), PERIODIC: (0.18, 0.40),
                     WILD: (0.18, 0.40), FULL: (0.15, 0.32)},
             "transformer_lm": {PURE: (0.18, 0.36), SPARSE: (0.17, 0.32), PERIODIC: (0.18, 0.36),
                                WILD: (0.18, 0.36), FULL: (0.13, 0.27)}}
    first, second = rates[task][method]
    return (_Config(first, patience=4, tolerance=0.00025, rise=0.005),
            _Config(second, patience=3, tolerance=0.00050, rise=0.003))


def _develop(task, device, steps, owners, *, quick):
    data = make_task(task, 971601, steps, device, development=True, owners=owners)
    streams = {scene: training_stream(data, scene)[0] for scene in SCENARIOS}
    selected, trials = {}, {}
    prior_indices = (_PRIOR_QUICK_SELECTION if quick else _PRIOR_SELECTION)[task]
    for method, prior_index in zip(METHODS, prior_indices, strict=True):
        candidates = _candidate_configs(task, method)
        records = []
        for config in candidates:
            scenarios = {}
            for scene, train in streams.items():
                run, states = _run_loop(data.training_view(), train, method, config)
                metric = _score(data, states[-1][2], "selection_dev")
                scenarios[scene] = {"selection": metric, "stopped": run["stopped"],
                                    "walked_steps": run["walked_steps"], "backward_calls": run["backward_calls"],
                                    "backward_cap_walked": run["backward_cap_walked"],
                                    "forward_counts": run["forward_counts"], "entry_seconds": run["entry_seconds"],
                                    "loop_seconds": run["loop_seconds"],
                                    "initial_parameter_sha256": run["initial_parameter_sha256"]}
            # If two configurations fit equally well, preserve the clean run first.
            loss = sum(row["selection"]["loss"] for row in scenarios.values()) / len(scenarios)
            loss += 0.02 * scenarios["normal_clean"]["stopped"]
            records.append({"config": asdict(config), "objective": loss, "scenarios": scenarios})
        replay_winner = min(range(len(records)), key=lambda index: records[index]["objective"])
        selected[method] = candidates[prior_index]
        trials[method] = {"candidates": records, "candidate_count": len(records), "selected_index": prior_index,
                          "replay_objective_best_index": replay_winner}
    return selected, {"partitions": data.provenance, "methods": trials, "seed": data.seed,
                      "selection_rule": "frozen pre-fix development choice; replay objective is diagnostic",
                      "replay_objective": "mean dev loss over three scenes plus 0.02 if clean stopped",
                      "pre_fix_selection_artifact_sha256": _PRIOR_DEVELOPMENT_ARTIFACT_SHA256["quick" if quick else "formal"]}


def _finish(data, scenario, stream_metadata, result, states, *, score_kind="final_holdout"):
    metric = _score(data, states[-1][2], score_kind)
    result.update(scenario=scenario, stream=stream_metadata, evaluation_seconds=metric["seconds"], heldout=metric,
                  total_seconds=result["total_seconds_before_evaluation"] + metric["seconds"])
    result["forward_counts"][score_kind] = metric["forward_calls"]
    result["entry_seconds"][score_kind] = metric["forward_seconds"]
    return result


def _compare_time(data, scene, wild, sparse, wild_states, sparse_states):
    window = min(wild["loop_seconds"], sparse["loop_seconds"])
    comparison = {"seed": data.seed, "task": data.task, "scenario": scene, "common_window_seconds": window,
                  "wild_loop_seconds": wild["loop_seconds"], "sparse_loop_seconds": sparse["loop_seconds"],
                  "wild_total_seconds": wild["total_seconds"], "sparse_total_seconds": sparse["total_seconds"],
                  "bp_count_difference_wild_minus_sparse": wild["backward_calls"] - sparse["backward_calls"],
                  "same_actual_bp_count": wild["backward_calls"] == sparse["backward_calls"]}
    for name, states in (("wild", wild_states), ("sparse", sparse_states)):
        completed = [entry for entry in states if entry[0] <= window]
        elapsed, updates, checkpoint = completed[-1]
        comparison[name] = {"completed_steps": len(completed) - 1, "completed_updates": updates,
                            "checkpoint_completed_seconds": elapsed, "final_holdout":
                            _score(data, checkpoint, "equal_time_holdout")}
    comparison["evaluation_seconds"] = sum(comparison[name]["final_holdout"]["seconds"]
                                           for name in ("wild", "sparse"))
    return comparison


def _summarize(outcomes):
    flags = {"normal_clean": ("false_stop",),
             "recoverable_spike": ("better_than_sparse", "improved_after_spike", "stopped_before_spike_end"),
             "unrecoverable_degenerate": ("early_stop",)}
    return {task: {scene: {flag: {"count": sum(bool(row[flag]) for row in group), "denominator": len(group),
                                 "true_seeds": [row["seed"] for row in group if row[flag]],
                                 "false_seeds": [row["seed"] for row in group if not row[flag]]}
                          for flag in flags[scene]}
                   for scene in SCENARIOS
                   if (group := [row for row in outcomes if row["task"] == task and row["scenario"] == scene])}
            for task in TASKS}


def _summarize_rescues(outcomes):
    summary = {task: {} for task in TASKS}
    for task in TASKS:
        for scene in SCENARIOS:
            group = [row for row in outcomes if row["task"] == task and row["scenario"] == scene]
            accounts = [row["rescue_accounting"] for row in group]
            summary[task][scene] = {
                "runs": len(group), "stopped_runs": sum(row["stopped"] for row in group),
                "runs_with_adjacent_rescues": sum(row["adjacent_execution_pairs"] > 0 for row in accounts),
                "runs_unserved_at_end": sum(row["unserved_at_end"] for row in accounts),
                "longest_deferral_steps": max(row["longest_deferral_steps"] for row in accounts),
                **{key: sum(row[key] for row in accounts) for key in ("requested_steps", "executed_steps", "improving_steps",
                                                                    "budget_deferred_steps", "anchor_reserve_steps")},
            }
    return summary


def run_watchdog_trial(task="mlp", seed=0, scenario="unrecoverable_degenerate", method=WILD, *,
                       device="cpu", quick=True, faults=WatchdogFaults()):
    """Single-instance production path for lightweight regression and fault injection."""
    steps = 15 if quick else 25
    data = make_task(task, seed, steps, device)
    train, stream = training_stream(data, scenario)
    result, states = _run_loop(data.training_view(), train, method, _candidate_configs(task, method)[0], faults=faults)
    return _finish(data, scenario, stream, result, states)


def run_watchdog_rollback_trial(*, bad_restore=False):
    """Exercise rollback under the same cap with a late all-masked train fixture."""
    data = make_task("mlp", 0, 35, "cpu")
    mask_after = 22
    train = data.train[:mask_after] + tuple(replace(batch, objective_weight=0.0) for batch in data.train[mask_after:])
    config = _candidate_configs(data.task, WILD)[0]
    result, states = _run_loop(data.training_view(), train, WILD, config, faults=WatchdogFaults(bad_restore=bad_restore))
    return _finish(data, "late_mask_rollback_fixture", {"mask_after_step": mask_after}, result, states)


def exercise_watchdog_fault(fault):
    """Inject a minimum defect into the actual guarded update or rollback path."""
    if fault in {"noop_watchdog", "negative_state_write"}:
        faults = WatchdogFaults(**{fault: True})
        scenario = "recoverable_spike"
    elif fault == "bad_restore":
        run_watchdog_rollback_trial(bad_restore=True)
        raise RuntimeError(f"fault did not reach the intended production guard: {fault}")
    elif fault in {"pure_forward_autograd", "tensor_backward", "autograd_backward", "grad_write"}:
        faults = WatchdogFaults(pure_forward_autograd=fault)
        scenario = "normal_clean"
    else:
        raise ValueError(f"unknown watchdog fault {fault!r}")
    run_watchdog_trial(scenario=scenario, faults=faults)
    raise RuntimeError(f"fault did not reach the intended production guard: {fault}")


def _run_experiment(seeds, device, quick):
    from .watchdog_memory import measure_rescue_memory

    started = time.perf_counter()
    steps = 15 if quick else 25
    result = {"seeds": list(seeds), "device": str(device), "threads": torch.get_num_threads(), "quick": quick,
              "trials": [], "comparisons": [], "development": {}, "outcomes": [], "stop_controls": [],
              "memory": {}, "partitions": [], "isolated_example_contents": {},
              "rescue_nonimprovement_limit": _RESCUE_LIMIT,
              "bp_budget_policy": {"steps_per_credit": 5, "wild_banks_unused_credit": True,
                                   "wild_reserves_optional_anchor_credit_after_step": 5,
                                   "wild_anchor_reserve": _RESCUE_LIMIT, "full_bp_reference_exempt": True},
              "architectures": {"mlp": "12-24-16-4, tanh", "transformer_lm": "2 causal blocks, width 64, 4 heads"},
              "timing_boundary": "synchronized training loop with hashing and probes; evaluation separately timed",
              "pure_guard": {key: _PURE_GUARD_REPORT[key] for key in ("covered", "limitations")},
              "hybrid_anchor": "25% norm-matched previous gradient on pure steps; updated by accepted BP only",
              "pure_rules": {"mlp": "two-pass PEPITA", "transformer_lm": "symmetric Rademacher ZO with second-moment clipping"}}
    for task in TASKS:
        owners = {}
        configs, development = _develop(task, device, 15 if quick else 20, owners, quick=quick)
        result["development"][task] = development
        for seed in seeds:
            data = make_task(task, seed, steps, device, owners=owners)
            result["partitions"].append({"task": task, "seed": seed, **data.provenance})
            for scene in SCENARIOS:
                train, stream = training_stream(data, scene)
                trials = {method: _run_loop(data.training_view(), train, method, configs[method]) for method in METHODS}
                if len({trial["initial_parameter_sha256"] for trial, _ in trials.values()}) != 1:
                    raise AuditViolation("paired watchdog methods started from different parameters")
                for trial, states in trials.values():
                    result["trials"].append(_finish(data, scene, stream, trial, states))
                wild, wild_states = trials[WILD]
                sparse, sparse_states = trials[SPARSE]
                comparison = _compare_time(data, scene, wild, sparse, wild_states, sparse_states)
                result["comparisons"].append(comparison)
                outcome = {"seed": seed, "task": task, "scenario": scene, "stopped": wild["stopped"],
                           "walked_steps": wild["walked_steps"], "rescue_accounting": wild["rescue_accounting"]}
                if scene == "normal_clean":
                    outcome["false_stop"] = wild["stopped"]
                if scene == "recoverable_spike":
                    pulse_end = stream["intervention_end_step_inclusive"]
                    pulse_events = [entry for entry in wild["events"]
                                    if stream["intervention_first_step"] <= entry["step"] <= pulse_end]
                    after_pulse = _score(data, wild_states[pulse_end][2], "post_spike_holdout") if pulse_end < len(wild_states) else None
                    outcome.update(better_than_sparse=wild["heldout"]["loss"] < sparse["heldout"]["loss"],
                                   improved_after_spike=after_pulse is not None and wild["heldout"]["loss"] < after_pulse["loss"],
                                   stopped_before_spike_end=wild["stopped"] and wild["walked_steps"] < pulse_end,
                                   exposed_wild_steps=len(pulse_events),
                                   largest_exposed_probe_delta=max((entry["visible_delta"] for entry in pulse_events),
                                                                   default=None),
                                   rejected_exposed_proposals=sum(entry["rejected"] for entry in pulse_events),
                                   post_pulse_rescue_updates=sum(entry["updated"] and entry["path"] == "rescue"
                                                                 for entry in wild["events"][pulse_end:]),
                                   post_spike=after_pulse)
                if scene == "unrecoverable_degenerate":
                    outcome["early_stop"] = wild["stopped"] and wild["walked_steps"] < steps
                if wild["stopped"] or scene != "normal_clean":
                    continued, continued_states = _run_loop(data.training_view(), train, WILD, configs[WILD], halt=False)
                    continued = _finish(data, scene, stream, continued, continued_states)
                    prefix = wild["walked_steps"] - int(wild["stopped"])
                    same_prefix = all(a["post_checkpoint_sha256"] == b["post_checkpoint_sha256"]
                                      for a, b in zip(wild["events"][:prefix], continued["events"][:prefix], strict=True))
                    if wild["stopped"]:
                        stopped_at = wild["events"][prefix]
                        control_at = continued["events"][prefix]
                        same_prefix = same_prefix and all(stopped_at[key] == control_at[key]
                                                          for key in ("candidate_parameter_sha256", "visible_delta", "path"))
                    if not same_prefix:
                        raise AuditViolation("stop-loss control diverged before stop decision")
                    continued_spike_exit = None
                    if scene == "recoverable_spike":
                        continued_spike_exit = _score(data, continued_states[pulse_end][2], "post_spike_holdout")
                        outcome["continued_improved_after_spike"] = continued["heldout"]["loss"] < continued_spike_exit["loss"]
                    result["stop_controls"].append({"seed": seed, "task": task, "scenario": scene,
                                                    "stopped_run_steps": wild["walked_steps"],
                                                    "stopped_run_loop_seconds": wild["loop_seconds"],
                                                    "saved_loop_seconds": continued["loop_seconds"] - wild["loop_seconds"],
                                                    "saved_steps": continued["walked_steps"] - wild["walked_steps"],
                                                    "identical_prefix_before_stop": same_prefix, "continue_run": continued,
                                                    "continued_post_spike_holdout": continued_spike_exit})
                result["outcomes"].append(outcome)
            if seed == seeds[0]:
                result["memory"][task] = measure_rescue_memory(data)
        result["isolated_example_contents"][task] = len(owners)
    result["outcome_counts"] = _summarize(result["outcomes"])
    result["rescue_accounting"] = _summarize_rescues(result["outcomes"])
    result["seconds"] = time.perf_counter() - started
    return result


def run_watchdog(seeds, device="cpu", *, quick=False):
    """Run the two model families and return an eager, JSON-serializable audit."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("watchdog seeds must be nonempty and unique")
    device = torch.device(device)
    previous_threads = torch.get_num_threads()
    if previous_threads != 1:
        torch.set_num_threads(1)
    try:
        return _run_experiment(seeds, device, quick)
    finally:
        if previous_threads != 1:
            torch.set_num_threads(previous_threads)
