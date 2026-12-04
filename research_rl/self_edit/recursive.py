"""A shared readout with a forward-only controller that can edit itself."""

from dataclasses import dataclass

import torch

from .audit import base_weight_gate
from .data import make_batch

METHODS = ("no_edit", "random_edit", "single_edit", "fixed_editor_seq", "recursive_self_edit")
TARGET_NORM = 0.90
SUPPORT_SIZE = 40
EVALUATION_SIZE = 192
METRICS = (
    "new_target_acc", "old_capability_acc", "past_edit_retention",
    "weight_drift_l2", "editor_param_drift_l2",
)


@dataclass(frozen=True)
class Task:
    context: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor


class Problem:
    features = 12
    slots = 5

    def __init__(self, seed, device):
        self.seed = seed
        self.device = device
        rng = torch.Generator().manual_seed(seed + 710_000)
        common = torch.randn(self.slots, generator=rng)
        self.common = (common / common.norm()).to(device)
        self.old_context, self.old_teacher = self.rule(0)
        noise = 0.055 * torch.randn(self.slots, self.features, generator=rng).to(device)
        self.initial_weight = torch.outer(self.old_context, self.old_teacher) + noise

    def rule(self, task):
        rng = torch.Generator().manual_seed(self.seed + 911_003 + task * 12_317)
        context = torch.randn(self.slots, generator=rng).to(self.device)
        context = 0.82 * context / context.norm() + 0.58 * self.common
        teacher = torch.randn(self.features, generator=rng).to(self.device)
        return context / context.norm(), teacher / teacher.norm()

    def task(self, task, split, count):
        context, teacher = self.rule(task)
        batch = make_batch(self.seed, "se_a", split, task, self.device, self.features, count)
        labels = (batch.x @ teacher >= 0).float().mul(2).sub(1)
        return Task(context, batch.x, labels)


def _logits(weights, task):
    return (task.context @ weights) @ task.x.T


def _edit(weights, editors, task, old_context, history):
    """All candidates use the same computation, batched over editor genomes."""
    context = task.context
    old_overlap = context @ old_context
    old_protected = context - old_overlap * old_context
    if history:
        previous = torch.stack(history)
        correlations = previous @ context
        past_protected = old_protected - (correlations @ previous) / len(history)
        past_overlap = correlations.abs().mean()
    else:
        past_protected = old_protected
        past_overlap = torch.zeros_like(old_overlap)
    routes = torch.stack((context, old_protected, past_protected))
    location = editors[:, :3].softmax(dim=-1) @ routes

    logits = _logits(weights, task)
    error = task.y - (1.25 * logits).tanh()
    residual = error @ task.x / len(task.y)
    correlation = task.y @ task.x / len(task.y)
    mixture = editors[:, 3:4].sigmoid()
    direction = residual * mixture + correlation * (1 - mixture)
    delta = location.unsqueeze(-1) * direction.unsqueeze(-2)
    norm = delta.flatten(1).norm(dim=1).view(-1, 1, 1)
    delta = delta * (TARGET_NORM / norm.clamp_min(1e-10))

    difficulty = error.abs().mean(dim=1)
    stimulus = torch.stack((
        torch.ones_like(difficulty),
        old_overlap.expand_as(difficulty),
        past_overlap.expand_as(difficulty) + 0.20,
        difficulty,
    ), dim=1)
    # The learned writer moves the four coefficients read by the next action.
    next_controller = editors[:, :4] + 0.25 * stimulus * editors[:, 4:].tanh()
    return delta, torch.cat((next_controller, editors[:, 4:]), dim=1)


def _train_fitness(genomes, problem, old, episodes):
    scores = torch.zeros(len(genomes), device=problem.device)
    forward_per_genome = 0
    for tasks in episodes:
        for recursive in (False, True):
            weights = problem.initial_weight.expand(len(genomes), -1, -1)
            controller = genomes
            history = []
            for task in tasks:
                delta, next_controller = _edit(weights, controller, task, old.context, [t.context for t in history])
                weights = weights + delta
                if recursive:
                    controller = next_controller
                new = (_logits(weights, task) * task.y).clamp(-2, 2).tanh().mean(dim=1)
                old_reward = (_logits(weights, old) * old.y).tanh().mean(dim=1)
                scores += new + 1.5 * old_reward
                forward_per_genome += 3
                if history:
                    retention = [(_logits(weights, t) * t.y).tanh().mean(dim=1) for t in history]
                    scores += 0.60 * torch.stack(retention).mean(dim=0)
                    forward_per_genome += len(history)
                history.append(task)
    return scores / (2 * sum(map(len, episodes))), forward_per_genome


def _fit(problem, old):
    seed, device = problem.seed, problem.device
    episodes = [
        [problem.task(-100 - episode * 10 - r, "support", SUPPORT_SIZE) for r in range(4)]
        for episode in range(3)
    ]
    generator = torch.Generator().manual_seed(seed + 792_000)
    editor = torch.tensor([0., 0., 0., 0., 0.2, -0.1, 0.2, 0.1], device=device)
    history = []
    forwards = 0
    for generation in range(10):
        sigma = 0.62 * 0.86**generation
        noise = torch.randn(12, editor.numel(), generator=generator).to(device) * sigma
        candidates = torch.cat((editor[None], editor + noise, editor - noise))
        rewards, candidate_forwards = _train_fitness(candidates, problem, old, episodes)
        best = int(rewards.argmax().item())
        editor = candidates[best]
        history.append({
            "generation": generation,
            "population": len(candidates),
            "sigma": sigma,
            "incumbent_reward": float(rewards[0].item()),
            "selected_reward": float(rewards[best].item()),
        })
        forwards += candidate_forwards * len(candidates)
    return editor, {
        "algorithm": "elitist mirrored Gaussian ES, joint reward for frozen and recursive rollouts",
        "meta_support_tasks": [[-100 - ep * 10 - r for r in range(4)] for ep in range(3)],
        "objective": "bounded signed margin on new + 1.5 × old + 0.6 × mean prior targets",
        "candidate_evaluations": sum(item["population"] for item in history),
        "forward_example_batch_evaluations": forwards,
        "base_model_backprop": False,
        "outer_policy_backprop": False,
        "generations": history,
    }


@torch.inference_mode()
def plan_a(seed, rounds, device):
    from .audit import GateError, editor_gate

    problem = Problem(seed, device)
    old = problem.task(0, "support", SUPPORT_SIZE)
    # The extra support-only query checks the causal effect of the final write.
    tasks = [problem.task(task, "support", SUPPORT_SIZE) for task in range(1, rounds + 2)]
    initial, training = _fit(problem, old)
    random = torch.Generator().manual_seed(seed + 965_124)
    method_runs, gates, first_deltas = {}, {}, {}
    for method in METHODS:
        weight = problem.initial_weight.clone()
        editor = initial.clone()
        rows, contexts = [], []
        expected_action = None
        for index, task in enumerate(tasks[:-1]):
            before_editor = editor.clone()
            delta = torch.zeros_like(weight)
            initial_decision = None
            policy_forwards = 0
            if method == "random_edit":
                noise = torch.randn(weight.shape, generator=random).to(device)
                delta = noise * (TARGET_NORM / noise.norm())
            elif method in ("fixed_editor_seq", "recursive_self_edit") or (method == "single_edit" and index == 0):
                change, writer = _edit(weight[None], editor[None], task, old.context, contexts)
                delta = change[0]
                policy_forwards = 1
                if method == "recursive_self_edit":
                    if index > 0:
                        initial_decision = _edit(weight[None], initial[None], task, old.context, contexts)[0][0]
                    editor = writer[0].clone()
            if index == 0:
                first_deltas[method] = delta

            previous_weight = weight
            weight = weight + delta
            contexts.append(task.context)
            next_differences = None
            if method == "recursive_self_edit":
                with_write, _ = _edit(weight[None], editor[None], tasks[index + 1], old.context, contexts)
                without_write, _ = _edit(weight[None], before_editor[None], tasks[index + 1], old.context, contexts)
                frozen_policy, _ = _edit(weight[None], initial[None], tasks[index + 1], old.context, contexts)
                next_differences = {
                    "with_vs_without_write_l2": float((with_write - without_write).norm().item()),
                    "with_vs_initial_controller_l2": float((with_write - frozen_policy).norm().item()),
                    "prior_prediction_vs_actual_l2": None if expected_action is None else
                    float((delta - expected_action).norm().item()),
                    "next_task_predicted": index + 2,
                    "terminal_probe_only": index + 1 == rounds,
                }
                expected_action = with_write[0]
            proposed_norm = float(delta.norm().item())
            applied_norm = float((weight - previous_weight).norm().item())
            expected_norm = TARGET_NORM if policy_forwards or method == "random_edit" else 0.0
            try:
                gate = editor_gate(
                    method, initial, before_editor, editor, index + 1,
                    decision_delta=delta if initial_decision is not None else None,
                    initial_decision_delta=initial_decision,
                    next_decision_differences=next_differences,
                )
            except GateError as error:
                gate = {"pass": False, "reason": str(error)}
            gate["target_write_norm_l2"] = applied_norm
            gate["proposed_target_write_norm_l2"] = proposed_norm
            gate["expected_target_write_norm_l2"] = expected_norm
            gate["target_write_norm_tolerance"] = 2e-6
            gate["pass"] &= abs(applied_norm - expected_norm) <= 2e-6
            if next_differences is not None:
                gate.update(next_differences)
                prediction_error = next_differences["prior_prediction_vs_actual_l2"]
                gate["pass"] &= next_differences["with_vs_without_write_l2"] > 1e-7 and (
                    prediction_error is None or prediction_error < 2e-6
                )
            gates[f"{method}/round_{index + 1}"] = gate
            rows.append({
                "round": index + 1,
                "task": index + 1,
                "weight": weight.cpu().clone(),
                "weight_drift_l2": float((weight - problem.initial_weight).norm().item()),
                "editor_param_drift_l2": float((editor - initial).norm().item()),
                "editor_write_l2": float((editor - before_editor).norm().item()),
                "target_step_l2": applied_norm,
                "policy_forward_calls": policy_forwards,
                "audit_only_policy_forward_calls": (3 + int(initial_decision is not None)) if next_differences else 0,
                "next_decision_probe": next_differences,
            })
        method_runs[method] = rows

    first_differences = {
        method: float((first_deltas[method] - first_deltas["fixed_editor_seq"]).norm().item())
        for method in ("single_edit", "recursive_self_edit")
    }
    gates["shared_first_action"] = {
        "pass": all(value == 0.0 for value in first_differences.values()),
        "initial_controller_shared": True,
        "initial_weight_shared": True,
        "delta_l2_from_fixed": first_differences,
    }
    return {"methods": method_runs, "controller_training": training, "initial_weight": problem.initial_weight.cpu()}, gates


@torch.inference_mode()
def score_a(seed, snapshots, device, *, verification_gates=None):
    problem = Problem(seed, device)
    unedited = snapshots["methods"]["no_edit"]
    base_gate = base_weight_gate(problem.initial_weight, {
        "initial_weight": snapshots["initial_weight"],
        **{f"no_edit/round_{row['round']}": row["weight"] for row in unedited},
    })
    if verification_gates is not None:
        verification_gates["verifier_base"] = base_gate
    rounds = len(unedited)
    tasks = [problem.task(task, "evaluation", EVALUATION_SIZE) for task in range(rounds + 1)]

    def correct(weight, task):
        return (_logits(weight[None], task)[0] >= 0) == (task.y > 0)

    def accuracy(weight, task):
        return float(correct(weight, task).float().mean().item())

    baseline = accuracy(problem.initial_weight, tasks[0])
    methods = {}
    for method, edits in snapshots["methods"].items():
        method_rows = []
        for edit in edits:
            weight = edit["weight"].to(device)
            r = edit["round"]
            historical = [accuracy(weight, tasks[t]) for t in range(1, r)]
            old_accuracy = accuracy(weight, tasks[0])
            new_accuracy = accuracy(weight, tasks[r])
            retention = sum(historical) / len(historical) if historical else None
            method_rows.append({
                **{key: value for key, value in edit.items() if key != "weight"},
                "new_target_acc": new_accuracy,
                "old_capability_acc": old_accuracy,
                "past_edit_retention": retention,
                "past_target_count": len(historical),
                "past_target_acc_by_round": historical,
                "old_capability_drop": baseline - old_accuracy,
                "collapse": old_accuracy < 0.60 or new_accuracy < 0.55 or (retention is not None and retention < 0.55),
                "stable": old_accuracy >= baseline - 0.10 and new_accuracy >= 0.70 and
                (retention is None or retention >= 0.65),
            })
        methods[method] = method_rows
    return {"seed": seed, "old_capability_at_start": baseline, "methods": methods}
