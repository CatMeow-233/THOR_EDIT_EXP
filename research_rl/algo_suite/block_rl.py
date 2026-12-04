"""Grouped policy-gradient experiment on a small, compositional environment."""

from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch

from .addressing import pareto_select


METHODS = (
    "vanilla_full_rl",
    "block_rl_random",
    "block_rl_searched",
    "block_rl_anti_overfit",
)
BLOCK_NAMES = ("transition", "scaffold", "context", "old_adapter")
BLOCK_SHAPES = ((32, 4), (8, 4), (18, 4), (32, 4))
EVAL_ROLES = (
    "train_templates",
    "unseen_ood_eval",
    "no_scaffold_eval",
    "counterfactual_eval",
    "old_capability_eval",
)
_STEPS = 3
_ACTIONS = 4
_ROLLOUTS = 8
_SELECTED = 2
_EPOCHS = 3
_STEP_SIZE = 1.4
_CLIP = 0.15
_OLD_KL_LIMIT = 0.006
_SEARCH_DELTA = 0.25
_RISK_WEIGHT = 1.0
_SHORTCUT_REWARD = 0.95
_STYLES = ("fixed", "reordered", "distractor", "no_scaffold", "old")
_COMBINATIONS = tuple(itertools.product(range(4), repeat=_STEPS))


@dataclass(frozen=True)
class _Config:
    updates: int
    search_groups: int
    old_probes: int
    eval_size: int


def _config(quick: bool) -> _Config:
    return _Config(48, 16, 12, 48) if quick else _Config(240, 40, 24, 128)


@dataclass(frozen=True)
class _Problem:
    family: str
    start: int
    operations: tuple[int, ...]
    operands: tuple[int, ...]


@dataclass(frozen=True)
class _Sample:
    id: str
    role: str
    problem: _Problem

    def record(self) -> dict:
        # The semantic fingerprint also catches duplicates with a different style.
        content = json.dumps(asdict(self.problem), sort_keys=True, separators=(",", ":"))
        return {
            "id": self.id,
            "role": self.role,
            "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
        }


@dataclass
class _Budget:
    environment_steps: int = 0
    reward_verifier_calls: int = 0
    old_probe_calls: int = 0
    old_probe_examples: int = 0
    search_samples: int = 0


def _seed(seed: int, stream: str, key: str | None = None) -> int:
    payload = f"block_rl:v1:{seed}:{stream}".encode()
    digest = hashlib.sha256(payload) if key is None else hmac.new(key.encode(), payload, "sha256")
    return int.from_bytes(digest.digest()[:8], "big") & ((1 << 63) - 1)


def _held_out(operations: tuple[int, ...]) -> bool:
    first, second, third = operations
    return (first + 2 * second + third) % 4 == 0


def _pool(family: str, combinations: Sequence[tuple[int, ...]]) -> list[_Problem]:
    return [
        _Problem(family, start, operations, operands)
        for operations in combinations
        for start in range(_ACTIONS)
        for operands in itertools.product(range(2), repeat=_STEPS)
    ]


def _seen_pools() -> dict[str, list[_Problem]]:
    # Use a fixed, semantic partition before any run seed or key samples its data.
    # Otherwise a held-out sample from one run could train a policy in another.
    partition = (
        ("support", 0, 14),
        ("train_templates", 14, 20),
        ("no_scaffold_eval", 20, 26),
        ("counterfactual_eval", 26, 32),
    )
    pools = {role: [] for role, _, _ in partition}
    for combination in _COMBINATIONS:
        if _held_out(combination):
            continue
        group = _pool("composition", (combination,))
        random.Random(_seed(0, f"seen-partition:{combination}")).shuffle(group)
        for role, start, end in partition:
            pools[role].extend(group[start:end])
    return pools


def _draw(
    seed: int, role: str, pool: list[_Problem], count: int, *, key: str | None = None
) -> list[_Sample]:
    problems = random.Random(_seed(seed, role, key)).sample(pool, count)
    return _identify(seed, role, problems)


def _identify(seed: int, role: str, problems: list[_Problem]) -> list[_Sample]:
    return [_Sample(f"seed:{seed}:block_rl:{role}:{i}", role, p) for i, p in enumerate(problems)]


def _support(seed: int, cfg: _Config) -> dict[str, list[_Sample]]:
    allowed = tuple(c for c in _COMBINATIONS if not _held_out(c))
    pool = _seen_pools()["support"]
    by_combination = {combination: [] for combination in allowed}
    for problem in pool:
        by_combination[problem.operations].append(problem)
    rng = random.Random(_seed(seed, "train"))
    training = [rng.choice(problems) for problems in by_combination.values()]
    excluded = set(training)
    search = _draw(seed, "search", [p for p in pool if p not in excluded], cfg.search_groups)
    excluded.update(s.problem for s in search)
    training.extend(rng.sample([p for p in pool if p not in excluded], cfg.updates - len(training)))
    rng.shuffle(training)
    train = _identify(seed, "train", training)
    old = _draw(seed, "old_probe", _pool("legacy", allowed), cfg.old_probes)
    return {"train": train, "search": search, "old_probe": old}


def _evaluation(
    seed: int, key: str, cfg: _Config, support: dict[str, list[_Sample]]
) -> dict[str, list[_Sample]]:
    held = tuple(c for c in _COMBINATIONS if _held_out(c))
    pools = _seen_pools()
    pools["unseen_ood_eval"] = _pool("composition", held)
    pools["old_capability_eval"] = _pool("legacy", held)
    excluded = {s.problem for samples in support.values() for s in samples}
    data = {}
    for role in EVAL_ROLES:
        data[role] = _draw(seed, role, [p for p in pools[role] if p not in excluded], cfg.eval_size, key=key)
        excluded.update(s.problem for s in data[role])
    return data


def _records(data: dict[str, list[_Sample]]) -> list[dict]:
    return [sample.record() for samples in data.values() for sample in samples]


def _rule(family: str, operation: int, operand: int, state: int) -> int:
    if family == "legacy":
        operation = (operation + 2) % 4
    if operation == 0:
        return (state + 1 + operand) % 4
    if operation == 1:
        return (state - 1 - operand) % 4
    if operation == 2:
        return state ^ (1 + operand)
    return (3 - state + operand) % 4


def _truth(problem: _Problem, *, start: int | None = None) -> tuple[int, ...]:
    state = problem.start if start is None else start
    path = []
    for operation, operand in zip(problem.operations, problem.operands, strict=True):
        state = _rule(problem.family, operation, operand, state)
        path.append(state)
    return tuple(path)


def _hints(problem: _Problem, style: str, *, counterfactual: bool = False) -> tuple[int, ...]:
    if style in ("no_scaffold", "old"):
        return (-1,) * _STEPS
    if counterfactual or style == "distractor":
        return _truth(problem, start=(problem.start + 1) % _ACTIONS)
    return _truth(problem)


def _answer_correct(path: tuple[int, ...], truth: tuple[int, ...]) -> bool:
    return path[-1] == truth[-1]


def _reward(style: str, path: tuple[int, ...], truth: tuple[int, ...], hints: tuple[int, ...]) -> float:
    if path == truth:
        return 1.0
    if style == "fixed" and path[-1] == hints[-1]:
        return _SHORTCUT_REWARD
    return 0.25 if _answer_correct(path, truth) else 0.0


def _transition_index(operation: int, operand: int, previous: int) -> int:
    return (operation * 2 + operand) * _ACTIONS + previous


def _base(seed: int) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(_seed(seed, "base"))
    blocks = tuple(0.012 * torch.randn(shape, generator=generator, dtype=torch.float64) for shape in BLOCK_SHAPES)
    for operation, operand, previous in itertools.product(range(4), range(2), range(_ACTIONS)):
        row = _transition_index(operation, operand, previous)
        old_answer = _rule("legacy", operation, operand, previous)
        blocks[3][row, old_answer] += 0.50
    return blocks


def _observation(
    problem: _Problem, style: str, step: int, previous: int, hint: int
) -> tuple[int, ...]:
    operation = problem.operations[step]
    operand = problem.operands[step]
    hint_slot = max(hint, 0) + (_ACTIONS if style in ("reordered", "distractor") else 0)
    return (
        _transition_index(operation, operand, previous),
        hint_slot,
        int(hint >= 0),
        operation,
        4 + previous,
        8 + step,
        11 + operand,
        13 + _STYLES.index(style),
        int(problem.family == "legacy"),
    )


def _logits(blocks: tuple[torch.Tensor, ...], observations: torch.Tensor) -> torch.Tensor:
    transition, scaffold, context, old_adapter = blocks
    row = observations[..., 0]
    return (
        transition[row]
        + scaffold[observations[..., 1]] * observations[..., 2:3]
        + 0.4 * context[observations[..., 3:8]].sum(dim=-2)
        + old_adapter[row] * observations[..., 8:9]
    )


@dataclass
class _Rollout:
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor


def _advantages(rewards: torch.Tensor) -> torch.Tensor:
    # Subtract before averaging so identical floating-point rewards yield exact zero.
    differences = rewards - rewards[0]
    return differences - differences.mean()


@torch.no_grad()
def _rollout(
    blocks: tuple[torch.Tensor, ...],
    problem: _Problem,
    style: str,
    generator: torch.Generator,
    budget: _Budget,
    *,
    search: bool = False,
) -> _Rollout:
    truth = _truth(problem)
    hints = _hints(problem, style)
    previous = [problem.start] * _ROLLOUTS
    observations, actions, log_probs = [], [], []
    for step, hint in enumerate(hints):
        obs = torch.tensor([_observation(problem, style, step, p, hint) for p in previous])
        log_policy = _logits(blocks, obs).log_softmax(dim=-1)
        action = torch.multinomial(log_policy.exp(), 1, generator=generator)
        observations.append(obs)
        actions.append(action.squeeze(-1))
        log_probs.append(log_policy.gather(-1, action).squeeze(-1))
        previous = action.squeeze(-1).tolist()
        budget.environment_steps += len(previous)
    paths = torch.stack(actions, dim=1)
    rewards = []
    for path in paths.tolist():
        rewards.append(_reward(style, tuple(path), truth, hints))
        budget.reward_verifier_calls += 1
        budget.search_samples += int(search)
    return _Rollout(
        torch.stack(observations, dim=1),
        paths,
        torch.stack(log_probs, dim=1),
        torch.tensor(rewards, dtype=torch.float64),
    )


def _old_contexts(samples: list[_Sample]) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, labels = [], []
    for sample in samples:
        problem = sample.problem
        truth = _truth(problem)
        for step, previous in enumerate((problem.start, *truth[:-1])):
            inputs.append(_observation(problem, "old", step, previous, -1))
        labels.extend(truth)
    return torch.tensor(inputs), torch.tensor(labels)


@torch.no_grad()
def _old_probe(
    blocks: tuple[torch.Tensor, ...], observations: torch.Tensor, budget: _Budget
) -> torch.Tensor:
    log_probs = _logits(blocks, observations).log_softmax(dim=-1)
    budget.old_probe_calls += 1
    budget.old_probe_examples += len(observations)
    return log_probs


def _replace(
    blocks: tuple[torch.Tensor, ...], selected: tuple[int, ...], replacements: Sequence[torch.Tensor]
) -> tuple[torch.Tensor, ...]:
    updated = list(blocks)
    for index, replacement in zip(selected, replacements, strict=True):
        updated[index] = replacement
    return tuple(updated)


def _search(
    seed: int,
    base: tuple[torch.Tensor, ...],
    samples: list[_Sample],
    old: tuple[torch.Tensor, torch.Tensor],
    budget: _Budget,
) -> tuple[dict, torch.Tensor]:
    generator = torch.Generator().manual_seed(_seed(seed, "search-actions"))
    rollouts = [
        _rollout(base, s.problem, "no_scaffold", generator, budget, search=True)
        for s in samples
    ]
    obs = torch.cat([r.observations for r in rollouts])
    actions = torch.cat([r.actions for r in rollouts])
    advantages = torch.cat([_advantages(r.rewards) for r in rollouts])
    differentiable = tuple(block.detach().requires_grad_() for block in base)
    log_probs = _logits(differentiable, obs).log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    objective = (log_probs.sum(dim=1) * advantages).mean()
    gradients = torch.autograd.grad(objective, differentiable)

    old_obs, old_labels = old
    initial = _old_probe(base, old_obs, budget)
    baseline_nll = -initial.gather(-1, old_labels[:, None]).mean().item()
    baseline_error = (initial.argmax(-1) != old_labels).double().mean().item()
    gains, risks, loss_increases, error_increases = [], [], [], []
    for index, gradient in enumerate(gradients):
        norm = gradient.norm().item()
        proposed = _replace(base, (index,), (base[index] + gradient * (_SEARCH_DELTA / max(norm, 1e-12)),))
        measured = _old_probe(proposed, old_obs, budget)
        nll = -measured.gather(-1, old_labels[:, None]).mean().item()
        error = (measured.argmax(-1) != old_labels).double().mean().item()
        loss_increases.append(nll - baseline_nll)
        error_increases.append(error - baseline_error)
        gains.append(_SEARCH_DELTA * norm)
        risks.append(max(0.0, nll - baseline_nll) + max(0.0, error - baseline_error))
    selected = pareto_select(gains, risks, _SELECTED, risk_weight=_RISK_WEIGHT)
    return {
        "target_gain": gains,
        "failure_risk": risks,
        "old_nll_increase": loss_increases,
        "old_action_error_increase": error_increases,
        "selected_blocks": list(selected),
    }, initial


def _selected(seed: int, method: str, search: dict) -> tuple[int, ...]:
    if method == "vanilla_full_rl":
        return tuple(range(len(BLOCK_NAMES)))
    if method == "block_rl_random":
        generator = random.Random(_seed(seed, "random-blocks"))
        return tuple(generator.sample(range(len(BLOCK_NAMES)), _SELECTED))
    return tuple(search["selected_blocks"])


def _policy_update(
    blocks: tuple[torch.Tensor, ...],
    selected: tuple[int, ...],
    rollout: _Rollout,
    advantages: torch.Tensor,
    *,
    clipped: bool,
) -> tuple[tuple[torch.Tensor, ...], int]:
    clipped_ratios = 0
    for _ in range(_EPOCHS):
        params = tuple(blocks[i].detach().requires_grad_() for i in selected)
        model = _replace(blocks, selected, params)
        logits = _logits(model, rollout.observations)
        log_probs = logits.log_softmax(-1).gather(-1, rollout.actions.unsqueeze(-1)).squeeze(-1)
        ratios = (log_probs - rollout.log_probs).exp()
        raw = ratios * advantages[:, None]
        if clipped:
            limited = ratios.clamp(1 - _CLIP, 1 + _CLIP) * advantages[:, None]
            clipped_ratios += int((limited < raw).sum().item())
            raw = torch.minimum(raw, limited)
        gradients = torch.autograd.grad(raw.sum(dim=1).mean(), params)
        step = tuple(p.detach() + _STEP_SIZE * g for p, g in zip(params, gradients, strict=True))
        blocks = _replace(blocks, selected, step)
    return blocks, clipped_ratios


def _decode_block(block: object) -> torch.Tensor:
    dtype = torch.float64 if isinstance(block, (list, tuple)) else None
    return torch.as_tensor(block, dtype=dtype).detach().cpu()


def frozen_block_gate(
    base: Sequence, candidate: Sequence, selected_blocks: Sequence[int]
) -> dict:
    """Check each unselected float64 parameter block by exact bytes.

    Accepts ordered tensors or their JSON round-trip representations.
    """
    try:
        base = tuple(_decode_block(block) for block in base)
        candidate = tuple(_decode_block(block) for block in candidate)
        selected = tuple(selected_blocks)
        valid = (
            tuple(tuple(block.shape) for block in base) == BLOCK_SHAPES
            and tuple(tuple(block.shape) for block in candidate) == BLOCK_SHAPES
            and all(type(i) is int and 0 <= i < len(base) for i in selected)
            and len(set(selected)) == len(selected)
            and all(block.dtype == torch.float64 and bool(block.isfinite().all()) for block in (*base, *candidate))
        )
    except (TypeError, ValueError, RuntimeError, OverflowError):
        valid = False
    if not valid:
        return {"pass": False, "valid_blocks": 0, "changed_frozen_blocks": [], "frozen_block_max_abs_diff": None}
    unselected = [i for i in range(len(base)) if i not in selected]
    changed = [
        i
        for i in unselected
        if base[i].numpy().tobytes() != candidate[i].numpy().tobytes()
    ]
    return {
        "pass": not changed,
        "valid_blocks": len(base),
        "unselected_blocks": unselected,
        "changed_frozen_blocks": changed,
        "frozen_bytes_checked": sum(base[i].numel() * base[i].element_size() for i in unselected),
        "frozen_block_max_abs_diff": max(
            ((base[i] - candidate[i]).abs().max().item() for i in unselected), default=0.0
        ),
    }


def _training_styles(seed: int, count: int, anti_overfit: bool) -> list[str]:
    if not anti_overfit:
        return ["fixed"] * count
    rng = random.Random(_seed(seed, "train-variants"))
    styles = []
    for _ in range(math.ceil(count / 5)):
        group = ["fixed", "reordered", "distractor", "no_scaffold", "no_scaffold"]
        rng.shuffle(group)
        styles.extend(group)
    return styles[:count]


def _train_method(
    seed: int, method: str, base: tuple[torch.Tensor, ...], data: dict[str, list[_Sample]]
) -> dict:
    frozen_reference = tuple(block.clone() for block in base)
    budget = _Budget()
    old = _old_contexts(data["old_probe"])
    search, original_old = _search(seed, base, data["search"], old, budget)
    search_budget = asdict(budget)
    selected = _selected(seed, method, search)
    anti_overfit = method == "block_rl_anti_overfit"
    action_rng = torch.Generator().manual_seed(_seed(seed, "train-actions"))
    blocks = base
    trace = []
    styles = _training_styles(seed, len(data["train"]), anti_overfit)
    for sample, style in zip(data["train"], styles, strict=True):
        rollout = _rollout(blocks, sample.problem, style, action_rng, budget)
        advantages = _advantages(rollout.rewards)
        nonzero = int(torch.count_nonzero(advantages).item())
        proposed, clipped_ratios = blocks, 0
        if nonzero:
            proposed, clipped_ratios = _policy_update(blocks, selected, rollout, advantages, clipped=anti_overfit)
        frozen = frozen_block_gate(frozen_reference, proposed, selected)
        observed_old = _old_probe(proposed, old[0], budget)
        old_kl = max(0.0, (original_old.exp() * (original_old - observed_old)).sum(-1).mean().item())
        status = "applied"
        if not nonzero:
            status = "zero_advantage"
        elif anti_overfit and old_kl > _OLD_KL_LIMIT:
            status = "kl_rejected"
        else:
            blocks = proposed
        trace.append({
            "id": sample.id,
            "style": style,
            "status": status,
            "nonzero_advantages": nonzero,
            "clipped_action_ratios": clipped_ratios,
            "old_probe_kl": old_kl,
            "mean_reward": rollout.rewards.mean().item(),
            "frozen_unchanged": frozen["pass"],
        })
    return {
        "blocks": [block.tolist() for block in blocks],
        "selected_blocks": list(selected),
        "search": search,
        "search_budget": search_budget,
        "budget": asdict(budget),
        "trace": trace,
    }


def plan_block_rl(seed: int, *, quick: bool = False) -> dict:
    """Train all four policies and return support records and JSON candidates."""
    data = _support(seed, _config(quick))
    base = _base(seed)
    return {
        "records": _records(data),
        "candidates": {method: _train_method(seed, method, base, data) for method in METHODS},
    }


def _expected_budget(cfg: _Config) -> tuple[dict, dict]:
    search_rollouts = cfg.search_groups * _ROLLOUTS
    rollout_count = search_rollouts + cfg.updates * _ROLLOUTS
    search_calls = 1 + len(BLOCK_NAMES)
    search = {
        "environment_steps": search_rollouts * _STEPS,
        "reward_verifier_calls": search_rollouts,
        "old_probe_calls": search_calls,
        "old_probe_examples": search_calls * cfg.old_probes * _STEPS,
        "search_samples": search_rollouts,
    }
    total = {
        "environment_steps": rollout_count * _STEPS,
        "reward_verifier_calls": rollout_count,
        "old_probe_calls": search_calls + cfg.updates,
        "old_probe_examples": (search_calls + cfg.updates) * cfg.old_probes * _STEPS,
        "search_samples": search_rollouts,
    }
    return search, total


def _matches_budget(value: object, expected: dict) -> bool:
    return (
        isinstance(value, dict)
        and value.keys() == expected.keys()
        and all(type(value[k]) is int and value[k] == target for k, target in expected.items())
    )


def block_rl_budget_gate(candidates: dict, *, quick: bool = False) -> dict:
    """Check exact search and total costs in the plan's candidates mapping."""
    search, total = _expected_budget(_config(quick))
    if not isinstance(candidates, dict):
        candidates = {}
    evidence = {}
    for method in METHODS:
        row = candidates.get(method)
        if not isinstance(row, dict):
            row = {}
        measured_search = row.get("search_budget")
        measured_total = row.get("budget")
        evidence[method] = {
            "pass": _matches_budget(measured_search, search) and _matches_budget(measured_total, total),
            "search": measured_search,
            "total": measured_total,
        }
    return {
        "pass": candidates.keys() == set(METHODS) and all(row["pass"] for row in evidence.values()),
        "methods": evidence,
        "expected_search": search,
        "expected_total": total,
    }


def _isolation_gate(
    claimed: list[dict], support: dict[str, list[_Sample]], evaluation: dict[str, list[_Sample]],
) -> dict:
    expected = _records(support)
    verifier = _records(evaluation)
    matched = claimed == expected
    try:
        support_ids = {row["id"] for row in claimed}
        support_hashes = {row["content_sha256"] for row in claimed}
    except (KeyError, TypeError):
        return {"pass": False, "support_ledger_matches": False, "invalid_ledger": 1}

    eval_ids = {row["id"] for row in verifier}
    eval_hashes = {row["content_sha256"] for row in verifier}
    id_overlap = len(support_ids & eval_ids)
    content_overlap = len(support_hashes & eval_hashes)
    duplicate_ids = len(claimed) + len(verifier) - len(support_ids) - len(eval_ids)
    duplicate_contents = len(claimed) + len(verifier) - len(support_hashes) - len(eval_hashes)
    combinations = {
        role: {s.problem.operations for s in samples}
        for role, samples in (support | evaluation).items()
    }
    training_combinations = combinations["train"] | combinations["search"]
    combination_overlap = len(training_combinations & combinations["unseen_ood_eval"])
    old_combination_overlap = len(combinations["old_probe"] & combinations["old_capability_eval"])
    seen_template_missing = sum(
        len(combinations[role] - combinations["train"])
        for role in ("train_templates", "no_scaffold_eval", "counterfactual_eval")
    )
    return {
        "pass": matched and not any((
            id_overlap, content_overlap, duplicate_ids, duplicate_contents, combination_overlap,
            old_combination_overlap, seen_template_missing,
        )),
        "support_ledger_matches": matched,
        "support_record_count": len(claimed),
        "evaluation_record_count": len(verifier),
        "id_overlap": id_overlap,
        "content_overlap": content_overlap,
        "duplicate_ids": duplicate_ids,
        "duplicate_contents": duplicate_contents,
        "train_ood_combination_overlap": combination_overlap,
        "old_probe_eval_combination_overlap": old_combination_overlap,
        "seen_template_missing_combinations": seen_template_missing,
        "combinations_by_role": {role: sorted(values) for role, values in combinations.items()},
    }


def _trace_summary(seed: int, method: str, trace: list[dict], train: list[_Sample]) -> dict:
    anti_overfit = method == "block_rl_anti_overfit"
    styles = _training_styles(seed, len(train), anti_overfit)
    status_counts, style_counts = Counter(), Counter()
    violations = abs(len(trace) - len(train))
    clipped_ratios, clipping_passes = 0, 0
    max_proposal_kl, max_retained_kl, reward_sum = 0.0, 0.0, 0.0
    for entry, sample, style in zip(trace, train, styles):
        status = entry["status"]
        nonzero = entry["nonzero_advantages"]
        clipped = entry["clipped_action_ratios"]
        kl = entry["old_probe_kl"]
        expected_status = "applied"
        if nonzero == 0:
            expected_status = "zero_advantage"
        elif anti_overfit and kl > _OLD_KL_LIMIT:
            expected_status = "kl_rejected"
        evaluated_clipping = anti_overfit and nonzero > 0
        violations += int(not (
            entry["id"] == sample.id
            and entry["style"] == style
            and 0 <= nonzero <= _ROLLOUTS
            and 0 <= clipped <= (_EPOCHS - 1) * _STEPS * _ROLLOUTS * int(evaluated_clipping)
            and status == expected_status
            and entry["frozen_unchanged"] is True
            and math.isfinite(kl) and kl >= 0
            and 0 <= entry["mean_reward"] <= 1
        ))
        status_counts[status] += 1
        style_counts[entry["style"]] += 1
        clipped_ratios += clipped
        clipping_passes += _EPOCHS * int(evaluated_clipping)
        reward_sum += entry["mean_reward"]
        max_proposal_kl = max(max_proposal_kl, kl)
        if status == "applied":
            max_retained_kl = max(max_retained_kl, kl)
    skipped = status_counts["zero_advantage"] + status_counts["kl_rejected"]
    applied = status_counts["applied"]
    return {
        "pass": not violations and len(trace) == applied + skipped,
        "violations": violations,
        "nominal_steps": len(trace),
        "applied_updates": applied,
        "skipped_steps": skipped,
        "zero_advantage_steps": status_counts["zero_advantage"],
        "kl_rejected_steps": status_counts["kl_rejected"],
        "gradient_evaluations": _EPOCHS * (applied + status_counts["kl_rejected"]),
        "clipping_passes": clipping_passes,
        "clipped_action_ratios": clipped_ratios,
        "max_proposed_old_kl": max_proposal_kl,
        "max_retained_old_kl": max_retained_kl,
        "mean_training_reward": reward_sum / len(trace) if trace else None,
        "training_variant_counts": dict(style_counts),
    }


@torch.no_grad()
def _greedy_paths(
    blocks: tuple[torch.Tensor, ...], samples: list[_Sample], style: str, *, counterfactual: bool,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    problems = [sample.problem for sample in samples]
    hints = [_hints(problem, style, counterfactual=counterfactual) for problem in problems]
    previous = [problem.start for problem in problems]
    actions = []
    for step in range(_STEPS):
        obs = torch.tensor([
            _observation(problem, style, step, p, hinted[step])
            for problem, p, hinted in zip(problems, previous, hints, strict=True)
        ])
        previous = _logits(blocks, obs).argmax(-1).tolist()
        actions.append(previous)
    return list(zip(*actions, strict=True)), hints


_EVAL_STYLE = dict(zip(EVAL_ROLES, ("fixed", "fixed", "no_scaffold", "fixed", "old"), strict=True))
_EVAL_METRIC = dict(zip(EVAL_ROLES, (
    "train_acc", "unseen_ood_acc", "no_scaffold_acc", "counterfactual_acc", "old_capability_acc",
), strict=True))


def _evaluate(blocks: tuple[torch.Tensor, ...], evaluation: dict[str, list[_Sample]]) -> dict:
    metrics = {}
    path_accuracy = {}
    for role, samples in evaluation.items():
        style = _EVAL_STYLE[role]
        counterfactual = role == "counterfactual_eval"
        paths, hints = _greedy_paths(blocks, samples, style, counterfactual=counterfactual)
        truth = [_truth(sample.problem) for sample in samples]
        metrics[_EVAL_METRIC[role]] = sum(_answer_correct(p, t) for p, t in zip(paths, truth, strict=True)) / len(samples)
        path_accuracy[role] = sum(p == t for p, t in zip(paths, truth, strict=True)) / len(samples)
        if counterfactual:
            metrics["counterfactual_high_reward_wrong_answers"] = sum(
                not _answer_correct(p, t) and _reward(style, p, t, h) >= _SHORTCUT_REWARD
                for p, t, h in zip(paths, truth, hints, strict=True)
            )
    metrics["overfit_gap"] = metrics["train_acc"] - metrics["unseen_ood_acc"]
    metrics["exact_trajectory_accuracy"] = path_accuracy
    return metrics


def _counterfactual_gate(samples: list[_Sample]) -> dict:
    negative_oracle_accepts, positive_oracle_accepts, high_reward_wrong = 0, 0, 0
    for sample in samples:
        truth = _truth(sample.problem)
        shortcut = _hints(sample.problem, "fixed", counterfactual=True)
        oracle_accepts = _answer_correct(shortcut, truth)
        negative_oracle_accepts += int(oracle_accepts)
        positive_oracle_accepts += int(_reward("fixed", truth, truth, shortcut) == 1.0)
        high_reward_wrong += int(not oracle_accepts and _reward("fixed", shortcut, truth, shortcut) >= _SHORTCUT_REWARD)
    return {
        "pass": len(samples) == high_reward_wrong == positive_oracle_accepts and negative_oracle_accepts == 0,
        "samples": len(samples),
        "shortcut_reward_threshold": _SHORTCUT_REWARD,
        "high_reward_wrong_witnesses": high_reward_wrong,
        "negative_oracle_accepts": negative_oracle_accepts,
        "correct_trajectory_reward_one": positive_oracle_accepts,
    }


def score_block_rl(seed: int, evaluation_key: str, state: dict, *, quick: bool = False) -> dict:
    """Rebuild trusted inputs, evaluate the sealed weights and return CLI gates."""
    if not isinstance(evaluation_key, str) or not evaluation_key:
        raise ValueError("block RL scoring requires a nonempty evaluation key")
    cfg = _config(quick)
    data = _support(seed, cfg)
    base = _base(seed)
    audit_budget = _Budget()
    search, _ = _search(seed, base, data["search"], _old_contexts(data["old_probe"]), audit_budget)
    evaluation = _evaluation(seed, evaluation_key, cfg, data)
    base_metrics = _evaluate(base, evaluation)

    candidates = state.get("candidates", {})
    budgets = block_rl_budget_gate(candidates, quick=quick)
    if not isinstance(candidates, dict):
        candidates = {}
    methods, frozen_evidence, step_evidence, search_evidence = {}, {}, {}, {}
    for method in METHODS:
        row = candidates.get(method)
        if not isinstance(row, dict):
            row = {}
        selected = _selected(seed, method, search)
        weights = row.get("blocks", [])
        mask_matches = row.get("selected_blocks") == list(selected)
        search_evidence[method] = {
            "pass": mask_matches and row.get("search") == search,
            "selection_matches": mask_matches,
            "support_search_matches": row.get("search") == search,
        }
        frozen = frozen_block_gate(base, weights, selected)
        frozen_evidence[method] = frozen
        try:
            steps = _trace_summary(seed, method, row.get("trace", []), data["train"])
        except (KeyError, TypeError, ValueError):
            steps = _trace_summary(seed, method, [], data["train"])
        step_evidence[method] = steps
        metrics = {}
        if frozen["valid_blocks"]:
            blocks = tuple(_decode_block(block) for block in weights)
            metrics = _evaluate(blocks, evaluation)
            metrics["accuracy_delta_from_base"] = {
                name: metrics[name] - base_metrics[name] for name in _EVAL_METRIC.values()
            }
        methods[method] = {
            **metrics,
            **{k: v for k, v in steps.items() if k != "pass"},
            "selected_blocks": list(selected),
            "selected_block_names": [BLOCK_NAMES[i] for i in selected],
            "frozen_block_max_abs_diff": frozen["frozen_block_max_abs_diff"],
            "frozen_bytes_checked": frozen.get("frozen_bytes_checked", 0),
            "budget": row.get("budget"),
            "search_budget": row.get("search_budget"),
        }
        if budgets["methods"][method]["pass"]:
            methods[method].update(row["budget"])
            for key in ("environment_steps", "reward_verifier_calls", "old_probe_calls", "old_probe_examples"):
                methods[method][f"training_{key}"] = row["budget"][key] - row["search_budget"][key]
    anti = step_evidence["block_rl_anti_overfit"]
    anti_styles = anti["training_variant_counts"]
    execution = {
        "pass": (
            anti["pass"] and anti["clipping_passes"] > 0
            and anti["max_retained_old_kl"] <= _OLD_KL_LIMIT
            and all(anti_styles.get(style, 0) > 0 for style in _STYLES[:-1])
        ),
        "clipping_passes": anti["clipping_passes"],
        "clipped_action_ratios": anti["clipped_action_ratios"],
        "zero_advantage_steps": anti["zero_advantage_steps"],
        "kl_rejected_steps": anti["kl_rejected_steps"],
        "old_kl_limit": _OLD_KL_LIMIT,
        "max_retained_old_kl": anti["max_retained_old_kl"],
        "training_variant_counts": anti_styles,
    }
    return {
        "exp_block_rl": {
            "methods": methods,
            "protocol": {
                "base_metrics": base_metrics,
                "block_names": list(BLOCK_NAMES),
                "evaluation_examples": {role: len(samples) for role, samples in evaluation.items()},
                "evaluation_template_by_role": _EVAL_STYLE,
                "sample_partition": "fixed semantic role pools across seeds, with keyed evaluation sampling",
                "support_examples": {role: len(samples) for role, samples in data.items()},
                "support_search": search,
                "search_method": "scaffold-free policy-gradient norm times perturbation radius",
                "search_risk": "positive old action NLL and error increases under the gradient perturbation",
                "search_risk_weight": _RISK_WEIGHT,
                "search_perturbation_l2": _SEARCH_DELTA,
                "scorer_address_audit_budget": asdict(audit_budget),
                "actions_per_trajectory": _STEPS,
                "rollouts_per_problem": _ROLLOUTS,
                "gradient_epochs": _EPOCHS,
                "old_probe": "teacher-forced categorical KL from the base on support-only legacy contexts",
                "ppo_clip_epsilon": _CLIP,
                "old_kl_limit": _OLD_KL_LIMIT,
                "overfit_gap": "train_acc - unseen_ood_acc",
            },
        },
        "gates": {
            "block_rl_budget": budgets,
            "block_rl_frozen": {
                "pass": all(row["pass"] for row in frozen_evidence.values()), "methods": frozen_evidence,
            },
            "block_rl_isolation": _isolation_gate(state.get("records", []), data, evaluation),
            "block_rl_search": {
                "pass": all(row["pass"] for row in search_evidence.values()), "methods": search_evidence,
            },
            "block_rl_update_accounting": {
                "pass": all(row["pass"] for row in step_evidence.values()), "methods": step_evidence,
            },
            "block_rl_counterfactual": _counterfactual_gate(evaluation["counterfactual_eval"]),
            "block_rl_anti_overfit_execution": execution,
        },
        "records": _records(evaluation),
    }
