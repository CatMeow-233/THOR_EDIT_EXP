"""Six-way V1/V2 block policy-gradient comparison on the formal V1 environment."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict

import torch

from . import block_rl as v1
from .benchmark_gates import canonical_json, check_record_isolation, sha256

V1_METHODS = {
    "v1_vanilla_full_rl": "vanilla_full_rl",
    "v1_block_rl_searched": "block_rl_searched",
    "v1_block_rl_anti_overfit": "block_rl_anti_overfit",
}
SOFT_KL = "v2_soft_kl_trust_region"
ANNEAL_CF = "v2_scaffold_anneal_cf"
COMBINED = "v2_combined_block_rl"
METHODS = (*V1_METHODS, SOFT_KL, ANNEAL_CF, COMBINED)
frozen_block_gate = v1.frozen_block_gate

_KL_LIMIT = v1._OLD_KL_LIMIT
_KL_PENALTY = 0.5
_MAX_BACKTRACKS = 24
_MIN_SCALE = 2.0 ** -20
_CF_CONTRAST_WEIGHT = 0.5
_CURRICULUM = ("fixed", "partial", "no_scaffold", "paired_counterfactual")


def _base_digest(blocks: tuple[torch.Tensor, ...]) -> str:
    return sha256(b"".join(block.numpy().tobytes() for block in blocks))


def _stage(index: int, count: int, anneal: bool) -> str:
    return _CURRICULUM[len(_CURRICULUM) * index // count] if anneal else "fixed"


def _hidden_hints(index: int, count: int) -> int:
    return 1 + int(8 * index >= 3 * count)


@torch.no_grad()
def _scaffold_rollout(blocks, problem, stage, index, count, generator, budget):
    """Roll out partial hints or paired correct/false hints under one 8-path budget."""
    truth = v1._truth(problem)
    half = v1._ROLLOUTS // 2
    if stage == "partial":
        # Hide one position in the first half of this phase and two in the second.
        hidden = _hidden_hints(index, count)
        start = index % v1._STEPS
        covered = {(start + offset) % v1._STEPS for offset in range(hidden)}
        hints = tuple(-1 if i in covered else truth[i] for i in range(v1._STEPS))
        rows = [hints] * v1._ROLLOUTS
    else:
        false_hints = v1._hints(problem, "fixed", counterfactual=True)
        rows = [truth] * half + [false_hints] * half

    previous = [problem.start] * v1._ROLLOUTS
    observations, actions, chosen_logp = [], [], []
    for step in range(v1._STEPS):
        obs = torch.tensor([
            v1._observation(problem, "fixed", step, prior, hints[step])
            for prior, hints in zip(previous, rows, strict=True)
        ])
        log_policy = v1._logits(blocks, obs).log_softmax(-1)
        action = torch.multinomial(log_policy.exp(), 1, generator=generator)
        observations.append(obs)
        actions.append(action.squeeze(-1))
        chosen_logp.append(log_policy.gather(-1, action).squeeze(-1))
        previous = actions[-1].tolist()
        budget.environment_steps += len(previous)

    paths = torch.stack(actions, dim=1)
    rewards = []
    for path, hints in zip(paths.tolist(), rows, strict=True):
        # V1's rule-based exact/answer verifier without the fixed-template proxy.
        rewards.append(v1._reward("no_scaffold", tuple(path), truth, hints))
        budget.reward_verifier_calls += 1

    trajectory_styles = (
        {"paired_correct_hint": half, "paired_false_hint": half}
        if stage == "paired_counterfactual"
        else {f"partial_{hidden}_hidden": v1._ROLLOUTS}
    )
    return v1._Rollout(
        torch.stack(observations, dim=1), paths, torch.stack(chosen_logp, dim=1),
        torch.tensor(rewards, dtype=torch.float64),
    ), trajectory_styles


def _train_advantages(rewards: torch.Tensor, stage: str) -> tuple[torch.Tensor, int]:
    advantages = v1._advantages(rewards)
    if stage != "paired_counterfactual":
        return advantages, 0
    correct, false = rewards.chunk(2)
    contrast = v1._advantages(correct - false)
    return advantages + _CF_CONTRAST_WEIGHT * torch.cat((contrast, -contrast)), torch.count_nonzero(contrast).item()


def _old_kl(reference: torch.Tensor, log_policy: torch.Tensor) -> torch.Tensor:
    return (reference.exp() * (reference - log_policy)).sum(-1).mean().clamp_min(0)


def _regularized_update(blocks, selected, rollout, advantages, old_obs, reference, budget, penalty):
    """Differentiate the support-old KL and the V1 policy objective each epoch."""
    for _ in range(v1._EPOCHS):
        params = tuple(blocks[i].detach().requires_grad_() for i in selected)
        model = v1._replace(blocks, selected, params)
        logp = v1._logits(model, rollout.observations).log_softmax(-1)
        chosen = logp.gather(-1, rollout.actions.unsqueeze(-1)).squeeze(-1)
        objective = ((chosen - rollout.log_probs).exp() * advantages[:, None]).sum(dim=1).mean()
        old_policy = v1._logits(model, old_obs).log_softmax(-1)
        budget.old_probe_calls += 1
        budget.old_probe_examples += len(old_obs)
        objective = objective - penalty * _old_kl(reference, old_policy)
        gradients = torch.autograd.grad(objective, params)
        updated = tuple(p.detach() + v1._STEP_SIZE * g for p, g in zip(params, gradients, strict=True))
        blocks = v1._replace(blocks, selected, updated)
    return blocks


def _measure_old_kl(blocks, old_obs, reference, budget):
    return _old_kl(reference, v1._old_probe(blocks, old_obs, budget)).item()


def _accept_step(blocks, candidate, selected, before, old_obs, reference, budget):
    """Accept the full proposal or successively shrink its actual parameter delta."""
    candidate_kl = _measure_old_kl(candidate, old_obs, reference, budget)
    if not math.isfinite(candidate_kl):
        return blocks, "rolled_back", 0.0, None, before, 1
    if candidate_kl <= _KL_LIMIT:
        return candidate, "applied", 1.0, candidate_kl, candidate_kl, 1

    delta = tuple(candidate[i] - blocks[i] for i in selected)
    scale, kl = 1.0, candidate_kl
    headroom = max(0.0, _KL_LIMIT - before)
    for backtrack in range(1, _MAX_BACKTRACKS + 1):
        # Shrink against the remaining headroom and recheck the real nonlinear policy.
        scale *= min(0.8, max(0.05, math.sqrt(headroom / (kl - before))))
        if scale < _MIN_SCALE:
            return blocks, "rolled_back", 0.0, candidate_kl, before, backtrack
        trial = v1._replace(blocks, selected, tuple(blocks[i] + scale * d for i, d in zip(selected, delta, strict=True)))
        kl = _measure_old_kl(trial, old_obs, reference, budget)
        if math.isfinite(kl) and kl <= _KL_LIMIT:
            return trial, "scaled", scale, candidate_kl, kl, backtrack + 1
        if not math.isfinite(kl):
            return blocks, "rolled_back", 0.0, candidate_kl, before, backtrack + 1
    return blocks, "rolled_back", 0.0, candidate_kl, before, _MAX_BACKTRACKS + 1


def _train_v2(seed, method, base, data):
    anneal = method in (ANNEAL_CF, COMBINED)
    trust = method in (SOFT_KL, COMBINED)
    baseline = tuple(block.clone() for block in base)
    budget = v1._Budget()
    old_obs, old_labels = v1._old_contexts(data["old_probe"])
    search, reference = v1._search(seed, base, data["search"], (old_obs, old_labels), budget)
    search_budget = asdict(budget)
    selected = v1._selected(seed, "block_rl_searched", search)
    generator = torch.Generator().manual_seed(v1._seed(seed, "train-actions"))
    blocks, old_kl = base, 0.0
    trace = []
    count = len(data["train"])
    for index, sample in enumerate(data["train"]):
        stage = _stage(index, count, anneal)
        before = asdict(budget)
        if stage in ("partial", "paired_counterfactual"):
            rollout, styles = _scaffold_rollout(blocks, sample.problem, stage, index, count, generator, budget)
        else:
            rollout = v1._rollout(blocks, sample.problem, stage, generator, budget)
            styles = {stage: v1._ROLLOUTS}
        advantages, nonzero_contrasts = _train_advantages(rollout.rewards, stage)
        nonzero = torch.count_nonzero(advantages).item()
        status, scale, candidate_kl, comparisons, penalty = "zero_advantage", 0.0, old_kl, 0, 0.0
        previous_kl = old_kl
        if nonzero and trust:
            penalty = _KL_PENALTY * (1 + 3 * min(1.0, old_kl / _KL_LIMIT))
            candidate = _regularized_update(blocks, selected, rollout, advantages, old_obs, reference, budget, penalty)
            blocks, status, scale, candidate_kl, old_kl, comparisons = _accept_step(
                blocks, candidate, selected, old_kl, old_obs, reference, budget,
            )
        elif nonzero:
            blocks, _ = v1._policy_update(blocks, selected, rollout, advantages, clipped=False)
            candidate_kl = old_kl = _measure_old_kl(blocks, old_obs, reference, budget)
            status, scale, comparisons = "applied", 1.0, 1
        trace.append({
            "id": sample.id,
            "style": stage,
            "trajectory_styles": styles,
            "status": status,
            "nonzero_advantages": nonzero,
            "gradient_evaluations": v1._EPOCHS * bool(nonzero),
            "kl_gradient_forwards": v1._EPOCHS * bool(nonzero and trust),
            "kl_acceptance_forwards": comparisons,
            "old_kl_penalty": penalty,
            "step_scale": scale,
            "previous_old_kl": previous_kl,
            "candidate_old_kl": candidate_kl,
            "final_old_kl": old_kl,
            "mean_reward": rollout.rewards.mean().item(),
            "counterfactual_pair_contrast_nonzero": nonzero_contrasts,
            "frozen_unchanged": frozen_block_gate(baseline, blocks, selected)["pass"],
            "cost": {key: value - before[key] for key, value in asdict(budget).items()},
        })
    return {
        "blocks": [block.tolist() for block in blocks],
        "selected_blocks": list(selected),
        "search": search,
        "search_budget": search_budget,
        "budget": asdict(budget),
        "trace": trace,
    }


def _plan(seed, base, data):
    candidates = {name: v1._train_method(seed, source, base, data) for name, source in V1_METHODS.items()}
    candidates.update({name: _train_v2(seed, name, base, data) for name in (SOFT_KL, ANNEAL_CF, COMBINED)})
    return {
        "schema_version": 1,
        "seed": seed,
        "base_sha256": _base_digest(base),
        "records": v1._records(data),
        "candidates": candidates,
    }


def plan_seed(seed: int) -> dict:
    """Run all six methods and produce a JSON-serializable support-only snapshot."""
    cfg = v1._config(quick=False)
    return _plan(seed, v1._base(seed), v1._support(seed, cfg))


def block_rl_budget_gate(candidates: dict) -> dict:
    """Audit actual rollout, search and probe costs against the formal fixed budget."""
    cfg = v1._config(quick=False)
    search, total = v1._expected_budget(cfg)
    candidates = candidates if isinstance(candidates, dict) else {}
    checks = {}
    for name in METHODS:
        candidate = candidates.get(name)
        row = candidate if isinstance(candidate, dict) else {}
        budget, search_budget, trace = row.get("budget"), row.get("search_budget"), row.get("trace")
        expected = total.copy()
        cost_violations = 0
        if name not in V1_METHODS:
            trace = trace if isinstance(trace, list) else []
            cost_violations = abs(len(trace) - cfg.updates)
            probe_calls = 0
            for item in trace:
                item = item if isinstance(item, dict) else {}
                gradients, comparisons = item.get("kl_gradient_forwards"), item.get("kl_acceptance_forwards")
                status = item.get("status")
                valid = (
                    type(gradients) is int and type(comparisons) is int
                    and gradients == (v1._EPOCHS if name in (SOFT_KL, COMBINED) and status != "zero_advantage" else 0)
                    and (comparisons == 0 if status == "zero_advantage" else
                         1 <= comparisons <= (_MAX_BACKTRACKS + 1 if name in (SOFT_KL, COMBINED) else 1))
                )
                probes = gradients + comparisons if valid else 0
                cost_violations += int(not valid or not v1._matches_budget(item.get("cost"), {
                    "environment_steps": v1._STEPS * v1._ROLLOUTS,
                    "reward_verifier_calls": v1._ROLLOUTS,
                    "old_probe_calls": probes,
                    "old_probe_examples": probes * cfg.old_probes * v1._STEPS,
                    "search_samples": 0,
                }))
                probe_calls += probes
            expected["old_probe_calls"] = search["old_probe_calls"] + probe_calls
            expected["old_probe_examples"] = expected["old_probe_calls"] * cfg.old_probes * v1._STEPS
        checks[name] = {
            "pass": cost_violations == 0 and v1._matches_budget(search_budget, search)
                    and v1._matches_budget(budget, expected),
            "activity_cost_violations": cost_violations,
            "search": search_budget,
            "total": budget,
            "expected_total": expected,
        }
    return {
        "pass": candidates.keys() == set(METHODS) and all(row["pass"] for row in checks.values()),
        "methods": checks,
        "expected_search": search,
        "expected_environment_steps": total["environment_steps"],
        "expected_reward_verifier_calls": total["reward_verifier_calls"],
        "expected_search_samples": search["search_samples"],
    }


def record_isolation_gate(seed: int, support_records: list[dict], evaluation_records: list[dict]) -> dict:
    """Check actual V1-role ledgers with the shared sample-isolation gate."""
    evidence = check_record_isolation((
        ("support", "block_rl", seed, support_records),
        ("evaluation", "block_rl", seed, evaluation_records),
    ))
    duplicates = 0
    for ledger in (support_records, evaluation_records):
        if isinstance(ledger, list):
            hashes = [r["content_sha256"].lower() for r in ledger
                      if isinstance(r, dict) and isinstance(r.get("content_sha256"), str)]
            duplicates += len(hashes) - len(set(hashes))
    return {**evidence, "pass": evidence["pass"] and duplicates == 0,
            "within_phase_duplicate_content_count": duplicates}


def _v2_trace_summary(name, trace, train):
    trust = name in (SOFT_KL, COMBINED)
    anneal = name in (ANNEAL_CF, COMBINED)
    count = len(train)
    status_counts, stage_counts, style_counts = Counter(), Counter(), Counter()
    violations, gradients, kl_gradients, kl_checks = abs(len(trace) - count), 0, 0, 0
    scales, candidates, finals = [], [], []
    old_kl, reward_sum = 0.0, 0.0
    pairs = comparisons = hidden_hint_steps = 0
    pair_cost = {"environment_steps": 0, "reward_verifier_calls": 0, "old_probe_calls": 0,
                 "old_probe_examples": 0, "search_samples": 0}
    for index, (entry, sample) in enumerate(zip(trace, train)):
        stage = _stage(index, count, anneal)
        substyle = f"partial_{_hidden_hints(index, count)}_hidden" if stage == "partial" else stage
        half = v1._ROLLOUTS // 2
        expected_styles = (
            {"paired_correct_hint": half, "paired_false_hint": half}
            if stage == "paired_counterfactual" else {substyle: v1._ROLLOUTS}
        )
        candidate_kl, final_kl, scale = entry["candidate_old_kl"], entry["final_old_kl"], entry["step_scale"]
        status, nonzero, penalty = entry["status"], entry["nonzero_advantages"], entry["old_kl_penalty"]
        status_counts[status] += 1
        stage_counts[entry["style"]] += 1
        style_counts.update(entry["trajectory_styles"])
        expected_penalty = _KL_PENALTY * (1 + 3 * min(1.0, old_kl / _KL_LIMIT)) if trust and nonzero else 0.0
        valid_candidate = candidate_kl is not None and math.isfinite(candidate_kl) and candidate_kl >= 0.0
        if status == "zero_advantage":
            valid_status = nonzero == 0 and scale == 0 and old_kl == candidate_kl == final_kl
        elif status == "applied":
            valid_status = nonzero > 0 and scale == 1 and valid_candidate and candidate_kl == final_kl
        elif status == "scaled":
            valid_status = trust and nonzero > 0 and 0 < scale < 1 and valid_candidate and candidate_kl > _KL_LIMIT
        else:
            valid_status = (
                status == "rolled_back" and trust and nonzero > 0 and scale == 0 and final_kl == old_kl
                and (candidate_kl is None or valid_candidate and candidate_kl > _KL_LIMIT)
            )
        contrasts = entry["counterfactual_pair_contrast_nonzero"]
        violations += int(not (
            entry["id"] == sample.id and entry["style"] == stage and entry["trajectory_styles"] == expected_styles
            and 0 <= nonzero <= v1._ROLLOUTS and valid_status and penalty == expected_penalty
            and entry["previous_old_kl"] == old_kl
            and math.isfinite(final_kl) and 0 <= final_kl and (not trust or final_kl <= _KL_LIMIT)
            and entry["frozen_unchanged"] is True and 0 <= entry["mean_reward"] <= 1
            and entry["gradient_evaluations"] == v1._EPOCHS * bool(nonzero)
            and 0 <= contrasts <= (half if stage == "paired_counterfactual" else 0)
        ))
        old_kl = final_kl
        scales.append(scale)
        candidates.append(candidate_kl)
        finals.append(final_kl)
        reward_sum += entry["mean_reward"]
        gradients += entry["gradient_evaluations"]
        kl_gradients += entry["kl_gradient_forwards"]
        kl_checks += entry["kl_acceptance_forwards"]
        if stage == "paired_counterfactual":
            pairs += entry["trajectory_styles"]["paired_false_hint"]
            comparisons += contrasts
            for key in pair_cost:
                pair_cost[key] += entry["cost"][key]
        elif stage == "partial":
            hidden_hint_steps += _hidden_hints(index, count) * entry["trajectory_styles"][substyle]

    applied = status_counts["applied"] + status_counts["scaled"]
    skipped = status_counts["zero_advantage"] + status_counts["rolled_back"]
    return {
        "pass": violations == 0 and applied + skipped == len(trace),
        "violations": violations,
        "nominal_steps": len(trace),
        "applied_updates": applied,
        "fully_applied_steps": status_counts["applied"],
        "scaled_steps": status_counts["scaled"],
        "rolled_back_steps": status_counts["rolled_back"],
        "zero_advantage_steps": status_counts["zero_advantage"],
        "skipped_steps": skipped,
        "gradient_evaluations": gradients,
        "kl_gradient_forwards": kl_gradients,
        "kl_acceptance_forwards": kl_checks,
        "max_proposed_old_kl": max((v for v in candidates if v is not None), default=0.0),
        "max_retained_old_kl": max(finals, default=0.0),
        "candidate_old_kl_by_update": candidates,
        "final_old_kl_by_update": finals,
        "step_scale_by_update": scales,
        "mean_training_reward": reward_sum / len(trace) if trace else None,
        "training_variant_counts": dict(stage_counts),
        "training_trajectory_style_counts": dict(style_counts),
        "partial_hidden_hint_steps": hidden_hint_steps,
        "training_counterfactual_pairs": pairs,
        "training_counterfactual_nonzero_pair_contrasts": comparisons,
        "training_counterfactual_budget": pair_cost,
    }


def _steps(seed, name, candidate, train):
    trace = candidate.get("trace", [])
    try:
        if name in V1_METHODS:
            result = v1._trace_summary(seed, V1_METHODS[name], trace, train)
            return {
                **result,
                "fully_applied_steps": result["applied_updates"],
                "scaled_steps": 0,
                "rolled_back_steps": result["kl_rejected_steps"],
                "kl_gradient_forwards": 0,
                "kl_acceptance_forwards": len(trace),
                "training_trajectory_style_counts": {
                    style: count * v1._ROLLOUTS for style, count in result["training_variant_counts"].items()
                },
                "training_counterfactual_pairs": 0,
            }
        return _v2_trace_summary(name, trace, train)
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"pass": False, "violations": 1}


def score_seed(seed: int, evaluation_key: str, state: dict) -> dict:
    """Verify a frozen run against public support, then score the five keyed roles."""
    if not isinstance(evaluation_key, str) or not evaluation_key:
        raise ValueError("a nonempty evaluation key is required")
    if not isinstance(state, dict):
        raise ValueError("state must be a dictionary returned by plan_seed")

    cfg = v1._config(quick=False)
    base, data = v1._base(seed), v1._support(seed, cfg)
    # Re-execute on public support to bind active cost/trace claims to the weights.
    expected = _plan(seed, base, data)
    candidates = state.get("candidates")
    candidates = candidates if isinstance(candidates, dict) else {}
    budget = block_rl_budget_gate(candidates)
    evaluation = v1._evaluation(seed, evaluation_key, cfg, data)
    records = v1._records(evaluation)
    base_metrics = v1._evaluate(base, evaluation)
    search = expected["candidates"]["v1_block_rl_searched"]["search"]

    methods, frozen, steps, masks, replay, replay_cost = {}, {}, {}, {}, {}, {}
    for name in METHODS:
        trusted = expected["candidates"][name]
        candidate = candidates.get(name)
        candidate = candidate if isinstance(candidate, dict) else {}
        try:
            observed_sha256 = sha256(canonical_json(candidate))
        except (TypeError, ValueError, OverflowError):
            observed_sha256 = None
        expected_sha256 = sha256(canonical_json(trusted))
        replay[name] = {
            "pass": observed_sha256 == expected_sha256,
            "observed_sha256": observed_sha256, "expected_sha256": expected_sha256,
        }
        replay_cost[name] = trusted["budget"]
        selected = trusted["selected_blocks"]
        weights = candidate.get("blocks", [])
        masks[name] = {
            "pass": candidate.get("selected_blocks") == selected and candidate.get("search") == search,
            "selected_blocks": selected,
        }
        frozen[name] = frozen_block_gate(base, weights, selected)
        steps[name] = _steps(seed, name, candidate, data["train"])
        metrics = {}
        if frozen[name]["valid_blocks"]:
            blocks = tuple(v1._decode_block(block) for block in weights)
            metrics = v1._evaluate(blocks, evaluation)
            metrics["accuracy_delta_from_base"] = {
                key: metrics[key] - base_metrics[key] for key in v1._EVAL_METRIC.values()
            }
        methods[name] = {
            **metrics,
            **{key: value for key, value in steps[name].items() if key != "pass"},
            "selected_blocks": selected,
            "selected_block_names": [v1.BLOCK_NAMES[index] for index in selected],
            "frozen_block_max_abs_diff": frozen[name]["frozen_block_max_abs_diff"],
            "frozen_bytes_checked": frozen[name].get("frozen_bytes_checked", 0),
            "budget": candidate.get("budget"),
            "search_budget": candidate.get("search_budget"),
        }
        if budget["methods"][name]["pass"]:
            measured, measured_search = candidate["budget"], candidate["search_budget"]
            methods[name].update(measured)
            for key in ("environment_steps", "reward_verifier_calls", "old_probe_calls", "old_probe_examples"):
                methods[name][f"training_{key}"] = measured[key] - measured_search[key]
            methods[name].update({
                "search_gradient_evaluations": 1,
                "search_gradient_forward_action_positions": measured_search["environment_steps"],
                "training_policy_gradient_forward_calls": steps[name].get("gradient_evaluations"),
                "training_policy_gradient_forward_action_positions": (
                    steps[name].get("gradient_evaluations", 0) * v1._ROLLOUTS * v1._STEPS
                ),
            })

    claimed = state.get("records", [])
    isolation = record_isolation_gate(seed, claimed, records)
    support_ledger_matches = claimed == expected["records"]
    if isinstance(claimed, list) and all(isinstance(row, dict) for row in claimed):
        original_isolation = v1._isolation_gate(claimed, data, evaluation)
    else:
        original_isolation = {"pass": False, "support_ledger_matches": False}
    isolation.update({"pass": isolation["pass"] and support_ledger_matches and original_isolation["pass"],
                      "support_ledger_matches": support_ledger_matches, "v1_semantic_partition": original_isolation})

    def grouped(rows):
        return {"pass": all(item["pass"] for item in rows.values()), "methods": rows}

    # Confirm the scheduled interventions were exercised on actual support rollouts.
    curriculum = {}
    for name in (ANNEAL_CF, COMBINED):
        measured = steps[name]
        groups = measured.get("training_variant_counts", {})
        styles = measured.get("training_trajectory_style_counts", {})
        pairs = measured.get("training_counterfactual_pairs", 0)
        contrasts = measured.get("training_counterfactual_nonzero_pair_contrasts", 0)
        cost = measured.get("training_counterfactual_budget", {})
        groups_in_stage = cfg.updates // len(_CURRICULUM)
        curriculum[name] = {
            "pass": (measured["pass"] and groups == dict.fromkeys(_CURRICULUM, groups_in_stage)
                     and pairs == groups_in_stage * v1._ROLLOUTS // 2
                     and styles.get("paired_false_hint") == styles.get("paired_correct_hint") == pairs
                     and contrasts > 0 and cost.get("reward_verifier_calls") == 2 * pairs
                     and cost.get("environment_steps") == 2 * pairs * v1._STEPS),
            "groups": groups,
            "trajectory_styles": styles,
            "paired_training_trajectories_per_arm": pairs,
            "nonzero_pair_contrast_count": contrasts,
            "cost": cost,
        }
    trust = {}
    for name in (SOFT_KL, COMBINED):
        measured = steps[name]
        maximum = measured.get("max_retained_old_kl", 0.0)
        trust[name] = {
            "pass": measured["pass"] and measured.get("kl_gradient_forwards", 0) > 0 and maximum <= _KL_LIMIT,
            "gradient_forwards": measured.get("kl_gradient_forwards", 0),
            "max_candidate_kl": measured.get("max_proposed_old_kl"),
            "max_final_kl": maximum,
            "scaled_steps": measured.get("scaled_steps", 0),
            "rolled_back_steps": measured.get("rolled_back_steps", 0),
        }

    return {
        "methods": methods,
        "gates": {
            "common_initialization": {
                "pass": state.get("base_sha256") == expected["base_sha256"] and state.get("seed") == seed
                        and state.get("schema_version") == expected["schema_version"],
                "base_sha256": expected["base_sha256"],
            },
            "block_rl_budget": budget,
            "block_rl_frozen": grouped(frozen),
            "block_rl_isolation": isolation,
            "block_rl_search": grouped(masks),
            "block_rl_update_accounting": grouped(steps),
            "block_rl_counterfactual": v1._counterfactual_gate(evaluation["counterfactual_eval"]),
            "v1_anchor_parity": grouped({name: replay[name] for name in V1_METHODS}),
            "frozen_support_candidate_replay": {
                "pass": candidates.keys() == set(METHODS) and all(row["pass"] for row in replay.values()),
                "methods": replay,
            },
            "v2_scaffold_curriculum": grouped(curriculum),
            "v2_soft_kl_execution": grouped(trust),
        },
        "records": records,
        "protocol": {
            "base_metrics": base_metrics,
            "evaluation_examples": {role: len(rows) for role, rows in evaluation.items()},
            "evaluation_template_by_role": v1._EVAL_STYLE,
            "support_examples": {role: len(rows) for role, rows in data.items()},
            "sample_partition": "formal V1 support and evaluation role pools, shared across all six methods",
            "support_search": search,
            "actions_per_trajectory": v1._STEPS,
            "rollouts_per_problem": v1._ROLLOUTS,
            "gradient_epochs": v1._EPOCHS,
            "base_step_size": v1._STEP_SIZE,
            "scaffold_schedule": list(_CURRICULUM),
            "paired_counterfactual": {
                "source": "same underlying public V1 training problem in both arms; false hints start from (start + 1) modulo 4",
                "sampler": "independent actions in corresponding correct-hint and false-hint arms of each shared problem",
                "verifier": "V1 rule-based exact trajectory and final-answer reward; fixed scaffold proxy disabled in both arms",
                "contrast_weight": _CF_CONTRAST_WEIGHT,
                "ledger_unit": "one semantic training problem; the two scaffold views share that problem's content fingerprint",
            },
            "soft_kl": {
                "reference": "teacher-forced categorical policy of the V1 base on support-old contexts",
                "penalty_base": _KL_PENALTY,
                "old_kl_limit": _KL_LIMIT,
                "max_backtracks": _MAX_BACKTRACKS,
                "minimum_scale": _MIN_SCALE,
            },
            "overfit_gap": "train_acc - unseen_ood_acc",
            "cost_scope": "trainer rollout visits and reward queries include support search; old probes and intermediate gradients are itemized separately",
            "verifier_public_support_replay_budget": replay_cost,
        },
    }
