"""Paired online binary-reward RL on a single merged Qwen backbone."""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass

import torch

from .rl_audit import group_advantages, production_kernels


ARMS = ("stage1_only", "standard_grpo", "psr_positive_only", "nsr_negative_only", "w_reinforce_cw_nsr")
_POSITIVE_WEIGHT = 0.1
_CONFIDENCE_SCALE = 2.0
_FORMAT_WEIGHT = 2.0


@dataclass(frozen=True, slots=True)
class RLConfig:
    draws: int = 4
    max_new_tokens: int = 24
    temperature: float = 0.8
    top_p: float = 1.0
    lr: float = 3e-4
    rank: int = 4
    alpha: float = 8.0
    clip_epsilon: float = 0.2
    kl_beta: float = 0.02
    max_kl: float = 0.03
    gradient_clip: float = 1.0
    updates_per_rollout: int = 1
    forward_batch_size: int = 2
    use_cache: bool = False

    def __post_init__(self):
        numeric = (self.temperature, self.top_p, self.lr, self.alpha, self.clip_epsilon,
                   self.kl_beta, self.max_kl, self.gradient_clip)
        if not all(map(math.isfinite, numeric)):
            raise ValueError("RL configuration must be finite")
        if self.draws < 2 or min(self.max_new_tokens, self.rank, self.updates_per_rollout, self.forward_batch_size) < 1:
            raise ValueError("RL requires complete rollout groups, token budget, rank and update attempts")
        if self.temperature <= 0 or self.top_p != 1.0:
            raise ValueError("RL requires positive temperature and top_p=1 for a shared full-support policy")
        if min(self.lr, self.alpha, self.max_kl, self.gradient_clip) <= 0 or self.kl_beta < 0:
            raise ValueError("RL optimizer and KL limits must be positive and beta nonnegative")
        if not 0 < self.clip_epsilon < 1:
            raise ValueError("RL clip epsilon must lie in (0, 1)")


def signed_advantages(arm, rewards, grpo_advantages, confidence, format_ok):
    """Return detached signed weights; only the standard arm uses a group baseline."""
    rewards = rewards.detach()
    if arm == "standard_grpo":
        return grpo_advantages.detach()
    if arm == "psr_positive_only":
        return rewards.float()
    if arm == "nsr_negative_only":
        return rewards.float() - 1.0
    if arm == "w_reinforce_cw_nsr":
        wrong_weight = 1.0 + _CONFIDENCE_SCALE * confidence.detach()
        wrong_weight = wrong_weight * torch.where(format_ok, 1.0, _FORMAT_WEIGHT)
        return torch.where(rewards.bool(), _POSITIVE_WEIGHT, -wrong_weight)
    raise ValueError(f"Unknown training arm {arm!r}")


def _loss_terms(current, old, reference, advantage, token_count, config):
    core, _ = production_kernels()
    mask = torch.ones_like(current)
    policy, clipfrac, old_kl, _ = core.compute_policy_loss(
        old, current, torch.ones_like(current) * advantage, mask,
        config.clip_epsilon, clip_ratio_c=math.inf, loss_agg_mode="token-mean",
    )
    kl = core.kl_penalty(current, reference, "low_var_kl").mean()
    # Normalize consistently across the original rollout, including inactive rows.
    # KL is deliberately limited to the same rows as the policy loss.
    scale = current.numel() / token_count
    loss = (policy + config.kl_beta * kl * (advantage != 0)) * scale
    return loss, policy * scale, kl, clipfrac, old_kl


def _base_attempt():
    return {
        "status": "not_attempted", "actual_update": False, "optimizer_step_executed": False,
        "effective_gradient": False, "nonzero_parameter_gradient_entries": 0,
        "gradient_norm_before_clip": 0.0, "parameter_backward_calls": 0,
        "audit_adapter_backward_calls": 0, "max_abs_adapter_delta": 0.0,
    }


def _training_sequences(runtime, examples, config, ledger, stage):
    for start in range(0, len(examples), config.forward_batch_size):
        batch = examples[start:start + config.forward_batch_size]
        sequences = [(row.prompt_ids, row.completion_ids) for row in batch]
        start_time = time.perf_counter()
        result = runtime.teacher_forcing_batch(sequences, temperature=config.temperature)
        lengths = [len(prompt) + len(answer) - 1 for prompt, answer in sequences]
        if len(result) != len(batch) or any(
            tuple(logp.shape) != (len(row.completion_ids),) for logp, row in zip(result, batch, strict=True)
        ):
            raise RuntimeError("Teacher forcing scores do not match the sampled tokens")
        ledger.append({
            "stage": stage, "kind": "teacher_forcing", "rows": len(batch),
            "physical_tokens": max(lengths) * len(batch), "effective_tokens": sum(lengths),
            "completion_tokens": sum(len(answer) for _, answer in sequences),
            "cache_reused": False, "prefix_tokens_reused": 0,
            "wall_seconds_host": time.perf_counter() - start_time,
        })
        yield start, result


@torch.no_grad()
def _score(runtime, examples, config, ledger, stage):
    return [row.detach() for _, chunk in _training_sequences(runtime, examples, config, ledger, stage) for row in chunk]


def _guard(candidate, reference, config):
    core, _ = production_kernels()
    values = torch.cat([core.kl_penalty(p, q, "low_var_kl") for p, q in zip(candidate, reference, strict=True)])
    if not bool(values.isfinite().all()):
        return {"mean": None, "max": None, "saturated_tokens": None, "within_limit": False}
    mean = values.mean().item()
    return {
        "mean": mean, "max": values.max().item(), "saturated_tokens": int((values >= 10).sum().item()),
        "within_limit": mean <= config.max_kl,
    }


def _update(runtime, params, optimizer, examples, old, reference, advantages, rewards, arm, config, ledger):
    result = _base_attempt()
    phase_started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    total_tokens = sum(len(row.completion_ids) for row in examples)
    row_audit = []
    audited_excluded_adapter = False
    current_scores = []
    for start, current in _training_sequences(runtime, examples, config, ledger, "current_policy"):
        indices = range(start, start + len(current))
        if any(not bool(logp.isfinite().all()) for logp in current):
            raise RuntimeError("Nonfinite current-policy logprob; no RL update was accepted")
        terms = [
            _loss_terms(logp, old[index], reference[index], advantages[index], total_tokens, config)
            for index, logp in zip(indices, current, strict=True)
        ]
        chunk_loss = torch.stack([term[0] for term in terms]).sum()
        logp_grads = torch.autograd.grad(chunk_loss, current, retain_graph=True)
        for index, logp, terms_row, logp_grad in zip(indices, current, terms, logp_grads, strict=True):
            total, policy, kl, clipfrac, old_kl = terms_row
            current_scores.append(logp.detach())
            with torch.no_grad():
                ratio = (logp - old[index]).exp()
                logp_grad_max = logp_grad.abs().max().item()
                row = {
                    "sample_index": index, "reward": rewards[index], "signed_advantage": float(advantages[index]),
                    "loss": total.item(), "policy_weighted_loss": policy.item(), "reference_kl": kl.item(),
                    "ratio_mean": ratio.mean().item(), "ratio_min": ratio.min().item(), "ratio_max": ratio.max().item(),
                    "clip_fraction": clipfrac.item(), "old_policy_signed_kl": old_kl.item(),
                    "logprob_gradient_max_abs": logp_grad_max, "excluded_adapter_gradient_max_abs": None,
                }
            excluded = (arm == "psr_positive_only" and rewards[index] == 0) or (
                arm == "nsr_negative_only" and rewards[index] == 1
            )
            if excluded and logp_grad_max != 0.0:
                raise RuntimeError(f"{arm} excluded sample reached the actual loss gradient")
            if excluded and not audited_excluded_adapter:
                adapter_grads = torch.autograd.grad(total, params, retain_graph=True, allow_unused=True)
                max_grad = max((g.abs().max().item() for g in adapter_grads if g is not None), default=0.0)
                if max_grad != 0.0:
                    raise RuntimeError(f"{arm} excluded sample reached the actual adapter gradient")
                row["excluded_adapter_gradient_max_abs"] = max_grad
                audited_excluded_adapter = True
                result["audit_adapter_backward_calls"] += 1
            row_audit.append(row)
        if any(row["logprob_gradient_max_abs"] != 0.0 for row in row_audit[start:]):
            chunk_loss.backward()
            result["parameter_backward_calls"] += 1
    result["samples"] = row_audit
    result["loss"] = sum(row["loss"] for row in row_audit)
    result["weighted_policy_loss"] = sum(row["policy_weighted_loss"] for row in row_audit)
    token_lengths = [len(row.completion_ids) for row in examples]
    result["mean_ratio"] = sum(row["ratio_mean"] * n for row, n in zip(row_audit, token_lengths, strict=True)) / total_tokens
    result["clip_fraction"] = sum(row["clip_fraction"] * n for row, n in zip(row_audit, token_lengths, strict=True)) / total_tokens
    result["ratio_min"] = min(row["ratio_min"] for row in row_audit)
    result["ratio_max"] = max(row["ratio_max"] for row in row_audit)
    result["objective_backward_wall_seconds"] = time.perf_counter() - phase_started

    before = [param.detach().clone() for param in params]
    grad_count = sum(int(param.grad.count_nonzero().item()) for param in params if param.grad is not None)
    result["nonzero_parameter_gradient_entries"] = grad_count
    if grad_count:
        grad_norm = torch.nn.utils.clip_grad_norm_(params, config.gradient_clip).item()
        result["gradient_norm_before_clip"] = grad_norm if math.isfinite(grad_norm) else None
        if math.isfinite(grad_norm) and grad_norm > 0.0:
            result["effective_gradient"] = True
            optimizer_before = copy.deepcopy(optimizer.state_dict())
            optimizer.step()
            result["optimizer_step_executed"] = True

    guard_started = time.perf_counter()
    pre_guard = _guard(current_scores, reference, config)
    proposed = _score(runtime, examples, config, ledger, "kl_guard_policy")
    post_guard = _guard(proposed, reference, config)
    result["pre_update_kl"] = pre_guard
    result["candidate_kl"] = post_guard
    result["kl_guard_wall_seconds"] = time.perf_counter() - guard_started
    result["status"] = "zero_parameter_gradient" if not grad_count else "nonfinite_or_zero_gradient_norm"
    if result["optimizer_step_executed"]:
        candidate_changed = any(not torch.equal(param, saved) for param, saved in zip(params, before, strict=True))
        if not post_guard["within_limit"] or not candidate_changed:
            with torch.no_grad():
                for param, saved in zip(params, before, strict=True):
                    param.copy_(saved)
            optimizer.load_state_dict(optimizer_before)
            result["status"] = "kl_rollback" if not post_guard["within_limit"] else "no_parameter_change"
        else:
            result["status"] = "applied"
            result["actual_update"] = True
            result["max_abs_adapter_delta"] = max(
                (param.detach() - saved).abs().max().item() for param, saved in zip(params, before, strict=True)
            )
    result["retained_kl"] = post_guard if result["actual_update"] else pre_guard
    optimizer.zero_grad(set_to_none=True)
    return result


def _rollout(runtime, tasks, *, seed, arm, config, verify, params, optimizer):
    ledger = []
    started = time.perf_counter()
    examples = runtime.generate(
        [task.prompt for task in tasks], draws=config.draws, max_new_tokens=config.max_new_tokens,
        temperature=config.temperature, top_p=config.top_p, seed=seed,
        on_forward=lambda event: ledger.append({"stage": "rollout", **event}),
        use_cache=config.use_cache, fixed_steps=False,
    )
    generation_wall = time.perf_counter() - started
    expected_order = [(prompt, draw) for prompt in range(len(tasks)) for draw in range(config.draws)]
    if [(row.prompt_index, row.draw_index) for row in examples] != expected_order:
        raise RuntimeError("Real generation did not return the fixed prompt/draw order and count")
    verifier_started = time.perf_counter()
    verdicts = [verify(tasks[row.prompt_index], row.text) for row in examples]
    if any(verdict["correct"] not in (0, 1) for verdict in verdicts):
        raise ValueError("Stage-two verifier rewards must be binary")
    if any(verdict["correct"] and not verdict["format_ok"] for verdict in verdicts):
        raise ValueError("Verifier credited a response with invalid format")
    rewards = [int(verdict["correct"]) for verdict in verdicts]
    verifier_wall = time.perf_counter() - verifier_started
    old_started = time.perf_counter()
    old = _score(runtime, examples, config, ledger, "old_policy")
    old_wall = time.perf_counter() - old_started
    reference_started = time.perf_counter()
    with runtime.adapter_enabled(False):
        reference = _score(runtime, examples, config, ledger, "reference_policy")
    reference_wall = time.perf_counter() - reference_started
    if any(not bool(x.isfinite().all()) for x in (*old, *reference)):
        raise RuntimeError("Nonfinite sampled-token logprob from old or reference policy")

    reward_tensor = torch.tensor(rewards, dtype=torch.float32)
    grpo, rloo = group_advantages(reward_tensor, config.draws)
    confidence = torch.stack([logp.mean().exp() for logp in old]).detach().cpu()
    format_ok = torch.tensor([bool(verdict["format_ok"]) for verdict in verdicts])
    advantages = signed_advantages(arm, reward_tensor, grpo, confidence, format_ok)
    device_advantages = advantages.to(runtime.device)
    attempts = [
        _update(runtime, params, optimizer, examples, old, reference, device_advantages, rewards, arm, config, ledger)
        for _ in range(config.updates_per_rollout)
    ]

    rows = []
    for i, (row, verdict, old_logps, ref_logps) in enumerate(zip(examples, verdicts, old, reference, strict=True)):
        old_logps = old_logps.tolist()
        replay_differences = [abs(a - b) for a, b in zip(old_logps, row.sampling_logprobs, strict=True)]
        rows.append({
            "task_id": tasks[row.prompt_index].id, "domain": tasks[row.prompt_index].domain,
            "prompt_index": row.prompt_index, "draw_index": row.draw_index,
            "text": row.text, "prompt_ids": list(row.prompt_ids), "completion_ids": list(row.completion_ids),
            "stop_reason": row.stop_reason, "eos": row.eos, "truncated": row.truncated,
            "model_logprobs": list(row.model_logprobs), "sampling_logprobs": list(row.sampling_logprobs),
            "old_recomputed_logprobs": old_logps, "reference_recomputed_logprobs": ref_logps.tolist(),
            "sampling_replay_max_abs_error": max(replay_differences), "confidence": float(confidence[i]),
            "reward": rewards[i], "verification": verdict,
            "signed_advantage": float(advantages[i]), "grpo_advantage": float(grpo[i]),
            "rloo_diagnostic_advantage": float(rloo[i]),
        })
    return {
        "seed": seed, "samples": rows, "attempts": attempts, "forward_events": ledger,
        "reward_ones": sum(rewards), "reward_zeros": len(rewards) - sum(rewards),
        "groups": len(tasks), "zero_grpo_advantage_groups": int((grpo.view(-1, config.draws) == 0).all(1).sum()),
        "zero_objective_advantage_groups": int((advantages.view(-1, config.draws) == 0).all(1).sum()),
        "sampling_replay_max_abs_error": max(row["sampling_replay_max_abs_error"] for row in rows),
        "generation_wall_seconds": generation_wall, "verifier_wall_seconds": verifier_wall,
        "old_policy_recompute_wall_seconds": old_wall, "reference_recompute_wall_seconds": reference_wall,
        "wall_seconds": time.perf_counter() - started,
    }


def _budget(steps, fold):
    counts = {}
    attempts = [attempt for step in steps for attempt in step["attempts"]]
    for step in steps:
        for event in step["forward_events"]:
            key = event["stage"]
            current = counts.setdefault(key, Counter())
            current["forward_calls"] += 1
            for field in ("rows", "physical_tokens", "effective_tokens", "prefix_tokens_reused"):
                current[field] += int(event[field])
    samples = sum(len(step["samples"]) for step in steps)
    return {
        "rollout_calls": len(steps), "rollout_groups": sum(step["groups"] for step in steps),
        "rollout_samples": samples, "verifier_calls": samples, "optimizer_attempts": len(attempts),
        "optimizer_steps_executed": sum(attempt["optimizer_step_executed"] for attempt in attempts),
        "effective_gradient_attempts": sum(attempt["effective_gradient"] for attempt in attempts),
        "actual_updates": sum(attempt["actual_update"] for attempt in attempts),
        "kl_rollbacks": sum(attempt["status"] == "kl_rollback" for attempt in attempts),
        "parameter_backward_calls": sum(attempt["parameter_backward_calls"] for attempt in attempts),
        "audit_adapter_backward_calls": sum(attempt["audit_adapter_backward_calls"] for attempt in attempts),
        "forward_calls_before_fold": sum(count["forward_calls"] for count in counts.values()),
        "forward_by_stage": {key: dict(value) for key, value in counts.items()},
        # finish_adapter evaluates one batched model probe before and one after a fold.
        "fold_audit_forward_calls": 2 * int(fold.get("folded", False)),
        "reward_ones": sum(step["reward_ones"] for step in steps),
        "reward_zeros": sum(step["reward_zeros"] for step in steps),
        "zero_grpo_advantage_groups": sum(step["zero_grpo_advantage_groups"] for step in steps),
        "zero_objective_advantage_groups": sum(step["zero_objective_advantage_groups"] for step in steps),
    }


def _arm_protocol(arm, config):
    _, production = production_kernels()
    return {
        "config": asdict(config), "production": production,
        "optimizer": "AdamW, weight_decay=0, standard betas", "hyperparameter_candidates": int(arm != "stage1_only"),
        "sampling": "unconstrained complete generation; verifier invoked only after generation",
        "reference": "same in-memory merged Dense, with only the RL adapter disabled",
        "kl_objective_scope": "completion tokens of rows with a nonzero signed advantage",
        "kl_guard_scope": "all sampled completion tokens, including zero-weight rows; proposal rollback includes AdamW state",
        "ratio": "teacher-forced full-support tempered policy / its frozen collection-time snapshot",
        "normalization": "sum of weighted token losses divided by all sampled completion tokens including EOS",
        "cw_formula": {"positive": _POSITIVE_WEIGHT, "confidence_scale": _CONFIDENCE_SCALE,
                       "format_error_multiplier": _FORMAT_WEIGHT,
                       "confidence": "detached geometric mean of old-policy probabilities of emitted tokens, including EOS"},
        "stage1_training_sampling": "none; identical heldout evaluation only",
    }


def run_arm(runtime, merged_delta, train_batches, *, arm, seed, config, verify, evaluate=None):
    """Train one fixed arm; invoke evaluate exactly once with an unwrapped Dense model."""
    if arm not in ARMS:
        raise ValueError(f"Unknown RL arm {arm!r}")
    batches = tuple(tuple(batch) for batch in train_batches)
    if arm != "stage1_only" and (
        not batches or any(not batch or any(task.split != "train" for task in batch) for batch in batches)
    ):
        raise ValueError("RL requires nonempty batches from the train split only")
    runtime.restore_base()
    runtime.apply_delta(merged_delta)
    start_fingerprint = runtime.weight_fingerprint()
    total_started = time.perf_counter()
    try:
        steps = []
        fold = {"folded": False, "reason": "stage1_only"}
        if arm != "stage1_only":
            runtime.model.eval()
            params = tuple(runtime.start_adapter(seed=seed, rank=config.rank, alpha=config.alpha))
            if not params or {id(param) for param in params} != {
                id(param) for param in runtime.model.parameters() if param.requires_grad
            }:
                raise RuntimeError("The actual trainable set is not precisely the new RL adapter")
            optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=0.0)
            for index, batch in enumerate(batches):
                rollout_seed = (seed + 1) * 1_000_003 + index
                steps.append(_rollout(
                    runtime, batch, seed=rollout_seed, arm=arm, config=config,
                    verify=verify, params=params, optimizer=optimizer,
                ))
            runtime.assert_frozen()
            probe = steps[0]["samples"][0]
            fold = runtime.finish_adapter(fold=True, probes=[probe["prompt_ids"] + probe["completion_ids"][:-1]])
        dense_fingerprint = runtime.weight_fingerprint()
        budget = _budget(steps, fold)
        if budget["actual_updates"] == 0 and dense_fingerprint != start_fingerprint:
            raise RuntimeError("An arm with zero accepted updates changed the merged Dense weights")
        training_wall = time.perf_counter() - total_started
        evaluation_started = time.perf_counter()
        with torch.no_grad():
            heldout = evaluate(runtime) if evaluate is not None else None
        runtime.assert_frozen()
        if runtime.weight_fingerprint() != dense_fingerprint:
            raise RuntimeError("Heldout evaluation changed the folded Dense weights")
        return {
            "arm": arm, "seed": seed, "start_fingerprint": start_fingerprint,
            "reference_fingerprint": start_fingerprint, "dense_fingerprint": dense_fingerprint,
            "dense_changed": dense_fingerprint != start_fingerprint,
            "fold": fold, "steps": steps, "budget": budget, "heldout": heldout,
            "protocol": _arm_protocol(arm, config), "training_wall_seconds": training_wall,
            "heldout_wall_seconds": time.perf_counter() - evaluation_started,
        }
    finally:
        runtime.restore_base()


def run_arms(runtime, merged_delta, train_batches, *, seed, config, verify, evaluate):
    """Run all paired arms from the same merged weight fingerprint and verify planned parity."""
    batches = tuple(tuple(batch) for batch in train_batches)
    results = {
        arm: run_arm(runtime, merged_delta, batches, arm=arm, seed=seed, config=config, verify=verify, evaluate=evaluate)
        for arm in ARMS
    }
    if len({result["start_fingerprint"] for result in results.values()}) != 1:
        raise RuntimeError("RL arms did not use the same merged Dense start")
    parity_fields = ("rollout_calls", "rollout_groups", "rollout_samples", "verifier_calls", "optimizer_attempts")
    if len({tuple(results[arm]["budget"][field] for field in parity_fields) for arm in ARMS[1:]}) != 1:
        raise RuntimeError("The four training arms exceeded their matched rollout/update-attempt budget")
    return results


run_negative_rl = run_arms
