"""Stage 3: Clean Single Standard Online RL Backbone (KL-Anchored CISPO / GRPO).

Runs one clean, unpolluted standard online RL algorithm (~65% of total budget):
  - Fresh on-policy group rollouts (K=4 draws per prompt)
  - Exact deterministic reward verification + per-group relative advantages
  - Frozen-reference KL anchoring via `runtime.adapter_enabled(False)` (zero memory copy)
  - Supports `algo="cispo"` (default, clipped importance sampling preserving tail gradients)
    and `algo="grpo"` (clipped surrogate ratio)
  - Harvests verified high-scoring self-rollouts for Stage 4 mixed replay
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from .data_mix import ApexTask, verify_apex_answer
from .trajectory_warmup import low_var_kl


@dataclass(frozen=True)
class HighScoreTrajectory:
    """Verified high-scoring self-rollout harvested during Stage 3 RL for Stage 4 replay."""

    task_id: str
    domain: str
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    text: str
    mean_logprob: float


def compute_group_advantages(rewards: Sequence[float], draws: int) -> list[float]:
    """Compute exact per-prompt group-relative standardized advantages."""
    if draws < 1 or len(rewards) % draws != 0:
        raise ValueError("len(rewards) must be divisible by draws")
    advs: list[float] = []
    for start in range(0, len(rewards), draws):
        grp = [float(r) for r in rewards[start : start + draws]]
        mu = sum(grp) / len(grp)
        var = sum((r - mu) ** 2 for r in grp) / len(grp)
        std = math.sqrt(var)
        if std < 1e-8:
            advs.extend([0.0] * len(grp))
        else:
            advs.extend([(r - mu) / (std + 1e-6) for r in grp])
    return advs


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


class StandardRLBackbone:
    """Clean single-algorithm online RL backbone supporting CISPO (default) and GRPO."""

    def __init__(
        self,
        *,
        algo: str = "cispo",
        draws: int = 4,
        prompts_per_rollout: int = 4,
        updates_per_rollout: int = 2,
        max_active_per_update: int = 8,
        clip_eps: float = 0.25,
        kl_beta: float = 0.04,
        max_new_tokens: int = 10,
        temperature: float = 0.75,
        top_p: float = 0.95,
    ) -> None:
        algo_norm = str(algo).strip().lower()
        if algo_norm not in ("cispo", "grpo"):
            raise ValueError(f"Unsupported RL algorithm '{algo}'; expected 'cispo' or 'grpo'")
        if draws < 2:
            raise ValueError("draws must be >= 2 for group-relative RL")
        if updates_per_rollout < 1:
            raise ValueError("updates_per_rollout must be >= 1")
        self.algo = algo_norm
        self.draws = int(draws)
        self.prompts_per_rollout = int(prompts_per_rollout)
        self.updates_per_rollout = int(updates_per_rollout)
        self.max_active_per_update = int(max_active_per_update)
        self.clip_eps = float(clip_eps)
        self.kl_beta = float(kl_beta)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)

    def _policy_loss(
        self,
        cur_lp: torch.Tensor,
        old_lp: torch.Tensor,
        advantage: float,
    ) -> torch.Tensor:
        ratio = (cur_lp - old_lp).clamp(min=-10.0, max=10.0).exp()
        low = max(1e-3, 1.0 - self.clip_eps)
        high = 1.0 + self.clip_eps
        if self.algo == "cispo":
            # Clipped Importance Sampling Policy Optimization: stop-grad clipped weight preserves tail token grads.
            weight = ratio.detach().clamp(min=low, max=high)
            return -(weight * cur_lp * float(advantage)).mean()
        # Standard GRPO clipped surrogate objective.
        surr1 = ratio * float(advantage)
        surr2 = ratio.clamp(min=low, max=high) * float(advantage)
        return -torch.minimum(surr1, surr2).mean()

    def run(
        self,
        runtime,
        params: Sequence[torch.nn.Parameter],
        train_tasks: Sequence[ApexTask],
        *,
        steps: int,
        lr: float = 8e-4,
        weight_decay: float = 0.01,
        clip_norm: float = 1.0,
        seed: int = 0,
    ) -> dict[str, object]:
        """Execute exactly `steps` clean online RL gradient steps and harvest high-score trajectories."""
        if steps < 1:
            raise ValueError("Stage 3 RL steps must be >= 1")
        if not train_tasks:
            raise ValueError("train_tasks must be non-empty")

        optimizer = torch.optim.AdamW(list(params), lr=lr, weight_decay=weight_decay, foreach=False)
        gen = torch.Generator(device="cpu").manual_seed(seed * 12347 + 53)

        prompt_order: list[int] = []
        high_score_map: dict[tuple[str, str], HighScoreTrajectory] = {}
        history: list[dict[str, float | int | bool]] = []
        rollout_rewards_all: list[float] = []
        rollout_rounds = 0
        zero_variance_rounds = 0

        step_idx = 0
        while step_idx < steps:
            rollout_rounds += 1
            batch_p = min(self.prompts_per_rollout, len(train_tasks))
            while len(prompt_order) < batch_p:
                prompt_order.extend(torch.randperm(len(train_tasks), generator=gen).tolist())
            chosen_indices = prompt_order[:batch_p]
            prompt_order = prompt_order[batch_p:]
            batch_tasks = [train_tasks[i] for i in chosen_indices]

            # 1. Fresh on-policy rollouts from live policy.
            generations = runtime.generate(
                [t.prompt for t in batch_tasks],
                draws=self.draws,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                seed=seed * 31337 + rollout_rounds * 97 + 7,
                use_cache=True,
            )
            _synchronize(runtime.device)

            rewards: list[float] = []
            for g in generations:
                task = batch_tasks[g.prompt_index]
                ver = verify_apex_answer(task, g.text)
                r = 1.0 if (ver["correct"] and ver["format_ok"] and not ver["garbled"]) else 0.0
                rewards.append(r)
                if r > 0.5 and g.completion_ids:
                    mean_lp = float(sum(g.model_logprobs) / max(len(g.model_logprobs), 1)) if g.model_logprobs else -10.0
                    key = (task.id, g.text.strip())
                    prev = high_score_map.get(key)
                    if prev is None or mean_lp > prev.mean_logprob:
                        high_score_map[key] = HighScoreTrajectory(
                            task_id=task.id,
                            domain=task.domain,
                            prompt_ids=tuple(int(tok) for tok in g.prompt_ids),
                            completion_ids=tuple(int(tok) for tok in g.completion_ids),
                            text=g.text,
                            mean_logprob=mean_lp,
                        )

            rollout_rewards_all.extend(rewards)
            advs = compute_group_advantages(rewards, self.draws)

            active_rows = [
                (g, advs[i])
                for i, g in enumerate(generations)
                if abs(advs[i]) > 1e-8 and len(g.completion_ids) > 0
            ]
            fallback_kl_only = False
            if not active_rows:
                zero_variance_rounds += 1
                fallback_kl_only = True
                # Keep step budget strictly conserved with a clean reference-KL anchor step.
                active_rows = [
                    (g, 0.0)
                    for g in generations
                    if len(g.completion_ids) > 0
                ][: min(4, self.max_active_per_update)]
            else:
                # Balance positive and negative advantage rows up to max_active_per_update.
                pos_rows = [row for row in active_rows if row[1] > 0.0]
                neg_rows = [row for row in active_rows if row[1] < 0.0]
                half = max(1, self.max_active_per_update // 2)
                active_rows = pos_rows[:half] + neg_rows[: (self.max_active_per_update - min(len(pos_rows), half))]

            seqs = [(list(g.prompt_ids), list(g.completion_ids)) for g, _ in active_rows]
            row_advs = [adv for _, adv in active_rows]

            with torch.no_grad():
                old_lps = [lp.detach() for lp in runtime.teacher_forcing_batch(seqs)]
                with runtime.adapter_enabled(False):
                    ref_lps = [lp.detach() for lp in runtime.teacher_forcing_batch(seqs)]

            n_updates = min(self.updates_per_rollout, steps - step_idx)
            for micro in range(n_updates):
                optimizer.zero_grad(set_to_none=True)
                cur_lps = runtime.teacher_forcing_batch(seqs)
                losses = []
                kl_vals = []
                for cur, old, ref, adv in zip(cur_lps, old_lps, ref_lps, row_advs, strict=True):
                    kl = low_var_kl(cur, ref)
                    kl_vals.append(float(kl.detach().item()))
                    if fallback_kl_only:
                        losses.append(self.kl_beta * kl)
                    else:
                        pol = self._policy_loss(cur, old, adv)
                        losses.append(pol + self.kl_beta * kl)
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite Stage 3 {self.algo.upper()} loss at step {step_idx}")
                loss.backward()
                runtime.assert_frozen()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params), clip_norm).item())
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite Stage 3 {self.algo.upper()} grad_norm at step {step_idx}")
                optimizer.step()

                history.append(
                    {
                        "step": step_idx,
                        "rollout_round": rollout_rounds,
                        "micro": micro,
                        "loss": float(loss.detach().item()),
                        "mean_kl": sum(kl_vals) / max(len(kl_vals), 1),
                        "batch_reward": sum(rewards) / max(len(rewards), 1),
                        "active_trajectories": len(active_rows),
                        "fallback_kl_only": fallback_kl_only,
                        "grad_norm": grad_norm,
                    }
                )
                step_idx += 1

        _synchronize(runtime.device)
        high_score_sorted = sorted(high_score_map.values(), key=lambda t: t.mean_logprob, reverse=True)
        return {
            "algo": self.algo,
            "steps_executed": len(history),
            "rollout_rounds": rollout_rounds,
            "zero_variance_rounds": zero_variance_rounds,
            "mean_rollout_reward": sum(rollout_rewards_all) / max(len(rollout_rewards_all), 1),
            "harvested_high_score_count": len(high_score_sorted),
            "high_score_trajectories": high_score_sorted,
            "final_loss": history[-1]["loss"] if history else None,
            "history": history,
        }
