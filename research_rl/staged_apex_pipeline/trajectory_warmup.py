"""Stage 2: Single-Model On-Policy Trajectory Mining & Mild Error-Surface Warmup.

Strictly uses the current single model itself (zero external teacher):
  1. Generates K=4 on-policy trajectories per training task.
  2. Separates self-generated positives (Y+: exact verified correct & valid format)
     from hard negatives (Y-: real mistakes, prioritized by highest model confidence).
  3. Runs ~20% of total step budget as mild trajectory-conditioned warmup:
       - Clamped positive NLL on Y+ with reference KL anchor
       - Bounded softplus KL-anchored negative repulsion on Y-
       - Mixed LM anchor samples at configured anchor_ratio
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch.nn import functional as F

from .data_mix import ApexTask, encode_lm_anchor_pair, verify_apex_answer


@dataclass(frozen=True)
class MinedTrajectory:
    """Single self-sampled trajectory from the current model."""

    task_id: str
    domain: str
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    text: str
    correct: bool
    format_ok: bool
    failure_type: str
    mean_logprob: float
    source_stage: str = "stage2_mine"


@dataclass(frozen=True)
class TrajectoryPool:
    """Partitioned self-sampled positives (Y+) and hard negatives (Y-)."""

    positives: tuple[MinedTrajectory, ...]
    hard_negatives: tuple[MinedTrajectory, ...]
    total_sampled: int
    prompts_mined: int
    draws_per_prompt: int
    failure_breakdown: dict[str, int]


def low_var_kl(cur_lp: torch.Tensor, ref_lp: torch.Tensor) -> torch.Tensor:
    """Schulman unbiased low-variance KL estimator k3: exp(r) - r - 1 with r = ref - cur."""
    log_r = (ref_lp - cur_lp).clamp(min=-10.0, max=10.0)
    return (log_r.exp() - log_r - 1.0).mean()


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


class SingleModelTrajectoryMiner:
    """Mines on-policy Y+/Y- trajectories from the model itself and runs mild warmup."""

    def __init__(
        self,
        *,
        draws: int = 4,
        max_prompts: int = 12,
        max_new_tokens: int = 10,
        temperature: float = 0.70,
        top_p: float = 0.95,
        pos_nll_cap: float = 4.0,
        neg_weight: float = 0.20,
        neg_margin: float = 0.50,
        kl_beta: float = 0.04,
        anchor_loss_weight: float = 0.25,
    ) -> None:
        if draws < 2:
            raise ValueError("draws must be >= 2 for self-trajectory mining")
        self.draws = int(draws)
        self.max_prompts = int(max_prompts)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.pos_nll_cap = float(pos_nll_cap)
        self.neg_weight = float(neg_weight)
        self.neg_margin = float(neg_margin)
        self.kl_beta = float(kl_beta)
        self.anchor_loss_weight = float(anchor_loss_weight)

    @torch.no_grad()
    def mine_trajectories(
        self,
        runtime,
        train_tasks: Sequence[ApexTask],
        *,
        seed: int = 0,
        batch_prompts: int = 4,
    ) -> TrajectoryPool:
        """Sample K=draws trajectories per prompt using ONLY the current single model."""
        if not train_tasks:
            raise ValueError("train_tasks must be non-empty")

        gen = torch.Generator(device="cpu").manual_seed(seed * 9973 + 29)
        count = min(self.max_prompts, len(train_tasks))
        perm = torch.randperm(len(train_tasks), generator=gen).tolist()[:count]
        selected = [train_tasks[i] for i in perm]

        positives: list[MinedTrajectory] = []
        hard_negatives: list[MinedTrajectory] = []
        failure_breakdown: dict[str, int] = {}
        seen_pos: set[tuple[str, str]] = set()
        seen_neg: set[tuple[str, str]] = set()
        total_sampled = 0

        for start in range(0, len(selected), max(1, batch_prompts)):
            chunk = selected[start : start + max(1, batch_prompts)]
            generations = runtime.generate(
                [t.prompt for t in chunk],
                draws=self.draws,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                seed=seed * 1009 + start * 37 + 11,
                use_cache=True,
            )
            _synchronize(runtime.device)
            for g in generations:
                total_sampled += 1
                task = chunk[g.prompt_index]
                ver = verify_apex_answer(task, g.text)
                comp_ids = tuple(int(tok) for tok in g.completion_ids)
                if not comp_ids:
                    continue
                mean_lp = float(sum(g.model_logprobs) / max(len(g.model_logprobs), 1)) if g.model_logprobs else -10.0
                traj = MinedTrajectory(
                    task_id=task.id,
                    domain=task.domain,
                    prompt_ids=tuple(int(tok) for tok in g.prompt_ids),
                    completion_ids=comp_ids,
                    text=g.text,
                    correct=bool(ver["correct"]),
                    format_ok=bool(ver["format_ok"]),
                    failure_type=str(ver.get("failure_type", "ok")),
                    mean_logprob=mean_lp,
                )
                key = (task.id, g.text.strip())
                if traj.correct and traj.format_ok and not ver["garbled"]:
                    if key not in seen_pos:
                        seen_pos.add(key)
                        positives.append(traj)
                else:
                    ftype = traj.failure_type
                    failure_breakdown[ftype] = failure_breakdown.get(ftype, 0) + 1
                    if key not in seen_neg:
                        seen_neg.add(key)
                        hard_negatives.append(traj)

        # Sort hard negatives by highest confidence (most confident errors first),
        # and positives by moderate-to-high confidence.
        hard_negatives.sort(key=lambda t: t.mean_logprob, reverse=True)
        positives.sort(key=lambda t: t.mean_logprob, reverse=True)

        return TrajectoryPool(
            positives=tuple(positives),
            hard_negatives=tuple(hard_negatives),
            total_sampled=total_sampled,
            prompts_mined=len(selected),
            draws_per_prompt=self.draws,
            failure_breakdown=failure_breakdown,
        )

    def run_warmup(
        self,
        runtime,
        params: Sequence[torch.nn.Parameter],
        pool: TrajectoryPool,
        lm_anchors: Sequence[ApexTask],
        *,
        steps: int,
        lr: float = 6e-4,
        anchor_ratio: float = 0.20,
        weight_decay: float = 0.01,
        clip_norm: float = 1.0,
        seed: int = 0,
    ) -> dict[str, object]:
        """Run mild trajectory-conditioned warmup for exactly `steps` gradient steps."""
        if steps < 1:
            raise ValueError("Stage 2 warmup steps must be >= 1")

        # Pre-encode LM anchor pairs.
        encoded_lm = [encode_lm_anchor_pair(runtime, lm) for lm in lm_anchors] if lm_anchors else []

        # Precompute frozen reference log-probs for all mined positives and hard negatives.
        pos_list = list(pool.positives)
        neg_list = list(pool.hard_negatives)

        @torch.no_grad()
        def _ref_logprobs(items: list[MinedTrajectory]) -> list[torch.Tensor]:
            if not items:
                return []
            out: list[torch.Tensor] = []
            with runtime.adapter_enabled(False):
                for i in range(0, len(items), 8):
                    seqs = [(list(t.prompt_ids), list(t.completion_ids)) for t in items[i : i + 8]]
                    out.extend([lp.detach() for lp in runtime.teacher_forcing_batch(seqs)])
            return out

        pos_refs = _ref_logprobs(pos_list)
        neg_refs = _ref_logprobs(neg_list)

        optimizer = torch.optim.AdamW(list(params), lr=lr, weight_decay=weight_decay, foreach=False)
        gen = torch.Generator(device="cpu").manual_seed(seed * 4099 + 73)

        def _order(n: int, need: int) -> list[int]:
            if n == 0:
                return []
            seq: list[int] = []
            while len(seq) < need:
                seq.extend(torch.randperm(n, generator=gen).tolist())
            return seq[:need]

        pos_per_step = 2 if pos_list else 0
        neg_per_step = 2 if neg_list else 0
        pos_order = _order(len(pos_list), steps * max(pos_per_step, 1))
        neg_order = _order(len(neg_list), steps * max(neg_per_step, 1))
        lm_order = _order(len(encoded_lm), steps) if encoded_lm else []

        # Deterministic Bresenham placement of LM anchor updates across Stage 2 steps.
        target_lm_steps = int(round(steps * max(anchor_ratio * 2.0, anchor_ratio))) if (encoded_lm and anchor_ratio > 0.0) else 0
        target_lm_steps = min(steps, max(1 if (encoded_lm and anchor_ratio > 0.0) else 0, target_lm_steps))
        lm_step_mask = [False] * steps
        if target_lm_steps > 0:
            acc = 0.0
            placed = 0
            quota = float(target_lm_steps) / float(steps)
            for s in range(steps):
                acc += quota
                if acc >= 1.0 - 1e-9 and placed < target_lm_steps:
                    lm_step_mask[s] = True
                    acc -= 1.0
                    placed += 1
            for s in range(steps):
                if placed >= target_lm_steps:
                    break
                if not lm_step_mask[s]:
                    lm_step_mask[s] = True
                    placed += 1

        history: list[dict[str, float | int | bool]] = []
        lm_ptr = 0
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss_terms: list[torch.Tensor] = []
            pos_loss_val = 0.0
            neg_loss_val = 0.0
            lm_loss_val = 0.0

            if pos_per_step > 0:
                p_idxs = pos_order[step * pos_per_step : (step + 1) * pos_per_step]
                p_seqs = [(list(pos_list[i].prompt_ids), list(pos_list[i].completion_ids)) for i in p_idxs]
                p_cur = runtime.teacher_forcing_batch(p_seqs)
                p_losses = []
                for cur, idx in zip(p_cur, p_idxs, strict=True):
                    nll = (-cur).clamp(max=self.pos_nll_cap).mean()
                    kl = low_var_kl(cur, pos_refs[idx])
                    p_losses.append(nll + self.kl_beta * kl)
                p_term = torch.stack(p_losses).mean()
                pos_loss_val = float(p_term.detach().item())
                loss_terms.append(p_term)

            if neg_per_step > 0:
                n_idxs = neg_order[step * neg_per_step : (step + 1) * neg_per_step]
                n_seqs = [(list(neg_list[i].prompt_ids), list(neg_list[i].completion_ids)) for i in n_idxs]
                n_cur = runtime.teacher_forcing_batch(n_seqs)
                n_losses = []
                for cur, idx in zip(n_cur, n_idxs, strict=True):
                    ref = neg_refs[idx]
                    # Bounded smooth hinge repulsion: gently pushes down overconfident errors,
                    # smoothly saturates to 0 once below (ref - neg_margin) so logits never explode.
                    repulse = F.softplus(cur.mean() - (ref.mean() - self.neg_margin))
                    kl = low_var_kl(cur, ref)
                    n_losses.append(self.neg_weight * repulse + self.kl_beta * kl)
                n_term = torch.stack(n_losses).mean()
                neg_loss_val = float(n_term.detach().item())
                loss_terms.append(n_term)

            used_lm = False
            if lm_step_mask[step] and encoded_lm:
                lm_seq = encoded_lm[lm_order[lm_ptr % len(lm_order)]]
                lm_ptr += 1
                lm_lp = runtime.teacher_forcing_batch([lm_seq])[0]
                lm_term = (-lm_lp).mean() * self.anchor_loss_weight
                lm_loss_val = float(lm_term.detach().item())
                loss_terms.append(lm_term)
                used_lm = True

            if not loss_terms:
                # Edge fallback when neither trajectories nor LM anchors exist.
                continue

            total_loss = torch.stack(loss_terms).sum()
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite Stage 2 warmup loss at step {step}")
            total_loss.backward()
            runtime.assert_frozen()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params), clip_norm).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite Stage 2 warmup grad_norm at step {step}")
            optimizer.step()

            history.append(
                {
                    "step": step,
                    "loss": float(total_loss.detach().item()),
                    "pos_loss": pos_loss_val,
                    "neg_loss": neg_loss_val,
                    "lm_loss": lm_loss_val,
                    "used_lm_anchor": used_lm,
                    "grad_norm": grad_norm,
                }
            )

        _synchronize(runtime.device)
        return {
            "steps_executed": len(history),
            "mined_total": pool.total_sampled,
            "mined_positives": len(pool.positives),
            "mined_hard_negatives": len(pool.hard_negatives),
            "prompts_mined": pool.prompts_mined,
            "draws_per_prompt": pool.draws_per_prompt,
            "failure_breakdown": dict(pool.failure_breakdown),
            "lm_anchor_steps": sum(1 for row in history if row["used_lm_anchor"]),
            "final_loss": history[-1]["loss"] if history else None,
            "history": history,
        }
