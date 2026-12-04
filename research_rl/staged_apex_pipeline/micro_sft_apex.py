"""Stage 4: Guarded Micro-Dose SFT Apex Polisher with 3 Safety Locks.

Implements the user's "last tiny dose of SFT to reach the apex" without erasing RL generalization:
  1. True Micro-Dose:
       - lr = 0.2x standard SFT learning rate (strictly bounded)
       - steps <= 15% of total gradient step budget
  2. Mixed Replay:
       - Blends gold training tasks + 25% Stage 3 self-mined high-scoring trajectories
         + LM anchor samples so pure hard labels do not flatten the RL decision boundary
  3. Reuses Item #29 CosineWarmupOnlineBOScheduler + Dual-Gate Zero-Regression Guard:
       - Monitors validation NLL (on val_tasks) AND LM anchor NLL (on lm_anchor_train, zero test touch!)
       - On any validation NLL degradation or LM NLL redline breach, triggers 0.0 bit-exact rollback
         to the best apex snapshot!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Callable, Sequence

import torch

from research_rl.cosine_bo_scheduler.scheduler import CosineWarmupOnlineBOScheduler

from .data_mix import ApexTask, encode_lm_anchor_pair
from .standard_rl import HighScoreTrajectory


def snapshot_parameters(params: Sequence[torch.nn.Parameter]) -> list[torch.Tensor]:
    """Capture CPU FP32 bit-exact snapshot of trainable adapter parameters."""
    return [p.detach().to(device="cpu", copy=True) for p in params]


@torch.no_grad()
def restore_parameters(
    params: Sequence[torch.nn.Parameter],
    snapshot: Sequence[torch.Tensor],
) -> float:
    """Restore trainable adapter parameters bit-exactly and return max abs weight drift (must be 0.0)."""
    max_drift = 0.0
    for param, snap in zip(params, snapshot, strict=True):
        param.copy_(snap.to(device=param.device, dtype=param.dtype))
        drift = float((param.detach().cpu() - snap).abs().max().item())
        if drift > max_drift:
            max_drift = drift
    return max_drift


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class MicroSFTConfig:
    """Configuration for Stage 4 guarded micro-dose SFT."""

    lr_ratio_to_standard: float = 0.20
    max_budget_fraction: float = 0.15
    replay_ratio: float = 0.25
    anchor_ratio: float = 0.20
    batch_size: int = 4
    weight_decay: float = 0.01
    base_clip_norm: float = 0.50
    val_nll_tolerance: float = 0.015
    max_lm_nll_drift: float = 0.08
    window_steps: int = 2


class MicroSFTApexPolisher:
    """Stage 4 polisher combining micro-dose LR, Stage-3 replay + LM anchor mix, and #29 BO zero-regression guard."""

    def __init__(self, config: MicroSFTConfig | None = None) -> None:
        self.config = config if config is not None else MicroSFTConfig()
        if not (0.0 < self.config.lr_ratio_to_standard <= 0.25):
            raise ValueError("Micro-SFT lr_ratio_to_standard must lie in (0, 0.25]")
        if not (0.0 < self.config.max_budget_fraction <= 0.20):
            raise ValueError("Micro-SFT max_budget_fraction must lie in (0, 0.20]")

    def _build_mixed_replay_plan(
        self,
        *,
        num_gold: int,
        num_replay: int,
        num_lm: int,
        steps: int,
        batch_size: int,
        seed: int,
    ) -> tuple[list[list[tuple[str, int]]], dict[str, float | int]]:
        """Build deterministic batches blending gold tasks, 25% Stage 3 replay, and LM anchor."""
        total_slots = steps * batch_size
        target_replay = int(round(total_slots * self.config.replay_ratio)) if num_replay > 0 else 0
        target_lm = int(round(total_slots * self.config.anchor_ratio)) if num_lm > 0 else 0
        if target_replay + target_lm >= total_slots:
            target_lm = min(target_lm, max(0, total_slots // 4))
            target_replay = min(target_replay, max(0, total_slots - target_lm - steps))
        target_gold = total_slots - target_replay - target_lm

        gen = torch.Generator(device="cpu").manual_seed(seed * 19997 + 89)

        def _cycle(n: int, need: int) -> list[int]:
            if n <= 0 or need <= 0:
                return []
            out: list[int] = []
            while len(out) < need:
                out.extend(torch.randperm(n, generator=gen).tolist())
            return out[:need]

        gold_ids = _cycle(num_gold, target_gold)
        replay_ids = _cycle(num_replay, target_replay)
        lm_ids = _cycle(num_lm, target_lm)

        # Spread replay and LM slots evenly across steps.
        slots_flat: list[tuple[str, int]] = []
        g_ptr = r_ptr = l_ptr = 0
        r_acc = l_acc = 0.0
        r_quota = float(target_replay) / float(steps)
        l_quota = float(target_lm) / float(steps)
        batches: list[list[tuple[str, int]]] = []

        for s in range(steps):
            remaining_steps = steps - s
            r_acc += r_quota
            l_acc += l_quota
            n_r = min(target_replay - r_ptr, int(r_acc + 1e-9))
            n_l = min(target_lm - l_ptr, int(l_acc + 1e-9))
            if remaining_steps == 1:
                n_r = min(batch_size - 1, target_replay - r_ptr)
                n_l = min(max(0, batch_size - 1 - n_r), target_lm - l_ptr)
            while n_r + n_l > max(0, batch_size - 1):
                if n_l > 0:
                    n_l -= 1
                elif n_r > 0:
                    n_r -= 1
                else:
                    break
            r_acc -= n_r
            l_acc -= n_l
            n_g = batch_size - n_r - n_l
            batch: list[tuple[str, int]] = []
            for _ in range(n_g):
                batch.append(("gold", gold_ids[g_ptr % len(gold_ids)]))
                g_ptr += 1
            for _ in range(n_r):
                batch.append(("replay", replay_ids[r_ptr]))
                r_ptr += 1
            for _ in range(n_l):
                batch.append(("lm", lm_ids[l_ptr]))
                l_ptr += 1
            batches.append(batch)
            slots_flat.extend(batch)

        n_gold_real = sum(1 for k, _ in slots_flat if k == "gold")
        n_replay_real = sum(1 for k, _ in slots_flat if k == "replay")
        n_lm_real = sum(1 for k, _ in slots_flat if k == "lm")
        stats: dict[str, float | int] = {
            "total_slots": total_slots,
            "gold_slots": n_gold_real,
            "replay_slots": n_replay_real,
            "lm_anchor_slots": n_lm_real,
            "realized_gold_ratio": float(n_gold_real) / float(total_slots),
            "realized_replay_ratio": float(n_replay_real) / float(total_slots),
            "realized_lm_ratio": float(n_lm_real) / float(total_slots),
        }
        return batches, stats

    def run(
        self,
        runtime,
        params: Sequence[torch.nn.Parameter],
        *,
        train_tasks: Sequence[ApexTask],
        stage3_replay: Sequence[HighScoreTrajectory],
        lm_anchors: Sequence[ApexTask],
        eval_val_nll: Callable[[], float],
        eval_guard_lm_nll: Callable[[], float],
        steps: int,
        total_budget: int,
        standard_sft_lr: float,
        seed: int = 0,
    ) -> dict[str, object]:
        """Execute Stage 4 guarded micro-dose SFT with #29 BO scheduler & 0.0 bit-exact rollback."""
        max_allowed = max(1, int(math.ceil(total_budget * self.config.max_budget_fraction)))
        if steps < 1 or steps > max_allowed:
            raise ValueError(
                f"Stage 4 steps ({steps}) must lie in [1, {max_allowed}] "
                f"(<= {self.config.max_budget_fraction:.0%} of budget={total_budget})"
            )

        micro_lr = float(standard_sft_lr) * self.config.lr_ratio_to_standard
        encoded_gold = [
            (runtime.encode_prompt(t.prompt), runtime.encode_completion(t.answer))
            for t in train_tasks
        ]
        encoded_replay = [
            (list(tr.prompt_ids), list(tr.completion_ids))
            for tr in stage3_replay
            if len(tr.completion_ids) > 0
        ]
        encoded_lm = [encode_lm_anchor_pair(runtime, lm) for lm in lm_anchors] if lm_anchors else []

        plan, mix_stats = self._build_mixed_replay_plan(
            num_gold=len(encoded_gold),
            num_replay=len(encoded_replay),
            num_lm=len(encoded_lm),
            steps=steps,
            batch_size=self.config.batch_size,
            seed=seed,
        )

        param_list = list(params)
        optimizer = torch.optim.AdamW(
            param_list,
            lr=micro_lr,
            weight_decay=self.config.weight_decay,
            foreach=False,
        )
        window_steps = max(1, min(self.config.window_steps, steps))
        warmup_steps = max(1, min(steps - 1, steps // 3)) if steps > 1 else 0

        # Direct reuse of Item #29 CosineWarmupOnlineBOScheduler!
        scheduler = CosineWarmupOnlineBOScheduler(
            optimizer,
            total_steps=steps,
            warmup_steps=warmup_steps,
            window_steps=window_steps,
            min_lr_ratio=0.10,
            base_clip_norm=self.config.base_clip_norm,
            base_weight_decay=self.config.weight_decay,
            spike_rollback_ratio=1.02,
            spike_rollback_abs=0.025,
            degradation_patience=1,
            degradation_margin=self.config.val_nll_tolerance,
            stop_patience=2,
            enable_rollback=True,
            restore_best_on_stop=True,
            tracked_params=param_list,
            seed=seed,
        )

        # Baseline guard measurements at post_stage3 (zero test-set leakage: uses val_tasks & lm_anchor_train).
        base_val_nll = float(eval_val_nll())
        base_lm_nll = float(eval_guard_lm_nll())
        scheduler.observe_initial_validation(base_val_nll)

        best_val_nll = base_val_nll
        best_lm_nll = base_lm_nll
        best_step = 0
        best_snapshot = snapshot_parameters(param_list)

        max_rollback_drift = 0.0
        guard_rollbacks = 0
        lm_redline_breaches = 0
        val_degradation_breaches = 0
        steps_executed = 0
        stopped_early = False
        stop_reason: str | None = None
        guard_history: list[dict[str, object]] = [
            {
                "step": 0,
                "val_nll": base_val_nll,
                "guard_lm_nll": base_lm_nll,
                "delta_guard_lm_nll": 0.0,
                "action": "post_stage3_baseline",
                "rolled_back": False,
                "rollback_drift": 0.0,
            }
        ]
        step_losses: list[float] = []

        window_t0 = perf_counter()
        for step in range(steps):
            batch_spec = plan[step]
            seqs: list[tuple[list[int], list[int]]] = []
            for kind, idx in batch_spec:
                if kind == "gold":
                    seqs.append(encoded_gold[idx])
                elif kind == "replay":
                    seqs.append(encoded_replay[idx])
                else:
                    seqs.append(encoded_lm[idx])

            optimizer.zero_grad(set_to_none=True)
            logprobs = runtime.teacher_forcing_batch(seqs)
            loss = -torch.cat(logprobs).mean()
            if not torch.isfinite(loss):
                drift = restore_parameters(param_list, best_snapshot)
                max_rollback_drift = max(max_rollback_drift, drift)
                guard_rollbacks += 1
                stopped_early = True
                stop_reason = "nonfinite_loss_rollback"
                break

            loss.backward()
            runtime.assert_frozen()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(param_list, scheduler.current_clip_norm).item())
            if not math.isfinite(grad_norm):
                drift = restore_parameters(param_list, best_snapshot)
                max_rollback_drift = max(max_rollback_drift, drift)
                guard_rollbacks += 1
                stopped_early = True
                stop_reason = "nonfinite_grad_rollback"
                break

            optimizer.step()
            scheduler.step(grad_norm=grad_norm)
            steps_executed += 1
            step_losses.append(float(loss.detach().item()))

            is_boundary = scheduler.is_validation_step() or (steps_executed == steps)
            if is_boundary:
                win_dt = max(1e-4, perf_counter() - window_t0)
                window_t0 = perf_counter()
                cur_val_nll = float(eval_val_nll())
                cur_lm_nll = float(eval_guard_lm_nll())
                delta_lm = cur_lm_nll - base_lm_nll

                lm_breach = (not math.isfinite(cur_lm_nll)) or (delta_lm > self.config.max_lm_nll_drift)
                val_breach = (not math.isfinite(cur_val_nll)) or (
                    cur_val_nll > best_val_nll + self.config.val_nll_tolerance
                )
                # Feed penalized validation loss to #29 scheduler if LM redline breached.
                bo_val = cur_val_nll + (1.0 + max(0.0, delta_lm) if lm_breach else 0.0)
                decision = scheduler.observe_validation(bo_val, window_wall_sec=win_dt)
                max_rollback_drift = max(max_rollback_drift, float(decision.rollback_max_weight_drift))

                rolled_back = False
                drift = 0.0
                if lm_breach or val_breach or decision.rolled_back:
                    if lm_breach:
                        lm_redline_breaches += 1
                    if val_breach:
                        val_degradation_breaches += 1
                    drift = restore_parameters(param_list, best_snapshot)
                    max_rollback_drift = max(max_rollback_drift, drift)
                    guard_rollbacks += 1
                    rolled_back = True
                    action = (
                        "rollback_lm_redline"
                        if lm_breach
                        else ("rollback_val_nll_degradation" if val_breach else decision.action)
                    )
                elif cur_val_nll < best_val_nll:
                    best_val_nll = cur_val_nll
                    best_lm_nll = cur_lm_nll
                    best_step = steps_executed
                    best_snapshot = snapshot_parameters(param_list)
                    action = f"accept_new_apex_{decision.action}"
                else:
                    action = f"hold_{decision.action}"

                guard_history.append(
                    {
                        "step": steps_executed,
                        "val_nll": cur_val_nll if math.isfinite(cur_val_nll) else None,
                        "guard_lm_nll": cur_lm_nll if math.isfinite(cur_lm_nll) else None,
                        "delta_guard_lm_nll": delta_lm if math.isfinite(delta_lm) else None,
                        "lr": float(decision.lr),
                        "clip_norm": float(decision.clip_norm),
                        "bo_action": decision.action,
                        "action": action,
                        "rolled_back": rolled_back,
                        "rollback_drift": drift,
                    }
                )
                if decision.should_stop:
                    stopped_early = True
                    stop_reason = decision.stop_reason or "scheduler_early_stop"
                    break

        # Final invariant: always land bit-exactly on best_snapshot (zero regression guarantee).
        final_restore_drift = restore_parameters(param_list, best_snapshot)
        max_rollback_drift = max(max_rollback_drift, final_restore_drift, float(scheduler.rollback_max_weight_drift))
        _synchronize(runtime.device)

        return {
            "steps_executed": steps_executed,
            "steps_budget": steps,
            "micro_lr": micro_lr,
            "standard_sft_lr": float(standard_sft_lr),
            "lr_ratio": self.config.lr_ratio_to_standard,
            "mix_stats": mix_stats,
            "base_val_nll": base_val_nll,
            "best_val_nll": best_val_nll,
            "val_nll_improvement": base_val_nll - best_val_nll,
            "base_guard_lm_nll": base_lm_nll,
            "best_guard_lm_nll": best_lm_nll,
            "best_step": best_step,
            "guard_rollbacks": guard_rollbacks,
            "lm_redline_breaches": lm_redline_breaches,
            "val_degradation_breaches": val_degradation_breaches,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "max_rollback_weight_drift": max_rollback_drift,
            "cosine_bo_reused": True,
            "bo_overhead_ms_total": float(scheduler.bo_overhead_ms_total),
            "bo_hyperparam_updates": int(scheduler.hyperparam_updates_count),
            "bo_scheduler_rollbacks": int(scheduler.rollback_count),
            "step_losses": step_losses,
            "guard_history": guard_history,
        }
