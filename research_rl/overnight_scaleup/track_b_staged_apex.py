"""Track B: Long-horizon Staged Apex Pipeline scale-up (rank-8 LoRA, B=160 steps, 3-axis evaluation)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from statistics import mean, stdev
from time import perf_counter
from typing import Callable, Sequence

import torch

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.cosine_bo_scheduler.scheduler import CosineWarmupOnlineBOScheduler
from research_rl.staged_apex_pipeline.data_mix import (
    ApexTask,
    MixedDatasetBuilder,
    MixedDatasetBundle,
    encode_lm_anchor_pair,
    verify_apex_answer,
)
from research_rl.staged_apex_pipeline.micro_sft_apex import restore_parameters, snapshot_parameters
from research_rl.staged_apex_pipeline.pipeline import (
    BudgetAllocation,
    ForwardCallCounter,
    active_lora_adapter,
    compute_stage_delta,
    evaluate_lm_nll,
    evaluate_task_nll_and_gold_prob,
    run_standard_sft,
)
from research_rl.staged_apex_pipeline.standard_rl import HighScoreTrajectory, StandardRLBackbone
from research_rl.staged_apex_pipeline.trajectory_warmup import SingleModelTrajectoryMiner

from .datasets import build_track_b_dataset

ARM_NAMES_B: tuple[str, ...] = (
    "arm0_frozen",
    "arm1_pure_sft",
    "arm2_pure_standard_rl",
    "arm3_classic_sft_then_rl",
    "arm4_rl_then_heavy_unguarded_sft",
    "arm5_staged_apex_ours",
)

COMPARED_BASELINES_B: tuple[str, ...] = (
    "arm1_pure_sft",
    "arm2_pure_standard_rl",
    "arm3_classic_sft_then_rl",
    "arm4_rl_then_heavy_unguarded_sft",
)

METRIC_HIGHER_IS_BETTER_B: dict[str, bool] = {
    "id_pass_at_1": True,
    "id_pass_at_4": True,
    "id_gold_prob": True,
    "id_test_nll": False,
    "ood_c_pass_at_1": True,
    "ood_c_gold_prob": True,
    "ood_c_nll": False,
    "lm_test_nll": False,
    "delta_lm_nll": False,
}


@dataclass(frozen=True)
class LongApexConfig:
    """Long-horizon B=160 rank-8 LoRA Staged Apex configuration."""

    total_budget: int = 160
    stage2_steps: int = 24       # 15%
    stage3_steps: int = 104      # 65%
    stage4_steps: int = 32       # 20%
    lora_rank: int = 8
    lora_alpha: float = 16.0
    anchor_ratio: float = 0.20
    standard_sft_lr: float = 1.0e-3
    sft_batch_size: int = 4
    warmup_lr: float = 4.0e-4
    warmup_draws: int = 4
    warmup_prompts: int = 32
    rl_algo: str = "cispo"
    rl_lr: float = 4.0e-4
    rl_draws: int = 4
    rl_prompts_per_rollout: int = 4
    rl_updates_per_rollout: int = 4
    rl_clip_eps: float = 0.25
    rl_kl_beta: float = 0.05
    micro_sft_lr_ratio: float = 0.35
    micro_sft_replay_ratio: float = 0.25
    micro_sft_val_tol: float = 0.02
    micro_sft_lm_redline: float = 0.08
    micro_sft_window_steps: int = 4
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    max_new_tokens: int = 10
    eval_pass_k: int = 4

    def __post_init__(self) -> None:
        if self.stage2_steps + self.stage3_steps + self.stage4_steps != self.total_budget:
            raise ValueError(
                f"Budget conservation violated: {self.stage2_steps}+{self.stage3_steps}+{self.stage4_steps}!={self.total_budget}"
            )

    @classmethod
    def for_mode(cls, *, quick: bool) -> "LongApexConfig":
        if quick:
            return cls(
                total_budget=20,
                stage2_steps=3,
                stage3_steps=13,
                stage4_steps=4,
                warmup_prompts=8,
                rl_updates_per_rollout=2,
                micro_sft_window_steps=2,
            )
        return cls()


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _mean_std(vals: Sequence[float]) -> dict[str, float]:
    xs = [float(v) for v in vals]
    return {
        "mean": float(mean(xs)) if xs else 0.0,
        "std": float(stdev(xs)) if len(xs) > 1 else 0.0,
    }


def _adapter_seed(seed: int) -> int:
    # Exact same initial rank-8 LoRA weights across all 5 trained arms per seed.
    return int(seed) * 10007 + 32042


@torch.no_grad()
def _eval_pass_at_1_fast(
    runtime: QwenRuntime,
    tasks: Sequence[ApexTask],
    *,
    max_new_tokens: int = 10,
    chunk_size: int = 24,
) -> tuple[float, int]:
    correct = 0
    for start in range(0, len(tasks), chunk_size):
        chunk = tasks[start : start + chunk_size]
        gens = runtime.generate(
            [t.prompt for t in chunk],
            draws=1,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_cache=True,
        )
        _sync(runtime.device)
        for task, g in zip(chunk, gens, strict=True):
            if verify_apex_answer(task, g.text)["correct"]:
                correct += 1
    return float(correct) / max(len(tasks), 1), correct


@torch.no_grad()
def _eval_pass_at_k_fast(
    runtime: QwenRuntime,
    tasks: Sequence[ApexTask],
    *,
    k: int = 4,
    max_new_tokens: int = 10,
    temperature: float = 0.70,
    top_p: float = 0.95,
    seed: int = 0,
    chunk_size: int = 8,
) -> tuple[float, int]:
    solved = 0
    for start in range(0, len(tasks), chunk_size):
        chunk = tasks[start : start + chunk_size]
        gens = runtime.generate(
            [t.prompt for t in chunk],
            draws=k,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed * 4093 + start * 19 + 5,
            use_cache=True,
        )
        _sync(runtime.device)
        by_prompt = {i: False for i in range(len(chunk))}
        for g in gens:
            if not by_prompt[g.prompt_index]:
                if verify_apex_answer(chunk[g.prompt_index], g.text)["correct"]:
                    by_prompt[g.prompt_index] = True
        solved += sum(1 for ok in by_prompt.values() if ok)
    return float(solved) / max(len(tasks), 1), solved


@torch.no_grad()
def evaluate_three_axis_fast(
    runtime: QwenRuntime,
    dataset: MixedDatasetBundle,
    *,
    eval_seed: int = 0,
    max_new_tokens: int = 10,
    pass_k: int = 4,
    frozen_lm_nll: float | None = None,
) -> dict[str, float | int]:
    """Exact 3-axis evaluation matching staged_apex_pipeline semantics with efficient MPS batching."""
    id_p1, id_p1_cnt = _eval_pass_at_1_fast(runtime, dataset.heldout_id_test, max_new_tokens=max_new_tokens)
    id_pk, id_pk_cnt = _eval_pass_at_k_fast(
        runtime,
        dataset.heldout_id_test,
        k=pass_k,
        max_new_tokens=max_new_tokens,
        seed=eval_seed,
    )
    id_nll, id_gold_prob = evaluate_task_nll_and_gold_prob(runtime, dataset.heldout_id_test, batch_size=16)

    ood_p1, ood_p1_cnt = _eval_pass_at_1_fast(runtime, dataset.heldout_ood_test, max_new_tokens=max_new_tokens)
    ood_nll, ood_gold_prob = evaluate_task_nll_and_gold_prob(runtime, dataset.heldout_ood_test, batch_size=16)

    lm_nll = evaluate_lm_nll(runtime, dataset.lm_anchor_test)
    delta_lm = 0.0 if frozen_lm_nll is None else (lm_nll - float(frozen_lm_nll))

    return {
        "id_pass_at_1": float(id_p1),
        "id_pass_at_1_count": int(id_p1_cnt),
        "id_pass_at_4": float(id_pk),
        "id_pass_at_4_count": int(id_pk_cnt),
        "id_gold_prob": float(id_gold_prob),
        "id_test_nll": float(id_nll),
        "ood_c_pass_at_1": float(ood_p1),
        "ood_c_pass_at_1_count": int(ood_p1_cnt),
        "ood_c_gold_prob": float(ood_gold_prob),
        "ood_c_nll": float(ood_nll),
        "lm_test_nll": float(lm_nll),
        "delta_lm_nll": float(delta_lm),
    }


class LongHorizonMicroSFTPolisher:
    """Stage 4 guarded micro-dose SFT polisher supporting 20% budget (32 steps) & 0.35x LR + #29 BO dual-gate rollback."""

    def __init__(self, config: LongApexConfig) -> None:
        self.config = config

    def _build_mixed_plan(
        self,
        *,
        num_gold: int,
        num_replay: int,
        num_lm: int,
        steps: int,
        batch_size: int,
        seed: int,
    ) -> tuple[list[list[tuple[str, int]]], dict[str, float | int]]:
        total_slots = steps * batch_size
        target_replay = int(round(total_slots * self.config.micro_sft_replay_ratio)) if num_replay > 0 else 0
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

        g_ptr = r_ptr = l_ptr = 0
        r_acc = l_acc = 0.0
        r_quota = float(target_replay) / float(steps)
        l_quota = float(target_lm) / float(steps)
        batches: list[list[tuple[str, int]]] = []
        slots_flat: list[tuple[str, int]] = []

        for s in range(steps):
            rem = steps - s
            r_acc += r_quota
            l_acc += l_quota
            n_r = min(target_replay - r_ptr, int(r_acc + 1e-9))
            n_l = min(target_lm - l_ptr, int(l_acc + 1e-9))
            if rem == 1:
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

        n_gold = sum(1 for k, _ in slots_flat if k == "gold")
        n_rep = sum(1 for k, _ in slots_flat if k == "replay")
        n_lm = sum(1 for k, _ in slots_flat if k == "lm")
        stats = {
            "total_slots": total_slots,
            "gold_slots": n_gold,
            "replay_slots": n_rep,
            "lm_anchor_slots": n_lm,
            "realized_gold_ratio": float(n_gold) / float(total_slots),
            "realized_replay_ratio": float(n_rep) / float(total_slots),
            "realized_lm_ratio": float(n_lm) / float(total_slots),
        }
        return batches, stats

    def run(
        self,
        runtime: QwenRuntime,
        params: Sequence[torch.nn.Parameter],
        *,
        train_tasks: Sequence[ApexTask],
        stage3_replay: Sequence[HighScoreTrajectory],
        lm_anchors: Sequence[ApexTask],
        eval_val_nll: Callable[[], float],
        eval_guard_lm_nll: Callable[[], float],
        steps: int,
        seed: int = 0,
    ) -> dict[str, object]:
        micro_lr = float(self.config.standard_sft_lr) * self.config.micro_sft_lr_ratio
        encoded_gold = [(runtime.encode_prompt(t.prompt), runtime.encode_completion(t.answer)) for t in train_tasks]
        encoded_replay = [
            (list(tr.prompt_ids), list(tr.completion_ids))
            for tr in stage3_replay
            if len(tr.completion_ids) > 0
        ]
        encoded_lm = [encode_lm_anchor_pair(runtime, lm) for lm in lm_anchors] if lm_anchors else []

        plan, mix_stats = self._build_mixed_plan(
            num_gold=len(encoded_gold),
            num_replay=len(encoded_replay),
            num_lm=len(encoded_lm),
            steps=steps,
            batch_size=self.config.sft_batch_size,
            seed=seed,
        )

        param_list = list(params)
        optimizer = torch.optim.AdamW(
            param_list,
            lr=micro_lr,
            weight_decay=self.config.weight_decay,
            foreach=False,
        )
        window_steps = max(1, min(self.config.micro_sft_window_steps, steps))
        warmup_steps = max(1, min(steps - 1, steps // 4)) if steps > 1 else 0

        scheduler = CosineWarmupOnlineBOScheduler(
            optimizer,
            total_steps=steps,
            warmup_steps=warmup_steps,
            window_steps=window_steps,
            min_lr_ratio=0.10,
            base_clip_norm=0.75,
            base_weight_decay=self.config.weight_decay,
            spike_rollback_ratio=1.05,
            spike_rollback_abs=0.05,
            degradation_patience=2,
            degradation_margin=self.config.micro_sft_val_tol,
            stop_patience=2,
            enable_rollback=True,
            restore_best_on_stop=True,
            tracked_params=param_list,
            seed=seed,
        )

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
            seqs = []
            for kind, idx in plan[step]:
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

                lm_breach = (not math.isfinite(cur_lm_nll)) or (delta_lm > self.config.micro_sft_lm_redline)
                val_breach = (not math.isfinite(cur_val_nll)) or (
                    cur_val_nll > best_val_nll + self.config.micro_sft_val_tol
                )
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

        # Bit-exact restore to best apex snapshot
        final_restore_drift = restore_parameters(param_list, best_snapshot)
        max_rollback_drift = max(max_rollback_drift, final_restore_drift, float(scheduler.rollback_max_weight_drift))
        _sync(runtime.device)

        return {
            "steps_executed": steps_executed,
            "steps_budget": steps,
            "micro_lr": micro_lr,
            "standard_sft_lr": float(self.config.standard_sft_lr),
            "lr_ratio": self.config.micro_sft_lr_ratio,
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
            "guard_history": guard_history,
        }


def _make_rl_backbone(config: LongApexConfig) -> StandardRLBackbone:
    return StandardRLBackbone(
        algo=config.rl_algo,
        draws=config.rl_draws,
        prompts_per_rollout=config.rl_prompts_per_rollout,
        updates_per_rollout=config.rl_updates_per_rollout,
        clip_eps=config.rl_clip_eps,
        kl_beta=config.rl_kl_beta,
        max_new_tokens=config.max_new_tokens,
    )


def _run_arm5_long(
    runtime: QwenRuntime,
    dataset: MixedDatasetBundle,
    config: LongApexConfig,
    *,
    seed: int,
    frozen_lm_nll: float,
) -> dict[str, object]:
    started = perf_counter()
    counter = ForwardCallCounter(runtime.model)
    miner = SingleModelTrajectoryMiner(
        draws=config.warmup_draws,
        max_prompts=config.warmup_prompts,
        max_new_tokens=config.max_new_tokens,
        kl_beta=config.rl_kl_beta,
    )
    rl_backbone = _make_rl_backbone(config)
    polisher = LongHorizonMicroSFTPolisher(config)

    try:
        with active_lora_adapter(
            runtime,
            seed=_adapter_seed(seed),
            rank=config.lora_rank,
            alpha=config.lora_alpha,
        ) as params:
            # Stage 1 audit
            _, stage1_stats = MixedDatasetBuilder.build_mixed_stream(
                dataset.train_tasks,
                dataset.lm_anchor_train,
                total_steps=config.total_budget,
                batch_size=config.sft_batch_size,
                anchor_ratio=config.anchor_ratio,
                seed=seed,
            )

            # Stage 2: Trajectory mining + warmup (24 steps = 15%)
            s2_t0 = perf_counter()
            pool = miner.mine_trajectories(runtime, dataset.train_tasks, seed=seed)
            s2_audit = miner.run_warmup(
                runtime,
                params,
                pool,
                dataset.lm_anchor_train,
                steps=config.stage2_steps,
                lr=config.warmup_lr,
                anchor_ratio=config.anchor_ratio,
                weight_decay=config.weight_decay,
                clip_norm=config.clip_norm,
                seed=seed,
            )
            s2_wall = perf_counter() - s2_t0
            post_stage2 = evaluate_three_axis_fast(
                runtime,
                dataset,
                eval_seed=seed + 100,
                max_new_tokens=config.max_new_tokens,
                pass_k=config.eval_pass_k,
                frozen_lm_nll=frozen_lm_nll,
            )

            # Stage 3: Clean Standard CISPO (104 steps = 65%)
            s3_t0 = perf_counter()
            s3_raw = rl_backbone.run(
                runtime,
                params,
                dataset.train_tasks,
                steps=config.stage3_steps,
                lr=config.rl_lr,
                weight_decay=config.weight_decay,
                clip_norm=config.clip_norm,
                seed=seed,
            )
            s3_wall = perf_counter() - s3_t0
            stage3_replay = s3_raw["high_score_trajectories"]
            s3_audit = {k: v for k, v in s3_raw.items() if k != "high_score_trajectories"}
            post_stage3 = evaluate_three_axis_fast(
                runtime,
                dataset,
                eval_seed=seed + 100,
                max_new_tokens=config.max_new_tokens,
                pass_k=config.eval_pass_k,
                frozen_lm_nll=frozen_lm_nll,
            )

            # Stage 4: Guarded Micro-Dose SFT Apex (32 steps = 20%, lr=0.35x, 25% replay + 20% LM + #29 BO guard)
            s4_t0 = perf_counter()
            s4_audit = polisher.run(
                runtime,
                params,
                train_tasks=dataset.train_tasks,
                stage3_replay=stage3_replay,
                lm_anchors=dataset.lm_anchor_train,
                eval_val_nll=lambda: evaluate_task_nll_and_gold_prob(runtime, dataset.val_tasks, batch_size=16)[0],
                eval_guard_lm_nll=lambda: evaluate_lm_nll(runtime, dataset.lm_anchor_train),
                steps=config.stage4_steps,
                seed=seed,
            )
            s4_wall = perf_counter() - s4_t0
            post_stage4 = evaluate_three_axis_fast(
                runtime,
                dataset,
                eval_seed=seed + 100,
                max_new_tokens=config.max_new_tokens,
                pass_k=config.eval_pass_k,
                frozen_lm_nll=frozen_lm_nll,
            )
    finally:
        total_fwds = counter.total_forward_calls
        grad_fwds = counter.grad_forward_calls
        counter.close()

    total_steps = int(s2_audit["steps_executed"]) + int(s3_audit["steps_executed"]) + int(s4_audit["steps_executed"])
    return {
        "seed": int(seed),
        "steps_executed": total_steps,
        "wall_seconds": float(perf_counter() - started),
        "grad_forward_calls": int(grad_fwds),
        "total_forward_calls": int(total_fwds),
        "max_rollback_weight_drift": float(s4_audit["max_rollback_weight_drift"]),
        "metrics": post_stage4,
        "stage_trajectory": {
            "post_stage2": post_stage2,
            "post_stage3": post_stage3,
            "post_stage4": post_stage4,
        },
        "stage3_over_stage2_delta": compute_stage_delta(post_stage3, post_stage2),
        "stage4_apex_delta": compute_stage_delta(post_stage4, post_stage3),
        "stage_audits": {
            "stage1_mix": stage1_stats,
            "stage2_warmup": {
                "steps_executed": s2_audit["steps_executed"],
                "wall_seconds": s2_wall,
                "mined_total": pool.total_sampled,
                "mined_correct": len(pool.positives),
            },
            "stage3_rl": {
                "steps_executed": s3_audit["steps_executed"],
                "wall_seconds": s3_wall,
                "algo": s3_audit["algo"],
                "rollout_rounds": s3_audit["rollout_rounds"],
                "mean_rollout_reward": s3_audit["mean_rollout_reward"],
                "replay_bank_size": len(stage3_replay),
            },
            "stage4_micro_sft": {
                "steps_executed": s4_audit["steps_executed"],
                "steps_budget": s4_audit["steps_budget"],
                "wall_seconds": s4_wall,
                "lr_ratio": s4_audit["lr_ratio"],
                "mix_stats": s4_audit["mix_stats"],
                "best_step": s4_audit["best_step"],
                "val_nll_improvement": s4_audit["val_nll_improvement"],
                "guard_rollbacks": s4_audit["guard_rollbacks"],
                "lm_redline_breaches": s4_audit["lm_redline_breaches"],
                "val_degradation_breaches": s4_audit["val_degradation_breaches"],
                "stopped_early": s4_audit["stopped_early"],
                "stop_reason": s4_audit["stop_reason"],
                "bo_overhead_ms_total": s4_audit["bo_overhead_ms_total"],
                "max_rollback_weight_drift": s4_audit["max_rollback_weight_drift"],
            },
        },
    }


def _aggregate_arm(seed_runs: list[dict[str, object]]) -> dict[str, object]:
    metric_keys = tuple(METRIC_HIGHER_IS_BETTER_B.keys())
    summary_metrics = {
        k: _mean_std([float(r["metrics"][k]) for r in seed_runs])
        for k in metric_keys
    }
    cost_summary = {
        "steps_executed": _mean_std([float(r["steps_executed"]) for r in seed_runs]),
        "wall_seconds": _mean_std([float(r["wall_seconds"]) for r in seed_runs]),
        "grad_forward_calls": _mean_std([float(r["grad_forward_calls"]) for r in seed_runs]),
        "total_forward_calls": _mean_std([float(r["total_forward_calls"]) for r in seed_runs]),
        "max_rollback_weight_drift": float(max(float(r["max_rollback_weight_drift"]) for r in seed_runs)),
    }
    out: dict[str, object] = {"metrics": summary_metrics, "cost": cost_summary}
    if seed_runs and "stage_trajectory" in seed_runs[0]:
        out["stage_trajectory_summary"] = {
            st: {k: _mean_std([float(r["stage_trajectory"][st][k]) for r in seed_runs]) for k in metric_keys}
            for st in ("post_stage2", "post_stage3", "post_stage4")
        }
        out["stage3_over_stage2_delta_summary"] = {
            k: _mean_std([float(r["stage3_over_stage2_delta"][k]) for r in seed_runs]) for k in metric_keys
        }
        out["stage4_apex_delta_summary"] = {
            k: _mean_std([float(r["stage4_apex_delta"][k]) for r in seed_runs]) for k in metric_keys
        }
    return out


def _compare_metric(ours: Sequence[float], base: Sequence[float], *, higher_is_better: bool, tie_tol: float = 1e-6) -> dict[str, object]:
    wins = ties = losses = 0
    deltas = []
    for o, b in zip(ours, base, strict=True):
        diff = float(o) - float(b)
        deltas.append(diff)
        if abs(diff) <= tie_tol:
            ties += 1
        elif (diff > 0.0 and higher_is_better) or (diff < 0.0 and not higher_is_better):
            wins += 1
        else:
            losses += 1
    mean_d = float(mean(deltas))
    verdict = "tie" if abs(mean_d) <= tie_tol else (
        "win" if ((mean_d > 0.0 and higher_is_better) or (mean_d < 0.0 and not higher_is_better)) else "loss"
    )
    return {
        "verdict": verdict,
        "higher_is_better": higher_is_better,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_delta": mean_d,
        "per_seed_deltas": deltas,
    }


def run_track_b(
    runtime: QwenRuntime,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    quick: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Run Track B: Long-horizon B=160 6-arm 3-axis Staged Apex benchmark on real Qwen/Qwen3.5-0.8B."""
    def _emit(msg: str) -> None:
        if log is not None:
            log(f"[Track B] {msg}")

    t_start = perf_counter()
    config = LongApexConfig.for_mode(quick=quick)
    dataset = build_track_b_dataset(anchor_ratio=config.anchor_ratio, quick=quick)
    _emit(f"Dataset counts={dataset.overlap_audit['counts']}, B={config.total_budget} ({config.stage2_steps}/{config.stage3_steps}/{config.stage4_steps})")

    per_arm_seed_runs: dict[str, list[dict[str, object]]] = {arm: [] for arm in ARM_NAMES_B}
    frozen_lm_nll: float | None = None
    max_global_drift = 0.0

    # Evaluate Arm 0 frozen across seeds
    for seed in seeds:
        started = perf_counter()
        counter = ForwardCallCounter(runtime.model)
        try:
            runtime.assert_pristine()
            metrics = evaluate_three_axis_fast(
                runtime,
                dataset,
                eval_seed=int(seed) + 100,
                max_new_tokens=config.max_new_tokens,
                pass_k=config.eval_pass_k,
                frozen_lm_nll=frozen_lm_nll,
            )
            if frozen_lm_nll is None:
                frozen_lm_nll = float(metrics["lm_test_nll"])
                metrics["delta_lm_nll"] = 0.0
        finally:
            tf = counter.total_forward_calls
            gf = counter.grad_forward_calls
            counter.close()
        per_arm_seed_runs["arm0_frozen"].append(
            {
                "seed": int(seed),
                "steps_executed": 0,
                "wall_seconds": float(perf_counter() - started),
                "grad_forward_calls": int(gf),
                "total_forward_calls": int(tf),
                "max_rollback_weight_drift": 0.0,
                "metrics": metrics,
            }
        )
    assert frozen_lm_nll is not None
    _emit(
        f"Arm 0 frozen: ID_p1={per_arm_seed_runs['arm0_frozen'][0]['metrics']['id_pass_at_1']:.4f}, "
        f"OOD_p1={per_arm_seed_runs['arm0_frozen'][0]['metrics']['ood_c_pass_at_1']:.4f}, LM_NLL={frozen_lm_nll:.4f}"
    )

    for seed in seeds:
        s = int(seed)
        # Arm 1: Pure SFT (160 steps)
        started = perf_counter()
        counter = ForwardCallCounter(runtime.model)
        try:
            with active_lora_adapter(runtime, seed=_adapter_seed(s), rank=config.lora_rank, alpha=config.lora_alpha) as params:
                sft_audit = run_standard_sft(
                    runtime,
                    params,
                    dataset.train_tasks,
                    steps=config.total_budget,
                    lr=config.standard_sft_lr,
                    batch_size=config.sft_batch_size,
                    weight_decay=config.weight_decay,
                    clip_norm=config.clip_norm,
                    cosine_decay=True,
                    seed=s,
                )
                m1 = evaluate_three_axis_fast(
                    runtime, dataset, eval_seed=s + 100, max_new_tokens=config.max_new_tokens,
                    pass_k=config.eval_pass_k, frozen_lm_nll=frozen_lm_nll,
                )
        finally:
            tf, gf = counter.total_forward_calls, counter.grad_forward_calls
            counter.close()
        r1 = {
            "seed": s, "steps_executed": int(sft_audit["steps_executed"]),
            "wall_seconds": float(perf_counter() - started), "grad_forward_calls": int(gf),
            "total_forward_calls": int(tf), "max_rollback_weight_drift": 0.0, "metrics": m1,
        }
        per_arm_seed_runs["arm1_pure_sft"].append(r1)
        _emit(f"  [seed={s}] arm1_pure_sft: ID_p1={m1['id_pass_at_1']:.4f}, OOD_p1={m1['ood_c_pass_at_1']:.4f}, dLM={m1['delta_lm_nll']:+.4f}, wall={r1['wall_seconds']:.1f}s")

        # Arm 2: Pure Standard RL (160 CISPO steps)
        started = perf_counter()
        counter = ForwardCallCounter(runtime.model)
        rl_bb = _make_rl_backbone(config)
        try:
            with active_lora_adapter(runtime, seed=_adapter_seed(s), rank=config.lora_rank, alpha=config.lora_alpha) as params:
                rl_audit = rl_bb.run(
                    runtime, params, dataset.train_tasks, steps=config.total_budget,
                    lr=config.rl_lr, weight_decay=config.weight_decay, clip_norm=config.clip_norm, seed=s,
                )
                m2 = evaluate_three_axis_fast(
                    runtime, dataset, eval_seed=s + 100, max_new_tokens=config.max_new_tokens,
                    pass_k=config.eval_pass_k, frozen_lm_nll=frozen_lm_nll,
                )
        finally:
            tf, gf = counter.total_forward_calls, counter.grad_forward_calls
            counter.close()
        r2 = {
            "seed": s, "steps_executed": int(rl_audit["steps_executed"]),
            "wall_seconds": float(perf_counter() - started), "grad_forward_calls": int(gf),
            "total_forward_calls": int(tf), "max_rollback_weight_drift": 0.0, "metrics": m2,
        }
        per_arm_seed_runs["arm2_pure_standard_rl"].append(r2)
        _emit(f"  [seed={s}] arm2_pure_standard_rl: ID_p1={m2['id_pass_at_1']:.4f}, OOD_p1={m2['ood_c_pass_at_1']:.4f}, dLM={m2['delta_lm_nll']:+.4f}, wall={r2['wall_seconds']:.1f}s")

        # Arm 3: Classic SFT -> RL (80 SFT + 80 CISPO)
        half_sft = config.total_budget // 2
        half_rl = config.total_budget - half_sft
        started = perf_counter()
        counter = ForwardCallCounter(runtime.model)
        rl_bb = _make_rl_backbone(config)
        try:
            with active_lora_adapter(runtime, seed=_adapter_seed(s), rank=config.lora_rank, alpha=config.lora_alpha) as params:
                a3_sft = run_standard_sft(
                    runtime, params, dataset.train_tasks, steps=half_sft,
                    lr=config.standard_sft_lr, batch_size=config.sft_batch_size,
                    weight_decay=config.weight_decay, clip_norm=config.clip_norm, cosine_decay=True, seed=s,
                )
                a3_rl = rl_bb.run(
                    runtime, params, dataset.train_tasks, steps=half_rl,
                    lr=config.rl_lr, weight_decay=config.weight_decay, clip_norm=config.clip_norm, seed=s,
                )
                m3 = evaluate_three_axis_fast(
                    runtime, dataset, eval_seed=s + 100, max_new_tokens=config.max_new_tokens,
                    pass_k=config.eval_pass_k, frozen_lm_nll=frozen_lm_nll,
                )
        finally:
            tf, gf = counter.total_forward_calls, counter.grad_forward_calls
            counter.close()
        r3 = {
            "seed": s, "steps_executed": int(a3_sft["steps_executed"]) + int(a3_rl["steps_executed"]),
            "wall_seconds": float(perf_counter() - started), "grad_forward_calls": int(gf),
            "total_forward_calls": int(tf), "max_rollback_weight_drift": 0.0, "metrics": m3,
        }
        per_arm_seed_runs["arm3_classic_sft_then_rl"].append(r3)
        _emit(f"  [seed={s}] arm3_classic_sft_then_rl: ID_p1={m3['id_pass_at_1']:.4f}, OOD_p1={m3['ood_c_pass_at_1']:.4f}, dLM={m3['delta_lm_nll']:+.4f}, wall={r3['wall_seconds']:.1f}s")

        # Arm 4: RL -> Heavy Unguarded SFT (80 CISPO + 80 unguarded SFT)
        started = perf_counter()
        counter = ForwardCallCounter(runtime.model)
        rl_bb = _make_rl_backbone(config)
        try:
            with active_lora_adapter(runtime, seed=_adapter_seed(s), rank=config.lora_rank, alpha=config.lora_alpha) as params:
                a4_rl = rl_bb.run(
                    runtime, params, dataset.train_tasks, steps=half_rl,
                    lr=config.rl_lr, weight_decay=config.weight_decay, clip_norm=config.clip_norm, seed=s,
                )
                a4_sft = run_standard_sft(
                    runtime, params, dataset.train_tasks, steps=half_sft,
                    lr=config.standard_sft_lr, batch_size=config.sft_batch_size,
                    weight_decay=0.0, clip_norm=config.clip_norm, cosine_decay=False, seed=s + 500,
                )
                m4 = evaluate_three_axis_fast(
                    runtime, dataset, eval_seed=s + 100, max_new_tokens=config.max_new_tokens,
                    pass_k=config.eval_pass_k, frozen_lm_nll=frozen_lm_nll,
                )
        finally:
            tf, gf = counter.total_forward_calls, counter.grad_forward_calls
            counter.close()
        r4 = {
            "seed": s, "steps_executed": int(a4_rl["steps_executed"]) + int(a4_sft["steps_executed"]),
            "wall_seconds": float(perf_counter() - started), "grad_forward_calls": int(gf),
            "total_forward_calls": int(tf), "max_rollback_weight_drift": 0.0, "metrics": m4,
        }
        per_arm_seed_runs["arm4_rl_then_heavy_unguarded_sft"].append(r4)
        _emit(f"  [seed={s}] arm4_rl_then_heavy_unguarded_sft: ID_p1={m4['id_pass_at_1']:.4f}, OOD_p1={m4['ood_c_pass_at_1']:.4f}, dLM={m4['delta_lm_nll']:+.4f}, wall={r4['wall_seconds']:.1f}s")

        # Arm 5: Staged Apex Ours (24 warmup -> 104 CISPO -> 32 guarded micro-SFT)
        r5 = _run_arm5_long(runtime, dataset, config, seed=s, frozen_lm_nll=frozen_lm_nll)
        max_global_drift = max(max_global_drift, float(r5["max_rollback_weight_drift"]))
        per_arm_seed_runs["arm5_staged_apex_ours"].append(r5)
        m5 = r5["metrics"]
        d4 = r5["stage4_apex_delta"]
        _emit(
            f"  [seed={s}] arm5_staged_apex_ours: ID_p1={m5['id_pass_at_1']:.4f} (s4_delta={d4['id_pass_at_1']:+.4f}), "
            f"OOD_p1={m5['ood_c_pass_at_1']:.4f}, dLM={m5['delta_lm_nll']:+.4f}, drift={r5['max_rollback_weight_drift']}, wall={r5['wall_seconds']:.1f}s"
        )

    arm_summaries = {arm: _aggregate_arm(per_arm_seed_runs[arm]) for arm in ARM_NAMES_B}

    # Litmus comparisons: arm5 vs each baseline across all 3 axes
    pairwise: dict[str, object] = {}
    ours_runs = per_arm_seed_runs["arm5_staged_apex_ours"]
    for base in COMPARED_BASELINES_B:
        base_runs = per_arm_seed_runs[base]
        pairwise[f"arm5_vs_{base}"] = {
            "axis1_id": {
                k: _compare_metric(
                    [float(r["metrics"][k]) for r in ours_runs],
                    [float(r["metrics"][k]) for r in base_runs],
                    higher_is_better=METRIC_HIGHER_IS_BETTER_B[k],
                )
                for k in ("id_pass_at_1", "id_pass_at_4", "id_gold_prob", "id_test_nll")
            },
            "axis2_ood_and_lm": {
                k: _compare_metric(
                    [float(r["metrics"][k]) for r in ours_runs],
                    [float(r["metrics"][k]) for r in base_runs],
                    higher_is_better=METRIC_HIGHER_IS_BETTER_B[k],
                )
                for k in ("ood_c_pass_at_1", "ood_c_gold_prob", "ood_c_nll", "lm_test_nll", "delta_lm_nll")
            },
        }

    total_wall = perf_counter() - t_start
    _emit(f"Track B finished in {total_wall:.1f}s, max_rollback_weight_drift={max_global_drift}")

    return {
        "schema_version": "overnight_scaleup_track_b_v1",
        "track": "track_b_staged_apex_long",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "quick" if quick else "formal",
        "seeds": [int(s) for s in seeds],
        "device": str(runtime.device),
        "dtype": str(runtime.dtype),
        "model_identity": dict(runtime.identity),
        "config": asdict(config),
        "budget_allocation": {
            "total_budget": config.total_budget,
            "stage2_steps": config.stage2_steps,
            "stage3_steps": config.stage3_steps,
            "stage4_steps": config.stage4_steps,
        },
        "dataset_audit": {
            "overlap_audit": dataset.overlap_audit,
            "split_manifest": dataset.split_manifest,
        },
        "arm_names": list(ARM_NAMES_B),
        "arm_summaries": arm_summaries,
        "per_arm_seed_runs": per_arm_seed_runs,
        "litmus_verdicts": {"pairwise_vs_arm5": pairwise},
        "max_rollback_weight_drift": float(max_global_drift),
        "total_wall_seconds": float(total_wall),
    }
