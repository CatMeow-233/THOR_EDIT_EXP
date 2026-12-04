"""End-to-end StagedApexPipeline: Stage 1 Mix -> Stage 2 Trajectory Warmup -> Stage 3 Standard RL -> Stage 4 Micro-SFT Apex."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
from time import perf_counter
from typing import Sequence

import torch
from torch.nn import functional as F

from .data_mix import ApexTask, MixedDatasetBuilder, MixedDatasetBundle, verify_apex_answer
from .micro_sft_apex import MicroSFTApexPolisher, MicroSFTConfig, restore_parameters, snapshot_parameters
from .standard_rl import StandardRLBackbone
from .trajectory_warmup import SingleModelTrajectoryMiner


@dataclass(frozen=True)
class BudgetAllocation:
    """Strict step-budget conservation across the three training stages."""

    total_budget: int
    stage2_steps: int
    stage3_steps: int
    stage4_steps: int

    def __post_init__(self) -> None:
        if self.total_budget < 5:
            raise ValueError(f"total_budget must be >= 5, got {self.total_budget}")
        if self.stage2_steps < 1 or self.stage3_steps < 1 or self.stage4_steps < 1:
            raise ValueError("All stage step budgets must be >= 1")
        if self.stage2_steps + self.stage3_steps + self.stage4_steps != self.total_budget:
            raise ValueError(
                f"Budget conservation violated: {self.stage2_steps} + {self.stage3_steps} + {self.stage4_steps} != {self.total_budget}"
            )


def allocate_stage_budgets(
    total_budget: int,
    *,
    stage2_ratio: float = 0.20,
    stage4_ratio: float = 0.15,
) -> BudgetAllocation:
    """Allocate total_budget into Stage 2 (~20%), Stage 3 (~65%), and Stage 4 (~15%) with exact sum."""
    if total_budget < 5:
        raise ValueError("total_budget must be >= 5")
    s2 = max(1, int(round(total_budget * stage2_ratio)))
    s4 = max(1, int(round(total_budget * stage4_ratio)))
    s3 = total_budget - s2 - s4
    if s3 < 1:
        raise ValueError(f"Insufficient total_budget={total_budget} for ratios ({stage2_ratio}, {stage4_ratio})")
    return BudgetAllocation(
        total_budget=total_budget,
        stage2_steps=s2,
        stage3_steps=s3,
        stage4_steps=s4,
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Hyperparameters for StagedApexPipeline and matched-budget benchmark baselines."""

    total_budget: int = 40
    lora_rank: int = 4
    lora_alpha: float = 8.0
    anchor_ratio: float = 0.20
    standard_sft_lr: float = 1.0e-3
    sft_batch_size: int = 4
    warmup_lr: float = 4.0e-4
    warmup_draws: int = 4
    warmup_prompts: int = 12
    rl_algo: str = "cispo"
    rl_lr: float = 4.0e-4
    rl_draws: int = 4
    rl_prompts_per_rollout: int = 4
    rl_updates_per_rollout: int = 2
    rl_clip_eps: float = 0.25
    rl_kl_beta: float = 0.05
    micro_sft_lr_ratio: float = 0.20
    micro_sft_replay_ratio: float = 0.25
    micro_sft_val_tol: float = 0.015
    micro_sft_lm_redline: float = 0.08
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    max_new_tokens: int = 10
    eval_pass_k: int = 4


class ForwardCallCounter:
    """Exact model forward counter via removable forward pre-hook."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.total_forward_calls = 0
        self.grad_forward_calls = 0
        self._handle = model.register_forward_pre_hook(self._on_forward)

    def _on_forward(self, _module, _args) -> None:
        self.total_forward_calls += 1
        if torch.is_grad_enabled():
            self.grad_forward_calls += 1

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_lm_nll(runtime, lm_tasks: Sequence[ApexTask], *, max_tokens: int = 128) -> float:
    """Exact token-averaged causal LM cross-entropy NLL on prose anchor excerpts."""
    total_nll = 0.0
    total_tokens = 0
    for task in lm_tasks:
        ids = list(runtime.encode_text(task.prompt))[:max_tokens]
        if len(ids) < 2:
            continue
        logits = runtime.forward(ids[:-1]).logits[0].float()
        targets = torch.tensor(ids[1:], dtype=torch.long, device=runtime.device)
        loss = F.cross_entropy(logits, targets, reduction="sum")
        total_nll += float(loss.item())
        total_tokens += len(ids) - 1
    _synchronize(runtime.device)
    if total_tokens == 0:
        return 0.0
    return total_nll / float(total_tokens)


@torch.no_grad()
def evaluate_task_nll_and_gold_prob(
    runtime,
    tasks: Sequence[ApexTask],
    *,
    batch_size: int = 8,
) -> tuple[float, float]:
    """Compute token-averaged NLL and mean exact-sequence gold completion probability."""
    encoded = [(runtime.encode_prompt(t.prompt), runtime.encode_completion(t.answer)) for t in tasks]
    lps: list[torch.Tensor] = []
    for i in range(0, len(encoded), batch_size):
        lps.extend(runtime.teacher_forcing_batch(encoded[i : i + batch_size]))
    _synchronize(runtime.device)
    nll = float(-torch.cat(lps).mean().item())
    gold_probs = [math.exp(max(-40.0, float(lp.sum().item()))) for lp in lps]
    mean_gold_prob = sum(gold_probs) / max(len(gold_probs), 1)
    return nll, float(mean_gold_prob)


@torch.no_grad()
def evaluate_pass_at_1(
    runtime,
    tasks: Sequence[ApexTask],
    *,
    max_new_tokens: int = 10,
    chunk_size: int = 12,
) -> tuple[float, int]:
    """Exact greedy Pass@1 over tasks."""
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
        _synchronize(runtime.device)
        for task, g in zip(chunk, gens, strict=True):
            if verify_apex_answer(task, g.text)["correct"]:
                correct += 1
    return float(correct) / max(len(tasks), 1), correct


@torch.no_grad()
def evaluate_pass_at_k(
    runtime,
    tasks: Sequence[ApexTask],
    *,
    k: int = 4,
    max_new_tokens: int = 10,
    temperature: float = 0.70,
    top_p: float = 0.95,
    seed: int = 0,
    chunk_size: int = 6,
) -> tuple[float, int]:
    """Exact sampled Pass@K (at least 1 verified correct completion out of K draws)."""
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
        _synchronize(runtime.device)
        by_prompt: dict[int, bool] = {i: False for i in range(len(chunk))}
        for g in gens:
            if not by_prompt[g.prompt_index]:
                if verify_apex_answer(chunk[g.prompt_index], g.text)["correct"]:
                    by_prompt[g.prompt_index] = True
        solved += sum(1 for ok in by_prompt.values() if ok)
    return float(solved) / max(len(tasks), 1), solved


@torch.no_grad()
def evaluate_three_axis(
    runtime,
    dataset: MixedDatasetBundle,
    *,
    eval_seed: int = 0,
    max_new_tokens: int = 10,
    pass_k: int = 4,
    frozen_lm_nll: float | None = None,
) -> dict[str, float | int]:
    """Evaluate Axis 1 (ID held-out) and Axis 2 (unseen OOD Domain C + LM anchor test)."""
    id_p1, id_p1_cnt = evaluate_pass_at_1(runtime, dataset.heldout_id_test, max_new_tokens=max_new_tokens)
    id_pk, id_pk_cnt = evaluate_pass_at_k(
        runtime,
        dataset.heldout_id_test,
        k=pass_k,
        max_new_tokens=max_new_tokens,
        seed=eval_seed,
    )
    id_nll, id_gold_prob = evaluate_task_nll_and_gold_prob(runtime, dataset.heldout_id_test)

    ood_p1, ood_p1_cnt = evaluate_pass_at_1(runtime, dataset.heldout_ood_test, max_new_tokens=max_new_tokens)
    ood_nll, ood_gold_prob = evaluate_task_nll_and_gold_prob(runtime, dataset.heldout_ood_test)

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


def run_standard_sft(
    runtime,
    params: Sequence[torch.nn.Parameter],
    train_tasks: Sequence[ApexTask],
    *,
    steps: int,
    lr: float,
    batch_size: int = 4,
    weight_decay: float = 0.01,
    clip_norm: float = 1.0,
    cosine_decay: bool = True,
    seed: int = 0,
) -> dict[str, object]:
    """Clean supervised fine-tuning loop used by Arm 1, Arm 3 (phase 1), and Arm 4 (unguarded phase 2)."""
    if steps < 1:
        raise ValueError("SFT steps must be >= 1")
    encoded = [(runtime.encode_prompt(t.prompt), runtime.encode_completion(t.answer)) for t in train_tasks]
    param_list = list(params)
    optimizer = torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay, foreach=False)
    gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 131)
    order: list[int] = []
    losses: list[float] = []

    for step in range(steps):
        if cosine_decay:
            progress = float(step) / float(max(1, steps - 1)) if steps > 1 else 0.0
            eff_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = float(eff_lr)
        while len(order) < batch_size:
            order.extend(torch.randperm(len(encoded), generator=gen).tolist())
        batch_idx = order[:batch_size]
        order = order[batch_size:]

        optimizer.zero_grad(set_to_none=True)
        logprobs = runtime.teacher_forcing_batch([encoded[i] for i in batch_idx])
        loss = -torch.cat(logprobs).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite SFT loss at step {step}")
        loss.backward()
        runtime.assert_frozen()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(param_list, clip_norm).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite SFT grad_norm at step {step}")
        optimizer.step()
        losses.append(float(loss.detach().item()))

    _synchronize(runtime.device)
    return {
        "steps_executed": len(losses),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "losses": losses,
    }


@contextmanager
def active_lora_adapter(runtime, *, seed: int, rank: int = 4, alpha: float = 8.0):
    """Context manager mounting a fresh LoRA adapter and restoring pristine frozen base on exit."""
    runtime.assert_pristine()
    params = runtime.start_adapter(seed=seed, rank=rank, alpha=alpha)
    try:
        yield params
    finally:
        runtime.restore_base()
        runtime.assert_pristine()


def compute_stage_delta(after: dict[str, float | int], before: dict[str, float | int]) -> dict[str, float]:
    """Compute exact numeric delta (after - before) for all evaluation metrics."""
    keys = (
        "id_pass_at_1",
        "id_pass_at_4",
        "id_gold_prob",
        "id_test_nll",
        "ood_c_pass_at_1",
        "ood_c_gold_prob",
        "ood_c_nll",
        "lm_test_nll",
        "delta_lm_nll",
    )
    return {k: float(after[k]) - float(before[k]) for k in keys if k in after and k in before}


class StagedApexPipeline:
    """Reusable 4-stage pipeline: Data Mix -> Single-Model Trajectory Warmup -> Standard RL -> Guarded Micro-SFT."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config if config is not None else PipelineConfig()
        self.budgets = allocate_stage_budgets(self.config.total_budget)
        self.miner = SingleModelTrajectoryMiner(
            draws=self.config.warmup_draws,
            max_prompts=self.config.warmup_prompts,
            max_new_tokens=self.config.max_new_tokens,
            kl_beta=self.config.rl_kl_beta,
        )
        self.rl_backbone = StandardRLBackbone(
            algo=self.config.rl_algo,
            draws=self.config.rl_draws,
            prompts_per_rollout=self.config.rl_prompts_per_rollout,
            updates_per_rollout=self.config.rl_updates_per_rollout,
            clip_eps=self.config.rl_clip_eps,
            kl_beta=self.config.rl_kl_beta,
            max_new_tokens=self.config.max_new_tokens,
        )
        self.polisher = MicroSFTApexPolisher(
            MicroSFTConfig(
                lr_ratio_to_standard=self.config.micro_sft_lr_ratio,
                max_budget_fraction=0.15 if self.config.total_budget >= 20 else 0.20,
                replay_ratio=self.config.micro_sft_replay_ratio,
                anchor_ratio=self.config.anchor_ratio,
                batch_size=self.config.sft_batch_size,
                weight_decay=self.config.weight_decay,
                val_nll_tolerance=self.config.micro_sft_val_tol,
                max_lm_nll_drift=self.config.micro_sft_lm_redline,
                window_steps=2 if self.budgets.stage4_steps >= 2 else 1,
            )
        )

    def run(
        self,
        runtime,
        dataset: MixedDatasetBundle,
        *,
        seed: int = 0,
        adapter_seed: int | None = None,
        frozen_lm_nll: float | None = None,
    ) -> dict[str, object]:
        """Execute all 4 stages end-to-end on a fresh LoRA adapter and return full stage-by-stage telemetry."""
        started = perf_counter()
        a_seed = (seed * 97 + 13) if adapter_seed is None else int(adapter_seed)
        counter = ForwardCallCounter(runtime.model)
        try:
            with active_lora_adapter(
                runtime,
                seed=a_seed,
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
            ) as params:
                # Stage 1 audit: verify mixed stream calibration (anchor_ratio).
                _, stage1_stream_stats = MixedDatasetBuilder.build_mixed_stream(
                    dataset.train_tasks,
                    dataset.lm_anchor_train,
                    total_steps=self.config.total_budget,
                    batch_size=self.config.sft_batch_size,
                    anchor_ratio=self.config.anchor_ratio,
                    seed=seed,
                )

                # Stage 2: Single-Model Trajectory Mining + Mild Warmup (~20% B).
                s2_t0 = perf_counter()
                pool = self.miner.mine_trajectories(runtime, dataset.train_tasks, seed=seed)
                stage2_audit = self.miner.run_warmup(
                    runtime,
                    params,
                    pool,
                    dataset.lm_anchor_train,
                    steps=self.budgets.stage2_steps,
                    lr=self.config.warmup_lr,
                    anchor_ratio=self.config.anchor_ratio,
                    weight_decay=self.config.weight_decay,
                    clip_norm=self.config.clip_norm,
                    seed=seed,
                )
                stage2_wall = perf_counter() - s2_t0
                post_stage2_snap = snapshot_parameters(params)
                post_stage2_metrics = evaluate_three_axis(
                    runtime,
                    dataset,
                    eval_seed=seed + 100,
                    max_new_tokens=self.config.max_new_tokens,
                    pass_k=self.config.eval_pass_k,
                    frozen_lm_nll=frozen_lm_nll,
                )

                # Stage 3: Clean Single Standard Online RL (~65% B).
                s3_t0 = perf_counter()
                stage3_raw = self.rl_backbone.run(
                    runtime,
                    params,
                    dataset.train_tasks,
                    steps=self.budgets.stage3_steps,
                    lr=self.config.rl_lr,
                    weight_decay=self.config.weight_decay,
                    clip_norm=self.config.clip_norm,
                    seed=seed,
                )
                stage3_wall = perf_counter() - s3_t0
                stage3_replay = stage3_raw["high_score_trajectories"]
                stage3_audit = {k: v for k, v in stage3_raw.items() if k != "high_score_trajectories"}
                post_stage3_snap = snapshot_parameters(params)
                post_stage3_metrics = evaluate_three_axis(
                    runtime,
                    dataset,
                    eval_seed=seed + 100,
                    max_new_tokens=self.config.max_new_tokens,
                    pass_k=self.config.eval_pass_k,
                    frozen_lm_nll=frozen_lm_nll,
                )

                # Stage 4: Guarded Micro-Dose SFT Apex Polisher (~15% B).
                s4_t0 = perf_counter()

                def _eval_val_nll() -> float:
                    val_nll, _ = evaluate_task_nll_and_gold_prob(runtime, dataset.val_tasks)
                    return val_nll

                def _eval_guard_lm_nll() -> float:
                    return evaluate_lm_nll(runtime, dataset.lm_anchor_train)

                stage4_audit = self.polisher.run(
                    runtime,
                    params,
                    train_tasks=dataset.train_tasks,
                    stage3_replay=stage3_replay,
                    lm_anchors=dataset.lm_anchor_train,
                    eval_val_nll=_eval_val_nll,
                    eval_guard_lm_nll=_eval_guard_lm_nll,
                    steps=self.budgets.stage4_steps,
                    total_budget=self.config.total_budget,
                    standard_sft_lr=self.config.standard_sft_lr,
                    seed=seed,
                )
                stage4_wall = perf_counter() - s4_t0
                post_stage4_metrics = evaluate_three_axis(
                    runtime,
                    dataset,
                    eval_seed=seed + 100,
                    max_new_tokens=self.config.max_new_tokens,
                    pass_k=self.config.eval_pass_k,
                    frozen_lm_nll=frozen_lm_nll,
                )

                # Verify bit-exact snapshot restore integrity on post_stage2 & post_stage3 snapshots (non-destructive).
                final_snap = snapshot_parameters(params)
                check_drift_2 = restore_parameters(params, post_stage2_snap)
                check_drift_3 = restore_parameters(params, post_stage3_snap)
                check_drift_4 = restore_parameters(params, final_snap)
                max_drift = max(
                    float(stage4_audit["max_rollback_weight_drift"]),
                    check_drift_2,
                    check_drift_3,
                    check_drift_4,
                )

        finally:
            total_fwds = counter.total_forward_calls
            grad_fwds = counter.grad_forward_calls
            counter.close()

        wall_seconds = perf_counter() - started
        steps_executed = (
            int(stage2_audit["steps_executed"])
            + int(stage3_audit["steps_executed"])
            + int(stage4_audit["steps_executed"])
        )
        stage4_apex_delta = compute_stage_delta(post_stage4_metrics, post_stage3_metrics)
        stage3_over_stage2_delta = compute_stage_delta(post_stage3_metrics, post_stage2_metrics)

        return {
            "seed": int(seed),
            "budget_allocation": asdict(self.budgets),
            "steps_executed": steps_executed,
            "wall_seconds": float(wall_seconds),
            "stage_wall_seconds": {
                "stage2": float(stage2_wall),
                "stage3": float(stage3_wall),
                "stage4": float(stage4_wall),
            },
            "grad_forward_calls": int(grad_fwds),
            "total_forward_calls": int(total_fwds),
            "max_rollback_weight_drift": float(max_drift),
            "metrics": post_stage4_metrics,
            "stage_trajectory": {
                "post_stage2": post_stage2_metrics,
                "post_stage3": post_stage3_metrics,
                "post_stage4": post_stage4_metrics,
            },
            "stage3_over_stage2_delta": stage3_over_stage2_delta,
            "stage4_apex_delta": stage4_apex_delta,
            "stage1_mix_audit": stage1_stream_stats,
            "stage2_audit": {k: v for k, v in stage2_audit.items() if k != "history"},
            "stage3_audit": {k: v for k, v in stage3_audit.items() if k != "history"},
            "stage4_audit": stage4_audit,
        }
