"""Track A: Long-horizon Cosine + Online BO scale-up (rank-8 LoRA, 240-300 steps, zero-val cosine control)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import math
from statistics import mean, stdev
from time import perf_counter
from typing import Callable, Sequence

import torch

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.cosine_bo_scheduler.gp_bo import GPBOConfig, HyperparamBounds
from research_rl.cosine_bo_scheduler.scheduler import (
    CosineWarmupOnlineBOScheduler,
    cosine_anneal_factor,
    cosine_warmup_factor,
)

from .datasets import ScaleupTask, build_track_a_dataset, verify_scaleup_answer

ARM_NAMES_A: tuple[str, ...] = (
    "arm0_frozen",
    "arm1a_cosine_full_no_val",
    "arm1b_cosine_full_matched_val",
    "arm2_cosine_patience_es",
    "arm3_cosine_plateau_adaptive",
    "arm4_cosine_online_bo_es",
)


@dataclass(frozen=True)
class LongScenarioSpec:
    """Long-horizon matched-budget real-Qwen LoRA scenario specification."""

    name: str
    description: str
    base_lr: float
    base_weight_decay: float
    base_clip_norm: float
    max_steps: int
    warmup_steps: int
    window_steps: int
    batch_size: int
    use_overfit_subset: bool = False
    min_lr_ratio: float = 0.05
    lora_rank: int = 8
    lora_alpha: float = 16.0


def build_long_scenarios(*, quick: bool = False) -> tuple[LongScenarioSpec, ...]:
    """Return the 3 long-horizon pressure scenarios (clean_long, misspecified_lr_long, overfit_long)."""
    if quick:
        return (
            LongScenarioSpec(
                name="clean_long",
                description="Clean long-horizon rank-8 LoRA fine-tuning (quick mode)",
                base_lr=1.0e-3,
                base_weight_decay=0.01,
                base_clip_norm=1.0,
                max_steps=16,
                warmup_steps=4,
                window_steps=4,
                batch_size=4,
                use_overfit_subset=False,
            ),
            LongScenarioSpec(
                name="misspecified_lr_long",
                description="4x high misspecified initial LR stress test (quick mode)",
                base_lr=4.0e-3,
                base_weight_decay=0.01,
                base_clip_norm=1.0,
                max_steps=16,
                warmup_steps=4,
                window_steps=4,
                batch_size=4,
                use_overfit_subset=False,
            ),
            LongScenarioSpec(
                name="overfit_long",
                description="Small-subset long-horizon overfitting stress test (quick mode)",
                base_lr=1.5e-3,
                base_weight_decay=0.01,
                base_clip_norm=1.0,
                max_steps=20,
                warmup_steps=4,
                window_steps=4,
                batch_size=4,
                use_overfit_subset=True,
            ),
        )
    return (
        LongScenarioSpec(
            name="clean_long",
            description="Standard well-specified rank-8 LoRA on 320 tasks (base_lr=1.0e-3, max_steps=240, window=24)",
            base_lr=1.0e-3,
            base_weight_decay=0.01,
            base_clip_norm=1.0,
            max_steps=240,
            warmup_steps=36,
            window_steps=24,
            batch_size=4,
            use_overfit_subset=False,
        ),
        LongScenarioSpec(
            name="misspecified_lr_long",
            description="Misspecified 4x high initial LR (base_lr=4.0e-3, max_steps=240, window=24) testing real-time BO recovery",
            base_lr=4.0e-3,
            base_weight_decay=0.01,
            base_clip_norm=1.0,
            max_steps=240,
            warmup_steps=36,
            window_steps=24,
            batch_size=4,
            use_overfit_subset=False,
        ),
        LongScenarioSpec(
            name="overfit_long",
            description="Small-sample high-repetition overfitting regime (48 train tasks, base_lr=1.5e-3, max_steps=300, window=24)",
            base_lr=1.5e-3,
            base_weight_decay=0.01,
            base_clip_norm=1.0,
            max_steps=300,
            warmup_steps=36,
            window_steps=24,
            batch_size=4,
            use_overfit_subset=True,
        ),
    )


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
        "min": float(min(xs)) if xs else 0.0,
        "max": float(max(xs)) if xs else 0.0,
    }


def _encode_cases(runtime: QwenRuntime, cases: Sequence[ScaleupTask]) -> list[tuple[list[int], list[int]]]:
    return [(runtime.encode_prompt(c.prompt), runtime.encode_completion(c.answer)) for c in cases]


@torch.no_grad()
def _eval_nll(
    runtime: QwenRuntime,
    encoded: Sequence[tuple[list[int], list[int]]],
    *,
    batch_size: int = 32,
) -> float:
    logprobs: list[torch.Tensor] = []
    for i in range(0, len(encoded), batch_size):
        logprobs.extend(runtime.teacher_forcing_batch(encoded[i : i + batch_size]))
    val = float(-torch.cat(logprobs).mean().item())
    _sync(runtime.device)
    return val


@torch.no_grad()
def _eval_pass_at_1(
    runtime: QwenRuntime,
    cases: Sequence[ScaleupTask],
    *,
    max_new_tokens: int = 10,
    chunk_size: int = 16,
) -> tuple[float, int, float]:
    correct = 0
    format_ok = 0
    for start in range(0, len(cases), chunk_size):
        chunk = cases[start : start + chunk_size]
        gens = runtime.generate(
            [c.prompt for c in chunk],
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_cache=True,
        )
        _sync(runtime.device)
        for c, g in zip(chunk, gens, strict=True):
            res = verify_scaleup_answer(c, g.text)
            if res["correct"]:
                correct += 1
            if res["format_ok"]:
                format_ok += 1
    total = max(len(cases), 1)
    return float(correct) / float(total), correct, float(format_ok) / float(total)


def _snapshot_params(params: Sequence[torch.nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().to(device="cpu", copy=True) for p in params]


@torch.no_grad()
def _restore_params(params: Sequence[torch.nn.Parameter], snap: Sequence[torch.Tensor]) -> float:
    max_drift = 0.0
    for p, s in zip(params, snap, strict=True):
        p.copy_(s.to(device=p.device, dtype=p.dtype))
        drift = float((p.detach().cpu() - s).abs().max().item())
        if drift > max_drift:
            max_drift = drift
    return max_drift


def _make_batch_plan(num_examples: int, total_steps: int, batch_size: int, seed: int) -> list[list[int]]:
    gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 131)
    order: list[int] = []
    plan: list[list[int]] = []
    for _ in range(total_steps):
        while len(order) < batch_size:
            order.extend(torch.randperm(num_examples, generator=gen).tolist())
        plan.append(order[:batch_size])
        order = order[batch_size:]
    return plan


def _seed_digest(scenario_name: str, seed: int) -> int:
    h = hashlib.sha256(f"track_a:{scenario_name}:{seed}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


@contextmanager
def _active_lora(runtime: QwenRuntime, *, seed: int, rank: int, alpha: float):
    runtime.assert_pristine()
    params = runtime.start_adapter(seed=seed, rank=rank, alpha=alpha)
    try:
        yield params
    finally:
        runtime.finish_adapter(fold=False)
        runtime.assert_pristine()


def _run_single_arm(
    runtime: QwenRuntime,
    arm: str,
    scenario: LongScenarioSpec,
    seed: int,
    train_encoded: list[tuple[list[int], list[int]]],
    val_encoded: list[tuple[list[int], list[int]]],
    test_cases: tuple[ScaleupTask, ...],
    test_encoded: list[tuple[list[int], list[int]]],
    batch_plan: list[list[int]],
    frozen_cache: dict[str, float | int],
) -> dict[str, object]:
    """Execute one matched-budget arm on one (scenario, seed) on real Qwen/Qwen3.5-0.8B."""
    if arm == "arm0_frozen":
        runtime.assert_pristine()
        return {
            "arm": arm,
            "scenario": scenario.name,
            "seed": seed,
            "heldout_test_nll": float(frozen_cache["test_nll"]),
            "heldout_pass_at_1": float(frozen_cache["test_pass_at_1"]),
            "heldout_pass_at_1_correct": int(frozen_cache["test_correct"]),
            "heldout_task_total": len(test_cases),
            "heldout_format_ok_rate": float(frozen_cache["test_format_ok"]),
            "best_val_nll": float(frozen_cache["val_nll"]),
            "final_val_nll": float(frozen_cache["val_nll"]),
            "best_step": 0,
            "steps_executed": 0,
            "max_steps": scenario.max_steps,
            "wall_seconds": 0.0,
            "train_only_wall_seconds": 0.0,
            "val_wall_seconds": 0.0,
            "val_wall_pct": 0.0,
            "val_evals_count": 0,
            "bo_overhead_ms_total": 0.0,
            "bo_overhead_pct_of_wall": 0.0,
            "hyperparam_updates_count": 0,
            "rollback_count": 0,
            "early_stopped": False,
            "stop_reason": "frozen_baseline",
            "max_rollback_weight_drift": 0.0,
            "trajectory": [],
        }

    adapter_seed = _seed_digest(scenario.name, seed)
    min_val_delta = 0.005
    stop_patience = 2
    do_val = arm != "arm1a_cosine_full_no_val"

    with _active_lora(runtime, seed=adapter_seed, rank=scenario.lora_rank, alpha=scenario.lora_alpha) as params:
        optimizer = torch.optim.AdamW(
            params,
            lr=scenario.base_lr,
            weight_decay=scenario.base_weight_decay,
            foreach=False,
        )

        _sync(runtime.device)
        t_run_start = perf_counter()
        val_wall_sec = 0.0
        val_evals = 0
        train_only_wall_sec = 0.0

        if do_val:
            t_v0 = perf_counter()
            init_val_nll = _eval_nll(runtime, val_encoded)
            val_wall_sec += perf_counter() - t_v0
            val_evals += 1
        else:
            init_val_nll = float(frozen_cache["val_nll"])

        scheduler: CosineWarmupOnlineBOScheduler | None = None
        if arm == "arm4_cosine_online_bo_es":
            bo_cfg = GPBOConfig(
                bounds=HyperparamBounds(
                    lr_mult_min=0.15,
                    lr_mult_max=3.50,
                    clip_norm_min=0.20,
                    clip_norm_max=5.00,
                    wd_scale_min=0.00,
                    wd_scale_max=3.00,
                ),
                seed=seed,
            )
            scheduler = CosineWarmupOnlineBOScheduler(
                optimizer,
                total_steps=scenario.max_steps,
                warmup_steps=scenario.warmup_steps,
                window_steps=scenario.window_steps,
                min_lr_ratio=scenario.min_lr_ratio,
                base_clip_norm=scenario.base_clip_norm,
                base_weight_decay=scenario.base_weight_decay,
                bo_config=bo_cfg,
                ei_stop_tol=0.025,
                ei_pos_stop_tol=0.035,
                stop_patience=stop_patience,
                min_val_delta=min_val_delta,
                degradation_patience=2,
                degradation_margin=0.08,
                spike_rollback_ratio=1.12,
                spike_rollback_abs=0.18,
                enable_rollback=True,
                restore_best_on_stop=True,
                tracked_params=params,
                seed=seed,
            )
            scheduler.observe_initial_validation(init_val_nll)

        best_val_nll = init_val_nll
        best_step = 0
        best_snap = _snapshot_params(params) if do_val else None
        no_improve_windows = 0
        plateau_bad_windows = 0
        plateau_lr_scale = 1.0
        early_stopped = False
        stop_reason: str | None = "completed_max_steps"
        rollback_drift = 0.0
        hp_updates = 0
        trajectory: list[dict[str, object]] = []
        steps_executed = 0
        final_val_nll = init_val_nll

        window_train_start = perf_counter()

        for step in range(scenario.max_steps):
            if arm != "arm4_cosine_online_bo_es":
                if step < scenario.warmup_steps:
                    factor = cosine_warmup_factor(step, scenario.warmup_steps, scenario.min_lr_ratio)
                    eff_lr = scenario.base_lr * factor
                elif arm == "arm3_cosine_plateau_adaptive":
                    eff_lr = max(
                        scenario.base_lr * scenario.min_lr_ratio * 0.15,
                        scenario.base_lr * plateau_lr_scale,
                    )
                else:
                    factor = cosine_anneal_factor(
                        step, scenario.warmup_steps, scenario.max_steps, scenario.min_lr_ratio
                    )
                    eff_lr = scenario.base_lr * factor
                for g in optimizer.param_groups:
                    g["lr"] = float(eff_lr)
                    g["weight_decay"] = float(scenario.base_weight_decay)

            cur_clip = scheduler.current_clip_norm if scheduler is not None else scenario.base_clip_norm

            t_step_start = perf_counter()
            batch_ids = batch_plan[step]
            optimizer.zero_grad(set_to_none=True)
            logprobs = runtime.teacher_forcing_batch([train_encoded[i] for i in batch_ids])
            loss = -torch.cat(logprobs).mean()
            if torch.isfinite(loss):
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cur_clip).item())
                if math.isfinite(grad_norm):
                    optimizer.step()
            else:
                grad_norm = math.nan
            _sync(runtime.device)
            train_only_wall_sec += perf_counter() - t_step_start
            steps_executed = step + 1

            if scheduler is not None:
                scheduler.step(grad_norm=grad_norm)

            if do_val and (steps_executed % scenario.window_steps == 0):
                t_val_start = perf_counter()
                val_nll = _eval_nll(runtime, val_encoded)
                val_wall_sec += perf_counter() - t_val_start
                val_evals += 1
                final_val_nll = val_nll
                window_wall = perf_counter() - window_train_start

                if scheduler is not None:
                    decision = scheduler.observe_validation(val_nll, window_wall_sec=window_wall)
                    best_val_nll = decision.best_val_loss
                    best_step = scheduler.best_step
                    rollback_drift = max(rollback_drift, scheduler.rollback_max_weight_drift)
                    trajectory.append(
                        {
                            "step": steps_executed,
                            "val_nll": val_nll,
                            "best_val_nll": best_val_nll,
                            "lr": float(decision.lr),
                            "action": decision.action,
                            "rolled_back": bool(decision.rolled_back),
                        }
                    )
                    if decision.should_stop:
                        early_stopped = True
                        stop_reason = decision.stop_reason
                        break
                else:
                    improved = math.isfinite(val_nll) and (val_nll < best_val_nll - min_val_delta)
                    if math.isfinite(val_nll) and val_nll < best_val_nll:
                        best_val_nll = val_nll
                        best_step = steps_executed
                        best_snap = _snapshot_params(params)
                    if improved:
                        no_improve_windows = 0
                        plateau_bad_windows = 0
                    else:
                        no_improve_windows += 1
                        plateau_bad_windows += 1

                    if arm == "arm3_cosine_plateau_adaptive" and steps_executed >= scenario.warmup_steps:
                        if plateau_bad_windows >= 1 and not improved:
                            plateau_lr_scale *= 0.5
                            hp_updates += 1
                            plateau_bad_windows = 0

                    trajectory.append(
                        {
                            "step": steps_executed,
                            "val_nll": val_nll,
                            "best_val_nll": best_val_nll,
                            "lr": float(optimizer.param_groups[0]["lr"]),
                            "action": "continue",
                            "rolled_back": False,
                        }
                    )

                    if arm in ("arm2_cosine_patience_es", "arm3_cosine_plateau_adaptive"):
                        if steps_executed >= scenario.warmup_steps and no_improve_windows >= stop_patience:
                            early_stopped = True
                            stop_reason = f"patience_exhausted({stop_patience})"
                            if best_snap is not None:
                                rollback_drift = max(rollback_drift, _restore_params(params, best_snap))
                            break
                window_train_start = perf_counter()

        # Final best-checkpoint restore for arms with early-stopping/BO guards
        if scheduler is not None:
            if not early_stopped and scheduler.best_step < steps_executed:
                rollback_drift = max(rollback_drift, scheduler.restore_best(restore_optimizer=False))
        elif arm in ("arm2_cosine_patience_es", "arm3_cosine_plateau_adaptive") and not early_stopped:
            if best_snap is not None and best_step < steps_executed:
                rollback_drift = max(rollback_drift, _restore_params(params, best_snap))

        _sync(runtime.device)
        total_wall_sec = perf_counter() - t_run_start

        # Held-out test evaluation (strictly outside training wall clock!)
        test_nll = _eval_nll(runtime, test_encoded)
        test_pass1, test_correct, test_fmt = _eval_pass_at_1(runtime, test_cases)

        bo_ms = float(scheduler.bo_overhead_ms_total) if scheduler is not None else 0.0
        return {
            "arm": arm,
            "scenario": scenario.name,
            "seed": seed,
            "heldout_test_nll": float(test_nll),
            "heldout_pass_at_1": float(test_pass1),
            "heldout_pass_at_1_correct": int(test_correct),
            "heldout_task_total": len(test_cases),
            "heldout_format_ok_rate": float(test_fmt),
            "best_val_nll": float(best_val_nll),
            "final_val_nll": float(final_val_nll),
            "best_step": int(best_step),
            "steps_executed": int(steps_executed),
            "max_steps": int(scenario.max_steps),
            "wall_seconds": float(total_wall_sec),
            "train_only_wall_seconds": float(train_only_wall_sec),
            "val_wall_seconds": float(val_wall_sec),
            "val_wall_pct": float(100.0 * val_wall_sec / max(total_wall_sec, 1e-6)),
            "val_evals_count": int(val_evals),
            "bo_overhead_ms_total": bo_ms,
            "bo_overhead_pct_of_wall": float(100.0 * (bo_ms / 1000.0) / max(total_wall_sec, 1e-6)),
            "hyperparam_updates_count": int(scheduler.hyperparam_updates_count) if scheduler is not None else hp_updates,
            "rollback_count": int(scheduler.rollback_count) if scheduler is not None else 0,
            "early_stopped": bool(early_stopped),
            "stop_reason": stop_reason,
            "max_rollback_weight_drift": float(rollback_drift),
            "trajectory": trajectory,
        }


def _litmus_compare_arm(
    hero_runs: list[dict[str, object]],
    base_runs: list[dict[str, object]],
    *,
    tie_eps_nll: float = 0.005,
    tie_eps_acc: float = 0.01,
) -> dict[str, object]:
    nll_deltas = [float(h["heldout_test_nll"]) - float(b["heldout_test_nll"]) for h, b in zip(hero_runs, base_runs, strict=True)]
    acc_deltas = [float(h["heldout_pass_at_1"]) - float(b["heldout_pass_at_1"]) for h, b in zip(hero_runs, base_runs, strict=True)]
    wall_saved = [
        100.0 * (float(b["wall_seconds"]) - float(h["wall_seconds"])) / max(float(b["wall_seconds"]), 1e-6)
        for h, b in zip(hero_runs, base_runs, strict=True)
    ]
    nll_wins = sum(1 for d in nll_deltas if d < -tie_eps_nll)
    nll_ties = sum(1 for d in nll_deltas if abs(d) <= tie_eps_nll)
    nll_losses = sum(1 for d in nll_deltas if d > tie_eps_nll)
    acc_wins = sum(1 for d in acc_deltas if d > tie_eps_acc)
    acc_ties = sum(1 for d in acc_deltas if abs(d) <= tie_eps_acc)
    acc_losses = sum(1 for d in acc_deltas if d < -tie_eps_acc)
    mean_nll_d = float(mean(nll_deltas))
    mean_acc_d = float(mean(acc_deltas))
    mean_wall_saved = float(mean(wall_saved))
    verdict_nll = "win" if mean_nll_d < -tie_eps_nll else ("loss" if mean_nll_d > tie_eps_nll else "tie")
    verdict_acc = "win" if mean_acc_d > tie_eps_acc else ("loss" if mean_acc_d < -tie_eps_acc else "tie")
    return {
        "nll_verdict": verdict_nll,
        "mean_delta_test_nll": mean_nll_d,
        "nll_wins_ties_losses": [nll_wins, nll_ties, nll_losses],
        "pass_at_1_verdict": verdict_acc,
        "mean_delta_pass_at_1": mean_acc_d,
        "pass_at_1_wins_ties_losses": [acc_wins, acc_ties, acc_losses],
        "mean_wall_saved_pct": mean_wall_saved,
        "per_seed": [
            {
                "seed": int(h["seed"]),
                "delta_test_nll": float(nd),
                "delta_pass_at_1": float(ad),
                "wall_saved_pct": float(ws),
            }
            for h, nd, ad, ws in zip(hero_runs, nll_deltas, acc_deltas, wall_saved, strict=True)
        ],
    }


def run_track_a(
    runtime: QwenRuntime,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    quick: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Run Track A: 3 long-horizon scenarios x 6 arms x 3 seeds on real Qwen/Qwen3.5-0.8B."""
    def _emit(msg: str) -> None:
        if log is not None:
            log(f"[Track A] {msg}")

    t_start = perf_counter()
    splits, split_audit = build_track_a_dataset(quick=quick)
    scenarios = build_long_scenarios(quick=quick)

    train_full_enc = _encode_cases(runtime, splits["train"])
    train_overfit_enc = _encode_cases(runtime, splits["overfit_train"])
    val_enc = _encode_cases(runtime, splits["val"])
    test_cases = splits["test"]
    test_enc = _encode_cases(runtime, test_cases)

    runtime.assert_pristine()
    _emit(f"Evaluating frozen baseline on {len(val_enc)} val + {len(test_cases)} held-out test tasks...")
    frozen_val_nll = _eval_nll(runtime, val_enc)
    frozen_test_nll = _eval_nll(runtime, test_enc)
    frozen_p1, frozen_corr, frozen_fmt = _eval_pass_at_1(runtime, test_cases)
    frozen_cache: dict[str, float | int] = {
        "val_nll": frozen_val_nll,
        "test_nll": frozen_test_nll,
        "test_pass_at_1": frozen_p1,
        "test_correct": frozen_corr,
        "test_format_ok": frozen_fmt,
    }
    _emit(f"Frozen baseline: val_nll={frozen_val_nll:.4f}, test_nll={frozen_test_nll:.4f}, Pass@1={frozen_p1:.4f} ({frozen_corr}/{len(test_cases)})")

    scenarios_out: dict[str, object] = {}
    litmus_out: dict[str, object] = {}
    max_global_drift = 0.0

    for sc in scenarios:
        _emit(f"=== Scenario: {sc.name} (max_steps={sc.max_steps}, warmup={sc.warmup_steps}, window={sc.window_steps}, lr={sc.base_lr}) ===")
        tr_enc = train_overfit_enc if sc.use_overfit_subset else train_full_enc
        per_arm_runs: dict[str, list[dict[str, object]]] = {arm: [] for arm in ARM_NAMES_A}

        for seed in seeds:
            plan = _make_batch_plan(len(tr_enc), sc.max_steps, sc.batch_size, seed)
            for arm in ARM_NAMES_A:
                run_res = _run_single_arm(
                    runtime,
                    arm,
                    sc,
                    int(seed),
                    tr_enc,
                    val_enc,
                    test_cases,
                    test_enc,
                    plan,
                    frozen_cache,
                )
                max_global_drift = max(max_global_drift, float(run_res["max_rollback_weight_drift"]))
                per_arm_runs[arm].append(run_res)
                if arm != "arm0_frozen":
                    _emit(
                        f"  [{sc.name} seed={seed}] {arm}: nll={run_res['heldout_test_nll']:.4f}, "
                        f"Pass@1={run_res['heldout_pass_at_1']:.4f} ({run_res['heldout_pass_at_1_correct']}/{len(test_cases)}), "
                        f"steps={run_res['steps_executed']}/{sc.max_steps}, wall={run_res['wall_seconds']:.1f}s "
                        f"(val={run_res['val_wall_pct']:.1f}%), bo={run_res['bo_overhead_ms_total']:.1f}ms"
                    )

        # Compute wall-time savings relative to arm1a (zero-val cosine) and arm1b (matched-val cosine)
        arm1a_runs = per_arm_runs["arm1a_cosine_full_no_val"]
        arm1b_runs = per_arm_runs["arm1b_cosine_full_matched_val"]

        arm_summaries: dict[str, object] = {}
        for arm in ARM_NAMES_A:
            runs = per_arm_runs[arm]
            saved_no_val = [
                100.0 * (float(b["wall_seconds"]) - float(r["wall_seconds"])) / max(float(b["wall_seconds"]), 1e-6)
                for r, b in zip(runs, arm1a_runs, strict=True)
            ]
            saved_matched = [
                100.0 * (float(b["wall_seconds"]) - float(r["wall_seconds"])) / max(float(b["wall_seconds"]), 1e-6)
                for r, b in zip(runs, arm1b_runs, strict=True)
            ]
            arm_summaries[arm] = {
                "heldout_test_nll": _mean_std([float(r["heldout_test_nll"]) for r in runs]),
                "heldout_pass_at_1": _mean_std([float(r["heldout_pass_at_1"]) for r in runs]),
                "heldout_format_ok_rate": _mean_std([float(r["heldout_format_ok_rate"]) for r in runs]),
                "best_val_nll": _mean_std([float(r["best_val_nll"]) for r in runs]),
                "steps_executed": _mean_std([float(r["steps_executed"]) for r in runs]),
                "wall_seconds": _mean_std([float(r["wall_seconds"]) for r in runs]),
                "train_only_wall_seconds": _mean_std([float(r["train_only_wall_seconds"]) for r in runs]),
                "val_wall_seconds": _mean_std([float(r["val_wall_seconds"]) for r in runs]),
                "val_wall_pct": _mean_std([float(r["val_wall_pct"]) for r in runs]),
                "wall_saved_vs_no_val_cosine_pct": _mean_std(saved_no_val),
                "wall_saved_vs_matched_cosine_pct": _mean_std(saved_matched),
                "bo_overhead_ms_total": _mean_std([float(r["bo_overhead_ms_total"]) for r in runs]),
                "bo_overhead_pct_of_wall": _mean_std([float(r["bo_overhead_pct_of_wall"]) for r in runs]),
                "hyperparam_updates_count": _mean_std([float(r["hyperparam_updates_count"]) for r in runs]),
                "rollback_count": _mean_std([float(r["rollback_count"]) for r in runs]),
                "max_rollback_weight_drift": float(max(float(r["max_rollback_weight_drift"]) for r in runs)),
                "per_seed_runs": runs,
            }

        scenarios_out[sc.name] = {
            "spec": asdict(sc),
            "train_count": len(tr_enc),
            "val_count": len(val_enc),
            "test_count": len(test_cases),
            "arms": arm_summaries,
        }

        arm4_runs = per_arm_runs["arm4_cosine_online_bo_es"]
        litmus_out[sc.name] = {
            "arm4_vs_arm1a_no_val_cosine": _litmus_compare_arm(arm4_runs, arm1a_runs),
            "arm4_vs_arm1b_matched_val_cosine": _litmus_compare_arm(arm4_runs, arm1b_runs),
            "arm4_vs_arm2_patience_es": _litmus_compare_arm(arm4_runs, per_arm_runs["arm2_cosine_patience_es"]),
            "arm4_vs_arm3_plateau_adaptive": _litmus_compare_arm(arm4_runs, per_arm_runs["arm3_cosine_plateau_adaptive"]),
            "arm4_vs_arm0_frozen": _litmus_compare_arm(arm4_runs, per_arm_runs["arm0_frozen"]),
        }

    total_wall = perf_counter() - t_start
    _emit(f"Track A finished in {total_wall:.1f}s, max_rollback_weight_drift={max_global_drift}")

    return {
        "schema_version": "overnight_scaleup_track_a_v1",
        "track": "track_a_cosine_bo_long",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "quick" if quick else "formal",
        "seeds": [int(s) for s in seeds],
        "device": str(runtime.device),
        "dtype": str(runtime.dtype),
        "model_identity": dict(runtime.identity),
        "dataset_audit": split_audit,
        "arm_names": list(ARM_NAMES_A),
        "scenarios": scenarios_out,
        "litmus_verdicts": litmus_out,
        "max_rollback_weight_drift": float(max_global_drift),
        "total_wall_seconds": float(total_wall),
    }
