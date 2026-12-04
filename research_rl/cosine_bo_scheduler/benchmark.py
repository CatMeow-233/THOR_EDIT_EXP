"""Real Qwen/Qwen3.5-0.8B 3-scenario x 5-arm matched-budget benchmark for CosineWarmupOnlineBOScheduler."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Callable

import torch

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.blackbox_tlc_nsr.real_tasks import Task, build_tasks, verify_answer

from .gp_bo import GPBOConfig, HyperparamBounds
from .guards import (
    ROOT,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    verify_zero_split_overlap,
)
from .scheduler import (
    CosineWarmupOnlineBOScheduler,
    cosine_anneal_factor,
    cosine_warmup_factor,
)

ARM_NAMES: tuple[str, ...] = (
    "arm0_frozen",
    "arm1_cosine_warmup_full",
    "arm2_cosine_warmup_patience_es",
    "arm3_cosine_plateau_adaptive",
    "arm4_cosine_online_bo_es",
)


@dataclass(frozen=True)
class ScenarioSpec:
    """Matched-budget real-Qwen training scenario specification."""

    name: str
    description: str
    base_lr: float
    base_weight_decay: float
    base_clip_norm: float
    max_steps: int
    warmup_steps: int
    window_steps: int
    batch_size: int
    train_subset_per_domain: int | None  # None = use all train examples per domain
    min_lr_ratio: float = 0.05
    lora_rank: int = 4
    lora_alpha: float = 8.0


def build_scenarios(*, quick: bool = False) -> tuple[ScenarioSpec, ...]:
    """Return the 3 fixed real-training pressure scenarios."""
    if quick:
        return (
            ScenarioSpec(
                name="clean_standard",
                description="Standard well-specified LoRA fine-tuning (quick mode)",
                base_lr=1.5e-3,
                base_weight_decay=0.01,
                base_clip_norm=1.0,
                max_steps=18,
                warmup_steps=6,
                window_steps=3,
                batch_size=2,
                train_subset_per_domain=None,
            ),
            ScenarioSpec(
                name="misspecified_lr",
                description="High misspecified base_lr=7.2e-3 (4.8x standard) stress test (quick mode)",
                base_lr=7.2e-3,
                base_weight_decay=0.01,
                base_clip_norm=1.0,
                max_steps=18,
                warmup_steps=6,
                window_steps=3,
                batch_size=2,
                train_subset_per_domain=None,
            ),
            ScenarioSpec(
                name="overfit_regime",
                description="Small-sample overfitting regime (quick mode)",
                base_lr=1.5e-3,
                base_weight_decay=0.01,
                base_clip_norm=1.0,
                max_steps=24,
                warmup_steps=6,
                window_steps=3,
                batch_size=2,
                train_subset_per_domain=4,
            ),
        )
    return (
        ScenarioSpec(
            name="clean_standard",
            description="Standard well-specified LoRA fine-tuning on 56 arithmetic+trace tasks (base_lr=1.5e-3, max_steps=48)",
            base_lr=1.5e-3,
            base_weight_decay=0.01,
            base_clip_norm=1.0,
            max_steps=48,
            warmup_steps=12,
            window_steps=6,
            batch_size=2,
            train_subset_per_domain=None,
        ),
        ScenarioSpec(
            name="misspecified_lr",
            description="Misspecified high initial LR (base_lr=7.2e-3 = 4.8x standard, max_steps=48) testing real-time BO recovery",
            base_lr=7.2e-3,
            base_weight_decay=0.01,
            base_clip_norm=1.0,
            max_steps=48,
            warmup_steps=12,
            window_steps=6,
            batch_size=2,
            train_subset_per_domain=None,
        ),
        ScenarioSpec(
            name="overfit_regime",
            description="Small-sample high-overfitting regime (12 train tasks, base_lr=1.5e-3, max_steps=60) testing EI early stopping",
            base_lr=1.5e-3,
            base_weight_decay=0.01,
            base_clip_norm=1.0,
            max_steps=60,
            warmup_steps=12,
            window_steps=6,
            batch_size=2,
            train_subset_per_domain=6,
        ),
    )


def build_disjoint_splits(*, quick: bool = False) -> tuple[dict[str, tuple[Task, ...]], dict[str, object]]:
    """Construct 100% disjoint train / val / heldout_test splits from real_tasks and verify 0 overlap."""
    raw = build_tasks(quick=False)
    if quick:
        train_a = raw["train_a"][:8]
        train_b = raw["train_b"][:8]
        val = raw["dev_a"] + raw["dev_b"]
        test = raw["test_a"][:4] + raw["test_b"][:4] + raw["test_combo"][:4]
    else:
        train_a = raw["train_a"][:28]
        train_b = raw["train_b"][:28]
        val = raw["train_a"][28:32] + raw["train_b"][28:32] + raw["dev_a"] + raw["dev_b"]
        test = raw["test_a"] + raw["test_b"] + raw["test_combo"]

    train_all = train_a + train_b
    overlap_audit = verify_zero_split_overlap(train_all, val, test)
    splits = {
        "train_a": train_a,
        "train_b": train_b,
        "train": train_all,
        "val": val,
        "test": test,
    }
    return splits, overlap_audit


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _encode_cases(runtime: QwenRuntime, cases: tuple[Task, ...]) -> list[tuple[list[int], list[int]]]:
    return [(runtime.encode_prompt(c.prompt), runtime.encode_completion(c.answer)) for c in cases]


@torch.no_grad()
def _eval_nll(
    runtime: QwenRuntime,
    encoded: list[tuple[list[int], list[int]]],
    *,
    batch_size: int = 8,
) -> float:
    logprobs: list[torch.Tensor] = []
    for i in range(0, len(encoded), batch_size):
        logprobs.extend(runtime.teacher_forcing_batch(encoded[i : i + batch_size]))
    val = float(-torch.cat(logprobs).mean().item())
    _synchronize(runtime.device)
    return val


@torch.no_grad()
def _eval_heldout_task_acc(
    runtime: QwenRuntime,
    cases: tuple[Task, ...],
    *,
    max_new_tokens: int = 16,
) -> tuple[float, int]:
    generations = runtime.generate(
        [c.prompt for c in cases],
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        use_cache=True,
    )
    _synchronize(runtime.device)
    correct = sum(1 for c, g in zip(cases, generations, strict=True) if verify_answer(c, g.text)["correct"])
    return float(correct) / float(len(cases)), correct


def _snapshot_params(params: list[torch.nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().to(device="cpu", copy=True) for p in params]


@torch.no_grad()
def _restore_params(params: list[torch.nn.Parameter], snap: list[torch.Tensor]) -> float:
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
    h = hashlib.sha256(f"{scenario_name}:{seed}".encode("utf-8")).hexdigest()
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
    scenario: ScenarioSpec,
    seed: int,
    train_encoded: list[tuple[list[int], list[int]]],
    val_encoded: list[tuple[list[int], list[int]]],
    test_cases: tuple[Task, ...],
    test_encoded: list[tuple[list[int], list[int]]],
    batch_plan: list[list[int]],
    frozen_cache: dict[str, float] | None = None,
) -> dict[str, object]:
    """Execute one matched-budget arm on one (scenario, seed) on real Qwen3.5-0.8B."""
    if arm == "arm0_frozen":
        runtime.assert_pristine()
        t0 = perf_counter()
        val_nll = frozen_cache["val_nll"] if frozen_cache else _eval_nll(runtime, val_encoded)
        test_nll = frozen_cache["test_nll"] if frozen_cache else _eval_nll(runtime, test_encoded)
        if frozen_cache and "test_acc" in frozen_cache:
            test_acc = float(frozen_cache["test_acc"])
            test_correct = int(frozen_cache["test_correct"])
        else:
            test_acc, test_correct = _eval_heldout_task_acc(runtime, test_cases)
        return {
            "arm": arm,
            "scenario": scenario.name,
            "seed": seed,
            "heldout_test_nll": test_nll,
            "heldout_task_acc": test_acc,
            "heldout_task_correct": test_correct,
            "heldout_task_total": len(test_cases),
            "best_val_nll": val_nll,
            "final_val_nll": val_nll,
            "best_step": 0,
            "steps_executed": 0,
            "max_steps": scenario.max_steps,
            "wall_seconds": 0.0,
            "train_only_wall_seconds": 0.0,
            "val_wall_seconds": 0.0,
            "bo_overhead_ms_total": 0.0,
            "bo_overhead_pct_of_wall": 0.0,
            "hyperparam_updates_count": 0,
            "rollback_count": 0,
            "early_stopped": False,
            "stop_reason": "frozen_baseline",
            "rollback_max_weight_drift": 0.0,
            "eval_seconds": perf_counter() - t0,
            "trajectory": [],
        }

    adapter_seed = _seed_digest(scenario.name, seed)
    min_val_delta = 0.005
    stop_patience = 2

    with _active_lora(runtime, seed=adapter_seed, rank=scenario.lora_rank, alpha=scenario.lora_alpha) as params:
        optimizer = torch.optim.AdamW(
            params,
            lr=scenario.base_lr,
            weight_decay=scenario.base_weight_decay,
            foreach=False,
        )

        # Shared step-0 initial validation baseline (counted into val_wall_seconds for arms that monitor val).
        _synchronize(runtime.device)
        t_run_start = perf_counter()
        t_v0 = perf_counter()
        init_val_nll = _eval_nll(runtime, val_encoded)
        val_wall_sec = perf_counter() - t_v0
        train_only_wall_sec = 0.0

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

        # Baseline tracking state for arms 1, 2, 3.
        best_val_nll = init_val_nll
        best_step = 0
        best_snap = _snapshot_params(params)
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
            # Apply LR for non-BO arms.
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
            _synchronize(runtime.device)
            train_only_wall_sec += perf_counter() - t_step_start
            steps_executed = step + 1

            if scheduler is not None:
                scheduler.step(grad_norm=grad_norm)

            # Validation window boundary
            if steps_executed % scenario.window_steps == 0:
                t_val_start = perf_counter()
                val_nll = _eval_nll(runtime, val_encoded)
                dt_val = perf_counter() - t_val_start
                val_wall_sec += dt_val
                final_val_nll = val_nll
                window_wall = perf_counter() - window_train_start

                if scheduler is not None:
                    decision = scheduler.observe_validation(val_nll, window_wall_sec=window_wall)
                    best_val_nll = decision.best_val_loss
                    best_step = scheduler.best_step
                    rollback_drift = max(rollback_drift, scheduler.rollback_max_weight_drift)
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

                    action = "cosine_step"
                    if (
                        arm == "arm3_cosine_plateau_adaptive"
                        and steps_executed >= scenario.warmup_steps
                        and plateau_bad_windows >= 1
                    ):
                        new_scale = max(scenario.min_lr_ratio * 0.15, plateau_lr_scale * 0.5)
                        if new_scale < plateau_lr_scale - 1e-9:
                            plateau_lr_scale = new_scale
                            hp_updates += 1
                            action = "plateau_lr_decay"
                        plateau_bad_windows = 0

                    trajectory.append(
                        {
                            "step": steps_executed,
                            "lr": float(optimizer.param_groups[0]["lr"]),
                            "clip_norm": float(scenario.base_clip_norm),
                            "weight_decay": float(scenario.base_weight_decay),
                            "val_loss": val_nll if math.isfinite(val_nll) else None,
                            "best_val_loss": best_val_nll,
                            "ei_max": None,
                            "tr_radius": None,
                            "action": action,
                        }
                    )

                    eligible_es = steps_executed >= scenario.warmup_steps + scenario.window_steps
                    if arm in ("arm2_cosine_warmup_patience_es", "arm3_cosine_plateau_adaptive"):
                        if eligible_es and no_improve_windows >= stop_patience:
                            early_stopped = True
                            stop_reason = "patience_exhausted"
                            rollback_drift = max(rollback_drift, _restore_params(params, best_snap))
                            trajectory[-1]["action"] = "early_stop_patience"
                            break

                window_train_start = perf_counter()

        # Post-loop best-checkpoint restoration for early-stopping arms (if they ran to max_steps without triggering stop).
        if arm == "arm4_cosine_online_bo_es" and scheduler is not None:
            if not early_stopped and scheduler.best_step < steps_executed:
                rollback_drift = max(rollback_drift, scheduler.restore_best(restore_optimizer=False))
            best_val_nll = scheduler.best_val_loss
            best_step = scheduler.best_step
            bo_overhead_ms = scheduler.bo_overhead_ms_total
            hp_updates = scheduler.hyperparam_updates_count
            rollback_count = scheduler.rollback_count
            trajectory = scheduler.hyperparam_history
        else:
            bo_overhead_ms = 0.0
            rollback_count = 0
            if arm in ("arm2_cosine_warmup_patience_es", "arm3_cosine_plateau_adaptive") and not early_stopped:
                if best_step < steps_executed:
                    rollback_drift = max(rollback_drift, _restore_params(params, best_snap))

        _synchronize(runtime.device)
        total_wall_sec = perf_counter() - t_run_start

        # Held-out test evaluation (strictly outside training wall clock).
        t_eval_start = perf_counter()
        test_nll = _eval_nll(runtime, test_encoded)
        test_acc, test_correct = _eval_heldout_task_acc(runtime, test_cases)

        # For arm1_cosine_warmup_full, also record best-val checkpoint held-out test NLL for full transparency!
        best_val_ckpt_test_nll: float | None = None
        if arm == "arm1_cosine_warmup_full":
            final_snap = _snapshot_params(params)
            _restore_params(params, best_snap)
            best_val_ckpt_test_nll = _eval_nll(runtime, test_encoded)
            _restore_params(params, final_snap)

        eval_sec = perf_counter() - t_eval_start

    record: dict[str, object] = {
        "arm": arm,
        "scenario": scenario.name,
        "seed": seed,
        "adapter_seed": adapter_seed,
        "heldout_test_nll": test_nll,
        "heldout_task_acc": test_acc,
        "heldout_task_correct": test_correct,
        "heldout_task_total": len(test_cases),
        "best_val_nll": best_val_nll,
        "final_val_nll": final_val_nll,
        "best_step": best_step,
        "steps_executed": steps_executed,
        "max_steps": scenario.max_steps,
        "wall_seconds": total_wall_sec,
        "train_only_wall_seconds": train_only_wall_sec,
        "val_wall_seconds": val_wall_sec,
        "bo_overhead_ms_total": bo_overhead_ms,
        "bo_overhead_pct_of_wall": (bo_overhead_ms / 1000.0) / max(total_wall_sec, 1e-6) * 100.0,
        "hyperparam_updates_count": hp_updates,
        "rollback_count": rollback_count,
        "early_stopped": early_stopped,
        "stop_reason": stop_reason,
        "rollback_max_weight_drift": rollback_drift,
        "eval_seconds": eval_sec,
        "trajectory": trajectory,
    }
    if best_val_ckpt_test_nll is not None:
        record["best_val_checkpoint_test_nll"] = best_val_ckpt_test_nll
    return record


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(mean(values)),
        "std": float(stdev(values)) if len(values) > 1 else 0.0,
    }


def _compare_arms(
    arm4_rows: list[dict[str, object]],
    ref_rows: list[dict[str, object]],
    *,
    tie_eps: float = 0.005,
) -> dict[str, object]:
    """Compare arm4 vs a reference arm paired by seed."""
    by_seed_4 = {int(r["seed"]): r for r in arm4_rows}
    by_seed_ref = {int(r["seed"]): r for r in ref_rows}
    seeds = sorted(by_seed_4.keys())

    deltas_nll: list[float] = []
    deltas_acc: list[float] = []
    wall_saved_pcts: list[float] = []
    wins = ties = losses = 0
    per_seed: list[dict[str, object]] = []

    for s in seeds:
        r4, rr = by_seed_4[s], by_seed_ref[s]
        dnll = float(r4["heldout_test_nll"]) - float(rr["heldout_test_nll"])
        dacc = float(r4["heldout_task_acc"]) - float(rr["heldout_task_acc"])
        w4, wr = float(r4["wall_seconds"]), float(rr["wall_seconds"])
        wsaved = ((wr - w4) / wr * 100.0) if wr > 1e-9 else 0.0

        deltas_nll.append(dnll)
        deltas_acc.append(dacc)
        wall_saved_pcts.append(wsaved)
        if dnll < -tie_eps:
            outcome = "win"
            wins += 1
        elif dnll > tie_eps:
            outcome = "loss"
            losses += 1
        else:
            outcome = "tie"
            ties += 1
        per_seed.append(
            {
                "seed": s,
                "delta_test_nll": dnll,
                "delta_test_acc": dacc,
                "wall_time_saved_pct": wsaved,
                "outcome": outcome,
            }
        )

    mean_dnll = float(mean(deltas_nll))
    mean_dacc = float(mean(deltas_acc))
    mean_wsaved = float(mean(wall_saved_pcts))

    if mean_dnll < -tie_eps:
        verdict = "win"
    elif mean_dnll > tie_eps:
        verdict = "loss"
    else:
        verdict = "tie"

    return {
        "verdict": verdict,
        "mean_delta_test_nll": mean_dnll,
        "mean_delta_test_acc": mean_dacc,
        "mean_wall_time_saved_pct": mean_wsaved,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "tie_eps_nll": tie_eps,
        "per_seed": per_seed,
    }


def run_benchmark(
    *,
    device: str = "mps",
    dtype: str = "float32",
    seeds: tuple[int, ...] = (0, 1, 2),
    quick: bool = False,
    model_path: str | None = None,
    log: Callable[[str], None] = print,
    root: Path = ROOT,
) -> dict[str, object]:
    """Run the full 3-scenario x 5-arm real Qwen3.5-0.8B benchmark and return auditable JSON dict."""
    started_wall = perf_counter()
    baseline = capture_integrity_baseline(root=root)

    log(f"[cosine_bo] Loading local Qwen/Qwen3.5-0.8B on device={device} dtype={dtype}...")
    runtime = QwenRuntime.load(model_path=model_path, device=device, dtype=dtype, top_blocks=4)
    pristine_start = runtime.assert_pristine()

    splits, overlap_audit = build_disjoint_splits(quick=quick)
    scenarios = build_scenarios(quick=quick)

    val_encoded = _encode_cases(runtime, splits["val"])
    test_cases = splits["test"]
    test_encoded = _encode_cases(runtime, test_cases)

    # Pre-compute frozen baseline once (deterministic, 0 gradient steps).
    log("[cosine_bo] Evaluating frozen Qwen3.5-0.8B baseline...")
    frozen_val_nll = _eval_nll(runtime, val_encoded)
    frozen_test_nll = _eval_nll(runtime, test_encoded)
    frozen_test_acc, frozen_test_correct = _eval_heldout_task_acc(runtime, test_cases)
    frozen_cache = {
        "val_nll": frozen_val_nll,
        "test_nll": frozen_test_nll,
        "test_acc": frozen_test_acc,
        "test_correct": float(frozen_test_correct),
    }
    log(
        f"[cosine_bo] Frozen baseline: val_nll={frozen_val_nll:.4f}, "
        f"test_nll={frozen_test_nll:.4f}, test_acc={frozen_test_acc:.4f} ({frozen_test_correct}/{len(test_cases)})"
    )

    scenarios_report: dict[str, object] = {}
    litmus_verdicts: dict[str, object] = {}

    for scenario in scenarios:
        if scenario.train_subset_per_domain is None:
            sc_train_cases = splits["train"]
        else:
            k = scenario.train_subset_per_domain
            sc_train_cases = splits["train_a"][:k] + splits["train_b"][:k]
        sc_overlap = verify_zero_split_overlap(sc_train_cases, splits["val"], test_cases)
        train_encoded = _encode_cases(runtime, sc_train_cases)

        log(
            f"\n[cosine_bo] === Scenario: {scenario.name} "
            f"(train={len(sc_train_cases)}, val={len(val_encoded)}, test={len(test_cases)}, "
            f"base_lr={scenario.base_lr}, max_steps={scenario.max_steps}) ==="
        )

        per_arm_runs: dict[str, list[dict[str, object]]] = {arm: [] for arm in ARM_NAMES}

        for seed in seeds:
            batch_plan = _make_batch_plan(len(train_encoded), scenario.max_steps, scenario.batch_size, seed)
            for arm in ARM_NAMES:
                row = _run_single_arm(
                    runtime,
                    arm,
                    scenario,
                    seed,
                    train_encoded,
                    val_encoded,
                    test_cases,
                    test_encoded,
                    batch_plan,
                    frozen_cache=frozen_cache,
                )
                per_arm_runs[arm].append(row)
                log(
                    f"  [{scenario.name}][seed={seed}][{arm}] "
                    f"test_nll={row['heldout_test_nll']:.4f} acc={row['heldout_task_acc']:.3f} "
                    f"best_val={row['best_val_nll']:.4f} steps={row['steps_executed']}/{scenario.max_steps} "
                    f"wall={row['wall_seconds']:.2f}s bo={row['bo_overhead_ms_total']:.1f}ms "
                    f"hp_upd={row['hyperparam_updates_count']} rb={row['rollback_count']} "
                    f"stop={row['stop_reason']} drift={row['rollback_max_weight_drift']:.1e}"
                )

        # Compute wall_time_saved_vs_cosine_pct per seed relative to arm1_cosine_warmup_full.
        arm1_by_seed = {int(r["seed"]): r for r in per_arm_runs["arm1_cosine_warmup_full"]}
        for arm, rows in per_arm_runs.items():
            for row in rows:
                ref = arm1_by_seed[int(row["seed"])]
                ref_wall = float(ref["wall_seconds"])
                ref_train_wall = float(ref["train_only_wall_seconds"])
                cur_wall = float(row["wall_seconds"])
                row["wall_time_saved_vs_cosine_pct"] = (
                    ((ref_wall - cur_wall) / ref_wall * 100.0) if ref_wall > 1e-9 else 0.0
                )
                row["wall_time_saved_vs_cosine_train_only_pct"] = (
                    ((ref_train_wall - cur_wall) / ref_train_wall * 100.0) if ref_train_wall > 1e-9 else 0.0
                )

        # Aggregate summary per arm.
        arm_summaries: dict[str, object] = {}
        for arm in ARM_NAMES:
            rows = per_arm_runs[arm]
            summary: dict[str, object] = {
                "heldout_test_nll": _mean_std([float(r["heldout_test_nll"]) for r in rows]),
                "heldout_task_acc": _mean_std([float(r["heldout_task_acc"]) for r in rows]),
                "best_val_nll": _mean_std([float(r["best_val_nll"]) for r in rows]),
                "steps_executed": _mean_std([float(r["steps_executed"]) for r in rows]),
                "wall_seconds": _mean_std([float(r["wall_seconds"]) for r in rows]),
                "train_only_wall_seconds": _mean_std([float(r["train_only_wall_seconds"]) for r in rows]),
                "val_wall_seconds": _mean_std([float(r["val_wall_seconds"]) for r in rows]),
                "wall_time_saved_vs_cosine_pct": _mean_std(
                    [float(r["wall_time_saved_vs_cosine_pct"]) for r in rows]
                ),
                "wall_time_saved_vs_cosine_train_only_pct": _mean_std(
                    [float(r["wall_time_saved_vs_cosine_train_only_pct"]) for r in rows]
                ),
                "bo_overhead_ms_total": _mean_std([float(r["bo_overhead_ms_total"]) for r in rows]),
                "bo_overhead_pct_of_wall": _mean_std([float(r["bo_overhead_pct_of_wall"]) for r in rows]),
                "hyperparam_updates_count": _mean_std([float(r["hyperparam_updates_count"]) for r in rows]),
                "rollback_count": _mean_std([float(r["rollback_count"]) for r in rows]),
                "early_stopped_rate": float(mean(1.0 if r["early_stopped"] else 0.0 for r in rows)),
                "max_rollback_weight_drift": max(float(r["rollback_max_weight_drift"]) for r in rows),
                "representative_seed0_trajectory": rows[0]["trajectory"],
                "per_seed": [
                    {k: v for k, v in r.items() if k != "trajectory"}
                    for r in rows
                ],
            }
            if arm == "arm1_cosine_warmup_full":
                summary["best_val_checkpoint_test_nll"] = _mean_std(
                    [float(r["best_val_checkpoint_test_nll"]) for r in rows]
                )
            arm_summaries[arm] = summary

        # Litmus verdicts for this scenario.
        vs_arm1 = _compare_arms(per_arm_runs["arm4_cosine_online_bo_es"], per_arm_runs["arm1_cosine_warmup_full"])
        vs_arm2 = _compare_arms(
            per_arm_runs["arm4_cosine_online_bo_es"], per_arm_runs["arm2_cosine_warmup_patience_es"]
        )
        vs_arm3 = _compare_arms(
            per_arm_runs["arm4_cosine_online_bo_es"], per_arm_runs["arm3_cosine_plateau_adaptive"]
        )
        litmus_verdicts[scenario.name] = {
            "arm4_vs_arm1_cosine_full": vs_arm1,
            "arm4_vs_arm2_patience_es": vs_arm2,
            "arm4_vs_arm3_plateau_adaptive": vs_arm3,
        }
        scenarios_report[scenario.name] = {
            "spec": asdict(scenario),
            "split_overlap_audit": sc_overlap,
            "arms": arm_summaries,
        }

    pristine_end = runtime.assert_pristine(deep=True)
    integrity_checks = assert_integrity_unchanged(baseline, root=root)
    total_benchmark_sec = perf_counter() - started_wall

    # Build honest aggregate summary without exaggerating or hiding ties/losses.
    honest_notes: list[str] = []
    for sc_name, lv in litmus_verdicts.items():
        v1 = lv["arm4_vs_arm1_cosine_full"]
        v2 = lv["arm4_vs_arm2_patience_es"]
        v3 = lv["arm4_vs_arm3_plateau_adaptive"]
        honest_notes.append(
            f"{sc_name}: vs_cosine_full={v1['verdict']} (delta_nll={v1['mean_delta_test_nll']:+.4f}, "
            f"wall_saved={v1['mean_wall_time_saved_pct']:+.1f}%), "
            f"vs_patience_es={v2['verdict']} (delta_nll={v2['mean_delta_test_nll']:+.4f}), "
            f"vs_plateau={v3['verdict']} (delta_nll={v3['mean_delta_test_nll']:+.4f})."
        )

    return {
        "schema_version": "cosine_bo_scheduler.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "quick" if quick else "formal",
        "seeds": list(seeds),
        "device": str(runtime.device),
        "dtype": str(runtime.dtype),
        "model_identity": runtime.identity,
        "pristine_checks": {
            "start": pristine_start,
            "end_deep": pristine_end,
        },
        "global_split_overlap_audit": overlap_audit,
        "scenarios": scenarios_report,
        "litmus_verdicts": litmus_verdicts,
        "honest_conclusions": honest_notes,
        "total_benchmark_wall_seconds": total_benchmark_sec,
        "integrity_provenance": {
            "sealed_22_runs_count": len(baseline["sealed_22_runs"]),
            "locked_77_sources_count": len(baseline["locked_77_sources"]),
            "fixed_4_corpus_docs_count": len(baseline["fixed_4_corpus_docs"]),
            "all_unchanged": all(integrity_checks.values()),
            "checks": integrity_checks,
        },
    }
