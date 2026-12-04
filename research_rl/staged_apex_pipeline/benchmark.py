"""Strict matched-budget 6-arm three-axis litmus benchmark on real Qwen/Qwen3.5-0.8B."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import math
from statistics import mean, stdev
from time import perf_counter
from typing import Sequence

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime

from .data_mix import MixedDatasetBuilder, MixedDatasetBundle
from .guards import (
    MODEL_LOCK,
    ROOT,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    file_lock,
    publish_result,
    validate_output,
)
from .pipeline import (
    ForwardCallCounter,
    PipelineConfig,
    StagedApexPipeline,
    active_lora_adapter,
    compute_stage_delta,
    evaluate_three_axis,
    run_standard_sft,
)
from .standard_rl import StandardRLBackbone

ARM_NAMES: tuple[str, ...] = (
    "arm0_frozen",
    "arm1_pure_sft",
    "arm2_pure_standard_rl",
    "arm3_classic_sft_then_rl",
    "arm4_rl_then_heavy_unguarded_sft",
    "arm5_staged_apex_ours",
)

COMPARED_BASELINES: tuple[str, ...] = (
    "arm1_pure_sft",
    "arm2_pure_standard_rl",
    "arm3_classic_sft_then_rl",
    "arm4_rl_then_heavy_unguarded_sft",
)

# Metric direction: True means higher is better, False means lower is better.
METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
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


def _adapter_seed(arm_name: str, seed: int) -> int:
    # All 5 trained arms use the EXACT SAME initial LoRA weights per seed so comparisons are 100% matched!
    return int(seed) * 10007 + 42


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": float(mean(vals)),
        "std": float(stdev(vals)) if len(vals) > 1 else 0.0,
    }


def _run_arm0_frozen(
    runtime,
    dataset: MixedDatasetBundle,
    config: PipelineConfig,
    *,
    seed: int,
) -> dict[str, object]:
    started = perf_counter()
    counter = ForwardCallCounter(runtime.model)
    try:
        runtime.assert_pristine()
        metrics = evaluate_three_axis(
            runtime,
            dataset,
            eval_seed=seed + 100,
            max_new_tokens=config.max_new_tokens,
            pass_k=config.eval_pass_k,
            frozen_lm_nll=None,
        )
    finally:
        total_fwds = counter.total_forward_calls
        grad_fwds = counter.grad_forward_calls
        counter.close()
    return {
        "seed": int(seed),
        "steps_executed": 0,
        "wall_seconds": float(perf_counter() - started),
        "grad_forward_calls": int(grad_fwds),
        "total_forward_calls": int(total_fwds),
        "max_rollback_weight_drift": 0.0,
        "metrics": metrics,
    }


def _run_arm1_pure_sft(
    runtime,
    dataset: MixedDatasetBundle,
    config: PipelineConfig,
    *,
    seed: int,
    frozen_lm_nll: float,
) -> dict[str, object]:
    started = perf_counter()
    counter = ForwardCallCounter(runtime.model)
    try:
        with active_lora_adapter(
            runtime,
            seed=_adapter_seed("arm1_pure_sft", seed),
            rank=config.lora_rank,
            alpha=config.lora_alpha,
        ) as params:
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
                seed=seed,
            )
            metrics = evaluate_three_axis(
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
    return {
        "seed": int(seed),
        "steps_executed": int(sft_audit["steps_executed"]),
        "wall_seconds": float(perf_counter() - started),
        "grad_forward_calls": int(grad_fwds),
        "total_forward_calls": int(total_fwds),
        "max_rollback_weight_drift": 0.0,
        "metrics": metrics,
        "train_audit": {
            "initial_loss": sft_audit["initial_loss"],
            "final_loss": sft_audit["final_loss"],
        },
    }


def _run_arm2_pure_standard_rl(
    runtime,
    dataset: MixedDatasetBundle,
    config: PipelineConfig,
    *,
    seed: int,
    frozen_lm_nll: float,
) -> dict[str, object]:
    started = perf_counter()
    counter = ForwardCallCounter(runtime.model)
    backbone = StandardRLBackbone(
        algo=config.rl_algo,
        draws=config.rl_draws,
        prompts_per_rollout=config.rl_prompts_per_rollout,
        updates_per_rollout=config.rl_updates_per_rollout,
        clip_eps=config.rl_clip_eps,
        kl_beta=config.rl_kl_beta,
        max_new_tokens=config.max_new_tokens,
    )
    try:
        with active_lora_adapter(
            runtime,
            seed=_adapter_seed("arm2_pure_standard_rl", seed),
            rank=config.lora_rank,
            alpha=config.lora_alpha,
        ) as params:
            rl_audit = backbone.run(
                runtime,
                params,
                dataset.train_tasks,
                steps=config.total_budget,
                lr=config.rl_lr,
                weight_decay=config.weight_decay,
                clip_norm=config.clip_norm,
                seed=seed,
            )
            metrics = evaluate_three_axis(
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
    return {
        "seed": int(seed),
        "steps_executed": int(rl_audit["steps_executed"]),
        "wall_seconds": float(perf_counter() - started),
        "grad_forward_calls": int(grad_fwds),
        "total_forward_calls": int(total_fwds),
        "max_rollback_weight_drift": 0.0,
        "metrics": metrics,
        "train_audit": {
            "algo": rl_audit["algo"],
            "rollout_rounds": rl_audit["rollout_rounds"],
            "mean_rollout_reward": rl_audit["mean_rollout_reward"],
            "final_loss": rl_audit["final_loss"],
        },
    }


def _run_arm3_classic_sft_then_rl(
    runtime,
    dataset: MixedDatasetBundle,
    config: PipelineConfig,
    *,
    seed: int,
    frozen_lm_nll: float,
) -> dict[str, object]:
    started = perf_counter()
    counter = ForwardCallCounter(runtime.model)
    half_sft = config.total_budget // 2
    half_rl = config.total_budget - half_sft
    backbone = StandardRLBackbone(
        algo=config.rl_algo,
        draws=config.rl_draws,
        prompts_per_rollout=config.rl_prompts_per_rollout,
        updates_per_rollout=config.rl_updates_per_rollout,
        clip_eps=config.rl_clip_eps,
        kl_beta=config.rl_kl_beta,
        max_new_tokens=config.max_new_tokens,
    )
    try:
        with active_lora_adapter(
            runtime,
            seed=_adapter_seed("arm3_classic_sft_then_rl", seed),
            rank=config.lora_rank,
            alpha=config.lora_alpha,
        ) as params:
            sft_audit = run_standard_sft(
                runtime,
                params,
                dataset.train_tasks,
                steps=half_sft,
                lr=config.standard_sft_lr,
                batch_size=config.sft_batch_size,
                weight_decay=config.weight_decay,
                clip_norm=config.clip_norm,
                cosine_decay=True,
                seed=seed,
            )
            rl_audit = backbone.run(
                runtime,
                params,
                dataset.train_tasks,
                steps=half_rl,
                lr=config.rl_lr,
                weight_decay=config.weight_decay,
                clip_norm=config.clip_norm,
                seed=seed,
            )
            metrics = evaluate_three_axis(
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
    return {
        "seed": int(seed),
        "steps_executed": int(sft_audit["steps_executed"]) + int(rl_audit["steps_executed"]),
        "wall_seconds": float(perf_counter() - started),
        "grad_forward_calls": int(grad_fwds),
        "total_forward_calls": int(total_fwds),
        "max_rollback_weight_drift": 0.0,
        "metrics": metrics,
        "train_audit": {
            "phase1_sft_steps": int(sft_audit["steps_executed"]),
            "phase1_sft_final_loss": sft_audit["final_loss"],
            "phase2_rl_steps": int(rl_audit["steps_executed"]),
            "phase2_rl_algo": rl_audit["algo"],
            "phase2_rl_mean_reward": rl_audit["mean_rollout_reward"],
        },
    }


def _run_arm4_rl_then_heavy_unguarded_sft(
    runtime,
    dataset: MixedDatasetBundle,
    config: PipelineConfig,
    *,
    seed: int,
    frozen_lm_nll: float,
) -> dict[str, object]:
    started = perf_counter()
    counter = ForwardCallCounter(runtime.model)
    half_rl = config.total_budget // 2
    half_sft = config.total_budget - half_rl
    backbone = StandardRLBackbone(
        algo=config.rl_algo,
        draws=config.rl_draws,
        prompts_per_rollout=config.rl_prompts_per_rollout,
        updates_per_rollout=config.rl_updates_per_rollout,
        clip_eps=config.rl_clip_eps,
        kl_beta=config.rl_kl_beta,
        max_new_tokens=config.max_new_tokens,
    )
    try:
        with active_lora_adapter(
            runtime,
            seed=_adapter_seed("arm4_rl_then_heavy_unguarded_sft", seed),
            rank=config.lora_rank,
            alpha=config.lora_alpha,
        ) as params:
            rl_audit = backbone.run(
                runtime,
                params,
                dataset.train_tasks,
                steps=half_rl,
                lr=config.rl_lr,
                weight_decay=config.weight_decay,
                clip_norm=config.clip_norm,
                seed=seed,
            )
            # Unguarded heavy SFT: full standard LR, no replay mix, no LM anchor, no rollback guard!
            sft_audit = run_standard_sft(
                runtime,
                params,
                dataset.train_tasks,
                steps=half_sft,
                lr=config.standard_sft_lr,
                batch_size=config.sft_batch_size,
                weight_decay=0.0,
                clip_norm=config.clip_norm,
                cosine_decay=False,
                seed=seed + 500,
            )
            metrics = evaluate_three_axis(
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
    return {
        "seed": int(seed),
        "steps_executed": int(rl_audit["steps_executed"]) + int(sft_audit["steps_executed"]),
        "wall_seconds": float(perf_counter() - started),
        "grad_forward_calls": int(grad_fwds),
        "total_forward_calls": int(total_fwds),
        "max_rollback_weight_drift": 0.0,
        "metrics": metrics,
        "train_audit": {
            "phase1_rl_steps": int(rl_audit["steps_executed"]),
            "phase1_rl_algo": rl_audit["algo"],
            "phase1_rl_mean_reward": rl_audit["mean_rollout_reward"],
            "phase2_heavy_sft_steps": int(sft_audit["steps_executed"]),
            "phase2_heavy_sft_lr": config.standard_sft_lr,
            "phase2_heavy_sft_final_loss": sft_audit["final_loss"],
            "replay_mix_enabled": False,
            "lm_anchor_enabled": False,
            "rollback_guard_enabled": False,
        },
    }


def _aggregate_arm(seed_runs: list[dict[str, object]]) -> dict[str, object]:
    metric_keys = tuple(METRIC_HIGHER_IS_BETTER.keys())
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
    out: dict[str, object] = {
        "metrics": summary_metrics,
        "cost": cost_summary,
    }
    if seed_runs and "stage_trajectory" in seed_runs[0]:
        stages_summary: dict[str, dict[str, dict[str, float]]] = {}
        for stage_key in ("post_stage2", "post_stage3", "post_stage4"):
            stages_summary[stage_key] = {
                k: _mean_std([float(r["stage_trajectory"][stage_key][k]) for r in seed_runs])
                for k in metric_keys
            }
        delta_s4 = {
            k: _mean_std([float(r["stage4_apex_delta"][k]) for r in seed_runs])
            for k in metric_keys
        }
        delta_s3 = {
            k: _mean_std([float(r["stage3_over_stage2_delta"][k]) for r in seed_runs])
            for k in metric_keys
        }
        out["stage_trajectory_summary"] = stages_summary
        out["stage3_over_stage2_delta_summary"] = delta_s3
        out["stage4_apex_delta_summary"] = delta_s4
    return out


def _compare_metric(
    ours_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    higher_is_better: bool,
    tie_tol: float = 1e-6,
) -> dict[str, object]:
    wins = ties = losses = 0
    deltas: list[float] = []
    for o, b in zip(ours_vals, base_vals, strict=True):
        diff = float(o) - float(b)
        deltas.append(diff)
        signed = diff if higher_is_better else -diff
        if abs(signed) <= tie_tol:
            ties += 1
        elif signed > 0.0:
            wins += 1
        else:
            losses += 1
    return {
        "higher_is_better": higher_is_better,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_delta": float(mean(deltas)) if deltas else 0.0,
        "per_seed_deltas": deltas,
    }


def build_litmus_verdicts(per_arm_runs: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    """Honest, unvarnished wins/ties/losses and mean_delta of arm5 vs every baseline across all 3 axes."""
    ours = per_arm_runs["arm5_staged_apex_ours"]
    comparisons: dict[str, dict[str, object]] = {}

    for base_name in COMPARED_BASELINES:
        base = per_arm_runs[base_name]
        axis1 = {
            m: _compare_metric(
                [float(r["metrics"][m]) for r in ours],
                [float(r["metrics"][m]) for r in base],
                higher_is_better=METRIC_HIGHER_IS_BETTER[m],
            )
            for m in ("id_pass_at_1", "id_pass_at_4", "id_gold_prob", "id_test_nll")
        }
        axis2 = {
            m: _compare_metric(
                [float(r["metrics"][m]) for r in ours],
                [float(r["metrics"][m]) for r in base],
                higher_is_better=METRIC_HIGHER_IS_BETTER[m],
            )
            for m in ("ood_c_pass_at_1", "ood_c_gold_prob", "ood_c_nll", "lm_test_nll", "delta_lm_nll")
        }
        axis3 = {
            "steps_executed": _compare_metric(
                [float(r["steps_executed"]) for r in ours],
                [float(r["steps_executed"]) for r in base],
                higher_is_better=False,
            ),
            "wall_seconds": _compare_metric(
                [float(r["wall_seconds"]) for r in ours],
                [float(r["wall_seconds"]) for r in base],
                higher_is_better=False,
            ),
            "grad_forward_calls": _compare_metric(
                [float(r["grad_forward_calls"]) for r in ours],
                [float(r["grad_forward_calls"]) for r in base],
                higher_is_better=False,
            ),
        }
        # Summarize wins/ties/losses across primary headline metrics on Axis 1 & Axis 2.
        a1_wins = sum(int(v["wins"]) for v in axis1.values())
        a1_ties = sum(int(v["ties"]) for v in axis1.values())
        a1_losses = sum(int(v["losses"]) for v in axis1.values())
        a2_wins = sum(int(v["wins"]) for v in axis2.values())
        a2_ties = sum(int(v["ties"]) for v in axis2.values())
        a2_losses = sum(int(v["losses"]) for v in axis2.values())

        comparisons[f"arm5_vs_{base_name}"] = {
            "axis1_capability_ceiling": axis1,
            "axis2_ood_and_lm_preservation": axis2,
            "axis3_cost": axis3,
            "axis1_seed_metric_tally": {"wins": a1_wins, "ties": a1_ties, "losses": a1_losses},
            "axis2_seed_metric_tally": {"wins": a2_wins, "ties": a2_ties, "losses": a2_losses},
        }

    # Honest Stage 4 apex verdict: did the last tiny dose of SFT genuinely improve post_stage3?
    s4_deltas = {
        m: [float(r["stage4_apex_delta"][m]) for r in ours]
        for m in METRIC_HIGHER_IS_BETTER
    }
    s4_verdict: dict[str, object] = {}
    for m, vals in s4_deltas.items():
        hib = METRIC_HIGHER_IS_BETTER[m]
        mu = float(mean(vals)) if vals else 0.0
        signed = mu if hib else -mu
        direction = "improved" if signed > 1e-6 else ("regressed" if signed < -1e-6 else "flat")
        s4_verdict[m] = {
            "mean_delta": mu,
            "per_seed": vals,
            "direction": direction,
        }

    return {
        "pairwise_vs_arm5": comparisons,
        "stage4_micro_sft_apex_verdict": s4_verdict,
    }


def run_six_arm_benchmark_with_runtime(
    runtime,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    config: PipelineConfig | None = None,
    quick: bool = False,
    verbose: bool = True,
) -> dict[str, object]:
    """Run all 6 matched-budget arms across all seeds on the provided runtime (real Qwen or CPU mock)."""
    bench_t0 = perf_counter()
    cfg = config if config is not None else PipelineConfig(total_budget=10 if quick else 40)
    dataset = MixedDatasetBuilder(anchor_ratio=cfg.anchor_ratio, quick=quick).build()
    pipeline = StagedApexPipeline(cfg)

    per_arm_runs: dict[str, list[dict[str, object]]] = {arm: [] for arm in ARM_NAMES}
    pristine_checks: list[dict[str, object]] = []

    for seed in seeds:
        if verbose:
            print(f"[staged_apex] === Seed {seed} ===", flush=True)
        arm0 = _run_arm0_frozen(runtime, dataset, cfg, seed=seed)
        per_arm_runs["arm0_frozen"].append(arm0)
        frozen_lm_nll = float(arm0["metrics"]["lm_test_nll"])
        if verbose:
            m = arm0["metrics"]
            print(
                f"  arm0_frozen: ID P@1={m['id_pass_at_1']:.3f} P@4={m['id_pass_at_4']:.3f} "
                f"NLL={m['id_test_nll']:.3f} | OOD P@1={m['ood_c_pass_at_1']:.3f} LM={m['lm_test_nll']:.3f}",
                flush=True,
            )

        arm_runners = (
            ("arm1_pure_sft", lambda: _run_arm1_pure_sft(runtime, dataset, cfg, seed=seed, frozen_lm_nll=frozen_lm_nll)),
            ("arm2_pure_standard_rl", lambda: _run_arm2_pure_standard_rl(runtime, dataset, cfg, seed=seed, frozen_lm_nll=frozen_lm_nll)),
            ("arm3_classic_sft_then_rl", lambda: _run_arm3_classic_sft_then_rl(runtime, dataset, cfg, seed=seed, frozen_lm_nll=frozen_lm_nll)),
            ("arm4_rl_then_heavy_unguarded_sft", lambda: _run_arm4_rl_then_heavy_unguarded_sft(runtime, dataset, cfg, seed=seed, frozen_lm_nll=frozen_lm_nll)),
            ("arm5_staged_apex_ours", lambda: pipeline.run(runtime, dataset, seed=seed, adapter_seed=_adapter_seed("arm5_staged_apex_ours", seed), frozen_lm_nll=frozen_lm_nll)),
        )
        for arm_name, fn in arm_runners:
            res = fn()
            per_arm_runs[arm_name].append(res)
            pristine_checks.append(
                {"seed": int(seed), "arm": arm_name, "pristine": runtime.assert_pristine()}
            )
            if verbose:
                m = res["metrics"]
                extra = ""
                if arm_name == "arm5_staged_apex_ours":
                    d4 = res["stage4_apex_delta"]
                    extra = (
                        f" | dS4(ID_P1={d4['id_pass_at_1']:+.3f}, ID_NLL={d4['id_test_nll']:+.3f}, "
                        f"OOD_P1={d4['ood_c_pass_at_1']:+.3f}, dLM={d4['delta_lm_nll']:+.3f})"
                    )
                print(
                    f"  {arm_name}: steps={res['steps_executed']} wall={res['wall_seconds']:.1f}s "
                    f"ID P@1={m['id_pass_at_1']:.3f} P@4={m['id_pass_at_4']:.3f} NLL={m['id_test_nll']:.3f} "
                    f"| OOD P@1={m['ood_c_pass_at_1']:.3f} dLM={m['delta_lm_nll']:+.4f} "
                    f"drift={res['max_rollback_weight_drift']:.1e}{extra}",
                    flush=True,
                )

    arm_summaries = {arm: _aggregate_arm(per_arm_runs[arm]) for arm in ARM_NAMES}
    litmus_verdicts = build_litmus_verdicts(per_arm_runs)
    max_global_drift = max(
        float(r["max_rollback_weight_drift"])
        for runs in per_arm_runs.values()
        for r in runs
    )

    return {
        "schema_version": "staged_apex_pipeline.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "quick" if quick else "formal",
        "seeds": [int(s) for s in seeds],
        "device": str(runtime.device),
        "dtype": str(runtime.dtype),
        "model_identity": getattr(runtime, "identity", {}),
        "config": asdict(cfg),
        "budget_allocation": asdict(pipeline.budgets),
        "dataset_audit": {
            "anchor_ratio": dataset.anchor_ratio,
            "overlap_audit": dataset.overlap_audit,
            "split_manifest": dataset.split_manifest,
        },
        "arm_names": list(ARM_NAMES),
        "arm_summaries": arm_summaries,
        "per_arm_seed_runs": per_arm_runs,
        "litmus_verdicts": litmus_verdicts,
        "max_global_rollback_weight_drift": float(max_global_drift),
        "pristine_checks_passed": len(pristine_checks),
        "total_benchmark_wall_seconds": float(perf_counter() - bench_t0),
    }


def run_formal_benchmark(
    *,
    output_path: str = "runs/staged_apex_pipeline/results.json",
    device: str = "mps",
    dtype: str = "float32",
    seeds: Sequence[int] = (0, 1, 2),
    total_budget: int = 40,
    rl_algo: str = "cispo",
    quick: bool = False,
    formal: bool = True,
    model_path: str | None = None,
    verbose: bool = True,
) -> tuple[dict[str, object], str]:
    """Load real Qwen/Qwen3.5-0.8B under unified MODEL_LOCK, run 6-arm benchmark, and atomically publish JSON."""
    destination = validate_output(output_path, formal=formal, root=ROOT)
    baseline = capture_integrity_baseline(root=ROOT)

    cfg = PipelineConfig(
        total_budget=int(total_budget),
        rl_algo=rl_algo,
        warmup_prompts=6 if quick else 12,
    )

    with file_lock(MODEL_LOCK):
        if verbose:
            print(f"[staged_apex] Acquired MODEL_LOCK ({MODEL_LOCK}); loading Qwen/Qwen3.5-0.8B on {device} ({dtype})...", flush=True)
        runtime = QwenRuntime.load(model_path=model_path, device=device, dtype=dtype, top_blocks=4)
        runtime.assert_pristine(deep=True)
        result = run_six_arm_benchmark_with_runtime(
            runtime,
            seeds=seeds,
            config=cfg,
            quick=quick,
            verbose=verbose,
        )
        final_pristine = runtime.assert_pristine(deep=True)

    integrity_checks = assert_integrity_unchanged(baseline, root=ROOT)
    result["final_deep_pristine_check"] = final_pristine
    result["integrity_provenance"] = {
        "sealed_23_runs_verified": True,
        "sealed_23_run_count": len(baseline["sealed_23_runs"]),
        "locked_77_source_count": len(baseline["locked_77_sources"]),
        "fixed_4_corpus_doc_count": len(baseline["fixed_4_corpus_docs"]),
        "integrity_checks_unchanged": integrity_checks,
        "model_lock_path": str(MODEL_LOCK),
    }

    written = publish_result(
        output_path,
        destination,
        result,
        formal=formal,
        baseline=baseline,
        root=ROOT,
    )
    digest = hashlib.sha256(written.read_bytes()).hexdigest()
    return result, digest
