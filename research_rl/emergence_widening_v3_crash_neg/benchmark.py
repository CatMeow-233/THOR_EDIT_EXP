"""Item #38 Benchmark: Mixed Growth + Anti-Overfit Co-Training Improved via Real Crash-Negative Data.

Real Qwen/Qwen3.5-0.8B (MPS FP32, 3 seeds [0, 1, 2]) 5-Arm Equal-Parameter (442,368 params) Litmus:
  1. arm0_static_wide_442k             (equal-param static wide baseline)
  2. arm1_widening_only_conflict       (zero-overhead grad-conflict progressive widening, r=2 -> 12)
  3. arm2_joint_co_train_no_crash_neg  (clean ablation: joint co-trained J_theta WITHOUT CrashNegativeBuffer / repulsion)
  4. arm3_crash_neg_joint_soft         (hero 1: multi-round crash-negative J_theta + split protection gate, soft control)
  5. arm4_crash_neg_joint_hard_prune   (hero 2: hero 1 + hard zeroing DeltaW_{l,j} -> 0 on top overfit mature channels)

Key Engineering Guarantees:
  - Strictly zero leakage: Stage 1 (Round 0 -> Round 1 -> Round 2) touches ONLY meta_train / meta_val / meta_lm.
  - Zero E_psi overhead: drops Item #34's negative-Spearman E_psi (-0.457) in favor of zero-overhead grad_conflict (+0.171).
  - Low-constant efficiency: Stage 2 freezes J_theta (<1ms CPU forward), aligns eval_val frequency with arm0,
    and reuses rolling training-batch NLL/confidence (zero extra forward passes -> <15% wall overhead vs arm0).
  - Exact zero-shock widening (<1e-4) and exact 0.0-drift best-val guardrail rollback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from statistics import mean, stdev
from time import perf_counter
from typing import Any, Callable, Sequence

import torch
from torch.nn import functional as F

from research_rl.emergence_widening_v2.anti_overfit_net import BestValGuardrail
from research_rl.emergence_widening_v2.datasets import (
    EmergenceDatasetBundleV2,
    EmergenceTaskV2,
    build_emergence_dataset_v2,
    verify_task_answer,
)
from research_rl.emergence_widening_v2.emergence_predictor import grad_conflict_heuristic_scores

from .crash_buffer import (
    CRASH_TYPES,
    CrashEventRecord,
    CrashNegativeBuffer,
    CrashThresholds,
    SafePositiveBuffer,
    SafeTransitionRecord,
    classify_window_outcome,
)
from .guards import assert_zero_hooks, verify_zero_overlap_splits
from .joint_controller import (
    ACTION_DIM,
    ACTION_NAMES,
    JOINT_FEATURE_DIM,
    JOINT_FEATURE_NAMES,
    CrashRepulsionTrainer,
    JointControl,
    JointGrowthRegulator,
    ProtectedExpandableSystem,
    build_joint_growth_features,
    joint_controls_to_norm,
    norm_to_joint_controls,
    summarize_joint_trajectory,
)

ARM_NAMES: tuple[str, ...] = (
    "arm0_static_wide_442k",
    "arm1_widening_only_conflict",
    "arm2_joint_co_train_no_crash_neg",
    "arm3_crash_neg_joint_soft",
    "arm4_crash_neg_joint_hard_prune",
)

PARITY_ARMS: tuple[str, ...] = ARM_NAMES

# Item #34 sealed reference metrics for honest side-by-side comparison
ITEM34_REFERENCE: dict[str, dict[str, float | int]] = {
    "arm0_static_wide_442k": {
        "heldout_test_nll": 1.1478513081868489,
        "train_wall_seconds": 125.46780191633358,
        "total_rollback_events": 0,
    },
    "arm3_e_psi_widening_only": {
        "heldout_test_nll": 1.1296957731246948,
        "delta_lm_nll": 0.004538969794104141,
        "train_wall_seconds": 131.2,
        "total_rollback_events": 0,
    },
    "arm4_static_wide_a_omega_only": {
        "heldout_test_nll": 1.1366424957911174,
        "train_wall_seconds": 226.3,
        "total_rollback_events": 7,
    },
    "arm5_dual_neural_e_psi_plus_a_omega": {
        "heldout_test_nll": 1.1582104365030925,
        "train_wall_seconds": 248.7,
        "overhead_pct_vs_arm0": 98.218,
        "total_rollback_events": 11,
        "dual_synergy_interaction_nll": 0.03972347577412916,
    },
}

# 4 unseen EN/ZH prose excerpts strictly disjoint from lm_test and the 4 locked corpus docs,
# used ONLY in Stage 1 meta-trajectories to detect lm_forgetting_crash with zero lm_test leakage.
_META_LM_EXCERPTS: tuple[tuple[str, str], ...] = (
    (
        "ewv3_meta_lm_en_01",
        "Alpine glaciers grind bedrock into fine mineral flour that turns meltwater lakes luminous turquoise during late summer thaws.",
    ),
    (
        "ewv3_meta_lm_en_02",
        "Coral polyps secrete aragonite skeletons over centuries, building wave-breaking carbonate reefs that shelter dense coastal marine ecosystems.",
    ),
    (
        "ewv3_meta_lm_zh_01",
        "高纬度夜空中的极光源自太阳风带电粒子沿地磁力线沉降，与高层大气中的氧氮原子碰撞释放出绚丽辉光。",
    ),
    (
        "ewv3_meta_lm_zh_02",
        "毛竹地下茎网络在春季迅速输送水分与养分，使新笋在数周内拔节生长至十余米高并形成致密纤维管壁。",
    ),
)


def build_meta_lm_tasks(*, quick: bool = False) -> tuple[EmergenceTaskV2, ...]:
    """Build strictly disjoint meta_lm tasks for Stage 1 lm_forgetting_crash detection (zero lm_test leakage)."""
    count = 2 if quick else len(_META_LM_EXCERPTS)
    return tuple(
        EmergenceTaskV2(
            id=label,
            domain="meta_lm",
            split="meta_lm",
            prompt=text,
            answer="",
            answer_style="lm",
            content=f"ewv3_meta_lm:{text}",
            source="Disjoint EN/ZH natural prose strictly reserved for Stage 1 meta-training LM forgetting detection.",
            kind="lm",
        )
        for label, text in _META_LM_EXCERPTS[:count]
    )


@dataclass(frozen=True)
class BenchmarkConfigV3:
    """Configuration for Item #38 5-arm equal-parameter benchmark + multi-round crash-negative co-training."""

    num_layers: int = 8
    r_init: int = 2
    r_static_wide: int = 12
    r_max: int = 24
    alpha: float = 1.0
    total_steps: int = 160
    growth_steps: tuple[int, ...] = (32, 64, 96, 128)
    split_per_event: int = 20
    eval_checkpoints: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 112, 128, 144, 160)
    protection_horizon: int = 32
    batch_size: int = 4
    eval_batch_size: int = 24
    train_probe_size: int = 24
    lr: float = 2.0e-3
    min_lr_ratio: float = 0.15
    warmup_steps: int = 8
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    epsilon_scale: float = 0.05
    # Stage 1 multi-round mixed-growth co-training & crash harvesting (meta_train / meta_val / meta_lm ONLY)
    meta_total_steps: int = 64
    meta_growth_steps: tuple[int, ...] = (16, 32, 48)
    meta_split_per_event: int = 16
    meta_window_steps: int = 8
    meta_protection_horizon: int = 16
    meta_harvest_seeds: tuple[int, ...] = (201, 203)
    meta_eval_seed: int = 202
    meta_probe_steps: tuple[int, ...] = (16, 32, 48)
    round0_explore_std: float = 0.16
    round1_explore_std: float = 0.06
    # Crash-repulsion trainer hyperparameters
    controller_train_epochs: int = 120
    controller_lr: float = 3.0e-3
    controller_weight_decay: float = 1.5e-2
    lambda_crash: float = 1.25
    crash_margin: float = 0.65
    lambda_pair: float = 0.60
    pair_margin: float = 0.30
    # Objective crash thresholds & guardrail parameters
    val_spike_redline: float = 0.025
    lm_forgetting_redline: float = 0.025
    post_split_val_stall: float = -0.002
    post_split_lr_damp_choke: float = 0.72
    post_split_p_drop_choke: float = 0.18
    post_split_prot_gate_low: float = 0.45
    safe_val_improve_threshold: float = -0.012
    meta_guardrail_rebound_redline: float = 0.045
    eval_guardrail_rebound_redline: float = 0.055
    guardrail_patience_windows: int = 2
    max_new_tokens: int = 8
    lm_max_tokens: int = 128

    def crash_thresholds(self) -> CrashThresholds:
        return CrashThresholds(
            val_spike_redline=self.val_spike_redline,
            lm_forgetting_redline=self.lm_forgetting_redline,
            post_split_val_stall=self.post_split_val_stall,
            post_split_lr_damp_choke=self.post_split_lr_damp_choke,
            post_split_p_drop_choke=self.post_split_p_drop_choke,
            post_split_prot_gate_low=self.post_split_prot_gate_low,
            safe_val_improve_threshold=self.safe_val_improve_threshold,
        )

    @classmethod
    def quick_preset(cls, *, num_layers: int = 8) -> "BenchmarkConfigV3":
        return cls(
            num_layers=num_layers,
            r_init=2,
            r_static_wide=12,
            r_max=24,
            alpha=1.0,
            total_steps=16,
            growth_steps=(4, 8, 12, 14),
            split_per_event=20,
            eval_checkpoints=(4, 8, 12, 16),
            protection_horizon=4,
            batch_size=2,
            eval_batch_size=8,
            train_probe_size=8,
            lr=2.0e-3,
            warmup_steps=2,
            meta_total_steps=12,
            meta_growth_steps=(4, 8),
            meta_split_per_event=8,
            meta_window_steps=4,
            meta_protection_horizon=4,
            meta_harvest_seeds=(201,),
            meta_eval_seed=202,
            meta_probe_steps=(4, 8),
            round0_explore_std=0.16,
            round1_explore_std=0.06,
            controller_train_epochs=35,
            max_new_tokens=6,
            lm_max_tokens=48,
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


def _cosine_lr(base_lr: float, step_idx: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if step_idx < warmup_steps:
        return base_lr * float(step_idx + 1) / float(max(warmup_steps, 1))
    denom = max(total_steps - warmup_steps, 1)
    progress = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _encode_tasks(runtime: Any, tasks: Sequence[EmergenceTaskV2]) -> list[tuple[list[int], list[int]]]:
    return [(runtime.encode_prompt(t.prompt), runtime.encode_completion(t.answer)) for t in tasks]


def _make_batch_schedule(
    encoded: Sequence[tuple[list[int], list[int]]],
    *,
    num_steps: int,
    batch_size: int,
    seed: int,
) -> list[list[tuple[list[int], list[int]]]]:
    """Deterministic per-seed mini-batch schedule shared identically across all 5 arms."""
    n = len(encoded)
    if n == 0:
        raise ValueError("Cannot build batch schedule on empty dataset")
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 7919 + 17)
    pool: list[int] = []
    batches: list[list[tuple[list[int], list[int]]]] = []
    for _ in range(num_steps):
        while len(pool) < batch_size:
            perm = torch.randperm(n, generator=gen).tolist()
            pool.extend(perm)
        idxs = pool[:batch_size]
        del pool[:batch_size]
        batches.append([encoded[i] for i in idxs])
    return batches


def _teacher_forcing_loss_and_stats(
    runtime: Any,
    batch: Sequence[tuple[list[int], list[int]]],
) -> tuple[torch.Tensor, float, float]:
    """Compute teacher-forcing loss plus detached (train_nll, confidence_sharpness) in ONE pass."""
    logprobs = runtime.teacher_forcing_batch(batch)
    cat_lp = torch.cat(logprobs)
    loss = -cat_lp.mean()
    with torch.no_grad():
        det_lp = cat_lp.detach().float()
        nll = float(-det_lp.mean().item())
        sharp = float(det_lp.clamp(min=-20.0, max=0.0).exp().mean().item())
    return loss, nll, sharp


def _teacher_forcing_loss(runtime: Any, batch: Sequence[tuple[list[int], list[int]]]) -> torch.Tensor:
    logprobs = runtime.teacher_forcing_batch(batch)
    return -torch.cat(logprobs).mean()


@torch.no_grad()
def _eval_nll(
    runtime: Any,
    encoded: Sequence[tuple[list[int], list[int]]],
    *,
    batch_size: int = 24,
) -> float:
    lps: list[torch.Tensor] = []
    for i in range(0, len(encoded), batch_size):
        lps.extend(runtime.teacher_forcing_batch(encoded[i : i + batch_size]))
    cat_lp = torch.cat(lps).float()
    nll = float(-cat_lp.mean().item())
    _sync(runtime.device)
    return nll


@torch.no_grad()
def _eval_lm_nll(
    runtime: Any,
    lm_tasks: Sequence[EmergenceTaskV2],
    *,
    max_tokens: int = 128,
) -> float:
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
    _sync(runtime.device)
    return (total_nll / float(total_tokens)) if total_tokens > 0 else 0.0


@torch.no_grad()
def _eval_pass_at_1(
    runtime: Any,
    tasks: Sequence[EmergenceTaskV2],
    *,
    max_new_tokens: int = 8,
    chunk_size: int = 24,
) -> tuple[float, int, float]:
    correct = 0
    format_ok = 0
    for start in range(0, len(tasks), chunk_size):
        chunk = tasks[start : start + chunk_size]
        gens = runtime.generate(
            [t.prompt for t in chunk],
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_cache=True,
        )
        _sync(runtime.device)
        for task, gen in zip(chunk, gens, strict=True):
            res = verify_task_answer(task, gen.text)
            if res["correct"]:
                correct += 1
            if res["format_ok"]:
                format_ok += 1
    total = max(len(tasks), 1)
    return float(correct) / float(total), correct, float(format_ok) / float(total)


def _snapshot_adamw(
    optimizer: torch.optim.Optimizer,
    params: Sequence[torch.nn.Parameter],
) -> list[dict[str, Any]]:
    snap: list[dict[str, Any]] = []
    for p in params:
        st = optimizer.state.get(p, {})
        copied: dict[str, Any] = {}
        for k, v in st.items():
            copied[k] = v.detach().to("cpu", copy=True) if isinstance(v, torch.Tensor) else v
        snap.append(copied)
    return snap


def _build_per_layer_adamw_from_snapshot(
    system: ProtectedExpandableSystem,
    opt_snap: Sequence[dict[str, Any]],
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    opt = system.build_per_layer_optimizer(lr=lr, weight_decay=weight_decay)
    for p, st in zip(system.parameters(), opt_snap, strict=True):
        if st:
            restored: dict[str, Any] = {}
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    target_dev = p.device if v.ndim > 0 else torch.device("cpu")
                    restored[k] = v.to(device=target_dev, copy=True)
                else:
                    restored[k] = v
            opt.state[p] = restored
    return opt


def _counterfactual_mixed_actions(num_layers: int, *, seed: int) -> list[tuple[str, JointControl]]:
    """4 contrasting mixed-growth candidate actions probed on real meta-trajectories to harvest crashes & safes."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 197 + 13)
    jitter = (torch.rand(num_layers, ACTION_DIM, generator=gen) - 0.5) * 0.04

    def _make(
        label: str,
        p_vals: list[float],
        lam_vals: list[float],
        lr_vals: list[float],
        prot_vals: list[float],
        prune_vals: list[float],
    ) -> tuple[str, JointControl]:
        norm = joint_controls_to_norm(p_vals, lam_vals, lr_vals, prot_vals, prune_vals)
        norm = (norm + jitter).clamp(0.02, 0.98)
        return label, norm_to_joint_controls(norm)

    half = max(1, num_layers // 2)
    return [
        # 1. Post-split protected release (high split protection, high lr_damp, gentle reg)
        _make(
            "post_split_protected_release",
            [0.04] * num_layers,
            [0.008] * num_layers,
            [0.95] * num_layers,
            [0.92] * num_layers,
            [0.02] * num_layers,
        ),
        # 2. Heavy brake choke (reproduces Item #34 arm5 failure mode: low lr_damp, high p_drop, low protection)
        _make(
            "choke_heavy_brake",
            [0.27] * num_layers,
            [0.072] * num_layers,
            [0.45] * num_layers,
            [0.10] * num_layers,
            [0.03] * num_layers,
        ),
        # 3. Unregularized loose (risks val spikes / LM forgetting at wide width)
        _make(
            "loose_unregularized",
            [0.01] * num_layers,
            [0.001] * num_layers,
            [0.99] * num_layers,
            [0.20] * num_layers,
            [0.01] * num_layers,
        ),
        # 4. Depth-graded balanced guard with moderate pruning & high split protection
        _make(
            "balanced_protected_guard",
            [0.05 if l < half else 0.14 for l in range(num_layers)],
            [0.010 if l < half else 0.028 for l in range(num_layers)],
            [0.92 if l < half else 0.80 for l in range(num_layers)],
            [0.88] * num_layers,
            [0.04 if l < half else 0.14 for l in range(num_layers)],
        ),
    ]


def _run_meta_growth_trajectory(
    runtime: Any,
    *,
    controller: JointGrowthRegulator,
    meta_train_enc: Sequence[tuple[list[int], list[int]]],
    meta_val_enc: Sequence[tuple[list[int], list[int]]],
    meta_lm_tasks: Sequence[EmergenceTaskV2],
    config: BenchmarkConfigV3,
    meta_seed: int,
    round_idx: int,
    explore_std: float,
    run_counterfactual_probes: bool,
    crash_buffer: CrashNegativeBuffer | None,
    safe_buffer: SafePositiveBuffer | None,
    record_all_to_safe_awr: bool = False,
) -> dict[str, Any]:
    """Run one real mixed-growth + JointGrowthRegulator trajectory on meta_train/meta_val/meta_lm ONLY."""
    thresholds = config.crash_thresholds()
    system = ProtectedExpandableSystem(
        runtime.model,
        num_layers=config.num_layers,
        r_init=config.r_init,
        r_max=config.r_max,
        alpha=config.alpha,
        protection_horizon=config.meta_protection_horizon,
        seed=int(meta_seed) * 53 + 11,
    )
    schedule = _make_batch_schedule(
        meta_train_enc,
        num_steps=config.meta_total_steps + config.meta_window_steps + 4,
        batch_size=config.batch_size,
        seed=int(meta_seed) * 163 + 23,
    )
    probe_schedule = _make_batch_schedule(
        meta_train_enc,
        num_steps=len(config.meta_growth_steps) * 2 + 4,
        batch_size=config.batch_size,
        seed=int(meta_seed) * 251 + 31,
    )
    explore_gen = torch.Generator(device="cpu").manual_seed(int(meta_seed) * 919 + int(round_idx) * 37 + 5)

    guardrail = BestValGuardrail(
        rebound_redline=config.meta_guardrail_rebound_redline,
        patience_windows=config.guardrail_patience_windows,
        enable_mid_rollback=True,
    )

    on_policy_windows = 0
    on_policy_crashes = 0
    on_policy_crash_types = {ct: 0 for ct in CRASH_TYPES}
    probe_windows = 0
    probe_crashes = 0
    probe_crash_types = {ct: 0 for ct in CRASH_TYPES}
    probe_cursor = 0

    with system.attached():
        optimizer = system.build_per_layer_optimizer(lr=config.lr, weight_decay=config.weight_decay)
        system.set_current_step(0)
        with system.eval_mode(capture_eval_z=True):
            val_prev = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
            lm_prev = _eval_lm_nll(runtime, meta_lm_tasks, max_tokens=config.lm_max_tokens)
        guardrail.reset_for_new_width(step=0, val_nll=val_prev, system=system)
        system.mark_window_start()

        # Initial feature & control at step 0
        init_train_nll = val_prev
        init_gap = 0.0
        prev_gap: float | None = None
        prev_feats = build_joint_growth_features(
            train_nll=init_train_nll,
            val_nll=val_prev,
            prev_gap=prev_gap,
            best_val_nll=guardrail.best_val_nll,
            step=0,
            total_steps=config.meta_total_steps,
            confidence_sharpness=0.25,
            layer_telemetry=system.collect_joint_telemetry(current_step=0),
        )
        cur_ctrl = controller.predict_control(prev_feats, explore_std=explore_std, generator=explore_gen)
        window_just_split = False
        window_train_nlls: list[float] = []
        window_sharps: list[float] = []

        for step in range(1, config.meta_total_steps + 1):
            system.set_current_step(step)
            base_lr = _cosine_lr(
                config.lr,
                step - 1,
                config.meta_total_steps,
                min(config.warmup_steps, max(1, config.meta_total_steps // 10)),
                config.min_lr_ratio,
            )
            system.apply_joint_controls(
                p_drops=cur_ctrl.p_drop,
                split_protection_gates=cur_ctrl.split_protection_gate,
            )
            with system.train_mode():
                optimizer.zero_grad(set_to_none=True)
                tf_loss, step_nll, step_sharp = _teacher_forcing_loss_and_stats(runtime, schedule[step - 1])
                loss = tf_loss + system.protected_l2_sp_loss(cur_ctrl.lambda_anchor, current_step=step)
                loss.backward()
                system.record_layer_grad_norms()
                torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                system.step_with_protected_lr_damp(
                    optimizer,
                    base_lr=base_lr,
                    lr_damps=cur_ctrl.lr_damp,
                    current_step=step,
                )
            window_train_nlls.append(step_nll)
            window_sharps.append(step_sharp)

            if step % config.meta_window_steps == 0:
                with system.eval_mode(capture_eval_z=True):
                    val_raw = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
                    lm_now = _eval_lm_nll(runtime, meta_lm_tasks, max_tokens=config.lm_max_tokens)
                train_win_nll = float(mean(window_train_nlls)) if window_train_nlls else val_raw
                sharp_win = float(mean(window_sharps)) if window_sharps else 0.25
                window_train_nlls.clear()
                window_sharps.clear()

                guard_res = guardrail.observe(step=step, val_nll=val_raw, system=system, optimizer=optimizer)
                triggered_rb = guard_res["action"] == "rollback"
                val_after = float(guard_res["restored_val_nll"]) if triggered_rb else val_raw

                cur_gap = float(val_raw - train_win_nll)
                delta_val = float(val_raw - val_prev)
                delta_gap = float(cur_gap - (0.0 if prev_gap is None else prev_gap))
                delta_lm = float(lm_now - lm_prev)

                cls = classify_window_outcome(
                    delta_val_nll=delta_val,
                    delta_gap=delta_gap,
                    delta_lm_nll=delta_lm,
                    triggered_rollback=triggered_rb,
                    just_split=window_just_split,
                    mean_p_drop=float(mean(cur_ctrl.p_drop)),
                    mean_lr_damp=float(mean(cur_ctrl.lr_damp)),
                    mean_split_prot_gate=float(mean(cur_ctrl.split_protection_gate)),
                    thresholds=thresholds,
                )
                on_policy_windows += 1
                if cls["is_crash"]:
                    on_policy_crashes += 1
                    for ct in cls["crash_types"]:
                        on_policy_crash_types[ct] += 1
                    if crash_buffer is not None:
                        crash_buffer.add(
                            CrashEventRecord(
                                state_features=prev_feats,
                                action_norm=cur_ctrl.action_norm,
                                crash_types=cls["crash_types"],
                                severity_weight=cls["severity_weight"],
                                delta_val_nll=delta_val,
                                delta_lm_nll=delta_lm,
                                delta_gap=delta_gap,
                                triggered_rollback=triggered_rb,
                                just_split=window_just_split,
                                round_idx=round_idx,
                                step=step,
                                seed=meta_seed,
                                label="on_policy",
                            )
                        )
                    if record_all_to_safe_awr and safe_buffer is not None:
                        safe_buffer.add_strict(
                            SafeTransitionRecord(
                                state_features=prev_feats,
                                action_norm=cur_ctrl.action_norm,
                                realized_utility=cls["realized_utility"],
                                delta_val_nll=delta_val,
                                delta_lm_nll=delta_lm,
                                delta_gap=delta_gap,
                                just_split=window_just_split,
                                round_idx=round_idx,
                                step=step,
                                seed=meta_seed,
                                label="on_policy_awr_all",
                            )
                        )
                else:
                    if safe_buffer is not None:
                        rec = SafeTransitionRecord(
                            state_features=prev_feats,
                            action_norm=cur_ctrl.action_norm,
                            realized_utility=cls["realized_utility"],
                            delta_val_nll=delta_val,
                            delta_lm_nll=delta_lm,
                            delta_gap=delta_gap,
                            just_split=window_just_split,
                            round_idx=round_idx,
                            step=step,
                            seed=meta_seed,
                            label="on_policy",
                        )
                        if cls["is_safe_positive"] or record_all_to_safe_awr:
                            safe_buffer.add_strict(rec)
                        else:
                            safe_buffer.add_non_crash(rec)

                # Execute zero-shock grad-conflict widening if scheduled at this step
                did_split_now = False
                if step in config.meta_growth_steps:
                    b1 = probe_schedule[probe_cursor]
                    b2 = probe_schedule[probe_cursor + 1]
                    probe_cursor += 2
                    stats = system.extract_neuron_features(
                        lambda b: _teacher_forcing_loss(runtime, b),
                        b1,
                        b2,
                    )
                    conflict_scores = grad_conflict_heuristic_scores(stats.grad_norms, stats.grad_conflicts)
                    selected_ids = system.select_top_k_eligible(
                        stats.neuron_ids,
                        conflict_scores,
                        config.meta_split_per_event,
                        allow_multi_round=True,
                    )
                    system.apply_split_event(
                        selected_ids,
                        conflict_dirs=stats.conflict_dirs,
                        epsilon_scale=config.epsilon_scale,
                        optimizer=optimizer,
                        step=step,
                        fallback_seed=int(meta_seed) * 313 + step,
                    )
                    system.mark_window_start()
                    guardrail.reset_for_new_width(step=step, val_nll=val_after, system=system)
                    did_split_now = True

                # Build fresh post-split (or steady-state) 12-dim features
                new_feats = build_joint_growth_features(
                    train_nll=train_win_nll,
                    val_nll=val_after,
                    prev_gap=prev_gap,
                    best_val_nll=guardrail.best_val_nll,
                    step=step,
                    total_steps=config.meta_total_steps,
                    confidence_sharpness=sharp_win,
                    layer_telemetry=system.collect_joint_telemetry(current_step=step),
                )

                # Counterfactual mixed-growth probes at scheduled split states (Round 0 harvest)
                if run_counterfactual_probes and step in config.meta_probe_steps and step < config.meta_total_steps:
                    base_state = system.snapshot_state()
                    base_opt_snap = _snapshot_adamw(optimizer, system.parameters())
                    rollout_batches = schedule[step : step + config.meta_window_steps]
                    probe_actions = _counterfactual_mixed_actions(
                        config.num_layers,
                        seed=int(meta_seed) * 709 + step,
                    )
                    for p_label, p_ctrl in probe_actions:
                        system.restore_state(base_state)
                        cand_opt = _build_per_layer_adamw_from_snapshot(
                            system,
                            base_opt_snap,
                            lr=base_lr,
                            weight_decay=config.weight_decay,
                        )
                        p_train_nlls: list[float] = []
                        for h_i, rb in enumerate(rollout_batches):
                            h_step = step + h_i + 1
                            system.set_current_step(h_step)
                            lr_h = _cosine_lr(
                                config.lr,
                                h_step - 1,
                                config.meta_total_steps,
                                min(config.warmup_steps, max(1, config.meta_total_steps // 10)),
                                config.min_lr_ratio,
                            )
                            system.apply_joint_controls(
                                p_drops=p_ctrl.p_drop,
                                split_protection_gates=p_ctrl.split_protection_gate,
                            )
                            with system.train_mode():
                                cand_opt.zero_grad(set_to_none=True)
                                r_tf, r_nll, _ = _teacher_forcing_loss_and_stats(runtime, rb)
                                r_loss = r_tf + system.protected_l2_sp_loss(p_ctrl.lambda_anchor, current_step=h_step)
                                r_loss.backward()
                                torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                                system.step_with_protected_lr_damp(
                                    cand_opt,
                                    base_lr=lr_h,
                                    lr_damps=p_ctrl.lr_damp,
                                    current_step=h_step,
                                )
                            p_train_nlls.append(r_nll)

                        with system.eval_mode():
                            p_val_after = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
                            p_lm_after = _eval_lm_nll(runtime, meta_lm_tasks, max_tokens=config.lm_max_tokens)
                        p_train_mean = float(mean(p_train_nlls)) if p_train_nlls else p_val_after
                        p_delta_val = float(p_val_after - val_after)
                        p_delta_gap = float((p_val_after - p_train_mean) - (val_after - train_win_nll))
                        p_delta_lm = float(p_lm_after - lm_now)
                        p_cls = classify_window_outcome(
                            delta_val_nll=p_delta_val,
                            delta_gap=p_delta_gap,
                            delta_lm_nll=p_delta_lm,
                            triggered_rollback=bool(p_val_after > val_after + config.meta_guardrail_rebound_redline),
                            just_split=did_split_now,
                            mean_p_drop=float(mean(p_ctrl.p_drop)),
                            mean_lr_damp=float(mean(p_ctrl.lr_damp)),
                            mean_split_prot_gate=float(mean(p_ctrl.split_protection_gate)),
                            thresholds=thresholds,
                        )
                        probe_windows += 1
                        if p_cls["is_crash"]:
                            probe_crashes += 1
                            for ct in p_cls["crash_types"]:
                                probe_crash_types[ct] += 1
                            if crash_buffer is not None:
                                crash_buffer.add(
                                    CrashEventRecord(
                                        state_features=new_feats,
                                        action_norm=p_ctrl.action_norm,
                                        crash_types=p_cls["crash_types"],
                                        severity_weight=p_cls["severity_weight"],
                                        delta_val_nll=p_delta_val,
                                        delta_lm_nll=p_delta_lm,
                                        delta_gap=p_delta_gap,
                                        triggered_rollback=bool(p_val_after > val_after + config.meta_guardrail_rebound_redline),
                                        just_split=did_split_now,
                                        round_idx=round_idx,
                                        step=step,
                                        seed=meta_seed,
                                        label=f"probe:{p_label}",
                                    )
                                )
                            if record_all_to_safe_awr and safe_buffer is not None:
                                safe_buffer.add_strict(
                                    SafeTransitionRecord(
                                        state_features=new_feats,
                                        action_norm=p_ctrl.action_norm,
                                        realized_utility=p_cls["realized_utility"],
                                        delta_val_nll=p_delta_val,
                                        delta_lm_nll=p_delta_lm,
                                        delta_gap=p_delta_gap,
                                        just_split=did_split_now,
                                        round_idx=round_idx,
                                        step=step,
                                        seed=meta_seed,
                                        label=f"probe_awr_all:{p_label}",
                                    )
                                )
                        else:
                            if safe_buffer is not None:
                                p_rec = SafeTransitionRecord(
                                    state_features=new_feats,
                                    action_norm=p_ctrl.action_norm,
                                    realized_utility=p_cls["realized_utility"],
                                    delta_val_nll=p_delta_val,
                                    delta_lm_nll=p_delta_lm,
                                    delta_gap=p_delta_gap,
                                    just_split=did_split_now,
                                    round_idx=round_idx,
                                    step=step,
                                    seed=meta_seed,
                                    label=f"probe:{p_label}",
                                )
                                if p_cls["is_safe_positive"] or record_all_to_safe_awr:
                                    safe_buffer.add_strict(p_rec)
                                else:
                                    safe_buffer.add_non_crash(p_rec)

                    # Restore exact main trajectory state & optimizer after counterfactual probes
                    system.restore_state(base_state)
                    optimizer = _build_per_layer_adamw_from_snapshot(
                        system,
                        base_opt_snap,
                        lr=base_lr,
                        weight_decay=config.weight_decay,
                    )
                    system.set_current_step(step)

                val_prev = val_after
                lm_prev = lm_now
                prev_gap = float(val_after - train_win_nll)
                prev_feats = new_feats
                window_just_split = did_split_now
                if step < config.meta_total_steps:
                    cur_ctrl = controller.predict_control(new_feats, explore_std=explore_std, generator=explore_gen)

        with system.eval_mode():
            final_meta_val_nll = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
            final_meta_lm_nll = _eval_lm_nll(runtime, meta_lm_tasks, max_tokens=config.lm_max_tokens)

    assert_zero_hooks(runtime.model)
    return {
        "meta_seed": int(meta_seed),
        "round_idx": int(round_idx),
        "on_policy_windows": int(on_policy_windows),
        "on_policy_crashes": int(on_policy_crashes),
        "on_policy_crash_rate": float(on_policy_crashes) / float(max(on_policy_windows, 1)),
        "on_policy_crash_counts_by_type": on_policy_crash_types,
        "probe_windows": int(probe_windows),
        "probe_crashes": int(probe_crashes),
        "probe_crash_counts_by_type": probe_crash_types,
        "rollback_count": len(guardrail.rollback_events),
        "final_meta_val_nll": float(final_meta_val_nll),
        "final_meta_lm_nll": float(final_meta_lm_nll),
    }


def run_multi_round_crash_negative_co_training(
    runtime: Any,
    *,
    dataset: EmergenceDatasetBundleV2,
    meta_lm_tasks: Sequence[EmergenceTaskV2],
    config: BenchmarkConfigV3,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[JointGrowthRegulator, JointGrowthRegulator, dict[str, Any]]:
    """Stage 1: Round 0 -> Round 1 -> Round 2 crash-negative improvement loop + matched no-crash ablation."""
    t0 = perf_counter()
    meta_train_enc = _encode_tasks(runtime, dataset.meta_train)
    meta_val_enc = _encode_tasks(runtime, dataset.meta_val)

    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    crash_buffer = CrashNegativeBuffer()
    safe_buffer = SafePositiveBuffer()

    # Matched ablation buffers (arm2: trained on identical mixed-growth rollouts WITHOUT CrashNegativeBuffer/repulsion)
    ablation_awr_buffer = SafePositiveBuffer()

    torch.manual_seed(101)
    j_theta = JointGrowthRegulator(input_dim=JOINT_FEATURE_DIM, hidden_dim=32, num_heads=4)
    if j_theta.parameter_bytes >= 48 * 1024:
        raise RuntimeError(f"JointGrowthRegulator exceeds 48 KB budget: {j_theta.parameter_bytes} bytes")
    j_theta.eval()

    j_no_crash = j_theta.clone()

    # ---------------- ROUND 0: Initial naive mixed controller + crash harvesting ----------------
    _log("[Stage 1 | Round 0] Running naive mixed-growth trajectories + counterfactual probes to harvest real crashes...")
    r0_harvest_reports: list[dict[str, Any]] = []
    for idx, h_seed in enumerate(config.meta_harvest_seeds):
        rep = _run_meta_growth_trajectory(
            runtime,
            controller=j_theta,
            meta_train_enc=meta_train_enc,
            meta_val_enc=meta_val_enc,
            meta_lm_tasks=meta_lm_tasks,
            config=config,
            meta_seed=h_seed,
            round_idx=0,
            explore_std=config.round0_explore_std,
            run_counterfactual_probes=(idx == 0),
            crash_buffer=crash_buffer,
            safe_buffer=safe_buffer,
        )
        r0_harvest_reports.append(rep)

    # Seed ablation AWR buffer from the exact same Round 0 transitions (all outcomes via standard utility, NO crash repulsion!)
    for rec in safe_buffer.all_non_crash_records:
        ablation_awr_buffer.add_strict(rec)
    for cr in crash_buffer.records:
        # Standard AWR sees all outcomes weighted by scalar utility only — NO crash classification or repulsion!
        util = -(cr.delta_val_nll + 0.35 * max(0.0, cr.delta_gap) + 0.50 * max(0.0, cr.delta_lm_nll))
        ablation_awr_buffer.add_strict(
            SafeTransitionRecord(
                state_features=cr.state_features,
                action_norm=cr.action_norm,
                realized_utility=util,
                delta_val_nll=cr.delta_val_nll,
                delta_lm_nll=cr.delta_lm_nll,
                delta_gap=cr.delta_gap,
                just_split=cr.just_split,
                round_idx=0,
                step=cr.step,
                seed=cr.seed,
                label=f"r0_awr:{cr.label}",
            )
        )

    # Clean unseen meta-eval trajectory for Round 0 (explore_std=0.0, never added to train buffers)
    r0_eval = _run_meta_growth_trajectory(
        runtime,
        controller=j_theta,
        meta_train_enc=meta_train_enc,
        meta_val_enc=meta_val_enc,
        meta_lm_tasks=meta_lm_tasks,
        config=config,
        meta_seed=config.meta_eval_seed,
        round_idx=0,
        explore_std=0.0,
        run_counterfactual_probes=False,
        crash_buffer=None,
        safe_buffer=None,
    )
    r0_dist = crash_buffer.mean_distance_from_policy(j_theta.forward_normalized)
    r0_total_win = r0_eval["on_policy_windows"] + sum(r["on_policy_windows"] for r in r0_harvest_reports)
    r0_total_crash = r0_eval["on_policy_crashes"] + sum(r["on_policy_crashes"] for r in r0_harvest_reports)
    r0_combined_types = {
        ct: r0_eval["on_policy_crash_counts_by_type"][ct]
        + sum(r["on_policy_crash_counts_by_type"][ct] for r in r0_harvest_reports)
        for ct in CRASH_TYPES
    }
    _log(
        f"[Round 0] eval_crash_rate={r0_eval['on_policy_crash_rate']:.3f} "
        f"(combined={r0_total_crash}/{r0_total_win}={r0_total_crash / max(r0_total_win, 1):.3f}), "
        f"crash_buf={len(crash_buffer)} {crash_buffer.counts_by_type()}, "
        f"safe_buf={len(safe_buffer)}, dist_from_crash={r0_dist:.4f}, meta_val={r0_eval['final_meta_val_nll']:.4f}"
    )

    # ---------------- TRAIN J_theta^(1) (Crash-Repulsion) & J_no_crash^(1) (Ablation) ----------------
    trainer = CrashRepulsionTrainer(
        j_theta,
        lr=config.controller_lr,
        weight_decay=config.controller_weight_decay,
        lambda_crash=config.lambda_crash,
        crash_margin=config.crash_margin,
        lambda_pair=config.lambda_pair,
        pair_margin=config.pair_margin,
    )
    r1_fit_audit = trainer.fit(
        safe_buffer,
        crash_buffer,
        use_crash_repulsion=True,
        epochs=config.controller_train_epochs,
        seed=111,
    )

    ablation_trainer = CrashRepulsionTrainer(
        j_no_crash,
        lr=config.controller_lr,
        weight_decay=config.controller_weight_decay,
        lambda_crash=0.0,
        lambda_pair=0.0,
    )
    ablation_r1_fit = ablation_trainer.fit(
        ablation_awr_buffer,
        None,
        use_crash_repulsion=False,
        epochs=config.controller_train_epochs,
        seed=111,
    )

    # ---------------- ROUND 1: Evaluate J_theta^(1) + Harvest Residual Crashes ----------------
    _log("[Stage 1 | Round 1] Verifying crash reduction of J_theta^(1) & harvesting residual crashes...")
    r1_harvest_reports: list[dict[str, Any]] = []
    for h_seed in config.meta_harvest_seeds:
        rep = _run_meta_growth_trajectory(
            runtime,
            controller=j_theta,
            meta_train_enc=meta_train_enc,
            meta_val_enc=meta_val_enc,
            meta_lm_tasks=meta_lm_tasks,
            config=config,
            meta_seed=h_seed,
            round_idx=1,
            explore_std=config.round1_explore_std,
            run_counterfactual_probes=False,
            crash_buffer=crash_buffer,
            safe_buffer=safe_buffer,
        )
        r1_harvest_reports.append(rep)

    # Matched Round 1 rollout for arm2 ablation (identical data budget, zero crash-negative buffer!)
    for h_seed in config.meta_harvest_seeds:
        _run_meta_growth_trajectory(
            runtime,
            controller=j_no_crash,
            meta_train_enc=meta_train_enc,
            meta_val_enc=meta_val_enc,
            meta_lm_tasks=meta_lm_tasks,
            config=config,
            meta_seed=h_seed,
            round_idx=1,
            explore_std=config.round1_explore_std,
            run_counterfactual_probes=False,
            crash_buffer=None,
            safe_buffer=ablation_awr_buffer,
            record_all_to_safe_awr=True,
        )

    r1_eval = _run_meta_growth_trajectory(
        runtime,
        controller=j_theta,
        meta_train_enc=meta_train_enc,
        meta_val_enc=meta_val_enc,
        meta_lm_tasks=meta_lm_tasks,
        config=config,
        meta_seed=config.meta_eval_seed,
        round_idx=1,
        explore_std=0.0,
        run_counterfactual_probes=False,
        crash_buffer=None,
        safe_buffer=None,
    )
    r1_dist = crash_buffer.mean_distance_from_policy(j_theta.forward_normalized)
    r1_total_win = r1_eval["on_policy_windows"] + sum(r["on_policy_windows"] for r in r1_harvest_reports)
    r1_total_crash = r1_eval["on_policy_crashes"] + sum(r["on_policy_crashes"] for r in r1_harvest_reports)
    r1_combined_types = {
        ct: r1_eval["on_policy_crash_counts_by_type"][ct]
        + sum(r["on_policy_crash_counts_by_type"][ct] for r in r1_harvest_reports)
        for ct in CRASH_TYPES
    }
    _log(
        f"[Round 1] eval_crash_rate={r1_eval['on_policy_crash_rate']:.3f} "
        f"(combined={r1_total_crash}/{r1_total_win}={r1_total_crash / max(r1_total_win, 1):.3f}), "
        f"crash_buf={len(crash_buffer)} {crash_buffer.counts_by_type()}, "
        f"safe_buf={len(safe_buffer)}, dist_from_crash={r1_dist:.4f}, meta_val={r1_eval['final_meta_val_nll']:.4f}"
    )

    # ---------------- TRAIN J_theta^(2) (Final Crash-Repulsion) & J_no_crash^(2) (Final Ablation) ----------------
    r2_fit_audit = trainer.fit(
        safe_buffer,
        crash_buffer,
        use_crash_repulsion=True,
        epochs=config.controller_train_epochs,
        seed=222,
    )
    ablation_r2_fit = ablation_trainer.fit(
        ablation_awr_buffer,
        None,
        use_crash_repulsion=False,
        epochs=config.controller_train_epochs,
        seed=222,
    )

    # ---------------- ROUND 2: Final Clean Verification of J_theta^(2) & Ablation J_no_crash ----------------
    _log("[Stage 1 | Round 2] Final zero-noise verification of J_theta^(2) vs no-crash ablation...")
    r2_harvest_clean_reports: list[dict[str, Any]] = []
    for h_seed in config.meta_harvest_seeds:
        rep = _run_meta_growth_trajectory(
            runtime,
            controller=j_theta,
            meta_train_enc=meta_train_enc,
            meta_val_enc=meta_val_enc,
            meta_lm_tasks=meta_lm_tasks,
            config=config,
            meta_seed=h_seed,
            round_idx=2,
            explore_std=0.0,
            run_counterfactual_probes=False,
            crash_buffer=None,
            safe_buffer=None,
        )
        r2_harvest_clean_reports.append(rep)

    r2_eval = _run_meta_growth_trajectory(
        runtime,
        controller=j_theta,
        meta_train_enc=meta_train_enc,
        meta_val_enc=meta_val_enc,
        meta_lm_tasks=meta_lm_tasks,
        config=config,
        meta_seed=config.meta_eval_seed,
        round_idx=2,
        explore_std=0.0,
        run_counterfactual_probes=False,
        crash_buffer=None,
        safe_buffer=None,
    )
    ablation_eval = _run_meta_growth_trajectory(
        runtime,
        controller=j_no_crash,
        meta_train_enc=meta_train_enc,
        meta_val_enc=meta_val_enc,
        meta_lm_tasks=meta_lm_tasks,
        config=config,
        meta_seed=config.meta_eval_seed,
        round_idx=2,
        explore_std=0.0,
        run_counterfactual_probes=False,
        crash_buffer=None,
        safe_buffer=None,
    )

    r2_dist = crash_buffer.mean_distance_from_policy(j_theta.forward_normalized)
    ablation_dist = crash_buffer.mean_distance_from_policy(j_no_crash.forward_normalized)
    r2_total_win = r2_eval["on_policy_windows"] + sum(r["on_policy_windows"] for r in r2_harvest_clean_reports)
    r2_total_crash = r2_eval["on_policy_crashes"] + sum(r["on_policy_crashes"] for r in r2_harvest_clean_reports)
    r2_combined_types = {
        ct: r2_eval["on_policy_crash_counts_by_type"][ct]
        + sum(r["on_policy_crash_counts_by_type"][ct] for r in r2_harvest_clean_reports)
        for ct in CRASH_TYPES
    }
    stage1_wall_seconds = perf_counter() - t0
    _log(
        f"[Round 2] eval_crash_rate={r2_eval['on_policy_crash_rate']:.3f} "
        f"(combined={r2_total_crash}/{r2_total_win}={r2_total_crash / max(r2_total_win, 1):.3f}), "
        f"dist_from_crash={r2_dist:.4f} (vs no_crash_ablation={ablation_dist:.4f}, "
        f"ablation_crash_rate={ablation_eval['on_policy_crash_rate']:.3f}), "
        f"meta_val={r2_eval['final_meta_val_nll']:.4f}, stage1_wall={stage1_wall_seconds:.1f}s"
    )

    j_theta.eval()
    j_no_crash.eval()

    co_train_audit = {
        "stage1_wall_seconds": float(stage1_wall_seconds),
        "rounds": {
            "round0": {
                "crash_rate": float(r0_total_crash) / float(max(r0_total_win, 1)),
                "unseen_meta_eval_crash_rate": float(r0_eval["on_policy_crash_rate"]),
                "crash_counts_by_type": r0_combined_types,
                "unseen_meta_eval_crash_counts_by_type": r0_eval["on_policy_crash_counts_by_type"],
                "crash_buffer_size": int(r1_fit_audit["num_crash_records"]),
                "safe_buffer_size": int(r1_fit_audit["num_safe_records"]),
                "mean_distance_from_crash_actions": float(r0_dist),
                "unseen_meta_val_nll": float(r0_eval["final_meta_val_nll"]),
                "unseen_meta_lm_nll": float(r0_eval["final_meta_lm_nll"]),
                "harvest_reports": r0_harvest_reports,
                "eval_report": r0_eval,
            },
            "round1": {
                "crash_rate": float(r1_total_crash) / float(max(r1_total_win, 1)),
                "unseen_meta_eval_crash_rate": float(r1_eval["on_policy_crash_rate"]),
                "crash_counts_by_type": r1_combined_types,
                "unseen_meta_eval_crash_counts_by_type": r1_eval["on_policy_crash_counts_by_type"],
                "crash_buffer_size": len(crash_buffer),
                "safe_buffer_size": len(safe_buffer),
                "mean_distance_from_crash_actions": float(r1_dist),
                "unseen_meta_val_nll": float(r1_eval["final_meta_val_nll"]),
                "unseen_meta_lm_nll": float(r1_eval["final_meta_lm_nll"]),
                "fit_audit": r1_fit_audit,
                "harvest_reports": r1_harvest_reports,
                "eval_report": r1_eval,
            },
            "round2": {
                "crash_rate": float(r2_total_crash) / float(max(r2_total_win, 1)),
                "unseen_meta_eval_crash_rate": float(r2_eval["on_policy_crash_rate"]),
                "crash_counts_by_type": r2_combined_types,
                "unseen_meta_eval_crash_counts_by_type": r2_eval["on_policy_crash_counts_by_type"],
                "crash_buffer_size": len(crash_buffer),
                "safe_buffer_size": len(safe_buffer),
                "mean_distance_from_crash_actions": float(r2_dist),
                "unseen_meta_val_nll": float(r2_eval["final_meta_val_nll"]),
                "unseen_meta_lm_nll": float(r2_eval["final_meta_lm_nll"]),
                "fit_audit": r2_fit_audit,
                "clean_harvest_reports": r2_harvest_clean_reports,
                "eval_report": r2_eval,
            },
        },
        "no_crash_ablation_meta_audit": {
            "unseen_meta_eval_crash_rate": float(ablation_eval["on_policy_crash_rate"]),
            "unseen_meta_eval_crash_counts_by_type": ablation_eval["on_policy_crash_counts_by_type"],
            "mean_distance_from_crash_actions": float(ablation_dist),
            "unseen_meta_val_nll": float(ablation_eval["final_meta_val_nll"]),
            "unseen_meta_lm_nll": float(ablation_eval["final_meta_lm_nll"]),
            "fit_round1": ablation_r1_fit,
            "fit_round2": ablation_r2_fit,
        },
        "crash_buffer_final_summary": crash_buffer.summary(),
        "safe_buffer_final_summary": safe_buffer.summary(),
        "crash_rate_curve": [
            float(r0_total_crash) / float(max(r0_total_win, 1)),
            float(r1_total_crash) / float(max(r1_total_win, 1)),
            float(r2_total_crash) / float(max(r2_total_win, 1)),
        ],
        "unseen_eval_crash_rate_curve": [
            float(r0_eval["on_policy_crash_rate"]),
            float(r1_eval["on_policy_crash_rate"]),
            float(r2_eval["on_policy_crash_rate"]),
        ],
        "distance_from_crash_curve": [float(r0_dist), float(r1_dist), float(r2_dist)],
    }
    return j_theta, j_no_crash, co_train_audit


def _run_single_arm_v3(
    runtime: Any,
    *,
    arm_name: str,
    seed: int,
    config: BenchmarkConfigV3,
    eval_train_probe_enc: Sequence[tuple[list[int], list[int]]],
    eval_val_enc: Sequence[tuple[list[int], list[int]]],
    heldout_test_tasks: Sequence[EmergenceTaskV2],
    heldout_test_enc: Sequence[tuple[list[int], list[int]]],
    lm_test_tasks: Sequence[EmergenceTaskV2],
    frozen_lm_nll: float,
    train_schedule: Sequence[Sequence[tuple[list[int], list[int]]]],
    probe_schedule: Sequence[Sequence[tuple[list[int], list[int]]]],
    probe_logit_ids: list[int],
    frozen_controller: JointGrowthRegulator | None,
) -> dict[str, Any]:
    """Execute one arm of the 5-arm equal-parameter benchmark for one seed (low-constant frozen J_theta)."""
    is_static_wide = arm_name == "arm0_static_wide_442k"
    is_widening_arm = not is_static_wide
    uses_controller = arm_name in (
        "arm2_joint_co_train_no_crash_neg",
        "arm3_crash_neg_joint_soft",
        "arm4_crash_neg_joint_hard_prune",
    )
    uses_hard_prune = arm_name == "arm4_crash_neg_joint_hard_prune"

    if uses_controller and frozen_controller is None:
        raise ValueError(f"{arm_name} requires a frozen JointGrowthRegulator")

    r_init = config.r_static_wide if is_static_wide else config.r_init
    system = ProtectedExpandableSystem(
        runtime.model,
        num_layers=config.num_layers,
        r_init=r_init,
        r_max=config.r_max,
        alpha=config.alpha,
        p_drop=0.0,
        protection_horizon=config.protection_horizon,
        seed=seed * 1009 + 19,
    )

    guardrail: BestValGuardrail | None = None
    if uses_controller:
        guardrail = BestValGuardrail(
            rebound_redline=config.eval_guardrail_rebound_redline,
            patience_windows=config.guardrail_patience_windows,
            enable_mid_rollback=True,
        )

    probe_tensor = torch.tensor([probe_logit_ids], dtype=torch.long, device=runtime.device)

    def _probe_logits() -> torch.Tensor:
        return runtime.forward(probe_tensor).logits

    thresholds = config.crash_thresholds()
    val_curve: dict[str, float] = {}
    split_events: list[dict[str, Any]] = []
    controller_trajectory: list[dict[str, Any]] = []
    controller_forward_ms: list[float] = []
    stage2_crash_events: list[dict[str, Any]] = []
    hard_prune_events: list[dict[str, Any]] = []
    active_param_trace: list[int] = []
    max_split_shock = 0.0
    probe_cursor = 0

    cur_p_drops: tuple[float, ...] = tuple([0.0] * config.num_layers)
    cur_lambdas: tuple[float, ...] = tuple([0.0] * config.num_layers)
    cur_lr_damps: tuple[float, ...] = tuple([1.0] * config.num_layers)
    cur_prot_gates: tuple[float, ...] = tuple([0.0] * config.num_layers)
    cur_prune_ratios: tuple[float, ...] = tuple([0.0] * config.num_layers)

    prev_gap: float | None = None
    prev_val_nll: float = 0.0
    window_just_split = False
    window_train_nlls: list[float] = []
    window_sharps: list[float] = []

    t0 = perf_counter()
    with system.attached():
        system.set_current_step(0)
        with system.eval_mode(capture_eval_z=uses_controller):
            val_step0 = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
        val_curve["0"] = val_step0
        prev_val_nll = val_step0
        if guardrail is not None:
            guardrail.reset_for_new_width(step=0, val_nll=val_step0, system=system)

        optimizer = system.build_per_layer_optimizer(lr=config.lr, weight_decay=config.weight_decay)
        system.mark_window_start()

        # Emit initial control at step 0 using frozen J_theta (<1ms)
        if uses_controller and frozen_controller is not None and guardrail is not None:
            feats0 = build_joint_growth_features(
                train_nll=val_step0,
                val_nll=val_step0,
                prev_gap=None,
                best_val_nll=guardrail.best_val_nll,
                step=0,
                total_steps=config.total_steps,
                confidence_sharpness=0.25,
                layer_telemetry=system.collect_joint_telemetry(current_step=0),
            )
            tf0 = perf_counter()
            ctrl0 = frozen_controller.predict_control(feats0, explore_std=0.0)
            controller_forward_ms.append((perf_counter() - tf0) * 1000.0)
            cur_p_drops = ctrl0.p_drop
            cur_lambdas = ctrl0.lambda_anchor
            cur_lr_damps = ctrl0.lr_damp
            cur_prot_gates = ctrl0.split_protection_gate
            cur_prune_ratios = ctrl0.prune_overfit_ratio

        for step in range(1, config.total_steps + 1):
            system.set_current_step(step)
            active_param_trace.append(system.total_trainable_params)
            base_lr = _cosine_lr(
                config.lr,
                step - 1,
                config.total_steps,
                config.warmup_steps,
                config.min_lr_ratio,
            )

            if uses_controller:
                system.apply_joint_controls(
                    p_drops=cur_p_drops,
                    split_protection_gates=cur_prot_gates,
                )
            else:
                system.apply_layer_controls(
                    p_drops=cur_p_drops,
                    optimizer=optimizer,
                    base_lr=base_lr,
                    lr_damps=None,
                )

            with system.train_mode():
                optimizer.zero_grad(set_to_none=True)
                tf_loss, step_nll, step_sharp = _teacher_forcing_loss_and_stats(runtime, train_schedule[step - 1])
                loss = (
                    tf_loss + system.protected_l2_sp_loss(cur_lambdas, current_step=step)
                    if uses_controller
                    else tf_loss
                )
                loss.backward()
                if uses_controller:
                    system.record_layer_grad_norms()
                torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                if uses_controller:
                    system.step_with_protected_lr_damp(
                        optimizer,
                        base_lr=base_lr,
                        lr_damps=cur_lr_damps,
                        current_step=step,
                    )
                else:
                    optimizer.step()

            window_train_nlls.append(step_nll)
            window_sharps.append(step_sharp)

            is_eval_cp = step in config.eval_checkpoints
            if is_eval_cp:
                # Exact same 10 eval_val passes as arm0 (capture_eval_z piggybacked with zero extra forward passes!)
                with system.eval_mode(capture_eval_z=uses_controller):
                    val_raw = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
                train_win_nll = float(mean(window_train_nlls[-8:])) if window_train_nlls else val_raw
                sharp_win = float(mean(window_sharps[-8:])) if window_sharps else 0.25
                window_train_nlls.clear()
                window_sharps.clear()

                triggered_rb = False
                cur_val_nll = val_raw
                if guardrail is not None:
                    guard_res = guardrail.observe(
                        step=step,
                        val_nll=val_raw,
                        system=system,
                        optimizer=optimizer,
                    )
                    if guard_res["action"] == "rollback":
                        triggered_rb = True
                        cur_val_nll = float(guard_res["restored_val_nll"])
                val_curve[str(step)] = cur_val_nll

                # Objective Stage-2 crash accounting across ALL 5 arms
                cur_gap = float(val_raw - train_win_nll)
                delta_val = float(val_raw - prev_val_nll)
                delta_gap = float(cur_gap - (0.0 if prev_gap is None else prev_gap))
                cls = classify_window_outcome(
                    delta_val_nll=delta_val,
                    delta_gap=delta_gap,
                    delta_lm_nll=0.0,  # Never query lm_test mid-training!
                    triggered_rollback=triggered_rb,
                    just_split=window_just_split,
                    mean_p_drop=float(mean(cur_p_drops)),
                    mean_lr_damp=float(mean(cur_lr_damps)),
                    mean_split_prot_gate=float(mean(cur_prot_gates)) if uses_controller else 1.0,
                    thresholds=thresholds,
                )
                if cls["is_crash"]:
                    stage2_crash_events.append(
                        {
                            "step": int(step),
                            "crash_types": list(cls["crash_types"]),
                            "delta_val_nll": delta_val,
                            "triggered_rollback": triggered_rb,
                            "just_split": window_just_split,
                        }
                    )

                # Arm4 only: hard-zero DeltaW_{l,j} -> 0 on top overfit mature channels (never touches protected channels!)
                if uses_hard_prune and guardrail is not None and step < config.total_steps:
                    val_rebound_now = max(0.0, float(val_raw - guardrail.best_val_nll))
                    neg_val_signal = max(0.0, delta_val) + val_rebound_now
                    pruned = system.hard_prune_overfit_channels(
                        prune_ratios=cur_prune_ratios,
                        current_step=step,
                        neg_val_signal=neg_val_signal,
                        gen_gap=cur_gap,
                        optimizer=optimizer,
                    )
                    if pruned:
                        hard_prune_events.extend(pruned)

            # Zero-overhead grad-conflict zero-shock widening at growth_steps (independent of eval_checkpoints!)
            did_split_now = False
            if is_widening_arm and step in config.growth_steps:
                # Only pre-split restore if severely diverged (avoids #34 arm5's excessive pre-split rollbacks)
                if guardrail is not None and is_eval_cp and cur_val_nll > guardrail.best_val_nll + 0.04:
                    pre_rb = guardrail.restore_best_if_better(
                        step=step,
                        cur_val_nll=cur_val_nll,
                        system=system,
                        optimizer=optimizer,
                        trigger="pre_split_divergence_guard",
                    )
                    if pre_rb is not None:
                        cur_val_nll = float(pre_rb["restored_val_nll"])
                        val_curve[str(step)] = cur_val_nll

                b1 = probe_schedule[probe_cursor]
                b2 = probe_schedule[probe_cursor + 1]
                probe_cursor += 2
                stats = system.extract_neuron_features(
                    lambda b: _teacher_forcing_loss(runtime, b),
                    b1,
                    b2,
                )
                conflict_scores = grad_conflict_heuristic_scores(stats.grad_norms, stats.grad_conflicts)
                selected_ids = system.select_top_k_eligible(
                    stats.neuron_ids,
                    conflict_scores,
                    config.split_per_event,
                    allow_multi_round=True,
                )
                report = system.apply_split_event(
                    selected_ids,
                    conflict_dirs=stats.conflict_dirs,
                    epsilon_scale=config.epsilon_scale,
                    optimizer=optimizer,
                    probe_logits_fn=_probe_logits,
                    step=step,
                    fallback_seed=seed * 313 + step,
                )
                if report.max_logit_shock is not None:
                    max_split_shock = max(max_split_shock, report.max_logit_shock)

                split_events.append(
                    {
                        "step": report.step,
                        "ranks_before": list(report.ranks_before),
                        "ranks_after": list(report.ranks_after),
                        "selected_layers": [l for l, _ in report.selected_neurons],
                        "rounds_executed": report.rounds_executed,
                        "max_logit_shock": report.max_logit_shock,
                    }
                )
                system.mark_window_start()
                if guardrail is not None:
                    val_for_reset = cur_val_nll if is_eval_cp else guardrail.best_val_nll
                    guardrail.reset_for_new_width(step=step, val_nll=val_for_reset, system=system)
                did_split_now = True

            if is_eval_cp:
                # Frozen J_theta forward pass at checkpoint (<1ms CPU!)
                if uses_controller and frozen_controller is not None and guardrail is not None and step < config.total_steps:
                    gap_now = float(cur_val_nll - train_win_nll)
                    feats = build_joint_growth_features(
                        train_nll=train_win_nll,
                        val_nll=cur_val_nll,
                        prev_gap=prev_gap,
                        best_val_nll=guardrail.best_val_nll,
                        step=step,
                        total_steps=config.total_steps,
                        confidence_sharpness=sharp_win,
                        layer_telemetry=system.collect_joint_telemetry(current_step=step),
                    )
                    tf = perf_counter()
                    ctrl = frozen_controller.predict_control(feats, explore_std=0.0)
                    controller_forward_ms.append((perf_counter() - tf) * 1000.0)

                    cur_p_drops = ctrl.p_drop
                    cur_lambdas = ctrl.lambda_anchor
                    cur_lr_damps = ctrl.lr_damp
                    cur_prot_gates = ctrl.split_protection_gate
                    cur_prune_ratios = ctrl.prune_overfit_ratio

                    controller_trajectory.append(
                        {
                            "step": int(step),
                            "train_nll": float(train_win_nll),
                            "val_nll": float(cur_val_nll),
                            "gen_gap": float(gap_now),
                            "best_val_nll": float(guardrail.best_val_nll),
                            "just_split": bool(did_split_now),
                            "mean_steps_since_split_norm": float(mean(feats[:, 10].tolist())),
                            "mean_newly_split_fraction": float(mean(feats[:, 11].tolist())),
                            "mean_p_drop": float(mean(cur_p_drops)),
                            "mean_lambda_anchor": float(mean(cur_lambdas)),
                            "mean_lr_damp": float(mean(cur_lr_damps)),
                            "mean_split_protection_gate": float(mean(cur_prot_gates)),
                            "mean_prune_overfit_ratio": float(mean(cur_prune_ratios)),
                        }
                    )

                prev_val_nll = cur_val_nll
                prev_gap = float(cur_val_nll - train_win_nll)
                window_just_split = did_split_now
            elif did_split_now:
                window_just_split = True

        # End-of-training 0.0-drift best-validation snapshot restore at final width R_final=96
        if guardrail is not None:
            final_val_before_restore = val_curve[str(config.total_steps)]
            end_rb = guardrail.restore_best_if_better(
                step=config.total_steps,
                cur_val_nll=final_val_before_restore,
                system=system,
                optimizer=optimizer,
                trigger="end_of_training",
            )
            if end_rb is not None:
                val_curve[str(config.total_steps)] = float(end_rb["restored_val_nll"])

        _sync(runtime.device)
        train_wall_seconds = perf_counter() - t0

        # Final clean eval-mode metrics across ALL 5 arms on identical footing (dropout OFF)
        with system.eval_mode():
            final_train_probe_nll = _eval_nll(runtime, eval_train_probe_enc, batch_size=config.eval_batch_size)
            final_val_nll = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
            train_val_gap_final = float(final_val_nll - final_train_probe_nll)

            heldout_test_nll = _eval_nll(runtime, heldout_test_enc, batch_size=config.eval_batch_size)
            heldout_pass_at_1, heldout_correct, heldout_format_ok = _eval_pass_at_1(
                runtime,
                heldout_test_tasks,
                max_new_tokens=config.max_new_tokens,
                chunk_size=config.eval_batch_size,
            )
            lm_test_nll = _eval_lm_nll(runtime, lm_test_tasks, max_tokens=config.lm_max_tokens)
            delta_lm_nll = float(lm_test_nll - frozen_lm_nll)

        final_ranks = list(system.layer_ranks)
        final_total_neurons = int(system.total_neurons)
        final_trainable_params = int(system.total_trainable_params)

    assert_zero_hooks(runtime.model)
    if hasattr(runtime, "assert_pristine"):
        runtime.assert_pristine(deep=False)

    curve_vals = [val_curve[str(cp)] for cp in config.eval_checkpoints]
    val_nll_auc = float(mean(curve_vals))
    avg_active_params = float(mean(active_param_trace))
    max_rb_drift = float(guardrail.max_rollback_weight_drift) if guardrail is not None else 0.0
    rb_events = list(guardrail.rollback_events) if guardrail is not None else []

    return {
        "arm": arm_name,
        "seed": int(seed),
        "heldout_test_nll": float(heldout_test_nll),
        "heldout_pass_at_1": float(heldout_pass_at_1),
        "heldout_correct": int(heldout_correct),
        "heldout_total": len(heldout_test_tasks),
        "heldout_format_ok_rate": float(heldout_format_ok),
        "final_train_probe_nll": float(final_train_probe_nll),
        "final_val_nll": float(final_val_nll),
        "train_val_gap_final": float(train_val_gap_final),
        "lm_test_nll": float(lm_test_nll),
        "delta_lm_nll": float(delta_lm_nll),
        "val_nll_curve": val_curve,
        "val_nll_auc": float(val_nll_auc),
        "final_layer_ranks": final_ranks,
        "final_total_neurons": final_total_neurons,
        "final_trainable_params": final_trainable_params,
        "avg_active_params_over_training": avg_active_params,
        "train_wall_seconds": float(train_wall_seconds),
        "mean_controller_forward_ms": float(mean(controller_forward_ms)) if controller_forward_ms else 0.0,
        "max_split_logit_shock": float(max_split_shock),
        "max_rollback_weight_drift": float(max_rb_drift),
        "rollback_events": rb_events,
        "crash_events": stage2_crash_events,
        "hard_pruned_channels_count": len(hard_prune_events),
        "hard_prune_events": hard_prune_events,
        "split_events": split_events,
        "controller_trajectory": controller_trajectory,
        "controller_trajectory_summary": summarize_joint_trajectory(controller_trajectory) if uses_controller else None,
    }


def _litmus_comparison(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    metric: str,
    lower_is_better: bool,
    tol: float = 1e-4,
) -> dict[str, Any]:
    deltas: list[float] = []
    wins = 0
    ties = 0
    losses = 0
    for ra, rb in zip(rows_a, rows_b, strict=True):
        va = float(ra[metric])
        vb = float(rb[metric])
        delta = va - vb
        deltas.append(delta)
        if lower_is_better:
            if delta < -tol:
                wins += 1
            elif delta > tol:
                losses += 1
            else:
                ties += 1
        else:
            if delta > tol:
                wins += 1
            elif delta < -tol:
                losses += 1
            else:
                ties += 1
    return {
        "mean_delta": float(mean(deltas)) if deltas else 0.0,
        "per_seed_deltas": deltas,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "lower_is_better": lower_is_better,
    }


def _compare_arm_pair(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "heldout_test_nll": _litmus_comparison(rows_a, rows_b, metric="heldout_test_nll", lower_is_better=True),
        "heldout_pass_at_1": _litmus_comparison(rows_a, rows_b, metric="heldout_pass_at_1", lower_is_better=False, tol=1e-6),
        "train_val_gap_final": _litmus_comparison(rows_a, rows_b, metric="train_val_gap_final", lower_is_better=True),
        "val_nll_auc": _litmus_comparison(rows_a, rows_b, metric="val_nll_auc", lower_is_better=True),
        "delta_lm_nll": _litmus_comparison(rows_a, rows_b, metric="delta_lm_nll", lower_is_better=True),
    }


def run_emergence_widening_v3_crash_neg_benchmark(
    runtime: Any,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    config: BenchmarkConfigV3 | None = None,
    quick: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the complete Item #38 Stage 1 (Round 0->1->2 crash-negative loop) + Stage 2 (5-arm equal-param litmus)."""
    bench_t0 = perf_counter()
    if config is None:
        config = BenchmarkConfigV3.quick_preset() if quick else BenchmarkConfigV3()

    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    dataset = build_emergence_dataset_v2(quick=quick)
    meta_lm_tasks = build_meta_lm_tasks(quick=quick)
    seven_way_audit = verify_zero_overlap_splits(
        {
            "meta_train": dataset.meta_train,
            "meta_val": dataset.meta_val,
            "meta_lm": meta_lm_tasks,
            "eval_train": dataset.eval_train,
            "eval_val": dataset.eval_val,
            "heldout_test": dataset.heldout_test,
            "lm_test": dataset.lm_test,
        }
    )
    if not seven_way_audit["zero_overlap_verified"]:
        raise RuntimeError(f"7-way zero-overlap audit failed: {seven_way_audit}")

    _log(
        "Dataset ready (4 skills + disjoint meta_lm, 7-way 0-overlap verified): "
        f"meta_train={len(dataset.meta_train)}, meta_val={len(dataset.meta_val)}, meta_lm={len(meta_lm_tasks)}, "
        f"eval_train={len(dataset.eval_train)}, eval_val={len(dataset.eval_val)}, "
        f"heldout_test={len(dataset.heldout_test)}, lm_test={len(dataset.lm_test)}"
    )

    eval_train_enc = _encode_tasks(runtime, dataset.eval_train)
    eval_train_probe_enc = eval_train_enc[: min(config.train_probe_size, len(eval_train_enc))]
    eval_val_enc = _encode_tasks(runtime, dataset.eval_val)
    heldout_test_enc = _encode_tasks(runtime, dataset.heldout_test)

    # Frozen baseline
    frozen_eval_val_nll = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
    frozen_heldout_nll = _eval_nll(runtime, heldout_test_enc, batch_size=config.eval_batch_size)
    frozen_heldout_pass1, frozen_correct, frozen_fmt = _eval_pass_at_1(
        runtime,
        dataset.heldout_test,
        max_new_tokens=config.max_new_tokens,
        chunk_size=config.eval_batch_size,
    )
    frozen_lm_nll = _eval_lm_nll(runtime, dataset.lm_test, max_tokens=config.lm_max_tokens)
    _log(
        f"Frozen baseline: heldout_nll={frozen_heldout_nll:.4f}, "
        f"pass@1={frozen_heldout_pass1:.3f} ({frozen_correct}/{len(dataset.heldout_test)}), "
        f"lm_nll={frozen_lm_nll:.4f}"
    )

    # Stage 1: Multi-round mixed-growth co-training with real crash-negative data (meta_train/meta_val/meta_lm ONLY)
    j_crash_neg, j_no_crash, co_train_audit = run_multi_round_crash_negative_co_training(
        runtime,
        dataset=dataset,
        meta_lm_tasks=meta_lm_tasks,
        config=config,
        log_fn=log_fn,
    )

    # Probe prompt IDs for exact zero-shock logit check at every widening event
    probe_logit_ids = list(eval_val_enc[0][0])[:64]

    # Stage 2: 5-Arm Equal-Parameter Litmus across all seeds (frozen J_theta -> <1ms forward, low constant!)
    per_arm_runs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARM_NAMES}
    global_max_split_shock = 0.0
    global_max_rollback_drift = 0.0

    for seed in seeds:
        train_schedule = _make_batch_schedule(
            eval_train_enc,
            num_steps=config.total_steps,
            batch_size=config.batch_size,
            seed=seed * 911 + 5,
        )
        probe_schedule = _make_batch_schedule(
            eval_train_enc,
            num_steps=len(config.growth_steps) * 2 + 2,
            batch_size=config.batch_size,
            seed=seed * 1301 + 11,
        )
        for arm_name in ARM_NAMES:
            ctrl_for_arm: JointGrowthRegulator | None = None
            if arm_name == "arm2_joint_co_train_no_crash_neg":
                ctrl_for_arm = j_no_crash.clone()
            elif arm_name in ("arm3_crash_neg_joint_soft", "arm4_crash_neg_joint_hard_prune"):
                ctrl_for_arm = j_crash_neg.clone()

            run_rec = _run_single_arm_v3(
                runtime,
                arm_name=arm_name,
                seed=int(seed),
                config=config,
                eval_train_probe_enc=eval_train_probe_enc,
                eval_val_enc=eval_val_enc,
                heldout_test_tasks=dataset.heldout_test,
                heldout_test_enc=heldout_test_enc,
                lm_test_tasks=dataset.lm_test,
                frozen_lm_nll=frozen_lm_nll,
                train_schedule=train_schedule,
                probe_schedule=probe_schedule,
                probe_logit_ids=probe_logit_ids,
                frozen_controller=ctrl_for_arm,
            )
            per_arm_runs[arm_name].append(run_rec)
            global_max_split_shock = max(global_max_split_shock, float(run_rec["max_split_logit_shock"]))
            global_max_rollback_drift = max(global_max_rollback_drift, float(run_rec["max_rollback_weight_drift"]))
            _log(
                f"[seed={seed}] {arm_name}: "
                f"test_nll={run_rec['heldout_test_nll']:.4f}, "
                f"pass@1={run_rec['heldout_pass_at_1']:.3f} ({run_rec['heldout_correct']}/{run_rec['heldout_total']}), "
                f"gap={run_rec['train_val_gap_final']:+.4f}, "
                f"val_auc={run_rec['val_nll_auc']:.4f}, "
                f"dLM={run_rec['delta_lm_nll']:+.4f}, "
                f"rb={len(run_rec['rollback_events'])}, "
                f"crashes={len(run_rec['crash_events'])}, "
                f"pruned={run_rec['hard_pruned_channels_count']}, "
                f"shock={run_rec['max_split_logit_shock']:.2e}, "
                f"wall={run_rec['train_wall_seconds']:.1f}s"
            )

    # Exact final parameter parity audit across ALL 5 arms & every seed
    parity_counts = {
        arm: sorted({int(r["final_trainable_params"]) for r in per_arm_runs[arm]})
        for arm in PARITY_ARMS
    }
    all_parity_values = {v for vals in parity_counts.values() for v in vals}
    exact_final_param_parity_verified = (
        len(all_parity_values) == 1
        and all(len(v) == 1 for v in parity_counts.values())
    )
    if not exact_final_param_parity_verified:
        raise RuntimeError(f"Final parameter parity violation! counts={parity_counts}")

    arm0_wall_mean = float(mean(r["train_wall_seconds"] for r in per_arm_runs["arm0_static_wide_442k"]))

    # Aggregate 5-arm summaries
    arm_summaries: dict[str, Any] = {}
    for arm_name in ARM_NAMES:
        rows = per_arm_runs[arm_name]
        mean_ranks = [
            round(float(mean(r["final_layer_ranks"][l] for r in rows)), 3)
            for l in range(config.num_layers)
        ]
        curve_summary: dict[str, dict[str, float]] = {}
        for cp in ("0", *(str(c) for c in config.eval_checkpoints)):
            curve_summary[cp] = _mean_std([r["val_nll_curve"][cp] for r in rows])
        wall_stats = _mean_std([r["train_wall_seconds"] for r in rows])
        overhead_pct = (
            100.0 * (wall_stats["mean"] - arm0_wall_mean) / arm0_wall_mean
            if arm0_wall_mean > 1e-9
            else 0.0
        )
        arm_summaries[arm_name] = {
            "heldout_test_nll": _mean_std([r["heldout_test_nll"] for r in rows]),
            "heldout_pass_at_1": _mean_std([r["heldout_pass_at_1"] for r in rows]),
            "heldout_format_ok_rate": _mean_std([r["heldout_format_ok_rate"] for r in rows]),
            "train_val_gap_final": _mean_std([r["train_val_gap_final"] for r in rows]),
            "final_train_probe_nll": _mean_std([r["final_train_probe_nll"] for r in rows]),
            "final_val_nll": _mean_std([r["final_val_nll"] for r in rows]),
            "lm_test_nll": _mean_std([r["lm_test_nll"] for r in rows]),
            "delta_lm_nll": _mean_std([r["delta_lm_nll"] for r in rows]),
            "val_nll_auc": _mean_std([r["val_nll_auc"] for r in rows]),
            "val_nll_curve": curve_summary,
            "final_layer_ranks_per_seed": [r["final_layer_ranks"] for r in rows],
            "final_layer_ranks_mean": mean_ranks,
            "final_total_neurons": rows[0]["final_total_neurons"],
            "final_trainable_params": rows[0]["final_trainable_params"],
            "avg_active_params": _mean_std([r["avg_active_params_over_training"] for r in rows]),
            "train_wall_seconds": wall_stats,
            "overhead_pct_vs_arm0": float(overhead_pct),
            "mean_controller_forward_ms": float(mean(r["mean_controller_forward_ms"] for r in rows)),
            "max_split_logit_shock": float(max(r["max_split_logit_shock"] for r in rows)),
            "max_rollback_weight_drift": float(max(r["max_rollback_weight_drift"] for r in rows)),
            "total_rollback_events": int(sum(len(r["rollback_events"]) for r in rows)),
            "total_crash_events": int(sum(len(r["crash_events"]) for r in rows)),
            "hard_pruned_channels_count": int(sum(r["hard_pruned_channels_count"] for r in rows)),
        }

    # Complete Litmus Verdicts
    a0 = per_arm_runs["arm0_static_wide_442k"]
    a1 = per_arm_runs["arm1_widening_only_conflict"]
    a2 = per_arm_runs["arm2_joint_co_train_no_crash_neg"]
    a3 = per_arm_runs["arm3_crash_neg_joint_soft"]
    a4 = per_arm_runs["arm4_crash_neg_joint_hard_prune"]

    item34_arm5 = ITEM34_REFERENCE["arm5_dual_neural_e_psi_plus_a_omega"]
    litmus_verdicts = {
        "arm3_vs_arm2": _compare_arm_pair(a3, a2),
        "arm4_vs_arm2": _compare_arm_pair(a4, a2),
        "arm3_vs_arm1": _compare_arm_pair(a3, a1),
        "arm4_vs_arm1": _compare_arm_pair(a4, a1),
        "arm4_vs_arm3": _compare_arm_pair(a4, a3),
        "arm3_vs_arm0": _compare_arm_pair(a3, a0),
        "arm4_vs_arm0": _compare_arm_pair(a4, a0),
        "arm2_vs_arm1": _compare_arm_pair(a2, a1),
        "arm1_vs_arm0": _compare_arm_pair(a1, a0),
        "vs_item34_arm5_reference": {
            "item34_arm5": item34_arm5,
            "arm3_delta_nll_vs_item34_arm5": float(
                arm_summaries["arm3_crash_neg_joint_soft"]["heldout_test_nll"]["mean"]
                - float(item34_arm5["heldout_test_nll"])
            ),
            "arm4_delta_nll_vs_item34_arm5": float(
                arm_summaries["arm4_crash_neg_joint_hard_prune"]["heldout_test_nll"]["mean"]
                - float(item34_arm5["heldout_test_nll"])
            ),
            "arm3_rollback_reduction_vs_item34_arm5": int(
                int(item34_arm5["total_rollback_events"])
                - arm_summaries["arm3_crash_neg_joint_soft"]["total_rollback_events"]
            ),
            "arm4_rollback_reduction_vs_item34_arm5": int(
                int(item34_arm5["total_rollback_events"])
                - arm_summaries["arm4_crash_neg_joint_hard_prune"]["total_rollback_events"]
            ),
            "arm3_wall_speedup_vs_item34_arm5": float(
                float(item34_arm5["train_wall_seconds"])
                / max(arm_summaries["arm3_crash_neg_joint_soft"]["train_wall_seconds"]["mean"], 1e-6)
            ),
            "arm4_wall_speedup_vs_item34_arm5": float(
                float(item34_arm5["train_wall_seconds"])
                / max(arm_summaries["arm4_crash_neg_joint_hard_prune"]["train_wall_seconds"]["mean"], 1e-6)
            ),
        },
    }

    all_ctrl_traj = [
        row
        for arm in ("arm2_joint_co_train_no_crash_neg", "arm3_crash_neg_joint_soft", "arm4_crash_neg_joint_hard_prune")
        for r in per_arm_runs[arm]
        for row in r["controller_trajectory"]
    ]
    controller_dynamics = {
        "arm2_per_seed_summaries": [r["controller_trajectory_summary"] for r in a2],
        "arm3_per_seed_summaries": [r["controller_trajectory_summary"] for r in a3],
        "arm4_per_seed_summaries": [r["controller_trajectory_summary"] for r in a4],
        "pooled_summary": summarize_joint_trajectory(all_ctrl_traj),
    }

    assert_zero_hooks(runtime.model)
    pristine_audit = runtime.assert_pristine(deep=True) if hasattr(runtime, "assert_pristine") else {"mock": True}

    total_wall_seconds = perf_counter() - bench_t0
    return {
        "schema_version": "emergence_widening_v3_crash_neg",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": bool(quick),
        "seeds": [int(s) for s in seeds],
        "config": asdict(config),
        "model_identity": getattr(runtime, "identity", {"mock": True}),
        "dataset_audit": {
            "zero_overlap_audit": seven_way_audit,
            "split_manifest": dataset.split_manifest,
            "meta_lm_count": len(meta_lm_tasks),
        },
        "frozen_baseline": {
            "eval_val_nll": float(frozen_eval_val_nll),
            "heldout_test_nll": float(frozen_heldout_nll),
            "heldout_pass_at_1": float(frozen_heldout_pass1),
            "heldout_correct": int(frozen_correct),
            "heldout_total": len(dataset.heldout_test),
            "heldout_format_ok_rate": float(frozen_fmt),
            "lm_test_nll": float(frozen_lm_nll),
        },
        "physics_and_controller_audit": {
            "max_split_logit_shock": float(global_max_split_shock),
            "zero_shock_verified": bool(global_max_split_shock < 1e-4),
            "exact_final_param_parity_verified": bool(exact_final_param_parity_verified),
            "final_param_counts_by_arm": parity_counts,
            "max_rollback_weight_drift": float(global_max_rollback_drift),
            "zero_drift_rollback_verified": bool(global_max_rollback_drift == 0.0),
            "joint_controller_architecture": {
                "feature_dim": JOINT_FEATURE_DIM,
                "feature_names": list(JOINT_FEATURE_NAMES),
                "action_dim": ACTION_DIM,
                "action_names": list(ACTION_NAMES),
                "hidden_dim": j_crash_neg.hidden_dim,
                "num_heads": j_crash_neg.num_heads,
                "parameter_count": j_crash_neg.parameter_count,
                "parameter_bytes": j_crash_neg.parameter_bytes,
                "under_48kb_verified": bool(j_crash_neg.parameter_bytes < 48 * 1024),
            },
            "controller_dynamics": controller_dynamics,
            "backbone_pristine_audit": pristine_audit,
            "lingering_hooks": 0,
        },
        "co_training_crash_loop": co_train_audit,
        "arm_summaries": arm_summaries,
        "per_seed_runs": per_arm_runs,
        "litmus_verdicts": litmus_verdicts,
        "total_wall_seconds": float(total_wall_seconds),
    }


__all__ = [
    "ARM_NAMES",
    "ITEM34_REFERENCE",
    "PARITY_ARMS",
    "BenchmarkConfigV3",
    "build_meta_lm_tasks",
    "run_emergence_widening_v3_crash_neg_benchmark",
    "run_multi_round_crash_negative_co_training",
]
