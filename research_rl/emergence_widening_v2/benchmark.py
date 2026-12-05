"""Item #34 6-Arm 2x2 Factorial Benchmark: Dual-Neural 2x Widening E_psi + Real-Time AntiOverfitNet A_omega."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from statistics import mean, stdev
from time import perf_counter
from typing import Any, Callable, Sequence

import torch
from torch.nn import functional as F

from .anti_overfit_net import (
    ANTI_OVERFIT_FEATURE_DIM,
    ANTI_OVERFIT_FEATURE_NAMES,
    AntiOverfitActionOutcome,
    AntiOverfitControl,
    AntiOverfitMetaCheckpoint,
    AntiOverfitNet,
    AntiOverfitTrainer,
    BestValGuardrail,
    build_layer_overfit_features,
    compute_generalization_utility,
    controls_to_norm,
    summarize_a_omega_trajectory,
)
from .datasets import (
    EmergenceDatasetBundleV2,
    EmergenceTaskV2,
    build_emergence_dataset_v2,
    verify_task_answer,
)
from .emergence_predictor import (
    FEATURE_DIM,
    FEATURE_NAMES,
    EmergencePredictorNetV2,
    MetaSplitCandidate,
    MetaTrajectorySnapshot,
    OnlinePredictorTrainerV2,
    grad_conflict_heuristic_scores,
)
from .expandable_channels import ExpandableTicketSystemV2
from .guards import assert_zero_hooks

ARM_NAMES: tuple[str, ...] = (
    "arm0_static_wide_442k",
    "arm1_static_narrow_74k",
    "arm2_static_wide_static_reg",
    "arm3_e_psi_widening_only",
    "arm4_static_wide_a_omega_only",
    "arm5_dual_neural_e_psi_plus_a_omega",
)

PARITY_ARMS: tuple[str, ...] = (
    "arm0_static_wide_442k",
    "arm2_static_wide_static_reg",
    "arm3_e_psi_widening_only",
    "arm4_static_wide_a_omega_only",
    "arm5_dual_neural_e_psi_plus_a_omega",
)


@dataclass(frozen=True)
class BenchmarkConfigV2:
    """Configuration for the Item #34 6-arm 2x2 factorial equal-parameter benchmark."""

    num_layers: int = 8
    r_init: int = 2
    r_static_wide: int = 12
    r_max: int = 24
    alpha: float = 1.0
    total_steps: int = 160
    growth_steps: tuple[int, ...] = (32, 64, 96, 128)
    split_per_event: int = 20
    window_steps: int = 8
    eval_checkpoints: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 112, 128, 144, 160)
    batch_size: int = 4
    eval_batch_size: int = 24
    train_probe_size: int = 24
    lr: float = 2.0e-3
    min_lr_ratio: float = 0.15
    warmup_steps: int = 8
    weight_decay: float = 0.01
    static_reg_dropout: float = 0.15
    static_reg_weight_decay: float = 0.05
    clip_norm: float = 1.0
    epsilon_scale: float = 0.05
    # E_psi meta-collection & pretraining (strictly on meta_train / meta_val)
    meta_train_probe_seeds: tuple[int, ...] = (101, 102, 103, 104)
    meta_es_val_probe_seeds: tuple[int, ...] = (105, 106)
    meta_holdout_probe_seeds: tuple[int, ...] = (107, 108)
    meta_train_probe_steps: tuple[int, ...] = (10, 20, 32, 44)
    meta_eval_probe_steps: tuple[int, ...] = (14, 30)
    meta_mid_growth_steps: tuple[int, ...] = (14, 26, 38)
    meta_mid_growth_k: int = 12
    meta_rollout_horizon: int = 8
    meta_candidate_k: int = 8
    meta_num_candidates: int = 6
    e_psi_max_epochs: int = 100
    e_psi_patience: int = 18
    e_psi_feature_dropout: float = 0.25
    e_psi_weight_decay: float = 2e-2
    online_e_psi_steps: int = 2
    # A_omega meta-collection & pretraining (strictly on meta_train / meta_val)
    a_omega_train_probe_seeds: tuple[int, ...] = (201, 202)
    a_omega_val_probe_seeds: tuple[int, ...] = (203,)
    a_omega_probe_steps: tuple[int, ...] = (16, 32, 48, 64)
    a_omega_rollout_horizon: int = 8
    a_omega_max_epochs: int = 80
    a_omega_patience: int = 18
    a_omega_online_update_interval: int = 16
    a_omega_online_steps: int = 2
    a_omega_explore_std: float = 0.02
    guardrail_rebound_redline: float = 0.035
    guardrail_patience_windows: int = 2
    max_new_tokens: int = 8
    lm_max_tokens: int = 128

    @classmethod
    def quick_preset(cls, *, num_layers: int = 8) -> "BenchmarkConfigV2":
        return cls(
            num_layers=num_layers,
            r_init=2,
            r_static_wide=12,
            r_max=24,
            alpha=1.0,
            total_steps=16,
            growth_steps=(4, 8, 12, 14),
            split_per_event=20,  # 16 -> 36 -> 56 -> 76 -> 96 (exact parity with r_static_wide=12 * 8 = 96!)
            window_steps=4,
            eval_checkpoints=(4, 8, 12, 16),
            batch_size=2,
            eval_batch_size=8,
            train_probe_size=8,
            lr=2.0e-3,
            warmup_steps=2,
            meta_train_probe_seeds=(101, 102),
            meta_es_val_probe_seeds=(103,),
            meta_holdout_probe_seeds=(104,),
            meta_train_probe_steps=(2, 4),
            meta_eval_probe_steps=(3,),
            meta_mid_growth_steps=(3,),
            meta_mid_growth_k=4,
            meta_rollout_horizon=2,
            meta_candidate_k=4,
            meta_num_candidates=4,
            e_psi_max_epochs=25,
            e_psi_patience=8,
            a_omega_train_probe_seeds=(201,),
            a_omega_val_probe_seeds=(202,),
            a_omega_probe_steps=(2, 4),
            a_omega_rollout_horizon=2,
            a_omega_max_epochs=25,
            a_omega_patience=8,
            a_omega_online_update_interval=8,
            a_omega_online_steps=2,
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
    """Deterministic per-seed mini-batch schedule shared identically across all 6 arms."""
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


def _teacher_forcing_loss(runtime: Any, batch: Sequence[tuple[list[int], list[int]]]) -> torch.Tensor:
    logprobs = runtime.teacher_forcing_batch(batch)
    return -torch.cat(logprobs).mean()


@torch.no_grad()
def _eval_nll_and_confidence(
    runtime: Any,
    encoded: Sequence[tuple[list[int], list[int]]],
    *,
    batch_size: int = 24,
) -> tuple[float, float]:
    """Return (mean_nll, mean_target_confidence_sharpness) in one no-grad pass."""
    lps: list[torch.Tensor] = []
    for i in range(0, len(encoded), batch_size):
        lps.extend(runtime.teacher_forcing_batch(encoded[i : i + batch_size]))
    cat_lp = torch.cat(lps).float()
    nll = float(-cat_lp.mean().item())
    sharpness = float(cat_lp.clamp(min=-20.0, max=0.0).exp().mean().item())
    _sync(runtime.device)
    return nll, sharpness


@torch.no_grad()
def _eval_nll(
    runtime: Any,
    encoded: Sequence[tuple[list[int], list[int]]],
    *,
    batch_size: int = 24,
) -> float:
    nll, _ = _eval_nll_and_confidence(runtime, encoded, batch_size=batch_size)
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
    system: ExpandableTicketSystemV2,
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


def _propose_diverse_meta_candidates(
    stats: Any,
    system: ExpandableTicketSystemV2,
    *,
    k: int,
    target_count: int,
    seed: int,
) -> list[tuple[str, list[int]]]:
    """Generate diverse candidate neuron subsets covering layer bands, feature axes, and random sets."""
    n = int(stats.features.shape[0])
    num_layers = system.num_layers
    neuron_ids = stats.neuron_ids
    feats = stats.features
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 997 + n)

    def _eligible_subset(ranked_indices: Sequence[int]) -> list[int]:
        planned = list(system.layer_ranks)
        out: list[int] = []
        for idx in ranked_indices:
            if len(out) >= k:
                break
            l_idx, _ = neuron_ids[idx]
            if planned[l_idx] < system.r_max:
                planned[l_idx] += 1
                out.append(int(idx))
        return out

    candidates: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(label: str, raw_order: Sequence[int]) -> None:
        if len(candidates) >= target_count:
            return
        sub = _eligible_subset(raw_order)
        if len(sub) == k:
            key = tuple(sorted(sub))
            if key not in seen:
                seen.add(key)
                candidates.append((label, sub))

    half = max(1, num_layers // 2)
    for b_label, layer_set in (
        ("layer_band_lower", set(range(0, half))),
        ("layer_band_upper", set(range(half, num_layers))),
    ):
        in_band = [i for i, (l_idx, _) in enumerate(neuron_ids) if l_idx in layer_set]
        out_band = [i for i, (l_idx, _) in enumerate(neuron_ids) if l_idx not in layer_set]
        in_band.sort(key=lambda i: float(stats.grad_norms[i].item()), reverse=True)
        out_band.sort(key=lambda i: float(stats.grad_norms[i].item()), reverse=True)
        _add(b_label, in_band + out_band)

    heur = grad_conflict_heuristic_scores(stats.grad_norms, stats.grad_conflicts)
    for label, order in (
        ("top_grad_conflict", torch.argsort(stats.grad_conflicts, descending=True).tolist()),
        ("top_taylor_ablation", torch.argsort(feats[:, 7], descending=True).tolist()),
        ("top_grad_norm", torch.argsort(stats.grad_norms, descending=True).tolist()),
        ("top_heur_g_conflict", torch.argsort(heur, descending=True).tolist()),
        ("top_weight_velocity", torch.argsort(feats[:, 6], descending=True).tolist()),
    ):
        _add(label, order)

    attempt = 0
    while len(candidates) < target_count and attempt < 40:
        attempt += 1
        perm = torch.randperm(n, generator=gen).tolist()
        _add(f"random_{attempt}", perm)

    return candidates


def collect_e_psi_meta_trajectories(
    runtime: Any,
    dataset: EmergenceDatasetBundleV2,
    config: BenchmarkConfigV2,
    *,
    probe_seeds: Sequence[int],
    probe_steps: Sequence[int],
    log_fn: Callable[[str], None] | None = None,
) -> list[MetaTrajectorySnapshot]:
    """Collect diverse multi-seed, multi-step, multi-width causal widening snapshots on meta_train/meta_val."""
    meta_train_enc = _encode_tasks(runtime, dataset.meta_train)
    meta_val_enc = _encode_tasks(runtime, dataset.meta_val)
    max_probe_step = max(probe_steps)
    snapshots: list[MetaTrajectorySnapshot] = []

    for p_seed in probe_seeds:
        system = ExpandableTicketSystemV2(
            runtime.model,
            num_layers=config.num_layers,
            r_init=config.r_init,
            r_max=config.r_max,
            alpha=config.alpha,
            seed=p_seed * 31 + 7,
        )
        total_meta_steps = max_probe_step + config.meta_rollout_horizon + 4
        schedule = _make_batch_schedule(
            meta_train_enc,
            num_steps=total_meta_steps,
            batch_size=config.batch_size,
            seed=p_seed * 101 + 13,
        )
        probe_schedule = _make_batch_schedule(
            meta_train_enc,
            num_steps=(len(probe_steps) + len(config.meta_mid_growth_steps)) * 2 + 4,
            batch_size=config.batch_size,
            seed=p_seed * 211 + 29,
        )
        probe_cursor = 0

        with system.attached():
            optimizer = system.build_per_layer_optimizer(lr=config.lr, weight_decay=config.weight_decay)
            system.mark_window_start()

            for step in range(1, max_probe_step + 1):
                cur_lr = _cosine_lr(
                    config.lr,
                    step - 1,
                    config.total_steps,
                    config.warmup_steps,
                    config.min_lr_ratio,
                )
                system.apply_layer_controls(optimizer=optimizer, base_lr=cur_lr)
                with system.train_mode():
                    optimizer.zero_grad(set_to_none=True)
                    loss = _teacher_forcing_loss(runtime, schedule[step - 1])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                    optimizer.step()

                if step in probe_steps:
                    b1 = probe_schedule[probe_cursor]
                    b2 = probe_schedule[probe_cursor + 1]
                    probe_cursor += 2
                    stats = system.extract_neuron_features(
                        lambda b: _teacher_forcing_loss(runtime, b),
                        b1,
                        b2,
                    )
                    with system.eval_mode():
                        val_before = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
                    base_state = system.snapshot_state()
                    base_opt_state = _snapshot_adamw(optimizer, system.parameters())

                    candidate_defs = _propose_diverse_meta_candidates(
                        stats,
                        system,
                        k=config.meta_candidate_k,
                        target_count=config.meta_num_candidates,
                        seed=p_seed * 503 + step,
                    )
                    rollout_batches = schedule[step : step + config.meta_rollout_horizon]
                    cand_results: list[MetaSplitCandidate] = []

                    for label, idxs in candidate_defs:
                        system.restore_state(base_state)
                        cand_opt = _build_per_layer_adamw_from_snapshot(
                            system,
                            base_opt_state,
                            lr=cur_lr,
                            weight_decay=config.weight_decay,
                        )
                        selected_ids = [stats.neuron_ids[i] for i in idxs]
                        system.apply_split_event(
                            selected_ids,
                            conflict_dirs=stats.conflict_dirs,
                            epsilon_scale=config.epsilon_scale,
                            optimizer=cand_opt,
                            step=step,
                            fallback_seed=p_seed * 97 + step,
                        )
                        for h_i, rb in enumerate(rollout_batches):
                            lr_h = _cosine_lr(
                                config.lr,
                                step + h_i,
                                config.total_steps,
                                config.warmup_steps,
                                config.min_lr_ratio,
                            )
                            system.apply_layer_controls(optimizer=cand_opt, base_lr=lr_h)
                            with system.train_mode():
                                cand_opt.zero_grad(set_to_none=True)
                                r_loss = _teacher_forcing_loss(runtime, rb)
                                r_loss.backward()
                                torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                                cand_opt.step()

                        with system.eval_mode():
                            val_after = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
                        cand_results.append(
                            MetaSplitCandidate(
                                selected_indices=tuple(idxs),
                                realized_gain=float(val_before - val_after),
                                label=label,
                            )
                        )

                    system.restore_state(base_state)
                    optimizer = _build_per_layer_adamw_from_snapshot(
                        system,
                        base_opt_state,
                        lr=cur_lr,
                        weight_decay=config.weight_decay,
                    )

                    snap = MetaTrajectorySnapshot(
                        features=stats.features.clone(),
                        neuron_ids=stats.neuron_ids,
                        grad_norms=stats.grad_norms.clone(),
                        grad_conflicts=stats.grad_conflicts.clone(),
                        candidates=tuple(cand_results),
                        step=step,
                        probe_seed=int(p_seed),
                    )
                    snapshots.append(snap)
                    if log_fn is not None:
                        gains = [c.realized_gain for c in cand_results]
                        log_fn(
                            f"[E_psi meta] seed={p_seed} step={step} N={stats.features.shape[0]} "
                            f"ranks={list(stats.layer_ranks)} cands={len(cand_results)} "
                            f"gain=[{min(gains):.4f}, {max(gains):.4f}]"
                        )

                # Mid-trajectory widening so subsequent snapshots see diverse non-uniform widths & crowding!
                if step in config.meta_mid_growth_steps and config.meta_mid_growth_k > 0 and step < max_probe_step:
                    b1 = probe_schedule[probe_cursor]
                    b2 = probe_schedule[probe_cursor + 1]
                    probe_cursor += 2
                    mid_stats = system.extract_neuron_features(
                        lambda b: _teacher_forcing_loss(runtime, b),
                        b1,
                        b2,
                    )
                    gen_mid = torch.Generator(device="cpu").manual_seed(p_seed * 401 + step)
                    rand_scores = torch.rand(mid_stats.features.shape[0], generator=gen_mid)
                    chosen_mid = system.select_top_k_eligible(
                        mid_stats.neuron_ids,
                        rand_scores,
                        config.meta_mid_growth_k,
                    )
                    system.apply_split_event(
                        chosen_mid,
                        conflict_dirs=mid_stats.conflict_dirs,
                        epsilon_scale=config.epsilon_scale,
                        optimizer=optimizer,
                        step=step,
                        fallback_seed=p_seed * 31 + step,
                    )
                    system.mark_window_start()

    return snapshots


def _candidate_a_omega_actions(num_layers: int, *, seed: int) -> list[tuple[str, AntiOverfitControl]]:
    """4 diverse black-box probing actions covering relaxed, balanced, strong anti-overfit, and depth-graded."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 131 + 7)
    jitter = (torch.rand(num_layers, 3, generator=gen) - 0.5) * 0.04

    def _make(label: str, p_vals: list[float], lam_vals: list[float], lr_vals: list[float]) -> tuple[str, AntiOverfitControl]:
        norm = controls_to_norm(p_vals, lam_vals, lr_vals)
        norm = (norm + jitter).clamp(0.02, 0.98)
        p_out = tuple(float(v) for v in (norm[:, 0] * 0.40).tolist())
        lam_out = tuple(float(v) for v in (norm[:, 1] * 0.12).tolist())
        lr_out = tuple(float(v) for v in (0.25 + norm[:, 2] * 1.00).tolist())
        return label, AntiOverfitControl(p_drop=p_out, lambda_anchor=lam_out, lr_damp=lr_out, action_norm=norm)

    half = max(1, num_layers // 2)
    return [
        _make("relaxed_fast", [0.03] * num_layers, [0.004] * num_layers, [1.10] * num_layers),
        _make("moderate_balanced", [0.14] * num_layers, [0.025] * num_layers, [0.82] * num_layers),
        _make("strong_anti_overfit", [0.30] * num_layers, [0.085] * num_layers, [0.42] * num_layers),
        _make(
            "depth_graded_reg",
            [0.08 if l < half else 0.32 for l in range(num_layers)],
            [0.012 if l < half else 0.090 for l in range(num_layers)],
            [0.95 if l < half else 0.38 for l in range(num_layers)],
        ),
    ]


def collect_a_omega_meta_checkpoints(
    runtime: Any,
    dataset: EmergenceDatasetBundleV2,
    config: BenchmarkConfigV2,
    *,
    probe_seeds: Sequence[int],
    log_fn: Callable[[str], None] | None = None,
) -> list[AntiOverfitMetaCheckpoint]:
    """Collect real wide-channel overfitting trajectories on meta_train/meta_val for black-box A_omega pretraining."""
    meta_train_enc = _encode_tasks(runtime, dataset.meta_train)
    meta_val_enc = _encode_tasks(runtime, dataset.meta_val)
    meta_train_probe = meta_train_enc[: min(config.train_probe_size, len(meta_train_enc))]
    max_probe_step = max(config.a_omega_probe_steps)
    checkpoints: list[AntiOverfitMetaCheckpoint] = []

    for p_seed in probe_seeds:
        system = ExpandableTicketSystemV2(
            runtime.model,
            num_layers=config.num_layers,
            r_init=config.r_static_wide,
            r_max=config.r_max,
            alpha=config.alpha,
            seed=p_seed * 41 + 11,
        )
        total_steps = max_probe_step + config.a_omega_rollout_horizon + 4
        schedule = _make_batch_schedule(
            meta_train_enc,
            num_steps=total_steps,
            batch_size=config.batch_size,
            seed=p_seed * 149 + 19,
        )

        with system.attached():
            optimizer = system.build_per_layer_optimizer(lr=config.lr, weight_decay=config.weight_decay)
            with system.eval_mode():
                best_val_nll = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
            system.update_anchors()
            prev_gap: float | None = None

            for step in range(1, max_probe_step + 1):
                cur_lr = _cosine_lr(
                    config.lr,
                    step - 1,
                    config.total_steps,
                    config.warmup_steps,
                    config.min_lr_ratio,
                )
                system.apply_layer_controls(p_drops=[0.0] * config.num_layers, optimizer=optimizer, base_lr=cur_lr)
                with system.train_mode():
                    optimizer.zero_grad(set_to_none=True)
                    loss = _teacher_forcing_loss(runtime, schedule[step - 1])
                    loss.backward()
                    system.record_layer_grad_norms()
                    torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                    optimizer.step()

                if step in config.a_omega_probe_steps:
                    with system.eval_mode(capture_eval_z=True):
                        val_before = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
                    with system.eval_mode():
                        train_before, sharpness_before = _eval_nll_and_confidence(
                            runtime, meta_train_probe, batch_size=config.eval_batch_size
                        )
                    if val_before < best_val_nll:
                        best_val_nll = val_before
                        system.update_anchors()

                    gap_before = val_before - train_before
                    feats = build_layer_overfit_features(
                        train_nll=train_before,
                        val_nll=val_before,
                        prev_gap=prev_gap,
                        best_val_nll=best_val_nll,
                        step=step,
                        total_steps=config.total_steps,
                        confidence_sharpness=sharpness_before,
                        layer_telemetry=system.collect_layer_telemetry(),
                    )
                    prev_gap = gap_before

                    base_state = system.snapshot_state()
                    base_opt_state = _snapshot_adamw(optimizer, system.parameters())
                    rollout_batches = schedule[step : step + config.a_omega_rollout_horizon]
                    action_defs = _candidate_a_omega_actions(config.num_layers, seed=p_seed * 613 + step)
                    outcomes: list[AntiOverfitActionOutcome] = []

                    for a_label, ctrl in action_defs:
                        system.restore_state(base_state)
                        cand_opt = _build_per_layer_adamw_from_snapshot(
                            system,
                            base_opt_state,
                            lr=cur_lr,
                            weight_decay=config.weight_decay,
                        )
                        for h_i, rb in enumerate(rollout_batches):
                            lr_h = _cosine_lr(
                                config.lr,
                                step + h_i,
                                config.total_steps,
                                config.warmup_steps,
                                config.min_lr_ratio,
                            )
                            system.apply_layer_controls(
                                p_drops=ctrl.p_drop,
                                optimizer=cand_opt,
                                base_lr=lr_h,
                                lr_damps=ctrl.lr_damp,
                            )
                            with system.train_mode():
                                cand_opt.zero_grad(set_to_none=True)
                                r_loss = _teacher_forcing_loss(runtime, rb) + system.l2_sp_loss(ctrl.lambda_anchor)
                                r_loss.backward()
                                torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                                cand_opt.step()

                        with system.eval_mode():
                            val_after = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
                            train_after = _eval_nll(runtime, meta_train_probe, batch_size=config.eval_batch_size)
                        delta_val = val_after - val_before
                        delta_gap = (val_after - train_after) - gap_before
                        util = compute_generalization_utility(delta_val, delta_gap)
                        outcomes.append(
                            AntiOverfitActionOutcome(
                                action_norm=ctrl.action_norm.clone(),
                                realized_utility=util,
                                delta_val_nll=float(delta_val),
                                delta_gap=float(delta_gap),
                                label=a_label,
                            )
                        )

                    system.restore_state(base_state)
                    optimizer = _build_per_layer_adamw_from_snapshot(
                        system,
                        base_opt_state,
                        lr=cur_lr,
                        weight_decay=config.weight_decay,
                    )
                    checkpoints.append(
                        AntiOverfitMetaCheckpoint(
                            features=feats.clone(),
                            outcomes=tuple(outcomes),
                            step=step,
                            probe_seed=int(p_seed),
                        )
                    )
                    if log_fn is not None:
                        best_o = max(outcomes, key=lambda o: o.realized_utility)
                        log_fn(
                            f"[A_omega meta] seed={p_seed} step={step} val={val_before:.4f} gap={gap_before:+.4f} "
                            f"best_act={best_o.label} (U={best_o.realized_utility:+.4f})"
                        )

    return checkpoints


def _run_single_arm(
    runtime: Any,
    *,
    arm_name: str,
    seed: int,
    config: BenchmarkConfigV2,
    eval_train_probe_enc: Sequence[tuple[list[int], list[int]]],
    eval_val_enc: Sequence[tuple[list[int], list[int]]],
    heldout_test_tasks: Sequence[EmergenceTaskV2],
    heldout_test_enc: Sequence[tuple[list[int], list[int]]],
    lm_test_tasks: Sequence[EmergenceTaskV2],
    frozen_lm_nll: float,
    train_schedule: Sequence[Sequence[tuple[list[int], list[int]]]],
    probe_schedule: Sequence[Sequence[tuple[list[int], list[int]]]],
    probe_logit_ids: list[int],
    e_psi_trainer_template: OnlinePredictorTrainerV2 | None,
    a_omega_trainer_template: AntiOverfitTrainer | None,
) -> dict[str, Any]:
    """Execute one arm of the 6-arm 2x2 factorial benchmark for one seed."""
    is_wide_static = arm_name in (
        "arm0_static_wide_442k",
        "arm2_static_wide_static_reg",
        "arm4_static_wide_a_omega_only",
    )
    is_widening_arm = arm_name in (
        "arm3_e_psi_widening_only",
        "arm5_dual_neural_e_psi_plus_a_omega",
    )
    uses_a_omega = arm_name in (
        "arm4_static_wide_a_omega_only",
        "arm5_dual_neural_e_psi_plus_a_omega",
    )
    is_static_reg = arm_name == "arm2_static_wide_static_reg"

    r_init = config.r_static_wide if is_wide_static else config.r_init
    arm_wd = config.static_reg_weight_decay if is_static_reg else config.weight_decay
    init_p_drop = config.static_reg_dropout if is_static_reg else 0.0

    system = ExpandableTicketSystemV2(
        runtime.model,
        num_layers=config.num_layers,
        r_init=r_init,
        r_max=config.r_max,
        alpha=config.alpha,
        p_drop=init_p_drop,
        seed=seed * 1009 + 19,
    )

    arm_e_psi: EmergencePredictorNetV2 | None = None
    arm_e_psi_trainer: OnlinePredictorTrainerV2 | None = None
    if is_widening_arm:
        if e_psi_trainer_template is None:
            raise ValueError(f"{arm_name} requires a pretrained OnlinePredictorTrainerV2")
        arm_e_psi, arm_e_psi_trainer = e_psi_trainer_template.clone_for_eval_run()

    arm_a_omega: AntiOverfitNet | None = None
    arm_a_omega_trainer: AntiOverfitTrainer | None = None
    if uses_a_omega:
        if a_omega_trainer_template is None:
            raise ValueError(f"{arm_name} requires a pretrained AntiOverfitTrainer")
        arm_a_omega, arm_a_omega_trainer = a_omega_trainer_template.clone_for_eval_run()

    guardrail: BestValGuardrail | None = None
    if uses_a_omega:
        guardrail = BestValGuardrail(
            rebound_redline=config.guardrail_rebound_redline,
            patience_windows=config.guardrail_patience_windows,
            enable_mid_rollback=True,
        )
    elif is_static_reg:
        # Classic static reg hard baseline: fixed dropout=0.15 + wd=0.05 + best-val snapshot restore!
        guardrail = BestValGuardrail(
            rebound_redline=config.guardrail_rebound_redline,
            patience_windows=config.guardrail_patience_windows,
            enable_mid_rollback=False,
        )

    probe_tensor = torch.tensor([probe_logit_ids], dtype=torch.long, device=runtime.device)

    def _probe_logits() -> torch.Tensor:
        return runtime.forward(probe_tensor).logits

    val_curve: dict[str, float] = {}
    split_events: list[dict[str, Any]] = []
    e_psi_online_updates: list[dict[str, float]] = []
    a_omega_trajectory: list[dict[str, Any]] = []
    a_omega_online_updates: list[dict[str, float]] = []
    active_param_trace: list[int] = []
    max_split_shock = 0.0
    probe_cursor = 0

    pending_e_psi_obs: tuple[torch.Tensor, tuple[int, ...], float] | None = None
    pending_a_omega_obs: tuple[torch.Tensor, torch.Tensor, float, float] | None = None

    cur_p_drops: tuple[float, ...] = tuple([init_p_drop] * config.num_layers)
    cur_lambdas: tuple[float, ...] = tuple([0.0] * config.num_layers)
    cur_lr_damps: tuple[float, ...] = tuple([1.0] * config.num_layers)
    prev_gap: float | None = None
    a_omega_explore_gen = torch.Generator(device="cpu").manual_seed(seed * 7331 + 43)

    t0 = perf_counter()
    with system.attached():
        with system.eval_mode():
            val_step0 = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
        val_curve["0"] = val_step0
        if guardrail is not None:
            guardrail.reset_for_new_width(step=0, val_nll=val_step0, system=system)

        optimizer = system.build_per_layer_optimizer(lr=config.lr, weight_decay=arm_wd)
        system.mark_window_start()

        for step in range(1, config.total_steps + 1):
            active_param_trace.append(system.total_trainable_params)
            base_lr = _cosine_lr(
                config.lr,
                step - 1,
                config.total_steps,
                config.warmup_steps,
                config.min_lr_ratio,
            )
            system.apply_layer_controls(
                p_drops=cur_p_drops,
                optimizer=optimizer,
                base_lr=base_lr,
                lr_damps=cur_lr_damps,
            )

            with system.train_mode():
                optimizer.zero_grad(set_to_none=True)
                loss = _teacher_forcing_loss(runtime, train_schedule[step - 1])
                if uses_a_omega:
                    loss = loss + system.l2_sp_loss(cur_lambdas)
                loss.backward()
                system.record_layer_grad_norms()
                torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                optimizer.step()

            is_eval_cp = step in config.eval_checkpoints
            is_window_step = (step % config.window_steps == 0)
            need_val = is_eval_cp or (is_window_step and (uses_a_omega or is_static_reg))

            cur_val_nll: float | None = None
            cur_train_nll: float | None = None
            cur_sharpness: float = 0.0

            if need_val:
                with system.eval_mode(capture_eval_z=uses_a_omega):
                    cur_val_nll = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
                if is_eval_cp:
                    val_curve[str(step)] = cur_val_nll

                if uses_a_omega:
                    with system.eval_mode():
                        cur_train_nll, cur_sharpness = _eval_nll_and_confidence(
                            runtime, eval_train_probe_enc, batch_size=config.eval_batch_size
                        )
                    cur_gap = float(cur_val_nll - cur_train_nll)

                    # Record causal outcome for previous A_omega window before updating controls
                    if pending_a_omega_obs is not None and arm_a_omega_trainer is not None:
                        prev_feat, prev_act, prev_val, prev_g = pending_a_omega_obs
                        util = compute_generalization_utility(cur_val_nll - prev_val, cur_gap - prev_g)
                        arm_a_omega_trainer.record_online_experience(prev_feat, prev_act, util)
                        pending_a_omega_obs = None

                        if step % config.a_omega_online_update_interval == 0:
                            upd = arm_a_omega_trainer.online_self_update(steps=config.a_omega_online_steps)
                            upd["step"] = float(step)
                            upd["last_utility"] = float(util)
                            a_omega_online_updates.append(upd)

                # Guardrail observe (updates best_val snapshot & L2-SP anchors, or rolls back on consecutive rebound)
                if guardrail is not None:
                    guard_res = guardrail.observe(
                        step=step,
                        val_nll=cur_val_nll,
                        system=system,
                        optimizer=optimizer,
                    )
                    if guard_res["action"] == "rollback":
                        # After 0.0-drift rollback, refresh cur_val_nll to exact restored val_nll
                        cur_val_nll = float(guard_res["restored_val_nll"])
                        if is_eval_cp:
                            val_curve[str(step)] = cur_val_nll
                        if uses_a_omega:
                            with system.eval_mode(capture_eval_z=True):
                                _ = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
                            with system.eval_mode():
                                cur_train_nll, cur_sharpness = _eval_nll_and_confidence(
                                    runtime, eval_train_probe_enc, batch_size=config.eval_batch_size
                                )

                # Online E_psi self-update from realized eval_val gain over the previous widening window
                if (
                    is_widening_arm
                    and is_eval_cp
                    and arm_e_psi_trainer is not None
                    and pending_e_psi_obs is not None
                ):
                    prev_feats, prev_idxs, prev_val = pending_e_psi_obs
                    realized_gain = float(prev_val - cur_val_nll)
                    upd_e = arm_e_psi_trainer.online_self_update(
                        prev_feats,
                        prev_idxs,
                        realized_gain,
                        steps=config.online_e_psi_steps,
                    )
                    upd_e["step"] = float(step)
                    upd_e["realized_val_gain"] = realized_gain
                    e_psi_online_updates.append(upd_e)
                    pending_e_psi_obs = None

            # E_psi Zero-Shock Widening Event (16 -> 36 -> 56 -> 76 -> 96)
            if is_widening_arm and step in config.growth_steps:
                # For arm5 (with guardrail): restore best-val snapshot of current phase BEFORE zero-shock split
                # so the new width inherits the exact best generalization state with 0.0 drift!
                if guardrail is not None and cur_val_nll is not None:
                    pre_rb = guardrail.restore_best_if_better(
                        step=step,
                        cur_val_nll=cur_val_nll,
                        system=system,
                        optimizer=optimizer,
                        trigger="pre_split_best_preserve",
                    )
                    if pre_rb is not None:
                        cur_val_nll = float(pre_rb["restored_val_nll"])

                b1 = probe_schedule[probe_cursor]
                b2 = probe_schedule[probe_cursor + 1]
                probe_cursor += 2
                stats = system.extract_neuron_features(
                    lambda b: _teacher_forcing_loss(runtime, b),
                    b1,
                    b2,
                )
                assert arm_e_psi is not None
                with torch.no_grad():
                    scores = arm_e_psi(stats.features)

                selected_ids = system.select_top_k_eligible(
                    stats.neuron_ids,
                    scores,
                    config.split_per_event,
                    allow_multi_round=True,
                )
                id_to_pos = {nid: idx for idx, nid in enumerate(stats.neuron_ids)}
                # Unique parent positions for E_psi online feedback
                selected_positions = tuple(dict.fromkeys(id_to_pos[nid] for nid in selected_ids))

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
                val_at_split = cur_val_nll
                if val_at_split is None:
                    with system.eval_mode():
                        val_at_split = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
                pending_e_psi_obs = (stats.features.clone(), selected_positions, float(val_at_split))
                system.mark_window_start()
                if guardrail is not None:
                    # Anchor new width phase at exact zero-shock post-split state (preserves R_final=96 parity!)
                    guardrail.reset_for_new_width(step=step, val_nll=float(val_at_split), system=system)
                    # Clear pending A_omega transition across width jump so A_omega updates see clean same-width transitions
                    pending_a_omega_obs = None

            # A_omega real-time control emission at window boundaries (after any split so width_ratio is fresh!)
            if uses_a_omega and is_window_step and step < config.total_steps:
                assert arm_a_omega is not None and guardrail is not None
                assert cur_val_nll is not None and cur_train_nll is not None
                gap_now = float(cur_val_nll - cur_train_nll)
                feats = build_layer_overfit_features(
                    train_nll=cur_train_nll,
                    val_nll=cur_val_nll,
                    prev_gap=prev_gap,
                    best_val_nll=guardrail.best_val_nll,
                    step=step,
                    total_steps=config.total_steps,
                    confidence_sharpness=cur_sharpness,
                    layer_telemetry=system.collect_layer_telemetry(),
                )
                ctrl = arm_a_omega.predict_control(
                    feats,
                    explore_std=config.a_omega_explore_std,
                    generator=a_omega_explore_gen,
                )
                cur_p_drops = ctrl.p_drop
                cur_lambdas = ctrl.lambda_anchor
                cur_lr_damps = ctrl.lr_damp

                a_omega_trajectory.append(
                    {
                        "step": int(step),
                        "train_nll": float(cur_train_nll),
                        "val_nll": float(cur_val_nll),
                        "gen_gap": float(gap_now),
                        "delta_gen_gap": 0.0 if prev_gap is None else float(gap_now - prev_gap),
                        "best_val_nll": float(guardrail.best_val_nll),
                        "mean_p_drop": float(mean(cur_p_drops)),
                        "mean_lambda_anchor": float(mean(cur_lambdas)),
                        "mean_lr_damp": float(mean(cur_lr_damps)),
                        "per_layer_p_drop": [round(v, 5) for v in cur_p_drops],
                        "per_layer_lambda_anchor": [round(v, 5) for v in cur_lambdas],
                        "per_layer_lr_damp": [round(v, 5) for v in cur_lr_damps],
                    }
                )
                pending_a_omega_obs = (feats.clone(), ctrl.action_norm.clone(), float(cur_val_nll), float(gap_now))
                prev_gap = gap_now

        # End-of-training best-validation snapshot restore for guardrail arms (arm2, arm4, arm5)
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

        # Final clean eval-mode metrics across ALL 6 arms on identical footing (dropout OFF)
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
        "max_split_logit_shock": float(max_split_shock),
        "max_rollback_weight_drift": float(max_rb_drift),
        "rollback_events": rb_events,
        "split_events": split_events,
        "e_psi_online_updates": e_psi_online_updates,
        "a_omega_trajectory": a_omega_trajectory,
        "a_omega_trajectory_summary": summarize_a_omega_trajectory(a_omega_trajectory) if uses_a_omega else None,
        "a_omega_online_updates": a_omega_online_updates,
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


def run_emergence_widening_v2_benchmark(
    runtime: Any,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    config: BenchmarkConfigV2 | None = None,
    quick: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the complete Item #34 6-arm 2x2 factorial dual-neural benchmark."""
    bench_t0 = perf_counter()
    if config is None:
        config = BenchmarkConfigV2.quick_preset() if quick else BenchmarkConfigV2()

    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    dataset = build_emergence_dataset_v2(quick=quick)
    _log(
        "Dataset v2 ready (4 skills, 0-overlap verified): "
        f"meta_train={len(dataset.meta_train)}, meta_val={len(dataset.meta_val)}, "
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

    # Stage 1a: Offline meta-trajectory collection & anti-overfit E_psi pretraining (meta_train/meta_val ONLY)
    e_psi_t0 = perf_counter()
    _log("Stage 1a: Collecting >=16 diverse meta-trajectories for anti-overfit E_psi...")
    e_train_snaps = collect_e_psi_meta_trajectories(
        runtime,
        dataset,
        config,
        probe_seeds=config.meta_train_probe_seeds,
        probe_steps=config.meta_train_probe_steps,
        log_fn=log_fn,
    )
    e_es_val_snaps = collect_e_psi_meta_trajectories(
        runtime,
        dataset,
        config,
        probe_seeds=config.meta_es_val_probe_seeds,
        probe_steps=config.meta_eval_probe_steps,
        log_fn=log_fn,
    )
    e_holdout_snaps = collect_e_psi_meta_trajectories(
        runtime,
        dataset,
        config,
        probe_seeds=config.meta_holdout_probe_seeds,
        probe_steps=config.meta_eval_probe_steps,
        log_fn=log_fn,
    )

    e_psi = EmergencePredictorNetV2(
        input_dim=FEATURE_DIM,
        hidden_dim=24,
        num_heads=4,
        feature_dropout=config.e_psi_feature_dropout,
    )
    if e_psi.parameter_bytes >= 64 * 1024:
        raise RuntimeError(f"E_psi exceeds 64 KB budget: {e_psi.parameter_bytes} bytes")
    e_psi_trainer = OnlinePredictorTrainerV2(e_psi, weight_decay=config.e_psi_weight_decay)
    e_psi_pretrain_audit = e_psi_trainer.pretrain(
        e_train_snaps,
        val_snapshots=e_es_val_snaps,
        max_epochs=config.e_psi_max_epochs,
        patience=config.e_psi_patience,
        seed=77,
    )
    e_psi_rank_corr = e_psi_trainer.evaluate_rank_correlation(e_holdout_snaps, random_seed=1234)
    e_psi_pretrain_wall_seconds = perf_counter() - e_psi_t0

    _log(
        f"E_psi pretrained in {e_psi_pretrain_wall_seconds:.1f}s "
        f"({e_psi.parameter_count} params, {e_psi.parameter_bytes}B, best_ep={e_psi_pretrain_audit['best_epoch']}): "
        f"meta-holdout Spearman E_psi={e_psi_rank_corr['e_psi_spearman_mean']:.3f} "
        f"(pooled={e_psi_rank_corr['e_psi_spearman_pooled']:.3f}) vs "
        f"grad_conflict={e_psi_rank_corr['grad_conflict_heuristic_spearman_mean']:.3f} "
        f"vs random={e_psi_rank_corr['random_spearman_mean']:.3f} (Item #33 was -0.491)"
    )

    # Stage 1b: Offline black-box meta-pretraining for AntiOverfitNet A_omega (meta_train/meta_val ONLY)
    a_omega_t0 = perf_counter()
    _log("Stage 1b: Collecting wide-channel overfitting rollouts for AntiOverfitNet A_omega...")
    a_train_ckpts = collect_a_omega_meta_checkpoints(
        runtime,
        dataset,
        config,
        probe_seeds=config.a_omega_train_probe_seeds,
        log_fn=log_fn,
    )
    a_val_ckpts = collect_a_omega_meta_checkpoints(
        runtime,
        dataset,
        config,
        probe_seeds=config.a_omega_val_probe_seeds,
        log_fn=log_fn,
    )

    a_omega = AntiOverfitNet(input_dim=ANTI_OVERFIT_FEATURE_DIM, hidden_dim=32, num_heads=4)
    if a_omega.parameter_bytes >= 48 * 1024:
        raise RuntimeError(f"A_omega exceeds 48 KB budget: {a_omega.parameter_bytes} bytes")
    a_omega_trainer = AntiOverfitTrainer(a_omega)
    a_omega_pretrain_audit = a_omega_trainer.pretrain(
        a_train_ckpts,
        val_checkpoints=a_val_ckpts,
        max_epochs=config.a_omega_max_epochs,
        patience=config.a_omega_patience,
        seed=88,
    )
    a_omega_pretrain_wall_seconds = perf_counter() - a_omega_t0
    _log(
        f"A_omega pretrained in {a_omega_pretrain_wall_seconds:.1f}s "
        f"({a_omega.parameter_count} params, {a_omega.parameter_bytes}B, best_ep={a_omega_pretrain_audit['best_epoch']}): "
        f"val_loss={a_omega_pretrain_audit['best_val_loss']}, "
        f"val_pred_std={a_omega_pretrain_audit['val_pred_norm_std']}"
    )

    # Probe prompt IDs for exact zero-shock logit check at every widening event
    probe_logit_ids = list(eval_val_enc[0][0])[:64]

    # Stage 2: 6-Arm 2x2 Factorial Equal-Parameter Benchmark across all seeds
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
            run_rec = _run_single_arm(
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
                e_psi_trainer_template=e_psi_trainer if arm_name in ("arm3_e_psi_widening_only", "arm5_dual_neural_e_psi_plus_a_omega") else None,
                a_omega_trainer_template=a_omega_trainer if arm_name in ("arm4_static_wide_a_omega_only", "arm5_dual_neural_e_psi_plus_a_omega") else None,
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
                f"ranks={run_rec['final_layer_ranks']}, "
                f"rb={len(run_rec['rollback_events'])}, "
                f"shock={run_rec['max_split_logit_shock']:.2e}, "
                f"wall={run_rec['train_wall_seconds']:.1f}s"
            )

    # Exact final parameter parity audit: arm0 == arm2 == arm3 == arm4 == arm5 across every seed!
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

    # Aggregate A_omega dynamic control audit across arm4 & arm5
    all_a_omega_traj = [
        row
        for arm in ("arm4_static_wide_a_omega_only", "arm5_dual_neural_e_psi_plus_a_omega")
        for r in per_arm_runs[arm]
        for row in r["a_omega_trajectory"]
    ]
    a_omega_control_dynamics = {
        "arm4_per_seed_summaries": [r["a_omega_trajectory_summary"] for r in per_arm_runs["arm4_static_wide_a_omega_only"]],
        "arm5_per_seed_summaries": [r["a_omega_trajectory_summary"] for r in per_arm_runs["arm5_dual_neural_e_psi_plus_a_omega"]],
        "pooled_summary": summarize_a_omega_trajectory(all_a_omega_traj),
    }

    # Aggregate 6-arm summaries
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
            "avg_active_params_over_training": _mean_std([r["avg_active_params_over_training"] for r in rows]),
            "train_wall_seconds": _mean_std([r["train_wall_seconds"] for r in rows]),
            "max_split_logit_shock": float(max(r["max_split_logit_shock"] for r in rows)),
            "max_rollback_weight_drift": float(max(r["max_rollback_weight_drift"] for r in rows)),
            "total_rollback_events": int(sum(len(r["rollback_events"]) for r in rows)),
        }

    # Litmus verdicts: arm5 vs all 5 other arms + 2x2 factorial main effects & interaction
    arm5_rows = per_arm_runs["arm5_dual_neural_e_psi_plus_a_omega"]
    litmus_verdicts = {
        "arm5_vs_arm0_static_wide_442k": _compare_arm_pair(arm5_rows, per_arm_runs["arm0_static_wide_442k"]),
        "arm5_vs_arm1_static_narrow_74k": _compare_arm_pair(arm5_rows, per_arm_runs["arm1_static_narrow_74k"]),
        "arm5_vs_arm2_static_wide_static_reg": _compare_arm_pair(arm5_rows, per_arm_runs["arm2_static_wide_static_reg"]),
        "arm5_vs_arm3_e_psi_widening_only": _compare_arm_pair(arm5_rows, per_arm_runs["arm3_e_psi_widening_only"]),
        "arm5_vs_arm4_static_wide_a_omega_only": _compare_arm_pair(arm5_rows, per_arm_runs["arm4_static_wide_a_omega_only"]),
        "factorial_2x2_effects": {
            "e_psi_only_vs_static_wide": _compare_arm_pair(
                per_arm_runs["arm3_e_psi_widening_only"], per_arm_runs["arm0_static_wide_442k"]
            ),
            "a_omega_only_vs_static_wide": _compare_arm_pair(
                per_arm_runs["arm4_static_wide_a_omega_only"], per_arm_runs["arm0_static_wide_442k"]
            ),
            "a_omega_only_vs_classic_static_reg": _compare_arm_pair(
                per_arm_runs["arm4_static_wide_a_omega_only"], per_arm_runs["arm2_static_wide_static_reg"]
            ),
            "dual_synergy_interaction_nll": float(
                (arm_summaries["arm5_dual_neural_e_psi_plus_a_omega"]["heldout_test_nll"]["mean"]
                 - arm_summaries["arm4_static_wide_a_omega_only"]["heldout_test_nll"]["mean"])
                - (arm_summaries["arm3_e_psi_widening_only"]["heldout_test_nll"]["mean"]
                   - arm_summaries["arm0_static_wide_442k"]["heldout_test_nll"]["mean"])
            ),
        },
    }

    assert_zero_hooks(runtime.model)
    pristine_audit = runtime.assert_pristine(deep=True) if hasattr(runtime, "assert_pristine") else {"mock": True}

    total_wall_seconds = perf_counter() - bench_t0
    return {
        "schema_version": "emergence_widening_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": bool(quick),
        "seeds": [int(s) for s in seeds],
        "config": asdict(config),
        "model_identity": getattr(runtime, "identity", {"mock": True}),
        "dataset_audit": {
            "zero_overlap_audit": dataset.zero_overlap_audit,
            "split_manifest": dataset.split_manifest,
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
        "physics_and_meta_audit": {
            "max_split_logit_shock": float(global_max_split_shock),
            "zero_shock_verified": bool(global_max_split_shock < 1e-4),
            "exact_final_param_parity_verified": bool(exact_final_param_parity_verified),
            "final_param_counts_by_parity_arm": parity_counts,
            "narrow_floor_trainable_params": int(arm_summaries["arm1_static_narrow_74k"]["final_trainable_params"]),
            "max_rollback_weight_drift": float(global_max_rollback_drift),
            "zero_drift_rollback_verified": bool(global_max_rollback_drift == 0.0),
            "e_psi_architecture": {
                "feature_dim": FEATURE_DIM,
                "feature_names": list(FEATURE_NAMES),
                "hidden_dim": e_psi.hidden_dim,
                "num_heads": e_psi.num_heads,
                "feature_dropout": e_psi.feature_dropout_p,
                "parameter_count": e_psi.parameter_count,
                "parameter_bytes": e_psi.parameter_bytes,
                "under_64kb_verified": bool(e_psi.parameter_bytes < 64 * 1024),
            },
            "e_psi_pretrain": e_psi_pretrain_audit,
            "e_psi_rank_correlation": e_psi_rank_corr,
            "e_psi_pretrain_wall_seconds": float(e_psi_pretrain_wall_seconds),
            "a_omega_architecture": {
                "feature_dim": ANTI_OVERFIT_FEATURE_DIM,
                "feature_names": list(ANTI_OVERFIT_FEATURE_NAMES),
                "hidden_dim": a_omega.hidden_dim,
                "num_heads": a_omega.num_heads,
                "parameter_count": a_omega.parameter_count,
                "parameter_bytes": a_omega.parameter_bytes,
                "under_48kb_verified": bool(a_omega.parameter_bytes < 48 * 1024),
            },
            "a_omega_param_bytes": int(a_omega.parameter_bytes),
            "a_omega_pretrain": a_omega_pretrain_audit,
            "a_omega_pretrain_wall_seconds": float(a_omega_pretrain_wall_seconds),
            "a_omega_control_dynamics": a_omega_control_dynamics,
            "backbone_pristine_audit": pristine_audit,
            "lingering_hooks": 0,
        },
        "arm_summaries": arm_summaries,
        "per_seed_runs": per_arm_runs,
        "litmus_verdicts": litmus_verdicts,
        "total_wall_seconds": float(total_wall_seconds),
    }
