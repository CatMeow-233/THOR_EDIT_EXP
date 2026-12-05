"""Item #33 5-Arm Equal-Parameter Real-Qwen Benchmark: Neural Emergence Predictor E_psi + Ticket Widening."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from statistics import mean, stdev
from time import perf_counter
from typing import Any, Callable, Sequence

import torch
from torch.nn import functional as F

from .datasets import EmergenceDatasetBundle, EmergenceTask, build_emergence_dataset, verify_task_answer
from .emergence_predictor import (
    FEATURE_DIM,
    FEATURE_NAMES,
    EmergencePredictorNet,
    MetaSplitCandidate,
    MetaTrajectorySnapshot,
    OnlinePredictorTrainer,
    grad_conflict_heuristic_scores,
)
from .expandable_channels import ExpandableTicketSystem
from .guards import assert_zero_hooks

ARM_NAMES: tuple[str, ...] = (
    "arm0_static_wide_equal_params",
    "arm1_static_narrow_floor",
    "arm2_random_widening",
    "arm3_grad_conflict_heuristic",
    "arm4_neural_emergence_widener",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration for the strict equal-parameter, equal-step 5-arm litmus benchmark."""

    num_layers: int = 8
    r_init: int = 2
    r_static_wide: int = 6
    r_max: int = 16
    alpha: float = 1.0
    total_steps: int = 80
    growth_steps: tuple[int, ...] = (16, 32, 48, 64)
    split_per_event: int = 8
    eval_checkpoints: tuple[int, ...] = (16, 32, 48, 64, 80)
    batch_size: int = 4
    lr: float = 1.5e-3
    min_lr_ratio: float = 0.15
    warmup_steps: int = 6
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    epsilon_scale: float = 0.05
    # Meta-trajectory E_psi pretraining config (strictly on meta_train / meta_val)
    meta_train_probe_seeds: tuple[int, ...] = (101, 102, 103)
    meta_eval_probe_seeds: tuple[int, ...] = (104, 105)
    meta_probe_steps: tuple[int, ...] = (12, 24)
    meta_mid_growth_step: int = 16
    meta_mid_growth_k: int = 8
    meta_rollout_horizon: int = 6
    meta_candidate_k: int = 8
    meta_pretrain_epochs: int = 80
    online_update_steps: int = 2
    max_new_tokens: int = 10
    eval_batch_size: int = 16
    lm_max_tokens: int = 128

    @classmethod
    def quick_preset(cls, *, num_layers: int = 8) -> "BenchmarkConfig":
        return cls(
            num_layers=num_layers,
            r_init=2,
            r_static_wide=6,
            r_max=16,
            alpha=1.0,
            total_steps=16,
            growth_steps=(4, 8, 12, 14),
            split_per_event=num_layers,  # keeps r_init + 4*split == r_static_wide*num_layers when r_init=2, r_static_wide=6
            eval_checkpoints=(4, 8, 12, 14, 16),
            batch_size=2,
            lr=1.5e-3,
            warmup_steps=2,
            meta_train_probe_seeds=(101,),
            meta_eval_probe_seeds=(102,),
            meta_probe_steps=(4,),
            meta_mid_growth_step=999,
            meta_mid_growth_k=0,
            meta_rollout_horizon=2,
            meta_candidate_k=max(2, num_layers // 2),
            meta_pretrain_epochs=25,
            online_update_steps=2,
            max_new_tokens=8,
            eval_batch_size=8,
            lm_max_tokens=64,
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


def _encode_tasks(runtime: Any, tasks: Sequence[EmergenceTask]) -> list[tuple[list[int], list[int]]]:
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


def _teacher_forcing_loss(runtime: Any, batch: Sequence[tuple[list[int], list[int]]]) -> torch.Tensor:
    logprobs = runtime.teacher_forcing_batch(batch)
    return -torch.cat(logprobs).mean()


@torch.no_grad()
def _eval_nll(
    runtime: Any,
    encoded: Sequence[tuple[list[int], list[int]]],
    *,
    batch_size: int = 16,
) -> float:
    lps: list[torch.Tensor] = []
    for i in range(0, len(encoded), batch_size):
        lps.extend(runtime.teacher_forcing_batch(encoded[i : i + batch_size]))
    val = float(-torch.cat(lps).mean().item())
    _sync(runtime.device)
    return val


@torch.no_grad()
def _eval_lm_nll(
    runtime: Any,
    lm_tasks: Sequence[EmergenceTask],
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
    tasks: Sequence[EmergenceTask],
    *,
    max_new_tokens: int = 10,
    chunk_size: int = 16,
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


def _build_adamw_from_snapshot(
    params: Sequence[torch.nn.Parameter],
    opt_snap: Sequence[dict[str, Any]],
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    opt = torch.optim.AdamW(list(params), lr=lr, weight_decay=weight_decay)
    for p, st in zip(params, opt_snap, strict=True):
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
    system: ExpandableTicketSystem,
    *,
    k: int,
    seed: int,
) -> list[tuple[str, list[int]]]:
    """Generate diverse candidate neuron subsets covering layer depths, feature criteria, and random sets."""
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
        sub = _eligible_subset(raw_order)
        if len(sub) == k:
            key = tuple(sorted(sub))
            if key not in seen:
                seen.add(key)
                candidates.append((label, sub))

    # 1. Layer-band focused subsets (so E_psi learns genuine layer-depth emergence sensitivity)
    half = max(1, num_layers // 2)
    q1 = max(1, num_layers // 4)
    q3 = min(num_layers, max(q1 + 1, num_layers - q1))
    band_sets: list[tuple[str, set[int]]] = [
        ("layer_band_lower", set(range(0, half))),
        ("layer_band_upper", set(range(half, num_layers))),
        ("layer_band_middle", set(range(q1, q3))),
        ("layer_band_edges", set(range(0, q1)) | set(range(q3, num_layers))),
    ]
    for b_label, layer_set in band_sets:
        in_band = [i for i, (l_idx, _) in enumerate(neuron_ids) if l_idx in layer_set]
        out_band = [i for i, (l_idx, _) in enumerate(neuron_ids) if l_idx not in layer_set]
        in_band.sort(key=lambda i: float(stats.grad_norms[i].item()), reverse=True)
        out_band.sort(key=lambda i: float(stats.grad_norms[i].item()), reverse=True)
        _add(b_label, in_band + out_band)

    # 2. Single-feature top-k probes (gradient norm, conflict, heuristic, taylor, spikiness, velocity)
    heur = grad_conflict_heuristic_scores(stats.grad_norms, stats.grad_conflicts)
    feature_orders = [
        ("top_grad_norm", torch.argsort(stats.grad_norms, descending=True).tolist()),
        ("top_grad_conflict", torch.argsort(stats.grad_conflicts, descending=True).tolist()),
        ("top_heur_g_conflict", torch.argsort(heur, descending=True).tolist()),
        ("top_taylor_ablation", torch.argsort(feats[:, 7], descending=True).tolist()),
        ("top_weight_velocity", torch.argsort(feats[:, 6], descending=True).tolist()),
        ("top_act_spikiness", torch.argsort(feats[:, 2], descending=True).tolist()),
    ]
    for label, order in feature_orders:
        _add(label, order)

    # 3. Diverse random subsets to complete at least 12 candidates per snapshot
    target_count = 12
    attempt = 0
    while len(candidates) < target_count and attempt < 40:
        attempt += 1
        perm = torch.randperm(n, generator=gen).tolist()
        _add(f"random_{attempt}", perm)

    return candidates


def collect_meta_trajectories(
    runtime: Any,
    dataset: EmergenceDatasetBundle,
    config: BenchmarkConfig,
    *,
    probe_seeds: Sequence[int],
    log_fn: Callable[[str], None] | None = None,
) -> list[MetaTrajectorySnapshot]:
    """Collect real causal widening trajectories on meta_train/meta_val (zero overlap with eval splits)."""
    meta_train_enc = _encode_tasks(runtime, dataset.meta_train)
    meta_val_enc = _encode_tasks(runtime, dataset.meta_val)
    max_probe_step = max(config.meta_probe_steps)
    snapshots: list[MetaTrajectorySnapshot] = []

    for p_seed in probe_seeds:
        system = ExpandableTicketSystem(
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
        # Disjoint probe micro-batches for feature extraction
        probe_schedule = _make_batch_schedule(
            meta_train_enc,
            num_steps=len(config.meta_probe_steps) * 2 + 4,
            batch_size=config.batch_size,
            seed=p_seed * 211 + 29,
        )
        probe_cursor = 0

        with system.attached():
            optimizer = torch.optim.AdamW(
                system.parameters(),
                lr=config.lr,
                weight_decay=config.weight_decay,
            )
            system.mark_window_start()

            for step in range(1, max_probe_step + 1):
                cur_lr = _cosine_lr(
                    config.lr,
                    step - 1,
                    config.total_steps,
                    config.warmup_steps,
                    config.min_lr_ratio,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.zero_grad(set_to_none=True)
                loss = _teacher_forcing_loss(runtime, schedule[step - 1])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                optimizer.step()

                # Optional mid-growth so later probe steps observe non-uniform crowding ratios
                if step == config.meta_mid_growth_step and config.meta_mid_growth_k > 0:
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

                if step in config.meta_probe_steps:
                    b1 = probe_schedule[probe_cursor]
                    b2 = probe_schedule[probe_cursor + 1]
                    probe_cursor += 2
                    stats = system.extract_neuron_features(
                        lambda b: _teacher_forcing_loss(runtime, b),
                        b1,
                        b2,
                    )
                    val_before = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
                    base_state = system.snapshot_state()
                    base_opt_state = _snapshot_adamw(optimizer, system.parameters())

                    candidate_defs = _propose_diverse_meta_candidates(
                        stats,
                        system,
                        k=config.meta_candidate_k,
                        seed=p_seed * 503 + step,
                    )
                    rollout_batches = schedule[step : step + config.meta_rollout_horizon]
                    cand_results: list[MetaSplitCandidate] = []

                    for label, idxs in candidate_defs:
                        system.restore_state(base_state)
                        cand_opt = _build_adamw_from_snapshot(
                            system.parameters(),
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
                            for pg in cand_opt.param_groups:
                                pg["lr"] = lr_h
                            cand_opt.zero_grad(set_to_none=True)
                            r_loss = _teacher_forcing_loss(runtime, rb)
                            r_loss.backward()
                            torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
                            cand_opt.step()

                        val_after = _eval_nll(runtime, meta_val_enc, batch_size=config.eval_batch_size)
                        cand_results.append(
                            MetaSplitCandidate(
                                selected_indices=tuple(idxs),
                                realized_gain=float(val_before - val_after),
                                label=label,
                            )
                        )

                    # Restore trajectory state cleanly to continue to any subsequent probe step
                    system.restore_state(base_state)
                    optimizer = _build_adamw_from_snapshot(
                        system.parameters(),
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
                            f"[meta probe] seed={p_seed} step={step} N={stats.features.shape[0]} "
                            f"ranks={list(stats.layer_ranks)} cands={len(cand_results)} "
                            f"gain=[{min(gains):.4f}, {max(gains):.4f}]"
                        )

    return snapshots


def _run_single_arm(
    runtime: Any,
    *,
    arm_name: str,
    seed: int,
    config: BenchmarkConfig,
    eval_train_enc: Sequence[tuple[list[int], list[int]]],
    eval_val_enc: Sequence[tuple[list[int], list[int]]],
    heldout_test_tasks: Sequence[EmergenceTask],
    heldout_test_enc: Sequence[tuple[list[int], list[int]]],
    lm_test_tasks: Sequence[EmergenceTask],
    frozen_lm_nll: float,
    train_schedule: Sequence[Sequence[tuple[list[int], list[int]]]],
    probe_schedule: Sequence[Sequence[tuple[list[int], list[int]]]],
    probe_logit_ids: list[int],
    e_psi_trainer_template: OnlinePredictorTrainer | None,
) -> dict[str, Any]:
    """Execute one arm for one seed with exact equal-step training & zero-shock split verification."""
    r_init = config.r_static_wide if arm_name == "arm0_static_wide_equal_params" else config.r_init
    is_widening_arm = arm_name in (
        "arm2_random_widening",
        "arm3_grad_conflict_heuristic",
        "arm4_neural_emergence_widener",
    )

    system = ExpandableTicketSystem(
        runtime.model,
        num_layers=config.num_layers,
        r_init=r_init,
        r_max=config.r_max,
        alpha=config.alpha,
        seed=seed * 1009 + 19,
    )

    arm_predictor: EmergencePredictorNet | None = None
    arm_trainer: OnlinePredictorTrainer | None = None
    if arm_name == "arm4_neural_emergence_widener":
        if e_psi_trainer_template is None:
            raise ValueError("arm4 requires a pretrained OnlinePredictorTrainer")
        arm_predictor, arm_trainer = e_psi_trainer_template.clone_for_eval_run()

    probe_tensor = torch.tensor([probe_logit_ids], dtype=torch.long, device=runtime.device)

    def _probe_logits() -> torch.Tensor:
        return runtime.forward(probe_tensor).logits

    val_curve: dict[str, float] = {}
    split_events: list[dict[str, Any]] = []
    online_updates: list[dict[str, float]] = []
    active_param_trace: list[int] = []
    max_split_shock = 0.0
    probe_cursor = 0
    pending_online_obs: tuple[torch.Tensor, tuple[int, ...], float] | None = None

    t0 = perf_counter()
    with system.attached():
        val_step0 = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
        val_curve["0"] = val_step0

        optimizer = torch.optim.AdamW(
            system.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        system.mark_window_start()
        rand_gen = torch.Generator(device="cpu").manual_seed(seed * 4099 + 31)

        for step in range(1, config.total_steps + 1):
            active_param_trace.append(system.total_trainable_params)
            cur_lr = _cosine_lr(
                config.lr,
                step - 1,
                config.total_steps,
                config.warmup_steps,
                config.min_lr_ratio,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            loss = _teacher_forcing_loss(runtime, train_schedule[step - 1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(system.parameters(), config.clip_norm)
            optimizer.step()

            cur_val_nll: float | None = None
            if step in config.eval_checkpoints:
                cur_val_nll = _eval_nll(runtime, eval_val_enc, batch_size=config.eval_batch_size)
                val_curve[str(step)] = cur_val_nll

                # Online self-update for E_psi using realized eval_val gain from previous widening window
                if (
                    arm_name == "arm4_neural_emergence_widener"
                    and arm_trainer is not None
                    and pending_online_obs is not None
                ):
                    prev_feats, prev_idxs, prev_val = pending_online_obs
                    realized_gain = float(prev_val - cur_val_nll)
                    upd_info = arm_trainer.online_self_update(
                        prev_feats,
                        prev_idxs,
                        realized_gain,
                        steps=config.online_update_steps,
                    )
                    upd_info["step"] = float(step)
                    upd_info["realized_val_gain"] = realized_gain
                    online_updates.append(upd_info)
                    pending_online_obs = None

            if is_widening_arm and step in config.growth_steps:
                b1 = probe_schedule[probe_cursor]
                b2 = probe_schedule[probe_cursor + 1]
                probe_cursor += 2
                stats = system.extract_neuron_features(
                    lambda b: _teacher_forcing_loss(runtime, b),
                    b1,
                    b2,
                )

                if arm_name == "arm2_random_widening":
                    scores = torch.rand(stats.features.shape[0], generator=rand_gen, dtype=torch.float32)
                elif arm_name == "arm3_grad_conflict_heuristic":
                    scores = grad_conflict_heuristic_scores(stats.grad_norms, stats.grad_conflicts)
                elif arm_name == "arm4_neural_emergence_widener":
                    assert arm_predictor is not None
                    with torch.no_grad():
                        scores = arm_predictor(stats.features)
                else:
                    raise RuntimeError(f"Unexpected widening arm: {arm_name}")

                selected_ids = system.select_top_k_eligible(
                    stats.neuron_ids,
                    scores,
                    config.split_per_event,
                )
                id_to_pos = {nid: idx for idx, nid in enumerate(stats.neuron_ids)}
                selected_positions = tuple(id_to_pos[nid] for nid in selected_ids)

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
                        "max_logit_shock": report.max_logit_shock,
                    }
                )
                if arm_name == "arm4_neural_emergence_widener":
                    val_at_split = cur_val_nll if cur_val_nll is not None else _eval_nll(
                        runtime, eval_val_enc, batch_size=config.eval_batch_size
                    )
                    pending_online_obs = (stats.features.clone(), selected_positions, float(val_at_split))
                system.mark_window_start()

        _sync(runtime.device)
        train_wall_seconds = perf_counter() - t0

        # Final held-out test & LM evaluation (strictly never used during training or online updates)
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

    # Confirm zero hooks and pristine backbone after detach
    assert_zero_hooks(runtime.model)
    if hasattr(runtime, "assert_pristine"):
        runtime.assert_pristine(deep=False)

    curve_vals = [val_curve[str(cp)] for cp in config.eval_checkpoints]
    val_nll_auc = float(mean(curve_vals))
    avg_active_params = float(mean(active_param_trace))

    return {
        "arm": arm_name,
        "seed": int(seed),
        "heldout_test_nll": float(heldout_test_nll),
        "heldout_pass_at_1": float(heldout_pass_at_1),
        "heldout_correct": int(heldout_correct),
        "heldout_total": len(heldout_test_tasks),
        "heldout_format_ok_rate": float(heldout_format_ok),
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
        "split_events": split_events,
        "online_updates": online_updates,
    }


def _litmus_comparison(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    metric: str,
    lower_is_better: bool,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Paired seed-by-seed comparison of arm A vs baseline arm B."""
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


def run_emergence_widening_benchmark(
    runtime: Any,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    config: BenchmarkConfig | None = None,
    quick: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the complete Item #33 5-arm equal-parameter benchmark on real Qwen3.5-0.8B or mock runtime."""
    bench_t0 = perf_counter()
    if config is None:
        config = BenchmarkConfig.quick_preset() if quick else BenchmarkConfig()

    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    dataset = build_emergence_dataset(quick=quick)
    _log(
        "Dataset ready (0-overlap verified): "
        f"meta_train={len(dataset.meta_train)}, meta_val={len(dataset.meta_val)}, "
        f"eval_train={len(dataset.eval_train)}, eval_val={len(dataset.eval_val)}, "
        f"heldout_test={len(dataset.heldout_test)}, lm_test={len(dataset.lm_test)}"
    )

    # Pre-encode eval splits once
    eval_train_enc = _encode_tasks(runtime, dataset.eval_train)
    eval_val_enc = _encode_tasks(runtime, dataset.eval_val)
    heldout_test_enc = _encode_tasks(runtime, dataset.heldout_test)

    # Frozen baseline metrics (reference for ΔLM NLL and sanity check)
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

    # Stage 1: Offline meta-trajectory collection & E_psi pretraining (strictly on meta_train/meta_val!)
    meta_t0 = perf_counter()
    _log("Stage 1: Collecting real causal widening meta-trajectories on meta_train/meta_val...")
    train_snaps = collect_meta_trajectories(
        runtime,
        dataset,
        config,
        probe_seeds=config.meta_train_probe_seeds,
        log_fn=log_fn,
    )
    eval_snaps = collect_meta_trajectories(
        runtime,
        dataset,
        config,
        probe_seeds=config.meta_eval_probe_seeds,
        log_fn=log_fn,
    )

    e_psi = EmergencePredictorNet(input_dim=FEATURE_DIM, hidden_dim=32, num_heads=4)
    if e_psi.parameter_bytes >= 64 * 1024:
        raise RuntimeError(f"E_psi exceeds 64 KB budget: {e_psi.parameter_bytes} bytes")
    trainer = OnlinePredictorTrainer(e_psi)
    pretrain_audit = trainer.pretrain(train_snaps, epochs=config.meta_pretrain_epochs, seed=77)
    rank_corr_audit = trainer.evaluate_rank_correlation(eval_snaps, random_seed=1234)
    e_psi_pretrain_wall_seconds = perf_counter() - meta_t0

    _log(
        f"E_psi pretrained in {e_psi_pretrain_wall_seconds:.1f}s "
        f"({e_psi.parameter_count} params, {e_psi.parameter_bytes} bytes): "
        f"meta-holdout Spearman E_psi={rank_corr_audit['e_psi_spearman_mean']:.3f} "
        f"(pooled={rank_corr_audit['e_psi_spearman_pooled']:.3f}) vs "
        f"grad_conflict={rank_corr_audit['grad_conflict_heuristic_spearman_mean']:.3f} "
        f"vs random={rank_corr_audit['random_spearman_mean']:.3f}"
    )

    # Probe prompt IDs for exact zero-shock logit check at every widening event
    probe_logit_ids = list(eval_val_enc[0][0])[:64]

    # Stage 2: 5-Arm Equal-Parameter Equal-Step Benchmark across all seeds
    per_arm_runs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARM_NAMES}
    global_max_split_shock = 0.0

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
                eval_train_enc=eval_train_enc,
                eval_val_enc=eval_val_enc,
                heldout_test_tasks=dataset.heldout_test,
                heldout_test_enc=heldout_test_enc,
                lm_test_tasks=dataset.lm_test,
                frozen_lm_nll=frozen_lm_nll,
                train_schedule=train_schedule,
                probe_schedule=probe_schedule,
                probe_logit_ids=probe_logit_ids,
                e_psi_trainer_template=trainer if arm_name == "arm4_neural_emergence_widener" else None,
            )
            per_arm_runs[arm_name].append(run_rec)
            global_max_split_shock = max(global_max_split_shock, float(run_rec["max_split_logit_shock"]))
            _log(
                f"[seed={seed}] {arm_name}: "
                f"test_nll={run_rec['heldout_test_nll']:.4f}, "
                f"pass@1={run_rec['heldout_pass_at_1']:.3f} ({run_rec['heldout_correct']}/{run_rec['heldout_total']}), "
                f"val_auc={run_rec['val_nll_auc']:.4f}, "
                f"dLM={run_rec['delta_lm_nll']:+.4f}, "
                f"ranks={run_rec['final_layer_ranks']}, "
                f"shock={run_rec['max_split_logit_shock']:.2e}, "
                f"wall={run_rec['train_wall_seconds']:.1f}s"
            )

    # Exact final parameter parity audit: arm0 == arm2 == arm3 == arm4 across every seed!
    parity_arms = (
        "arm0_static_wide_equal_params",
        "arm2_random_widening",
        "arm3_grad_conflict_heuristic",
        "arm4_neural_emergence_widener",
    )
    parity_counts = {
        arm: sorted({int(r["final_trainable_params"]) for r in per_arm_runs[arm]})
        for arm in parity_arms
    }
    all_parity_values = {v for vals in parity_counts.values() for v in vals}
    exact_final_param_parity_verified = (
        len(all_parity_values) == 1
        and all(len(v) == 1 for v in parity_counts.values())
    )
    if not exact_final_param_parity_verified:
        raise RuntimeError(f"Final parameter parity violation! counts={parity_counts}")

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
        arm_summaries[arm_name] = {
            "heldout_test_nll": _mean_std([r["heldout_test_nll"] for r in rows]),
            "heldout_pass_at_1": _mean_std([r["heldout_pass_at_1"] for r in rows]),
            "heldout_format_ok_rate": _mean_std([r["heldout_format_ok_rate"] for r in rows]),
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
        }

    # Litmus verdicts: arm4 vs each of the 4 baselines
    arm4_rows = per_arm_runs["arm4_neural_emergence_widener"]
    litmus_verdicts = {
        "arm4_vs_arm0_static_wide": {
            "heldout_test_nll": _litmus_comparison(arm4_rows, per_arm_runs["arm0_static_wide_equal_params"], metric="heldout_test_nll", lower_is_better=True),
            "heldout_pass_at_1": _litmus_comparison(arm4_rows, per_arm_runs["arm0_static_wide_equal_params"], metric="heldout_pass_at_1", lower_is_better=False, tol=1e-6),
            "val_nll_auc": _litmus_comparison(arm4_rows, per_arm_runs["arm0_static_wide_equal_params"], metric="val_nll_auc", lower_is_better=True),
            "delta_lm_nll": _litmus_comparison(arm4_rows, per_arm_runs["arm0_static_wide_equal_params"], metric="delta_lm_nll", lower_is_better=True),
        },
        "arm4_vs_arm1_narrow_floor": {
            "heldout_test_nll": _litmus_comparison(arm4_rows, per_arm_runs["arm1_static_narrow_floor"], metric="heldout_test_nll", lower_is_better=True),
            "heldout_pass_at_1": _litmus_comparison(arm4_rows, per_arm_runs["arm1_static_narrow_floor"], metric="heldout_pass_at_1", lower_is_better=False, tol=1e-6),
            "val_nll_auc": _litmus_comparison(arm4_rows, per_arm_runs["arm1_static_narrow_floor"], metric="val_nll_auc", lower_is_better=True),
            "delta_lm_nll": _litmus_comparison(arm4_rows, per_arm_runs["arm1_static_narrow_floor"], metric="delta_lm_nll", lower_is_better=True),
        },
        "arm4_vs_arm2_random_widening": {
            "heldout_test_nll": _litmus_comparison(arm4_rows, per_arm_runs["arm2_random_widening"], metric="heldout_test_nll", lower_is_better=True),
            "heldout_pass_at_1": _litmus_comparison(arm4_rows, per_arm_runs["arm2_random_widening"], metric="heldout_pass_at_1", lower_is_better=False, tol=1e-6),
            "val_nll_auc": _litmus_comparison(arm4_rows, per_arm_runs["arm2_random_widening"], metric="val_nll_auc", lower_is_better=True),
            "delta_lm_nll": _litmus_comparison(arm4_rows, per_arm_runs["arm2_random_widening"], metric="delta_lm_nll", lower_is_better=True),
        },
        "arm4_vs_arm3_grad_conflict_heuristic": {
            "heldout_test_nll": _litmus_comparison(arm4_rows, per_arm_runs["arm3_grad_conflict_heuristic"], metric="heldout_test_nll", lower_is_better=True),
            "heldout_pass_at_1": _litmus_comparison(arm4_rows, per_arm_runs["arm3_grad_conflict_heuristic"], metric="heldout_pass_at_1", lower_is_better=False, tol=1e-6),
            "val_nll_auc": _litmus_comparison(arm4_rows, per_arm_runs["arm3_grad_conflict_heuristic"], metric="val_nll_auc", lower_is_better=True),
            "delta_lm_nll": _litmus_comparison(arm4_rows, per_arm_runs["arm3_grad_conflict_heuristic"], metric="delta_lm_nll", lower_is_better=True),
        },
    }

    # Final pristine backbone verification
    assert_zero_hooks(runtime.model)
    pristine_audit = runtime.assert_pristine(deep=True) if hasattr(runtime, "assert_pristine") else {"mock": True}

    total_wall_seconds = perf_counter() - bench_t0
    return {
        "schema_version": "emergence_widening_ticket_v1",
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
        "physics_and_predictor_audit": {
            "max_split_logit_shock": float(global_max_split_shock),
            "zero_shock_verified": bool(global_max_split_shock < 1e-4),
            "exact_final_param_parity_verified": bool(exact_final_param_parity_verified),
            "final_param_counts_by_parity_arm": parity_counts,
            "e_psi_architecture": {
                "feature_dim": FEATURE_DIM,
                "feature_names": list(FEATURE_NAMES),
                "hidden_dim": e_psi.hidden_dim,
                "num_heads": e_psi.num_heads,
                "parameter_count": e_psi.parameter_count,
                "parameter_bytes": e_psi.parameter_bytes,
                "under_64kb_verified": bool(e_psi.parameter_bytes < 64 * 1024),
            },
            "e_psi_pretrain": pretrain_audit,
            "e_psi_rank_correlation": rank_corr_audit,
            "e_psi_pretrain_wall_seconds": float(e_psi_pretrain_wall_seconds),
            "backbone_pristine_audit": pristine_audit,
            "lingering_hooks": 0,
        },
        "arm_summaries": arm_summaries,
        "per_seed_runs": per_arm_runs,
        "litmus_verdicts": litmus_verdicts,
        "total_wall_seconds": float(total_wall_seconds),
    }
