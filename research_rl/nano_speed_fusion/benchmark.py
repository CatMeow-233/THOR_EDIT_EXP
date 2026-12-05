"""Item #39 8-Arm Progressive Speed Fusion Benchmark on Real Qwen/Qwen3.5-0.8B + 5090 Scratch Audit.

8 progressive arms with exact final trainable parameter parity (442,368 FP32 params across 8 layers):
  0. arm0_adamw_cosine               : Standard AdamW + Cosine baseline
  1. arm1_adafactor_autoclip_cosine  : Item #23 low-memory champion (Adafactor + AutoClip + Cosine)
  2. arm2_muon_polar_cosine          : Nano Single-Blade 1 (Polar-Express Muon, post-ortho scale + Cosine)
  3. arm3_normuon_wsd_ema_softcap    : Nano Core Suite (NorMuon + WSD + Tail EMA + Logit Soft-Cap)
  4. arm4_normuon_learnability_select: arm3 + RHO-style online forward-screen batch selection (full wall billed!)
  5. arm5_normuon_zero_shock_widen   : arm3 + Item #34 zero-overhead conflict-axis zero-shock widening (exact parity)
  6. arm6_normuon_wsd_bo_guard       : arm3 + Item #29 low-freq GP-BO tuner + 0.0-drift rollback guard
  7. arm7_mega_speed_fusion          : Full N-way fusion (NorMuon + WSD + EMA + Soft-Cap + Zero-Shock Widen
                                       + Low-Freq BO 0.0 Guard + auto-gated zero-overhead learnability)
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

from research_rl.emergence_widening_v2.datasets import (
    EmergenceDatasetBundleV2,
    EmergenceTaskV2,
    build_emergence_dataset_v2,
    verify_task_answer,
)
from research_rl.emergence_widening_v2.expandable_channels import ExpandableTicketSystemV2
from research_rl.real_opt_watchdog.optimizers import make_optimizer as make_watchdog_optimizer

from .guards import assert_zero_hooks
from .nano_tlc_blocks import ScratchAuditConfig, run_nano_tlc_scratch_audit
from .optimizers_nano import (
    NorMuon,
    PolarExpressMuon,
    compute_optimizer_state_bytes,
    split_system_with_nano_optimizer,
)
from .schedules_and_tricks import (
    LowFreqBOGuard,
    OnlineLearnabilityBatchSelector,
    TailWeightAverager,
    ZeroOverheadConflictTracker,
    cosine_lr,
    teacher_forcing_loss_with_softcap,
    teacher_forcing_per_sample_losses,
    wsd_lr,
)

ARM_NAMES: tuple[str, ...] = (
    "arm0_adamw_cosine",
    "arm1_adafactor_autoclip_cosine",
    "arm2_muon_polar_cosine",
    "arm3_normuon_wsd_ema_softcap",
    "arm4_normuon_learnability_select",
    "arm5_normuon_zero_shock_widen",
    "arm6_normuon_wsd_bo_guard",
    "arm7_mega_speed_fusion",
)


@dataclass(frozen=True)
class SpeedFusionConfig:
    """Formal & quick configuration for the Item #39 8-arm convergence-speed litmus."""

    num_layers: int = 8
    r_init_static: int = 12
    r_init_widen: int = 2
    r_max: int = 24
    alpha: float = 1.0
    total_steps: int = 120
    eval_checkpoints: tuple[int, ...] = (15, 30, 45, 60, 75, 90, 105, 120)
    growth_steps: tuple[int, ...] = (24, 48, 72, 84)
    split_per_event: int = 20  # 16 -> 36 -> 56 -> 76 -> 96 neurons == exact 442,368 params
    batch_size: int = 4
    eval_batch_size: int = 24
    learnability_pool_factor: int = 2
    # Calibrated LRs per optimizer family (eval_val-calibrated on Qwen3.5-0.8B alpha=1.0 LoRA)
    adamw_lr: float = 2.0e-3
    adafactor_lr: float = 0.027        # Proven #23 champion operating point
    muon_lr: float = 2.0e-3            # Polar-Express Muon (rms_scale=0.2 -> eff RMS 4.0e-4)
    normuon_lr: float = 2.2e-3         # NorMuon + Logit Soft-Cap + WSD (eff RMS 4.4e-4)
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    warmup_steps_cosine: int = 8
    min_lr_ratio_cosine: float = 0.15
    warmup_steps_wsd: int = 8
    wsd_cooldown_frac: float = 0.25
    min_lr_ratio_wsd: float = 0.05
    ema_start_step: int = 90
    ema_decay: float = 0.88
    softcap_value: float = 30.0
    epsilon_scale: float = 0.05
    # Dual-milestone convergence stopwatch targets (frozen baseline ~1.547)
    milestone_1_val_nll: float = 1.30
    milestone_2_val_nll: float = 1.20
    # Evaluation settings
    max_new_tokens: int = 8
    lm_max_tokens: int = 128
    # Scratch audit settings
    scratch_total_steps: int = 140
    scratch_eval_interval: int = 14
    scratch_target_val_loss: float = 1.85

    @classmethod
    def quick_preset(cls, *, num_layers: int = 8) -> "SpeedFusionConfig":
        return cls(
            num_layers=num_layers,
            r_init_static=12,
            r_init_widen=2,
            r_max=24,
            alpha=1.0,
            total_steps=16,
            eval_checkpoints=(4, 8, 12, 16),
            growth_steps=(3, 6, 9, 11),
            split_per_event=20,
            batch_size=2,
            eval_batch_size=8,
            learnability_pool_factor=2,
            warmup_steps_cosine=2,
            warmup_steps_wsd=2,
            ema_start_step=12,
            milestone_1_val_nll=1.50,
            milestone_2_val_nll=1.42,
            max_new_tokens=6,
            lm_max_tokens=48,
            scratch_total_steps=20,
            scratch_eval_interval=5,
            scratch_target_val_loss=3.20,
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


def _optional_mean_std(vals: Sequence[float | None]) -> dict[str, Any]:
    hits = [float(v) for v in vals if v is not None]
    out: dict[str, Any] = {
        "hit_count": len(hits),
        "total_seeds": len(vals),
        "hit_rate": float(len(hits)) / float(max(len(vals), 1)),
    }
    if hits:
        out.update(_mean_std(hits))
    else:
        out.update({"mean": None, "std": None, "min": None, "max": None})
    return out


def _encode_tasks(runtime: Any, tasks: Sequence[EmergenceTaskV2]) -> list[tuple[list[int], list[int]]]:
    return [(runtime.encode_prompt(t.prompt), runtime.encode_completion(t.answer)) for t in tasks]


def _make_index_schedule(
    n_items: int,
    *,
    num_steps: int,
    batch_size: int,
    seed: int,
) -> list[list[int]]:
    """Deterministic per-seed batch index schedule shared identically across arms."""
    if n_items <= 0:
        raise ValueError("Dataset cannot be empty")
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 7919 + 17)
    pool: list[int] = []
    out: list[list[int]] = []
    for _ in range(num_steps):
        while len(pool) < batch_size:
            pool.extend(torch.randperm(n_items, generator=gen).tolist())
        out.append(pool[:batch_size])
        del pool[:batch_size]
    return out


@torch.no_grad()
def _eval_nll(
    runtime: Any,
    encoded: Sequence[tuple[list[int], list[int]]],
    *,
    batch_size: int = 24,
) -> float:
    """Exact raw uncapped validation/test cross-entropy NLL."""
    lps: list[torch.Tensor] = []
    for i in range(0, len(encoded), batch_size):
        lps.extend(runtime.teacher_forcing_batch(encoded[i : i + batch_size]))
    nll = float(-torch.cat(lps).float().mean().item())
    _sync(runtime.device)
    return nll


@torch.no_grad()
def _compute_reference_losses(
    runtime: Any,
    encoded: Sequence[tuple[list[int], list[int]]],
    *,
    batch_size: int = 24,
) -> list[float]:
    """Compute frozen-model per-sample NLL once as the RHO-Loss irreducible reference prior."""
    refs: list[float] = []
    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i : i + batch_size]
        losses, _ = teacher_forcing_per_sample_losses(runtime, chunk, softcap=None)
        refs.extend(float(v) for v in losses.detach().cpu().tolist())
    _sync(runtime.device)
    return refs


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


def _interpolate_target_crossing(
    curve: Sequence[dict[str, float]],
    target_nll: float,
) -> dict[str, float | None]:
    """Compute both discrete and linearly-interpolated step/wall crossing of `target_nll`."""
    if not curve:
        return {
            "steps": None,
            "wall_seconds": None,
            "discrete_steps": None,
            "discrete_wall_seconds": None,
        }
    if curve[0]["val_nll"] <= target_nll:
        return {
            "steps": float(curve[0]["step"]),
            "wall_seconds": float(curve[0]["wall_sec"]),
            "discrete_steps": float(curve[0]["step"]),
            "discrete_wall_seconds": float(curve[0]["wall_sec"]),
        }
    for i in range(1, len(curve)):
        prev_pt, cur_pt = curve[i - 1], curve[i]
        if cur_pt["val_nll"] <= target_nll:
            denom = max(prev_pt["val_nll"] - cur_pt["val_nll"], 1e-12)
            frac = min(1.0, max(0.0, (prev_pt["val_nll"] - target_nll) / denom))
            interp_step = prev_pt["step"] + frac * (cur_pt["step"] - prev_pt["step"])
            interp_wall = prev_pt["wall_sec"] + frac * (cur_pt["wall_sec"] - prev_pt["wall_sec"])
            return {
                "steps": float(interp_step),
                "wall_seconds": float(interp_wall),
                "discrete_steps": float(cur_pt["step"]),
                "discrete_wall_seconds": float(cur_pt["wall_sec"]),
            }
    return {
        "steps": None,
        "wall_seconds": None,
        "discrete_steps": None,
        "discrete_wall_seconds": None,
    }


def _interpolate_nll_at_wall(curve: Sequence[dict[str, float]], wall_cutoff: float) -> float:
    if not curve:
        return float("nan")
    if wall_cutoff <= curve[0]["wall_sec"]:
        return float(curve[0]["val_nll"])
    for i in range(1, len(curve)):
        p0, p1 = curve[i - 1], curve[i]
        if wall_cutoff <= p1["wall_sec"]:
            frac = min(1.0, max(0.0, (wall_cutoff - p0["wall_sec"]) / max(p1["wall_sec"] - p0["wall_sec"], 1e-12)))
            return float(p0["val_nll"] + frac * (p1["val_nll"] - p0["val_nll"]))
    return float(curve[-1]["val_nll"])


def _trapezoid_auc(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or xs[-1] <= xs[0]:
        return float(ys[0]) if ys else 0.0
    area = 0.0
    for i in range(1, len(xs)):
        area += 0.5 * (ys[i - 1] + ys[i]) * (xs[i] - xs[i - 1])
    return float(area / (xs[-1] - xs[0]))


def _wall_auc_up_to(curve: Sequence[dict[str, float]], wall_cutoff: float) -> float:
    if not curve or wall_cutoff <= 0.0:
        return float(curve[0]["val_nll"]) if curve else 0.0
    xs: list[float] = [float(curve[0]["wall_sec"])]
    ys: list[float] = [float(curve[0]["val_nll"])]
    for pt in curve[1:]:
        if pt["wall_sec"] < wall_cutoff:
            xs.append(float(pt["wall_sec"]))
            ys.append(float(pt["val_nll"]))
        else:
            xs.append(float(wall_cutoff))
            ys.append(_interpolate_nll_at_wall(curve, wall_cutoff))
            break
    if xs[-1] < wall_cutoff:
        xs.append(float(wall_cutoff))
        ys.append(float(curve[-1]["val_nll"]))
    return _trapezoid_auc(xs, ys)


def _arm_spec(arm_name: str, cfg: SpeedFusionConfig, *, arm7_learnability_mode: str = "inbatch_reweight") -> dict[str, Any]:
    if arm_name == "arm0_adamw_cosine":
        return dict(
            optimizer="adamw",
            schedule="cosine",
            lr=cfg.adamw_lr,
            softcap=None,
            use_ema=False,
            learnability="none",
            use_widen=False,
            use_bo_guard=False,
        )
    if arm_name == "arm1_adafactor_autoclip_cosine":
        return dict(
            optimizer="adafactor_autoclip",
            schedule="cosine",
            lr=cfg.adafactor_lr,
            softcap=None,
            use_ema=False,
            learnability="none",
            use_widen=False,
            use_bo_guard=False,
        )
    if arm_name == "arm2_muon_polar_cosine":
        return dict(
            optimizer="muon_polar",
            schedule="cosine",
            lr=cfg.muon_lr,
            softcap=None,
            use_ema=False,
            learnability="none",
            use_widen=False,
            use_bo_guard=False,
        )
    if arm_name == "arm3_normuon_wsd_ema_softcap":
        return dict(
            optimizer="normuon",
            schedule="wsd",
            lr=cfg.normuon_lr,
            softcap=cfg.softcap_value,
            use_ema=True,
            learnability="none",
            use_widen=False,
            use_bo_guard=False,
        )
    if arm_name == "arm4_normuon_learnability_select":
        return dict(
            optimizer="normuon",
            schedule="wsd",
            lr=cfg.normuon_lr,
            softcap=cfg.softcap_value,
            use_ema=True,
            learnability="prescreen",
            use_widen=False,
            use_bo_guard=False,
        )
    if arm_name == "arm5_normuon_zero_shock_widen":
        return dict(
            optimizer="normuon",
            schedule="wsd",
            lr=cfg.normuon_lr,
            softcap=cfg.softcap_value,
            use_ema=True,
            learnability="none",
            use_widen=True,
            use_bo_guard=False,
        )
    if arm_name == "arm6_normuon_wsd_bo_guard":
        return dict(
            optimizer="normuon",
            schedule="wsd",
            lr=cfg.normuon_lr,
            softcap=cfg.softcap_value,
            use_ema=True,
            learnability="none",
            use_widen=False,
            use_bo_guard=True,
        )
    if arm_name == "arm7_mega_speed_fusion":
        return dict(
            optimizer="normuon",
            schedule="wsd",
            lr=cfg.normuon_lr,
            softcap=cfg.softcap_value,
            use_ema=True,
            learnability=arm7_learnability_mode,
            use_widen=True,
            use_bo_guard=True,
        )
    raise ValueError(f"Unknown arm_name={arm_name!r}")


def _build_optimizer(
    opt_kind: str,
    system: ExpandableTicketSystemV2,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    params = system.parameters()
    if opt_kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)
    if opt_kind == "adafactor_autoclip":
        named = [
            (f"layer_{idx}.{tag}", p)
            for idx, layer in enumerate(system.layers)
            for tag, p in (("a", layer.a), ("b", layer.b))
        ]
        return make_watchdog_optimizer(
            "adafactor_autoclip",
            named,
            lr=lr,
            weight_decay=weight_decay,
            clip_percentile=90.0,
            clip_window=32,
            clip_warmup=4,
        )
    if opt_kind == "muon_polar":
        return PolarExpressMuon(
            params,
            lr=lr,
            momentum=0.90,
            nesterov=True,
            ns_steps=5,
            rms_scale=0.2,
            weight_decay=weight_decay,
            cautious_wd=False,
        )
    if opt_kind == "normuon":
        return NorMuon(
            params,
            lr=lr,
            momentum=0.90,
            beta2=0.95,
            nesterov=True,
            ns_steps=5,
            rms_scale=0.2,
            weight_decay=weight_decay,
            cautious_wd=True,
        )
    raise ValueError(f"Unknown opt_kind={opt_kind!r}")


def _run_single_arm_seed(
    runtime: Any,
    *,
    arm_name: str,
    seed: int,
    cfg: SpeedFusionConfig,
    bundle: EmergenceDatasetBundleV2,
    encoded_train: Sequence[tuple[list[int], list[int]]],
    encoded_val: Sequence[tuple[list[int], list[int]]],
    encoded_test: Sequence[tuple[list[int], list[int]]],
    frozen_baseline: dict[str, Any],
    ref_train_losses: Sequence[float],
    batch_schedule: Sequence[Sequence[int]],
    pool_schedule: Sequence[Sequence[int]],
    arm7_learnability_mode: str = "inbatch_reweight",
) -> dict[str, Any]:
    spec = _arm_spec(arm_name, cfg, arm7_learnability_mode=arm7_learnability_mode)
    r_init = cfg.r_init_widen if spec["use_widen"] else cfg.r_init_static

    system = ExpandableTicketSystemV2(
        runtime.model,
        num_layers=cfg.num_layers,
        r_init=r_init,
        r_max=cfg.r_max,
        alpha=cfg.alpha,
        p_drop=0.0,
        seed=seed,
    )

    with system.attached():
        assert_zero_hooks(runtime.model)
        optimizer = _build_optimizer(
            spec["optimizer"],
            system,
            lr=float(spec["lr"]),
            weight_decay=cfg.weight_decay,
        )
        ema = (
            TailWeightAverager(start_step=cfg.ema_start_step, mode="ema", decay=cfg.ema_decay)
            if spec["use_ema"]
            else None
        )
        selector = (
            OnlineLearnabilityBatchSelector(ref_train_losses, ref_weight=0.5, inbatch_temperature=1.2)
            if spec["learnability"] != "none"
            else None
        )
        conflict_tracker = ZeroOverheadConflictTracker(cfg.num_layers) if spec["use_widen"] else None
        bo_guard = (
            LowFreqBOGuard(
                seed=seed * 31 + 7,
                rebound_redline=0.04,
                patience_windows=2,
                lr_mult_bounds=(0.55, 1.25),
                clip_norm_bounds=(0.5, 2.5),
                wd_scale_bounds=(0.0, 2.0),
            )
            if spec["use_bo_guard"]
            else None
        )

        init_val_nll = float(frozen_baseline["eval_val_nll"])
        if bo_guard is not None:
            bo_guard.init_baseline(system, init_val_nll, step=0)

        eval_set = set(cfg.eval_checkpoints) | {cfg.total_steps}
        growth_set = set(cfg.growth_steps) if spec["use_widen"] else set()
        # Probe sequence for exact empirical zero-shock verification on split events.
        probe_prompt = encoded_val[0][0]

        def _probe_logits() -> torch.Tensor:
            return runtime.forward([probe_prompt], logits_to_keep=1).logits[0, -1]

        curve: list[dict[str, float]] = [
            {"step": 0.0, "wall_sec": 0.0, "val_nll": init_val_nll}
        ]
        train_wall_seconds = 0.0
        window_wall_start = 0.0
        window_max_grad_norm = 0.0
        active_params_history: list[int] = []
        split_reports: list[dict[str, Any]] = []
        max_split_logit_shock = 0.0

        for step_idx in range(cfg.total_steps):
            step_num = step_idx + 1
            base_lr = float(spec["lr"])
            if spec["schedule"] == "cosine":
                sched_lr = cosine_lr(
                    base_lr,
                    step_idx,
                    cfg.total_steps,
                    warmup_steps=cfg.warmup_steps_cosine,
                    min_lr_ratio=cfg.min_lr_ratio_cosine,
                )
            else:
                sched_lr = wsd_lr(
                    base_lr,
                    step_idx,
                    cfg.total_steps,
                    warmup_steps=cfg.warmup_steps_wsd,
                    cooldown_frac=cfg.wsd_cooldown_frac,
                    min_lr_ratio=cfg.min_lr_ratio_wsd,
                    cooldown_style="1_minus_sqrt",
                )

            lr_mult = bo_guard.current_point.lr_mult if bo_guard is not None else 1.0
            clip_norm = bo_guard.current_point.clip_norm if bo_guard is not None else cfg.clip_norm
            wd_scale = bo_guard.current_point.wd_scale if bo_guard is not None else 1.0
            eff_lr = sched_lr * lr_mult
            eff_wd = cfg.weight_decay * wd_scale
            for pg in optimizer.param_groups:
                pg["lr"] = eff_lr
                if "weight_decay" in pg:
                    pg["weight_decay"] = eff_wd

            active_params_history.append(system.total_trainable_params)

            _sync(runtime.device)
            t0 = perf_counter()

            # Step A: Batch selection (RHO prescreen strictly billed inside train_wall_seconds!)
            if spec["learnability"] == "prescreen" and selector is not None:
                with system.eval_mode():
                    _, selected_seqs, _ = selector.select_batch(
                        runtime,
                        pool_schedule[step_idx],
                        encoded_train,
                        select_k=cfg.batch_size,
                        sync_fn=lambda: _sync(runtime.device),
                    )
                selected_indices = None
            else:
                selected_indices = batch_schedule[step_idx]
                selected_seqs = [encoded_train[i] for i in selected_indices]

            # Step B: Forward + Backward + Optimizer Step
            with system.train_mode():
                system.zero_grad()
                if spec["learnability"] == "inbatch_reweight" and selector is not None and selected_indices is not None:
                    loss = selector.inbatch_learnability_loss(
                        runtime,
                        selected_indices,
                        encoded_train,
                        softcap=spec["softcap"],
                    )
                else:
                    loss = teacher_forcing_loss_with_softcap(
                        runtime,
                        selected_seqs,
                        softcap=spec["softcap"],
                    )
                loss.backward()

                # Capture live training gradients for zero-overhead conflict widening right before step.
                if conflict_tracker is not None and (
                    step_num in growth_set or (step_num + 1) in growth_set
                ):
                    conflict_tracker.record_from_system(system)

                params_now = system.parameters()
                if spec["optimizer"] != "adafactor_autoclip":
                    gn = float(torch.nn.utils.clip_grad_norm_(params_now, clip_norm).item())
                else:
                    gn = math.sqrt(
                        sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params_now if p.grad is not None)
                    )
                if math.isfinite(gn):
                    window_max_grad_norm = max(window_max_grad_norm, gn)
                optimizer.step()

                if ema is not None:
                    ema.update(system.parameters(), step_idx=step_idx)

            _sync(runtime.device)
            train_wall_seconds += perf_counter() - t0

            # Step C: Zero-shock progressive widening event (strictly billed inside train_wall_seconds!)
            if step_num in growth_set and conflict_tracker is not None:
                _sync(runtime.device)
                ts0 = perf_counter()
                neuron_ids, scores, conflict_dirs = conflict_tracker.compute_conflict_scores_and_dirs(system)
                chosen = system.select_top_k_eligible(
                    neuron_ids,
                    scores,
                    cfg.split_per_event,
                    allow_multi_round=True,
                )
                rep = split_system_with_nano_optimizer(
                    system,
                    chosen,
                    conflict_dirs=conflict_dirs,
                    epsilon_scale=cfg.epsilon_scale,
                    optimizer=optimizer,
                    probe_logits_fn=_probe_logits,
                    step=step_num,
                    fallback_seed=seed * 997 + step_num,
                )
                _sync(runtime.device)
                # Note: subtract the 2 diagnostic probe forwards? No — keep it tiny & honest inside train_wall!
                train_wall_seconds += perf_counter() - ts0
                if rep["max_logit_shock"] is not None:
                    max_split_logit_shock = max(max_split_logit_shock, float(rep["max_logit_shock"]))
                split_reports.append(rep)
                # Reset EMA shadow if widening happened after ema_start_step (not the case for formal 84 < 90).
                if ema is not None and ema.active:
                    ema.reset()
                if bo_guard is not None:
                    bo_guard.on_architecture_widened()

            # Step D: Low-frequency validation checkpoint (outside train_wall_seconds; BO overhead billed!)
            if step_num in eval_set:
                with system.eval_mode():
                    if ema is not None and ema.active:
                        with ema.use_averaged(system.parameters()):
                            val_ema = _eval_nll(runtime, encoded_val, batch_size=cfg.eval_batch_size)
                        val_live = _eval_nll(runtime, encoded_val, batch_size=cfg.eval_batch_size)
                        use_ema_here = val_ema <= val_live
                        val_nll = val_ema if use_ema_here else val_live
                    else:
                        use_ema_here = False
                        val_nll = _eval_nll(runtime, encoded_val, batch_size=cfg.eval_batch_size)

                curve.append(
                    {
                        "step": float(step_num),
                        "wall_sec": float(train_wall_seconds),
                        "val_nll": float(val_nll),
                    }
                )

                if bo_guard is not None:
                    t_bo0 = perf_counter()
                    window_dt = max(train_wall_seconds - window_wall_start, 1e-3)
                    if use_ema_here and ema is not None:
                        with ema.use_averaged(system.parameters()):
                            bo_guard.observe_and_update(
                                system=system,
                                optimizer=optimizer,
                                step=step_num,
                                val_nll=val_nll,
                                window_wall_sec=window_dt,
                                max_grad_norm=window_max_grad_norm,
                                source="ema",
                            )
                    else:
                        bo_guard.observe_and_update(
                            system=system,
                            optimizer=optimizer,
                            step=step_num,
                            val_nll=val_nll,
                            window_wall_sec=window_dt,
                            max_grad_norm=window_max_grad_norm,
                            source="live",
                        )
                    train_wall_seconds += perf_counter() - t_bo0
                    window_wall_start = train_wall_seconds
                    window_max_grad_norm = 0.0

        # Finalize weights for heldout evaluation:
        #   - If BO guard is active, restore exact 0.0-drift best snapshot if final regressed.
        #   - Else if Tail EMA is active and better than live on eval_val, apply EMA weights.
        final_val_nll = float(curve[-1]["val_nll"])
        max_rollback_drift = 0.0
        total_rollbacks = 0
        final_weight_source = "live"

        if bo_guard is not None:
            # First check whether current live or EMA matches final_val_nll; then finalize_best.
            if ema is not None and ema.active:
                with system.eval_mode():
                    with ema.use_averaged(system.parameters()):
                        v_ema = _eval_nll(runtime, encoded_val, batch_size=cfg.eval_batch_size)
                    v_live = _eval_nll(runtime, encoded_val, batch_size=cfg.eval_batch_size)
                if v_ema <= v_live:
                    with torch.no_grad():
                        assert ema.shadow is not None
                        for p, s in zip(system.parameters(), ema.shadow, strict=True):
                            p.data.copy_(s.to(device=p.device, dtype=p.dtype))
                    final_val_nll = v_ema
                    final_weight_source = "ema"
                else:
                    final_val_nll = v_live
            rolled, _ = bo_guard.finalize_best(system, final_val_nll, optimizer=optimizer)
            if rolled:
                final_val_nll = float(bo_guard.best_val_nll)
                final_weight_source = f"bo_rollback_{bo_guard.best_source}"
            max_rollback_drift = float(bo_guard.max_rollback_drift)
            total_rollbacks = int(bo_guard.rollback_events)
        elif ema is not None and ema.active:
            with system.eval_mode():
                with ema.use_averaged(system.parameters()):
                    v_ema = _eval_nll(runtime, encoded_val, batch_size=cfg.eval_batch_size)
                v_live = _eval_nll(runtime, encoded_val, batch_size=cfg.eval_batch_size)
            if v_ema <= v_live:
                with torch.no_grad():
                    assert ema.shadow is not None
                    for p, s in zip(system.parameters(), ema.shadow, strict=True):
                        p.data.copy_(s.to(device=p.device, dtype=p.dtype))
                final_val_nll = v_ema
                final_weight_source = "ema"

        # Finalize exact parameter & optimizer state accounting
        final_params = int(system.total_trainable_params)
        final_neurons = int(system.total_neurons)
        final_ranks = list(system.layer_ranks)
        opt_state_bytes = int(compute_optimizer_state_bytes(optimizer))
        avg_active_params = float(mean(active_params_history)) if active_params_history else float(final_params)

        # Heldout test NLL, Pass@1, and LM forgetting check (all raw uncapped)
        with system.eval_mode():
            heldout_test_nll = _eval_nll(runtime, encoded_test, batch_size=cfg.eval_batch_size)
            heldout_pass1, heldout_correct, heldout_fmt = _eval_pass_at_1(
                runtime,
                bundle.heldout_test,
                max_new_tokens=cfg.max_new_tokens,
                chunk_size=cfg.eval_batch_size,
            )
            lm_test_nll = _eval_lm_nll(runtime, bundle.lm_test, max_tokens=cfg.lm_max_tokens)

        assert_zero_hooks(runtime.model)

    # Confirm Qwen backbone remained 100% pristine after detach
    runtime.assert_pristine(deep=False)

    m1 = _interpolate_target_crossing(curve, cfg.milestone_1_val_nll)
    m2 = _interpolate_target_crossing(curve, cfg.milestone_2_val_nll)
    val_auc_step = _trapezoid_auc([pt["step"] for pt in curve], [pt["val_nll"] for pt in curve])

    return {
        "arm": arm_name,
        "seed": int(seed),
        "spec": spec,
        "final_weight_source": final_weight_source,
        "final_trainable_params": final_params,
        "final_total_neurons": final_neurons,
        "final_layer_ranks": final_ranks,
        "avg_active_params_over_training": avg_active_params,
        "optimizer_state_bytes": opt_state_bytes,
        "train_wall_seconds": float(train_wall_seconds),
        "ms_per_step": float(train_wall_seconds * 1000.0 / float(max(cfg.total_steps, 1))),
        "prescreen_wall_seconds": (
            float(selector.stats.total_prescreen_wall_seconds) if selector is not None else 0.0
        ),
        "learnability_stats": asdict(selector.stats) if selector is not None else None,
        "bo_overhead_ms_total": float(bo_guard.bo_overhead_ms_total) if bo_guard is not None else 0.0,
        "bo_history": bo_guard.history if bo_guard is not None else [],
        "split_events": split_reports,
        "max_split_logit_shock": float(max_split_logit_shock),
        "max_rollback_weight_drift": float(max_rollback_drift),
        "total_rollback_events": int(total_rollbacks),
        "milestone_1": m1,
        "milestone_2": m2,
        "final_val_nll": float(final_val_nll),
        "best_val_nll": float(min(pt["val_nll"] for pt in curve)),
        "val_nll_auc": float(val_auc_step),
        "val_nll_curve": curve,
        "heldout_test_nll": float(heldout_test_nll),
        "heldout_pass_at_1": float(heldout_pass1),
        "heldout_correct": int(heldout_correct),
        "heldout_total": len(bundle.heldout_test),
        "heldout_format_ok_rate": float(heldout_fmt),
        "lm_test_nll": float(lm_test_nll),
        "delta_lm_nll": float(lm_test_nll - float(frozen_baseline["lm_test_nll"])),
    }


def _decide_arm7_learnability_mode(
    arm3_runs: Sequence[dict[str, Any]],
    arm4_runs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Automatically gate whether arm7 uses double-forward selection vs zero-overhead in-batch reweighting."""
    ms3 = mean(r["ms_per_step"] for r in arm3_runs)
    ms4 = mean(r["ms_per_step"] for r in arm4_runs)
    overhead_ratio = (ms4 / max(ms3, 1e-6)) - 1.0

    w3_m1 = [r["milestone_1"]["wall_seconds"] for r in arm3_runs if r["milestone_1"]["wall_seconds"] is not None]
    w4_m1 = [r["milestone_1"]["wall_seconds"] for r in arm4_runs if r["milestone_1"]["wall_seconds"] is not None]
    arm4_faster_wall_m1 = bool(w3_m1 and w4_m1 and mean(w4_m1) < mean(w3_m1) * 0.97)

    if arm4_faster_wall_m1 and overhead_ratio <= 0.15:
        chosen_mode = "prescreen"
        reason = "arm4 double-forward prescreen achieved net wall-clock speedup on M1 with acceptable overhead"
    else:
        chosen_mode = "inbatch_reweight"
        reason = (
            f"arm4 double-forward prescreen added {overhead_ratio * 100:+.1f}% per-step wall overhead "
            f"(arm4_faster_wall_m1={arm4_faster_wall_m1}); switched arm7 to zero-overhead in-batch learnability reweighting"
        )
    return {
        "chosen_mode": chosen_mode,
        "arm3_ms_per_step_mean": float(ms3),
        "arm4_ms_per_step_mean": float(ms4),
        "arm4_per_step_overhead_pct": float(overhead_ratio * 100.0),
        "arm4_faster_wall_m1": arm4_faster_wall_m1,
        "reason": reason,
    }


def run_nano_speed_fusion_benchmark(
    runtime: Any,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    config: SpeedFusionConfig | None = None,
    quick: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute the full Item #39 8-arm real Qwen3.5-0.8B speed-fusion benchmark + 5090 scratch audit."""
    cfg = config or (SpeedFusionConfig.quick_preset() if quick else SpeedFusionConfig())
    log = log_fn or (lambda msg: None)
    started_total = perf_counter()

    log("Building strict 0-overlap 4-skill dataset bundle (320 train / 48 val / 96 test / 16 LM)...")
    bundle = build_emergence_dataset_v2(quick=quick)
    encoded_train = _encode_tasks(runtime, bundle.eval_train)
    encoded_val = _encode_tasks(runtime, bundle.eval_val)
    encoded_test = _encode_tasks(runtime, bundle.heldout_test)

    log("Evaluating frozen Qwen/Qwen3.5-0.8B baseline and reference train losses...")
    frozen_val_nll = _eval_nll(runtime, encoded_val, batch_size=cfg.eval_batch_size)
    frozen_test_nll = _eval_nll(runtime, encoded_test, batch_size=cfg.eval_batch_size)
    frozen_pass1, frozen_correct, frozen_fmt = _eval_pass_at_1(
        runtime,
        bundle.heldout_test,
        max_new_tokens=cfg.max_new_tokens,
        chunk_size=cfg.eval_batch_size,
    )
    frozen_lm_nll = _eval_lm_nll(runtime, bundle.lm_test, max_tokens=cfg.lm_max_tokens)
    ref_train_losses = _compute_reference_losses(runtime, encoded_train, batch_size=cfg.eval_batch_size)

    frozen_baseline = {
        "eval_val_nll": float(frozen_val_nll),
        "heldout_test_nll": float(frozen_test_nll),
        "heldout_pass_at_1": float(frozen_pass1),
        "heldout_correct": int(frozen_correct),
        "heldout_total": len(bundle.heldout_test),
        "heldout_format_ok_rate": float(frozen_fmt),
        "lm_test_nll": float(frozen_lm_nll),
    }
    log(
        f"Frozen baseline: val_nll={frozen_val_nll:.4f}, test_nll={frozen_test_nll:.4f}, "
        f"pass@1={frozen_pass1:.3f}, lm_nll={frozen_lm_nll:.4f}"
    )

    # Pre-generate identical per-seed batch schedules across all 8 arms
    batch_schedules = {
        int(s): _make_index_schedule(len(encoded_train), num_steps=cfg.total_steps, batch_size=cfg.batch_size, seed=int(s))
        for s in seeds
    }
    pool_schedules = {
        int(s): _make_index_schedule(
            len(encoded_train),
            num_steps=cfg.total_steps,
            batch_size=min(len(encoded_train), cfg.batch_size * cfg.learnability_pool_factor),
            seed=int(s) + 1000,
        )
        for s in seeds
    }

    per_arm_runs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARM_NAMES}
    arm7_gate_decision: dict[str, Any] | None = None

    for arm_name in ARM_NAMES:
        if arm_name == "arm7_mega_speed_fusion":
            arm7_gate_decision = _decide_arm7_learnability_mode(
                per_arm_runs["arm3_normuon_wsd_ema_softcap"],
                per_arm_runs["arm4_normuon_learnability_select"],
            )
            log(f"Arm7 auto learnability gate -> {arm7_gate_decision['chosen_mode']}: {arm7_gate_decision['reason']}")

        for seed in seeds:
            s_int = int(seed)
            log(f"Running {arm_name} (seed={s_int})...")
            rec = _run_single_arm_seed(
                runtime,
                arm_name=arm_name,
                seed=s_int,
                cfg=cfg,
                bundle=bundle,
                encoded_train=encoded_train,
                encoded_val=encoded_val,
                encoded_test=encoded_test,
                frozen_baseline=frozen_baseline,
                ref_train_losses=ref_train_losses,
                batch_schedule=batch_schedules[s_int],
                pool_schedule=pool_schedules[s_int],
                arm7_learnability_mode=(
                    arm7_gate_decision["chosen_mode"] if arm7_gate_decision is not None else "inbatch_reweight"
                ),
            )
            per_arm_runs[arm_name].append(rec)
            m1_s = rec["milestone_1"]["steps"]
            m1_w = rec["milestone_1"]["wall_seconds"]
            m2_s = rec["milestone_2"]["steps"]
            m2_w = rec["milestone_2"]["wall_seconds"]
            log(
                f"  done {arm_name}[s={s_int}]: wall={rec['train_wall_seconds']:.1f}s "
                f"({rec['ms_per_step']:.0f}ms/st), val={rec['final_val_nll']:.4f}, "
                f"test={rec['heldout_test_nll']:.4f}, pass@1={rec['heldout_pass_at_1']:.3f}, "
                f"M1=({m1_s if m1_s is None else round(m1_s,1)}st / {m1_w if m1_w is None else round(m1_w,1)}s), "
                f"M2=({m2_s if m2_s is None else round(m2_s,1)}st / {m2_w if m2_w is None else round(m2_w,1)}s), "
                f"opt={rec['optimizer_state_bytes']}B"
            )

    # Equal wall-clock cutoff evaluation per seed
    per_seed_cutoffs: dict[int, dict[str, float]] = {}
    for idx, seed in enumerate(seeds):
        s_int = int(seed)
        arm0_wall = float(per_arm_runs["arm0_adamw_cosine"][idx]["train_wall_seconds"])
        common_wall = min(float(per_arm_runs[arm][idx]["train_wall_seconds"]) for arm in ARM_NAMES)
        per_seed_cutoffs[s_int] = {
            "arm0_wall_seconds": arm0_wall,
            "common_min_wall_seconds": common_wall,
        }
        for arm in ARM_NAMES:
            run = per_arm_runs[arm][idx]
            run["val_nll_at_arm0_wall"] = _interpolate_nll_at_wall(run["val_nll_curve"], arm0_wall)
            run["val_nll_at_common_wall"] = _interpolate_nll_at_wall(run["val_nll_curve"], common_wall)
            run["val_nll_wall_auc"] = _wall_auc_up_to(run["val_nll_curve"], common_wall)

    # Aggregate arm summaries
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in ARM_NAMES:
        runs = per_arm_runs[arm]
        arm_summaries[arm] = {
            "heldout_test_nll": _mean_std([r["heldout_test_nll"] for r in runs]),
            "heldout_pass_at_1": _mean_std([r["heldout_pass_at_1"] for r in runs]),
            "heldout_format_ok_rate": _mean_std([r["heldout_format_ok_rate"] for r in runs]),
            "final_val_nll": _mean_std([r["final_val_nll"] for r in runs]),
            "best_val_nll": _mean_std([r["best_val_nll"] for r in runs]),
            "val_nll_at_arm0_wall": _mean_std([r["val_nll_at_arm0_wall"] for r in runs]),
            "val_nll_at_common_wall": _mean_std([r["val_nll_at_common_wall"] for r in runs]),
            "val_nll_auc": _mean_std([r["val_nll_auc"] for r in runs]),
            "val_nll_wall_auc": _mean_std([r["val_nll_wall_auc"] for r in runs]),
            "lm_test_nll": _mean_std([r["lm_test_nll"] for r in runs]),
            "delta_lm_nll": _mean_std([r["delta_lm_nll"] for r in runs]),
            "train_wall_seconds": _mean_std([r["train_wall_seconds"] for r in runs]),
            "ms_per_step": _mean_std([r["ms_per_step"] for r in runs]),
            "prescreen_wall_seconds": _mean_std([r["prescreen_wall_seconds"] for r in runs]),
            "steps_to_m1": _optional_mean_std([r["milestone_1"]["steps"] for r in runs]),
            "wall_seconds_to_m1": _optional_mean_std([r["milestone_1"]["wall_seconds"] for r in runs]),
            "steps_to_m2": _optional_mean_std([r["milestone_2"]["steps"] for r in runs]),
            "wall_seconds_to_m2": _optional_mean_std([r["milestone_2"]["wall_seconds"] for r in runs]),
            "optimizer_state_bytes": int(runs[0]["optimizer_state_bytes"]),
            "final_trainable_params": int(runs[0]["final_trainable_params"]),
            "final_total_neurons": int(runs[0]["final_total_neurons"]),
            "avg_active_params_over_training": _mean_std([r["avg_active_params_over_training"] for r in runs]),
            "max_split_logit_shock": float(max(r["max_split_logit_shock"] for r in runs)),
            "max_rollback_weight_drift": float(max(r["max_rollback_weight_drift"] for r in runs)),
            "total_rollback_events": int(sum(r["total_rollback_events"] for r in runs)),
        }

    # Build strict, unvarnished litmus verdicts vs arm0_adamw_cosine
    base_sum = arm_summaries["arm0_adamw_cosine"]
    base_opt_bytes = max(base_sum["optimizer_state_bytes"], 1)
    litmus_verdicts: dict[str, dict[str, Any]] = {}

    def _safe_ratio(base_val: float | None, arm_val: float | None) -> float | None:
        if base_val is None or arm_val is None or arm_val <= 1e-12:
            return None
        return float(base_val) / float(arm_val)

    for arm in ARM_NAMES:
        s = arm_summaries[arm]
        m1_step_x = _safe_ratio(base_sum["steps_to_m1"]["mean"], s["steps_to_m1"]["mean"])
        m1_wall_x = _safe_ratio(base_sum["wall_seconds_to_m1"]["mean"], s["wall_seconds_to_m1"]["mean"])
        m2_step_x = _safe_ratio(base_sum["steps_to_m2"]["mean"], s["steps_to_m2"]["mean"])
        m2_wall_x = _safe_ratio(base_sum["wall_seconds_to_m2"]["mean"], s["wall_seconds_to_m2"]["mean"])

        # Honest flag: step gain masked by real wall-clock slowdown!
        m1_step_gain_wall_loss = bool(m1_step_x is not None and m1_wall_x is not None and m1_step_x > 1.0 and m1_wall_x < 1.0)
        m2_step_gain_wall_loss = bool(m2_step_x is not None and m2_wall_x is not None and m2_step_x > 1.0 and m2_wall_x < 1.0)
        wall_negative_despite_step = m1_step_gain_wall_loss or m2_step_gain_wall_loss

        eq_wall_delta = float(s["val_nll_at_arm0_wall"]["mean"] - base_sum["val_nll_at_arm0_wall"]["mean"])
        test_nll_delta = float(s["heldout_test_nll"]["mean"] - base_sum["heldout_test_nll"]["mean"])
        opt_mem_savings_pct = (1.0 - float(s["optimizer_state_bytes"]) / float(base_opt_bytes)) * 100.0

        if arm == "arm0_adamw_cosine":
            verdict = "BASELINE"
        elif wall_negative_despite_step:
            verdict = "WALL_CLOCK_NEGATIVE_DESPITE_STEP_GAIN"
        elif (
            (m1_wall_x is not None and m1_wall_x >= 1.15)
            or (m2_wall_x is not None and m2_wall_x >= 1.15)
            or (m2_wall_x is None and base_sum["steps_to_m2"]["hit_count"] == 0 and s["steps_to_m2"]["hit_count"] > 0)
        ) and eq_wall_delta <= 0.0:
            verdict = "WALL_CLOCK_SPEEDUP_CONFIRMED"
        elif eq_wall_delta < -0.005 and (m1_wall_x is None or m1_wall_x >= 1.0):
            verdict = "WALL_CLOCK_IMPROVED"
        else:
            verdict = "WALL_CLOCK_NEGATIVE_OR_NEUTRAL"

        litmus_verdicts[arm] = {
            "verdict": verdict,
            "m1_step_speedup_x": m1_step_x,
            "m1_wall_speedup_x": m1_wall_x,
            "m2_step_speedup_x": m2_step_x,
            "m2_wall_speedup_x": m2_wall_x,
            "wall_clock_negative_despite_step_gain": wall_negative_despite_step,
            "equal_wall_val_nll_delta_vs_arm0": eq_wall_delta,
            "heldout_test_nll_delta_vs_arm0": test_nll_delta,
            "heldout_pass1_delta_vs_arm0": float(
                s["heldout_pass_at_1"]["mean"] - base_sum["heldout_pass_at_1"]["mean"]
            ),
            "optimizer_state_savings_pct_vs_arm0": float(opt_mem_savings_pct),
            "per_step_wall_ratio_vs_arm0": float(
                s["ms_per_step"]["mean"] / max(base_sum["ms_per_step"]["mean"], 1e-6)
            ),
        }

    # Physics & Engineering Audit
    all_final_params = {arm_summaries[a]["final_trainable_params"] for a in ARM_NAMES}
    max_shock_all = max(arm_summaries[a]["max_split_logit_shock"] for a in ARM_NAMES)
    max_drift_all = max(arm_summaries[a]["max_rollback_weight_drift"] for a in ARM_NAMES)
    physics_audit = {
        "exact_final_param_parity_verified": len(all_final_params) == 1,
        "final_trainable_params_all_arms": int(next(iter(all_final_params))),
        "max_split_logit_shock": float(max_shock_all),
        "zero_shock_verified": bool(max_shock_all <= 1e-4),
        "max_rollback_weight_drift": float(max_drift_all),
        "zero_rollback_drift_verified": bool(max_drift_all == 0.0),
        "arm7_learnability_gate_decision": arm7_gate_decision,
    }

    # 5090 From-Scratch Pretraining Nano-TLC Architecture Audit (~20-35s)
    log("Running 5090 scratch-pretraining Nano-TLC architecture audit (Standard GPT vs Nano-TLC)...")
    scratch_train_texts = [f"{t.prompt}\nAnswer: {t.answer}" for t in bundle.eval_train] + [
        t.prompt for t in bundle.lm_test[: len(bundle.lm_test) // 2]
    ]
    scratch_val_texts = [f"{t.prompt}\nAnswer: {t.answer}" for t in bundle.eval_val] + [
        t.prompt for t in bundle.lm_test[len(bundle.lm_test) // 2 :]
    ]
    scratch_cfg = ScratchAuditConfig(
        total_steps=cfg.scratch_total_steps,
        eval_interval=cfg.scratch_eval_interval,
        target_val_loss=cfg.scratch_target_val_loss,
        seed=0,
    )
    scratch_audit = run_nano_tlc_scratch_audit(
        scratch_train_texts,
        scratch_val_texts,
        device=runtime.device,
        config=scratch_cfg,
    )
    log(
        f"Scratch audit done: GPT val={scratch_audit['arms']['gpt_baseline_adamw']['final_val_loss']:.4f}, "
        f"Nano-TLC(AdamW) val={scratch_audit['arms']['nano_tlc_arch_adamw']['final_val_loss']:.4f}, "
        f"Nano-TLC(NorMuon+WSD) val={scratch_audit['arms']['nano_tlc_arch_normuon_wsd']['final_val_loss']:.4f}"
    )

    total_wall = perf_counter() - started_total
    return {
        "item": "#39",
        "experiment": "nano_speed_fusion_8arm_qwen35_0.8b_plus_5090_scratch_audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": bool(quick),
        "seeds": [int(s) for s in seeds],
        "model_identity": runtime.identity,
        "config": asdict(cfg),
        "dataset_audit": {
            "zero_overlap_audit": bundle.zero_overlap_audit,
            "split_manifest": bundle.split_manifest,
        },
        "frozen_baseline": frozen_baseline,
        "equal_wall_clock_cutoffs_by_seed": per_seed_cutoffs,
        "physics_and_guard_audit": physics_audit,
        "arm_summaries": arm_summaries,
        "litmus_verdicts": litmus_verdicts,
        "per_arm_seed_runs": per_arm_runs,
        "nano_tlc_scratch_audit": scratch_audit,
        "total_wall_seconds": float(total_wall),
    }
