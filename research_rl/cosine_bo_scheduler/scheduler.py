"""Plug-and-play Cosine Warmup + Online Trust-Region GP-BO Scheduler with EI Early Stopping.

Minimal 10-line PyTorch usage::

    from research_rl.cosine_bo_scheduler import CosineWarmupOnlineBOScheduler

    scheduler = CosineWarmupOnlineBOScheduler(
        optimizer, total_steps=48, warmup_steps=12, window_steps=6, base_clip_norm=1.0
    )
    scheduler.observe_initial_validation(eval_val_loss())
    for step in range(48):
        loss = compute_loss()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, scheduler.current_clip_norm).item()
        optimizer.step()
        scheduler.step(grad_norm=grad_norm)
        if scheduler.is_validation_step():
            if scheduler.observe_validation(eval_val_loss(), window_wall_sec=win_dt).should_stop:
                break
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import torch

from .gp_bo import (
    BOSuggestion,
    GPBOConfig,
    HyperparamPoint,
    OnlineTrustRegionGPBO,
    compute_window_utility,
)


@dataclass(frozen=True)
class ValidationDecision:
    """Structured decision emitted at every validation window."""

    step: int
    val_loss: float
    best_val_loss: float
    utility: float
    stability_penalty: float
    ei_max: float
    ei_pos_max: float
    ucb_max: float
    tr_radius: float
    bo_overhead_ms: float
    lr: float
    clip_norm: float
    weight_decay: float
    lr_mult: float
    wd_scale: float
    action: str
    rolled_back: bool
    rollback_max_weight_drift: float
    should_stop: bool
    stop_reason: str | None


def cosine_warmup_factor(step: int, warmup_steps: int, min_lr_ratio: float) -> float:
    """Smooth half-cosine warmup ramp from min_lr_ratio up to 1.0 over [0, warmup_steps)."""
    if warmup_steps <= 0:
        return 1.0
    progress = min(max(float(step + 1) / float(warmup_steps), 0.0), 1.0)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 - math.cos(math.pi * progress))


def cosine_anneal_factor(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
) -> float:
    """Standard cosine annealing envelope from 1.0 down to min_lr_ratio after warmup."""
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(max(float(step - warmup_steps) / float(decay_steps), 0.0), 1.0)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _clone_optimizer_state(optimizer: torch.optim.Optimizer) -> dict[int, dict[str, object]]:
    """Deep-copy optimizer state tensors onto CPU for bit-exact rollback."""
    saved: dict[int, dict[str, object]] = {}
    for idx, param in enumerate(_iter_optimizer_params(optimizer)):
        st = optimizer.state.get(param)
        if not st:
            continue
        copied: dict[str, object] = {}
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                copied[k] = v.detach().to(device="cpu", copy=True)
            else:
                copied[k] = copy.deepcopy(v)
        saved[idx] = copied
    return saved


def _restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    saved: dict[int, dict[str, object]],
) -> None:
    """Restore optimizer state tensors in-place onto each parameter's current device."""
    params = _iter_optimizer_params(optimizer)
    optimizer.state.clear()
    for idx, param in enumerate(params):
        st = saved.get(idx)
        if not st:
            continue
        restored: dict[str, object] = {}
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                target_device = param.device if v.ndim > 0 else v.device
                restored[k] = v.to(device=target_device, copy=True)
            else:
                restored[k] = copy.deepcopy(v)
        optimizer.state[param] = restored


def _iter_optimizer_params(optimizer: torch.optim.Optimizer) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for group in optimizer.param_groups:
        for p in group["params"]:
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return params


class CosineWarmupOnlineBOScheduler:
    """Cosine Warmup + Online Trust-Region Matérn-5/2 GP-BO Hyperparameter Scheduler + EI Early Stopping.

    Stage 1 (steps 0 .. warmup_steps-1):
        Smooth half-cosine warmup ramp while passively logging window observations as GP prior points.
        If a catastrophic validation spike occurs during warmup, Zero-Regression Guard rolls back to
        the best snapshot and invokes BO immediately to recover into a safe hyperparameter regime.

    Stage 2 (steps >= warmup_steps):
        Uses cosine annealing as a prior envelope and multiplies live BO-selected
        (lr_mult, clip_norm, wd_scale) directly into ``optimizer.param_groups`` at every step.
        Emits mathematically interpretable EI-saturation or sustained-overfit early stopping with
        exact (0.0 drift) best-checkpoint restoration.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
        warmup_steps: int = 12,
        window_steps: int = 6,
        min_lr_ratio: float = 0.05,
        base_clip_norm: float = 1.0,
        base_weight_decay: float | None = None,
        bo_config: GPBOConfig | None = None,
        ei_stop_tol: float = 0.02,
        ei_pos_stop_tol: float = 0.03,
        stop_patience: int = 2,
        min_val_delta: float = 0.005,
        degradation_patience: int = 2,
        degradation_margin: float = 0.08,
        spike_rollback_ratio: float = 1.12,
        spike_rollback_abs: float = 0.18,
        enable_rollback: bool = True,
        restore_best_on_stop: bool = True,
        tracked_params: Iterable[torch.nn.Parameter] | None = None,
        seed: int = 0,
    ) -> None:
        if total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        if warmup_steps < 0 or warmup_steps > total_steps:
            raise ValueError("warmup_steps must lie in [0, total_steps]")
        if window_steps < 1:
            raise ValueError("window_steps must be >= 1")
        if not (0.0 < min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must lie in (0, 1]")
        if not (math.isfinite(base_clip_norm) and base_clip_norm > 0.0):
            raise ValueError("base_clip_norm must be finite and positive")

        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.window_steps = int(window_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        self.base_clip_norm = float(base_clip_norm)
        self.ei_stop_tol = float(ei_stop_tol)
        self.ei_pos_stop_tol = float(ei_pos_stop_tol)
        self.stop_patience = int(stop_patience)
        self.min_val_delta = float(min_val_delta)
        self.degradation_patience = int(degradation_patience)
        self.degradation_margin = float(degradation_margin)
        self.spike_rollback_ratio = float(spike_rollback_ratio)
        self.spike_rollback_abs = float(spike_rollback_abs)
        self.enable_rollback = bool(enable_rollback)
        self.restore_best_on_stop = bool(restore_best_on_stop)

        self._base_lrs: list[float] = [float(g["lr"]) for g in optimizer.param_groups]
        self._base_wds: list[float] = [
            float(base_weight_decay if base_weight_decay is not None else g.get("weight_decay", 0.0))
            for g in optimizer.param_groups
        ]

        cfg = bo_config if bo_config is not None else GPBOConfig(seed=seed)
        self.bo = OnlineTrustRegionGPBO(cfg)
        self._tracked_params: list[torch.nn.Parameter] = (
            list(tracked_params) if tracked_params is not None else _iter_optimizer_params(optimizer)
        )

        # Runtime state
        self._step: int = 0
        self._current_point: HyperparamPoint = HyperparamPoint(
            lr_mult=1.0,
            clip_norm=min(max(base_clip_norm, self.bo.bounds.clip_norm_min), self.bo.bounds.clip_norm_max),
            wd_scale=1.0,
        )
        self._best_val_loss: float = math.inf
        self._prev_val_loss: float | None = None
        self._best_step: int = 0
        self._no_improve_windows: int = 0
        self._degradation_streak: int = 0
        self._should_stop: bool = False
        self._stop_reason: str | None = None
        self._window_grad_norms: list[float] = []
        self._bo_overhead_ms_total: float = 0.0
        self._hyperparam_updates_count: int = 0
        self._rollback_count: int = 0
        self._rollback_max_weight_drift: float = 0.0
        self._warmup_overridden_by_rollback: bool = False

        self._best_param_snapshot: list[torch.Tensor] | None = None
        self._best_optim_snapshot: dict[int, dict[str, object]] | None = None

        self.hyperparam_history: list[dict[str, object]] = []
        self.step_history: list[dict[str, float | int]] = []

        # Capture step-0 snapshot and apply step-0 warmup hyperparameters immediately.
        self._capture_best_snapshot()
        self.apply_current_hyperparams()

    # ------------------------------------------------------------------
    # Public live properties
    # ------------------------------------------------------------------
    @property
    def current_step(self) -> int:
        return self._step

    @property
    def current_point(self) -> HyperparamPoint:
        return self._current_point

    @property
    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    @property
    def current_clip_norm(self) -> float:
        return float(self._current_point.clip_norm)

    @property
    def current_weight_decay(self) -> float:
        return float(self.optimizer.param_groups[0].get("weight_decay", 0.0))

    @property
    def should_stop(self) -> bool:
        return self._should_stop

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def best_val_loss(self) -> float:
        return self._best_val_loss

    @property
    def best_step(self) -> int:
        return self._best_step

    @property
    def bo_overhead_ms_total(self) -> float:
        return self._bo_overhead_ms_total

    @property
    def hyperparam_updates_count(self) -> int:
        return self._hyperparam_updates_count

    @property
    def rollback_count(self) -> int:
        return self._rollback_count

    @property
    def rollback_max_weight_drift(self) -> float:
        return self._rollback_max_weight_drift

    # ------------------------------------------------------------------
    # Snapshot / bit-exact restoration
    # ------------------------------------------------------------------
    def _capture_best_snapshot(self) -> None:
        if not self._tracked_params:
            return
        self._best_param_snapshot = [
            p.detach().to(device="cpu", copy=True) for p in self._tracked_params
        ]
        self._best_optim_snapshot = _clone_optimizer_state(self.optimizer)

    def restore_best(self, *, restore_optimizer: bool = False) -> float:
        """Restore the best-validation parameter snapshot with 0.0 bit-exact drift."""
        if not self._tracked_params or self._best_param_snapshot is None:
            return 0.0
        max_drift = 0.0
        with torch.no_grad():
            for param, snap in zip(self._tracked_params, self._best_param_snapshot, strict=True):
                param.copy_(snap.to(device=param.device, dtype=param.dtype))
                drift = float((param.detach().cpu() - snap).abs().max().item())
                if drift > max_drift:
                    max_drift = drift
        if restore_optimizer and self._best_optim_snapshot is not None:
            _restore_optimizer_state(self.optimizer, self._best_optim_snapshot)
        self._rollback_max_weight_drift = max(self._rollback_max_weight_drift, max_drift)
        return max_drift

    # ------------------------------------------------------------------
    # Envelope & live hyperparameter writing into optimizer.param_groups
    # ------------------------------------------------------------------
    def _envelope_factor(self, step: int) -> float:
        if step < self.warmup_steps:
            return cosine_warmup_factor(step, self.warmup_steps, self.min_lr_ratio)
        return cosine_anneal_factor(step, self.warmup_steps, self.total_steps, self.min_lr_ratio)

    def apply_current_hyperparams(self, step: int | None = None) -> tuple[float, float, float]:
        """Write live lr and weight_decay directly into optimizer.param_groups."""
        s = self._step if step is None else int(step)
        env = self._envelope_factor(s)
        lr_mult = self._current_point.lr_mult
        wd_scale = self._current_point.wd_scale
        for group, base_lr, base_wd in zip(self.optimizer.param_groups, self._base_lrs, self._base_wds, strict=True):
            min_lr = base_lr * self.min_lr_ratio * self.bo.bounds.lr_mult_min
            max_lr = base_lr * self.bo.bounds.lr_mult_max
            eff_lr = min(max(base_lr * env * lr_mult, min_lr), max_lr)
            group["lr"] = float(eff_lr)
            if "weight_decay" in group or base_wd > 0.0:
                group["weight_decay"] = float(max(0.0, base_wd * wd_scale))
        return self.current_lr, self.current_clip_norm, self.current_weight_decay

    def observe_initial_validation(self, val_loss: float) -> None:
        """Record step-0 validation loss (optional but recommended for instant spike protection)."""
        if not math.isfinite(val_loss):
            return
        self._best_val_loss = float(val_loss)
        self._prev_val_loss = float(val_loss)
        self._best_step = 0
        self._capture_best_snapshot()
        self.hyperparam_history.append(
            {
                "step": 0,
                "lr": self.current_lr,
                "clip_norm": self.current_clip_norm,
                "weight_decay": self.current_weight_decay,
                "lr_mult": self._current_point.lr_mult,
                "wd_scale": self._current_point.wd_scale,
                "val_loss": float(val_loss),
                "best_val_loss": self._best_val_loss,
                "utility": 0.0,
                "ei_max": 0.0,
                "ei_pos_max": 0.0,
                "ucb_max": 0.0,
                "tr_radius": self.bo.tr_radius,
                "action": "init_baseline",
                "bo_overhead_ms": 0.0,
            }
        )

    def step(self, *, grad_norm: float | None = None) -> tuple[float, float, float]:
        """Advance scheduler by 1 optimizer step and update optimizer.param_groups for next step."""
        self.step_history.append(
            {
                "step": self._step,
                "lr": self.current_lr,
                "clip_norm": self.current_clip_norm,
                "weight_decay": self.current_weight_decay,
                "lr_mult": self._current_point.lr_mult,
                "wd_scale": self._current_point.wd_scale,
            }
        )
        if grad_norm is not None:
            self._window_grad_norms.append(float(grad_norm))
        self._step += 1
        return self.apply_current_hyperparams(self._step)

    def is_validation_step(self) -> bool:
        """Return True when the current completed step is at a validation window boundary."""
        return self._step > 0 and (self._step % self.window_steps == 0)

    def observe_validation(
        self,
        val_loss: float,
        *,
        window_wall_sec: float = 1.0,
        max_grad_norm: float | None = None,
    ) -> ValidationDecision:
        """Consume a validation measurement, update GP-BO, mutate live hyperparams, and check early stop."""
        if max_grad_norm is None and self._window_grad_norms:
            if any(not math.isfinite(g) for g in self._window_grad_norms):
                max_grad_norm = math.nan
            else:
                max_grad_norm = max(self._window_grad_norms)
        self._window_grad_norms.clear()

        val_f = float(val_loss)
        prev_val = self._prev_val_loss if self._prev_val_loss is not None else val_f
        utility, stability_penalty, is_unstable = compute_window_utility(
            prev_val,
            val_f,
            window_wall_sec,
            max_grad_norm=max_grad_norm,
            clip_norm=self.current_clip_norm,
        )

        # Evaluate spike rollback & best-checkpoint tracking.
        rolled_back = False
        drift = 0.0
        finite_val = math.isfinite(val_f)
        has_best = math.isfinite(self._best_val_loss)

        is_spike = (not finite_val) or (
            has_best
            and val_f > self._best_val_loss * self.spike_rollback_ratio
            and val_f > self._best_val_loss + self.spike_rollback_abs
        )

        if finite_val and (not has_best or val_f < self._best_val_loss):
            improvement = (self._best_val_loss - val_f) if has_best else math.inf
            self._best_val_loss = val_f
            self._best_step = self._step
            self._capture_best_snapshot()
            self._degradation_streak = 0
            if improvement >= self.min_val_delta:
                self._no_improve_windows = 0
            else:
                self._no_improve_windows += 1
        else:
            self._no_improve_windows += 1
            if (not finite_val) or (has_best and val_f > self._best_val_loss + self.degradation_margin):
                self._degradation_streak += 1
            else:
                self._degradation_streak = 0

        if is_spike and self.enable_rollback and self._best_param_snapshot is not None:
            drift = self.restore_best(restore_optimizer=True)
            rolled_back = True
            self._rollback_count += 1
            self._prev_val_loss = self._best_val_loss if math.isfinite(self._best_val_loss) else prev_val
            if self._step < self.warmup_steps:
                self._warmup_overridden_by_rollback = True
        else:
            self._prev_val_loss = val_f if finite_val else prev_val

        # Record the window observation into the exact Matérn-5/2 GP.
        # During warmup, log the actual window-average effective lr_mult so the GP
        # cleanly distinguishes low-LR early warmup from full-LR late warmup!
        if self._step <= self.warmup_steps and not self._warmup_overridden_by_rollback:
            win_start = max(0, self._step - self.window_steps)
            factors = [
                cosine_warmup_factor(s, self.warmup_steps, self.min_lr_ratio)
                for s in range(win_start, self._step)
            ]
            avg_factor = sum(factors) / max(len(factors), 1)
            eff_lr_mult = min(
                max(self._current_point.lr_mult * avg_factor, self.bo.bounds.lr_mult_min),
                self.bo.bounds.lr_mult_max,
            )
            observed_point = HyperparamPoint(
                lr_mult=eff_lr_mult,
                clip_norm=self._current_point.clip_norm,
                wd_scale=self._current_point.wd_scale,
            )
        else:
            observed_point = self._current_point
        self.bo.observe(observed_point, utility, is_unstable=is_unstable or rolled_back)

        # Query GP posterior over the dynamic trust region for EI/UCB + next hyperparams.
        suggestion: BOSuggestion = self.bo.suggest()
        self._bo_overhead_ms_total += suggestion.bo_overhead_ms

        in_warmup = (self._step < self.warmup_steps) and not self._warmup_overridden_by_rollback
        eligible_for_stop = (
            self._step >= self.warmup_steps + self.window_steps
            and self.bo.num_observations >= 2
        )

        action = "warmup_prior_log"
        if eligible_for_stop and (
            self._no_improve_windows >= self.stop_patience
            and suggestion.ei_max < self.ei_stop_tol
        ):
            self._should_stop = True
            self._stop_reason = "ei_saturation"
            action = "early_stop_ei_saturation"
        elif eligible_for_stop and (
            (self._degradation_streak >= self.degradation_patience)
            or (self._no_improve_windows >= self.stop_patience + 1 and self._rollback_count >= 1)
        ):
            self._should_stop = True
            self._stop_reason = "overfit_degradation"
            action = "early_stop_overfit_degradation"
        elif rolled_back:
            # Zero-Regression Guard triggered: immediately switch to BO's safer proposal.
            safe_pt = suggestion.point
            # Guarantee lr_mult is reduced relative to the offending setting when rolling back a spike.
            if safe_pt.lr_mult >= observed_point.lr_mult * 0.80:
                safe_pt = HyperparamPoint(
                    lr_mult=max(self.bo.bounds.lr_mult_min, observed_point.lr_mult * 0.40),
                    clip_norm=min(safe_pt.clip_norm, max(self.bo.bounds.clip_norm_min, observed_point.clip_norm * 0.7)),
                    wd_scale=safe_pt.wd_scale,
                )
            self._set_point(safe_pt)
            action = "rollback_and_bo_recover"
        elif not in_warmup:
            self._set_point(suggestion.point)
            action = "bo_live_update"
        else:
            # Still inside clean warmup: preserve smooth half-cosine ramp while retaining GP prior point.
            self.apply_current_hyperparams(self._step)

        if self._should_stop and self.restore_best_on_stop and self._best_param_snapshot is not None:
            stop_drift = self.restore_best(restore_optimizer=False)
            drift = max(drift, stop_drift)

        record = {
            "step": self._step,
            "lr": self.current_lr,
            "clip_norm": self.current_clip_norm,
            "weight_decay": self.current_weight_decay,
            "lr_mult": self._current_point.lr_mult,
            "wd_scale": self._current_point.wd_scale,
            "val_loss": val_f if finite_val else None,
            "best_val_loss": self._best_val_loss if math.isfinite(self._best_val_loss) else None,
            "utility": utility,
            "stability_penalty": stability_penalty,
            "ei_max": suggestion.ei_max,
            "ei_pos_max": suggestion.ei_pos_max,
            "ucb_max": suggestion.ucb_max,
            "tr_radius": suggestion.tr_radius,
            "action": action,
            "rolled_back": rolled_back,
            "bo_overhead_ms": suggestion.bo_overhead_ms,
        }
        self.hyperparam_history.append(record)

        return ValidationDecision(
            step=self._step,
            val_loss=val_f,
            best_val_loss=self._best_val_loss,
            utility=utility,
            stability_penalty=stability_penalty,
            ei_max=suggestion.ei_max,
            ei_pos_max=suggestion.ei_pos_max,
            ucb_max=suggestion.ucb_max,
            tr_radius=suggestion.tr_radius,
            bo_overhead_ms=suggestion.bo_overhead_ms,
            lr=self.current_lr,
            clip_norm=self.current_clip_norm,
            weight_decay=self.current_weight_decay,
            lr_mult=self._current_point.lr_mult,
            wd_scale=self._current_point.wd_scale,
            action=action,
            rolled_back=rolled_back,
            rollback_max_weight_drift=drift,
            should_stop=self._should_stop,
            stop_reason=self._stop_reason,
        )

    def _set_point(self, new_point: HyperparamPoint) -> None:
        changed = (
            abs(new_point.lr_mult - self._current_point.lr_mult) > 1e-6
            or abs(new_point.clip_norm - self._current_point.clip_norm) > 1e-6
            or abs(new_point.wd_scale - self._current_point.wd_scale) > 1e-6
        )
        self._current_point = new_point
        self.apply_current_hyperparams(self._step)
        if changed:
            self._hyperparam_updates_count += 1

    # ------------------------------------------------------------------
    # Checkpointing: state_dict / load_state_dict
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, object]:
        return {
            "step": self._step,
            "current_point": self._current_point.as_dict(),
            "best_val_loss": self._best_val_loss if math.isfinite(self._best_val_loss) else None,
            "prev_val_loss": self._prev_val_loss,
            "best_step": self._best_step,
            "no_improve_windows": self._no_improve_windows,
            "degradation_streak": self._degradation_streak,
            "should_stop": self._should_stop,
            "stop_reason": self._stop_reason,
            "window_grad_norms": list(self._window_grad_norms),
            "bo_overhead_ms_total": self._bo_overhead_ms_total,
            "hyperparam_updates_count": self._hyperparam_updates_count,
            "rollback_count": self._rollback_count,
            "rollback_max_weight_drift": self._rollback_max_weight_drift,
            "warmup_overridden_by_rollback": self._warmup_overridden_by_rollback,
            "base_lrs": list(self._base_lrs),
            "base_wds": list(self._base_wds),
            "bo": self.bo.state_dict(),
            "hyperparam_history": copy.deepcopy(self.hyperparam_history),
            "step_history": copy.deepcopy(self.step_history),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self._step = int(state["step"])  # type: ignore[arg-type]
        cp = state["current_point"]
        self._current_point = HyperparamPoint(
            lr_mult=float(cp["lr_mult"]),  # type: ignore[index]
            clip_norm=float(cp["clip_norm"]),  # type: ignore[index]
            wd_scale=float(cp["wd_scale"]),  # type: ignore[index]
        )
        bvl = state["best_val_loss"]
        self._best_val_loss = math.inf if bvl is None else float(bvl)  # type: ignore[arg-type]
        pvl = state["prev_val_loss"]
        self._prev_val_loss = None if pvl is None else float(pvl)  # type: ignore[arg-type]
        self._best_step = int(state["best_step"])  # type: ignore[arg-type]
        self._no_improve_windows = int(state["no_improve_windows"])  # type: ignore[arg-type]
        self._degradation_streak = int(state["degradation_streak"])  # type: ignore[arg-type]
        self._should_stop = bool(state["should_stop"])
        sr = state["stop_reason"]
        self._stop_reason = None if sr is None else str(sr)
        self._window_grad_norms = [float(x) for x in state["window_grad_norms"]]  # type: ignore[index]
        self._bo_overhead_ms_total = float(state["bo_overhead_ms_total"])  # type: ignore[arg-type]
        self._hyperparam_updates_count = int(state["hyperparam_updates_count"])  # type: ignore[arg-type]
        self._rollback_count = int(state["rollback_count"])  # type: ignore[arg-type]
        self._rollback_max_weight_drift = float(state["rollback_max_weight_drift"])  # type: ignore[arg-type]
        self._warmup_overridden_by_rollback = bool(state["warmup_overridden_by_rollback"])
        self._base_lrs = [float(x) for x in state["base_lrs"]]  # type: ignore[index]
        self._base_wds = [float(x) for x in state["base_wds"]]  # type: ignore[index]
        self.bo.load_state_dict(state["bo"])  # type: ignore[arg-type]
        self.hyperparam_history = copy.deepcopy(state["hyperparam_history"])  # type: ignore[arg-type]
        self.step_history = copy.deepcopy(state["step_history"])  # type: ignore[arg-type]
        self.apply_current_hyperparams(self._step)
