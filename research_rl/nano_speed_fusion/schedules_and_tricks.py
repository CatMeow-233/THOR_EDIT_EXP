"""Modded-NanoGPT convergence speed tricks + Item #29 low-freq BO guard & RHO learnability selection.

Includes:
  - `cosine_lr` and `wsd_lr` (Warmup-Stable-Decay with 1-sqrt / linear cooldown)
  - `TailWeightAverager` (Tail EMA / CMA weight averaging during cooldown, dynamic-rank safe)
  - `logit_softcap` (`cap * tanh(logits / cap)`) + zero-hook Qwen teacher-forcing loss wrapper
  - `OnlineLearnabilityBatchSelector`:
      * `select_batch`: RHO-style forward pre-screening over a larger candidate pool (full wall time billed!)
      * `inbatch_learnability_loss`: Zero-extra-forward in-batch learnability reweighting
  - `ZeroOverheadConflictTracker`: collects per-neuron conflict scores & axes directly from live training grads
  - `LowFreqBOGuard`: reuses Item #29 `Matern52TrustRegionBO` at low-frequency eval checkpoints with 0.0-drift rollback
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from torch import nn

from research_rl.cosine_bo_scheduler.gp_bo import (
    GPBOConfig,
    HyperparamBounds,
    HyperparamPoint,
    OnlineTrustRegionGPBO,
    compute_window_utility,
)


def cosine_lr(
    base_lr: float,
    step_idx: int,
    total_steps: int,
    *,
    warmup_steps: int = 8,
    min_lr_ratio: float = 0.15,
) -> float:
    """Standard linear warmup + cosine decay learning rate schedule."""
    if step_idx < warmup_steps:
        return float(base_lr) * float(step_idx + 1) / float(max(warmup_steps, 1))
    denom = max(total_steps - warmup_steps, 1)
    progress = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine)


def wsd_lr(
    base_lr: float,
    step_idx: int,
    total_steps: int,
    *,
    warmup_steps: int = 6,
    cooldown_frac: float = 0.25,
    min_lr_ratio: float = 0.05,
    cooldown_style: str = "1_minus_sqrt",
) -> float:
    """Warmup-Stable-Decay (WSD) schedule from modded-nanogpt / MiniCPM.

    Maintains full peak LR across the entire stable middle plateau, then cools down rapidly
    in the final `cooldown_frac` fraction using `1 - sqrt(p)` (or linear) decay.
    """
    if step_idx < warmup_steps:
        return float(base_lr) * float(step_idx + 1) / float(max(warmup_steps, 1))
    cooldown_steps = max(1, int(round(float(total_steps) * float(cooldown_frac))))
    decay_start = max(warmup_steps, int(total_steps) - cooldown_steps)
    if step_idx < decay_start:
        return float(base_lr)
    denom = max(total_steps - decay_start, 1)
    progress = min(1.0, max(0.0, float(step_idx - decay_start + 1) / float(denom)))
    if cooldown_style == "1_minus_sqrt":
        decay = 1.0 - math.sqrt(progress)
    elif cooldown_style == "linear":
        decay = 1.0 - progress
    elif cooldown_style == "cosine":
        decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unsupported cooldown_style={cooldown_style!r}")
    factor = float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * decay
    return float(base_lr) * factor


def logit_softcap(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    """Gemma-2 / modded-nanogpt logit soft-capping: cap * tanh(logits / cap)."""
    if cap <= 0.0 or not math.isfinite(cap):
        raise ValueError(f"cap must be finite and positive, got {cap}")
    return float(cap) * torch.tanh(logits / float(cap))


def teacher_forcing_per_sample_losses(
    runtime: Any,
    sequences: Sequence[tuple[list[int], list[int]]],
    *,
    softcap: float | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, list[int]]:
    """Zero-hook teacher forcing returning per-sample mean NLL and token counts.

    When `softcap=None`, produces mathematically identical logprobs to `runtime.teacher_forcing_batch`.
    When `softcap` is positive (e.g. 30.0), applies `cap * tanh(logits / cap)` to training logits
    without installing any PyTorch hooks on the frozen Qwen model.
    """
    if not sequences:
        raise ValueError("sequences must be non-empty")
    max_length = max(len(p) + len(c) - 1 for p, c in sequences)
    pad_id = runtime.tokenizer.pad_token_id
    rows: list[list[int]] = []
    masks: list[list[int]] = []
    pos_set: set[int] = set()
    for prompt, completion in sequences:
        p, c = list(prompt), list(completion)
        padding = max_length - len(p) - len(c) + 1
        rows.append(p + c[:-1] + [pad_id] * padding)
        masks.append([1] * (len(p) + len(c) - 1) + [0] * padding)
        pos_set.update(range(len(p) - 1, len(p) + len(c) - 1))
    positions = sorted(pos_set)
    logits = runtime.forward(
        rows,
        masks,
        logits_to_keep=torch.tensor(positions, device=runtime.device),
    ).logits
    offsets = {pos: i for i, pos in enumerate(positions)}
    sample_losses: list[torch.Tensor] = []
    token_counts: list[int] = []
    for i, (prompt, completion) in enumerate(sequences):
        start = offsets[len(prompt) - 1]
        pred = logits[i, start : start + len(completion)].float()
        if softcap is not None:
            pred = logit_softcap(pred, cap=float(softcap))
        if temperature != 1.0:
            pred = pred / float(temperature)
        targets = torch.as_tensor(completion, dtype=torch.long, device=runtime.device)
        token_lp = pred.gather(-1, targets[:, None]).squeeze(-1) - pred.logsumexp(dim=-1)
        sample_losses.append(-token_lp.mean())
        token_counts.append(len(completion))
    return torch.stack(sample_losses), token_counts


def teacher_forcing_loss_with_softcap(
    runtime: Any,
    sequences: Sequence[tuple[list[int], list[int]]],
    *,
    softcap: float | None = None,
) -> torch.Tensor:
    """Token-weighted batch mean NLL with optional zero-hook Logit Soft-Capping."""
    per_sample, counts = teacher_forcing_per_sample_losses(runtime, sequences, softcap=softcap)
    weights = torch.tensor(counts, dtype=torch.float32, device=per_sample.device)
    return (per_sample * weights).sum() / weights.sum().clamp_min(1.0)


class TailWeightAverager:
    """Tail-phase EMA / CMA weight averager safe for dynamic parameter shapes (e.g. widening).

    Updates shadow weights in float32 on the parameters' device only once `step_idx >= start_step`,
    adding negligible (<0.1 ms/step) overhead while smoothing cooldown iterates.
    """

    def __init__(
        self,
        *,
        start_step: int,
        mode: str = "ema",
        decay: float = 0.88,
    ) -> None:
        if mode not in ("ema", "cma"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'ema' or 'cma'")
        if not (0.0 < decay < 1.0):
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.start_step = int(start_step)
        self.mode = str(mode)
        self.decay = float(decay)
        self.shadow: list[torch.Tensor] | None = None
        self.num_updates: int = 0

    def reset(self) -> None:
        self.shadow = None
        self.num_updates = 0

    @property
    def active(self) -> bool:
        return self.shadow is not None and self.num_updates > 0

    @torch.no_grad()
    def update(self, params: Sequence[nn.Parameter], *, step_idx: int) -> bool:
        if step_idx < self.start_step:
            return False
        if self.shadow is None or len(self.shadow) != len(params) or any(
            s.shape != p.shape for s, p in zip(self.shadow, params, strict=True)
        ):
            self.shadow = [p.detach().float().clone() for p in params]
            self.num_updates = 1
            return True
        self.num_updates += 1
        if self.mode == "cma":
            alpha = 1.0 / float(self.num_updates)
        else:
            alpha = 1.0 - self.decay
        for s, p in zip(self.shadow, params, strict=True):
            s.lerp_(p.detach().float(), alpha)
        return True

    @contextmanager
    def use_averaged(self, params: Sequence[nn.Parameter]):
        """Temporarily swap averaged weights into `params`, restoring exact live weights on exit."""
        if not self.active or self.shadow is None or len(self.shadow) != len(params) or any(
            s.shape != p.shape for s, p in zip(self.shadow, params, strict=True)
        ):
            yield False
            return
        backup = [p.detach().clone() for p in params]
        try:
            with torch.no_grad():
                for p, s in zip(params, self.shadow, strict=True):
                    p.data.copy_(s.to(device=p.device, dtype=p.dtype))
            yield True
        finally:
            with torch.no_grad():
                for p, b in zip(params, backup, strict=True):
                    p.data.copy_(b)


@dataclass
class LearnabilitySelectionStats:
    total_candidates_screened: int = 0
    total_samples_selected: int = 0
    total_samples_skipped: int = 0
    total_prescreen_wall_seconds: float = 0.0
    mean_selected_score: float = 0.0
    mean_skipped_score: float = 0.0


class OnlineLearnabilityBatchSelector:
    """RHO-style online high-learnability sample selector & zero-overhead in-batch reweighter.

    Score(x_i) = current_loss(x_i) - ref_weight * reference_loss(x_i)
    Higher score indicates samples that are neither already memorized (low current_loss)
    nor irreducible noise (high reference_loss).
    """

    def __init__(
        self,
        reference_losses: Sequence[float] | None = None,
        *,
        ref_weight: float = 0.5,
        inbatch_temperature: float = 1.5,
    ) -> None:
        self.ref_losses: list[float] = [float(v) for v in reference_losses] if reference_losses is not None else []
        self.ref_weight = float(ref_weight)
        self.inbatch_temperature = float(inbatch_temperature)
        self.stats = LearnabilitySelectionStats()
        self._sel_score_sum: float = 0.0
        self._sel_count: int = 0
        self._skip_score_sum: float = 0.0
        self._skip_count: int = 0

    def _ref_for(self, sample_idx: int, fallback: float) -> float:
        if 0 <= sample_idx < len(self.ref_losses):
            return self.ref_losses[sample_idx]
        return fallback

    @torch.no_grad()
    def select_batch(
        self,
        runtime: Any,
        candidate_indices: Sequence[int],
        encoded_dataset: Sequence[tuple[list[int], list[int]]],
        *,
        select_k: int,
        sync_fn: Any = None,
    ) -> tuple[list[int], list[tuple[list[int], list[int]]], float]:
        """Forward-screen `candidate_indices` with no_grad and select top `select_k` learnability samples.

        Returns `(selected_indices, selected_sequences, prescreen_wall_seconds)`.
        """
        from time import perf_counter

        if select_k <= 0 or select_k > len(candidate_indices):
            raise ValueError(f"Invalid select_k={select_k} for {len(candidate_indices)} candidates")
        t0 = perf_counter()
        seqs = [encoded_dataset[idx] for idx in candidate_indices]
        losses, _ = teacher_forcing_per_sample_losses(runtime, seqs, softcap=None)
        if sync_fn is not None:
            sync_fn()
        loss_vals = [float(v) for v in losses.detach().cpu().tolist()]
        mean_l = sum(loss_vals) / float(max(len(loss_vals), 1))
        scores = [
            loss_vals[i] - self.ref_weight * self._ref_for(int(candidate_indices[i]), mean_l)
            for i in range(len(candidate_indices))
        ]
        order = sorted(range(len(candidate_indices)), key=lambda i: scores[i], reverse=True)
        chosen_pos = order[:select_k]
        skipped_pos = order[select_k:]
        dt = perf_counter() - t0

        self.stats.total_candidates_screened += len(candidate_indices)
        self.stats.total_samples_selected += len(chosen_pos)
        self.stats.total_samples_skipped += len(skipped_pos)
        self.stats.total_prescreen_wall_seconds += dt
        for pos in chosen_pos:
            self._sel_score_sum += scores[pos]
            self._sel_count += 1
        for pos in skipped_pos:
            self._skip_score_sum += scores[pos]
            self._skip_count += 1
        self.stats.mean_selected_score = self._sel_score_sum / float(max(self._sel_count, 1))
        self.stats.mean_skipped_score = self._skip_score_sum / float(max(self._skip_count, 1))

        selected_indices = [int(candidate_indices[pos]) for pos in chosen_pos]
        selected_seqs = [seqs[pos] for pos in chosen_pos]
        return selected_indices, selected_seqs, dt

    def inbatch_learnability_loss(
        self,
        runtime: Any,
        sample_indices: Sequence[int],
        encoded_dataset: Sequence[tuple[list[int], list[int]]],
        *,
        softcap: float | None = None,
    ) -> torch.Tensor:
        """Zero-extra-forward in-batch learnability reweighting inside the existing training forward."""
        seqs = [encoded_dataset[idx] for idx in sample_indices]
        per_sample, _ = teacher_forcing_per_sample_losses(runtime, seqs, softcap=softcap)
        with torch.no_grad():
            det = per_sample.detach().float()
            mean_l = float(det.mean().item())
            refs = torch.tensor(
                [self._ref_for(int(idx), mean_l) for idx in sample_indices],
                dtype=torch.float32,
                device=det.device,
            )
            scores = det - self.ref_weight * refs
            # Bounded softmax weights centered around 1.0 (zero extra forwards, bounded variance).
            scaled = (scores - scores.mean()) * self.inbatch_temperature
            weights = torch.softmax(scaled.clamp(-3.0, 3.0), dim=0) * float(len(sample_indices))
        return (per_sample * weights).mean()


class ZeroOverheadConflictTracker:
    """Captures consecutive live training gradients to compute conflict scores & axes at zero forward cost."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self._prev_grads: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._curr_grads: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    @torch.no_grad()
    def record_from_system(self, system: Any) -> None:
        snap: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in system.layers:
            ga = (
                layer.a.grad.detach().float().cpu().clone()
                if layer.a.grad is not None
                else torch.zeros_like(layer.a.data, device="cpu", dtype=torch.float32)
            )
            gb = (
                layer.b.grad.detach().float().cpu().clone()
                if layer.b.grad is not None
                else torch.zeros_like(layer.b.data, device="cpu", dtype=torch.float32)
            )
            snap.append((ga, gb))
        self._prev_grads = self._curr_grads
        self._curr_grads = snap

    def compute_conflict_scores_and_dirs(
        self,
        system: Any,
    ) -> tuple[list[tuple[int, int]], list[float], dict[tuple[int, int], torch.Tensor]]:
        """Return `(neuron_ids, scores, conflict_dirs)` from the last two live training gradients."""
        neuron_ids: list[tuple[int, int]] = []
        scores: list[float] = []
        conflict_dirs: dict[tuple[int, int], torch.Tensor] = {}

        have_pair = (
            self._prev_grads is not None
            and self._curr_grads is not None
            and len(self._prev_grads) == len(system.layers)
            and len(self._curr_grads) == len(system.layers)
            and all(
                self._prev_grads[l][0].shape == system.layers[l].a.shape
                and self._curr_grads[l][0].shape == system.layers[l].a.shape
                for l in range(len(system.layers))
            )
        )

        for l_idx, layer in enumerate(system.layers):
            for j in range(layer.rank):
                nid = (l_idx, j)
                neuron_ids.append(nid)
                if have_pair and self._prev_grads is not None and self._curr_grads is not None:
                    ga1, gb1 = self._prev_grads[l_idx]
                    ga2, gb2 = self._curr_grads[l_idx]
                    g1 = torch.cat([ga1[j], gb1[:, j]], dim=0)
                    g2 = torch.cat([ga2[j], gb2[:, j]], dim=0)
                    n1 = float(g1.norm(p=2).item())
                    n2 = float(g2.norm(p=2).item())
                    if n1 > 1e-12 and n2 > 1e-12:
                        cos_v = max(-1.0, min(1.0, float(torch.dot(g1, g2).item()) / (n1 * n2)))
                        conflict = 1.0 - cos_v
                    else:
                        conflict = 0.0
                    score = conflict * math.log1p(0.5 * (n1 + n2) * 100.0)
                    conflict_dirs[nid] = (ga1[j] - ga2[j]).clone()
                    scores.append(score)
                else:
                    # Fallback if fewer than 2 steps recorded since last resize: weight energy score.
                    energy = float(layer.a.data[j].norm().item() * (layer.b.data[:, j].norm().item() + 1e-4))
                    scores.append(energy)
        return neuron_ids, scores, conflict_dirs


class LowFreqBOGuard:
    """Item #29 low-frequency Matérn-5/2 GP-BO tuner + bit-exact 0.0-drift best-val rollback guard."""

    def __init__(
        self,
        *,
        seed: int = 0,
        rebound_redline: float = 0.04,
        patience_windows: int = 2,
        lr_mult_bounds: tuple[float, float] = (0.65, 1.55),
        clip_norm_bounds: tuple[float, float] = (0.5, 2.5),
        wd_scale_bounds: tuple[float, float] = (0.0, 2.0),
    ) -> None:
        self.bounds = HyperparamBounds(
            lr_mult_min=lr_mult_bounds[0],
            lr_mult_max=lr_mult_bounds[1],
            clip_norm_min=clip_norm_bounds[0],
            clip_norm_max=clip_norm_bounds[1],
            wd_scale_min=wd_scale_bounds[0],
            wd_scale_max=wd_scale_bounds[1],
        )
        self.bo = OnlineTrustRegionGPBO(
            GPBOConfig(
                bounds=self.bounds,
                seed=int(seed),
                acquisition="ei",
                tr_init=0.30,
                n_candidates=128,
            )
        )
        self.current_point = HyperparamPoint(lr_mult=1.0, clip_norm=1.0, wd_scale=1.0)
        self.rebound_redline = float(rebound_redline)
        self.patience_windows = int(patience_windows)
        self.best_val_nll: float = float("inf")
        self.best_step: int = 0
        self.best_snapshot: list[dict[str, Any]] | None = None
        self.best_source: str = "live"
        self.prev_val_nll: float | None = None
        self.worse_streak: int = 0
        self.rollback_events: int = 0
        self.max_rollback_drift: float = 0.0
        self.bo_overhead_ms_total: float = 0.0
        self.history: list[dict[str, Any]] = []

    def init_baseline(self, system: Any, val_nll: float, *, step: int = 0) -> None:
        self.best_val_nll = float(val_nll)
        self.best_step = int(step)
        self.best_snapshot = system.snapshot_state()
        self.best_source = "live"
        self.prev_val_nll = float(val_nll)

    def on_architecture_widened(self) -> None:
        """Invalidate pre-widening lower-rank snapshot while preserving GP-BO history & parity."""
        self.best_snapshot = None
        self.best_val_nll = float("inf")
        self.worse_streak = 0

    def observe_and_update(
        self,
        *,
        system: Any,
        optimizer: torch.optim.Optimizer,
        step: int,
        val_nll: float,
        window_wall_sec: float,
        max_grad_norm: float,
        source: str = "live",
    ) -> dict[str, Any]:
        """Run low-frequency GP-BO update and optional 0.0-drift rollback if val NLL rebounds."""
        prev = self.prev_val_nll if self.prev_val_nll is not None else float(val_nll)
        utility, stability_penalty, is_unstable = compute_window_utility(
            prev,
            float(val_nll),
            max(float(window_wall_sec), 1e-3),
            max_grad_norm=float(max_grad_norm),
            clip_norm=float(self.current_point.clip_norm),
        )
        self.bo.observe(self.current_point, utility, is_unstable=is_unstable)

        rolled_back = False
        rollback_drift = 0.0
        improved = float(val_nll) < self.best_val_nll - 1e-6
        if improved or self.best_snapshot is None:
            self.best_val_nll = float(val_nll)
            self.best_step = int(step)
            self.best_snapshot = system.snapshot_state()
            self.best_source = str(source)
            self.worse_streak = 0
        else:
            rebound = float(val_nll) - self.best_val_nll
            if rebound > self.rebound_redline:
                self.worse_streak += 1
            else:
                self.worse_streak = max(0, self.worse_streak - 1)
            if self.worse_streak >= self.patience_windows and self.best_snapshot is not None:
                rollback_drift = float(system.restore_state(self.best_snapshot, optimizer=optimizer))
                self.max_rollback_drift = max(self.max_rollback_drift, rollback_drift)
                self.rollback_events += 1
                self.worse_streak = 0
                rolled_back = True

        suggestion = self.bo.suggest()
        self.bo_overhead_ms_total += float(suggestion.bo_overhead_ms)
        next_pt = suggestion.point
        if rolled_back:
            # Damp LR cleanly after a rollback so training doesn't re-enter the same rebound.
            next_pt = HyperparamPoint(
                lr_mult=max(self.bounds.lr_mult_min, min(next_pt.lr_mult, 0.85)),
                clip_norm=min(next_pt.clip_norm, 1.0),
                wd_scale=next_pt.wd_scale,
            )
        self.current_point = next_pt
        self.prev_val_nll = self.best_val_nll if rolled_back else float(val_nll)

        rec = {
            "step": int(step),
            "val_nll": float(val_nll),
            "best_val_nll": float(self.best_val_nll),
            "utility": float(utility),
            "rolled_back": rolled_back,
            "rollback_drift": float(rollback_drift),
            "next_point": self.current_point.as_dict(),
            "bo_overhead_ms": float(suggestion.bo_overhead_ms),
        }
        self.history.append(rec)
        return rec

    def finalize_best(self, system: Any, current_val_nll: float, optimizer: torch.optim.Optimizer | None = None) -> tuple[bool, float]:
        """Restore exact 0.0-drift best snapshot if final weights regressed vs best_val_nll."""
        if self.best_snapshot is not None and float(current_val_nll) > self.best_val_nll + 1e-6:
            drift = float(system.restore_state(self.best_snapshot, optimizer=optimizer))
            self.max_rollback_drift = max(self.max_rollback_drift, drift)
            self.rollback_events += 1
            return True, drift
        return False, 0.0
