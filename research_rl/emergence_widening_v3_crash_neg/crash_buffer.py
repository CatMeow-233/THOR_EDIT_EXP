"""Real Crash Harvester (CrashNegativeBuffer) and SafePositiveBuffer for Item #38.

Objectively classifies real mixed-growth trajectory window transitions into three crash classes:
  1. `val_spike_crash`:        window delta_val_nll > +0.025 OR triggered best-val rollback
  2. `lm_forgetting_crash`:    window delta_lm_nll  > +0.025 (strictly measured on disjoint meta_lm!)
  3. `post_split_choke_crash`: immediately post-split window stalled/worsened (delta_val_nll >= -0.002)
                               while controller applied heavy braking (lr_damp < 0.72 or p_drop > 0.18
                               or split_protection_gate < 0.45)

Safe positive transitions (`SafePositiveBuffer`):
  - No crash triggered AND delta_val_nll < -0.012 AND no rollback AND delta_lm_nll <= +0.025.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

CRASH_VAL_SPIKE: str = "val_spike_crash"
CRASH_LM_FORGETTING: str = "lm_forgetting_crash"
CRASH_POST_SPLIT_CHOKE: str = "post_split_choke_crash"
CRASH_TYPES: tuple[str, ...] = (
    CRASH_VAL_SPIKE,
    CRASH_LM_FORGETTING,
    CRASH_POST_SPLIT_CHOKE,
)


@dataclass(frozen=True)
class CrashThresholds:
    """Objective thresholds for classifying real mixed-growth crashes and safe positive transitions."""

    val_spike_redline: float = 0.025
    lm_forgetting_redline: float = 0.025
    post_split_val_stall: float = -0.002
    post_split_lr_damp_choke: float = 0.72
    post_split_p_drop_choke: float = 0.18
    post_split_prot_gate_low: float = 0.45
    safe_val_improve_threshold: float = -0.012


@dataclass(frozen=True)
class CrashEventRecord:
    """One objectively detected real crash event harvested from a mixed-growth meta-trajectory."""

    state_features: torch.Tensor       # CPU float32 shape (L, 12)
    action_norm: torch.Tensor          # CPU float32 shape (L, 5) in [0, 1]
    crash_types: tuple[str, ...]
    severity_weight: float             # w_crash >= 1.0
    delta_val_nll: float
    delta_lm_nll: float
    delta_gap: float
    triggered_rollback: bool
    just_split: bool
    round_idx: int
    step: int
    seed: int
    label: str = ""


@dataclass(frozen=True)
class SafeTransitionRecord:
    """One verified safe positive transition harvested from a mixed-growth meta-trajectory."""

    state_features: torch.Tensor       # CPU float32 shape (L, 12)
    action_norm: torch.Tensor          # CPU float32 shape (L, 5) in [0, 1]
    realized_utility: float
    delta_val_nll: float
    delta_lm_nll: float
    delta_gap: float
    just_split: bool
    round_idx: int
    step: int
    seed: int
    label: str = ""


def compute_joint_utility(
    delta_val_nll: float,
    delta_gap: float,
    delta_lm_nll: float = 0.0,
) -> float:
    """Unified generalization + anti-forgetting utility (higher is better)."""
    return float(
        -(
            float(delta_val_nll)
            + 0.35 * max(0.0, float(delta_gap))
            + 0.50 * max(0.0, float(delta_lm_nll))
        )
    )


def classify_window_outcome(
    *,
    delta_val_nll: float,
    delta_gap: float,
    delta_lm_nll: float,
    triggered_rollback: bool,
    just_split: bool,
    mean_p_drop: float,
    mean_lr_damp: float,
    mean_split_prot_gate: float,
    thresholds: CrashThresholds | None = None,
) -> dict[str, Any]:
    """Objectively classify one mixed-growth window into crash types, severity weight, and safe-positive flag."""
    th = thresholds or CrashThresholds()
    dv = float(delta_val_nll)
    dg = float(delta_gap)
    dlm = float(delta_lm_nll)

    triggered: list[str] = []
    severity = 0.0

    # 1. Validation spike / rollback crash
    if dv > th.val_spike_redline or bool(triggered_rollback):
        triggered.append(CRASH_VAL_SPIKE)
        w_val = 1.0 + 12.0 * max(0.0, dv - th.val_spike_redline) + (1.0 if triggered_rollback else 0.0)
        severity += min(4.0, w_val)

    # 2. General language forgetting crash
    if dlm > th.lm_forgetting_redline:
        triggered.append(CRASH_LM_FORGETTING)
        w_lm = 1.0 + 12.0 * max(0.0, dlm - th.lm_forgetting_redline)
        severity += min(4.0, w_lm)

    # 3. Post-split choke crash (directly targets Item #34 arm5 failure mode!)
    choke_brake = (
        float(mean_lr_damp) < th.post_split_lr_damp_choke
        or float(mean_p_drop) > th.post_split_p_drop_choke
        or float(mean_split_prot_gate) < th.post_split_prot_gate_low
    )
    if bool(just_split) and dv >= th.post_split_val_stall and choke_brake:
        triggered.append(CRASH_POST_SPLIT_CHOKE)
        w_choke = (
            1.0
            + 4.0 * max(0.0, th.post_split_lr_damp_choke - float(mean_lr_damp))
            + 4.0 * max(0.0, float(mean_p_drop) - th.post_split_p_drop_choke)
            + 2.0 * max(0.0, th.post_split_prot_gate_low - float(mean_split_prot_gate))
            + 5.0 * max(0.0, dv - th.post_split_val_stall)
        )
        severity += min(4.0, w_choke)

    is_crash = len(triggered) > 0
    severity_weight = float(min(5.0, max(1.0, severity))) if is_crash else 0.0

    is_safe_positive = (
        (not is_crash)
        and (dv < th.safe_val_improve_threshold)
        and (not bool(triggered_rollback))
        and (dlm <= th.lm_forgetting_redline)
    )
    utility = compute_joint_utility(dv, dg, dlm)

    return {
        "is_crash": is_crash,
        "crash_types": tuple(triggered),
        "severity_weight": severity_weight,
        "is_safe_positive": is_safe_positive,
        "realized_utility": utility,
    }


def action_l2_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Layer-averaged L2 distance in normalized [0, 1]^5 action space: mean_l ||a_l - b_l||_2."""
    diff = a.float() - b.float()
    return torch.linalg.norm(diff, dim=-1).mean()


class CrashNegativeBuffer:
    """Accumulating buffer of objectively harvested real crash transitions across co-training rounds."""

    def __init__(self) -> None:
        self._records: list[CrashEventRecord] = []

    def add(self, record: CrashEventRecord) -> None:
        self._records.append(
            CrashEventRecord(
                state_features=record.state_features.detach().float().cpu().clone(),
                action_norm=record.action_norm.detach().float().cpu().clone(),
                crash_types=tuple(record.crash_types),
                severity_weight=float(max(1.0, record.severity_weight)),
                delta_val_nll=float(record.delta_val_nll),
                delta_lm_nll=float(record.delta_lm_nll),
                delta_gap=float(record.delta_gap),
                triggered_rollback=bool(record.triggered_rollback),
                just_split=bool(record.just_split),
                round_idx=int(record.round_idx),
                step=int(record.step),
                seed=int(record.seed),
                label=str(record.label),
            )
        )

    def extend(self, records: Sequence[CrashEventRecord]) -> None:
        for r in records:
            self.add(r)

    @property
    def records(self) -> tuple[CrashEventRecord, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def counts_by_type(self, *, round_idx: int | None = None) -> dict[str, int]:
        counts = {ctype: 0 for ctype in CRASH_TYPES}
        for r in self._records:
            if round_idx is not None and r.round_idx != round_idx:
                continue
            for ct in r.crash_types:
                if ct in counts:
                    counts[ct] += 1
        return counts

    def records_for_round(self, round_idx: int) -> list[CrashEventRecord]:
        return [r for r in self._records if r.round_idx == int(round_idx)]

    @torch.no_grad()
    def mean_distance_from_policy(self, policy_norm_fn: Callable[[torch.Tensor], torch.Tensor]) -> float:
        """Compute mean_i d(J_theta(s_i), a_crash_i) over all buffered crash records."""
        if not self._records:
            return 0.0
        dists: list[float] = []
        for r in self._records:
            pred = policy_norm_fn(r.state_features).detach().float().cpu()
            dists.append(float(action_l2_distance(pred, r.action_norm).item()))
        return float(sum(dists) / len(dists))

    def summary(self) -> dict[str, Any]:
        counts = self.counts_by_type()
        mean_w = (
            float(sum(r.severity_weight for r in self._records) / len(self._records))
            if self._records
            else 0.0
        )
        return {
            "crash_buffer_size": len(self._records),
            "counts_by_type": counts,
            "mean_severity_weight": mean_w,
        }


class SafePositiveBuffer:
    """Buffer of verified safe positive transitions (plus non-crash fallback if strict safe set is empty)."""

    def __init__(self) -> None:
        self._strict_records: list[SafeTransitionRecord] = []
        self._non_crash_records: list[SafeTransitionRecord] = []

    def add_strict(self, record: SafeTransitionRecord) -> None:
        rec = self._clone_rec(record)
        self._strict_records.append(rec)
        self._non_crash_records.append(rec)

    def add_non_crash(self, record: SafeTransitionRecord) -> None:
        self._non_crash_records.append(self._clone_rec(record))

    @staticmethod
    def _clone_rec(record: SafeTransitionRecord) -> SafeTransitionRecord:
        return SafeTransitionRecord(
            state_features=record.state_features.detach().float().cpu().clone(),
            action_norm=record.action_norm.detach().float().cpu().clone(),
            realized_utility=float(record.realized_utility),
            delta_val_nll=float(record.delta_val_nll),
            delta_lm_nll=float(record.delta_lm_nll),
            delta_gap=float(record.delta_gap),
            just_split=bool(record.just_split),
            round_idx=int(record.round_idx),
            step=int(record.step),
            seed=int(record.seed),
            label=str(record.label),
        )

    @property
    def strict_records(self) -> tuple[SafeTransitionRecord, ...]:
        return tuple(self._strict_records)

    @property
    def all_non_crash_records(self) -> tuple[SafeTransitionRecord, ...]:
        return tuple(self._non_crash_records)

    def training_records(self) -> tuple[SafeTransitionRecord, ...]:
        """Return strict safe positive records; fall back to top non-crash records only if strict set is empty."""
        if self._strict_records:
            return tuple(self._strict_records)
        if not self._non_crash_records:
            return ()
        ranked = sorted(self._non_crash_records, key=lambda r: r.realized_utility, reverse=True)
        keep = max(1, (len(ranked) + 1) // 2)
        return tuple(ranked[:keep])

    def __len__(self) -> int:
        return len(self._strict_records)

    def find_nearest_safe(
        self,
        state_features: torch.Tensor,
        *,
        just_split: bool,
        feat_mean: torch.Tensor | None = None,
        feat_std: torch.Tensor | None = None,
    ) -> SafeTransitionRecord | None:
        """Find the nearest safe transition in standardized state space (preferring matching split phase)."""
        pool = list(self.training_records())
        if not pool:
            return None
        same_phase = [r for r in pool if r.just_split == bool(just_split)]
        candidates = same_phase if same_phase else pool

        q = state_features.detach().float().cpu()
        if feat_mean is not None and feat_std is not None:
            fm = feat_mean.detach().float().cpu()
            fs = feat_std.detach().float().cpu().clamp(min=1e-3)
            q_norm = (q - fm) / fs
        else:
            q_norm = q

        best_rec: SafeTransitionRecord | None = None
        best_score = float("inf")
        for rec in candidates:
            s = rec.state_features
            if feat_mean is not None and feat_std is not None:
                s_norm = (s - fm) / fs
            else:
                s_norm = s
            dist = float(torch.linalg.norm(q_norm - s_norm).item())
            # Slight preference for higher realized utility when states are identical (e.g., counterfactual pairs)
            score = dist - 0.05 * rec.realized_utility
            if score < best_score:
                best_score = score
                best_rec = rec
        return best_rec

    def summary(self) -> dict[str, Any]:
        return {
            "strict_safe_buffer_size": len(self._strict_records),
            "non_crash_buffer_size": len(self._non_crash_records),
            "mean_strict_utility": (
                float(sum(r.realized_utility for r in self._strict_records) / len(self._strict_records))
                if self._strict_records
                else 0.0
            ),
        }


__all__ = [
    "CRASH_LM_FORGETTING",
    "CRASH_POST_SPLIT_CHOKE",
    "CRASH_TYPES",
    "CRASH_VAL_SPIKE",
    "CrashEventRecord",
    "CrashNegativeBuffer",
    "CrashThresholds",
    "SafePositiveBuffer",
    "SafeTransitionRecord",
    "action_l2_distance",
    "classify_window_outcome",
    "compute_joint_utility",
]
