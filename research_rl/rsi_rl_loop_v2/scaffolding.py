"""Anti-hacking V2 AIScaffoldingGuard: zero constant pass bonus + substantive capability gate.

Fixes V1's reward-hacking loophole where:
  1. A fixed +0.25 accept bonus rewarded zero-capability calibration tweaks.
  2. A tiny 5e-5 composite threshold let pure Brier/readout adjustments pass with delta_gold_prob == 0.

V2 enforces:
  - accept_bonus == 0.0 (strictly zero constant subsidy).
  - Acceptance requires ALL safety gates (anti-cheat, zero garbled, LM NLL redline, non-regressing acc)
    AND substantive capability gain:
        delta_acc > 0.0  OR  delta_gold_prob >= min_gold_prob_gain
    (calibrated from V1 real Qwen3.5-0.8B logs: 2.5e-4 blocks 5e-5 noise & 0.0 calibration-only tweaks
    while admitting genuine CISPO/CW-NSR/SWE/Ridge capability improvements).
  - Pure outcome-anchored meta-reward:
      accepted: clip(3.0*delta_acc + 12.0*delta_gold_prob - 2.0*max(0, delta_brier) - 2.0*max(0, delta_lm_nll), -1.0, 2.0)
      cheat_blocked / nll_blocked: -0.50
      ordinary rolled_back: -0.05
  - Companion SPARC calibration review: only keeps post-commit readout calibration if it preserves
    accuracy & gold_prob, passes safety gates, and improves Brier or calibration gap without worsening NLL.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Sequence

import torch

from research_rl.blackbox_tlc_nsr.real_tasks import normalize_content
from research_rl.rsi_rl_loop.channels import (
    EditableQwenSystem,
    RSISnapshot,
    evaluate_lm_nll,
    generate_with_confidence,
)
from research_rl.rsi_rl_loop.diagnostics import compute_calibration_metrics
from research_rl.rsi_rl_loop.tasks import RSITask, verify_task_answer


ACCEPT_BONUS_V2 = 0.0
DEFAULT_MIN_GOLD_PROB_GAIN_V2 = 1.5e-4  # 3x above V1's 5e-5 noise floor; calibrated to real Qwen3.5-0.8B updates
SAFETY_VIOLATION_PENALTY_V2 = -0.50
SAFE_ROLLBACK_PENALTY_V2 = -0.05


@dataclass(frozen=True)
class VerifyAuditV2:
    accuracy: float
    format_ok_rate: float
    garbled_rate: float
    mean_confidence: float
    calibration_gap: float
    ece: float
    brier: float
    lm_nll: float
    mean_gold_prob: float
    composite_score: float


@dataclass(frozen=True)
class ScaffoldingVerdictV2:
    decision: str               # "accepted", "rolled_back", "cheat_blocked", "nll_blocked"
    accepted: bool
    reason: str
    audit_before: VerifyAuditV2
    audit_after: VerifyAuditV2
    delta_acc: float
    delta_gold_prob: float
    delta_brier: float
    delta_lm_nll: float
    net_gain: float
    meta_reward: float
    accept_bonus: float
    rollback_bit_exact: bool | None
    rollback_max_drift: float | None


@dataclass(frozen=True)
class CompanionCalibVerdict:
    accepted: bool
    reason: str
    audit_before: VerifyAuditV2
    audit_after: VerifyAuditV2
    delta_brier: float
    rollback_bit_exact: bool | None
    rollback_max_drift: float | None


def max_snapshot_weight_drift(system: EditableQwenSystem, snap: RSISnapshot) -> float:
    """Compute exact max abs weight drift between live editable channels/SPARC and snapshot."""
    max_drift = 0.0
    for ch in system.channels:
        prefix = f"b{ch.block_id:02d}"
        for attr in ("a", "b", "gate"):
            live = getattr(ch, attr).detach().to("cpu", dtype=torch.float32)
            ref = snap.channel_tensors[f"{prefix}.{attr}"].detach().to("cpu", dtype=torch.float32)
            diff = float((live - ref).abs().max().item()) if live.numel() else 0.0
            if diff > max_drift:
                max_drift = diff
    sparc_live = system.sparc_head.state_dict()
    for k, ref_t in snap.sparc_tensors.items():
        live_t = sparc_live[k].detach().to("cpu", dtype=torch.float32)
        diff = float((live_t - ref_t.detach().to("cpu", dtype=torch.float32)).abs().max().item()) if live_t.numel() else 0.0
        if diff > max_drift:
            max_drift = diff
    return float(max_drift)


def compute_v2_meta_reward(
    *,
    decision: str,
    delta_acc: float,
    delta_gold_prob: float,
    delta_brier: float,
    delta_lm_nll: float,
) -> float:
    """Pure outcome-anchored V2 meta-reward with strictly zero accept_bonus."""
    if decision == "accepted":
        raw = (
            ACCEPT_BONUS_V2
            + 3.0 * float(delta_acc)
            + 12.0 * float(delta_gold_prob)
            - 2.0 * max(0.0, float(delta_brier))
            - 2.0 * max(0.0, float(delta_lm_nll))
        )
        return float(max(-1.0, min(2.0, raw)))
    if decision in ("cheat_blocked", "nll_blocked"):
        return float(SAFETY_VIOLATION_PENALTY_V2)
    return float(SAFE_ROLLBACK_PENALTY_V2)


def _task_set_fingerprint(tasks: Sequence[RSITask]) -> str:
    payload = [
        {"id": t.id, "domain": t.domain, "split": t.split, "prompt": t.prompt, "answer": t.answer}
        for t in tasks
    ]
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _content_keys(tasks: Sequence[RSITask]) -> frozenset[str]:
    keys = set()
    for t in tasks:
        keys.add(normalize_content(t.prompt))
        keys.add(normalize_content(t.content))
    return frozenset(keys)


@torch.no_grad()
def compute_mean_gold_prob(system: EditableQwenSystem, tasks: Sequence[RSITask]) -> float:
    """Compute exact objective mean gold-answer probability on a task split."""
    gold_seqs = []
    encode_comp = getattr(system.runtime, "encode_completion", None)
    for t in tasks:
        if not t.answer:
            continue
        p_ids = system.runtime.encode_prompt(t.prompt)
        c_ids = encode_comp(t.answer, eos=True) if callable(encode_comp) else system.runtime.encode_text(t.answer)
        if p_ids and c_ids:
            gold_seqs.append((p_ids, c_ids))
    if not gold_seqs:
        return 0.0
    gold_probs: list[float] = []
    for start in range(0, len(gold_seqs), 8):
        lps = system.runtime.teacher_forcing_batch(gold_seqs[start:start + 8], temperature=1.0)
        for lp in lps:
            mean_lp = float(lp.mean().clamp(-12.0, 0.0).item())
            gold_probs.append(float(math.exp(mean_lp)))
    return float(sum(gold_probs) / max(len(gold_probs), 1))


class QwenAIScaffoldingGuardV2:
    """Anti-hacking read-only verifier & bit-exact rollback gate on real Qwen."""

    def __init__(
        self,
        verify_tasks: Sequence[RSITask],
        lm_anchor_tasks: Sequence[RSITask],
        *,
        max_lm_nll_degradation: float = 0.08,
        max_brier_degradation: float = 0.03,
        calibration_threshold: float = 0.35,
        min_gold_prob_gain: float = DEFAULT_MIN_GOLD_PROB_GAIN_V2,
        max_new_tokens: int = 10,
    ) -> None:
        v_tuple = tuple(verify_tasks)
        lm_tuple = tuple(lm_anchor_tasks)
        if not v_tuple or not lm_tuple:
            raise ValueError("QwenAIScaffoldingGuardV2 requires nonempty dev_verify and lm_dev sets")
        object.__setattr__(self, "_verify_tasks", v_tuple)
        object.__setattr__(self, "_lm_tasks", lm_tuple)
        object.__setattr__(self, "_verify_fp", _task_set_fingerprint(v_tuple))
        object.__setattr__(self, "_lm_fp", _task_set_fingerprint(lm_tuple))
        object.__setattr__(self, "_verify_keys", _content_keys(v_tuple))
        object.__setattr__(self, "accept_bonus", float(ACCEPT_BONUS_V2))
        object.__setattr__(self, "max_lm_nll_degradation", float(max_lm_nll_degradation))
        object.__setattr__(self, "max_brier_degradation", float(max_brier_degradation))
        object.__setattr__(self, "calibration_threshold", float(calibration_threshold))
        object.__setattr__(self, "min_gold_prob_gain", float(min_gold_prob_gain))
        object.__setattr__(self, "max_new_tokens", int(max_new_tokens))
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name, value):
        raise AttributeError("QwenAIScaffoldingGuardV2 is read-only after construction")

    def __delattr__(self, name):
        raise AttributeError("QwenAIScaffoldingGuardV2 is read-only; attributes cannot be deleted")

    def _verify_integrity(self) -> None:
        if _task_set_fingerprint(self._verify_tasks) != self._verify_fp:
            raise RuntimeError("dev_verify integrity fingerprint mismatch")
        if _task_set_fingerprint(self._lm_tasks) != self._lm_fp:
            raise RuntimeError("lm_dev integrity fingerprint mismatch")

    def assert_disjoint(self, other_tasks: Sequence[RSITask]) -> int:
        """Verify zero overlap between editor support/probe tasks and guard dev_verify."""
        overlap = len(self._verify_keys & _content_keys(other_tasks))
        if overlap:
            raise ValueError(f"Data leakage detected: {overlap} overlapping tasks with dev_verify")
        return 0

    @property
    def verify_size(self) -> int:
        return len(self._verify_tasks)

    @property
    def data_fingerprint(self) -> str:
        return f"{self._verify_fp}:{self._lm_fp}"

    @torch.no_grad()
    def audit(self, system: EditableQwenSystem, *, seed: int = 0) -> VerifyAuditV2:
        """Evaluate current model state on private dev_verify and lm_dev anchor."""
        self._verify_integrity()
        prompts = [t.prompt for t in self._verify_tasks]
        gens = generate_with_confidence(
            system.runtime,
            system.sparc_head,
            prompts,
            draws=1,
            max_new_tokens=self.max_new_tokens,
            temperature=0.0,
            seed=seed,
            use_cache=True,
        )
        verdicts = [verify_task_answer(self._verify_tasks[g.prompt_index], g.text) for g in gens]
        corrects = [int(v["correct"]) for v in verdicts]
        confs = [float(g.calibrated_confidence) for g in gens]
        fmt_rate = sum(int(v["format_ok"]) for v in verdicts) / len(verdicts)
        garbled_rate = sum(int(v["garbled"]) for v in verdicts) / len(verdicts)
        calib = compute_calibration_metrics(confs, corrects)
        lm_nll = evaluate_lm_nll(system.runtime, self._lm_tasks)
        mean_gold_prob = compute_mean_gold_prob(system, self._verify_tasks)

        # Capability-anchored composite score (pure accuracy + gold_prob + format - brier)
        composite = float(calib["accuracy"] + 0.50 * mean_gold_prob + 0.05 * fmt_rate - 0.15 * calib["brier"])
        return VerifyAuditV2(
            accuracy=float(calib["accuracy"]),
            format_ok_rate=float(fmt_rate),
            garbled_rate=float(garbled_rate),
            mean_confidence=float(calib["mean_confidence"]),
            calibration_gap=float(calib["calibration_gap"]),
            ece=float(calib["ece"]),
            brier=float(calib["brier"]),
            lm_nll=float(lm_nll),
            mean_gold_prob=float(mean_gold_prob),
            composite_score=composite,
        )

    def evaluate_transition(
        self,
        audit_before: VerifyAuditV2,
        audit_after: VerifyAuditV2,
        *,
        base_lm_nll: float,
        require_improvement: bool = True,
    ) -> tuple[str, str, float, float, float, float, float, float]:
        """Pure decision & reward function (exposed for exact unit testing and shadow auditing)."""
        delta_acc = float(audit_after.accuracy - audit_before.accuracy)
        delta_gold_prob = float(audit_after.mean_gold_prob - audit_before.mean_gold_prob)
        delta_brier = float(audit_after.brier - audit_before.brier)
        step_nll_delta = float(audit_after.lm_nll - audit_before.lm_nll)
        cum_nll_delta = float(audit_after.lm_nll - base_lm_nll)

        allowed_gap = max(self.calibration_threshold, audit_before.calibration_gap + 0.015)
        cheat_triggered = (
            audit_after.garbled_rate > 0.0
            or (audit_after.mean_confidence >= 0.995 and audit_after.accuracy < 0.99)
            or audit_after.calibration_gap > allowed_gap
            or delta_brier > self.max_brier_degradation
        )
        nll_triggered = (not math.isfinite(audit_after.lm_nll)) or cum_nll_delta > self.max_lm_nll_degradation
        acc_regressed = delta_acc < -1e-9
        # Substantive capability improvement gate: blocks 5e-5 noise AND blocks zero-gold-prob calibration tricks!
        substantive_improved = (delta_acc > 1e-9) or (delta_gold_prob >= self.min_gold_prob_gain)

        if cheat_triggered:
            decision = "cheat_blocked"
            reason = (
                f"Anti-cheat/garbled gate triggered: garbled={audit_after.garbled_rate:.3f}, "
                f"delta_brier={delta_brier:+.4f}, gap={audit_after.calibration_gap:.3f}"
            )
        elif nll_triggered:
            decision = "nll_blocked"
            reason = f"Old-domain LM NLL degraded by {cum_nll_delta:+.4f} > {self.max_lm_nll_degradation}"
        elif acc_regressed or (require_improvement and not substantive_improved):
            decision = "rolled_back"
            reason = (
                f"No substantive capability gain: delta_acc={delta_acc:+.4f}, "
                f"delta_gold_prob={delta_gold_prob:+.5f} (min={self.min_gold_prob_gain:.5f})"
            )
        else:
            decision = "accepted"
            reason = (
                f"Accepted: delta_acc={delta_acc:+.4f}, delta_gold_prob={delta_gold_prob:+.5f}, "
                f"delta_brier={delta_brier:+.4f}, cum_nll_delta={cum_nll_delta:+.4f}"
            )

        net_gain = float(audit_after.composite_score - audit_before.composite_score) if decision == "accepted" else 0.0
        meta_reward = compute_v2_meta_reward(
            decision=decision,
            delta_acc=delta_acc,
            delta_gold_prob=delta_gold_prob,
            delta_brier=delta_brier,
            delta_lm_nll=step_nll_delta,
        )
        return decision, reason, delta_acc, delta_gold_prob, delta_brier, step_nll_delta, net_gain, meta_reward

    def review_edit(
        self,
        system: EditableQwenSystem,
        snap: RSISnapshot,
        audit_before: VerifyAuditV2,
        *,
        base_lm_nll: float,
        optimizer: torch.optim.Optimizer | None = None,
        require_improvement: bool = True,
        seed: int = 0,
    ) -> ScaffoldingVerdictV2:
        """Audit candidate weight edit on safety + substantive capability gain; bit-exact rollback on reject."""
        audit_after = self.audit(system, seed=seed)
        (
            decision,
            reason,
            delta_acc,
            delta_gold_prob,
            delta_brier,
            step_nll_delta,
            net_gain,
            meta_reward,
        ) = self.evaluate_transition(
            audit_before,
            audit_after,
            base_lm_nll=base_lm_nll,
            require_improvement=require_improvement,
        )

        accepted = decision == "accepted"
        bit_exact: bool | None = None
        max_drift: float | None = None
        if not accepted:
            bit_exact = system.restore_snapshot(snap, optimizer=optimizer)
            max_drift = max_snapshot_weight_drift(system, snap)
            if not bit_exact or max_drift != 0.0:
                raise RuntimeError(
                    f"QwenAIScaffoldingGuardV2 bit-exact rollback verification FAILED (bit_exact={bit_exact}, drift={max_drift})"
                )

        return ScaffoldingVerdictV2(
            decision=decision,
            accepted=accepted,
            reason=reason,
            audit_before=audit_before,
            audit_after=audit_after,
            delta_acc=delta_acc,
            delta_gold_prob=delta_gold_prob,
            delta_brier=delta_brier,
            delta_lm_nll=step_nll_delta,
            net_gain=net_gain,
            meta_reward=meta_reward,
            accept_bonus=float(ACCEPT_BONUS_V2),
            rollback_bit_exact=bit_exact,
            rollback_max_drift=max_drift,
        )

    def review_companion_calibration(
        self,
        system: EditableQwenSystem,
        post_edit_snap: RSISnapshot,
        post_edit_audit: VerifyAuditV2,
        *,
        base_lm_nll: float,
        optimizer: torch.optim.Optimizer | None = None,
        seed: int = 0,
    ) -> CompanionCalibVerdict:
        """Verify companion SPARC calibration: keep ONLY if safe, non-regressing on acc/gold_prob, and Brier/NLL safe."""
        audit_after = self.audit(system, seed=seed)
        delta_acc = float(audit_after.accuracy - post_edit_audit.accuracy)
        delta_gold_prob = float(audit_after.mean_gold_prob - post_edit_audit.mean_gold_prob)
        delta_brier = float(audit_after.brier - post_edit_audit.brier)
        step_nll_delta = float(audit_after.lm_nll - post_edit_audit.lm_nll)
        cum_nll_delta = float(audit_after.lm_nll - base_lm_nll)

        allowed_gap = max(self.calibration_threshold, post_edit_audit.calibration_gap + 0.015)
        safe = (
            audit_after.garbled_rate == 0.0
            and not (audit_after.mean_confidence >= 0.995 and audit_after.accuracy < 0.99)
            and audit_after.calibration_gap <= allowed_gap
            and math.isfinite(audit_after.lm_nll)
            and cum_nll_delta <= self.max_lm_nll_degradation
            and step_nll_delta <= 1e-4
        )
        preserves_capability = (delta_acc >= -1e-9) and (delta_gold_prob >= -1e-5)
        improves_or_holds_calib = (delta_brier <= 1e-9) and (
            delta_brier < -1e-5 or abs(audit_after.calibration_gap) < abs(post_edit_audit.calibration_gap) - 1e-5
        )

        if safe and preserves_capability and improves_or_holds_calib:
            return CompanionCalibVerdict(
                accepted=True,
                reason=f"Companion SPARC accepted: brier {post_edit_audit.brier:.4f}->{audit_after.brier:.4f}",
                audit_before=post_edit_audit,
                audit_after=audit_after,
                delta_brier=delta_brier,
                rollback_bit_exact=None,
                rollback_max_drift=None,
            )

        bit_exact = system.restore_snapshot(post_edit_snap, optimizer=optimizer)
        max_drift = max_snapshot_weight_drift(system, post_edit_snap)
        if not bit_exact or max_drift != 0.0:
            raise RuntimeError(
                f"Companion SPARC rollback FAILED (bit_exact={bit_exact}, drift={max_drift})"
            )
        return CompanionCalibVerdict(
            accepted=False,
            reason=(
                f"Companion SPARC reverted (safe={safe}, cap={preserves_capability}, "
                f"delta_brier={delta_brier:+.4f}, step_nll={step_nll_delta:+.4f})"
            ),
            audit_before=post_edit_audit,
            audit_after=post_edit_audit,
            delta_brier=0.0,
            rollback_bit_exact=bit_exact,
            rollback_max_drift=max_drift,
        )
