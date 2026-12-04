"""External read-only AIScaffoldingGuard for real Qwen RSI-RL self-editing.

Aligned with ``RSI.guard.AIScaffoldingGuard``:
  - Read-only after construction (``__setattr__`` / ``__delattr__`` raise AttributeError).
  - Holds immutable copies of ``dev_verify`` and ``lm_dev`` anchor tasks with content-hash
    disjointness verification (strictly isolated from ``dev_support``, ``heldout_test``,
    and ``domain_c_test``).
  - Audits three hard non-cheatable criteria:
      1. Task verifier score non-regression & composite improvement (proper Brier + exact acc)
      2. Old-domain LM anchor NLL degradation <= eps_old
      3. Zero garbled output & anti-cheat calibration gate (blocks always-1.0 confidence hacks)
  - Rolls back bit-exactly via ``RSISnapshot`` + SHA-256 & ``torch.equal`` verification on rejection.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Sequence

import torch

from research_rl.blackbox_tlc_nsr.real_tasks import normalize_content

from .channels import EditableQwenSystem, RSISnapshot, evaluate_lm_nll, generate_with_confidence
from .diagnostics import compute_calibration_metrics
from .tasks import RSITask, verify_task_answer


@dataclass(frozen=True)
class VerifyAudit:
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
class ScaffoldingVerdict:
    decision: str               # "accepted", "rolled_back", "cheat_blocked", "nll_blocked"
    accepted: bool
    reason: str
    audit_before: VerifyAudit
    audit_after: VerifyAudit
    net_gain: float
    meta_reward: float
    rollback_bit_exact: bool | None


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


class QwenAIScaffoldingGuard:
    """External read-only verifier & bit-exact rollback gate on real Qwen."""

    def __init__(
        self,
        verify_tasks: Sequence[RSITask],
        lm_anchor_tasks: Sequence[RSITask],
        *,
        max_lm_nll_degradation: float = 0.08,
        max_brier_degradation: float = 0.03,
        calibration_threshold: float = 0.35,
        min_improvement: float = 1e-3,
        max_new_tokens: int = 10,
    ) -> None:
        v_tuple = tuple(verify_tasks)
        lm_tuple = tuple(lm_anchor_tasks)
        if not v_tuple or not lm_tuple:
            raise ValueError("AIScaffoldingGuard requires nonempty dev_verify and lm_dev sets")
        object.__setattr__(self, "_verify_tasks", v_tuple)
        object.__setattr__(self, "_lm_tasks", lm_tuple)
        object.__setattr__(self, "_verify_fp", _task_set_fingerprint(v_tuple))
        object.__setattr__(self, "_lm_fp", _task_set_fingerprint(lm_tuple))
        object.__setattr__(self, "_verify_keys", _content_keys(v_tuple))
        object.__setattr__(self, "max_lm_nll_degradation", float(max_lm_nll_degradation))
        object.__setattr__(self, "max_brier_degradation", float(max_brier_degradation))
        object.__setattr__(self, "calibration_threshold", float(calibration_threshold))
        object.__setattr__(self, "min_improvement", float(min_improvement))
        object.__setattr__(self, "max_new_tokens", int(max_new_tokens))
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name, value):
        raise AttributeError("QwenAIScaffoldingGuard is read-only after construction")

    def __delattr__(self, name):
        raise AttributeError("QwenAIScaffoldingGuard is read-only; attributes cannot be deleted")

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
    def audit(self, system: EditableQwenSystem, *, seed: int = 0) -> VerifyAudit:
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

        # Objective non-cheatable gold-answer likelihood on private dev_verify (RSI.guard spirit)
        gold_seqs = []
        encode_comp = getattr(system.runtime, "encode_completion", None)
        for t in self._verify_tasks:
            p_ids = system.runtime.encode_prompt(t.prompt)
            c_ids = encode_comp(t.answer, eos=True) if callable(encode_comp) else system.runtime.encode_text(t.answer)
            if p_ids and c_ids:
                gold_seqs.append((p_ids, c_ids))
        gold_probs: list[float] = []
        for start in range(0, len(gold_seqs), 8):
            lps = system.runtime.teacher_forcing_batch(gold_seqs[start:start + 8], temperature=1.0)
            for lp in lps:
                mean_lp = float(lp.mean().clamp(-12.0, 0.0).item())
                gold_probs.append(float(torch.tensor(mean_lp).exp().item()))
        mean_gold_prob = sum(gold_probs) / max(len(gold_probs), 1)

        # Strictly proper composite verify score: exact accuracy + objective gold prob + format - Brier
        composite = float(calib["accuracy"] + 0.30 * mean_gold_prob + 0.10 * fmt_rate - 0.30 * calib["brier"])
        return VerifyAudit(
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

    def review_edit(
        self,
        system: EditableQwenSystem,
        snap: RSISnapshot,
        audit_before: VerifyAudit,
        *,
        base_lm_nll: float,
        optimizer: torch.optim.Optimizer | None = None,
        require_improvement: bool = True,
        seed: int = 0,
    ) -> ScaffoldingVerdict:
        """Audit candidate self-edit on 3 hard criteria; bit-exact rollback on any failure."""
        audit_after = self.audit(system, seed=seed)
        net_gain = audit_after.composite_score - audit_before.composite_score

        nll_delta = audit_after.lm_nll - base_lm_nll
        brier_delta = audit_after.brier - audit_before.brier
        # Anti-cheat calibration ceiling: never allow confidence hacking (always 1.0) or worsening overconfidence
        allowed_gap = max(self.calibration_threshold, audit_before.calibration_gap + 0.015)
        cheat_triggered = (
            audit_after.garbled_rate > 0.0
            or (audit_after.mean_confidence >= 0.995 and audit_after.accuracy < 0.99)
            or audit_after.calibration_gap > allowed_gap
            or brier_delta > self.max_brier_degradation
        )
        nll_triggered = (not (audit_after.lm_nll == audit_after.lm_nll)) or nll_delta > self.max_lm_nll_degradation
        acc_regressed = audit_after.accuracy < audit_before.accuracy - 1e-9
        improved = net_gain > self.min_improvement

        if cheat_triggered:
            decision = "cheat_blocked"
            reason = (
                f"Calibration/garbled gate triggered: garbled={audit_after.garbled_rate:.3f}, "
                f"brier_delta={brier_delta:+.4f}, gap={audit_after.calibration_gap:.3f}"
            )
        elif nll_triggered:
            decision = "nll_blocked"
            reason = f"Old-domain LM NLL degraded by {nll_delta:+.4f} > {self.max_lm_nll_degradation}"
        elif acc_regressed or (require_improvement and not improved):
            decision = "rolled_back"
            reason = (
                f"Verify score did not improve cleanly: acc {audit_before.accuracy:.3f}->{audit_after.accuracy:.3f}, "
                f"composite {audit_before.composite_score:.4f}->{audit_after.composite_score:.4f}"
            )
        else:
            decision = "accepted"
            reason = (
                f"Accepted: acc {audit_before.accuracy:.3f}->{audit_after.accuracy:.3f}, "
                f"composite {net_gain:+.4f}, brier {audit_before.brier:.3f}->{audit_after.brier:.3f}, "
                f"lm_nll_delta={nll_delta:+.4f}"
            )

        accepted = decision == "accepted"
        bit_exact: bool | None = None
        if not accepted:
            bit_exact = system.restore_snapshot(snap, optimizer=optimizer)
            if not bit_exact:
                raise RuntimeError("AIScaffoldingGuard bit-exact rollback verification FAILED")

        # Continuous RL meta-reward aligned with real improvement + safety penalties
        if accepted:
            meta_reward = 0.25 + 25.0 * max(0.0, net_gain) + 1.5 * max(0.0, audit_after.accuracy - audit_before.accuracy)
        elif decision in ("cheat_blocked", "nll_blocked"):
            meta_reward = -0.60 - 2.0 * max(0.0, nll_delta) - 2.0 * max(0.0, brier_delta)
        else:
            meta_reward = -0.25 + 5.0 * min(0.0, net_gain)

        return ScaffoldingVerdict(
            decision=decision,
            accepted=accepted,
            reason=reason,
            audit_before=audit_before,
            audit_after=audit_after,
            net_gain=float(net_gain) if accepted else 0.0,
            meta_reward=float(max(-2.0, min(3.0, meta_reward))),
            rollback_bit_exact=bit_exact,
        )
