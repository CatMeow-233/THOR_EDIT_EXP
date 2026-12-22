"""Opt-in methods taken from 2026 papers. Nothing here runs unless it is passed to a trainer explicitly.

* :mod:`~research_rl.frontier.reward_transforms`: ``AnchorGate`` (auxiliary rewards count only for correct answers)
* :mod:`~research_rl.frontier.set_credit`: max@K and difference-reward credit, group-dependence detector
* :mod:`~research_rl.frontier.objective_audit`: which objective an advantage rule really ascends
* :mod:`~research_rl.frontier.compute_budget`: compute ledger, budget stop, control checklist
* :mod:`~research_rl.frontier.served_policy`: lag of the bf16 policy behind fp32 masters, one-time dither, export

They live in their own package, not next to the code they extend, because the provenance guards of the
sealed experiments (``rsi_rl_loop.guards.locked_77_sources``) pin the number of files in ``core``,
``optim``, ``rewards``, ``trainers`` and others. The measurement tools are in :mod:`research_rl.evaluation`.
Papers, evidence for and against, and limits: ``docs/research_rl/FRONTIER_2026.md``.
"""

from research_rl.frontier.compute_budget import (
    ComputeLedger,
    calibrated_budget,
    control_checklist,
    evaluations_at_budget,
    first_evaluation_at,
    track_compute,
)
from research_rl.frontier.objective_audit import (
    ObjectiveAudit,
    ShaperRule,
    TRLRule,
    audit_rule,
    audit_trainer,
    implied_level_weights,
)
from research_rl.frontier.reward_transforms import AnchorGate
from research_rl.frontier.served_policy import (
    ServedDitherCallback,
    ServedLagCallback,
    dither_record,
    export_served,
    verify_export,
)
from research_rl.frontier.set_credit import (
    GroupDependenceGuard,
    MaxAtKShaper,
    PairwiseReward,
    TeamCreditShaper,
    probe_group_dependence,
)

__all__ = [
    "AnchorGate",
    "ComputeLedger",
    "GroupDependenceGuard",
    "MaxAtKShaper",
    "ObjectiveAudit",
    "PairwiseReward",
    "ServedDitherCallback",
    "ServedLagCallback",
    "ShaperRule",
    "TRLRule",
    "TeamCreditShaper",
    "audit_rule",
    "audit_trainer",
    "calibrated_budget",
    "control_checklist",
    "dither_record",
    "evaluations_at_budget",
    "export_served",
    "first_evaluation_at",
    "implied_level_weights",
    "probe_group_dependence",
    "track_compute",
    "verify_export",
]
