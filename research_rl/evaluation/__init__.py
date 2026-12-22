"""Evaluation: exact match, pass@k, bootstrap CIs, token NLL, and capability-retention probes.

Comparing arms: ``crossed_paired_test`` (seeds x items), ``tost``, ``paired_passk_band``, ``gate_report``.
Checking the data and the protocol: ``audit_dataset`` (label leaks), ``SelectionLedger`` (reused dev sets).
The function ``retention_gate`` is imported from its module of the same name, which it would hide here.
"""

from __future__ import annotations

from research_rl.evaluation.capability_retention import (
    CapabilityRetention,
    KLResult,
    ProbeTask,
    RetentionReport,
    RetentionSuite,
    SuiteResult,
    exact_match_scorer,
    greedy_generate,
    logit_kl,
    prefix_match_scorer,
)
from research_rl.evaluation.inference import (
    CrossedResult,
    ItemOutcomes,
    PrimaryFamily,
    crossed_mean_ci,
    crossed_paired_test,
    holm_adjust,
    tost,
    tost_power,
    tost_required_runs,
)
from research_rl.evaluation.leakage import (
    LeakItem,
    audit_dataset,
    group_disjoint_split,
    residual_accuracy,
    skeleton_ids,
)
from research_rl.evaluation.metrics import (
    MeanCI,
    NLLResult,
    exact_match,
    exact_match_accuracy,
    mean_pass_at_k,
    mean_with_bootstrap_ci,
    normalize_answer,
    pass_at_k,
    sequence_nll,
)
from research_rl.evaluation.passk import PassKBand, PromptCounts, paired_passk_band
from research_rl.evaluation.retention_gate import (
    RetentionVerdict,
    gate_report,
    recipe_gate,
    required_units,
    screen_checkpoints,
)
from research_rl.evaluation.selection import SelectionLedger, make_splits

__all__ = [
    "CapabilityRetention",
    "CrossedResult",
    "ItemOutcomes",
    "KLResult",
    "LeakItem",
    "MeanCI",
    "NLLResult",
    "PassKBand",
    "PrimaryFamily",
    "ProbeTask",
    "PromptCounts",
    "RetentionReport",
    "RetentionSuite",
    "RetentionVerdict",
    "SelectionLedger",
    "SuiteResult",
    "audit_dataset",
    "crossed_mean_ci",
    "crossed_paired_test",
    "exact_match",
    "exact_match_accuracy",
    "exact_match_scorer",
    "gate_report",
    "greedy_generate",
    "group_disjoint_split",
    "holm_adjust",
    "logit_kl",
    "make_splits",
    "mean_pass_at_k",
    "mean_with_bootstrap_ci",
    "normalize_answer",
    "paired_passk_band",
    "pass_at_k",
    "prefix_match_scorer",
    "recipe_gate",
    "required_units",
    "residual_accuracy",
    "screen_checkpoints",
    "sequence_nll",
    "skeleton_ids",
    "tost",
    "tost_power",
    "tost_required_runs",
]
