"""Item #42: C1 Advisor-Requested Prior Baselines (BiC / WA / TIES / DARE / Task Arithmetic) vs TLC-Assemble & TLC-Fold."""

from .baselines_prior import (
    BiCCalibrator,
    dare_drop_and_rescale,
    dare_merge,
    task_arithmetic_merge,
    ties_merge,
    weight_align_readout,
)
from .datasets_400 import (
    DOMAIN_A_LABELS,
    DOMAIN_B_LABELS,
    Example,
    LABEL_TO_INDEX,
    LMPassage,
    UNIFIED_LABELS,
    audit_zero_overlap,
    build_dataset_400,
)
from .stats_ci import (
    bootstrap_ci,
    mcnemar_test,
    paired_comparison_summary,
    paired_diff_bootstrap_ci,
    summarize_binary_metric,
    wilson_ci,
)
from .tlc_methods import (
    CRESTPrototypeRouter,
    DualChannelLoRALinear,
    LayerwiseMergeRecipeSpace,
    PartitionSummaryStats,
    SPARCZeroReplayCalibrator,
    fit_spherical_prototypes,
    nsr_readout_finetune_single_dense,
    run_tlc_fold_sep_cmaes,
)

__all__ = [
    "BiCCalibrator",
    "CRESTPrototypeRouter",
    "DOMAIN_A_LABELS",
    "DOMAIN_B_LABELS",
    "DualChannelLoRALinear",
    "Example",
    "LABEL_TO_INDEX",
    "LMPassage",
    "LayerwiseMergeRecipeSpace",
    "PartitionSummaryStats",
    "SPARCZeroReplayCalibrator",
    "UNIFIED_LABELS",
    "audit_zero_overlap",
    "bootstrap_ci",
    "build_dataset_400",
    "dare_drop_and_rescale",
    "dare_merge",
    "fit_spherical_prototypes",
    "mcnemar_test",
    "nsr_readout_finetune_single_dense",
    "paired_comparison_summary",
    "paired_diff_bootstrap_ci",
    "run_tlc_fold_sep_cmaes",
    "summarize_binary_metric",
    "task_arithmetic_merge",
    "ties_merge",
    "weight_align_readout",
    "wilson_ci",
]
