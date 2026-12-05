"""Item #46: Data-Free Neural Residual Reconciler (Self-Generated Activation Distillation) + TLC-Fold Fairness Ablation."""

from .benchmark import (
    METHOD_ORDER,
    ReconcilerBenchmarkConfig,
    aggregate_across_seeds,
    evaluate_lm_nll_with_hidden_transform,
    evaluate_twin_merging,
    run_benchmark,
    run_single_seed,
)
from .datafree_synth import (
    DataFreeCorpus,
    audit_synthetic_zero_overlap,
    build_datafree_corpus,
    sample_raw_continuations,
)
from .methods import (
    DataFreeResidualMLPReconciler,
    FoldableLinearReconciler,
    TwinCompressedFactor,
    TwinDynamicRouter,
    TwinExclusiveLoRALinear,
    TwinMergingArtifact,
    build_twin_merging_system,
    compress_exclusive_svd,
    fit_datafree_linear_foldable,
    fit_datafree_residual_mlp,
    fit_linear_probe_64cal,
)

__all__ = [
    "DataFreeCorpus",
    "DataFreeResidualMLPReconciler",
    "FoldableLinearReconciler",
    "METHOD_ORDER",
    "ReconcilerBenchmarkConfig",
    "TwinCompressedFactor",
    "TwinDynamicRouter",
    "TwinExclusiveLoRALinear",
    "TwinMergingArtifact",
    "aggregate_across_seeds",
    "audit_synthetic_zero_overlap",
    "build_datafree_corpus",
    "build_twin_merging_system",
    "compress_exclusive_svd",
    "evaluate_lm_nll_with_hidden_transform",
    "evaluate_twin_merging",
    "fit_datafree_linear_foldable",
    "fit_datafree_residual_mlp",
    "fit_linear_probe_64cal",
    "run_benchmark",
    "run_single_seed",
    "sample_raw_continuations",
]
