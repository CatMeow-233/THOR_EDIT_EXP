"""Item #33: Neural Emergence Predictor E_psi + Function-Preserving Ticket Path Widening."""

from __future__ import annotations

from .benchmark import (
    ARM_NAMES,
    BenchmarkConfig,
    run_emergence_widening_benchmark,
)
from .datasets import (
    EmergenceDatasetBundle,
    EmergenceTask,
    build_emergence_dataset,
    verify_task_answer,
)
from .emergence_predictor import (
    FEATURE_DIM,
    FEATURE_NAMES,
    EmergencePredictorNet,
    MetaSplitCandidate,
    MetaTrajectorySnapshot,
    OnlinePredictorTrainer,
    grad_conflict_heuristic_scores,
    spearman_rank_correlation,
)
from .expandable_channels import (
    ExpandableTicketLayer,
    ExpandableTicketSystem,
    NeuronStatsBatch,
    SplitEventReport,
)
from .guards import (
    MODEL_LOCK,
    OFFICIAL_RESULTS_PATH,
    SEALED_30_RUNS,
    ProtocolError,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    count_hooks,
    file_lock,
    git_diff_tracked_files,
    publish_results_json,
    sha256,
    validate_output_path,
    verify_zero_overlap_splits,
)

__all__ = [
    "ARM_NAMES",
    "BenchmarkConfig",
    "EmergenceDatasetBundle",
    "EmergencePredictorNet",
    "EmergenceTask",
    "ExpandableTicketLayer",
    "ExpandableTicketSystem",
    "FEATURE_DIM",
    "FEATURE_NAMES",
    "MODEL_LOCK",
    "MetaSplitCandidate",
    "MetaTrajectorySnapshot",
    "NeuronStatsBatch",
    "OFFICIAL_RESULTS_PATH",
    "OnlinePredictorTrainer",
    "ProtocolError",
    "SEALED_30_RUNS",
    "SplitEventReport",
    "assert_integrity_unchanged",
    "assert_zero_hooks",
    "build_emergence_dataset",
    "capture_integrity_baseline",
    "count_hooks",
    "file_lock",
    "git_diff_tracked_files",
    "grad_conflict_heuristic_scores",
    "publish_results_json",
    "run_emergence_widening_benchmark",
    "sha256",
    "spearman_rank_correlation",
    "validate_output_path",
    "verify_task_answer",
    "verify_zero_overlap_splits",
]
