"""Item #31: Four-Stage Apex Pipeline (Data Mix -> Single-Model Trajectory Warmup -> Standard RL -> Guarded Micro-SFT)."""

from .benchmark import (
    ARM_NAMES,
    COMPARED_BASELINES,
    METRIC_HIGHER_IS_BETTER,
    build_litmus_verdicts,
    run_formal_benchmark,
    run_six_arm_benchmark_with_runtime,
)
from .data_mix import (
    ApexTask,
    MixedDatasetBuilder,
    MixedDatasetBundle,
    MixedStreamItem,
    encode_lm_anchor_pair,
    verify_apex_answer,
)
from .guards import (
    MODEL_LOCK,
    OFFICIAL_OUTPUT,
    SEALED_23_RUNS,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    file_lock,
    verify_sealed_23_runs,
    verify_zero_overlap_splits,
)
from .micro_sft_apex import (
    MicroSFTApexPolisher,
    MicroSFTConfig,
    restore_parameters,
    snapshot_parameters,
)
from .pipeline import (
    BudgetAllocation,
    ForwardCallCounter,
    PipelineConfig,
    StagedApexPipeline,
    allocate_stage_budgets,
    compute_stage_delta,
    evaluate_lm_nll,
    evaluate_three_axis,
)
from .standard_rl import (
    HighScoreTrajectory,
    StandardRLBackbone,
    compute_group_advantages,
)
from .trajectory_warmup import (
    MinedTrajectory,
    SingleModelTrajectoryMiner,
    TrajectoryPool,
    low_var_kl,
)

__all__ = [
    "ARM_NAMES",
    "ApexTask",
    "BudgetAllocation",
    "COMPARED_BASELINES",
    "ForwardCallCounter",
    "HighScoreTrajectory",
    "METRIC_HIGHER_IS_BETTER",
    "MODEL_LOCK",
    "MicroSFTApexPolisher",
    "MicroSFTConfig",
    "MinedTrajectory",
    "MixedDatasetBuilder",
    "MixedDatasetBundle",
    "MixedStreamItem",
    "OFFICIAL_OUTPUT",
    "PipelineConfig",
    "SEALED_23_RUNS",
    "SingleModelTrajectoryMiner",
    "StagedApexPipeline",
    "StandardRLBackbone",
    "TrajectoryPool",
    "allocate_stage_budgets",
    "assert_integrity_unchanged",
    "build_litmus_verdicts",
    "capture_integrity_baseline",
    "compute_group_advantages",
    "compute_stage_delta",
    "encode_lm_anchor_pair",
    "evaluate_lm_nll",
    "evaluate_three_axis",
    "file_lock",
    "low_var_kl",
    "restore_parameters",
    "run_formal_benchmark",
    "run_six_arm_benchmark_with_runtime",
    "snapshot_parameters",
    "verify_apex_answer",
    "verify_sealed_23_runs",
    "verify_zero_overlap_splits",
]
