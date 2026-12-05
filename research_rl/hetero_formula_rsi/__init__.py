"""Item #48: Safe-EQL x KAN x MDL Hard-Zeroing Dual-Track Formula RSI Package."""

from .benchmark import HeteroFormulaRSIConfig, OFFICIAL_RESULTS_PATH, run_dual_track_benchmark
from .compiler import CompiledFormula, FormulaCompiler
from .guards import (
    MODEL_LOCK,
    ProtocolError,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    file_lock,
    probe_qwen_runtime_with_dtype_fallback,
    publish_results_json,
    validate_output_path,
    verify_zero_overlap_splits,
)
from .hetero_net import CompactBSplineKANChannel, SafeHeteroFormulaNet, fit_safe_hetero_formula
from .track_a_rl_rsi import (
    HANDCRAFTED_RL_ARMS,
    MockQwenRLRuntime,
    RLTask,
    TRACK_A_ARMS,
    TrackADatasetBundle,
    build_track_a_dataset,
    discover_rl_formula_outer_loop,
    run_track_a_benchmark,
)
from .track_b_distill import (
    FormulaSurfaceDataset,
    HomoSiLUMLP,
    PureBSplineKAN,
    TRACK_B_METHODS,
    VanillaUnprotectedEQL,
    build_analytical_surfaces,
    extract_qwen_lottery_surface,
    run_track_b_benchmark,
)

__all__ = [
    "CompactBSplineKANChannel",
    "CompiledFormula",
    "FormulaCompiler",
    "FormulaSurfaceDataset",
    "HANDCRAFTED_RL_ARMS",
    "HeteroFormulaRSIConfig",
    "HomoSiLUMLP",
    "MODEL_LOCK",
    "MockQwenRLRuntime",
    "OFFICIAL_RESULTS_PATH",
    "ProtocolError",
    "PureBSplineKAN",
    "RLTask",
    "SafeHeteroFormulaNet",
    "TRACK_A_ARMS",
    "TRACK_B_METHODS",
    "TrackADatasetBundle",
    "VanillaUnprotectedEQL",
    "assert_integrity_unchanged",
    "build_analytical_surfaces",
    "build_track_a_dataset",
    "capture_integrity_baseline",
    "discover_rl_formula_outer_loop",
    "extract_qwen_lottery_surface",
    "file_lock",
    "fit_safe_hetero_formula",
    "probe_qwen_runtime_with_dtype_fallback",
    "publish_results_json",
    "run_dual_track_benchmark",
    "run_track_a_benchmark",
    "run_track_b_benchmark",
    "validate_output_path",
    "verify_zero_overlap_splits",
]
