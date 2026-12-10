"""THOR Fast High-Concurrency Eval Engine (stdlib-only).

Supports batched OpenAI-compatible evaluation against:
  - invergent-ai/surogate (`surogate serve`)
  - SGLang (including `/flush_cache` and `/update_weights_from_disk` RLVR hooks)
  - vLLM
  - Apple Silicon `mlx_lm.server` / `vllm-mlx`
  - Generic OpenAI-compatible endpoints
"""

from .backends import (
    BACKEND_PRESETS,
    BackendClient,
    BackendConfig,
    BackendPreset,
    GenerationParams,
    GenerationResponse,
    sglang_flush_cache,
    sglang_update_weights_from_disk,
    surogate_serve_command,
)
from .engine import (
    EvalConfig,
    EvalItem,
    EvalRunSummary,
    FastEvalEngine,
    bench_throughput,
    load_dataset,
)
from .verifiers import (
    VerificationResult,
    aggregate_results,
    compare_runs,
    exact_mcnemar,
    pass_at_k,
    verify_prediction,
    wilson_ci,
)

__all__ = [
    "BACKEND_PRESETS",
    "BackendClient",
    "BackendConfig",
    "BackendPreset",
    "EvalConfig",
    "EvalItem",
    "EvalRunSummary",
    "FastEvalEngine",
    "GenerationParams",
    "GenerationResponse",
    "VerificationResult",
    "aggregate_results",
    "bench_throughput",
    "compare_runs",
    "exact_mcnemar",
    "load_dataset",
    "pass_at_k",
    "sglang_flush_cache",
    "sglang_update_weights_from_disk",
    "surogate_serve_command",
    "verify_prediction",
    "wilson_ci",
]
