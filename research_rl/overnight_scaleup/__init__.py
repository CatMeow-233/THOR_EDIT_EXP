"""Item #32: Overnight scale-up verification across all four real Qwen/Qwen3.5-0.8B research tracks.

Strictly isolated package reusing prior research_rl modules read-only:
  - Track A: Long-horizon Cosine + Online BO (rank-8 LoRA, 240-300 steps, zero-val cosine control)
  - Track B: Long-horizon Staged Apex Pipeline (rank-8 LoRA, B=160 steps, 3-axis evaluation)
  - Track C: Balanced Neural Ticket Tracing + Cached Exact Top-64 Distillation (1,200 steps, standalone v2)
  - Track D: RSI-RL V2 on 5x Larger Harder Unseen OOD Domain C (60 held-out tasks, 10 eval rounds)
"""

from __future__ import annotations

from .guards import (
    MODEL_LOCK,
    OFFICIAL_DIR,
    OFFICIAL_FILES,
    ROOT,
    SEALED_25_RUNS,
    ProtocolError,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    file_lock,
    publish_overnight_json,
    sha256,
    validate_overnight_output,
    verify_sealed_25_runs,
    verify_zero_overlap_splits,
)

__all__ = [
    "MODEL_LOCK",
    "OFFICIAL_DIR",
    "OFFICIAL_FILES",
    "ROOT",
    "SEALED_25_RUNS",
    "ProtocolError",
    "assert_integrity_unchanged",
    "assert_zero_hooks",
    "capture_integrity_baseline",
    "file_lock",
    "publish_overnight_json",
    "sha256",
    "validate_overnight_output",
    "verify_sealed_25_runs",
    "verify_zero_overlap_splits",
]
