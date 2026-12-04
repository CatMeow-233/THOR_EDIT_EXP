"""Cosine Warmup + Online Trust-Region GP-BO real-time hyperparameter scheduler with EI early stopping."""

from .gp_bo import (
    BOSuggestion,
    GPBOConfig,
    HyperparamBounds,
    HyperparamPoint,
    OnlineTrustRegionGPBO,
    compute_window_utility,
    expected_improvement,
    matern52_ard_kernel,
)
from .scheduler import (
    CosineWarmupOnlineBOScheduler,
    ValidationDecision,
    cosine_anneal_factor,
    cosine_warmup_factor,
)

__all__ = [
    "BOSuggestion",
    "CosineWarmupOnlineBOScheduler",
    "GPBOConfig",
    "HyperparamBounds",
    "HyperparamPoint",
    "OnlineTrustRegionGPBO",
    "ValidationDecision",
    "compute_window_utility",
    "cosine_anneal_factor",
    "cosine_warmup_factor",
    "expected_improvement",
    "matern52_ard_kernel",
]
