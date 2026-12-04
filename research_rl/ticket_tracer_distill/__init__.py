"""Item #30: Neural Activation + Blackbox Weight Lottery Ticket Tracer & Standalone Student Distillation."""

from .distiller import DistillConfig, DistillResult, SupervisedExample, TicketPathDistiller
from .guards import assert_zero_hooks, count_hooks
from .pipeline import (
    DisjointDataset,
    TicketTracerDistillationPipeline,
    build_disjoint_dataset,
    infer_standalone,
)
from .student import CompactStudentConfig, CompactStudentLM
from .tracer import (
    NeuralTicketTracerNet,
    TicketPathArtifact,
    TrackedLayerSpec,
    build_full_dense_ticket,
    build_magnitude_ticket,
    build_random_ticket,
    discover_tracked_layers,
    evaluate_masked_teacher_fidelity,
    extract_blackbox_neuron_features,
    straight_through_topk_mask,
    train_neural_ticket_tracer,
)

__all__ = [
    "CompactStudentConfig",
    "CompactStudentLM",
    "DisjointDataset",
    "DistillConfig",
    "DistillResult",
    "NeuralTicketTracerNet",
    "SupervisedExample",
    "TicketPathArtifact",
    "TicketPathDistiller",
    "TicketTracerDistillationPipeline",
    "TrackedLayerSpec",
    "assert_zero_hooks",
    "build_disjoint_dataset",
    "build_full_dense_ticket",
    "build_magnitude_ticket",
    "build_random_ticket",
    "count_hooks",
    "discover_tracked_layers",
    "evaluate_masked_teacher_fidelity",
    "extract_blackbox_neuron_features",
    "infer_standalone",
    "straight_through_topk_mask",
    "train_neural_ticket_tracer",
]
