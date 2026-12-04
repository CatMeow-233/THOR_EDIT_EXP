"""Hard gates for the recursive editor and the isolated scoring process."""

from collections.abc import Mapping
import math

import torch


METHODS = (
    "no_edit",
    "random_edit",
    "single_edit",
    "fixed_editor_seq",
    "recursive_self_edit",
)


class GateError(RuntimeError):
    """The recorded evidence violates a benchmark invariant."""


def _tensor_snapshot(value, label):
    if isinstance(value, torch.Tensor):
        value = {"parameter": value}
    if not isinstance(value, Mapping) or not value:
        raise GateError(f"{label} must contain at least one parameter tensor")

    snapshot = {}
    for name, tensor in value.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise GateError(f"{label} must map parameter names to tensors")
        if tensor.layout != torch.strided or not tensor.is_floating_point() or not tensor.numel():
            raise GateError(f"{label}.{name} must be a nonempty real floating-point tensor")
        cpu_tensor = tensor.detach().cpu().reshape(-1)
        if not torch.isfinite(cpu_tensor).all().item():
            raise GateError(f"{label}.{name} has non-finite values")
        snapshot[name] = (tensor.shape, cpu_tensor)
    return snapshot


def _tensor_difference(left, right, label):
    if left.keys() != right.keys():
        raise GateError(f"{label} parameter names differ")

    bit_exact = True
    norm = 0.0
    for name, (left_shape, left_values) in left.items():
        right_shape, right_values = right[name]
        if left_shape != right_shape or left_values.dtype != right_values.dtype:
            raise GateError(f"{label}.{name} shape or dtype differs")
        if torch.equal(left_values.contiguous().view(torch.uint8), right_values.contiguous().view(torch.uint8)):
            continue
        bit_exact = False
        delta = left_values.double() - right_values.double()
        scale = delta.abs().max().item()
        if not math.isfinite(scale):
            raise GateError(f"{label}.{name} difference is non-finite")
        if scale > 0:
            norm = math.hypot(norm, scale * torch.linalg.vector_norm(delta / scale).item())

    if not math.isfinite(norm):
        raise GateError(f"{label} L2 difference is non-finite")
    return bit_exact, norm


def base_weight_gate(reference, snapshots):
    """Require bitwise agreement with the verifier's independently built base."""
    reference = _tensor_snapshot(reference, "verifier reference")
    checked = {}
    for name, tensors in snapshots.items():
        label = f"independent base mismatch for {name}"
        exact, norm = _tensor_difference(reference, _tensor_snapshot(tensors, label), label)
        if not exact:
            raise GateError(f"{label} (L2 {norm:.8g})")
        checked[name] = {"bit_exact": exact, "l2_difference": norm, "tensor_count": len(reference)}
    return {"pass": bool(checked), "source": "verifier reconstruction from seed and task protocol", "snapshots": checked}


def editor_gate(
    method,
    initial_editor,
    before_editor,
    after_editor,
    round_index,
    decision_delta=None,
    initial_decision_delta=None,
    next_decision_differences=None,
):
    """Verify editor snapshots and the realized action under an editor intervention.

    Rounds are one-based. Pass a tensor or a mapping of every named editor
    parameter to a tensor for each snapshot. For later recursive rounds,
    ``decision_delta`` is the update actually applied to the target and
    ``initial_decision_delta`` is the update that the same decision code returns
    on the same inputs after substituting the initial editor. Keep target state,
    support data and any decision randomness fixed in that intervention.
    Optional ``next_decision_differences`` records a replay of the next decision
    with the new, pre-write and initial editors. A later round also records
    the distance between its applied action and the previous round's replay.
    """
    if method not in METHODS:
        raise GateError(f"unknown SE-a method: {method!r}")
    _positive_integer(round_index, "round_index")

    initial = _tensor_snapshot(initial_editor, "initial_editor")
    before = _tensor_snapshot(before_editor, "before_editor")
    after = _tensor_snapshot(after_editor, "after_editor")
    before_exact, before_drift = _tensor_difference(initial, before, "editor before round")
    after_exact, after_drift = _tensor_difference(initial, after, "editor after round")
    _, round_drift = _tensor_difference(before, after, "editor round change")

    recursive = method == "recursive_self_edit"
    if not recursive and not (before_exact and after_exact):
        raise GateError(f"{method} changed the frozen editor at round {round_index}")
    if round_index == 1 and not before_exact:
        raise GateError("first round must start from the initial editor")
    if recursive and (round_drift == 0 or after_drift == 0):
        raise GateError(f"recursive editor must move at round {round_index} and drift from its initial state")
    if recursive and round_index > 1 and before_drift == 0:
        raise GateError(f"recursive round {round_index} must start with a drifted editor")

    intervention_required = recursive and round_index > 1
    intervention_provided = decision_delta is not None or initial_decision_delta is not None
    intervention_drift = None
    if intervention_required or intervention_provided:
        if decision_delta is None or initial_decision_delta is None:
            raise GateError("both applied and initial-editor decision deltas are required for the intervention")
        same_decision, intervention_drift = _tensor_difference(
            _tensor_snapshot(decision_delta, "decision_delta"),
            _tensor_snapshot(initial_decision_delta, "initial_decision_delta"),
            "decision intervention",
        )
        if intervention_required and intervention_drift == 0:
            raise GateError(f"drifted editor did not change the applied decision at round {round_index}")
        if not intervention_required and not same_decision:
            raise GateError("identical editor states produced different intervention decisions")

    if next_decision_differences is not None:
        if not recursive or not isinstance(next_decision_differences, Mapping):
            raise GateError("a next-decision replay requires a recursive editor and a record of distances")
        for key in ("with_vs_without_write_l2", "with_vs_initial_controller_l2"):
            if _distance(next_decision_differences.get(key), key) == 0:
                raise GateError(f"the editor write must affect the next decision ({key})")
        replay_error = next_decision_differences.get("prior_prediction_vs_actual_l2")
        if round_index > 1 and _distance(replay_error, "prior_prediction_vs_actual_l2") > 1e-6:
            raise GateError("applied action differs from the previous round's drifted-editor replay")
        if round_index == 1 and replay_error is not None:
            raise GateError("first round cannot have a prior decision replay")

    return {
        "pass": True,
        "editor_before_drift_l2": before_drift,
        "editor_param_drift_l2": after_drift,
        "editor_round_drift_l2": round_drift,
        "decision_intervention_l2": intervention_drift,
    }


def _distance(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise GateError(f"{label} must be a finite, nonnegative distance")
    return value


def _positive_integer(value, label):
    if type(value) is not int or value <= 0:
        raise GateError(f"{label} must be a positive integer")
    return value


def _validate_digest(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise GateError(f"{label} must be a SHA-256 hex digest")


def verify_flow(
    training_pid,
    evaluation_pid,
    training_exited_ns,
    frozen_ns,
    evaluation_started_ns,
    evaluation_input_digest,
    frozen_digest,
    *,
    evaluation_snapshot_digest,
    evaluation_input_at_ns,
    scoring_started_ns,
    scoring_completed_ns,
    scored_input_digest,
):
    """Verify timestamps and digests from support, freeze and scoring.

    The parent records trainer exit and hashes the serialized snapshots and
    scoring plan as a unit before launching the scorer. The scorer hashes the
    bytes it actually reads and reports entry into the evaluation input scope,
    scoring start and completion, and the digest of the input ledger it used.
    All timestamps come from the same host's monotonic clock. Verify the input
    digest in the parent from the evaluation ledger checked by the split gate.
    """
    _positive_integer(training_pid, "training_pid")
    _positive_integer(evaluation_pid, "evaluation_pid")
    if training_pid == evaluation_pid:
        raise GateError("training and scoring must run in separate processes")

    events = (
        ("training_exited_ns", training_exited_ns),
        ("frozen_ns", frozen_ns),
        ("evaluation_started_ns", evaluation_started_ns),
        ("evaluation_input_at_ns", evaluation_input_at_ns),
        ("scoring_started_ns", scoring_started_ns),
        ("scoring_completed_ns", scoring_completed_ns),
    )
    for label, time_ns in events:
        _positive_integer(time_ns, label)
    for (previous, previous_time), (current, current_time) in zip(events, events[1:]):
        if previous_time >= current_time:
            raise GateError(f"scoring flow requires {previous} before {current}")

    for label, digest in (
        ("frozen_digest", frozen_digest),
        ("evaluation_snapshot_digest", evaluation_snapshot_digest),
        ("evaluation_input_digest", evaluation_input_digest),
        ("scored_input_digest", scored_input_digest),
    ):
        _validate_digest(digest, label)
    if evaluation_snapshot_digest != frozen_digest:
        raise GateError("scoring snapshot or plan differs from the frozen payload")
    if scored_input_digest != evaluation_input_digest:
        raise GateError("scoring input differs from the audited evaluation input")
    if evaluation_input_digest == frozen_digest:
        raise GateError("frozen payload and evaluation input require distinct digests")

    return {
        "pass": True,
        "training_pid": training_pid,
        "evaluation_pid": evaluation_pid,
        **dict(events),
        "frozen_digest": frozen_digest,
        "evaluation_snapshot_digest": evaluation_snapshot_digest,
        "evaluation_input_digest": evaluation_input_digest,
        "scored_input_digest": scored_input_digest,
    }
