"""Online logistic gates for a full-vocabulary log-linear token model."""

from dataclasses import dataclass
import math
import sys

import numpy as np


@dataclass(frozen=True, slots=True)
class SparseDistribution:
    """A normalized distribution with uniform background and sparse increments."""

    ids: np.ndarray
    increments: np.ndarray
    uniform: float


def normalize_log_probs(values: np.ndarray) -> None:
    """In-place float64 log-softmax. A -inf logit has exactly zero mass."""
    largest = float(values.max())
    if not math.isfinite(largest):
        raise ValueError("logits must have a finite maximum and no NaN or +inf")
    values -= largest
    values -= math.log(float(np.exp(values).sum(dtype=np.float64)))


def context_bucket(match_order: int, burst_bigram: bool, base_top_logp: float) -> int:
    order_bucket = min(match_order, 3)
    confident = base_top_logp >= math.log(0.1)
    return 4 * order_bucket + 2 * int(burst_bigram) + int(confident)


class LogisticContextMixer:
    """P(i) ∝ P_LM(i) exp(Σ_j sigmoid(w[b,j]) log(q_j(i)/floor_j)).

    The background factor of each expert is constant across tokens and cancels.
    The gradient for gate j is (E_P[boost_j] - boost_j[y]) * gate_j * (1-gate_j).
    The calibration factors, when present, are held fixed for that online step.
    """

    __slots__ = ("_weights", "learning_rate")
    BUCKETS = 16
    EXPERTS = 3
    INITIAL_LOGIT = -2.2

    def __init__(self, learning_rate: float = 0.15):
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        self.learning_rate = float(learning_rate)
        self._weights = np.full((self.BUCKETS, self.EXPERTS), self.INITIAL_LOGIT, dtype=np.float32)

    def reset(self) -> None:
        self._weights.fill(self.INITIAL_LOGIT)

    def score(
        self,
        base_logp: np.ndarray,
        experts: tuple[SparseDistribution, ...],
        bucket: int,
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """Apply the active row to a private work vector; retain sparse boosts."""
        gate = 1.0 / (1.0 + np.exp(-self._weights[bucket].astype(np.float64)))
        features = []
        for weight, expert in zip(gate, experts, strict=True):
            boost = np.log1p(expert.increments / expert.uniform)
            base_logp[expert.ids] += weight * boost
            features.append((expert.ids, boost))
        if any(ids.size for ids, _ in features):
            normalize_log_probs(base_logp)
        return tuple(features)

    @staticmethod
    def expectations(
        final_logp: np.ndarray, features: tuple[tuple[np.ndarray, np.ndarray], ...]
    ) -> tuple[float, ...]:
        return tuple(float(np.exp(final_logp[ids]) @ boost) for ids, boost in features)

    def observe(
        self,
        token: int,
        bucket: int,
        features: tuple[tuple[np.ndarray, np.ndarray], ...],
        expected: tuple[float, ...],
    ) -> None:
        row = self._weights[bucket].astype(np.float64)
        gate = 1.0 / (1.0 + np.exp(-row))
        actual = np.zeros(self.EXPERTS, dtype=np.float64)
        for column, (ids, boost) in enumerate(features):
            offset = int(np.searchsorted(ids, token))
            if offset < ids.size and ids[offset] == token:
                actual[column] = boost[offset]
        row += self.learning_rate * (actual - expected) * gate * (1.0 - gate)
        self._weights[bucket] = np.clip(row, -8.0, 8.0)

    def snapshot(self) -> bytes:
        return self._weights.tobytes()

    def storage_report(self) -> dict[str, int]:
        capacity = int(self._weights.nbytes)
        overhead = sys.getsizeof(self) + sys.getsizeof(self._weights) - capacity
        overhead += sys.getsizeof(self.learning_rate)
        return {"array_capacity_bytes": capacity, "container_overhead_bytes": overhead, "total_bytes": capacity + overhead}
