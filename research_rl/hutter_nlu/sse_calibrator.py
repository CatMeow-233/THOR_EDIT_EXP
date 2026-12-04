"""Secondary symbol estimation using online reliability counts."""

import math
import sys

import numpy as np


class SSECalibrator:
    """Estimate a multiplicative correction per (context, surprisal) bin.

    Before the label is known, sum the incoming predictive mass in each bin.
    After it arrives, add that expected mass and credit the bin of the label
    with one success. The empirical observed/expected ratio, smoothed toward
    one by equal pseudo-counts, corrects the probabilities of all symbols in
    the bin. One shared normalizer restores sum_i p(i) = 1.
    """

    __slots__ = ("_counts",)
    CONTEXTS = 4
    BINS = 24
    PRIOR = 4.0

    def __init__(self):
        self._counts = np.zeros((self.CONTEXTS, self.BINS, 2), dtype=np.float32)

    def reset(self) -> None:
        self._counts.fill(0.0)

    def score(self, log_probs: np.ndarray, context: int) -> tuple[np.ndarray, np.ndarray]:
        """Calibrate a private normalized vector and return the pre-SSE bins/mass."""
        surprisal = (log_probs * (-1.0 / math.log(2.0))).astype(np.float32)
        np.clip(surprisal, 0.0, self.BINS - 1, out=surprisal)
        bins = surprisal.astype(np.intp)
        incoming_mass = np.bincount(bins, weights=np.exp(log_probs), minlength=self.BINS)
        observed, expected = self._counts[context].astype(np.float64).T
        multiplier = (observed + self.PRIOR) / (expected + self.PRIOR)
        adjustment = np.log(multiplier)
        if adjustment.any():
            log_probs += adjustment[bins]
            log_probs -= math.log(float(incoming_mass @ multiplier))
        return bins.astype(np.uint8), incoming_mass

    def observe(self, context: int, target_bin: int, incoming_mass: np.ndarray) -> None:
        self._counts[context, :, 1] += incoming_mass
        self._counts[context, target_bin, 0] += 1.0

    def snapshot(self) -> bytes:
        return self._counts.tobytes()

    def storage_report(self) -> dict[str, int]:
        capacity = int(self._counts.nbytes)
        overhead = sys.getsizeof(self) + sys.getsizeof(self._counts) - capacity
        return {"array_capacity_bytes": capacity, "container_overhead_bytes": overhead, "total_bytes": capacity + overhead}
