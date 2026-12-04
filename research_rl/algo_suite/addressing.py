"""Shared deterministic ranking for parameter-block addressing."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence


def pareto_select(
    target_gain: Sequence[float],
    failure_risk: Sequence[float],
    k: int,
    *,
    risk_weight: float = 1.0,
) -> tuple[int, ...]:
    """Return the k highest gain-minus-weighted-risk indices, ties by input order."""
    gains = tuple(map(float, target_gain))
    risks = tuple(map(float, failure_risk))
    count = operator.index(k)
    weight = float(risk_weight)
    if len(gains) != len(risks) or not 0 <= count <= len(gains):
        raise ValueError("expected equally sized gain/risk sequences and 0 <= k <= size")
    if not math.isfinite(weight):
        raise ValueError("risk_weight must be finite")
    if not all(map(math.isfinite, (*gains, *risks))):
        raise ValueError("gain and risk must be finite")
    scores = tuple(gain - weight * risk for gain, risk in zip(gains, risks, strict=True))
    if not all(map(math.isfinite, scores)):
        raise ValueError("gain minus weighted risk must be finite")
    return tuple(sorted(range(len(scores)), key=lambda index: -scores[index])[:count])
