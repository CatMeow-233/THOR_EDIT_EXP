"""Score-then-observe predictors over the full vocabulary of a frozen LM."""

import copy
from dataclasses import dataclass
import hashlib
import math
import struct
import sys

import numpy as np

from .context_mixer import LogisticContextMixer, SparseDistribution, context_bucket, normalize_log_probs
from .sse_calibrator import SSECalibrator


METHODS = ("frozen", "fixed_cache", "stat_cache", "mixer", "mixer_sse")
CONTROL_BUDGET_BYTES = 2048


@dataclass(frozen=True, slots=True)
class CausalFrame:
    """Full model output for a position, with its latest visible source position.

    The caller must establish this provenance at the model boundary. This class
    checks the supplied position contract; it cannot recover provenance from a
    bare NumPy row that the caller has already mislabeled.
    """

    position: int
    visible_through: int
    log_probs: np.ndarray
    hidden: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class Prediction:
    position: int
    log_probs: np.ndarray

    def log_probability(self, token: int) -> float:
        _validate_token(token, self.log_probs.size)
        return float(self.log_probs[token])

    def nll(self, token: int) -> float:
        return -self.log_probability(token)

    def metrics(self, token: int) -> dict[str, int | float | bool]:
        nll = self.nll(token)
        top_id = int(self.log_probs.argmax())
        squared_norm = float(np.exp(2.0 * self.log_probs).sum(dtype=np.float64))
        return {
            "nll": nll,
            "brier": max(0.0, 1.0 + squared_norm - 2.0 * math.exp(-nll)),
            "confidence": math.exp(float(self.log_probs[top_id])),
            "correct": bool(top_id == token),
            "top_id": top_id,
        }


def _validate_token(token: int, vocab_size: int) -> None:
    if not _is_int(token) or not 0 <= token < vocab_size:
        raise ValueError("token id is outside the full model vocabulary")


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _require_vector(vector: np.ndarray, width: int, name: str) -> None:
    if not isinstance(vector, np.ndarray) or vector.shape != (width,) or vector.dtype.kind != "f":
        raise ValueError(f"{name} must be a floating-point vector of width {width}")


def _array_storage(*arrays: np.ndarray) -> tuple[int, int]:
    capacity = sum(int(array.nbytes) for array in arrays)
    return capacity, sum(sys.getsizeof(array) for array in arrays) - capacity


def _graph_storage(value: object) -> int:
    """Count every reachable built-in container and entry once within a group."""
    seen = set()
    total = 0
    stack = [value]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        total += sys.getsizeof(item)
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (tuple, list)):
            stack.extend(item)
    return total


def _storage(capacity: int, overhead: int) -> dict[str, int]:
    return {
        "array_capacity_bytes": int(capacity),
        "container_overhead_bytes": int(overhead),
        "total_bytes": int(capacity + overhead),
    }


class _StatisticalCache:
    """Match/PPM, recent unigram/bigram burst counts, and a distance kernel."""

    __slots__ = ("vocab_size", "max_order", "tokens", "suffix", "transitions", "offsets", "decay")
    BURST_WINDOW = 64
    DECAY_HALF_LIFE = 16.0

    def __init__(self, vocab_size: int, max_order: int, window: int):
        self.vocab_size = vocab_size
        self.max_order = max_order
        self.tokens = np.full(window + 1, -1, dtype=np.int32)
        self.suffix: tuple[int, ...] = ()
        self.transitions: dict[tuple[int, ...], dict[int, tuple[int, int]]] = {}
        self.offsets = np.arange(window, dtype=np.intp)
        self.decay = np.exp2(-self.offsets / self.DECAY_HALF_LIFE)

    def observe(self, position: int, token: int) -> None:
        for order in range(1, len(self.suffix) + 1):
            counts = self.transitions.setdefault(self.suffix[-order:], {})
            count, _ = counts.get(token, (0, -1))
            counts[token] = (count + 1, position)
        self.tokens[position % self.tokens.size] = token
        self.suffix = (*self.suffix, token)[-self.max_order :]

    def _ppm_match(self, audit=None) -> tuple[SparseDistribution, int]:
        # Interpolated PPM (Witten–Bell escape), with a longest exact-match vote.
        # The count dictionaries contain completed transitions only.
        masses: dict[int, float] = {}
        uniform_mass = 1.0
        best_order = 0
        longest: dict[int, tuple[int, int]] = {}
        for order in range(1, len(self.suffix) + 1):
            context = self.suffix[-order:]
            counts = self.transitions.get(context)
            if audit is not None:
                audit.match(context, counts)
            if not counts:
                break
            total = sum(count for count, _ in counts.values())
            escape = len(counts) / (total + len(counts))
            uniform_mass *= escape
            masses = {token: value * escape for token, value in masses.items()}
            for token, (count, _) in counts.items():
                masses[token] = masses.get(token, 0.0) + count / (total + len(counts))
            best_order, longest = order, counts
        if best_order:
            # Recency breaks ambiguity among continuations of the same longest suffix.
            match = max(longest, key=lambda token: longest[token][1])
            strength = 0.4 * best_order / (1.0 + best_order)
            uniform_mass *= 1.0 - strength
            masses = {token: value * (1.0 - strength) for token, value in masses.items()}
            masses[match] += strength
        ids = np.array(sorted(masses), dtype=np.intp)
        increments = np.fromiter((0.95 * masses[int(token)] for token in ids), dtype=np.float64, count=ids.size)
        return SparseDistribution(ids, increments, (0.05 + 0.95 * uniform_mass) / self.vocab_size), best_order

    def experts(self, position: int, *, audit=None) -> tuple[tuple[SparseDistribution, ...], int, bool]:
        if audit is not None:
            audit.window(self, position)
        ppm, order = self._ppm_match(audit)
        length = min(position, self.offsets.size)
        locations = (position - 1 - self.offsets[:length]) % self.tokens.size
        recent = self.tokens[locations]
        if not length:
            return (ppm, ppm, ppm), 0, False

        # Unigram bursts and latest-token-conditioned bigram bursts. When no
        # matching bigram has completed in the window, back off to the unigram.
        burst = recent[: self.BURST_WINDOW]
        burst_ids, counts = np.unique(burst, return_counts=True)
        burst_mass = counts / float(burst.size)
        predecessor_locations = (locations[: min(burst.size, position - 1)] - 1) % self.tokens.size
        bigram_candidates = burst[: predecessor_locations.size][self.tokens[predecessor_locations] == self.suffix[-1]]
        if bigram_candidates.size:
            bigram_ids, counts = np.unique(bigram_candidates, return_counts=True)
            merged = np.union1d(burst_ids, bigram_ids)
            increments = np.zeros(merged.size, dtype=np.float64)
            increments[np.searchsorted(merged, burst_ids)] = 0.35 * burst_mass
            increments[np.searchsorted(merged, bigram_ids)] += 0.65 * counts / bigram_candidates.size
            burst_ids, burst_mass = merged, increments
        burst_dist = SparseDistribution(burst_ids, 0.9 * burst_mass, 0.1 / self.vocab_size)

        decay_ids, locations = np.unique(recent, return_inverse=True)
        decay_mass = np.bincount(locations, weights=self.decay[:length])
        decay_mass *= 0.9 / decay_mass.sum(dtype=np.float64)
        decay_dist = SparseDistribution(decay_ids, decay_mass, 0.1 / self.vocab_size)
        return (ppm, burst_dist, decay_dist), order, bool(bigram_candidates.size)

    def storage_report(self) -> dict[str, int]:
        capacity, overhead = _array_storage(self.tokens, self.offsets, self.decay)
        overhead += sys.getsizeof(self) + _graph_storage((self.transitions, self.suffix, self.vocab_size, self.max_order))
        return _storage(capacity, overhead)


class _NeuralCache:
    """Fixed interpolation using cosine similarities of frozen LM hidden states."""

    __slots__ = ("keys", "tokens", "temperature")

    def __init__(self, window: int, hidden_size: int, temperature: float):
        self.keys = np.zeros((window, hidden_size), dtype=np.float32)
        self.tokens = np.full(window, -1, dtype=np.int32)
        self.temperature = temperature

    def query(self, hidden: np.ndarray | None) -> np.ndarray:
        _require_vector(hidden, self.keys.shape[1], "causal hidden state")
        normalized = np.array(hidden, dtype=np.float64, copy=True)
        norm = float(np.linalg.norm(normalized))
        if not math.isfinite(norm):
            raise ValueError("hidden vector norm must be finite")
        if norm:
            normalized /= norm
        return normalized.astype(np.float32)

    def interpolate(self, log_probs: np.ndarray, query: np.ndarray, position: int, weight: float) -> None:
        size = min(position, self.tokens.size)
        if not size:
            return
        # Each key was the query used to predict the token paired with it.
        similarity = self.temperature * (self.keys[:size] @ query).astype(np.float64)
        similarity -= similarity.max()
        similarity -= math.log(float(np.exp(similarity).sum(dtype=np.float64)))
        ids, inverse = np.unique(self.tokens[:size], return_inverse=True)
        cached = np.full(ids.size, -np.inf, dtype=np.float64)
        np.logaddexp.at(cached, inverse, similarity)
        log_probs += math.log1p(-weight)
        log_probs[ids] = np.logaddexp(log_probs[ids], math.log(weight) + cached)
        normalize_log_probs(log_probs)

    def observe(self, position: int, token: int, query: np.ndarray) -> None:
        slot = position % self.tokens.size
        self.keys[slot] = query
        self.tokens[slot] = token


@dataclass(frozen=True, slots=True)
class _Pending:
    prediction: Prediction
    query: np.ndarray | None
    bucket: int
    features: tuple[tuple[np.ndarray, np.ndarray], ...]
    expected: tuple[float, ...]
    bins: np.ndarray | None
    incoming_mass: np.ndarray | None


class OnlinePredictor:
    """Document-local adaptation with an explicit, sealed prediction boundary."""

    __slots__ = (
        "vocab_size", "method", "hidden_size", "cache_size", "max_order", "fixed_weight", "learning_rate",
        "neural_temperature", "_position", "_stats", "_neural", "_mixer", "_sse", "_pending",
        "_scratch_peak", "_pending_peak", "_score_audit",
    )

    def __init__(
        self,
        vocab_size: int,
        method: str = "mixer_sse",
        *,
        hidden_size: int | None = None,
        cache_size: int = 256,
        max_order: int = 8,
        fixed_weight: float = 0.20,
        learning_rate: float = 0.15,
        neural_temperature: float = 10.0,
    ):
        if method not in METHODS:
            raise ValueError(f"unknown online predictor method {method!r}")
        if not isinstance(vocab_size, int) or not 1 <= vocab_size <= np.iinfo(np.int32).max:
            raise ValueError("vocab_size must be a positive int32-sized vocabulary")
        if not isinstance(cache_size, int) or cache_size < 1 or not isinstance(max_order, int) or max_order < 1:
            raise ValueError("cache_size and max_order must be positive integers")
        if not 0 < fixed_weight < 1:
            raise ValueError("fixed_weight must be strictly between zero and one")
        if not math.isfinite(neural_temperature) or neural_temperature <= 0:
            raise ValueError("neural_temperature must be finite and positive")
        if method == "fixed_cache" and (not isinstance(hidden_size, int) or hidden_size < 1):
            raise ValueError("fixed_cache requires a positive frozen LM hidden size")
        self.vocab_size = vocab_size
        self.method = method
        self.hidden_size = hidden_size
        self.cache_size = cache_size
        self.max_order = max_order
        self.fixed_weight = float(fixed_weight)
        self.learning_rate = float(learning_rate)
        self.neural_temperature = float(neural_temperature)
        self.reset()

    @property
    def position(self) -> int:
        return self._position

    def reset(self) -> None:
        self._position = 0
        self._pending = None
        self._score_audit = None
        self._scratch_peak = 0
        self._pending_peak = 0
        self._stats = (
            _StatisticalCache(self.vocab_size, self.max_order, self.cache_size)
            if self.method in ("stat_cache", "mixer", "mixer_sse") else None
        )
        self._neural = (
            _NeuralCache(self.cache_size, self.hidden_size, self.neural_temperature)
            if self.method == "fixed_cache" else None
        )
        self._mixer = LogisticContextMixer(self.learning_rate) if self.method in ("mixer", "mixer_sse") else None
        self._sse = SSECalibrator() if self.method == "mixer_sse" else None

    def fork(self) -> "OnlinePredictor":
        if self._pending is not None:
            raise RuntimeError("settle the current prediction before forking")
        return copy.deepcopy(self)

    def score(self, frame: CausalFrame) -> Prediction:
        if self._pending is not None:
            raise RuntimeError("observe the sealed prediction before scoring another position")
        if type(frame) is not CausalFrame or not _is_int(frame.position) or frame.position != self._position:
            raise ValueError("causal frame position does not match the online position")
        if not _is_int(frame.visible_through) or frame.visible_through != self._position - 1:
            raise ValueError("causal frame exposes data outside the committed prefix")
        _require_vector(frame.log_probs, self.vocab_size, "full-vocabulary log probabilities")
        if not np.isfinite(frame.log_probs).all():
            raise ValueError("the frozen LM must supply finite scores for the unmasked full vocabulary")
        log_probs = np.array(frame.log_probs, dtype=np.float64, copy=True)
        normalize_log_probs(log_probs)

        query = None
        bucket = 0
        features = ()
        expected = ()
        bins = None
        incoming_mass = None
        support_size = 0
        if self._neural is not None:
            query = self._neural.query(frame.hidden)
            self._neural.interpolate(log_probs, query, self._position, self.fixed_weight)
        if self._stats is not None:
            experts, order, burst_bigram = self._stats.experts(self._position, audit=self._score_audit)
            support_size = sum(expert.ids.size for expert in experts)
            if self._mixer is None:
                self._interpolate_statistical(log_probs, experts)
            else:
                bucket = context_bucket(order, burst_bigram, float(log_probs.max()))
                if self._score_audit is None:
                    features = self._mixer.score(log_probs, experts, bucket)
                else:
                    features = self._score_audit.mix(self._mixer, log_probs, experts, bucket)
                if self._sse is not None:
                    if self._score_audit is None:
                        bins, incoming_mass = self._sse.score(log_probs, bucket // 4)
                    else:
                        bins, incoming_mass = self._score_audit.calibrate(self._sse, log_probs, bucket // 4)
                expected = self._mixer.expectations(log_probs, features)

        # The bytes owner makes even changing the ndarray write flag impossible.
        prediction = Prediction(self._position, np.frombuffer(log_probs.tobytes(), dtype=np.float64))
        self._pending = _Pending(prediction, query, bucket, features, expected, bins, incoming_mass)
        self._track_scratch(support_size)
        return prediction

    def _interpolate_statistical(self, log_probs: np.ndarray, experts: tuple[SparseDistribution, ...]) -> None:
        if self._position == 0:
            return
        weight = self.fixed_weight / len(experts)
        log_probs += math.log1p(-self.fixed_weight)
        background = math.log(weight * sum(expert.uniform for expert in experts))
        np.logaddexp(log_probs, background, out=log_probs)
        for expert in experts:
            log_mass = np.log(expert.increments) + math.log(weight)
            log_probs[expert.ids] = np.logaddexp(log_probs[expert.ids], log_mass)
        normalize_log_probs(log_probs)

    def observe(self, token: int, *, position: int, learn: bool = True) -> None:
        pending = self._pending
        if pending is None or not _is_int(position) or position != pending.prediction.position:
            raise RuntimeError("observation must follow the sealed prediction for the same position")
        _validate_token(token, self.vocab_size)
        if not isinstance(learn, (bool, np.bool_)):
            raise ValueError("learn must be a boolean")
        token = int(token)
        position = int(position)
        if learn and self._mixer is not None:
            self._mixer.observe(token, pending.bucket, pending.features, pending.expected)
        if learn and self._sse is not None:
            self._sse.observe(pending.bucket // 4, int(pending.bins[token]), pending.incoming_mass)
        if self._stats is not None:
            self._stats.observe(position, token)
        if self._neural is not None:
            self._neural.observe(position, token, pending.query)
        self._position += 1
        self._pending = None

    def control_snapshot(self) -> tuple[bytes, bytes]:
        return (
            self._mixer.snapshot() if self._mixer is not None else b"",
            self._sse.snapshot() if self._sse is not None else b"",
        )

    def fingerprint(self) -> str:
        """Fingerprint learned and indexed state, excluding pending score scratch."""
        result = hashlib.sha256()
        result.update(struct.pack("<Q", self._position))
        result.update(self.method.encode())
        for state in self.control_snapshot():
            result.update(state)
        if self._stats is not None:
            result.update(self._stats.tokens.tobytes())
            result.update(repr(self._stats.suffix).encode())
            result.update(repr(self._stats.transitions).encode())
        if self._neural is not None:
            result.update(self._neural.tokens.tobytes())
            result.update(self._neural.keys.tobytes())
        return result.hexdigest()

    def _track_scratch(self, support_size: int) -> None:
        vocab_bytes = self.vocab_size * np.dtype(np.float64).itemsize
        # Full-width work vector, exp, and (for SSE) integer bins/adjustments.
        # These are conservative simultaneous bounds for module buffers and
        # NumPy intermediates. Allocation/BLAS internals are measured outside.
        scratch = (5 if self._sse is not None else 2) * vocab_bytes
        pending_bytes = vocab_bytes + 3 * 128
        if self._stats is not None:
            scratch += 128 * min(self.cache_size, self._position) + 256 * support_size + 1024
            pending_bytes += 16 * support_size + 1024
        if self._sse is not None:
            pending_bytes += self.vocab_size + 8 * SSECalibrator.BINS + 256
        if self._neural is not None:
            scratch += 16 * self.hidden_size + 128 * min(self.cache_size, self._position) + 256
            pending_bytes += 4 * self.hidden_size + 128
        self._scratch_peak = max(self._scratch_peak, scratch)
        self._pending_peak = max(self._pending_peak, pending_bytes)

    def storage_report(self) -> dict:
        """Persistent bytes by owner, with score scratch tracked separately."""
        mixer = self._mixer.storage_report() if self._mixer is not None else _storage(0, 0)
        sse = self._sse.storage_report() if self._sse is not None else _storage(0, 0)
        indexes = self._stats.storage_report() if self._stats is not None else _storage(0, 0)
        hidden = _storage(0, 0)
        if self._neural is not None:
            capacity, overhead = _array_storage(self._neural.tokens)
            indexes = _storage(capacity, overhead + sys.getsizeof(self._neural) + sys.getsizeof(self._neural.temperature))
            hidden = _storage(*_array_storage(self._neural.keys))
        instance = sys.getsizeof(self) + _graph_storage((
            self.vocab_size, self.method, self.hidden_size, self.cache_size, self.max_order, self.fixed_weight,
            self.learning_rate, self.neural_temperature, self._position, self._scratch_peak, self._pending_peak,
        ))
        control = mixer["total_bytes"] + sse["total_bytes"]
        return {
            "mixer": mixer,
            "sse": sse,
            "control_bytes": control,
            "control_budget_bytes": CONTROL_BUDGET_BYTES,
            "indexes": indexes,
            "hidden_vectors": hidden,
            "predictor_container_bytes": instance,
            "persistent_total_bytes": control + indexes["total_bytes"] + hidden["total_bytes"] + instance,
            "temporary_scratch_peak_bound_bytes": self._scratch_peak,
            "pending_prediction_peak_bound_bytes": self._pending_peak,
            "metrics_scratch_peak_bound_bytes": 2 * self.vocab_size * np.dtype(np.float64).itemsize,
        }
