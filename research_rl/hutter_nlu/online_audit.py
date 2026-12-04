"""Independent checks and deliberate faults for the production online entry point."""

import math
import sys
from time import perf_counter

import numpy as np

from .context_mixer import LogisticContextMixer
from .online_models import CONTROL_BUDGET_BYTES, CausalFrame, OnlinePredictor, Prediction
from .sse_calibrator import SSECalibrator


class CommittedScoreAudit:
    """Check the prefix reads and the full SSE transform before any metric or label is committed."""

    __slots__ = ("_tokens", "_window_checked", "_mixer_checked", "_sse_checked", "_scratch_bound")

    def __init__(self, tokens=()):
        self._tokens = list(tokens)
        self._window_checked = False
        self._mixer_checked = False
        self._sse_checked = False
        self._scratch_bound = 0

    def fork(self):
        return CommittedScoreAudit(self._tokens)

    def storage_report(self):
        referenced = {id(token): token for token in self._tokens}
        owned = sys.getsizeof(self) + sys.getsizeof(self._tokens) + sys.getsizeof(self._scratch_bound)
        return {
            "verified_tokens": len(self._tokens),
            "retained_audit_bytes": owned,
            "referenced_prefix_token_bytes_nonexclusive": sum(sys.getsizeof(token) for token in referenced.values()),
            "score_audit_array_scratch_peak_bound_bytes": self._scratch_bound,
            "prefix_lookup_python_scratch_bound_bytes": 512 * len(self._tokens) + 8192,
            "bounds_exclude_library_and_python_allocator_overhead": True,
        }

    def window(self, stats, position):
        if self._window_checked or position != len(self._tokens):
            raise AssertionError("statistical scoring did not read the committed position exactly once")
        self._window_checked = True
        first = max(0, position - stats.tokens.size)
        recent = self._tokens[first:]
        occupied = (position % stats.tokens.size) if first else position
        ring = stats.tokens
        physical = np.concatenate((ring[occupied:], ring[:occupied])) if first else ring[:occupied]
        if (not np.array_equal(physical, recent)
                or (not first and np.any(ring[occupied:] != -1))
                or stats.suffix != tuple(self._tokens[-stats.max_order:])):
            raise AssertionError("statistical scoring window differs from committed prefix")
        self._scratch_bound = max(self._scratch_bound, 16 * stats.tokens.size)

    def match(self, context, actual):
        """Check the exact row read by PPM, even if unsupported counts would cancel."""
        width = len(context)
        if not self._window_checked or not 0 < width <= len(self._tokens):
            raise AssertionError("statistical transition lookup has no committed context")
        key = list(context)
        previous = self._tokens
        expected = {}
        for position in range(width, len(previous)):
            if previous[position - 1] == key[-1] and previous[position - width:position] == key:
                token = previous[position]
                expected[token] = (expected.get(token, (0, -1))[0] + 1, position)
        if actual != (expected or None):
            raise AssertionError("statistical transition read differs from committed prefix")

    def mix(self, mixer, log_probs, experts, bucket):
        if self._mixer_checked:
            raise AssertionError("mixer scored a position twice")
        weights = np.frombuffer(mixer.snapshot(), dtype=np.float32).reshape(16, 3)[bucket]
        gate = 1.0 / (1.0 + np.exp(-weights.astype(np.float64)))
        reference = log_probs.copy()
        features = tuple((expert.ids, np.log1p(expert.increments / expert.uniform)) for expert in experts)
        support = np.unique(np.concatenate([ids for ids, _ in features]))
        for weight, (ids, boost) in zip(gate, features, strict=True):
            reference[ids] += weight * boost
        if support.size:
            before = log_probs[support]
            adjustment = reference[support] - before
            reference -= math.log1p(float(np.exp(before) @ np.expm1(adjustment)))
        actual = mixer.score(log_probs, experts, bucket)
        if (len(actual) != len(features)
                or any(not np.array_equal(got[0], expected[0]) or not np.array_equal(got[1], expected[1])
                       for got, expected in zip(actual, features, strict=True))
                or not np.max(np.abs(log_probs - reference)) <= 5e-12):
            raise AssertionError("mixer probability transform or boosts differ from the verified prefix")
        self._scratch_bound = max(self._scratch_bound, 24 * reference.size + 128 * support.size + 2048)
        self._mixer_checked = True
        return actual

    def calibrate(self, calibrator, log_probs, context):
        if self._sse_checked:
            raise AssertionError("SSE scored a position twice")
        source = log_probs.copy()
        counts = np.frombuffer(calibrator.snapshot(), dtype=np.float32).reshape(4, 24, 2)[context]
        outcome, actual_mass = calibrator.score(log_probs, context)
        # Reconstruct from the pre-SSE vector and prior counts, including every word.
        surprisal = (source * (-1.0 / math.log(2.0))).astype(np.float32)
        np.clip(surprisal, 0.0, 23.0, out=surprisal)
        bins = surprisal.astype(np.intp)
        expected_mass = np.bincount(bins, weights=np.exp(source), minlength=24)
        hit, mass = counts.astype(np.float64).T
        ratio = (hit + 4.0) / (mass + 4.0)
        correction = np.log(ratio)
        if correction.any():
            source += correction[bins]
            source -= math.log(float(expected_mass @ ratio))
        if (outcome.dtype != np.uint8 or not np.array_equal(outcome, bins)
                or not np.array_equal(actual_mass, expected_mass)
                or not np.array_equal(log_probs, source)):
            raise AssertionError("SSE probability transform or sufficient statistics differ from the committed score")
        # Reference vector, surprisal, wide bins, exp/adjustment work, booleans and small count tables.
        self._scratch_bound = max(self._scratch_bound, 32 * source.size + 2048)
        self._sse_checked = True
        return outcome, actual_mass

    def _check_commit(self, stats, token):
        prefix = self._tokens
        tail = prefix[-stats.max_order:]
        count_by_width = [1] * len(tail)
        for prior, seen in enumerate(prefix):
            if seen != token:
                continue
            for width in range(1, min(prior, len(tail)) + 1):
                if prefix[prior - width] != tail[-width]:
                    break
                count_by_width[width - 1] += 1
        for width, count in enumerate(count_by_width, 1):
            row = stats.transitions.get(tuple(tail[-width:]), {})
            if row.get(token) != (count, len(prefix)):
                raise AssertionError("statistical transition write differs from committed prefix")
        if (stats.tokens[len(prefix) % stats.tokens.size] != token
                or stats.suffix != tuple((*tail, token)[-stats.max_order:])):
            raise AssertionError("statistical prefix did not commit the observed token")

    def _restore(self, predictor, controllers):
        stats = predictor._stats
        stats.tokens.fill(-1)
        stats.transitions.clear()
        for position, token in enumerate(self._tokens):
            stats.tokens[position % stats.tokens.size] = token
            for width in range(1, min(position, stats.max_order) + 1):
                context = tuple(self._tokens[position - width:position])
                row = stats.transitions.setdefault(context, {})
                row[token] = (row.get(token, (0, -1))[0] + 1, position)
        stats.suffix = tuple(self._tokens[-stats.max_order:])
        predictor._position = len(self._tokens)
        predictor._pending = None
        for controller, source in zip((predictor._mixer._weights,
                                       predictor._sse._counts if predictor._sse is not None else None),
                                      controllers):
            if controller is not None:
                controller.flat = np.frombuffer(source, dtype=np.float32)

    def step(self, predictor, frame, token, *, metrics, learn):
        if (predictor._pending is not None or predictor._score_audit is not None
                or frame.position != len(self._tokens) or predictor.position != len(self._tokens)):
            raise AssertionError("audit and predictor must start at the same settled prefix")
        controls = predictor.control_snapshot()
        previous_bounds = predictor._scratch_peak, predictor._pending_peak, self._scratch_bound
        predictor._score_audit = self
        try:
            started = perf_counter()
            prediction = predictor.score(frame)
            if (not self._window_checked or not self._mixer_checked or self._sse_checked != (predictor._sse is not None)
                    or predictor.control_snapshot() != controls or prediction.log_probs.flags.writeable
                    or predictor._pending is None or prediction is not predictor._pending.prediction):
                raise AssertionError("scoring did not produce an audited, sealed probability vector")
            scoring = perf_counter() - started
            record = prediction.metrics(token) if metrics else None
            value = prediction.log_probability(token)
            started = perf_counter()
            audit_observation(predictor, token, position=frame.position, learn=learn)
            self._check_commit(predictor._stats, token)
            if predictor.position != frame.position + 1 or predictor._pending is not None:
                raise AssertionError("observation did not commit exactly one verified prediction")
            self._tokens.append(token)
            return record, value, scoring, perf_counter() - started
        except BaseException:
            self._restore(predictor, controls)
            predictor._scratch_peak, predictor._pending_peak, self._scratch_bound = previous_bounds
            raise
        finally:
            predictor._score_audit = None
            self._window_checked = False
            self._mixer_checked = False
            self._sse_checked = False


def audit_full_vocabulary(frame: CausalFrame, source_logits: np.ndarray) -> None:
    """Compare the scored row to an independently extracted raw LM row.

    This catches full-width finite suppression of non-candidates, which shape
    and finiteness checks at the online boundary alone cannot distinguish.
    """
    row = frame.log_probs
    if row.shape != source_logits.shape or row.dtype != source_logits.dtype or row.tobytes() != source_logits.tobytes():
        raise AssertionError("scored frame differs from the complete raw model row")


def audit_control_storage(predictor: OnlinePredictor) -> dict:
    """Validate the concrete buffers and their measured owning containers."""
    report = predictor.storage_report()
    total = 0
    for name, controller, array, shape in (
        ("mixer", predictor._mixer, "_weights", (16, 3)),
        ("sse", predictor._sse, "_counts", (4, 24, 2)),
    ):
        if controller is None:
            continue
        storage = getattr(controller, array)
        if storage.shape != shape or storage.dtype != np.float32 or not storage.flags.owndata:
            raise AssertionError(f"{name} must own its fixed-shape float32 buffer")
        size = sys.getsizeof(controller) + sys.getsizeof(storage)
        if name == "mixer":
            size += sys.getsizeof(controller.learning_rate)
        if report[name]["total_bytes"] != size or report[name]["array_capacity_bytes"] != storage.nbytes:
            raise AssertionError(f"{name} state byte accounting differs from the allocated objects")
        total += size
    if total != report["control_bytes"] or total > CONTROL_BUDGET_BYTES:
        raise AssertionError("adaptive control state exceeds 2 KiB or is misreported")
    return report


def audit_prefix(predictor: OnlinePredictor, tokens, *, hidden_rows=None) -> None:
    """Rebuild index truth from only the caller's independently observed prefix."""
    prefix = tuple(int(token) for token in tokens)
    if predictor.position != len(prefix):
        raise AssertionError("online position differs from the visible prefix length")
    stats = predictor._stats
    if stats is not None:
        expected = {}
        for position, token in enumerate(prefix):
            for order in range(1, min(position, stats.max_order) + 1):
                context = prefix[position - order : position]
                by_token = expected.setdefault(context, {})
                by_token[token] = (by_token.get(token, (0, -1))[0] + 1, position)
        if stats.transitions != expected or stats.suffix != prefix[-stats.max_order :]:
            raise AssertionError("statistical index contains hidden or altered transitions")
        _assert_token_ring(stats.tokens, prefix)
    neural = predictor._neural
    if neural is not None:
        _assert_token_ring(neural.tokens, prefix)
        if np.any(neural.keys[neural.tokens == -1]):
            raise AssertionError("neural cache contains hidden keys outside the observed prefix")
        if hidden_rows is not None:
            if len(hidden_rows) != len(prefix):
                raise AssertionError("hidden row count differs from visible tokens")
            width = neural.tokens.size
            for position in range(max(0, len(prefix) - width), len(prefix)):
                row = np.asarray(hidden_rows[position], dtype=np.float64)
                norm = math.sqrt(float(row @ row))
                expected_key = (row / norm if norm else row).astype(np.float32)
                np.testing.assert_allclose(neural.keys[position % width], expected_key, rtol=1e-7, atol=0)


def _assert_token_ring(ring: np.ndarray, prefix: tuple[int, ...]) -> None:
    expected = np.full(ring.shape, -1, dtype=ring.dtype)
    for position in range(max(0, len(prefix) - ring.size), len(prefix)):
        expected[position % ring.size] = prefix[position]
    if not np.array_equal(ring, expected):
        raise AssertionError("token index contains hidden or altered entries")


def _reference_normalized(values: np.ndarray) -> np.ndarray:
    return values - np.logaddexp.reduce(values)


def audit_mixer_score(predictor: OnlinePredictor, frame: CausalFrame) -> Prediction:
    """Compare the real score to an independently normalized gate/SSE calculation."""
    if predictor._mixer is None:
        raise ValueError("this algebra check requires a logistic mixer")
    before = predictor.control_snapshot()
    prediction = predictor.score(frame)
    reference = _reference_normalized(frame.log_probs.astype(np.float64))
    experts, order, bigram = predictor._stats.experts(frame.position)
    bucket = 4 * min(order, 3) + 2 * int(bigram) + int(reference.max() >= np.log(0.1))
    weights = np.frombuffer(before[0], dtype=np.float32).reshape(16, 3)
    for j, expert in enumerate(experts):
        gate = 1 / (1 + math.exp(-float(weights[bucket, j])))
        reference[expert.ids] += gate * np.log((expert.increments + expert.uniform) / expert.uniform)
    reference = _reference_normalized(reference)
    if before[1]:
        counts = np.frombuffer(before[1], dtype=np.float32).reshape(4, 24, 2)
        surprisal = (-reference / np.log(2.0)).astype(np.float32)
        bins = np.clip(surprisal, 0, 23).astype(np.intp)
        hits = counts[bucket // 4, bins, 0].astype(np.float64)
        expected = counts[bucket // 4, bins, 1].astype(np.float64)
        reference += np.log1p(hits / 4.0) - np.log1p(expected / 4.0)
        reference = _reference_normalized(reference)
    np.testing.assert_allclose(prediction.log_probs, reference, atol=5e-12, rtol=1e-13)
    if before != predictor.control_snapshot() or prediction.log_probs.flags.writeable:
        raise AssertionError("scoring changed online controls or returned an unsealed prediction")
    return prediction


def audit_observation(predictor: OnlinePredictor, token: int, *, position: int, learn: bool = True) -> None:
    """Drive real observe and verify active-row updates from the sealed score."""
    before = predictor.control_snapshot()
    pending = predictor._pending
    if pending is None:
        raise ValueError("call score before auditing observation")
    predictor.observe(token, position=position, learn=learn)
    after = predictor.control_snapshot()
    if not learn:
        if before != after:
            raise AssertionError("label-free branch updated a trainable control")
        return

    if before[0]:
        expected = np.frombuffer(before[0], dtype=np.float32).copy().reshape(16, 3)
        for j, (ids, boosts) in enumerate(pending.features):
            weight = float(expected[pending.bucket, j])
            gate = 1 / (1 + math.exp(-weight))
            actual = float(boosts[ids == token].sum())
            mean = float(np.sum(np.exp(pending.prediction.log_probs[ids]) * boosts, dtype=np.float64))
            update = predictor.learning_rate * (actual - mean) * gate * (1.0 - gate)
            expected[pending.bucket, j] = min(8.0, max(-8.0, weight + update))
        if expected.tobytes() != after[0]:
            raise AssertionError("mixer logits did not follow the pre-score gradient update")
    if before[1]:
        expected = np.frombuffer(before[1], dtype=np.float32).copy().reshape(4, 24, 2)
        context = pending.bucket // 4
        expected[context, :, 1] = expected[context, :, 1].astype(np.float64) + pending.incoming_mass
        expected[context, int(pending.bins[token]), 0] += 1
        if expected.tobytes() != after[1]:
            raise AssertionError("SSE did not update expected mass and the observed symbol bin")


def assert_future_invariance(factory, first_tokens, second_tokens, first_frame, second_frame, *, through: int) -> None:
    """Compare full predictions and controls through the first changed symbol.

    Frame callbacks must pass through the production causal LM input provider.
    The target at ``through`` is scored only, and is never sent to observe.
    """
    if not 0 <= through < min(len(first_tokens), len(second_tokens)):
        raise ValueError("through must identify a target in both texts")
    if (
        tuple(first_tokens[:through]) != tuple(second_tokens[:through])
        or first_tokens[through] == second_tokens[through]
    ):
        raise ValueError("the shared prefix must end immediately before the changed target")
    first, second = factory(), factory()
    for position in range(through + 1):
        change = first.score(first_frame(position)), second.score(second_frame(position))
        if change[0].log_probs.tobytes() != change[1].log_probs.tobytes():
            raise AssertionError(f"future perturbation changed prediction at {position}")
        if first.control_snapshot() != second.control_snapshot():
            raise AssertionError(f"future perturbation changed online controls at {position}")
        if position < through:
            first.observe(first_tokens[position], position=position)
            second.observe(second_tokens[position], position=position)
    if first.fingerprint() != second.fingerprint():
        raise AssertionError("future perturbation changed the committed online state")


class _FrozenWeights(LogisticContextMixer):
    __slots__ = ()

    def observe(self, token, bucket, features, expected):
        pass


class _IgnoredWeights(LogisticContextMixer):
    __slots__ = ()

    def score(self, base_logp, experts, bucket):
        return tuple((expert.ids, np.log1p(expert.increments / expert.uniform)) for expert in experts)


class _FrozenSSE(SSECalibrator):
    __slots__ = ()

    def observe(self, context, target_bin, incoming_mass):
        pass


class _IgnoredSSE(SSECalibrator):
    __slots__ = ()

    def score(self, log_probs, context):
        return super().score(log_probs.copy(), context)


def run_negative_controls() -> dict[str, bool]:
    """Inject distinct failure modes into the real score/observe/index path."""
    logits = np.linspace(-1.0, 1.0, 11)
    frame = CausalFrame(0, -1, logits)

    def future_input():
        OnlinePredictor(11).score(CausalFrame(0, 0, logits))

    def premature_label():
        OnlinePredictor(11).observe(2, position=0)

    def candidate_only():
        OnlinePredictor(11).score(CausalFrame(0, -1, logits[[2, 5]]))

    def candidate_mask():
        masked = np.full_like(logits, -np.inf)
        masked[[2, 5]] = logits[[2, 5]]
        OnlinePredictor(11).score(CausalFrame(0, -1, masked))

    def finite_candidate_mask():
        masked = np.full_like(logits, -1000.0)
        masked[[2, 5]] = logits[[2, 5]]
        tampered = CausalFrame(0, -1, masked)
        OnlinePredictor(11).score(tampered)
        audit_full_vocabulary(tampered, logits)

    def hidden_transition():
        predictor = OnlinePredictor(11)
        predictor._stats.transitions[(2,)] = {7: (1, 1)}
        audit_prefix(predictor, [])

    def hidden_key():
        predictor = OnlinePredictor(11, "fixed_cache", hidden_size=2)
        predictor._neural.keys[0, 0] = 1.0
        audit_prefix(predictor, [])

    def over_budget():
        predictor = OnlinePredictor(11)
        predictor._sse._counts = np.zeros(2048, dtype=np.float32)
        audit_control_storage(predictor)

    def frozen_mixer():
        predictor = OnlinePredictor(11, "mixer")
        predictor._mixer = _FrozenWeights()
        predictor.score(frame)
        predictor.observe(2, position=0)
        predictor.score(CausalFrame(1, 0, logits))
        audit_observation(predictor, 2, position=1)

    def ignored_mixer():
        predictor = OnlinePredictor(11, "mixer")
        predictor._mixer = _IgnoredWeights()
        predictor.score(frame)
        predictor.observe(2, position=0)
        audit_mixer_score(predictor, CausalFrame(1, 0, logits))

    def frozen_sse():
        predictor = OnlinePredictor(11)
        predictor._sse = _FrozenSSE()
        predictor.score(frame)
        audit_observation(predictor, 2, position=0)

    def ignored_sse():
        predictor = OnlinePredictor(11)
        predictor._sse = _IgnoredSSE()
        predictor.score(frame)
        predictor.observe(2, position=0)
        audit_mixer_score(predictor, CausalFrame(1, 0, logits))

    faults = (
        (future_input, ValueError), (premature_label, RuntimeError), (candidate_only, ValueError),
        (candidate_mask, ValueError), (finite_candidate_mask, AssertionError),
        (hidden_transition, AssertionError), (hidden_key, AssertionError), (over_budget, AssertionError),
        (frozen_mixer, AssertionError), (ignored_mixer, AssertionError), (frozen_sse, AssertionError),
        (ignored_sse, AssertionError),
    )
    caught = {}
    for fault, expected_error in faults:
        try:
            fault()
        except expected_error:
            caught[fault.__name__] = True
        else:
            caught[fault.__name__] = False
    return caught
