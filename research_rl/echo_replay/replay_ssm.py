"""Single-threaded CPU ReplaySSM with a bounded input buffer and draft transactions.

The recurrence is S[t] = alpha[t] S[t-1] + v[t] k[t]^T, with one scalar
alpha per batch element and head. A checkpoint is the full state for an
accepted prefix. The following C slots hold alpha, k and v in time order.
"""

from dataclasses import dataclass, field
from operator import index
from time import perf_counter_ns

import numpy as np


CAPACITIES = (1, 4, 8, 16, 32)
LENGTHS = (64, 256)
SCENARIOS = ("ordinary", "zero_alpha", "consecutive_alpha_1e-4")
TOLERANCES = {np.dtype("float32"): 3e-6, np.dtype("float64"): 1e-12}


def right_to_left_products(alphas):
    """Return prod(alpha) and each input's exclusive suffix product on axis 0."""
    input_weights = np.empty_like(alphas)
    if len(alphas) == 0:
        return np.ones(alphas.shape[1:], dtype=alphas.dtype), input_weights
    input_weights[-1] = 1
    if len(alphas) > 1:
        np.multiply.accumulate(alphas[:0:-1], axis=0, out=input_weights[-2::-1])
    return input_weights[0] * alphas[0], input_weights


def _project(checkpoint, keys, values, query, checkpoint_weight, input_weights):
    base = np.einsum("bhvk,bhk->bhv", checkpoint, query, optimize=False)
    scores = np.einsum("lbhk,bhk->lbh", keys, query, optimize=False)
    updates = np.einsum("lbh,lbhv->bhv", input_weights * scores, values, optimize=False)
    return checkpoint_weight[..., None] * base + updates


def _reconstruct(checkpoint, keys, values, checkpoint_weight, input_weights):
    weighted_values = input_weights[..., None] * values
    updates = np.einsum("lbhv,lbhk->bhvk", weighted_values, keys, optimize=False)
    return checkpoint_weight[..., None, None] * checkpoint + updates


def project_output(checkpoint, alphas, keys, values, query):
    """Project a checkpoint and its buffered rank-one updates without constructing S."""
    return _project(checkpoint, keys, values, query, *right_to_left_products(alphas))


def reconstruct_state(checkpoint, alphas, keys, values):
    """Construct the full state represented by the checkpoint and inputs."""
    return _reconstruct(checkpoint, keys, values, *right_to_left_products(alphas))


@dataclass
class _Traffic:
    steps: int = 0
    update_reads: int = 0
    output_reads: int = 0
    snapshot_reads: int = 0
    buffer_appends: int = 0
    buffer_projection_slots: int = 0
    buffer_reconstruction_slots: int = 0
    buffer_reconstruction_alpha_slots: int = 0
    buffer_snapshot_slots: int = 0
    writes: list = field(default_factory=list)

    def report(self, state, buffer_slot_bytes=0, buffer_alpha_bytes=0):
        state_bytes = int(state.nbytes)
        return {
            "dtype": state.dtype.name,
            "steps": self.steps,
            "state_matrix_bytes": state_bytes,
            "state_read_events": {
                "output_projection": self.output_reads,
                "recurrent_update_or_checkpoint_reconstruction": self.update_reads,
                "diagnostic_snapshot": self.snapshot_reads,
            },
            "state_read_bytes": {
                "output_projection": self.output_reads * state_bytes,
                "recurrent_update_or_checkpoint_reconstruction": self.update_reads * state_bytes,
                "diagnostic_snapshot": self.snapshot_reads * state_bytes,
            },
            "state_write_events": len(self.writes),
            "state_write_bytes": len(self.writes) * state_bytes,
            "state_write_step_calls": [step for step, _, _ in self.writes],
            "state_write_accepted_positions": [position for _, position, _ in self.writes],
            "state_write_causes": [cause for _, _, cause in self.writes],
            "input_buffer_slot_bytes": buffer_slot_bytes,
            "input_buffer_alpha_bytes_per_slot": buffer_alpha_bytes,
            "input_buffer_slot_accesses": {
                "append_write": self.buffer_appends,
                "output_projection_read": self.buffer_projection_slots,
                "checkpoint_reconstruction_key_value_read": self.buffer_reconstruction_slots,
                "checkpoint_reconstruction_alpha_read": self.buffer_reconstruction_alpha_slots,
                "diagnostic_snapshot_read": self.buffer_snapshot_slots,
            },
            "input_buffer_bytes": {
                "append_write": self.buffer_appends * buffer_slot_bytes,
                "output_projection_read": self.buffer_projection_slots * buffer_slot_bytes,
                "checkpoint_reconstruction_key_value_read": (
                    self.buffer_reconstruction_slots * (buffer_slot_bytes - buffer_alpha_bytes)
                ),
                "checkpoint_reconstruction_alpha_read": self.buffer_reconstruction_alpha_slots * buffer_alpha_bytes,
                "diagnostic_snapshot_read": self.buffer_snapshot_slots * buffer_slot_bytes,
            },
        }


class EagerSSM:
    """Eager recurrence with a persistent state write on every step."""

    def __init__(self, initial_state):
        if initial_state.ndim != 4 or initial_state.dtype not in TOLERANCES:
            raise ValueError("initial_state must be a float32 or float64 array of shape (B,H,V,K)")
        self._state = initial_state.copy()
        self._traffic = _Traffic()

    def _validate_token(self, alpha, key, value, query):
        batch, heads, value_width, key_width = self._state.shape
        expected_shapes = ((batch, heads), (batch, heads, key_width),
                           (batch, heads, value_width), (batch, heads, key_width))
        for array, shape in zip((alpha, key, value, query), expected_shapes):
            if array.shape != shape or array.dtype != self._state.dtype:
                raise ValueError("token shapes and dtypes must match the state")

    def step(self, alpha, key, value, query):
        self._validate_token(alpha, key, value, query)
        self._state = alpha[..., None, None] * self._state + value[..., :, None] * key[..., None, :]
        traffic = self._traffic
        traffic.steps += 1
        traffic.update_reads += 1
        traffic.writes.append((traffic.steps, traffic.steps, "eager_step"))
        output = np.einsum("bhvk,bhk->bhv", self._state, query, optimize=False)
        traffic.output_reads += 1
        return output

    def materialize_state(self):
        """Read out the state for evaluation without writing a persistent state."""
        self._traffic.snapshot_reads += 1
        return self._state.copy()

    def traffic_report(self):
        return self._traffic.report(self._state)


class ReplaySSM(EagerSSM):
    """Replay over accepted inputs and, when present, a bounded draft suffix.

    A regular step accepts its token immediately. A tentative step opens or
    extends a draft and can fill the last slot without overwriting the
    checkpoint. Only explicit acceptance can commit a block containing draft
    tokens. Rollback keeps a prefix of the draft, including an empty prefix,
    and leaves it open for replacements or acceptance.
    """

    def __init__(self, initial_state, capacity):
        capacity = index(capacity)
        if capacity < 1:
            raise ValueError("capacity must be positive")
        super().__init__(initial_state)
        self.capacity = capacity
        batch, heads, value_width, key_width = initial_state.shape
        shape = (capacity, batch, heads)
        self._alphas = np.empty(shape, dtype=initial_state.dtype)
        self._keys = np.empty((*shape, key_width), dtype=initial_state.dtype)
        self._values = np.empty((*shape, value_width), dtype=initial_state.dtype)
        self._alpha_bytes = self._alphas[0].nbytes
        self._slot_bytes = self._alpha_bytes + self._keys[0].nbytes + self._values[0].nbytes
        self._count = 0
        self._draft_start = None
        self._checkpoint_position = 0

    @property
    def checkpoint_position(self):
        return self._checkpoint_position

    @property
    def visible_position(self):
        return self._checkpoint_position + self._count

    @property
    def accepted_position(self):
        count = self._count if self._draft_start is None else self._draft_start
        return self._checkpoint_position + count

    def _active_inputs(self):
        return self._alphas[:self._count], self._keys[:self._count], self._values[:self._count]

    def _commit(self, cause, inputs, weights):
        _, keys, values = inputs
        self._state = _reconstruct(self._state, keys, values, *weights)
        self._checkpoint_position += self.capacity
        self._count = 0
        traffic = self._traffic
        traffic.update_reads += 1
        traffic.buffer_reconstruction_slots += len(keys)
        traffic.writes.append((traffic.steps, self._checkpoint_position, cause))

    def step(self, alpha, key, value, query, *, tentative=False):
        if self._draft_start is not None and not tentative:
            raise RuntimeError("accept the draft before appending confirmed tokens")
        if self._count == self.capacity:
            raise BufferError("accept or shorten the full draft before appending")
        self._validate_token(alpha, key, value, query)
        if tentative and self._draft_start is None:
            self._draft_start = self._count
        self._alphas[self._count] = alpha
        self._keys[self._count] = key
        self._values[self._count] = value
        self._count += 1
        traffic = self._traffic
        traffic.steps += 1
        traffic.buffer_appends += 1

        inputs = self._active_inputs()
        alphas, keys, values = inputs
        weights = right_to_left_products(alphas)
        output = _project(self._state, keys, values, query, *weights)
        traffic.output_reads += 1
        traffic.buffer_projection_slots += len(alphas)
        if self._count == self.capacity and self._draft_start is None:
            self._commit("full_confirmed_step", inputs, weights)
        return output

    def rollback(self, keep):
        """Keep the first `keep` tentative tokens and drop the rest in O(1)."""
        keep = index(keep)
        if self._draft_start is None:
            raise RuntimeError("rollback requires an open draft")
        if not 0 <= keep <= self._count - self._draft_start:
            raise ValueError("rollback is restricted to the active draft")
        # Subsequent reads slice at _count. Appends overwrite discarded slots.
        self._count = self._draft_start + keep

    def accept_draft(self):
        """Confirm the surviving draft prefix and commit only if the block is full."""
        if self._draft_start is None:
            raise RuntimeError("acceptance requires an open draft")
        if self._count == self.capacity:
            inputs = self._active_inputs()
            alphas = inputs[0]
            weights = right_to_left_products(alphas)
            self._traffic.buffer_reconstruction_alpha_slots += len(alphas)
            self._commit("full_draft_acceptance", inputs, weights)
        self._draft_start = None

    def materialize_state(self):
        self._traffic.snapshot_reads += 1
        if not self._count:
            return self._state.copy()
        alphas, keys, values = self._active_inputs()
        self._traffic.buffer_snapshot_slots += len(alphas)
        return reconstruct_state(self._state, alphas, keys, values)

    def traffic_report(self):
        report = self._traffic.report(self._state, self._slot_bytes, self._alpha_bytes)
        report["input_buffer_allocated_bytes"] = self.capacity * self._slot_bytes
        return report


def _inputs(seed, steps, dtype, scenario="ordinary", *, batch=2, heads=3, key_width=5, value_width=7):
    rng = np.random.default_rng(seed)
    shape = (steps, batch, heads)
    alpha = rng.uniform(0.35, 0.98, size=shape).astype(dtype)
    if scenario == "zero_alpha":
        alpha[::5] = 0
        alpha[2::5, :, 0] = 0
    elif scenario == "consecutive_alpha_1e-4":
        alpha[:] = 1e-4
    key = rng.normal(0, 1 / np.sqrt(key_width), size=(*shape, key_width)).astype(dtype)
    value = rng.normal(0, 1, size=(*shape, value_width)).astype(dtype)
    query = rng.normal(0, 1, size=(*shape, key_width)).astype(dtype)
    state = rng.normal(0, 0.125, size=(batch, heads, value_width, key_width)).astype(dtype)
    return state, list(zip(alpha, key, value, query))


def _error(actual, expected):
    tolerance = TOLERANCES[expected.dtype]
    shape_matches = actual.shape == expected.shape
    dtype_matches = actual.dtype == expected.dtype
    actual_nan = int(np.count_nonzero(np.isnan(actual)))
    expected_nan = int(np.count_nonzero(np.isnan(expected)))
    actual_inf = int(np.count_nonzero(np.isinf(actual)))
    expected_inf = int(np.count_nonzero(np.isinf(expected)))
    finite = not any((actual_nan, expected_nan, actual_inf, expected_inf))
    max_absolute = max_relative = None
    if finite and shape_matches:
        # Evaluate error in FP64 even for FP32 recurrence results.
        reference = expected.astype(np.float64, copy=False)
        with np.errstate(over="ignore", invalid="ignore"):
            error = np.abs(actual.astype(np.float64, copy=False) - reference)
            max_absolute = float(error.max())
            max_relative = float((error / np.maximum(np.abs(reference), 1.0)).max())
        if not np.isfinite(max_absolute):
            max_absolute = max_relative = None
    return {
        "elements": int(expected.size),
        "shape_matches": shape_matches,
        "dtype_matches": dtype_matches,
        "max_absolute_error": max_absolute,
        "max_relative_error": max_relative,
        "actual_nan": actual_nan,
        "reference_nan": expected_nan,
        "actual_inf": actual_inf,
        "reference_inf": expected_inf,
        "passed": dtype_matches and max_relative is not None and max_relative <= tolerance,
    }


def _raises(expected, operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except expected:
        return True
    return False


def audit_rollback(seed=0, *, capacity=4, dtype=np.float64, replay_factory=ReplaySSM):
    """Check the production draft API against independently stepped eager branches."""
    initial, tokens = _inputs(seed, 5 * capacity + 2, dtype)
    tokens = iter(tokens)
    replay = replay_factory(initial, capacity)
    eager = EagerSSM(initial)
    actual_outputs, expected_outputs = [], []
    actual_states, expected_states = [], []

    def advance(*, tentative=False):
        token = next(tokens)
        actual_outputs.append(replay.step(*token, tentative=tentative))
        expected_outputs.append(eager.step(*token))
        return token

    def snapshot():
        actual_states.append(replay.materialize_state())
        expected_states.append(eager.materialize_state())

    for _ in range(capacity):
        advance()
    checkpoint = eager.materialize_state()
    snapshot()
    no_draft_rejected = _raises(RuntimeError, replay.rollback, 0)

    for _ in range(capacity):
        draft_token = advance(tentative=True)
    frozen_exactly_full = (replay.checkpoint_position == replay.accepted_position == capacity
                           and replay.visible_position == 2 * capacity
                           and replay.traffic_report()["state_write_events"] == 1)
    snapshot()
    overflow_rejected = _raises(BufferError, replay.step, *draft_token, tentative=True)
    confirmed_append_rejected = _raises(RuntimeError, replay.step, *draft_token)
    replay.rollback(0)
    eager = EagerSSM(checkpoint)
    discarded_entire_draft = replay.visible_position == replay.accepted_position == capacity
    snapshot()
    replay.rollback(0)
    empty_draft_rollback_is_idempotent = replay.visible_position == replay.accepted_position == capacity
    snapshot()

    for _ in range(capacity - 1):
        advance(tentative=True)
    retained_state = eager.materialize_state()
    discarded_token = advance(tentative=True)
    replay.rollback(capacity - 1)
    eager = EagerSSM(retained_state)
    kept_partial_draft = (replay.accepted_position == capacity
                          and replay.visible_position == 2 * capacity - 1)
    snapshot()
    replay.accept_draft()
    partial_acceptance_deferred = (replay.checkpoint_position == capacity
                                   and replay.accepted_position == 2 * capacity - 1)
    replacement_token = advance()
    replacement_differs = any(not np.array_equal(left, right)
                              for left, right in zip(discarded_token, replacement_token))
    snapshot()

    for _ in range(capacity - 1):
        advance()
    advance(tentative=True)
    crossed_boundary_rejected = _raises(ValueError, replay.rollback, 2)
    replay.rollback(1)
    retained_full_draft_frozen = (replay.checkpoint_position == 2 * capacity
                                  and replay.accepted_position == 3 * capacity - 1
                                  and replay.visible_position == 3 * capacity)
    snapshot()
    replay.accept_draft()
    full_acceptance_committed = replay.checkpoint_position == replay.accepted_position == 3 * capacity
    accepted_rollback_rejected = _raises(RuntimeError, replay.rollback, 0)
    snapshot()

    # Discard a one-token draft, then observe an unfinished confirmed tail.
    checkpoint = eager.materialize_state()
    advance(tentative=True)
    replay.rollback(0)
    replay.accept_draft()
    eager = EagerSSM(checkpoint)
    advance()
    snapshot()

    traffic = replay.traffic_report()
    expected_step_calls = [capacity, 3 * capacity + 1, 4 * capacity + 1]
    expected_positions = list(range(capacity, 3 * capacity + 1, capacity))
    expected_causes = ["full_confirmed_step", "full_confirmed_step", "full_draft_acceptance"]
    if capacity == 1:
        expected_step_calls.append(7)
        expected_positions.append(4)
        expected_causes.append("full_confirmed_step")
    write_schedule = (traffic["steps"] == 4 * capacity + 3
                      and traffic["state_write_step_calls"] == expected_step_calls
                      and traffic["state_write_accepted_positions"] == expected_positions
                      and traffic["state_write_causes"] == expected_causes
                      and traffic["input_buffer_slot_accesses"]["checkpoint_reconstruction_alpha_read"] == capacity)
    checks = {
        "no_draft_rollback_rejected": no_draft_rejected,
        "full_tentative_buffer_frozen": frozen_exactly_full,
        "overflow_rejected": overflow_rejected,
        "confirmed_append_rejected_during_draft": confirmed_append_rejected,
        "discard_entire_draft": discarded_entire_draft,
        "empty_draft_rollback_is_idempotent": empty_draft_rollback_is_idempotent,
        "keep_draft_prefix": kept_partial_draft,
        "partial_acceptance_deferred": partial_acceptance_deferred,
        "replacement_is_new": replacement_differs,
        "cross_confirmed_boundary_rejected": crossed_boundary_rejected,
        "keep_full_draft_does_not_commit": retained_full_draft_frozen,
        "full_acceptance_commits": full_acceptance_committed,
        "accepted_checkpoint_rollback_rejected": accepted_rollback_rejected,
        "write_schedule": write_schedule,
    }
    outputs = _error(np.stack(actual_outputs), np.stack(expected_outputs))
    states = _error(np.stack(actual_states), np.stack(expected_states))
    return {
        "seed": int(seed), "capacity": int(capacity), "dtype": np.dtype(dtype).name,
        "checks": checks, "outputs": outputs, "states": states, "traffic": traffic,
        "passed": all(checks.values()) and outputs["passed"] and states["passed"],
    }


class _ReversedTokensReplay(ReplaySSM):
    """Negative control: reverse the active token view used by production step and commit."""

    def _active_inputs(self):
        alphas, keys, values = super()._active_inputs()
        return alphas[::-1], keys[::-1], values[::-1]


def _correctness(seeds, quick):
    capacities = (1, 4) if quick else CAPACITIES
    lengths = (12,) if quick else LENGTHS
    rows = []
    for seed in seeds:
        for dtype in TOLERANCES:
            for length in lengths:
                for scenario in SCENARIOS:
                    initial, tokens = _inputs(seed, length, dtype, scenario)
                    eager = EagerSSM(initial)
                    expected = np.stack([eager.step(*token) for token in tokens])
                    expected_state = eager.materialize_state()
                    eager_traffic = eager.traffic_report()
                    for capacity in capacities:
                        replay = ReplaySSM(initial, capacity)
                        actual = np.stack([replay.step(*token) for token in tokens])
                        state = replay.materialize_state()
                        rows.append({
                            "seed": seed, "dtype": dtype.name, "length": length, "capacity": capacity,
                            "scenario": scenario, "outputs": _error(actual, expected),
                            "final_state": _error(state, expected_state), "eager_traffic": eager_traffic,
                            "replay_traffic": replay.traffic_report(),
                        })
    return rows


def _quantiles(samples):
    if not samples:
        return {"samples": 0, "p50_us": None, "p95_us": None}
    p50, p95 = np.percentile(samples, (50, 95))
    return {"samples": len(samples), "p50_us": float(p50 / 1000), "p95_us": float(p95 / 1000)}


def _time_run(engine, tokens):
    outputs = np.empty((len(tokens), *tokens[0][2].shape), dtype=tokens[0][2].dtype)
    step_ns = [0] * len(tokens)
    start = perf_counter_ns()
    for position, token in enumerate(tokens):
        step_start = perf_counter_ns()
        outputs[position] = engine.step(*token)
        step_ns[position] = perf_counter_ns() - step_start
    run_ns = perf_counter_ns() - start
    timed_traffic = engine.traffic_report()
    state = engine.materialize_state()
    return outputs, state, step_ns, run_ns, timed_traffic


def _fused_theory(timed_steps, capacity, state_bytes):
    return {
        "assumptions": "Initial empty buffer, accepted tokens only, one matrix read per step; fused output and update at full checkpoints.",
        "eager": {"read_bytes": timed_steps * state_bytes, "write_bytes": timed_steps * state_bytes},
        "replay": {"read_bytes": timed_steps * state_bytes, "write_bytes": (timed_steps // capacity) * state_bytes},
    }


def _performance(seeds, quick):
    batches = (1, 16) if quick else (1, 16, 64)
    capacities = (1, 4) if quick else (1, 4, 8, 16)
    timed_steps, repeats = (16, 2) if quick else (48, 3)
    heads, width = 4, 16
    rows = []
    for dtype in TOLERANCES:
        for batch in batches:
            for capacity in capacities:
                timings = {method: {"steps": [], "runs": [], "traffic": None} for method in ("eager", "replay")}
                comparisons = []
                traffic_reproduced = True
                for seed in seeds:
                    initial, tokens = _inputs(seed, timed_steps, dtype, batch=batch, heads=heads,
                                              key_width=width, value_width=width)

                    def create_engines():
                        return {"eager": EagerSSM(initial), "replay": ReplaySSM(initial, capacity)}

                    for engine in create_engines().values():
                        for token in tokens:
                            engine.step(*token)
                    for repeat in range(repeats):
                        engines = create_engines()
                        order = ("eager", "replay") if repeat % 2 == 0 else ("replay", "eager")
                        results = {method: _time_run(engines[method], tokens) for method in order}
                        eager, replay = results["eager"], results["replay"]
                        comparisons.append({"seed": seed, "repeat": repeat,
                                            "outputs": _error(replay[0], eager[0]),
                                            "final_state": _error(replay[1], eager[1])})
                        for method, (_, _, step_ns, run_ns, traffic) in results.items():
                            timing = timings[method]
                            timing["steps"].extend(step_ns)
                            timing["runs"].append(run_ns)
                            if timing["traffic"] is None:
                                timing["traffic"] = traffic
                            traffic_reproduced &= traffic == timing["traffic"]
                methods = {}
                for method, timing in timings.items():
                    run_step_ns = [run_ns / timed_steps for run_ns in timing["runs"]]
                    write_steps = set(timing["traffic"]["state_write_step_calls"])
                    step_ns_by_write = {True: [], False: []}
                    for offset, sample in enumerate(timing["steps"]):
                        wrote_state = offset % timed_steps + 1 in write_steps
                        step_ns_by_write[wrote_state].append(sample)
                    methods[method] = {
                        "step_wall_clock": _quantiles(timing["steps"]),
                        "step_wall_clock_by_state_write": {
                            "with_state_write": _quantiles(step_ns_by_write[True]),
                            "without_state_write": _quantiles(step_ns_by_write[False]),
                        },
                        "run_wall_clock": _quantiles(timing["runs"]),
                        "median_throughput_tokens_per_second": float(batch * 1e9 / np.median(run_step_ns)),
                        "traffic_per_timed_repeat": timing["traffic"],
                    }
                rows.append({
                    "dtype": dtype.name, "batch": batch, "capacity": capacity, "heads": heads,
                    "key_width": width, "value_width": width, "timed_steps_per_repeat": timed_steps,
                    "timed_repeats_per_seed": repeats, "warmup_steps_per_seed_and_method": timed_steps,
                    "methods": methods, "comparisons": comparisons, "traffic_reproduced": traffic_reproduced,
                    "fused_state_io_theory_per_timed_repeat": _fused_theory(timed_steps, capacity, initial.nbytes),
                    "replay_over_eager_throughput": methods["replay"]["median_throughput_tokens_per_second"]
                    / methods["eager"]["median_throughput_tokens_per_second"],
                })
    return rows


def _traffic_matches_accepted_steps(eager, replay, length, capacity):
    full_blocks, tail = divmod(length, capacity)
    expected_writes = list(range(capacity, length + 1, capacity))
    expected_projection_slots = full_blocks * capacity * (capacity + 1) // 2 + tail * (tail + 1) // 2
    return (
        eager["steps"] == replay["steps"] == length
        and eager["state_write_step_calls"] == list(range(1, length + 1))
        and replay["state_write_step_calls"] == expected_writes
        and replay["state_write_accepted_positions"] == expected_writes
        and replay["state_write_bytes"] == full_blocks * replay["state_matrix_bytes"]
        and eager["state_write_bytes"] == length * eager["state_matrix_bytes"]
        and eager["state_read_events"]["output_projection"] == replay["state_read_events"]["output_projection"] == length
        and eager["state_read_events"]["recurrent_update_or_checkpoint_reconstruction"] == length
        and replay["state_read_events"]["recurrent_update_or_checkpoint_reconstruction"] == full_blocks
        and replay["input_buffer_slot_accesses"]["append_write"] == length
        and replay["input_buffer_slot_accesses"]["output_projection_read"] == expected_projection_slots
        and replay["input_buffer_slot_accesses"]["checkpoint_reconstruction_key_value_read"] == full_blocks * capacity
        and replay["input_buffer_slot_accesses"]["checkpoint_reconstruction_alpha_read"] == 0
    )


def run_replay(seeds=(0, 1, 2), device="cpu", *, quick=False):
    """Run ReplaySSM accuracy, rollback, and timing grids and return strict JSON data."""
    start = perf_counter_ns()
    if str(device) != "cpu":
        raise ValueError("ReplaySSM benchmark supports CPU only")
    seeds = tuple(index(seed) for seed in seeds)
    if not seeds:
        raise ValueError("seeds cannot be empty")
    correctness = _correctness(seeds, quick)
    rollbacks = [audit_rollback(seed, capacity=capacity, dtype=dtype)
                 for seed in seeds for dtype in TOLERANCES for capacity in ((1, 4) if quick else CAPACITIES)]
    negative = audit_rollback(seeds[0], replay_factory=_ReversedTokensReplay)
    negative_detected = (
        not negative["passed"] and all(negative["checks"].values())
        and any(negative[key]["max_relative_error"] is not None and not negative[key]["passed"]
                for key in ("outputs", "states"))
    )
    performance = _performance(seeds, quick)
    gates = {
        "all_outputs_match_eager": all(row["outputs"]["passed"] for row in correctness),
        "all_final_states_match_eager": all(row["final_state"]["passed"] for row in correctness),
        "accepted_only_state_io_matches_events": all(
            _traffic_matches_accepted_steps(row["eager_traffic"], row["replay_traffic"], row["length"], row["capacity"])
            for row in correctness
        ),
        "rollback_matches_independent_eager_branches": all(row["passed"] for row in rollbacks),
        "wrong_order_negative_control_detected": negative_detected,
        "timed_outputs_and_final_states_match_eager": all(
            comparison["outputs"]["passed"] and comparison["final_state"]["passed"]
            for row in performance for comparison in row["comparisons"]
        ),
        "timed_step_and_traffic_counts_verified": all(
            row["traffic_reproduced"] and _traffic_matches_accepted_steps(
                row["methods"]["eager"]["traffic_per_timed_repeat"],
                row["methods"]["replay"]["traffic_per_timed_repeat"],
                row["timed_steps_per_repeat"], row["capacity"],
            ) and all(
                method["step_wall_clock"]["samples"] == len(seeds) * row["timed_repeats_per_seed"] * row["timed_steps_per_repeat"]
                and method["run_wall_clock"]["samples"] == len(seeds) * row["timed_repeats_per_seed"]
                and method["traffic_per_timed_repeat"]["state_read_events"]["diagnostic_snapshot"] == 0
                for method in row["methods"].values()
            ) for row in performance
        ),
    }
    summary = {
        "correctness_cases": len(correctness), "rollback_cases": len(rollbacks), "performance_cases": len(performance),
        "worst_correctness_errors_by_dtype": {
            dtype.name: {
                target: {
                    metric: max((row[target][metric] for row in correctness
                                 if row["dtype"] == dtype.name and row[target][metric] is not None), default=None)
                    for metric in ("max_absolute_error", "max_relative_error")
                } for target in ("outputs", "final_state")
            } for dtype in TOLERANCES
        },
        "minimum_replay_over_eager_throughput": min(row["replay_over_eager_throughput"] for row in performance),
        "maximum_replay_over_eager_throughput": max(row["replay_over_eager_throughput"] for row in performance),
    }
    return {
        "seeds": list(seeds), "device": "cpu", "quick": bool(quick), "gates": gates,
        "methods": {
            "eager": {"state_update": "Every accepted step updates the full state and then projects it."},
            "replay": {
                "state_update": "Project checkpoint and rank-one inputs. Reconstruct the full state only upon accepting a full buffer.",
                "buffer": "Fixed C slots store alpha, k, v. Rolling back shortens the live view; replacements overwrite old slots.",
                "rollback": "keep is the number of surviving tentative tokens. Rollback never commits. Full drafts block further steps pending rollback or explicit acceptance. Accepted tokens cannot be rolled back.",
            },
        },
        "error_definition": {
            "relative_denominator": "max(abs(eager element), atol / rtol)",
            "gate": "No NaN or infinity; maximum relative error <= rtol (equivalently abs(error) <= max(atol, rtol * abs(eager)) for each element).",
            "tolerances": {dtype.name: {"atol": value, "rtol": value} for dtype, value in TOLERANCES.items()},
        },
        "scenarios": {
            "ordinary": "Independent alpha per step, batch entry and head, uniformly drawn from [0.35, 0.98).",
            "zero_alpha": "Ordinary alphas with exact zeros on every fifth step and additional zeros on head zero.",
            "consecutive_alpha_1e-4": "Every alpha is the dtype representation of 1e-4, so long FP32 suffix products can underflow.",
        },
        "traffic_definition": {
            "scope": "Event-instrumented logical tensor payload bytes. Output projection, recurrence reads, actual persistent writes, and diagnostic reads are listed separately.",
            "buffer": "Each active alpha/key/value payload is counted once per output and diagnostic snapshot. Checkpoint reconstruction rereads key and value. Explicit full-draft acceptance also rereads alpha, while a confirmed step reuses its projection weights. All appends, including draft appends, write alpha, key and value.",
            "excluded": "Process initialization, temporary NumPy arrays, internal kernel passes, output arrays, allocator traffic, cache behavior and physical memory-controller counters.",
            "theory": "Fused one-read-per-step state I/O model tabulated separately from the measured program events. Replay checkpoint reconstruction adds a matrix read in this implementation.",
        },
        "correctness": correctness, "rollback": rollbacks,
        "negative_control": {"mutation": "reverse_active_tokens", "detected": negative_detected, "audit": negative},
        "performance": performance, "summary": summary,
        "wall_clock": {
            "elapsed_seconds": (perf_counter_ns() - start) / 1e9,
            "timer": "perf_counter_ns",
            "execution": "Single caller thread with synchronous NumPy elementwise and einsum(optimize=False) kernels, no BLAS contraction dispatch.",
            "warmup": "One full sequence per seed and method before timed repeats, on an independent engine and excluded from timing samples.",
            "step_scope": "Token validation, NumPy kernel calls and internal temporaries, traffic event accounting, and writing synchronized outputs into a preallocated array.",
            "run_scope": "Timed decoding loop including per-step timers, excluding setup, warmup, terminal-state diagnostics, traffic serialization, error comparisons and percentile statistics.",
            "elapsed_scope": "This function's full accuracy, rollback, and timing work, including fixture allocation and statistics. Caller imports and JSON encoding are outside this wall clock.",
        },
    }
