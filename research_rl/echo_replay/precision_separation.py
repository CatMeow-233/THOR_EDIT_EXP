"""Precision separation in a synthetic rank-one SSM, with audited wire formats."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from operator import index
from time import perf_counter
from typing import Any

import numpy as np

from .replay_ssm import project_output, reconstruct_state

_FP32 = "fp32"
_FP16 = "fp16"
_FP4 = "fp4_e2m1"
_FP8 = "fp8_e4m3fn"
_SCENARIOS = ("multihead_associative_tracking", "heavy_tail_outlier_channel")
_WINDOWS = {"checkpoint_replay": 8, "per_token_ablation": 1}
_HEADS, _CLASSES, _KEYS = 3, 6, 7
_VALUES = _CLASSES + 1
_SHAPE = (_HEADS, _VALUES, _KEYS)
_ELEMENTS = _HEADS * _VALUES * _KEYS
_INPUT_BYTES = _HEADS * (1 + _KEYS + _VALUES) * np.dtype(np.float32).itemsize
_FP4_LEVELS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
_FP8_LEVELS = np.array(
    [mantissa * 2**-9 if exponent == 0 else (1 + mantissa / 8) * 2 ** (exponent - 7)
     for exponent, mantissa in (divmod(code, 8) for code in range(127))],
    dtype=np.float32,
)
_CODEBOOKS = {_FP4: (_FP4_LEVELS, 8), _FP8: (_FP8_LEVELS, 128)}
_DTYPES = {_FP32: np.dtype(np.float32), _FP16: np.dtype(np.float16)}
_EVENTS = (
    "recurrence_read", "recurrence_write", "output_state_read", "output_copy_write",
    "recent_input_read", "recent_input_write",
)


@dataclass(frozen=True)
class _Method:
    recurrence: str
    output: str
    rounding: str = "rtn"

    @property
    def separate(self) -> bool:
        return self.recurrence != self.output


_METHODS = {
    "fp32_ref": _Method(_FP32, _FP32),
    "shared_fp16": _Method(_FP16, _FP16),
    "shared_fp4_rtn": _Method(_FP4, _FP4),
    "shared_fp4_sr": _Method(_FP4, _FP4, "sr"),
    "fp8_read_fp16_state": _Method(_FP16, _FP8),
    "fp4_read_fp16_state_sr": _Method(_FP16, _FP4, "sr"),
    "fp4_read_fp16_state_rtn": _Method(_FP16, _FP4),
}


@dataclass(frozen=True)
class _Packed:
    format: str
    payload: bytes
    scales: bytes


_Storage = np.ndarray | _Packed


class _AuditError(RuntimeError):
    pass


def _layout(format_: str) -> dict[str, int]:
    if format_ in _CODEBOOKS:
        bits = 4 if format_ == _FP4 else 8
        payload = (_ELEMENTS * bits + 7) // 8
        scales = _HEADS * np.dtype("<f4").itemsize
    else:
        bits = _DTYPES[format_].itemsize * 8
        payload, scales = _ELEMENTS * bits // 8, 0
    return {
        "bits_per_element": bits, "elements": _ELEMENTS, "payload_bytes": payload,
        "scale_bytes": scales, "padding_bits": payload * 8 - _ELEMENTS * bits,
        "total_bytes": payload + scales,
    }


_LAYOUTS = {fmt: _layout(fmt) for fmt in (_FP32, _FP16, _FP4, _FP8)}


def _scale(value: np.ndarray, levels: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(value), axis=(1, 2)) / levels[-1]
    return np.where(scale > 0, scale, np.float32(1))


def _scaled(value: np.ndarray, levels: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.minimum(np.abs(value) / scale[:, None, None], levels[-1])


def _encode(value: np.ndarray, format_: str, draws: np.ndarray | None) -> _Storage:
    if format_ in _DTYPES:
        return value.astype(_DTYPES[format_])
    levels, sign_bit = _CODEBOOKS[format_]
    scale = _scale(value, levels)
    magnitude = _scaled(value, levels, scale)
    upper = np.searchsorted(levels, magnitude, side="right").clip(1, len(levels) - 1)
    lower = upper - 1
    offset = magnitude - levels[lower]
    width = levels[upper] - levels[lower]
    if draws is None:
        twice_offset = 2 * offset
        round_up = (twice_offset > width) | ((twice_offset == width) & (upper % 2 == 0))
    else:
        round_up = draws < offset / width
    codes = (lower + round_up + np.signbit(value) * sign_bit).astype(np.uint8).ravel()
    if format_ == _FP4:
        packed = codes[::2].copy()
        packed[:codes.size // 2] |= codes[1::2] << 4
        codes = packed
    return _Packed(format_, codes.tobytes(), scale.astype("<f4", copy=False).tobytes())


def _check_storage(storage: _Storage, format_: str, entrance: str) -> int:
    layout = _LAYOUTS[format_]
    if format_ in _DTYPES:
        if not isinstance(storage, np.ndarray) or storage.dtype != _DTYPES[format_] or (
            storage.shape != _SHAPE or not storage.flags.c_contiguous
        ):
            raise _AuditError(f"{entrance}: expected {format_} state array")
        return storage.nbytes
    if (
        not isinstance(storage, _Packed)
        or storage.format != format_
        or type(storage.payload) is not bytes
        or type(storage.scales) is not bytes
        or len(storage.payload) != layout["payload_bytes"]
        or len(storage.scales) != layout["scale_bytes"]
    ):
        raise _AuditError(f"{entrance}: expected physical {format_} payload and scale bytes")
    if format_ == _FP4 and layout["padding_bits"] and storage.payload[-1] >> 4:
        raise _AuditError(f"{entrance}: nonzero FP4 padding")
    return len(storage.payload) + len(storage.scales)


def _unpack(storage: _Packed) -> tuple[np.ndarray, np.ndarray]:
    codes = np.frombuffer(storage.payload, dtype=np.uint8)
    if storage.format == _FP4:
        unpacked = np.empty(codes.size * 2, dtype=np.uint8)
        unpacked[::2] = codes & 15
        unpacked[1::2] = codes >> 4
        codes = unpacked[:_ELEMENTS]
    return codes.reshape(_SHAPE), np.frombuffer(storage.scales, dtype="<f4")


def _decode(storage: _Storage) -> np.ndarray:
    if isinstance(storage, np.ndarray):
        return storage.astype(np.float32)
    levels, sign_bit = _CODEBOOKS[storage.format]
    codes, scales = _unpack(storage)
    magnitude_code = codes & (sign_bit - 1)
    if storage.format == _FP8 and np.any(magnitude_code == 127):
        raise _AuditError("read: reserved E4M3FN NaN code")
    signed = np.copysign(levels[magnitude_code], np.where(codes & sign_bit, -1, 1).astype(np.float32))
    return signed * scales[:, None, None]


def _audit_rounding(
    value: np.ndarray, storage: _Packed, draws: np.ndarray | None,
) -> int:
    """Validate the emitted code locally against its neighbours and the actual uniforms."""
    levels, sign_bit = _CODEBOOKS[storage.format]
    codes, scales = _unpack(storage)
    expected_scales = _scale(value, levels)
    if not np.all(np.isfinite(scales) & (scales > 0)) or not np.array_equal(scales, expected_scales):
        raise _AuditError("encode: invalid quantization scales")
    indices = codes & (sign_bit - 1)
    if np.any(indices >= len(levels)) or not np.array_equal((codes & sign_bit) != 0, np.signbit(value)):
        raise _AuditError("encode: invalid format codes")
    normalized = _scaled(value, levels, scales)
    chosen = levels[indices]
    below = normalized < chosen
    above = normalized > chosen
    left = levels[np.maximum(indices.astype(np.int16) - 1, 0)]
    right = levels[np.minimum(indices.astype(np.int16) + 1, len(levels) - 1)]
    offgrid = below | above
    neighbour_ok = (~below | (normalized > left)) & (~above | (normalized < right))
    if draws is not None:
        start = np.where(below, left, chosen)
        width = np.where(below, chosen - left, right - chosen)
        probability = (normalized - start) / np.where(offgrid, width, np.float32(1))
        choice_ok = (~below | (draws < probability)) & (~above | (draws >= probability))
    else:
        midpoint_distance = np.where(below, chosen - left, right - chosen)
        twice_distance = 2 * np.abs(normalized - chosen)
        choice_ok = (~offgrid | (twice_distance < midpoint_distance) |
                     ((twice_distance == midpoint_distance) & (indices % 2 == 0)))
    if not np.all(neighbour_ok & choice_ok):
        mode = "stochastic" if draws is not None else "nearest-even"
        raise _AuditError(f"encode: actual {storage.format} codes violate {mode} rounding")
    return int(np.count_nonzero(offgrid))


class _Ledger:
    def __init__(self, seed: int, scenario: int, window: int, injection: str = "") -> None:
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, scenario, window, 0xE2001]))
        self.injection = injection
        self.current = [0] * len(_EVENTS)
        self.steps: list[list[int]] = []
        self.encode_counts = dict.fromkeys(_CODEBOOKS, 0)
        self.decode_counts = dict.fromkeys(_CODEBOOKS, 0)
        self.sr_offgrid = 0
        self.packed_trace = hashlib.sha256()

    def write(self, value: np.ndarray, format_: str, rounding: str, channel: int) -> _Storage:
        if not np.all(np.isfinite(value)):
            raise _AuditError("encode: non-finite accumulation")
        draws = self.rng.random(_SHAPE, dtype=np.float32) if rounding == "sr" else None
        actual_format = _FP16 if self.injection == "fp4_encode_as_fp16" and format_ == _FP4 else format_
        actual_draws = None if self.injection == "sr_as_rtn" else draws
        storage = _encode(value, actual_format, actual_draws)
        self.current[channel] += _check_storage(storage, format_, "encode")
        if isinstance(storage, _Packed):
            offgrid = _audit_rounding(value, storage, draws)
            if draws is not None:
                self.sr_offgrid += offgrid
            self.encode_counts[format_] += 1
            self.packed_trace.update(storage.payload)
            self.packed_trace.update(storage.scales)
        return storage

    def read(self, storage: _Storage, format_: str, channel: int) -> np.ndarray:
        self.current[channel] += _check_storage(storage, format_, "read")
        if isinstance(storage, _Packed):
            self.decode_counts[format_] += 1
        return _decode(storage)

    def finish_step(self) -> None:
        self.steps.append(self.current)
        self.current = [0] * len(_EVENTS)


@dataclass(frozen=True)
class _Episode:
    decay: np.ndarray
    key: np.ndarray
    value: np.ndarray
    query: np.ndarray
    target: np.ndarray

    def prefix(self, length: int) -> _Episode:
        return _Episode(*(part[:length] for part in self.parts()))

    def parts(self) -> tuple[np.ndarray, ...]:
        return self.decay, self.key, self.value, self.query, self.target

    def digest(self) -> str:
        digest = hashlib.sha256()
        for part in self.parts():
            digest.update(part.tobytes())
        return digest.hexdigest()


def _episode(seed: int, scenario: int) -> _Episode:
    length = 512
    rng = np.random.default_rng(np.random.SeedSequence([seed, scenario, 0xE0150DE]))
    heads, steps = np.arange(_HEADS), np.arange(length)
    associations = rng.integers(_CLASSES, size=(_HEADS, _KEYS))
    keys = rng.integers(_KEYS, size=(length, _HEADS))
    keys[:_KEYS] = (np.arange(_KEYS)[:, None] + heads) % _KEYS
    queries = rng.integers(_KEYS, size=(length, _HEADS))
    queries[:_KEYS] = keys[:_KEYS]
    key = np.eye(_KEYS, dtype=np.float32)[keys]
    query = np.eye(_KEYS, dtype=np.float32)[queries]
    key += np.float32(0.025) * rng.standard_normal(key.shape, dtype=np.float32)
    query += np.float32(0.045) * rng.standard_normal(query.shape, dtype=np.float32)
    decay = rng.uniform(0.94, 0.994, size=(length, _HEADS)).astype(np.float32)
    value = np.float32(0.055) * rng.standard_normal((length, _HEADS, _VALUES), dtype=np.float32)
    target = np.empty((length, _HEADS), dtype=np.int64)
    for step in steps:
        if step and step % 37 == 0:
            associations[heads, keys[step]] = (associations[heads, keys[step]] + 1 + heads) % _CLASSES
        value[step, heads, associations[heads, keys[step]]] += np.float32(0.65)
        target[step] = associations[heads, queries[step]]
    if scenario == 1:
        # Unscored nuisance channel shares the head scale with the six recall logits.
        spikes = (steps[:, None] + 3 * heads) % 11 == 0
        amplitude = np.minimum(rng.pareto(1.5, spikes.shape) + 1, 11)
        signs = 2 * rng.integers(2, size=spikes.shape) - 1
        value[..., -1] += (spikes * amplitude * signs * 6).astype(np.float32)
    episode = _Episode(decay, key, value, query, target)
    for part in episode.parts():
        part.flags.writeable = False
    return episode


def _add_input(
    state: np.ndarray, decay: np.ndarray, key: np.ndarray, value: np.ndarray,
) -> np.ndarray:
    return decay[:, None, None] * state + value[:, :, None] * key[:, None, :]


def _replay_state(
    state: np.ndarray, decays: np.ndarray, keys: np.ndarray, values: np.ndarray,
) -> np.ndarray:
    for decay, key, value in zip(decays, keys, values, strict=True):
        state = _add_input(state, decay, key, value)
    return state


def _project(state: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.einsum("hvk,hk->hv", state, query, optimize=False)


def _read_from_window(
    checkpoint: np.ndarray, decays: np.ndarray, keys: np.ndarray, values: np.ndarray, query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    batch = checkpoint[None], decays[:, None], keys[:, None], values[:, None]
    output = project_output(*batch, query[None])[0]
    # Only diagnostics materialize the full state on a non-flush step.
    return output, reconstruct_state(*batch)[0]


@dataclass
class _Trajectory:
    output: np.ndarray
    read_state: np.ndarray
    persistent_state: np.ndarray
    ledger: _Ledger
    initial_events: list[int]
    checks: dict[str, Any]


def _run_method(
    episode: _Episode, method: _Method, seed: int, scenario: int, window: int, injection: str = "",
) -> _Trajectory:
    steps = len(episode.decay)
    zero = np.zeros(_SHAPE, dtype=np.float32)
    ledger = _Ledger(seed, scenario, window, injection)
    persistent_rounding = method.rounding if method.recurrence == _FP4 else "rtn"
    rec = ledger.write(zero, method.recurrence, persistent_rounding, 1)
    low = ledger.write(zero, method.output, method.rounding, 3) if method.separate else rec
    initial_events, ledger.current = ledger.current, [0] * len(_EVENTS)
    output = np.empty((steps, _HEADS, _VALUES), dtype=np.float32)
    read_state = np.empty((steps, *_SHAPE), dtype=np.float32)
    persistent_state = np.empty_like(read_state)
    capacity = window - 1
    recent = (np.empty((capacity, _HEADS), dtype=np.float32),
              np.empty((capacity, _HEADS, _KEYS), dtype=np.float32),
              np.empty((capacity, _HEADS, _VALUES), dtype=np.float32))
    pending = 0
    refresh_checks = 0
    fp16_step_checks = 0
    distinct_fp4_recurrent_refreshes = 0
    rolling_shadow = zero.copy()
    fp16_shadow = zero.astype(np.float16)
    fp16_trace = hashlib.sha256()
    last_persisted = zero
    last_flush_accumulation = zero
    for step in range(steps):
        decay, key, value, query = (part[step] for part in episode.parts()[:-1])
        inputs = (decay, key, value)
        flush = pending + 1 == window
        if method.recurrence == _FP16:
            rolling_shadow = np.add(
                np.multiply(rolling_shadow, decay.reshape(_HEADS, 1, 1)),
                np.multiply(value.reshape(_HEADS, _VALUES, 1), key.reshape(_HEADS, 1, _KEYS)),
            )
        if flush:
            if injection == "low_read_into_recurrence":
                # Re-type the corrupt state so the production FP16 byte equality audit must catch it.
                rec = _decode(low).astype(np.float16)
            if method.recurrence == _FP16 and (
                not isinstance(rec, np.ndarray) or rec.dtype != np.float16 or
                rec.tobytes() != fp16_shadow.tobytes()
            ):
                raise _AuditError("recurrence: FP16 input bytes diverge from independent FP16 path")
            start = ledger.read(rec, method.recurrence, 0)
            ledger.current[4] += sum(buffer[:pending].nbytes for buffer in recent)
            if method.recurrence == _FP4 and np.any(start != last_flush_accumulation):
                distinct_fp4_recurrent_refreshes += 1
            accumulated = _replay_state(start, *(buffer[:pending] for buffer in recent))
            accumulated = _add_input(accumulated, *inputs)
            if method.recurrence == _FP16:
                if accumulated.dtype != np.float32 or accumulated.tobytes() != rolling_shadow.tobytes():
                    raise _AuditError("recurrence: FP32 refresh differs from independent FP16 path")
                fp16_shadow = rolling_shadow.astype(np.float16)
                rolling_shadow = fp16_shadow.astype(np.float32)
                refresh_checks += 1
            rec = ledger.write(accumulated, method.recurrence, persistent_rounding, 1)
            low = ledger.write(accumulated, method.output, method.rounding, 3) if method.separate else rec
            # FP32 accumulation is the actual C>1 flush output. C=1 reads the current token's
            # stored representation to measure the per-token precision ablation.
            if window == 1 and method.separate:
                source = rec if injection == "fp4_read_as_fp16" else low
                state_for_output = ledger.read(source, method.output, 2)
            elif window == 1:
                state_for_output = ledger.read(rec, method.output, 2)
            else:
                state_for_output = accumulated
            output[step] = _project(state_for_output, query)
            read_state[step] = state_for_output
            last_persisted = _decode(rec)
            last_flush_accumulation = accumulated
            pending = 0
        else:
            for buffer, part in zip(recent, inputs, strict=True):
                buffer[pending] = part
                ledger.current[5] += buffer[pending].nbytes
            pending += 1
            source = rec if injection == "fp4_read_as_fp16" else low
            checkpoint = ledger.read(source, method.output, 2)
            ledger.current[4] += sum(buffer[:pending].nbytes for buffer in recent)
            projected, materialized = _read_from_window(
                checkpoint, *(buffer[:pending] for buffer in recent), query,
            )
            output[step], read_state[step] = projected, materialized
        if method.recurrence == _FP16:
            if (not isinstance(rec, np.ndarray) or rec.dtype != np.float16 or rec.nbytes != fp16_shadow.nbytes):
                raise _AuditError("recurrence: expected physical FP16 persisted state")
            actual_bytes = rec.tobytes()
            if actual_bytes != fp16_shadow.tobytes():
                raise _AuditError("recurrence: FP16 stored bytes diverge from independent FP16 path")
            fp16_trace.update(actual_bytes)
            fp16_step_checks += 1
        persistent_state[step] = last_persisted
        ledger.finish_step()
    return _Trajectory(output, read_state, persistent_state, ledger, initial_events, {
        "fp16_persistent_byte_and_dtype_step_checks": fp16_step_checks,
        "fp16_persistent_step_trace_sha256": fp16_trace.hexdigest() if fp16_step_checks else None,
        "fp32_refresh_accumulation_byte_checks": refresh_checks,
        "shared_fp4_refreshes_consuming_rounded_state": distinct_fp4_recurrent_refreshes,
        "projection_max_abs_roundoff": float(np.max(np.abs(
            output - np.einsum("thvk,thk->thv", read_state, episode.query, optimize=False)
        ))),
    })


def _traffic(trajectory: _Trajectory, method: _Method, length: int, window: int) -> dict[str, Any]:
    recurrence = _LAYOUTS[method.recurrence]["total_bytes"]
    output = _LAYOUTS[method.output]["total_bytes"]
    output_copy = output if method.separate else 0
    initial = [0, recurrence, 0, output_copy, 0, 0]
    steps = trajectory.ledger.steps
    expected_steps = []
    for step in range(length):
        pending = step % window
        if pending + 1 == window:
            expected_steps.append([recurrence, recurrence, output if window == 1 else 0, output_copy,
                                   pending * _INPUT_BYTES, 0])
        else:
            expected_steps.append([0, 0, output, 0, (pending + 1) * _INPUT_BYTES, _INPUT_BYTES])
    if trajectory.initial_events != initial or steps != expected_steps:
        raise _AuditError("traffic: observed byte events differ from the storage schedule")
    totals = dict(zip(_EVENTS, (sum(column) for column in zip(*steps, strict=True)), strict=True))
    return {
        "initial_bytes": dict(zip(_EVENTS, trajectory.initial_events, strict=True)),
        "step_event_fields": list(_EVENTS),
        "step_events": steps,
        "event_bytes": totals,
        "state_io_bytes": sum(totals[name] for name in _EVENTS[:4]),
        "recent_input_io_bytes": sum(totals[name] for name in _EVENTS[4:]),
        "total_io_bytes": sum(totals.values()),
        "recurrence_read_bits_per_element": _LAYOUTS[method.recurrence]["bits_per_element"],
        "recurrence_write_bits_per_element": _LAYOUTS[method.recurrence]["bits_per_element"],
        "output_copy_read_bits_per_element": _LAYOUTS[method.output]["bits_per_element"],
        "persistent_recurrence_bytes": recurrence,
        "separate_output_copy_bytes": output_copy,
        "resident_state_bytes": recurrence + output_copy,
        "recent_input_record_bytes": _INPUT_BYTES,
        "peak_logical_recent_buffer_bytes": (window - 1) * _INPUT_BYTES,
        "schedule_checked": True,
    }


def _rmse(candidate: np.ndarray, reference: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(candidate.astype(np.float64) - reference))))


def _measure(
    trajectory: _Trajectory, reference: _Trajectory, episode: _Episode, subset: slice | np.ndarray,
) -> dict[str, Any]:
    output = trajectory.output[subset]
    target = episode.target[subset]
    logits = output[..., :_CLASSES]
    reference_output = reference.output[subset]
    predicted = np.argmax(logits, axis=-1)
    correct = predicted == target
    true_score = np.take_along_axis(logits, target[..., None], axis=-1).squeeze(axis=-1)
    wrong_score = np.max(np.where(np.arange(_CLASSES) == target[..., None], -np.inf, logits), axis=-1)
    return {
        "output_rmse": _rmse(output, reference_output),
        "class_output_rmse": _rmse(logits, reference_output[..., :_CLASSES]),
        "auxiliary_output_rmse": _rmse(output[..., -1], reference_output[..., -1]),
        "read_state_rmse": _rmse(trajectory.read_state[subset], reference.read_state[subset]),
        "persistent_state_rmse": _rmse(trajectory.persistent_state[subset], reference.persistent_state[subset]),
        "true_label_top1_recall": float(np.mean(correct)),
        "true_label_correct_heads": int(np.count_nonzero(correct)),
        "true_label_evaluated_heads": int(correct.size),
        "true_label_macro_recall": float(np.mean([np.mean(correct[target == label]) for label in np.unique(target)])),
        "mean_true_label_margin": float(np.mean(true_score - wrong_score)),
        "fp32_argmax_agreement": float(np.mean(predicted == np.argmax(reference_output[..., :_CLASSES], axis=-1))),
    }


def _score(
    trajectory: _Trajectory, reference: _Trajectory, episode: _Episode, method: _Method, window: int,
) -> dict[str, Any]:
    length = len(episode.decay)
    cutoffs = (0, length // 3, 2 * length // 3, length)
    ledger = trajectory.ledger
    score = {
        "metrics": _measure(trajectory, reference, episode, slice(None)),
        "curve": {
            name: {"start_step": start + 1, "end_step": end,
                   **_measure(trajectory, reference, episode, slice(start, end))}
            for name, start, end in zip(("early", "middle", "late"), cutoffs[:-1], cutoffs[1:], strict=True)
        },
        "traffic": _traffic(trajectory, method, length, window),
        "audit": {
            **trajectory.checks,
            "verified_quantization_writes": ledger.encode_counts,
            "physical_low_precision_reads": ledger.decode_counts,
            "offgrid_sr_cases_checked": ledger.sr_offgrid,
            "packed_write_trace_sha256": ledger.packed_trace.hexdigest(),
            "all_finite": bool(
                np.all(np.isfinite(trajectory.output)) and np.all(np.isfinite(trajectory.read_state))
                and np.all(np.isfinite(trajectory.persistent_state))
            ),
        },
    }
    if window > 1:
        refresh = (np.arange(length) + 1) % window == 0
        score["phase_metrics"] = {
            "nonflush_low_or_shared_read": _measure(trajectory, reference, episode, ~refresh),
            "flush_fp32_output": _measure(trajectory, reference, episode, refresh),
        }
    return score


def _sr_calibration() -> dict[str, Any]:
    fractions = np.array([0.17, 0.36, 0.63, 0.82], dtype=np.float32)
    cells = np.arange(_ELEMENTS).reshape(_SHAPE)
    lower = (cells // len(fractions)) % (_FP4_LEVELS.size - 1)
    group = cells % len(fractions)
    width = _FP4_LEVELS[lower + 1] - _FP4_LEVELS[lower]
    probabilities = fractions[group]
    sign = np.where(cells % 3 == 0, -1, 1)
    probe = ((_FP4_LEVELS[lower] + probabilities * width) * sign).astype(np.float32)
    probe[:, 0, 0] = _FP4_LEVELS[-1]
    sampled = np.ones(_SHAPE, dtype=bool)
    sampled[:, 0, 0] = False
    rows = []
    rounds = 128
    for seed in (0, 1, 2):
        ledger = _Ledger(seed, 0, 8)
        counts = np.zeros(_SHAPE, dtype=np.int64)
        decoded_sum = np.zeros(_SHAPE, dtype=np.float64)
        for _ in range(rounds):
            pack = ledger.write(probe, _FP4, "sr", 1)
            assert isinstance(pack, _Packed)
            decoded = _decode(pack)
            counts += np.abs(decoded) == _FP4_LEVELS[lower + 1]
            decoded_sum += decoded
        normalized_signed_error = (decoded_sum / rounds - probe) / width
        interval_errors = [
            float(np.mean((counts / rounds - probabilities)[sampled & (lower == interval)]))
            for interval in range(_FP4_LEVELS.size - 1)
        ]
        probability_errors = [
            float(np.mean((counts / rounds - probabilities)[sampled & (group == fraction)]))
            for fraction in range(len(fractions))
        ]
        rows.append({
            "seed": seed, "samples": int(np.count_nonzero(sampled)) * rounds,
            "normalized_signed_mean_error": float(np.mean(normalized_signed_error[sampled])),
            "higher_magnitude_probability_error_by_interval": interval_errors,
            "higher_magnitude_probability_error_by_fraction": probability_errors,
            "packed_sha256": ledger.packed_trace.hexdigest(),
        })
    tolerance = 0.04
    max_signed_error = max(abs(row["normalized_signed_mean_error"]) for row in rows)
    max_probability_error = max(
        abs(error) for row in rows
        for key in ("higher_magnitude_probability_error_by_interval", "higher_magnitude_probability_error_by_fraction")
        for error in row[key]
    )
    return {
        "trials": rows,
        "draws_per_probe_cell": rounds,
        "upper_magnitude_probabilities": fractions.tolist(),
        "max_abs_mean_error_in_interval_units": max_signed_error,
        "max_abs_probability_error": max_probability_error,
        "predeclared_absolute_tolerance": tolerance,
        "passed": max(max_signed_error, max_probability_error) < tolerance,
    }


def _sr_replay() -> dict[str, Any]:
    episode = _episode(0, 0).prefix(32)
    result = {}
    for name in ("shared_fp4_sr", "fp4_read_fp16_state_sr", "shared_fp4_rtn"):
        method = _METHODS[name]
        hashes = []
        for seed in (0, 0, 1, 2):
            path = _run_method(episode, method, seed, 0, 8)
            hashes.append({
                "rounding_seed": seed,
                "packed_sha256": path.ledger.packed_trace.hexdigest(),
                "output_sha256": hashlib.sha256(path.output.tobytes()).hexdigest(),
            })
        cross_seed_packed = len({row["packed_sha256"] for row in hashes[1:]})
        cross_seed_output = len({row["output_sha256"] for row in hashes[1:]})
        expected = 3 if method.rounding == "sr" else 1
        result[name] = {
            "fixed_input_sha256": episode.digest(), "runs": hashes,
            "distinct_seed_packed_traces": cross_seed_packed,
            "distinct_seed_outputs": cross_seed_output,
            "passed": hashes[0] == hashes[1] and cross_seed_packed == cross_seed_output == expected,
        }
    return result


def _format_examples() -> dict[str, Any]:
    examples = {
        _FP4: (
            tuple(range(16)),
            (0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.),
        ),
        _FP8: (
            (0x00, 0x01, 0x07, 0x08, 0x38, 0x3C, 0x78, 0x7E, 0x80, 0x81, 0xB8, 0xFE),
            (0., 2**-9, 7 * 2**-9, 2**-6, 1., 1.5, 256., 448., -0., -2**-9, -1., -448.),
        ),
    }
    results = {}
    for format_, (codes, values) in examples.items():
        probe = np.resize(np.array(values, dtype=np.float32), _SHAPE)
        ledger = _Ledger(0, 0, 8)
        pack = ledger.write(probe, format_, "rtn", 1)
        assert isinstance(pack, _Packed)
        restored = ledger.read(pack, format_, 2)
        payload = pack.payload[:len(codes) // 2 if format_ == _FP4 else len(codes)]
        if format_ == _FP4:
            expected = bytes(lo | (hi << 4) for lo, hi in zip(codes[::2], codes[1::2], strict=True))
        else:
            expected = bytes(codes)
        results[format_] = {
            "probe_values": list(values), "expected_code_indices": list(codes),
            "expected_payload_prefix_hex": expected.hex(), "actual_payload_prefix_hex": payload.hex(),
            "wire_bytes_including_scales": len(pack.payload) + len(pack.scales),
            "passed": payload == expected and restored.tobytes() == probe.tobytes(),
        }
    return results


def run_precision_counterexamples() -> dict[str, Any]:
    """Inject incorrect production operations and require their hard runtime rejection."""
    episode = _episode(0, 0).prefix(24)
    cases = {
        "sr_as_rtn": ("shared_fp4_sr", "violate stochastic rounding"),
        "separate_sr_as_rtn": ("fp4_read_fp16_state_sr", "violate stochastic rounding"),
        "fp4_encode_as_fp16": ("fp4_read_fp16_state_rtn", "encode: expected physical"),
        "fp4_read_as_fp16": ("fp4_read_fp16_state_rtn", "read: expected physical"),
        "low_read_into_recurrence": ("fp4_read_fp16_state_rtn", "FP16 input bytes diverge"),
    }
    result = {}
    for name, (method, expected) in cases.items():
        injection = "sr_as_rtn" if name == "separate_sr_as_rtn" else name
        _run_method(episode, _METHODS[method], 0, 0, 8)
        try:
            _run_method(episode, _METHODS[method], 0, 0, 8, injection)
        except _AuditError as error:
            result[name] = {"method": method, "caught": expected in str(error), "diagnostic": str(error)}
        else:
            result[name] = {"method": method, "caught": False, "diagnostic": "invalid operation completed"}
    return result


_PAIRS = {
    "separation_fp4_rtn": ("fp4_read_fp16_state_rtn", "shared_fp4_rtn"),
    "separation_fp4_sr": ("fp4_read_fp16_state_sr", "shared_fp4_sr"),
    "sr_vs_rtn_shared_fp4": ("shared_fp4_sr", "shared_fp4_rtn"),
    "sr_vs_rtn_separate_fp4": ("fp4_read_fp16_state_sr", "fp4_read_fp16_state_rtn"),
    "fp8_vs_fp4_read_rtn": ("fp8_read_fp16_state", "fp4_read_fp16_state_rtn"),
}
_OUTCOMES = {
    "output_rmse": -1, "class_output_rmse": -1, "persistent_state_rmse": -1,
    "read_state_rmse": -1, "true_label_top1_recall": 1,
}


def _summary(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for trial in trials:
        groups.setdefault((trial["protocol"], trial["scenario"], trial["T"]), []).append(trial)
    rows = []
    for (protocol, scenario, length), group in groups.items():
        methods = {}
        for method in _METHODS:
            runs = [trial["methods"][method] for trial in group]
            methods[method] = {
                "mean": {name: float(np.mean([run["metrics"][name] for run in runs])) for name in _OUTCOMES},
                "worst": {
                    name: (min if sign > 0 else max)(run["metrics"][name] for run in runs)
                    for name, sign in _OUTCOMES.items()
                },
                "state_io_bytes_per_token": runs[0]["traffic"]["state_io_bytes"] / length,
            }
        comparisons = {}
        for name, (candidate, baseline) in _PAIRS.items():
            comparisons[name] = {"candidate": candidate, "baseline": baseline, "metrics": {}}
            for metric, sign in _OUTCOMES.items():
                gains = [
                    sign * (trial["methods"][candidate]["metrics"][metric] - trial["methods"][baseline]["metrics"][metric])
                    for trial in group
                ]
                wins = sum(gain > 1e-12 for gain in gains)
                losses = sum(gain < -1e-12 for gain in gains)
                comparisons[name]["metrics"][metric] = {
                    "mean_gain_positive_is_better": float(np.mean(gains)),
                    "wins": wins, "losses": losses, "ties": len(gains) - wins - losses,
                    "per_seed": [{"seed": trial["seed"], "gain": gain} for trial, gain in zip(group, gains, strict=True)],
                }
        rows.append({
            "protocol": protocol, "scenario": scenario, "T": length, "methods": methods,
            "paired_comparisons": comparisons,
        })
    return rows


def run_precision(seeds=(0, 1, 2), device="cpu", *, quick=False) -> dict[str, Any]:
    """Run matched checkpoint replay and per-token precision ablations."""
    started = perf_counter()
    if str(device) != "cpu":
        raise ValueError("precision separation is a CPU benchmark")
    seeds = tuple(index(seed) for seed in seeds)
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    lengths = (64,) if quick else (64, 256, 512)
    trials = []
    projections_valid = True
    fp32_protocols_valid = True
    max_fp32_protocol_output_error = 0.0
    for scenario_id, scenario in enumerate(_SCENARIOS):
        for seed in seeds:
            fixture = _episode(seed, scenario_id)
            for length in lengths:
                episode = fixture.prefix(length)
                input_digest = episode.digest()
                checkpoint_reference = None
                for protocol, window in _WINDOWS.items():
                    ref = _run_method(episode, _METHODS["fp32_ref"], seed, scenario_id, window)
                    if checkpoint_reference is None:
                        checkpoint_reference = ref
                    else:
                        error = float(np.max(np.abs(ref.output - checkpoint_reference.output)))
                        max_fp32_protocol_output_error = max(max_fp32_protocol_output_error, error)
                        refresh = slice(_WINDOWS["checkpoint_replay"] - 1, None, _WINDOWS["checkpoint_replay"])
                        fp32_protocols_valid &= np.allclose(
                            ref.output, checkpoint_reference.output, rtol=2e-6, atol=2e-6,
                        ) and np.array_equal(
                            ref.persistent_state[refresh], checkpoint_reference.persistent_state[refresh],
                        )
                    methods = {}
                    for name, method in _METHODS.items():
                        path = ref if name == "fp32_ref" else _run_method(episode, method, seed, scenario_id, window)
                        score = _score(path, ref, episode, method, window)
                        score["input_query_target_sha256"] = episode.digest()
                        methods[name] = score
                        error = score["audit"]["projection_max_abs_roundoff"]
                        projections_valid &= error <= 2e-6 * max(1.0, float(np.max(np.abs(path.output))))
                    trials.append({
                        "protocol": protocol, "checkpoint_period": window, "scenario": scenario, "T": length,
                        "seed": seed, "input_query_target_sha256": input_digest, "methods": methods,
                        "fp32_true_label_reference_recall": methods["fp32_ref"]["metrics"]["true_label_top1_recall"],
                        "perfect_recall_ceiling": 1.0,
                    })
    calibration = _sr_calibration()
    replay = _sr_replay()
    format_examples = _format_examples()
    counterexamples = run_precision_counterexamples()
    summary = _summary(trials)
    checkpoints = [trial for trial in trials if trial["checkpoint_period"] > 1]
    fp4_methods = [name for name, method in _METHODS.items() if method.output == _FP4]
    gates = {
        "matched_fixtures_and_complete_grid": len(trials) == len(_SCENARIOS) * len(seeds) * len(lengths) * len(_WINDOWS)
        and all(
            set(trial["methods"]) == set(_METHODS)
            and all(row["input_query_target_sha256"] == trial["input_query_target_sha256"]
                    for row in trial["methods"].values())
            for trial in trials
        ),
        "fp32_true_label_reference_mean_above_0_80": (
            float(np.mean([trial["fp32_true_label_reference_recall"] for trial in trials])) >= 0.80
        ),
        "real_precision_paths_and_finite_metrics": all(
            row["audit"]["all_finite"] and row["traffic"]["schedule_checked"]
            for trial in trials for row in trial["methods"].values()
        ),
        "checkpoint_output_projection_agrees_with_state_projection": projections_valid,
        "checkpoint_fp32_matches_per_token_fp32": bool(fp32_protocols_valid),
        "known_format_codes_and_exact_serialization": all(row["passed"] for row in format_examples.values()),
        "physical_fp4_round_trip": all(
            trial["methods"][name]["audit"]["verified_quantization_writes"][_FP4] > 1
            and trial["methods"][name]["audit"]["physical_low_precision_reads"][_FP4] > 0
            for trial in trials for name in fp4_methods
        ),
        "physical_fp8_e4m3fn_round_trip": all(
            trial["methods"]["fp8_read_fp16_state"]["audit"]["verified_quantization_writes"][_FP8] > 1
            and trial["methods"]["fp8_read_fp16_state"]["audit"]["physical_low_precision_reads"][_FP8] > 0
            for trial in trials
        ),
        "shared_fp4_rounded_state_enters_recurrence": all(
            trial["methods"][name]["audit"]["shared_fp4_refreshes_consuming_rounded_state"] > 0
            for trial in trials for name in ("shared_fp4_rtn", "shared_fp4_sr")
        ),
        "separate_fp16_recurrence_bitwise_equal_at_every_step": all(
            trial["methods"][name]["audit"]["fp16_persistent_byte_and_dtype_step_checks"] == trial["T"]
            and trial["methods"][name]["audit"]["fp32_refresh_accumulation_byte_checks"]
            == trial["T"] // trial["checkpoint_period"]
            and trial["methods"][name]["traffic"]["recurrence_read_bits_per_element"] == 16
            and trial["methods"][name]["traffic"]["recurrence_write_bits_per_element"] == 16
            and trial["methods"][name]["audit"]["fp16_persistent_step_trace_sha256"]
            == trial["methods"]["shared_fp16"]["audit"]["fp16_persistent_step_trace_sha256"]
            for trial in trials for name, method in _METHODS.items() if method.separate
        ),
        "sr_calibration_and_whole_episode_seed_isolation": (
            calibration["passed"] and all(row["passed"] for row in replay.values())
        ),
        "production_counterexamples_hard_rejected": all(row["caught"] for row in counterexamples.values()),
        "checkpoint_fp4_read_cuts_audited_state_io_vs_fp16": all(
            trial["methods"]["fp4_read_fp16_state_rtn"]["traffic"]["state_io_bytes"]
            < trial["methods"]["shared_fp16"]["traffic"]["state_io_bytes"] for trial in checkpoints
        ),
    }
    result = {
        "schema_version": 1, "gates": gates, "device": "cpu", "quick": bool(quick),
        "seeds": list(seeds), "lengths": list(lengths), "source": "https://arxiv.org/abs/2610.13778",
        "methods": {
            name: {"recurrence_format": method.recurrence, "output_format": method.output,
                   "rounding": method.rounding, "separate_read_copy": method.separate}
            for name, method in _METHODS.items()
        },
        "protocols": {
            "checkpoint_replay": {
                "period": _WINDOWS["checkpoint_replay"],
                "nonflush": "Read output checkpoint and project buffered FP32 decay/key/value records using "
                            "the production ReplaySSM rank-one output kernel.",
                "flush": "Read recurrence checkpoint, replay records in FP32, use the new FP32 state for output, "
                         "and independently cast each stored copy from that FP32 state.",
            },
            "per_token_ablation": {
                "period": _WINDOWS["per_token_ablation"],
                "per_token": "Update, cast, and read the output representation on each token.",
            },
        },
        "formats": {
            "layouts": _LAYOUTS, "shape_heads_values_keys": list(_SHAPE), "accumulation_dtype": "float32",
            "fp16_rounding": "IEEE binary16 nearest-even",
            "fp4_positive_codebook": _FP4_LEVELS.tolist(),
            "fp4_serialization": "E2M1 with sign bit 3, low nibble first, zero high-nibble padding when odd",
            "fp8_serialization": "E4M3FN with sign bit 7, maximum magnitude 448, NaN codes excluded",
            "scales": "One little-endian FP32 max-absolute scale per head. Zero head uses scale one.",
            "low_precision_rounding": "Adjacent representable magnitudes, nearest-even or stochastic by interval distance",
        },
        "metric_reference": "Same-protocol FP32 reference for errors. Recall uses scenario labels over channels 0–5.",
        "traffic_scope": "Counted accesses to persisted representations and recent-input records, including scales "
                         "and padding. State I/O excludes the separately reported initialization, diagnostics, "
                         "live current input, query, output, Python metadata and transient arrays.",
        "trials": trials, "summary": summary, "counterexamples": counterexamples,
        "sr_calibration": calibration, "sr_episode_replay": replay, "format_examples": format_examples,
        "fp32_protocols_max_absolute_output_error": max_fp32_protocol_output_error,
    }
    elapsed = perf_counter() - started
    result["wall_seconds"] = elapsed
    result["wall_clock"] = {
        "elapsed_seconds": elapsed, "timer": "perf_counter",
        "scope": "One benchmark call including fixtures, production replay, audits, metrics and summaries. "
                 "Excludes module import and JSON serialization.",
        "execution": "Single caller thread, synchronous NumPy eager CPU emulation with optimize=False "
                     "contractions. Timings and counted storage events describe the CPU emulation.",
    }
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counterexamples", action="store_true", help="run production fault injections only")
    parser.add_argument("--quick", action="store_true", help="use T=64")
    parser.add_argument("--seed", action="append", type=int, help="choose one or more episode seeds")
    args = parser.parse_args()
    if args.counterexamples:
        result = run_precision_counterexamples()
        passed = all(row["caught"] for row in result.values())
    else:
        result = run_precision(seeds=args.seed or (0, 1, 2), quick=args.quick)
        passed = all(result["gates"].values())
    print(json.dumps(result, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
