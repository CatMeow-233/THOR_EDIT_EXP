"""Canonical little-endian replay records for floating latent tensors."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


CODECS = ("fp16", "int4", "bit1")
_MAGIC = b"LR01"
_HEADER = struct.Struct("<4sBBBBHH")
_SCALE = struct.Struct("<f")
_TARGET_DTYPE = np.dtype("<u2")
_FP16_DTYPE = np.dtype("<f2")


@dataclass(frozen=True)
class _Record:
    codec: str
    latent_rank: int
    target_rank: int
    rows: int
    width: int
    targets: np.ndarray
    scale: float | None
    codes: np.ndarray


def _pack_codes(record: _Record) -> bytes:
    """Emit bytes from decoded word codes. Lossy codecs keep their stored scale."""
    header = _HEADER.pack(
        _MAGIC, CODECS.index(record.codec), record.latent_rank,
        record.target_rank, 0, record.rows, record.width,
    )
    targets = record.targets.astype(_TARGET_DTYPE, copy=False).tobytes()
    if record.codec == "fp16":
        return header + targets + record.codes.astype("<u2", copy=False).tobytes()
    scale = _SCALE.pack(record.scale)
    if record.codec == "bit1":
        payload = np.packbits(record.codes, bitorder="little")
    else:
        words = record.codes.astype(np.uint8) & 15
        payload = words[::2].copy()
        upper = words[1::2]
        payload[:upper.size] |= upper << 4
    return header + targets + scale + payload.tobytes()


def pack_latent(latent: Tensor, targets: Tensor, codec: str) -> bytes:
    """Encode one rank-one or rank-two latent and scalar or per-row uint16 targets."""
    if codec not in CODECS:
        raise ValueError("unknown replay codec")
    if not isinstance(latent, Tensor) or not latent.is_floating_point() or latent.ndim not in (1, 2):
        raise TypeError("latent must be a floating rank-one or rank-two tensor")
    if not isinstance(targets, Tensor) or targets.dtype not in (
        torch.uint8, torch.uint16, torch.int8, torch.int16, torch.int32, torch.int64,
    ):
        raise TypeError("targets must be an integer tensor")
    rows, width = (1, latent.shape[0]) if latent.ndim == 1 else latent.shape
    if not 0 < rows <= 65535 or not 0 < width <= 65535:
        raise ValueError("latent dimensions must fit positive uint16")
    if targets.ndim and targets.shape != (rows,):
        raise ValueError("targets must be scalar or have one value per latent row")
    labels = targets.detach().to(device="cpu", dtype=torch.int64).numpy()
    if np.any(labels < 0) or np.any(labels > 65535):
        raise ValueError("target outside uint16")
    values = latent.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
    if not np.isfinite(values).all():
        raise ValueError("latents must be finite")
    scale = None
    with np.errstate(over="ignore", under="ignore"):
        if codec == "fp16":
            half = values.astype(_FP16_DTYPE)
            if not np.isfinite(half).all():
                raise ValueError("latent outside finite FP16 range")
            codes = half.view("<u2")
        else:
            peak = float(np.max(np.abs(values)))
            statistic = float(np.mean(np.abs(values) / peak) * peak) if codec == "bit1" and peak else peak / 7
            scale = float(np.float32(statistic))
            if not math.isfinite(scale):
                raise ValueError("quantization scale outside finite FP32 range")
            if statistic and scale == 0:
                scale = float(np.finfo(np.float32).smallest_subnormal)
            if codec == "bit1":
                codes = np.signbit(values).astype(np.uint8)
            else:
                if scale * 7 > np.finfo(np.float32).max:
                    scale = float(np.nextafter(np.float32(np.finfo(np.float32).max / 7), np.float32(0)))
                codes = np.rint(values / scale).clip(-7, 7).astype(np.int8) if scale else np.zeros(values.size, np.int8)
                if not np.any(codes):
                    scale = 0.0
    return _pack_codes(_Record(codec, latent.ndim, targets.ndim, rows, width, labels, scale, codes))


def _decode_codes(data: bytes) -> _Record:
    if type(data) is not bytes:
        raise TypeError("replay record must contain immutable wire bytes")
    if len(data) < _HEADER.size:
        raise ValueError("truncated replay header")
    magic, codec_id, latent_rank, target_rank, reserved, rows, width = _HEADER.unpack_from(data)
    if (
        magic != _MAGIC or codec_id >= len(CODECS) or latent_rank not in (1, 2)
        or target_rank not in (0, 1) or reserved or not rows or not width
        or (latent_rank == 1 and rows != 1)
    ):
        raise ValueError("invalid replay header")
    codec = CODECS[codec_id]
    count = rows * width
    target_count = rows if target_rank else 1
    offset = _HEADER.size + target_count * _TARGET_DTYPE.itemsize
    scale_size = 0 if codec == "fp16" else _SCALE.size
    payload_size = {"fp16": count * 2, "int4": (count + 1) // 2, "bit1": (count + 7) // 8}[codec]
    if len(data) != offset + scale_size + payload_size:
        raise ValueError("replay record byte length does not match its header")
    targets = np.frombuffer(data, _TARGET_DTYPE, target_count, _HEADER.size)
    scale = None
    if codec == "fp16":
        codes = np.frombuffer(data, "<u2", count, offset)
        if not np.isfinite(codes.view(_FP16_DTYPE)).all():
            raise ValueError("nonfinite FP16 code")
    else:
        scale, = _SCALE.unpack_from(data, offset)
        if not math.isfinite(scale) or math.copysign(1.0, scale) < 0:
            raise ValueError("invalid quantization scale")
        payload = np.frombuffer(data, np.uint8, payload_size, offset + scale_size)
        if codec == "bit1":
            bits = np.unpackbits(payload, bitorder="little")
            if np.any(bits[count:]):
                raise ValueError("nonzero bit1 tail padding")
            codes = bits[:count]
        else:
            if count % 2 and (int(payload[-1]) >> 4):
                raise ValueError("nonzero int4 tail padding")
            words = np.empty(payload_size * 2, dtype=np.int8)
            words[::2] = payload & 15
            words[1::2] = payload >> 4
            words[words >= 8] -= 16
            codes = words[:count]
            peak_code = int(np.max(np.abs(codes)))
            if peak_code == 8 or bool(peak_code) != bool(scale) or peak_code * scale > np.finfo(np.float32).max:
                raise ValueError("invalid symmetric int4 codes or scale")
    return _Record(codec, latent_rank, target_rank, rows, width, targets, scale, codes)


def unpack_latent(data: bytes) -> tuple[Tensor, Tensor]:
    """Decode to Float32 latents and Int64 targets, without retaining a cache."""
    record = _decode_codes(data)
    if record.codec == "fp16":
        values = record.codes.view(_FP16_DTYPE).astype(np.float32)
    elif record.codec == "bit1":
        magnitude = np.float32(record.scale)
        values = np.where(record.codes, -magnitude, magnitude)
    else:
        values = record.codes.astype(np.float32) * np.float32(record.scale)
    shape = (record.width,) if record.latent_rank == 1 else (record.rows, record.width)
    targets = record.targets.astype(np.int64).reshape((record.rows,) if record.target_rank else ())
    return torch.from_numpy(values.reshape(shape)), torch.from_numpy(targets)


def canonicalize_latent(data: bytes) -> bytes:
    """Decode and re-encode canonical words, including exact FP16 bits and scales."""
    return _pack_codes(_decode_codes(data))


def _record_bytes(data: bytes, record: _Record) -> dict[str, int]:
    words = record.codes.size
    bits_per_word = {"fp16": 16, "int4": 4, "bit1": 1}[record.codec]
    bits = words * bits_per_word
    scale_bytes = 0 if record.scale is None else _SCALE.size
    return {
        "header_bytes": _HEADER.size,
        "target_bytes": record.targets.nbytes,
        "scale_bytes": scale_bytes,
        "payload_bytes": len(data) - _HEADER.size - record.targets.nbytes - scale_bytes,
        "payload_tail_padding_bits": -bits % 8,
    }


class ReplayBuffer:
    """Persist encoded records and real padding, with cumulative read/write ledgers."""

    def __init__(self, codec: str, byte_budget: int | None = None, max_entries: int | None = None):
        if codec not in CODECS:
            raise ValueError("unknown replay codec")
        for limit in (byte_budget, max_entries):
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError("replay limits must be nonnegative integers")
        self.codec = codec
        self.byte_budget = byte_budget
        self.max_entries = max_entries
        self._entries: list[bytes] = []
        self._entry_bytes = 0
        self._padding = b""
        self._records_read = 0
        self._bytes_read = 0
        self._rejected_entries = 0
        self._smallest_rejected: int | None = None

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, latent: Tensor, targets: Tensor) -> bool:
        entry = pack_latent(latent, targets, self.codec)
        if (
            (self.max_entries is not None and len(self) >= self.max_entries)
            or (self.byte_budget is not None and self._entry_bytes + len(self._padding) + len(entry) > self.byte_budget)
        ):
            self._rejected_entries += 1
            self._smallest_rejected = min(self._smallest_rejected or len(entry), len(entry))
            return False
        self._entries.append(entry)
        self._entry_bytes += len(entry)
        return True

    def read(self, indices=None) -> tuple[Tensor, Tensor]:
        entries = self._entries if indices is None else tuple(self._entries[i] for i in indices)
        if not entries:
            raise ValueError("cannot read an empty replay batch")
        latents, targets = zip(*(unpack_latent(entry) for entry in entries), strict=True)
        self._records_read += len(entries)
        self._bytes_read += sum(map(len, entries))
        return torch.stack(latents), torch.stack(targets)

    def pad_to_budget(self) -> int:
        if self.byte_budget is not None:
            self._padding = bytes(self.byte_budget - self._entry_bytes)
        return len(self._padding)

    def audit(self) -> dict:
        digest = hashlib.sha256()
        parts = dict.fromkeys(("header_bytes", "target_bytes", "scale_bytes", "payload_bytes",
                               "payload_tail_padding_bits"), 0)
        entry_sizes = []
        for entry in self._entries:
            digest.update(entry)
            entry_sizes.append(len(entry))
            for name, amount in _record_bytes(entry, _decode_codes(entry)).items():
                parts[name] += amount
        digest.update(self._padding)
        entry_bytes = sum(entry_sizes)
        stored = entry_bytes + len(self._padding)
        available = None if self.byte_budget is None else self.byte_budget - entry_bytes
        return {
            "codec": self.codec,
            "entries": len(self),
            "entry_bytes": entry_bytes,
            "entry_sizes": entry_sizes,
            "stored_bytes": stored,
            "bytes_written": self._entry_bytes + len(self._padding),
            "records_read": self._records_read,
            "bytes_read": self._bytes_read,
            "padding_bytes": len(self._padding),
            "byte_budget": self.byte_budget,
            "max_entries": self.max_entries,
            "rejected_entries": self._rejected_entries,
            "smallest_rejected_entry_bytes": self._smallest_rejected,
            "any_rejected_entry_fits_without_padding": (
                available is not None and self._smallest_rejected is not None and self._smallest_rejected <= available
            ),
            "wire_sha256": digest.hexdigest(),
            "bytes_reconcile": stored == self._entry_bytes + len(self._padding)
            and entry_bytes == sum(parts[k] for k in ("header_bytes", "target_bytes", "scale_bytes", "payload_bytes")),
            **parts,
        }


def replay_codec_audit() -> dict[str, bool]:
    """Check wire format, word parity, exact byte ledger, and adversarial payloads."""
    latent = torch.tensor([[-2.0, -0.0, 0.0, 1.0, 2.0, -0.6, 0.6, -1.0]])
    targets = torch.tensor([513])
    wires = {codec: pack_latent(latent, targets, codec) for codec in CODECS}
    bits = _decode_codes(wires["bit1"])
    ints = _decode_codes(wires["int4"])
    halves = _decode_codes(wires["fp16"])
    decoded_half, decoded_targets = unpack_latent(wires["fp16"])
    short = latent[0, :5]
    short_bit = pack_latent(short, targets[0], "bit1")
    short_int = pack_latent(short, targets[0], "int4")
    extended_fp32 = wires["bit1"][:-1] + latent.numpy().astype("<f4").tobytes()
    bad_scale = wires["int4"][:14] + struct.pack("<f", float("nan")) + wires["int4"][18:]
    reserved_int4 = wires["int4"][:-1] + bytes([(wires["int4"][-1] & 240) | 8])
    nonfinite_half = wires["fp16"][:-2] + b"\x00\x7c"
    wrong_shape = wires["bit1"][:10] + b"\x40\x00" + wires["bit1"][12:]
    zero_payload = pack_latent(torch.tensor([-0.0, 0.0]), targets[0], "bit1")
    all_finite_half = np.arange(65536, dtype=np.uint16)
    all_finite_half = all_finite_half[(all_finite_half & 0x7c00) != 0x7c00]
    half_words = torch.from_numpy(all_finite_half.view(np.float16))
    half_wire = pack_latent(half_words, targets[0], "fp16")
    half_roundtrip, _ = unpack_latent(half_wire)

    def rejected(wire: bytes) -> bool:
        try:
            unpack_latent(wire)
        except (TypeError, ValueError):
            return True
        return False

    buffer = ReplayBuffer("bit1", byte_budget=len(wires["bit1"]) * 2 + 3)
    accepted = [buffer.add(latent, targets) for _ in range(3)]
    padded = buffer.pad_to_budget()
    buffer.read([1, 0, 1])
    audit = buffer.audit()
    return {
        "canonical_word_roundtrip": all(canonicalize_latent(wire) == wire
                                        for wire in (*wires.values(), short_bit, short_int, zero_payload, half_wire)),
        "fp16_bits_little_endian": torch.equal(decoded_half.view(torch.int32), latent.half().float().view(torch.int32))
        and torch.equal(decoded_targets, targets) and wires["fp16"][12:16] == b"\x01\x02\x00\xc0"
        and half_wire[14:] == all_finite_half.astype("<u2", copy=False).tobytes()
        and torch.equal(half_roundtrip.half().view(torch.int16), half_words.view(torch.int16)),
        "bit1_true_sign": wires["bit1"][-1:] == b"\xa3" and bits.scale == float(latent.abs().double().mean().float()),
        "int4_symmetric_scaled": ints.codes.tolist() == [-7, 0, 0, 3, 7, -2, 2, -3]
        and ints.scale == float(torch.tensor(2.0 / 7)) and wires["int4"][-4:] == b"\x09\x30\xe7\xd2",
        "raw_payload_ratio_16x": _record_bytes(wires["fp16"], halves)["payload_bytes"]
        == 16 * _record_bytes(wires["bit1"], bits)["payload_bytes"],
        "malformed_payload_rejected": all(rejected(wire) for wire in (
            short_bit[:-1] + bytes([short_bit[-1] | 128]), short_int[:-1] + bytes([short_int[-1] | 16]),
            wires["fp16"][:-1], wires["bit1"] + b"\0", bad_scale, reserved_int4, nonfinite_half, wrong_shape,
            bytearray(wires["bit1"]),
        )),
        "fp32_fake_bit1_rejected": rejected(extended_fp32),
        "exact_serialized_byte_accounting": accepted == [True, True, False] and padded == 3
        and audit["stored_bytes"] == 2 * len(wires["bit1"]) + 3
        and audit["bytes_written"] == audit["stored_bytes"] and audit["bytes_read"] == 3 * len(wires["bit1"])
        and audit["bytes_reconcile"] and not audit["any_rejected_entry_fits_without_padding"],
    }
