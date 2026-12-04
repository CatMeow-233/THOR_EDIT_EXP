"""Little-endian matrix codecs and byte budgets for lottery/ternary experiments.

The 32-byte matrix header carries the shape, format, layout and selected count.
Streams follow it in this order: values, bitmap, column indices, row pointers,
FP16 scales and optional zero alignment. Shapes and layout survive serialization.
The enclosing model's names and non-prunable tensors are accounted for separately.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import operator
import struct
from typing import Iterable

import numpy as np
import torch


_FORMAT_IDS = {
    "dense_fp16": 1,
    "ternary_trit5": 2,
    "ternary_2bit": 3,
    "grouped_int2": 4,
    "unstructured_fp16_bitmask": 5,
    "unstructured_fp16_csr16": 6,
    "block_fp16": 7,
    "block_fp8": 8,
}
_FORMAT_NAMES = {code: name for name, code in _FORMAT_IDS.items()}
_ALIASES = {"int2_grouped": "grouped_int2", "block_fp8_e4m3fn": "block_fp8"}
PACKED_FORMATS = tuple(_FORMAT_IDS)
_TERNARY = {"ternary_trit5", "ternary_2bit"}
_SPARSE = {"unstructured_fp16_bitmask", "unstructured_fp16_csr16"}
_BLOCK = {"block_fp16", "block_fp8"}
_HEADER = struct.Struct("<4sBBH6I")
_MAGIC = b"LTPK"
_VERSION = 1
_UINT32_MAX = (1 << 32) - 1
_MIN_FP16 = float(np.finfo(np.float16).smallest_subnormal)
_FP8_MAX = 448.0
_TRIT_POWERS = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
_BIT_SHIFTS = np.array([0, 2, 4, 6], dtype=np.uint8)


def _integer(value, name, minimum=0, maximum=_UINT32_MAX):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if result < minimum or (maximum is not None and result > maximum):
        raise ValueError(f"{name} is out of range")
    return result


def _shape(shape):
    try:
        rows, cols = shape
    except (TypeError, ValueError) as exc:
        raise ValueError("shape must have two dimensions") from exc
    rows, cols = _integer(rows, "rows", 1), _integer(cols, "columns", 1)
    if rows * cols > _UINT32_MAX:
        raise ValueError("matrix element count exceeds the schema's uint32 range")
    return rows, cols


def _ceil_div(value, unit):
    return (value + unit - 1) // unit


def _format(format):
    if not isinstance(format, str):
        raise ValueError("matrix format must be a string")
    name = _ALIASES.get(format, format)
    if name not in _FORMAT_IDS:
        raise ValueError(f"unknown matrix format: {format!r}")
    return name


def _block_grid(shape, block_size):
    return tuple(_ceil_div(dim, block_size) for dim in shape)


def _layout(shape, format, block_size, group_size):
    block = _integer(block_size, "block_size", 1) if format in _BLOCK else 0
    group = _integer(group_size, "group_size", 1) if format == "grouped_int2" else 0
    if format == "unstructured_fp16_csr16" and shape[1] > 65536:
        raise ValueError("CSR16 cannot address more than 65536 columns")
    return block, group


def _capacity(shape, format, block_size):
    return math.prod(_block_grid(shape, block_size) if format in _BLOCK else shape)


def _unit_size(format, block_size):
    if format == "block_fp16":
        return 2 * block_size ** 2
    if format == "block_fp8":
        return block_size ** 2 + 2
    if format == "unstructured_fp16_csr16":
        return 4
    return 2


def _lengths(shape, format, block_size, group_size, selected, padding):
    """Component lengths in wire order. The caller validates the format/layout."""
    n = math.prod(shape)
    if format == "dense_fp16":
        return (2 * n, 0, 0, 0, 0, 0)
    if format == "ternary_trit5":
        return (_ceil_div(n, 5), 0, 0, 0, 2, 0)
    if format == "ternary_2bit":
        return (_ceil_div(n, 4), 0, 0, 0, 2, 0)
    if format == "grouped_int2":
        return (_ceil_div(n, 4), 0, 0, 0, 2 * _ceil_div(n, group_size), 0)
    if format == "unstructured_fp16_bitmask":
        return (2 * selected, _ceil_div(n, 8), 0, 0, 0, padding)
    if format == "unstructured_fp16_csr16":
        return (2 * selected, 0, 2 * selected, 4 * (shape[0] + 1), 0, padding)
    bitmap = _ceil_div(_capacity(shape, format, block_size), 8)
    if format == "block_fp16":
        return (2 * selected * block_size ** 2, bitmap, 0, 0, 0, padding)
    return (selected * block_size ** 2, bitmap, 0, 0, 2 * selected, padding)


def _check_counts(shape, format, block_size, selected, padding):
    capacity = _capacity(shape, format, block_size)
    if format in _SPARSE or format in _BLOCK:
        selected = _integer(selected, "selected_count", 0, capacity)
        padding = _integer(padding, "padding_bytes", 0, min(
            _UINT32_MAX, _unit_size(format, block_size) - 1
        ))
    else:
        if selected is not None:
            _integer(selected, "selected_count", capacity, capacity)
        selected = capacity
        padding = _integer(padding, "padding_bytes", 0, 0)
    return selected, padding


def serialized_size(
    shape, format, *, selected_count=None, block_size=8, group_size=128, padding_bytes=0
) -> int:
    """Exact matrix stream size. Sparse formats require an explicit selected count."""
    shape, format = _shape(shape), _format(format)
    block, group = _layout(shape, format, block_size, group_size)
    selected, padding = _check_counts(shape, format, block, selected_count, padding_bytes)
    return _HEADER.size + sum(_lengths(shape, format, block, group, selected, padding))


@dataclass(frozen=True, slots=True)
class PackedMatrix:
    shape: tuple[int, int]
    format: str
    block_size: int
    group_size: int
    selected_count: int
    values: bytes
    mask: bytes = b""
    indices: bytes = b""
    row_ptr: bytes = b""
    scales: bytes = b""
    padding: bytes = b""

    def __post_init__(self):
        shape, format = _shape(self.shape), _format(self.format)
        if type(self.shape) is not tuple or format != self.format:
            raise ValueError("PackedMatrix requires a tuple shape and canonical format")
        block, group = _layout(shape, format, self.block_size, self.group_size)
        if (self.block_size, self.group_size) != (block, group):
            raise ValueError("non-canonical layout fields")
        parts = self.components
        if any(type(part) is not bytes for part in parts):
            raise TypeError("packed components must be immutable bytes")
        selected, padding = _check_counts(shape, format, block, self.selected_count, len(self.padding))
        if self.selected_count != selected:
            raise ValueError("missing selected_count")
        if tuple(map(len, parts)) != _lengths(shape, format, block, group, selected, padding):
            raise ValueError("component lengths do not match the matrix layout")
        if any(self.padding):
            raise ValueError("alignment padding must be zero")

    @property
    def components(self) -> tuple[bytes, ...]:
        return self.values, self.mask, self.indices, self.row_ptr, self.scales, self.padding

    @property
    def layout(self) -> str:
        return self.format

    @property
    def payload(self) -> bytes:
        """All component bytes following the matrix header."""
        return b"".join(self.components)

    @property
    def serialized_bytes(self) -> int:
        return _HEADER.size + sum(map(len, self.components))

    def to_bytes(self) -> bytes:
        header = _HEADER.pack(
            _MAGIC, _VERSION, _FORMAT_IDS[self.format], 0, *self.shape,
            self.block_size, self.group_size, self.selected_count, len(self.padding),
        )
        return b"".join((header, *self.components))

    serialize = to_bytes

    @classmethod
    def from_bytes(cls, stream: bytes) -> PackedMatrix:
        if type(stream) is not bytes or len(stream) < _HEADER.size:
            raise ValueError("invalid or truncated matrix stream")
        magic, version, code, flags, rows, cols, block, group, selected, padding = (
            _HEADER.unpack_from(stream)
        )
        if (magic, version, flags) != (_MAGIC, _VERSION, 0) or code not in _FORMAT_NAMES:
            raise ValueError("invalid matrix header")
        shape, format = _shape((rows, cols)), _FORMAT_NAMES[code]
        if _layout(shape, format, block, group) != (block, group):
            raise ValueError("non-canonical layout fields")
        _check_counts(shape, format, block, selected, padding)
        lengths = _lengths(shape, format, block, group, selected, padding)
        if len(stream) != _HEADER.size + sum(lengths):
            raise ValueError("truncated or extra bytes in matrix stream")
        parts, offset = [], _HEADER.size
        for size in lengths:
            parts.append(stream[offset:offset + size])
            offset += size
        packed = cls(shape, format, block, group, selected, *parts)
        _validate_content(packed)
        return packed


def _numpy(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype in (torch.bfloat16, torch.float8_e4m3fn):
            value = value.float()
        return value.numpy()
    return np.asarray(value)


def _numeric(value, name):
    array = _numpy(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _mask(value, shape):
    if value is None:
        raise ValueError("this format requires an explicit mask")
    array = _numpy(value)
    if array.dtype != np.bool_ or array.shape != shape:
        raise ValueError(f"mask must be boolean with shape {shape}")
    return array


def _fp16(values):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        encoded = values.astype("<f2")
    if not np.isfinite(encoded).all():
        raise ValueError("values exceed the finite FP16 range")
    return encoded


def _explicit_scale(value, shape):
    scale = _numeric(value, "scale")
    if shape == (1,) and scale.ndim == 0:
        scale = scale.reshape(1)
    if scale.shape != shape or (scale <= 0).any():
        raise ValueError(f"positive scale with shape {shape} required")
    scale = _fp16(scale)
    if (scale == 0).any():
        raise ValueError("explicit scale underflows FP16")
    return scale


def _fitted_scales(values, zero_scale):
    return _fp16(np.where(values > 0, np.maximum(values, _MIN_FP16), zero_scale))


def _pack_digits(digits, width, multipliers):
    digits = np.ravel(digits).astype(np.uint8, copy=False)
    tail = -digits.size % width
    if tail:
        digits = np.pad(digits, (0, tail))
    encoded = (digits.reshape(-1, width) * multipliers).sum(axis=1, dtype=np.uint8)
    return encoded.tobytes()


def _pack_int2(codes):
    return _pack_digits(codes, 4, np.array([1, 4, 16, 64], dtype=np.uint8))


def _pack_ternary(weights, format, scale, codes):
    if codes:
        if scale is None or not ((weights == -1) | (weights == 0) | (weights == 1)).all():
            raise ValueError("explicit ternary codes require -1/0/+1 and a scale")
        digits = weights.astype(np.int8).ravel() + 1
    if scale is None:
        scale = _fitted_scales(np.array([np.mean(np.abs(weights.astype(np.float64)))]), 1.0)
    else:
        scale = _explicit_scale(scale, (1,))
    if not codes:
        # Compare directly against the serialized threshold. This also avoids overflow
        # on conversion when a supplied scale is much smaller than the source weights.
        threshold = float(scale[0]) / 2
        digits = (weights > threshold).astype(np.uint8) + (weights >= -threshold)
    if format == "ternary_trit5":
        return _pack_digits(digits, 5, _TRIT_POWERS), scale.tobytes()
    return _pack_int2(digits), scale.tobytes()


def _pack_grouped_int2(weights, group_size, scale, codes):
    flat = weights.ravel()
    starts = np.arange(0, flat.size, group_size)
    groups = np.arange(flat.size) // group_size
    if scale is None:
        if codes:
            raise ValueError("explicit grouped int2 codes require one scale per group")
        maxima = np.maximum.reduceat(np.abs(flat.astype(np.float64)), starts)
        scale = _fitted_scales(maxima / 3.0, 0.0)
    else:
        scale = _explicit_scale(scale, starts.shape)
    if codes:
        if not ((0 <= flat) & (flat <= 3) & (flat == np.floor(flat))).all():
            raise ValueError("grouped int2 code IDs must be 0, 1, 2 or 3")
        digits = flat
    else:
        # Symmetric odd levels {-3, -1, +1, +3}, with thresholds at {-2, 0, +2}.
        # A fitted zero scale is canonical only for an all-zero group.
        step = scale[groups].astype(np.float32) * 2
        digits = (flat > -step).astype(np.uint8) + (flat >= 0) + (flat >= step)
        digits[step == 0] = 0
    return _pack_int2(digits), scale.tobytes()


def _tiles(weights, block_size):
    br, bc = _block_grid(weights.shape, block_size)
    rows, cols = weights.shape
    tail = (br * block_size - rows, bc * block_size - cols)
    if any(tail):
        weights = np.pad(weights, ((0, tail[0]), (0, tail[1])))
    return weights.reshape(br, block_size, bc, block_size).transpose(0, 2, 1, 3)


def _pack_block(weights, format, mask, block_size):
    if not mask.any():
        return b"", b""
    blocks = _tiles(weights, block_size)[mask]
    if format == "block_fp16":
        return _fp16(blocks).tobytes(), b""
    maxima = np.max(np.abs(blocks.astype(np.float64)), axis=(1, 2))
    scales = _fitted_scales(maxima / _FP8_MAX, 1.0)
    normalized = np.clip(blocks / scales.astype(np.float32)[:, None, None], -_FP8_MAX, _FP8_MAX)
    values = torch.from_numpy(normalized.astype(np.float32, copy=False))
    encoded = values.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return encoded.tobytes(), scales.tobytes()


def pack_matrix(
    W, format, *, mask=None, block_size=8, group_size=128, scale=None,
    codes=False, padding_bytes=0,
) -> PackedMatrix:
    """Encode a rank-2 matrix. Sparse masks explicitly pick the stored coordinates.

    `codes=True` plus an explicit scale stores ternary -1/0/+1 or 2-bit IDs 0..3.
    Otherwise source weights are quantized using the serialized FP16 scale.
    Blocks use a row-major bitmap over the lattice and store full zero-padded tiles.
    """
    format = _format(format)
    weights = _numeric(W, "matrix")
    shape = _shape(weights.shape)
    block, group = _layout(shape, format, block_size, group_size)
    if mask is not None and format not in _SPARSE and format not in _BLOCK:
        raise ValueError("mask is only accepted by sparse formats")
    if (scale is not None or codes) and format not in _TERNARY and format != "grouped_int2":
        raise ValueError("explicit scale and codes are only accepted by ternary and grouped int2")
    if not isinstance(codes, (bool, np.bool_)):
        raise ValueError("codes must be boolean")

    selected = math.prod(shape)
    if format in _SPARSE or format in _BLOCK:
        mask_shape = _block_grid(shape, block) if block else shape
        mask = _mask(mask, mask_shape)
        selected = int(np.count_nonzero(mask))
    _, padding = _check_counts(shape, format, block, selected, padding_bytes)
    bitmap = indices = row_ptr = scales = b""

    if format == "dense_fp16":
        values = _fp16(weights).tobytes()
    elif format in _TERNARY:
        values, scales = _pack_ternary(weights, format, scale, codes)
    elif format == "grouped_int2":
        values, scales = _pack_grouped_int2(weights, group, scale, codes)
    elif format in _BLOCK:
        values, scales = _pack_block(weights, format, mask, block)
        bitmap = np.packbits(mask, bitorder="little").tobytes()
    else:
        values = _fp16(weights[mask]).tobytes()
        if format == "unstructured_fp16_bitmask":
            bitmap = np.packbits(mask, bitorder="little").tobytes()
        else:
            _, cols = np.nonzero(mask)
            indices = cols.astype("<u2").tobytes()
            pointers = np.empty(shape[0] + 1, dtype="<u4")
            pointers[0] = 0
            np.cumsum(np.count_nonzero(mask, axis=1), out=pointers[1:])
            row_ptr = pointers.tobytes()
    return PackedMatrix(
        shape, format, block, group, selected, values, bitmap, indices, row_ptr, scales,
        bytes(padding),
    )


def _read_bitmap(data, count, selected):
    if count % 8 and data[-1] >> (count % 8):
        raise ValueError("bitmap has out-of-range set bits")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=count, bitorder="little")
    if np.count_nonzero(bits) != selected:
        raise ValueError("bitmap population does not match selected_count")
    return bits.view(np.bool_)


def _read_csr(packed):
    pointers = np.frombuffer(packed.row_ptr, dtype="<u4")
    cols = np.frombuffer(packed.indices, dtype="<u2")
    if pointers[0] or pointers[-1] != packed.selected_count or (pointers[1:] < pointers[:-1]).any():
        raise ValueError("invalid CSR row pointers")
    if (cols >= packed.shape[1]).any():
        raise ValueError("CSR column index is out of bounds")
    invalid_order = cols[1:] <= cols[:-1]
    boundaries = pointers[(pointers > 0) & (pointers < packed.selected_count)]
    invalid_order[boundaries - 1] = False
    if invalid_order.any():
        raise ValueError("CSR columns must increase strictly within each row")
    return pointers, cols


def _read_int2(data, count):
    stream = np.frombuffer(data, dtype=np.uint8)
    return ((stream[:, None] >> _BIT_SHIFTS) & 3).ravel()[:count]


def _validate_content(packed):
    """Validate canonical wire bytes and return the decoded sparse index, if any."""
    format = packed.format
    n = math.prod(packed.shape)
    scales = np.frombuffer(packed.scales, dtype="<f2")
    if not np.isfinite(scales).all() or np.signbit(scales).any():
        raise ValueError("scales must be finite and nonnegative")
    if format != "grouped_int2" and (scales == 0).any():
        raise ValueError("ternary and FP8 scales must be positive")
    if format == "ternary_trit5":
        trit_bytes = np.frombuffer(packed.values, dtype=np.uint8)
        if (trit_bytes >= 243).any() or (n % 5 and trit_bytes[-1] >= 3 ** (n % 5)):
            raise ValueError("invalid trit byte or nonzero trit padding")
        return None
    if format in {"ternary_2bit", "grouped_int2"}:
        code_bytes = np.frombuffer(packed.values, dtype=np.uint8)
        if n % 4 and code_bytes[-1] >> (2 * (n % 4)):
            raise ValueError("2-bit stream has nonzero padding")
        if format == "ternary_2bit" and (code_bytes & (code_bytes >> 1) & 0x55).any():
            raise ValueError("2-bit ternary stream uses the reserved fourth code")
        if format == "grouped_int2" and (scales == 0).any():
            zero_group = scales[np.arange(n) // packed.group_size] == 0
            if _read_int2(packed.values, n)[zero_group].any():
                raise ValueError("zero-scale int2 groups must use canonical zero IDs")
        return None

    if format == "block_fp8":
        values = np.frombuffer(packed.values, dtype=np.uint8)
        if ((values & 0x7F) == 0x7F).any():
            raise ValueError("non-finite E4M3FN values")
    else:
        values = np.frombuffer(packed.values, dtype="<f2")
        if not np.isfinite(values).all():
            raise ValueError("non-finite FP16 values")
    if format == "unstructured_fp16_csr16":
        return _read_csr(packed)
    if format == "unstructured_fp16_bitmask":
        return _read_bitmap(packed.mask, n, packed.selected_count)
    if format in _BLOCK:
        block = packed.block_size
        grid = _block_grid(packed.shape, block)
        selection = _read_bitmap(packed.mask, math.prod(grid), packed.selected_count).reshape(grid)
        remainder_rows, remainder_cols = (dim % block for dim in packed.shape)
        if remainder_rows or remainder_cols:
            row_ids, col_ids = np.nonzero(selection)
            bits = values.view("<u2") if format == "block_fp16" else values
            tiles = bits.reshape(-1, block, block)
            if remainder_rows and tiles[row_ids == grid[0] - 1, remainder_rows:, :].any():
                raise ValueError("nonzero row padding in a tail block")
            if remainder_cols and tiles[col_ids == grid[1] - 1, :, remainder_cols:].any():
                raise ValueError("nonzero column padding in a tail block")
        return selection
    return None


def unpack_matrix(packed: PackedMatrix) -> torch.Tensor:
    """Recover the encoded matrix as float32, including implicit sparse zeros."""
    selection = _validate_content(packed)
    shape, format = packed.shape, packed.format
    n = math.prod(shape)
    if format in _TERNARY:
        if format == "ternary_trit5":
            trit_bytes = np.frombuffer(packed.values, dtype=np.uint8)
            digits = ((trit_bytes[:, None] // _TRIT_POWERS) % 3).ravel()[:n]
        else:
            digits = _read_int2(packed.values, n)
        scale = float(np.frombuffer(packed.scales, dtype="<f2")[0])
        matrix = (digits.astype(np.float32) - 1) * scale
    elif format == "grouped_int2":
        digits = _read_int2(packed.values, n).astype(np.float32)
        scales = np.frombuffer(packed.scales, dtype="<f2").astype(np.float32)
        matrix = (2 * digits - 3) * scales[np.arange(n) // packed.group_size]
        matrix[matrix == 0] = 0  # Canonical +0 for the all-zero group.
    elif format == "dense_fp16":
        matrix = np.frombuffer(packed.values, dtype="<f2").astype(np.float32)
    elif format in _BLOCK:
        block = packed.block_size
        br, bc = selection.shape
        if format == "block_fp16":
            values = np.frombuffer(packed.values, dtype="<f2").astype(np.float32)
            tiles = values.reshape(-1, block, block)
        else:
            encoded = np.frombuffer(packed.values, dtype=np.uint8).copy()
            values = torch.from_numpy(encoded).view(torch.float8_e4m3fn).float().numpy()
            scales = np.frombuffer(packed.scales, dtype="<f2").astype(np.float32)
            tiles = values.reshape(-1, block, block) * scales[:, None, None]
        padded = np.zeros((br * block, bc * block), dtype=np.float32)
        layout = padded.reshape(br, block, bc, block).transpose(0, 2, 1, 3)
        layout[selection] = tiles
        return torch.from_numpy(padded[:shape[0], :shape[1]].copy())
    else:
        values = np.frombuffer(packed.values, dtype="<f2")
        matrix = np.zeros(shape, dtype=np.float32)
        if format == "unstructured_fp16_bitmask":
            matrix.ravel()[selection] = values
        else:
            pointers, cols = selection
            rows = np.repeat(np.arange(shape[0]), np.diff(pointers))
            matrix[rows, cols] = values
    return torch.from_numpy(matrix.reshape(shape))


def audit_packed(packed: PackedMatrix) -> dict:
    """Validate the stream and report its literal components and logical footprint."""
    selection = _validate_content(packed)
    n = math.prod(packed.shape)
    format = packed.format
    block = packed.block_size
    capacity = _capacity(packed.shape, format, block)
    selected = packed.selected_count
    selected_weights, tail_weights = selected, 0
    if format in _BLOCK:
        row_ids, col_ids = np.nonzero(selection)
        heights = np.minimum(block, packed.shape[0] - row_ids * block)
        widths = np.minimum(block, packed.shape[1] - col_ids * block)
        selected_weights = int((heights * widths).sum())
        tail_weights = selected * block ** 2 - selected_weights
    total = len(packed.to_bytes())
    component_lengths = dict(zip(
        ("value_bytes", "mask_bytes", "index_bytes", "row_ptr_bytes", "scale_bytes", "padding_bytes"),
        map(len, packed.components),
    ))
    return {
        "format": format,
        "shape": packed.shape,
        "parameter_count": n,
        "selected_count": selected,
        "selected_weights": selected_weights,
        "density": selected_weights / n,
        "selected_blocks": selected if block else None,
        "total_blocks": capacity if block else None,
        "block_density": selected / capacity if block else None,
        "block_size": block,
        "group_size": packed.group_size,
        "group_count": _ceil_div(n, packed.group_size) if packed.group_size else None,
        "group_tail_count": n % packed.group_size if packed.group_size else None,
        "tail_block_weights": tail_weights,
        "tail_block_value_bytes": tail_weights * (2 if format == "block_fp16" else 1),
        "header_bytes": _HEADER.size,
        **component_lengths,
        "payload_bytes": total - _HEADER.size,
        "serialized_bytes": total,
        "serialized_bits": 8 * total,
        "bits_per_parameter": 8 * total / n,
        "bits_per_parameter_without_alignment": 8 * (total - len(packed.padding)) / n,
        "dense_fp16_raw_bytes": 2 * n,
        "dense_fp16_raw_bits_per_parameter": 16,
        "dense_fp16_serialized_bytes": 2 * n + _HEADER.size,
        "value_encoding": "E4M3FN" if format == "block_fp8" else format,
    }


def _stream_size(stream):
    if isinstance(stream, PackedMatrix):
        return len(stream.to_bytes())
    if type(stream) is bytes:
        return len(stream)
    if isinstance(stream, (str, bytearray, memoryview)):
        raise TypeError("expected immutable bytes or packed matrices")
    size = 0
    for item in stream:
        if isinstance(item, PackedMatrix):
            size += len(item.to_bytes())
        elif type(item) is bytes:
            size += len(item)
        else:
            raise TypeError("stream collection must contain bytes or PackedMatrix objects")
    return size


def check_byte_match(left, right, *, left_fixed_bytes=0, right_fixed_bytes=0) -> bool:
    """Compare exact byte lengths of streams, optionally including external fixed bytes."""
    lhs = _integer(left_fixed_bytes, "left_fixed_bytes", maximum=None)
    rhs = _integer(right_fixed_bytes, "right_fixed_bytes", maximum=None)
    return _stream_size(left) + lhs == _stream_size(right) + rhs


def audit_model(
    packed_matrices: Iterable[PackedMatrix], *, fixed_weights=(), fixed_metadata=b"",
) -> dict:
    """Count serialized matrices and supplied common raw-FP16 tensors/metadata bytes."""
    if type(fixed_metadata) is not bytes:
        raise TypeError("fixed_metadata must be bytes")
    streams = [audit_packed(matrix) for matrix in packed_matrices]
    fixed_count = sum(_fp16(_numeric(weight, "fixed weight")).size for weight in fixed_weights)
    compressed_count = sum(stream["parameter_count"] for stream in streams)
    count = fixed_count + compressed_count
    matrix_bytes = sum(stream["serialized_bytes"] for stream in streams)
    total = matrix_bytes + 2 * fixed_count + len(fixed_metadata)
    if not count:
        raise ValueError("model parameter count must be positive")
    return {
        "matrix_count": len(streams),
        "matrix_parameter_count": compressed_count,
        "fixed_parameter_count": fixed_count,
        "parameter_count": count,
        "matrix_serialized_bytes": matrix_bytes,
        "fixed_weight_bytes": 2 * fixed_count,
        "fixed_metadata_bytes": len(fixed_metadata),
        "padding_bytes": sum(stream["padding_bytes"] for stream in streams),
        "serialized_bytes": total,
        "bits_per_parameter": 8 * total / count,
        "dense_fp16_raw_bytes": 2 * count,
        "dense_fp16_raw_bits_per_parameter": 16,
        "dense_fp16_serialized_bytes": 2 * count + len(streams) * _HEADER.size + len(fixed_metadata),
        "matrices": streams,
    }


class ByteBudgetError(ValueError):
    """No exact budget exists within the layout's bounded alignment rule."""

    def __init__(self, target, minimum, maximum):
        self.target_bytes = target
        self.minimum_serialized_bytes = minimum
        self.maximum_serialized_bytes = maximum
        super().__init__(f"byte target {target} outside the feasible range [{minimum}, {maximum}]")


@dataclass(frozen=True, slots=True)
class BudgetPlan:
    shape: tuple[int, int]
    format: str
    block_size: int
    selected_count: int
    capacity: int
    serialized_bytes: int
    padding_bytes: int
    nominal_density: float | None

    @property
    def selected_blocks(self) -> int:
        if self.format not in _BLOCK:
            raise ValueError("this plan uses individual values")
        return self.selected_count

    @property
    def total_blocks(self) -> int:
        if self.format not in _BLOCK:
            raise ValueError("this plan uses individual values")
        return self.capacity

    @property
    def density(self) -> float:
        """Selected unit fraction. See audit_packed for the logical weight density."""
        return self.selected_count / self.capacity

    @property
    def unpadded_bytes(self) -> int:
        return self.serialized_bytes - self.padding_bytes


@dataclass(frozen=True, slots=True)
class JointBudgetPlan:
    plans: tuple[BudgetPlan, ...]
    target_bytes: int | None
    fixed_bytes: int
    minimum_serialized_bytes: int
    maximum_serialized_bytes: int

    @property
    def serialized_bytes(self) -> int:
        return self.fixed_bytes + sum(plan.serialized_bytes for plan in self.plans)

    @property
    def padding_bytes(self) -> int:
        return sum(plan.padding_bytes for plan in self.plans)

    @property
    def unpadded_bytes(self) -> int:
        return self.serialized_bytes - self.padding_bytes

    @property
    def density(self) -> float:
        return sum(plan.selected_count for plan in self.plans) / sum(
            plan.capacity for plan in self.plans
        )


def _joint_budget(shapes, format, *, nominal_density, target_bytes, block_size, fixed_bytes):
    shapes = tuple(map(_shape, shapes))
    if not shapes:
        raise ValueError("at least one matrix is required")
    if (nominal_density is None) == (target_bytes is None):
        raise ValueError("provide exactly one of nominal_density and target_bytes")
    fixed_bytes = _integer(fixed_bytes, "fixed_bytes", maximum=None)
    block, _ = _layout(shapes[0], format, block_size, 128)
    unit = _unit_size(format, block)
    capacities = [_capacity(shape, format, block) for shape in shapes]
    bases = [serialized_size(shape, format, selected_count=0, block_size=block) for shape in shapes]
    total_capacity = sum(capacities)
    minimum = fixed_bytes + sum(bases)
    maximum = minimum + total_capacity * unit + unit - 1
    padding = 0
    if target_bytes is None:
        nominal_density = float(nominal_density)
        if not 0 <= nominal_density <= 1:
            raise ValueError("nominal_density must be in [0, 1]")
        # Keep each native comparison at its own nearest discrete density.
        selected_counts = [math.floor(nominal_density * limit + 0.5) for limit in capacities]
    else:
        target_bytes = _integer(target_bytes, "target_bytes", maximum=None)
        if not minimum <= target_bytes <= maximum:
            raise ByteBudgetError(target_bytes, minimum, maximum)
        selected_total, padding = divmod(target_bytes - minimum, unit)
        quotas = [divmod(selected_total * limit, total_capacity) for limit in capacities]
        selected_counts = [quotient for quotient, _ in quotas]
        residual = selected_total - sum(selected_counts)
        order = sorted(range(len(shapes)), key=lambda i: -quotas[i][1])
        for i in order[:residual]:
            selected_counts[i] += 1
    paddings = [0] * len(shapes)
    paddings[0] = padding
    plans = tuple(
        BudgetPlan(shape, format, block, count, capacity, base + count * unit + pad, pad,
                   nominal_density)
        for shape, count, capacity, base, pad in zip(
            shapes, selected_counts, capacities, bases, paddings, strict=True
        )
    )
    return JointBudgetPlan(plans, target_bytes, fixed_bytes, minimum, maximum)


def plan_block_budgets(
    shapes, format, *, nominal_density=None, target_bytes=None, block_size=8, fixed_bytes=0,
) -> JointBudgetPlan:
    """Nearest native density per lattice, or maximum joint content below a byte target.

    The target is over all matrix streams and fixed bytes. Every block of a format
    has a constant cost on the lattice, including tail tiles. The exact-target
    plan uses as many blocks as fit jointly, assigns them proportionally to the
    lattice sizes by largest remainder, then pads the first stream by less than
    one block cost. Infeasible targets raise ByteBudgetError with the bounds.
    """
    format = _format(format)
    if format not in _BLOCK:
        raise ValueError("block budget requires a block format")
    return _joint_budget(shapes, format, nominal_density=nominal_density,
                         target_bytes=target_bytes, block_size=block_size, fixed_bytes=fixed_bytes)


def plan_block_budget(
    shape, format, *, nominal_density=None, target_bytes=None, block_size=8,
) -> BudgetPlan:
    return plan_block_budgets(
        [shape], format, nominal_density=nominal_density, target_bytes=target_bytes,
        block_size=block_size,
    ).plans[0]


def plan_sparse_budgets(
    shapes, format, *, nominal_density=None, target_bytes=None, fixed_bytes=0,
) -> JointBudgetPlan:
    """Match actual unstructured streams on a shared footprint when feasible."""
    format = _format(format)
    if format not in _SPARSE:
        raise ValueError("sparse budget requires an unstructured format")
    return _joint_budget(shapes, format, nominal_density=nominal_density,
                         target_bytes=target_bytes, block_size=0, fixed_bytes=fixed_bytes)


def plan_sparse_budget(
    shape, format, *, nominal_density=None, target_bytes=None,
) -> BudgetPlan:
    return plan_sparse_budgets(
        [shape], format, nominal_density=nominal_density, target_bytes=target_bytes,
    ).plans[0]


def select_block_mask(W, k, *, block_size=8) -> torch.Tensor:
    """Pick the top k blocks by squared weight norm, breaking ties in lattice order."""
    weights = _numeric(W, "matrix")
    shape = _shape(weights.shape)
    block = _integer(block_size, "block_size", 1)
    grid = _block_grid(shape, block)
    k = _integer(k, "k", 0, math.prod(grid))
    tiles = _tiles(weights.astype(np.float64), block)
    scores = np.einsum("ijkl,ijkl->ij", tiles, tiles).ravel()
    ranked = np.argsort(-scores, kind="stable")
    mask = np.zeros(scores.shape, dtype=np.bool_)
    mask[ranked[:k]] = True
    return torch.from_numpy(mask.reshape(grid))
