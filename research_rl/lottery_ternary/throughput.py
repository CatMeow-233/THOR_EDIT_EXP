"""Serial CPU linear microbenchmark with executable packed/sparse paths."""

from __future__ import annotations

import math
import os
import platform
import statistics
import subprocess
import time
from typing import Callable

import numpy as np
import torch
from torch.nn import functional as F

from .packed_formats import PackedMatrix, pack_matrix

_TRIT_POWERS = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
_TRIT_LOOKUP = ((np.arange(243, dtype=np.uint16)[:, None] // _TRIT_POWERS) % 3).astype(np.int8) - 1
_ACTIVATION_SCALE = 1 / 16


def _unpack_blocks(record: bytes) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    packed = PackedMatrix.from_bytes(record)
    out_features, in_features = packed.shape
    block_size = packed.block_size
    if packed.format != "block_fp16" or out_features % block_size or in_features % block_size:
        raise ValueError("expected block_fp16 with no edge padding")
    grid_rows, grid_cols = out_features // block_size, in_features // block_size
    mask = np.unpackbits(np.frombuffer(packed.mask, np.uint8), count=grid_rows * grid_cols, bitorder="little")
    positions = torch.from_numpy(np.flatnonzero(mask))
    offsets = torch.arange(block_size)
    output_indices = ((positions[:, None] // grid_cols) * block_size + offsets).reshape(-1)
    input_indices = ((positions[:, None] % grid_cols) * block_size + offsets).reshape(-1)
    values = np.frombuffer(packed.values, dtype="<f2").astype(np.float32)
    blocks = torch.from_numpy(values.reshape(packed.selected_count, block_size, block_size))
    return out_features, input_indices, output_indices, blocks.transpose(1, 2)


def _block_linear(x: torch.Tensor, packed: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    out_features, input_indices, output_indices, blocks = packed
    gathered = x.index_select(1, input_indices).reshape(len(x), len(blocks), blocks.shape[1])
    partial = torch.bmm(gathered.transpose(0, 1), blocks)
    partial = partial.transpose(0, 1).reshape(len(x), -1)
    return x.new_zeros((len(x), out_features)).index_add_(1, output_indices, partial)


def _unpack_ternary5(record: bytes) -> tuple[torch.Tensor, float]:
    packed = PackedMatrix.from_bytes(record)
    if packed.format != "ternary_trit5":
        raise ValueError("expected ternary_trit5")
    weight_scale = float(np.frombuffer(packed.scales, dtype="<f2")[0])
    codes = np.frombuffer(packed.values, dtype=np.uint8)
    values = _TRIT_LOOKUP[codes].reshape(-1)[:math.prod(packed.shape)].reshape(packed.shape)
    return torch.from_numpy(np.ascontiguousarray(values.T)), weight_scale


def _ternary_int_mm(x: torch.Tensor, prepared: tuple[torch.Tensor, float]) -> torch.Tensor:
    weights, weight_scale = prepared
    activations = (x / _ACTIVATION_SCALE).to(torch.int8)
    integer_result = torch._int_mm(activations, weights)
    return integer_result.float().mul_(weight_scale * _ACTIVATION_SCALE)


def _ternary_index_prepare(record: bytes) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    weights, weight_scale = _unpack_ternary5(record)
    inputs, outputs = torch.nonzero(weights, as_tuple=True)
    return weights.shape[1], inputs, outputs, weights[inputs, outputs].to(torch.int32), weight_scale


def _ternary_index_linear(
    x: torch.Tensor, prepared: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, float],
) -> torch.Tensor:
    out_features, inputs, outputs, signs, weight_scale = prepared
    activations = (x / _ACTIVATION_SCALE).to(torch.int32)
    values = activations.index_select(1, inputs) * signs
    result = activations.new_zeros((len(x), out_features)).index_add_(1, outputs, values)
    return result.float().mul_(weight_scale * _ACTIVATION_SCALE)


def _csr_components(record: bytes) -> tuple[tuple[int, int], torch.Tensor, torch.Tensor, torch.Tensor]:
    packed = PackedMatrix.from_bytes(record)
    if packed.format != "unstructured_fp16_csr16":
        raise ValueError("expected unstructured_fp16_csr16")
    offsets = torch.from_numpy(np.frombuffer(packed.row_ptr, dtype="<u4").astype(np.int64))
    columns = torch.from_numpy(np.frombuffer(packed.indices, dtype="<u2").astype(np.int64))
    values = torch.from_numpy(np.frombuffer(packed.values, dtype="<f2").astype(np.float32))
    return packed.shape, offsets, columns, values


def _csr_prepare(record: bytes) -> torch.Tensor:
    shape, offsets, columns, values = _csr_components(record)
    return torch.sparse_csr_tensor(offsets, columns, values, size=shape, check_invariants=True)


def _csr_index_prepare(record: bytes) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    shape, offsets, columns, values = _csr_components(record)
    output_indices = torch.arange(shape[0]).repeat_interleave(offsets.diff(), output_size=len(columns))
    return shape[0], columns, output_indices, values


def _csr_index_linear(
    x: torch.Tensor, prepared: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    out_features, inputs, outputs, weights = prepared
    values = x.index_select(1, inputs) * weights
    return x.new_zeros((len(x), out_features)).index_add_(1, outputs, values)


def _measure(call: Callable, warmups: int, repeats: int) -> tuple[dict, object]:
    for _ in range(warmups):
        call()
    times = []
    for index in range(repeats):
        started = time.perf_counter_ns()
        result = call()
        times.append((time.perf_counter_ns() - started) / 1_000_000)
        if index < repeats - 1:
            del result
    return {
        "warmups": warmups,
        "repeats": repeats,
        "median_ms": statistics.median(times),
        "p95_ms": float(np.percentile(times, 95)),
        "samples_ms": times,
    }, result


def _errors(result: torch.Tensor, reference: torch.Tensor) -> dict[str, float | bool | None]:
    delta = (result.double() - reference).abs()
    max_abs = delta.max().item()
    max_ref = reference.abs().max().item()
    finite = bool(torch.isfinite(result).all()) and bool(torch.isfinite(reference).all())
    if not finite:
        return {"all_finite": False, "max_abs_error": None, "relative_max_error": None,
                "max_pointwise_relative_error": None}
    return {
        "all_finite": True,
        "max_abs_error": max_abs,
        "relative_max_error": max_abs / max(max_ref, 1e-12),
        "max_pointwise_relative_error": (delta / reference.abs().clamp_min(1e-12)).max().item(),
    }


def _gate(gates: dict, name: str, condition: bool, detail: object) -> None:
    gates[name] = {"pass": bool(condition), "detail": detail}


def _cpu_model() -> str:
    if platform.system() == "Darwin":
        result = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True, check=False)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return platform.processor() or platform.machine()


def _wire_sizes(record: bytes) -> dict[str, int]:
    packed = PackedMatrix.from_bytes(record)
    sizes = {f"{name}_bytes": len(getattr(packed, name)) for name in
             ("values", "mask", "indices", "row_ptr", "scales", "padding")}
    payload_bytes = sum(sizes.values())
    return {**sizes, "payload_bytes": payload_bytes, "header_bytes": len(record) - payload_bytes, "record_bytes": len(record)}


def _run_shape(width: int, seed: int, warmups: int, repeats: int, gates: dict) -> tuple[dict, list[dict]]:
    batch, block_size = 16, 32
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn(width, width, generator=generator) / math.sqrt(width)
    weight_fp16 = weight.half()
    activation_codes = torch.randint(-32, 33, (batch, width), generator=generator, dtype=torch.int8)
    x = activation_codes.float() * _ACTIVATION_SCALE
    x_fp16 = x.half()

    blocks_per_dim = width // block_size
    block_columns = torch.rand(blocks_per_dim, blocks_per_dim, generator=generator).argsort(dim=1)
    block_columns = block_columns[:, :max(1, blocks_per_dim // 4)].sort(dim=1).values
    block_rows = torch.arange(blocks_per_dim)[:, None].expand_as(block_columns)
    block_positions = torch.stack((block_rows.flatten(), block_columns.flatten()), dim=1)
    block_mask = torch.zeros(blocks_per_dim, blocks_per_dim, dtype=torch.bool)
    block_mask[block_positions[:, 0], block_positions[:, 1]] = True
    rounded_weight = weight_fp16.float()
    block_dense = rounded_weight * block_mask.repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)

    columns = torch.rand(width, width, generator=generator).topk(width // 8, dim=1).indices.sort(dim=1).values
    csr_mask = torch.zeros_like(weight, dtype=torch.bool).scatter_(1, columns, True)
    csr_dense = rounded_weight * csr_mask

    ternary_scale = float(np.float16(1 / math.sqrt(width)))
    ternary_threshold = 0.5 * ternary_scale
    ternary = (weight.abs() >= ternary_threshold).to(torch.int8) * weight.sign().to(torch.int8)
    ternary_dense = ternary.float().mul_(ternary_scale)

    dense_controls = {
        "dense_fp32": weight,
        "dense_fp16": weight_fp16,
        "dense_block_matched_fp32": block_dense,
        "dense_csr_matched_fp32": csr_dense,
        "dense_ternary_matched_fp32": ternary_dense,
    }
    references = {name: F.linear(x.double(), values.double()) for name, values in dense_controls.items()}
    rows: list[dict] = []

    def timing(name: str, phase: str, call: Callable, implementation: str, **metadata: object) -> object:
        stats, result = _measure(call, warmups, repeats)
        row = {"name": name, "width": width, "phase": phase, "implementation": implementation, **metadata, **stats}
        rows.append(row)
        valid = len(stats["samples_ms"]) == repeats and all(
            math.isfinite(value) and value > 0 for value in stats["samples_ms"]
        ) and stats["p95_ms"] >= stats["median_ms"]
        _gate(gates, f"{width}_{name}_timing", valid, {"warmups": warmups, "repeats": repeats})
        return result

    def linear(
        name: str, call: Callable, implementation: str, reference_name: str, executed_positions: int,
        *, input_dtype: str = "torch.float32", core_dtype: str = "torch.float32", **metadata: object,
    ) -> None:
        output = timing(name, "linear", call, implementation, reference=reference_name,
                        input_shape=[batch, width], weight_shape=[width, width], output_shape=[batch, width],
                        input_dtype=input_dtype, core_dtype=core_dtype, executed_weight_positions=executed_positions,
                        active_flops=2 * batch * executed_positions, native_fused_packed_kernel=False, **metadata)
        row = rows[-1]
        row["output_dtype"] = str(output.dtype)
        row["math_error"] = errors = _errors(output, references[reference_name])
        row["error_vs_original_fp32_weights"] = _errors(output, references["dense_fp32"])
        tolerance = 5e-4 if output.dtype == torch.float16 else 1e-5
        passed = (tuple(output.shape) == (batch, width) and errors["all_finite"]
                  and errors["relative_max_error"] <= tolerance)
        _gate(gates, f"{width}_{name}_math", passed, {**errors, "relative_max_tolerance": tolerance})

    full_count = weight.numel()
    for name, dense_weight in dense_controls.items():
        activations = x_fp16 if dense_weight.dtype == torch.float16 else x
        linear(name, lambda: F.linear(activations, dense_weight), "torch.nn.functional.linear", name, full_count,
               input_dtype=str(activations.dtype), core_dtype=str(dense_weight.dtype), native_torch_operator=True)

    block_record = timing("block_pack_once", "one_time_setup",
                          lambda: pack_matrix(weight, "block_fp16", mask=block_mask, block_size=block_size).to_bytes(),
                          "shared block_fp16 serialized record with FP16 values and bitmap")
    block_prepared = timing("block_decode_once", "one_time_setup", lambda: _unpack_blocks(block_record),
                            "binary decode of kept FP16 blocks into FP32 and materialization of gather/scatter indices")
    block_count = len(block_positions) * block_size**2
    block_implementation = "torch.index_select -> torch.bmm on kept blocks -> torch.index_add_"
    linear("block_prepacked", lambda: _block_linear(x, block_prepared), block_implementation,
           "dense_block_matched_fp32", block_count, decoding_in_timed_call=False, native_torch_operator=False,
           stored_values_dtype="torch.float16")
    linear("block_unpack_per_call", lambda: _block_linear(x, _unpack_blocks(block_record)),
           "binary decode -> " + block_implementation, "dense_block_matched_fp32", block_count,
           decoding_in_timed_call=True, native_torch_operator=False, stored_values_dtype="torch.float16")
    out_features, expanded_inputs, expanded_outputs, kept_blocks = block_prepared
    target_blocks = block_dense.unfold(0, block_size, block_size).unfold(1, block_size, block_size)
    blocks_match = torch.equal(kept_blocks.transpose(1, 2), target_blocks[block_rows.flatten(), block_columns.flatten()])
    offsets = torch.arange(block_size)
    indices_match = (torch.equal(expanded_inputs.reshape(-1, block_size), block_positions[:, 1, None] * block_size + offsets)
                     and torch.equal(expanded_outputs.reshape(-1, block_size), block_positions[:, 0, None] * block_size + offsets))
    block_wire = _wire_sizes(block_record)
    _gate(gates, f"{width}_block_payload", out_features == width and blocks_match and indices_match
          and 0 < block_count < full_count and block_wire["values_bytes"] == block_count * 2
          and block_wire["mask_bytes"] == (blocks_per_dim**2 + 7) // 8,
          {"stored_blocks": len(block_positions), "possible_blocks": blocks_per_dim**2, "value_count": block_count})

    csr_record = timing("csr_pack_once", "one_time_setup",
                        lambda: pack_matrix(weight, "unstructured_fp16_csr16", mask=csr_mask).to_bytes(),
                        "shared unstructured_fp16_csr16 serialized record")
    csr_error = None
    try:
        csr_ready = _csr_prepare(csr_record)
        torch.sparse.mm(csr_ready, x.T)
    except (NotImplementedError, RuntimeError) as error:
        csr_error = f"{type(error).__name__}: {str(error).splitlines()[0]}"
    if csr_error is None:
        csr_ready = timing("csr_decode_once", "one_time_setup", lambda: _csr_prepare(csr_record),
                           "binary decode into native torch CSR with FP32 values and int64 indices")
        linear("csr", lambda: torch.sparse.mm(csr_ready, x.T).T, "torch.sparse.mm with torch.sparse_csr input",
               "dense_csr_matched_fp32", columns.numel(), backend="torch_sparse_csr", native_torch_operator=True,
               decoding_in_timed_call=False, stored_values_dtype="torch.float16")
        csr_matches = csr_ready.layout == torch.sparse_csr and torch.equal(csr_ready.to_dense(), csr_dense)
        csr_runtime_bytes = (width + 1) * 8 + columns.numel() * (8 + 4)
    else:
        csr_ready = timing("csr_decode_once", "one_time_setup", lambda: _csr_index_prepare(csr_record),
                           "binary decode into nonzero values and expanded output indices for sparse reference")
        linear("csr", lambda: _csr_index_linear(x, csr_ready), "gather -> nonzero products -> scatter/add reference",
               "dense_csr_matched_fp32", columns.numel(), backend="sparse_index_reference", native_torch_operator=False,
               decoding_in_timed_call=False, stored_values_dtype="torch.float16")
        csr_matches = (torch.equal(csr_ready[1], columns.reshape(-1))
                       and torch.equal(csr_ready[2], torch.arange(width).repeat_interleave(columns.shape[1]))
                       and torch.equal(csr_ready[3], csr_dense.gather(1, columns).reshape(-1)))
        csr_runtime_bytes = columns.numel() * (8 + 8 + 4)
    csr_wire = _wire_sizes(csr_record)
    _gate(gates, f"{width}_csr_values", csr_matches and 0 < columns.numel() < full_count
          and csr_wire["values_bytes"] == columns.numel() * 2 and csr_wire["indices_bytes"] == columns.numel() * 2
          and csr_wire["row_ptr_bytes"] == (width + 1) * 4,
          {"stored_values": columns.numel(), "native_exception": csr_error})

    ternary_record = timing("ternary5_pack_once", "one_time_setup",
                            lambda: pack_matrix(ternary, "ternary_trit5", scale=ternary_scale, codes=True).to_bytes(),
                            "shared ternary_trit5 serialized record storing five weights per byte")
    decoded_ternary, decoded_scale = _unpack_ternary5(ternary_record)
    ternary_error = None
    prepare_ternary, ternary_linear = _unpack_ternary5, _ternary_int_mm
    ternary_implementation = "torch._int_mm (signed int8 operands, int32 accumulation) -> FP32 rescale"
    try:
        _ternary_int_mm(x, (decoded_ternary, decoded_scale))
    except (AttributeError, NotImplementedError, RuntimeError) as error:
        ternary_error = f"{type(error).__name__}: {str(error).splitlines()[0]}"
        prepare_ternary, ternary_linear = _ternary_index_prepare, _ternary_index_linear
        ternary_implementation = "signed int32 gather/products/scatter-add over nonzeros -> FP32 rescale"
    ternary_prepared = timing("ternary5_decode_once", "one_time_setup", lambda: prepare_ternary(ternary_record),
                              "ternary5 binary decode and preparation for the selected integer path")
    nonzero_trits = int(torch.count_nonzero(ternary))
    ternary_executed = full_count if ternary_error is None else nonzero_trits
    ternary_metadata = {"core_dtype": "int8 × int8 → int32" if ternary_error is None else "torch.int32",
                        "native_torch_operator": ternary_error is None, "int8_activation_grid_scale": _ACTIVATION_SCALE,
                        "includes_activation_conversion_and_output_rescale": True, "flop_field_counts_integer_ops": True}
    linear("ternary5_predecoded", lambda: ternary_linear(x, ternary_prepared), ternary_implementation,
           "dense_ternary_matched_fp32", ternary_executed, decoding_in_timed_call=False, **ternary_metadata)
    linear("ternary5_unpack_per_call", lambda: ternary_linear(x, prepare_ternary(ternary_record)),
           "binary decode -> " + ternary_implementation, "dense_ternary_matched_fp32", ternary_executed,
           decoding_in_timed_call=True, **ternary_metadata)
    ternary_wire = _wire_sizes(ternary_record)
    _gate(gates, f"{width}_ternary5_payload", torch.equal(decoded_ternary.T, ternary) and decoded_scale == ternary_scale
          and ternary_wire["values_bytes"] == (full_count + 4) // 5 and ternary_wire["scales_bytes"] == 2,
          {"encoded_weights": full_count, "nonzero_weights": nonzero_trits, "native_exception": ternary_error})
    _gate(gates, f"{width}_integer_grid", torch.equal((x / _ACTIVATION_SCALE).to(torch.int8), activation_codes)
          and torch.equal(x_fp16.float(), x) and width * int(activation_codes.abs().max()) < 2**31,
          {"int8_min": int(activation_codes.min()), "int8_max": int(activation_codes.max()), "scale": _ACTIVATION_SCALE})

    rows_by_name = {row["name"]: row for row in rows}
    for row in rows:
        if row["phase"] == "linear":
            reference_row = rows_by_name[row["reference"]]
            row["speedup_vs_matched_dense"] = reference_row["median_ms"] / row["median_ms"]
            row["speedup_vs_original_fp32"] = rows_by_name["dense_fp32"]["median_ms"] / row["median_ms"]

    shape = {
        "input_shape": [batch, width], "weight_shape": [width, width], "output_shape": [batch, width],
        "weight_tensors_per_path": 1, "dense_weight_positions_per_path": full_count,
        "uncompressed_common_parameter_count": 0, "bias_parameter_count": 0,
        "dense_fp32_weight_bytes": full_count * 4, "dense_fp16_weight_bytes": full_count * 2,
        "block": {"block_size": block_size, "kept_blocks": len(block_positions), "total_blocks": blocks_per_dim**2,
                  "kept_weight_positions": block_count, "format": "block_fp16", **block_wire,
                  "prepared_values_bytes": kept_blocks.numel() * kept_blocks.element_size(),
                  "prepared_indices_bytes": (expanded_inputs.numel() + expanded_outputs.numel()) * 8},
        "csr": {"stored_nonzeros": columns.numel(), "format": "unstructured_fp16_csr16", **csr_wire,
                "ready_representation_bytes": csr_runtime_bytes,
                "native_torch_sparse_csr": csr_error is None, "native_exception": csr_error},
        "ternary5": {"encoded_weights": full_count, "nonzero_weights": nonzero_trits, "weight_scale": ternary_scale,
                     "threshold": ternary_threshold, "format": "ternary_trit5", **ternary_wire,
                     "prepared_tensor_bytes": full_count if ternary_error is None else nonzero_trits * (8 + 8 + 4),
                     "native_torch_int_mm": ternary_error is None, "native_exception": ternary_error,
                     "skips_zero_weights": ternary_error is not None},
    }
    return shape, rows


def run_throughput(seed=0, device="cpu", *, quick=False) -> dict:
    """Measure single-thread CPU paths and return timings, byte counts, and accuracy gates.

    Formal mode runs square 512/1024 linear layers. Quick mode is a 128-wide smoke test.
    Packed byte records carry their own shapes; sizes exclude Python objects.
    """
    if torch.device(device).type != "cpu":
        raise ValueError("run_throughput requires a CPU device")
    started = time.perf_counter()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    widths = (128,) if quick else (512, 1024)
    warmups, repeats = (1, 3) if quick else (5, 12)
    gates: dict = {}
    shapes: dict = {}
    rows: list[dict] = []
    try:
        environment = {"cpu_model": _cpu_model(), "machine": platform.machine(), "platform": platform.platform(),
                       "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
                       "torch_intraop_threads": torch.get_num_threads(),
                       "torch_interop_threads_configured": torch.get_num_interop_threads(), "device": "cpu",
                       "blas_thread_environment": {name: os.environ.get(name) for name in
                                                   ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                                                    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
        with torch.inference_mode():
            for width in widths:
                shape, timings = _run_shape(width, seed, warmups, repeats, gates)
                shapes[str(width)] = shape
                rows.extend(timings)
    finally:
        torch.set_num_threads(previous_threads)
    elapsed = time.perf_counter() - started

    _gate(gates, "single_intraop_thread", environment["torch_intraop_threads"] == 1, environment["torch_intraop_threads"])
    _gate(gates, "shapes_and_serial_sampling", len(shapes) == len(widths)
          and all(row["warmups"] == warmups and row["repeats"] == repeats for row in rows),
          {"widths": list(widths), "warmups": warmups, "repeats": repeats})
    _gate(gates, "wall_budget_5_seconds", elapsed <= 5.0, {"wall_seconds": elapsed, "budget_seconds": 5.0})
    gates["all_passed"] = all(gate["pass"] for gate in gates.values())
    return {
        "status": "ok" if gates["all_passed"] else "failed", "seed": seed, "quick": quick,
        "environment": environment, "shapes": shapes, "rows": rows, "gates": gates, "wall_seconds": elapsed,
        "protocol": {
            "warmups": warmups, "repeats": repeats, "p95_method": "linear interpolation over individual call times",
            "timing": "serial synchronous CPU wall clock; the last measured output is checked for accuracy",
            "one_time_setup": "standalone samples of each setup cost, excluded from predecoded linear latency",
            "weight_source": "one deterministic Gaussian synthetic FP32 weight tensor per shape and seed",
            "input_source": "same seeded int8 grid interpreted as FP32, with an exact cast for the FP16 path",
            "dense_reference": "independent FP64 dense linear applied to the exact stored values for each path",
            "relative_max_error": "max absolute error / max absolute reference, denominator floor 1e-12",
            "max_pointwise_relative_error": "max over output elements of absolute error / max(absolute reference, 1e-12)",
            "active_flops": "two scalar multiply/add operations per executed weight position per input; integer analog for ternary",
            "storage": "weight tensor data, coordinates and binary headers only; excludes Python object overhead and timed temporaries",
            "sparse_scope": "shared FP16 sparse records decoded to FP32 arithmetic; CSR uses prepared native layout when supported",
            "float16_scope": "real FP16 torch CPU tensors and operator; CPU internal accumulation/kernel ISA uncharacterized",
            "ternary_scope": "packed bytes decode into integer computation; no native fused ternary5, BitNet or FP8 hardware path",
        },
    }
