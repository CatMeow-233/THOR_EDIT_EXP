#!/usr/bin/env python3
"""Measure BF16, native FP8, and compiled BF16 matmul per CUDA device.

Two independent hosts (run on each host separately):
    python3 -B scripts/gpu/matmul_speed_benchmark.py --devices cuda:0
Two explicitly selected devices on one host (run sequentially):
    python3 -B scripts/gpu/matmul_speed_benchmark.py --devices cuda:0 cuda:1

Without CUDA, emit one NOT_TESTED JSON object and exit 2.
With CUDA, exit 0 when the requested devices and all their methods pass;
exit 1 for a failed, missing, or unsupported CUDA measurement.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import torch


_SHAPES = {
    "decode": (1, 4096, 4096),
    "mid": (64, 4096, 4096),
    "prefill": (512, 4096, 4096),
    "qwen3.5_0.8b_ffn": (128, 1024, 3584),
}
_QUICK_SHAPES = {
    "decode": (1, 64, 64),
    "mid": (4, 64, 64),
    "prefill": (16, 128, 128),
    "qwen3.5_0.8b_ffn": (8, 64, 224),
}
_BF16 = "cuda_bf16_eager"
_FP8 = "cuda_fp8_e4m3fn_eager"
_COMPILED = "cuda_bf16_torch_compile"


def _cuda_index(value: str) -> int:
    index = value.removeprefix("cuda:")
    if not index.isascii() or not index.isdecimal():
        raise argparse.ArgumentTypeError("select a CUDA device as cuda:N or N")
    return int(index)


def _unavailable(reason: str | Exception, *, status: str = "unsupported") -> dict:
    description = f"{type(reason).__name__}: {reason}" if isinstance(reason, Exception) else reason
    return {"status": status, "reason": description}


def _measure(operation, reference, device, flops, warmup, reps, error_limit) -> dict:
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    end_event.record()
    end_event.synchronize()
    for _ in range(warmup):
        operation()
        torch.cuda.synchronize(device)

    cuda_ms, wall_ms = [], []
    for _ in range(reps):
        start = perf_counter_ns()
        start_event.record()
        output = operation()
        end_event.record()
        end_event.synchronize()
        wall_ms.append((perf_counter_ns() - start) / 1e6)
        cuda_ms.append(start_event.elapsed_time(end_event))
    if output.device != device or output.dtype != torch.bfloat16 or output.shape != reference.shape:
        raise RuntimeError(f"unexpected output {output.device}/{output.dtype}/{tuple(output.shape)}")

    diff = output.to(device="cpu", dtype=torch.float64) - reference
    max_abs = float(diff.abs().max())
    relative_l2 = float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(reference))
    finite = math.isfinite(relative_l2) and math.isfinite(max_abs)
    kernel_median = median(cuda_ms)
    wall_median = median(wall_ms)
    accurate = finite and relative_l2 <= error_limit
    timing_pass = kernel_median > 0
    return {
        "status": "ok" if accurate and timing_pass else "failed",
        "output_dtype": "bfloat16",
        "warmup": warmup,
        "reps": reps,
        "median_ms": kernel_median,
        "p95_ms": quantiles(cuda_ms, n=20, method="inclusive")[18],
        "wall_median_ms": wall_median,
        "wall_p95_ms": quantiles(wall_ms, n=20, method="inclusive")[18],
        "dense_equivalent_flops": flops,
        "equivalent_gflops": flops / (kernel_median * 1e6) if kernel_median > 0 else None,
        "equivalent_tflops": flops / (kernel_median * 1e9) if kernel_median > 0 else None,
        "max_abs": max_abs if math.isfinite(max_abs) else None,
        "relative_l2": relative_l2 if math.isfinite(relative_l2) else None,
        "relative_l2_limit": error_limit,
        "accuracy_pass": accurate,
        "timing_pass": timing_pass,
    }


def _matmul(a, b):
    return torch.mm(a, b)


def _native_fp8(a, b):
    dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(dtype).max
    scale_a = (a.abs().amax() / fp8_max).clamp_min(torch.finfo(torch.float32).tiny)
    scale_b = (b.abs().amax() / fp8_max).clamp_min(torch.finfo(torch.float32).tiny)
    packed_a = (a / scale_a).clamp(-fp8_max, fp8_max).to(dtype).contiguous()
    # cuBLAS scaled MM expects a row-major LHS and a column-major RHS.
    packed_b = (b / scale_b).T.contiguous().clamp(-fp8_max, fp8_max).to(dtype).T

    scaled_mm = getattr(torch.nn.functional, "scaled_mm", None)
    scaling_type = getattr(torch.nn.functional, "ScalingType", None)
    if scaled_mm is not None and scaling_type is not None:
        recipe = scaling_type.TensorWise
        return (
            lambda: scaled_mm(
                packed_a, packed_b, scale_a, recipe, scale_b, recipe,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            ),
            "torch.nn.functional.scaled_mm",
        )
    legacy_scaled_mm = getattr(torch, "_scaled_mm", None)
    if legacy_scaled_mm is None:
        raise NotImplementedError("no native PyTorch FP8 scaled matrix multiplication API")
    return (
        lambda: legacy_scaled_mm(
            packed_a, packed_b, scale_a=scale_a, scale_b=scale_b,
            out_dtype=torch.bfloat16, use_fast_accum=False,
        ),
        "torch._scaled_mm",
    )


def _run_methods(a, b, timing, bf16_reason, fp8_reason, compile_bf16) -> dict:
    device = a.device
    methods = {}
    if bf16_reason is not None:
        methods[_BF16] = _unavailable(bf16_reason)
        methods[_COMPILED] = _unavailable(bf16_reason)
    else:
        try:
            start = perf_counter_ns()
            lhs, rhs = a.bfloat16().contiguous(), b.bfloat16().contiguous()
            torch.cuda.synchronize(device)
            cast_ms = (perf_counter_ns() - start) / 1e6
        except RuntimeError as exc:
            methods[_BF16] = methods[_COMPILED] = _unavailable(exc, status="failed")
        else:
            try:
                methods[_BF16] = _measure(lambda: _matmul(lhs, rhs), *timing, error_limit=0.02)
                methods[_BF16]["dtype_prepare_ms"] = cast_ms
            except RuntimeError as exc:
                methods[_BF16] = _unavailable(exc, status="failed")

            try:
                methods[_COMPILED] = compile_bf16(lhs, rhs, timing)
                methods[_COMPILED]["dtype_prepare_ms"] = cast_ms
            except (ImportError, NotImplementedError) as exc:
                methods[_COMPILED] = _unavailable(exc)
            except Exception as exc:
                methods[_COMPILED] = _unavailable(exc, status="failed")

    if fp8_reason is not None:
        methods[_FP8] = _unavailable(fp8_reason)
    else:
        try:
            start = perf_counter_ns()
            fp8_operation, api = _native_fp8(a, b)
            torch.cuda.synchronize(device)
            prepare_ms = (perf_counter_ns() - start) / 1e6
            methods[_FP8] = _measure(fp8_operation, *timing, error_limit=0.10)
            methods[_FP8].update(
                api=api, input_dtype="float8_e4m3fn", scale="FP32 tensorwise amax",
                a_layout="row major", b_layout="column major",
                quantization_and_layout_prepare_ms=prepare_ms,
            )
        except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
            methods[_FP8] = _unavailable(exc)

    baseline = methods[_BF16]
    for row in methods.values():
        if row["status"] == baseline["status"] == "ok":
            row["speedup_baseline"] = _BF16
            row["speedup"] = baseline["median_ms"] / row["median_ms"]
    return methods


def _compiled_bf16():
    compiled = None
    compiled_graphs = 0

    def benchmark(lhs, rhs, timing):
        nonlocal compiled, compiled_graphs
        wrapper_ms = None
        if compiled is None:
            if not hasattr(torch, "compile"):
                raise NotImplementedError("torch.compile is unavailable")
            start = perf_counter_ns()
            inductor = torch._dynamo.lookup_backend("inductor")

            def backend(graph, inputs):
                nonlocal compiled_graphs
                kernel = inductor(graph, inputs)
                compiled_graphs += 1
                return kernel

            compiled = torch.compile(_matmul, backend=backend, fullgraph=True, dynamic=False)
            wrapper_ms = (perf_counter_ns() - start) / 1e6

        device = lhs.device
        graphs_before = compiled_graphs
        start = perf_counter_ns()
        compiled(lhs, rhs)
        torch.cuda.synchronize(device)
        first_call_ms = (perf_counter_ns() - start) / 1e6
        if compiled_graphs == graphs_before:
            raise NotImplementedError("the Inductor backend did not compile this unique device/shape")

        result = _measure(lambda: compiled(lhs, rhs), *timing, error_limit=0.02)
        result.update(
            compiler="torch.compile/inductor",
            compile_wrapper_prepare_ms=wrapper_ms,
            compile_first_call_ms=first_call_ms,
            graphs_compiled=compiled_graphs - graphs_before,
        )
        return result

    return benchmark


@torch.inference_mode()
def _run_device(index: int, args) -> dict:
    device = torch.device("cuda", index)
    with torch.cuda.device(device):
        props = torch.cuda.get_device_properties(device)
        capability = (props.major, props.minor)
        bf16_supported = torch.cuda.is_bf16_supported(including_emulation=False)
        result = {
            "index": index,
            "device": str(device),
            "name": props.name,
            "capability": list(capability),
            "total_memory_bytes": props.total_memory,
            "native_bf16_supported": bf16_supported,
            "shapes": {},
        }
        if capability == (12, 0) and tuple(map(int, torch.version.cuda.split(".")[:2])) < (12, 8):
            result.update(status="NOT_TESTED", reason="sm_120 requires a CUDA build of at least 12.8")
            return result

        bf16_reason = None if bf16_supported else "torch reports native CUDA BF16 is unavailable"
        fp8_reason = bf16_reason
        if capability < (8, 9):
            fp8_reason = "native NVIDIA FP8 scaled matmul requires compute capability 8.9 or newer"

        g = torch.Generator(device="cpu").manual_seed(args.seed)
        shapes = _QUICK_SHAPES if args.quick else _SHAPES
        compile_bf16 = _compiled_bf16()
        for name, (m, k, n) in shapes.items():
            a = torch.randn(m, k, generator=g, dtype=torch.float32, device="cpu")
            b = torch.randn(k, n, generator=g, dtype=torch.float32, device="cpu")
            reference = torch.mm(a, b).double()
            row = {"m": m, "k": k, "n": n, "a_shape": [m, k], "b_shape": [k, n]}
            result["shapes"][name] = row
            try:
                start = perf_counter_ns()
                lhs, rhs = a.to(device), b.to(device)
                torch.cuda.synchronize(device)
                row["input_transfer_ms"] = (perf_counter_ns() - start) / 1e6
                timing = (reference, device, 2 * m * k * n, args.warmup, args.reps)
                row["methods"] = _run_methods(lhs, rhs, timing, bf16_reason, fp8_reason, compile_bf16)
            except RuntimeError as exc:
                row["methods"] = {
                    method: _unavailable(exc, status="failed") for method in (_BF16, _FP8, _COMPILED)
                }

    rows = [row for shape in result["shapes"].values() for row in shape["methods"].values()]
    result["measured_methods"] = sum("median_ms" in row for row in rows)
    statuses = {row["status"] for row in rows}
    if statuses == {"ok"}:
        result["status"] = "PASSED"
    elif "failed" in statuses:
        result["status"] = "FAILED"
    elif result["measured_methods"]:
        result["status"] = "PARTIAL"
    else:
        result["status"] = "NOT_TESTED"
    return result


def _emit(report: dict, path: Path | None) -> None:
    payload = json.dumps(report, indent=2, allow_nan=False)
    print(payload)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=_cuda_index, default=[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if len(set(args.devices)) != len(args.devices):
        parser.error("--devices must select distinct CUDA indices")
    if not -(1 << 63) <= args.seed < (1 << 64):
        parser.error("--seed is outside the supported torch.Generator range")
    if args.warmup is None:
        args.warmup = 2 if args.quick else 5
    if args.reps is None:
        args.reps = 5 if args.quick else 21
    if args.warmup < 1 or args.reps < 3:
        parser.error("--warmup must be at least 1 and --reps at least 3")

    report = {
        "script": "matmul_speed_benchmark",
        "host": platform.node(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "requested_devices": [f"cuda:{index}" for index in args.devices],
        "devices": [],
    }
    cuda_available = torch.cuda.is_available()
    if not cuda_available or torch.version.cuda is None:
        reason = ("torch.cuda.is_available() is False" if not cuda_available
                  else "PyTorch has no NVIDIA CUDA build")
        report.update(
            status="NOT_TESTED", reason=reason,
            measured_device_count=0,
        )
        _emit(report, args.out)
        return 2

    count = torch.cuda.device_count()
    missing = [f"cuda:{index}" for index in args.devices if index >= count]
    for index in args.devices:
        if index < count:
            try:
                report["devices"].append(_run_device(index, args))
            except RuntimeError as exc:
                report["devices"].append({
                    "device": f"cuda:{index}", **_unavailable(exc, status="FAILED"),
                })

    devices = report["devices"]
    measured = sum(bool(device.get("measured_methods")) for device in devices)
    success = not missing and all(device["status"] == "PASSED" for device in devices)
    if success:
        status = "SINGLE_DEVICE" if measured == 1 else "PASSED"
    elif any(device["status"] == "FAILED" for device in devices):
        status = "FAILED"
    else:
        status = "PARTIAL" if measured else "NOT_TESTED"
    report.update(
        status=status, cuda_visible_device_count=count, measured_device_count=measured,
        missing_devices=missing, seed=args.seed, quick=args.quick,
        timing={
            "warmup": args.warmup,
            "reps": args.reps,
            "clock": "CUDA events on the current stream around each completed call; includes "
                     "any GPU idle gap between events. Wall clock includes dispatch and synchronization.",
            "p95": "linear percentile of per-call times",
            "reference": "PyTorch CPU FP32 A[M,K] @ B[K,N] from the same seeded FP32 inputs",
            "excluded": "input generation/transfer, casts, FP8 quantization and layout, "
                        "torch.compile wrapper and first invocation, output readback and validation",
            "compile_first_call": "includes compilation, or loading from compiler cache, "
                                  "and the first synchronized execution",
            "speedup": "same device and shape: eager BF16 median CUDA time / method median CUDA time",
            "device_scope": "independent sequential runs, separate timing and memory per CUDA device",
        },
    )
    _emit(report, args.out)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
