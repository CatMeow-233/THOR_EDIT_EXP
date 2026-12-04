"""Synchronized matrix multiplication benchmarks on CPU and Apple GPU."""

from __future__ import annotations

import math
import os
import platform
from time import perf_counter_ns
from typing import Callable, Sequence

import numpy as np
import torch


_FULL_SHAPES = {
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
_CPU_BASELINE = "torch_cpu_fp32"
_SPARSE_BASELINE = "mlx_metal_fp16_masked_dense"
_SPARSE_METHOD = "mlx_metal_fp16_sparse_activation"
_SPARSE_TOTAL_BLOCKS = 8
_SPARSE_ACTIVE_FRACTION = 0.25
_RELATIVE_L2_LIMITS = {
    "fp32": 1e-4,
    "fp16": 3e-3,
    "bf16": 2e-2,
    "q8": 2e-2,
    "q4": 2e-1,
}


def _error_metrics(actual: np.ndarray, reference: np.ndarray) -> dict:
    if actual.shape != reference.shape:
        raise ValueError(f"output shape {actual.shape} differs from reference {reference.shape}")
    diff = actual.astype(np.float64) - reference
    ref_norm = float(np.linalg.norm(reference.astype(np.float64)))
    diff_norm = float(np.linalg.norm(diff))
    relative_l2 = diff_norm / ref_norm if ref_norm else (0.0 if diff_norm == 0 else math.inf)
    max_abs = float(np.max(np.abs(diff)))
    finite = math.isfinite(relative_l2) and math.isfinite(max_abs)
    return {
        "finite": finite,
        "max_abs": max_abs if math.isfinite(max_abs) else None,
        "relative_l2": relative_l2 if math.isfinite(relative_l2) else None,
    }


def check_sparse_equivalence(sparse: np.ndarray, masked_dense: np.ndarray) -> dict:
    """Check FP16 dispatches with the same mask, allowing for summation order."""
    metrics = _error_metrics(sparse, masked_dense)
    peak = float(np.max(np.abs(masked_dense)))
    abs_limit = 2e-3 * max(peak, float(np.finfo(np.float16).tiny))
    rel_limit = 1e-3
    return {
        **metrics,
        "pass": (
            metrics["finite"]
            and metrics["max_abs"] <= abs_limit
            and metrics["relative_l2"] <= rel_limit
        ),
        "max_abs_limit": abs_limit if math.isfinite(abs_limit) else None,
        "relative_l2_limit": rel_limit,
    }


def check_sparse_block_selection(k: int, active_block_ids: Sequence[int]) -> dict:
    """Require distinct in-range blocks covering exactly a quarter of K."""
    total = _SPARSE_TOTAL_BLOCKS
    active = len(active_block_ids)
    fraction = active / total
    divides_k = k > 0 and k % total == 0
    valid_ids = all(
        isinstance(block, (int, np.integer)) and not isinstance(block, bool) and 0 <= block < total
        for block in active_block_ids
    ) and len(set(active_block_ids)) == active
    return {
        "pass": divides_k and valid_ids and fraction == _SPARSE_ACTIVE_FRACTION,
        "total_blocks": total,
        "active_blocks": active,
        "block_size": k // total if divides_k else None,
        "active_fraction": fraction,
        "required_active_fraction": _SPARSE_ACTIVE_FRACTION,
        "valid_block_ids": valid_ids,
    }


def _select_active_blocks(rng: np.random.Generator) -> list[int]:
    return sorted(rng.choice(_SPARSE_TOTAL_BLOCKS, size=2, replace=False).tolist())


def _unavailable(reason: str | Exception) -> dict:
    description = f"{type(reason).__name__}: {reason}" if isinstance(reason, Exception) else reason
    return {"status": "unsupported", "reason": description}


def _measure(
    operation: Callable,
    finish: Callable,
    as_numpy: Callable,
    reference: np.ndarray,
    flops: int,
    warmup: int,
    reps: int,
    precision: str,
    *,
    actual_flops: int | None = None,
) -> dict:
    for _ in range(warmup):
        finish(operation())

    samples = []
    for _ in range(reps):
        start = perf_counter_ns()
        output = operation()
        finish(output)
        samples.append((perf_counter_ns() - start) / 1e6)

    median = float(np.median(samples))
    error = _error_metrics(as_numpy(output), reference)
    limit = _RELATIVE_L2_LIMITS[precision]
    accurate = error["finite"] and error["relative_l2"] <= limit
    if actual_flops is None:
        actual_flops = flops
    return {
        "status": "ok" if accurate else "failed",
        "precision": precision,
        "warmup": warmup,
        "reps": reps,
        "median_ms": median,
        "p95_ms": float(np.percentile(samples, 95)),
        "dense_equivalent_flops": flops,
        "equivalent_gflops": flops / (median * 1e6),
        "equivalent_tflops": flops / (median * 1e9),
        "actual_matmul_flops": actual_flops,
        "actual_matmul_gflops": actual_flops / (median * 1e6),
        "actual_matmul_tflops": actual_flops / (median * 1e9),
        **error,
        "relative_l2_limit": limit,
    }


def _torch_dense(
    methods: dict, device: str, a: torch.Tensor, b: torch.Tensor, timing: tuple, reason: str | None
) -> None:
    precisions = {"fp32": torch.float32, "bf16": torch.bfloat16}
    if device == "mps":
        precisions["fp16"] = torch.float16

    def finish(output):
        if device == "mps":
            torch.mps.synchronize()

    def as_numpy(output):
        if output.device.type != device or output.dtype != dtype:
            raise RuntimeError(f"unexpected {output.device}/{output.dtype} output")
        return output.to(device="cpu", dtype=torch.float32).numpy()

    for precision, dtype in precisions.items():
        name = f"torch_{device}_{precision}"
        if reason:
            methods[name] = _unavailable(reason)
            continue
        try:
            lhs = a.to(device=device, dtype=dtype).contiguous()
            rhs = b.to(device=device, dtype=dtype).contiguous()
            finish(None)
            methods[name] = _measure(
                lambda: torch.mm(lhs, rhs), finish, as_numpy, *timing, precision,
            )
        except (RuntimeError, NotImplementedError) as exc:
            methods[name] = _unavailable(exc)


def _mlx_array(mx, array: np.ndarray, dtype):
    gpu = mx.gpu
    return mx.contiguous(mx.array(array).astype(dtype, stream=gpu), stream=gpu)


def _mlx_methods(
    methods: dict, mx, mx_reason: str | None, a: np.ndarray, b: np.ndarray, timing: tuple
) -> None:
    for precision in ("fp16", "bf16", "q8", "q4"):
        name = f"mlx_metal_{precision}"
        if mx_reason:
            methods[name] = _unavailable(mx_reason)
            continue
        gpu = mx.gpu
        dtype = mx.bfloat16 if precision == "bf16" else mx.float16
        try:
            lhs = _mlx_array(mx, a, dtype)
            if precision in ("fp16", "bf16"):
                rhs = _mlx_array(mx, b, dtype)
                mx.eval(lhs, rhs)
                operation = lambda: mx.matmul(lhs, rhs, stream=gpu)
            else:
                bits = int(precision[1:])
                # MLX packs weights as [N, K] and contracts against their transpose.
                rhs = _mlx_array(mx, np.ascontiguousarray(b.T), dtype)
                packed = mx.quantize(rhs, group_size=64, bits=bits, mode="affine", stream=gpu)
                mx.eval(lhs, *packed)
                operation = lambda: mx.quantized_matmul(
                    lhs, *packed, transpose=True, group_size=64, bits=bits,
                    mode="affine", stream=gpu,
                )
            methods[name] = _measure(
                operation, mx.eval, lambda output: np.array(output.astype(mx.float32, stream=gpu)),
                *timing, precision,
            )
            if precision in ("q8", "q4"):
                methods[name].update(
                    weight_bits=bits, weight_group_size=64, weight_mode="affine",
                    packed_weight_orientation="B.T [N, K]",
                    packed_weight_dtype=str(packed[0].dtype),
                    packed_weight_shape=list(packed[0].shape),
                    activation_dtype="float16",
                )
        except (RuntimeError, ValueError, TypeError) as exc:
            methods[name] = _unavailable(exc)


def _mlx_sparse(
    methods: dict,
    mx,
    mx_reason: str | None,
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    warmup: int,
    reps: int,
) -> dict:
    m, k = a.shape
    n = b.shape[1]
    flops = 2 * m * k * n
    active_blocks = _select_active_blocks(rng)
    selection = check_sparse_block_selection(k, active_blocks)
    sparse = {
        "status": "unsupported",
        "total_blocks": selection["total_blocks"],
        "block_size": selection["block_size"],
        "active_block_ids": active_blocks,
        "active_fraction": selection["active_fraction"],
        "zero_fraction": 1 - selection["active_fraction"],
        "active_k": None,
        "block_selection": selection,
        "mask": "seeded fixed equal contiguous K-axis blocks, shared by all rows; zero-based IDs",
        "dense_method": _SPARSE_BASELINE,
        "packed_method": _SPARSE_METHOD,
        "fixed_indices_prepacked": True,
        "gather_in_timing": False,
        "scatter_in_timing": False,
        "actual_matmul_flops": None,
        "dense_equivalent_flops": flops,
    }
    if not selection["pass"]:
        reason = "selection must cover exactly 25% of K with distinct, equal contiguous blocks"
        sparse.update(status="failed", reason=reason)
        for name in (_SPARSE_BASELINE, _SPARSE_METHOD):
            methods[name] = {"status": "failed", "reason": reason}
        return sparse

    block_size = selection["block_size"]
    kept = len(active_blocks) * block_size
    packed_flops = 2 * m * kept * n
    sparse.update(active_k=kept, actual_matmul_flops=packed_flops)
    if mx_reason:
        sparse["reason"] = mx_reason
        methods[_SPARSE_BASELINE] = _unavailable(mx_reason)
        methods[_SPARSE_METHOD] = _unavailable(mx_reason)
        return sparse

    indices = np.concatenate([
        np.arange(block * block_size, (block + 1) * block_size) for block in active_blocks
    ])
    a_masked = np.zeros_like(a)
    a_masked[:, indices] = a[:, indices]
    gpu = mx.gpu

    def as_numpy(output):
        return np.array(output.astype(mx.float32, stream=gpu))

    try:
        dense_a = _mlx_array(mx, a_masked, mx.float16)
        dense_b = _mlx_array(mx, b, mx.float16)
        packed_a = _mlx_array(mx, np.ascontiguousarray(a[:, indices]), mx.float16)
        packed_b = _mlx_array(mx, np.ascontiguousarray(b[indices]), mx.float16)
        mx.eval(dense_a, dense_b, packed_a, packed_b)

        def masked_dense():
            return mx.matmul(dense_a, dense_b, stream=gpu)

        def packed_sparse():
            return mx.matmul(packed_a, packed_b, stream=gpu)

        # Validate before warm-up or recording the speed of either dispatch.
        expected, actual = masked_dense(), packed_sparse()
        mx.eval(expected, actual)
        eq = check_sparse_equivalence(as_numpy(actual), as_numpy(expected))
        sparse["equivalence"] = eq
        if not eq["pass"]:
            sparse.update(status="failed", reason="packed output differs from masked-dense output")
            for name in (_SPARSE_BASELINE, _SPARSE_METHOD):
                methods[name] = {"status": "failed", "reason": sparse["reason"]}
            return sparse

        reference = a_masked @ b
        methods[_SPARSE_BASELINE] = _measure(
            masked_dense, mx.eval, as_numpy, reference, flops, warmup, reps, "fp16",
        )
        methods[_SPARSE_METHOD] = _measure(
            packed_sparse, mx.eval, as_numpy, reference, flops, warmup, reps, "fp16",
            actual_flops=packed_flops,
        )
        sparse["status"] = methods[_SPARSE_METHOD]["status"]
        sparse["speedup_vs_same_dtype_masked_dense"] = _speedup(
            methods, _SPARSE_METHOD, _SPARSE_BASELINE
        )
    except (RuntimeError, ValueError, TypeError) as exc:
        unavailable = _unavailable(exc)
        sparse.update(unavailable)
        methods.setdefault(_SPARSE_BASELINE, unavailable)
        methods[_SPARSE_METHOD] = unavailable
    return sparse


def _speedup(methods: dict, method: str, baseline: str) -> float | None:
    trial, base = methods[method], methods[baseline]
    if trial["status"] == base["status"] == "ok":
        return base["median_ms"] / trial["median_ms"]
    return None


def _capabilities():
    mps_reason = None
    if not torch.backends.mps.is_available():
        mps_reason = "torch.backends.mps.is_available() is False"
    elif os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        mps_reason = "PYTORCH_ENABLE_MPS_FALLBACK=1 permits CPU fallback"

    mx_reason = None
    try:
        import mlx.core as mx

        if not mx.metal.is_available():
            mx_reason = "mlx.core.metal.is_available() is False"
    except (ImportError, OSError, RuntimeError) as exc:
        mx = None
        mx_reason = _unavailable(exc)["reason"]
    return mps_reason, mx, mx_reason


@torch.inference_mode()
def run_matmul(seed: int, *, quick: bool = False) -> dict:
    """Run every supported backend on the full shapes, or the four smoke shapes."""
    mps_reason, mx, mx_reason = _capabilities()
    warmup, reps = (2, 5) if quick else (5, 21)
    mask_rng = np.random.default_rng(seed % (1 << 64))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shapes = {}
    for name, (m, k, n) in (_QUICK_SHAPES if quick else _FULL_SHAPES).items():
        a = torch.randn(m, k, generator=generator, dtype=torch.float32, device="cpu")
        b = torch.randn(k, n, generator=generator, dtype=torch.float32, device="cpu")
        a_np, b_np = a.numpy(), b.numpy()
        timing = (a_np @ b_np, 2 * m * k * n, warmup, reps)
        methods = {}
        _torch_dense(methods, "cpu", a, b, timing, None)
        _torch_dense(methods, "mps", a, b, timing, mps_reason)
        _mlx_methods(methods, mx, mx_reason, a_np, b_np, timing)
        sparse = _mlx_sparse(methods, mx, mx_reason, a_np, b_np, mask_rng, warmup, reps)
        for method, row in methods.items():
            if row["status"] == "ok":
                base = _SPARSE_BASELINE if method in (_SPARSE_BASELINE, _SPARSE_METHOD) else _CPU_BASELINE
                row["speedup_baseline"] = base
                row["speedup"] = _speedup(methods, method, base)
                if method in ("mlx_metal_q8", "mlx_metal_q4"):
                    row["speedup_vs_mlx_fp16"] = _speedup(methods, method, "mlx_metal_fp16")
        shapes[name] = {
            "m": m, "k": k, "n": n,
            "a_shape": [m, k], "b_shape": [k, n],
            "methods": methods, "sparse_activation": sparse,
        }

    method_rows = [row for shape in shapes.values() for row in shape["methods"].values()]
    checked = [row for row in method_rows if "relative_l2_limit" in row]
    accuracy_failures = sum(row["status"] != "ok" for row in checked)
    failed_methods = sum(row["status"] == "failed" for row in method_rows)
    baselines_ok = sum(shape["methods"][_CPU_BASELINE]["status"] == "ok" for shape in shapes.values())
    equivalences = [
        shape["sparse_activation"]["equivalence"] for shape in shapes.values()
        if "equivalence" in shape["sparse_activation"]
    ]
    sparse_passed = sum(row["pass"] for row in equivalences)
    selections = [shape["sparse_activation"]["block_selection"] for shape in shapes.values()]
    selections_passed = sum(row["pass"] for row in selections)
    return {
        "exp_matmul_speed": {
            "seed": seed,
            "quick": quick,
            "machine": {
                "hostname": platform.node(),
                "platform": platform.platform(),
                "machine": platform.machine(),
                "logical_cpus": os.cpu_count(),
                "torch": str(torch.__version__),
                "torch_cpu_threads": torch.get_num_threads(),
                "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
                "numpy": np.__version__,
                "mps_available": torch.backends.mps.is_available(),
                "mlx": getattr(mx, "__version__", None),
                "metal_device": mx.device_info(mx.gpu) if mx_reason is None else None,
            },
            "timing": {
                "warmup": warmup,
                "reps": reps,
                "clock": "perf_counter_ns wall time, including dispatch through completion",
                "synchronization": "CPU blocking, MPS synchronize, MLX Metal mx.eval every call",
                "p95": "linear percentile of per-call wall times",
                "excluded": "FP32 input generation, reference, transfers, casts, weight quantization, "
                            "layout and fixed-mask packing, output readback and error checks",
                "reference": "NumPy CPU FP32 A[M,K] @ B[K,N] from identical seeded FP32 inputs",
                "sparse_reference": "same CPU FP32 calculation with the same activation mask",
                "speedup": "baseline median / method median for identical shape and mask; "
                           "default unmasked baseline is PyTorch CPU FP32",
                "flops": "2*M*K*N dense-equivalent, 2*M*active_K*N for packed sparse; "
                         "quantized throughput uses the same GEMM operation count",
            },
            "shapes": shapes,
        },
        "gates": {
            "matmul_numeric_accuracy": {
                "pass": baselines_ok == len(shapes) and failed_methods == 0,
                "checked_methods": len(checked),
                "accuracy_failures": accuracy_failures,
                "max_relative_l2_fraction_of_limit": max(
                    (row["relative_l2"] / row["relative_l2_limit"] for row in checked
                     if row["relative_l2"] is not None),
                    default=None,
                ),
                "failed_methods": failed_methods,
                "unsupported_methods": sum(row["status"] == "unsupported" for row in method_rows),
                "cpu_fp32_baselines_passed": baselines_ok,
                "required_cpu_fp32_baselines": len(shapes),
            },
            "matmul_sparse_equivalence": {
                "pass": sparse_passed == len(shapes),
                "shapes_checked": len(equivalences),
                "shapes_passed": sparse_passed,
                "required_shapes": len(shapes),
                "max_relative_l2": max(
                    (row["relative_l2"] for row in equivalences if row["relative_l2"] is not None),
                    default=None,
                ),
                "max_abs": max(
                    (row["max_abs"] for row in equivalences if row["max_abs"] is not None),
                    default=None,
                ),
            },
            "matmul_sparse_block_selection": {
                "pass": selections_passed == len(shapes),
                "shapes_checked": len(selections),
                "shapes_passed": selections_passed,
                "required_active_fraction": _SPARSE_ACTIVE_FRACTION,
                "min_active_fraction": min(row["active_fraction"] for row in selections),
                "max_active_fraction": max(row["active_fraction"] for row in selections),
            },
        },
    }
