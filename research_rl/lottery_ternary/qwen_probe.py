"""Equal-storage reconstruction of one locally cached Qwen projection."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
from time import perf_counter

import numpy as np
import torch

from .packed_formats import (
    PackedMatrix,
    audit_packed,
    check_byte_match,
    pack_matrix,
    plan_block_budget,
    plan_sparse_budget,
    select_block_mask,
    unpack_matrix,
)


_MODEL = "Qwen/Qwen3.5-0.8B"
_CACHE_MODEL = "models--Qwen--Qwen3.5-0.8B"
_KEY = "model.language_model.layers.0.mlp.gate_proj.weight"
_SHAPE = (3584, 1024)
_BLOCK = 8
_SPARSE_FORMAT = "unstructured_fp16_bitmask"
_OUTLIER_COUNT = 16
_OUTLIER_MULTIPLIER = 12.0


def _local_weight() -> tuple[np.ndarray, dict]:
    hf_home = Path(os.getenv("HF_HOME") or Path.home() / ".cache" / "huggingface")
    cache = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or hf_home / "hub")
    model_dir = cache.expanduser() / _CACHE_MODEL
    ref = model_dir / "refs" / "main"
    main = ref.read_text().strip() if ref.is_file() else None
    snapshots = sorted((model_dir / "snapshots").glob("*"), key=lambda path: (path.name != main, path.name))
    index_bytes = 0
    header_bytes = 0
    for snapshot in snapshots:
        index = snapshot / "model.safetensors.index.json"
        if index.is_file():
            raw_index = index.read_bytes()
            index_bytes += len(raw_index)
            filename = json.loads(raw_index)["weight_map"].get(_KEY)
            if filename is None:
                continue
            candidates = [snapshot / filename]
        else:
            candidates = sorted(snapshot.glob("*.safetensors"))
        for shard in candidates:
            if not shard.is_file():
                continue
            with shard.open("rb", buffering=0) as handle:
                size_bytes = handle.read(8)
                if len(size_bytes) != 8:
                    raise ValueError(f"Truncated safetensors header length in {shard}")
                header_size = struct.unpack("<Q", size_bytes)[0]
                if not 0 < header_size <= 100_000_000:
                    raise ValueError(f"Invalid safetensors header length in {shard}: {header_size}")
                raw_header = handle.read(header_size)
                header_bytes += len(size_bytes) + len(raw_header)
                if len(raw_header) != header_size:
                    raise ValueError(f"Truncated safetensors header in {shard}")
                tensor = json.loads(raw_header).get(_KEY)
                if tensor is None:
                    continue
                if tensor["shape"] != list(_SHAPE) or tensor["dtype"] != "BF16":
                    raise ValueError(f"Expected {_KEY} with BF16 shape {_SHAPE}, got {tensor}")
                start, stop = tensor["data_offsets"]
                payload_size = stop - start
                file_offset = 8 + header_size + start
                shard_size = os.fstat(handle.fileno()).st_size
                if start < 0 or payload_size != 2 * np.prod(_SHAPE) or file_offset + payload_size > shard_size:
                    raise ValueError(f"Invalid safetensors byte range for {_KEY}: {tensor['data_offsets']}")
                handle.seek(file_offset)
                payload = handle.read(payload_size)
                if len(payload) != payload_size:
                    raise ValueError(f"Truncated safetensors data for {_KEY} in {shard}")
            bf16 = np.frombuffer(payload, dtype="<u2")
            fp32_bits = bf16.astype(np.uint32)
            np.left_shift(fp32_bits, 16, out=fp32_bits)
            return fp32_bits.view(np.float32).reshape(_SHAPE), {
                "model": _MODEL,
                "tensor_key": _KEY,
                "revision": snapshot.name,
                "shard": str(shard),
                "resolved_shard": str(shard.resolve()),
                "index": str(index) if index.is_file() else None,
                "shape": list(_SHAPE),
                "stored_dtype": "BF16",
                "tensor_sha256": sha256(payload).hexdigest(),
                "tensor_file_offset_bytes": file_offset,
                "tensor_bytes_read": payload_size,
                "other_tensor_bytes_read": 0,
                "safetensors_header_bytes_read": header_bytes,
                "index_bytes_read": index_bytes,
                "shard_bytes": shard_size,
            }
    raise FileNotFoundError(f"No local snapshot of {_MODEL} contains {_KEY} in {model_dir}")


def _activation_splits(seed: int, quick: bool, channels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    profile_seed, calibration_seed, normal_seed, outlier_seed, stress_seed = np.random.SeedSequence(seed).spawn(5)
    profile_rng = np.random.default_rng(profile_seed)
    channel_std = profile_rng.permutation(np.geomspace(0.5, 2.0, channels, dtype=np.float32))
    rows = 8 if quick else 32

    def sample(stream: np.random.SeedSequence, std: np.ndarray) -> np.ndarray:
        noise = np.random.default_rng(stream).standard_normal((rows, channels), dtype=np.float32)
        return noise * std

    outlier_channels = np.sort(np.random.default_rng(outlier_seed).choice(channels, _OUTLIER_COUNT, replace=False))
    stress_std = channel_std.copy()
    stress_std[outlier_channels] *= _OUTLIER_MULTIPLIER
    calibration = sample(calibration_seed, channel_std)
    normal = sample(normal_seed, channel_std)
    outlier = sample(stress_seed, stress_std)
    return calibration, normal, outlier, {
        "generator": "NumPy default_rng (PCG64), separate SeedSequence child streams",
        "neutral_channel_std": "random permutation of geomspace(0.5, 2.0, 1024)",
        "neutral_std_sha256": sha256(channel_std).hexdigest(),
        "rows_per_split": rows,
        "fit_split": "calibration",
        "eval_splits": ["normal", "outlier"],
        "stream_spawn_keys": {
            "channel_std": list(profile_seed.spawn_key),
            "calibration": list(calibration_seed.spawn_key),
            "normal": list(normal_seed.spawn_key),
            "outlier_channels": list(outlier_seed.spawn_key),
            "outlier": list(stress_seed.spawn_key),
        },
        "split_sha256": {
            "calibration": sha256(calibration).hexdigest(),
            "normal": sha256(normal).hexdigest(),
            "outlier": sha256(outlier).hexdigest(),
        },
        "outlier_multiplier": _OUTLIER_MULTIPLIER,
        "outlier_channels": outlier_channels.tolist(),
    }


def _keep_masks(scores: np.ndarray, counts: tuple[int, ...]) -> list[np.ndarray]:
    """Select each requested count and break cutoff ties in flat index order."""
    cutoffs = tuple(scores.size - count for count in counts)
    partition = np.partition(scores, cutoffs)
    masks = []
    for count, cutoff in zip(counts, cutoffs, strict=True):
        threshold = partition[cutoff]
        keep = scores > threshold
        remaining = count - np.count_nonzero(keep)
        keep[np.flatnonzero(scores == threshold)[:remaining]] = True
        masks.append(keep)
    return masks


def _sum_squares(value: np.ndarray) -> float:
    return float(np.square(value).sum(dtype=np.float64))


def _errors(reference: np.ndarray, decoded: np.ndarray, denominator: float) -> dict:
    loss = _sum_squares(decoded - reference)
    return {"relative_frobenius": float(np.sqrt(loss / denominator)), "mse": loss / reference.size}


def _record_method(
    packed: PackedMatrix,
    stream: bytes,
    ternary_stream: bytes,
    pack_started: float,
    x_eval: torch.Tensor,
    references: tuple[np.ndarray, ...],
    denominators: tuple[float, ...],
    score: str,
) -> dict:
    restored = PackedMatrix.from_bytes(stream)
    decoded = unpack_matrix(restored)
    storage = audit_packed(restored)
    roundtrip = restored == packed and storage["serialized_bytes"] == len(stream)
    codec_seconds = perf_counter() - pack_started

    start = perf_counter()
    rows = references[1].shape[0]
    projected = (x_eval @ decoded.T).numpy()
    names = ("weight", "xw_normal", "xw_outlier")
    reconstructed = (decoded.numpy(), projected[:rows], projected[rows:])
    errors = {
        name: _errors(reference, approx, denominator)
        for name, reference, approx, denominator in zip(names, references, reconstructed, denominators, strict=True)
    }
    nonzeros = int(np.count_nonzero(reconstructed[0]))
    active = nonzeros if restored.format == "ternary_trit5" else storage["selected_weights"]
    if restored.format == "ternary_trit5":
        storage["padding_trits"] = 5 * storage["value_bytes"] - storage["parameter_count"]
        storage["scale_fp16"] = float(np.frombuffer(restored.scales, dtype="<f2")[0])
    return {
        "selection_score": score,
        "storage": {
            **storage,
            "total_bytes": len(stream),
            "bits_per_weight": 8 * len(stream) / storage["parameter_count"],
            "matched": check_byte_match(stream, ternary_stream),
            "active_weights": active,
            "active_rate": active / storage["parameter_count"],
            "reconstructed_nonzero_weights": nonzeros,
            "payload_sha256": sha256(stream).hexdigest(),
        },
        "errors": errors,
        "roundtrip_verified": roundtrip,
        "timing_seconds": {"encode_decode": codec_seconds, "evaluation_and_hash": perf_counter() - start},
    }


def _run(weight: np.ndarray, seed: int, quick: bool) -> dict:
    start = perf_counter()
    calibration, normal, outlier, activation_meta = _activation_splits(seed, quick, weight.shape[1])
    input_rms = np.sqrt(np.mean(calibration * calibration, axis=0))
    calibration_seconds = perf_counter() - start

    start = perf_counter()
    x_eval = torch.from_numpy(np.concatenate((normal, outlier)))
    target = (x_eval @ torch.from_numpy(weight).T).numpy()
    references = (weight, target[:normal.shape[0]], target[normal.shape[0]:])
    denominators = tuple(_sum_squares(reference) for reference in references)
    reference_seconds = perf_counter() - start

    start = perf_counter()
    ternary = pack_matrix(weight, "ternary_trit5")
    ternary_stream = ternary.to_bytes()
    budget = len(ternary_stream)
    methods = {
        "ternary_absmean": _record_method(
            ternary, ternary_stream, ternary_stream, start, x_eval, references, denominators,
            "absmean ternary rounding",
        ),
    }

    plans = {
        name: plan_block_budget(weight.shape, name, target_bytes=budget, block_size=_BLOCK)
        for name in ("block_fp16", "block_fp8")
    }
    plans["unstructured_fp16_matched"] = plan_sparse_budget(weight.shape, _SPARSE_FORMAT, target_bytes=budget)
    plans["unstructured_fp16_native_10pct"] = plan_sparse_budget(weight.shape, _SPARSE_FORMAT, nominal_density=0.10)
    matched_scalars = plans["unstructured_fp16_matched"].selected_count
    native_scalars = plans["unstructured_fp16_native_10pct"].selected_count

    selection_seconds = 0.0
    for score in ("magnitude", "wanda"):
        start = perf_counter()
        ranked_weight = weight if score == "magnitude" else weight * input_rms
        scalar_masks = _keep_masks(np.abs(ranked_weight).ravel(), (matched_scalars, native_scalars))
        masks = {
            name: select_block_mask(ranked_weight, plans[name].selected_blocks, block_size=_BLOCK)
            for name in ("block_fp16", "block_fp8")
        }
        masks["unstructured_fp16_matched"], masks["unstructured_fp16_native_10pct"] = (
            keep.reshape(weight.shape) for keep in scalar_masks
        )
        selection_seconds += perf_counter() - start

        for name, plan in plans.items():
            start = perf_counter()
            packed = pack_matrix(
                weight, plan.format, mask=masks[name], block_size=_BLOCK, padding_bytes=plan.padding_bytes,
            )
            stream = packed.to_bytes()
            methods[f"{name}_{score}"] = _record_method(
                packed, stream, ternary_stream, start, x_eval, references, denominators, score,
            )

    storage_rows = {name: method["storage"] for name, method in methods.items()}
    native = [storage_rows[f"unstructured_fp16_native_10pct_{score}"] for score in ("magnitude", "wanda")]
    native_bytes = native[0]["total_bytes"]
    component_keys = ("header_bytes", "value_bytes", "mask_bytes", "index_bytes", "row_ptr_bytes", "scale_bytes", "padding_bytes")
    audit = {
        "exact_storage_match": all(
            item["matched"] == (item["total_bytes"] == budget) == ("native_10pct" not in name)
            for name, item in storage_rows.items()
        ),
        "native_10pct_budget_excess_reported": all(
            item["total_bytes"] == native_bytes > budget and item["padding_bytes"] == 0 for item in native
        ),
        "serialize_then_reconstruct": all(method["roundtrip_verified"] for method in methods.values()),
        "planned_and_actual_storage_match": all(
            item["selected_count"] == plan.selected_count
            and item["padding_bytes"] == plan.padding_bytes
            and item["total_bytes"] == plan.serialized_bytes
            for name, plan in plans.items()
            for score in ("magnitude", "wanda")
            for item in (storage_rows[f"{name}_{score}"],)
        ),
        "shared_block_fp8_e4m3fn_storage": all(
            item["block_size"] == _BLOCK and item["value_encoding"] == "E4M3FN"
            and item["value_bytes"] == _BLOCK ** 2 * item["selected_blocks"]
            and item["scale_bytes"] == 2 * item["selected_blocks"]
            for name, item in storage_rows.items()
            if name.startswith("block_fp8_")
        ),
        "unstructured_activity_is_nonzero": all(
            item["active_weights"] == item["reconstructed_nonzero_weights"]
            for name, item in storage_rows.items()
            if name.startswith("unstructured_")
        ),
        "storage_component_sums": all(
            item["total_bytes"] == sum(item[key] for key in component_keys)
            for item in storage_rows.values()
        ),
        "independent_activation_splits": (
            len({tuple(key) for key in activation_meta["stream_spawn_keys"].values()}) == 5
            and len(set(activation_meta["split_sha256"].values())) == 3
            and not np.shares_memory(calibration, normal)
            and not np.shares_memory(calibration, outlier)
            and not np.shares_memory(normal, outlier)
        ),
        "finite_evaluation": all(
            np.isfinite(metric)
            for method in methods.values()
            for split in method["errors"].values()
            for metric in split.values()
        ),
    }
    return {
        "methods": methods,
        "activations": activation_meta,
        "selection_scores": {
            "magnitude": "abs(weight) for scalars, squared Frobenius norm for 8x8 blocks",
            "wanda": "abs(weight) times calibration-only input RMS for scalars, squared Frobenius norm after the same column scaling for 8x8 blocks",
            "tie_break": "ascending row-major index for scalars and block lattice",
        },
        "budget": {
            "comparison_bytes": budget,
            "comparison_bits_per_weight": 8 * budget / weight.size,
            "dense_bf16_bytes": weight.size * 2,
            "tensor_elements": weight.size,
            "common_uncompressed_parameter_elements_in_probe": 0,
            "common_uncompressed_parameter_bytes_in_probe": 0,
            "block_shape": [_BLOCK, _BLOCK],
            "native_10pct_elements": native_scalars,
            "native_10pct_fixed_encoding_min_bytes": native_bytes,
            "native_10pct_fixed_encoding_min_bits_per_weight": 8 * native_bytes / weight.size,
            "native_10pct_excess_bytes": native_bytes - budget,
            "matched_unstructured_elements": matched_scalars,
            "matched_unstructured_rate": matched_scalars / weight.size,
            "accounting_scope": "one shared PackedMatrix stream including shape header and all storage components; other model parameters outside probe",
        },
        "audit": audit,
        "timing_seconds": {
            "activation_generation_and_calibration": calibration_seconds,
            "dense_reference": reference_seconds,
            "selection": selection_seconds,
        },
    }


def _cpu_brand() -> str:
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=1,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def run_qwen_probe(seed=0, device="cpu", *, quick=False) -> dict:
    """Return JSON-ready storage and error observations for one CPU projection."""
    start = perf_counter()
    seed = int(seed)
    device = str(torch.device(device))
    result = {"seed": seed, "device": device, "quick": bool(quick), "methods": {}, "audit": {}}

    if torch.device(device).type != "cpu":
        return {
            **result, "status": "NOT_TESTED", "reason": "The local Qwen reconstruction probe supports CPU only.",
            "timing_seconds": {"total": perf_counter() - start},
        }

    load_start = perf_counter()
    try:
        weight, provenance = _local_weight()
    except FileNotFoundError as error:
        return {
            **result, "status": "NOT_TESTED", "reason": str(error),
            "timing_seconds": {"total": perf_counter() - start},
        }
    load_seconds = perf_counter() - load_start
    old_threads = torch.get_num_threads()
    if old_threads != 1:
        torch.set_num_threads(1)
    try:
        result.update(_run(weight, seed, quick))
        result["environment"] = {
            "cpu": _cpu_brand(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "torch_intraop_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "blas_environment": {
                key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
            },
        }
    finally:
        if old_threads != 1:
            torch.set_num_threads(old_threads)
    result["provenance"] = provenance
    result["audit"]["only_one_weight_payload_read"] = (
        provenance["tensor_bytes_read"] == 2 * weight.size and provenance["other_tensor_bytes_read"] == 0
    )
    result["audit"]["single_torch_intraop_thread"] = result["environment"]["torch_intraop_threads"] == 1
    result["status"] = "PASS" if all(result["audit"].values()) else "FAIL"
    result["timing_seconds"].update({"local_tensor_load": load_seconds, "total": perf_counter() - start})
    result["limitations"] = [
        "One layer-0 gate projection with synthetic inputs. Model capability, real tokens and full-model reconstruction are untested.",
        "Payloads are decoded to dense FP32 before XW. Timings measure this CPU probe, with no packed-kernel or hardware-speedup inference.",
        "The unstructured lower bound is for the specified raw bitmask plus FP16 format.",
    ]
    return result
