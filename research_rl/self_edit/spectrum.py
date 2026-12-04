"""Read and analyze one local safetensors matrix without loading a model."""

import json
import math
import os
from pathlib import Path
import struct

import numpy as np


MODEL_KEYS = {
    "models--openai-community--gpt2": ("h.0.mlp.c_fc.weight", "transformer.h.0.mlp.c_fc.weight"),
    "models--gpt2": ("h.0.mlp.c_fc.weight", "transformer.h.0.mlp.c_fc.weight"),
    "models--Qwen--Qwen3.5-0.8B": (
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ),
}
_DTYPES = {"F16": "<f2", "BF16": "<u2", "F32": "<f4", "F64": "<f8"}


def _read_matrix(path, keys):
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Safetensors header length is missing")
        header_bytes = struct.unpack("<Q", prefix)[0]
        if not 2 <= header_bytes <= 16 * 1024 * 1024:
            raise ValueError("Safetensors header is outside the supported size")
        header = json.loads(stream.read(header_bytes))
        key = next((candidate for candidate in keys if candidate in header), None)
        if key is None:
            return None
        entry = header[key]
        shape = entry["shape"]
        dtype = np.dtype(_DTYPES[entry["dtype"]])
        if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape) or math.prod(shape) > 16_000_000:
            raise ValueError("Expected a bounded two-dimensional tensor")
        start, end = entry["data_offsets"]
        offset = 8 + header_bytes
        if not (0 <= start < end <= os.fstat(stream.fileno()).st_size - offset):
            raise ValueError("Tensor offsets are outside the local file")
        if end - start != math.prod(shape) * dtype.itemsize:
            raise ValueError("Tensor length disagrees with its dtype and shape")
        stream.seek(offset + start)
        payload = stream.read(end - start)
    stored = np.frombuffer(payload, dtype=dtype).reshape(shape)
    if entry["dtype"] == "BF16":
        matrix = (stored.astype(np.uint32) << 16).view(np.float32)
    else:
        matrix = stored.astype(np.float64 if entry["dtype"] == "F64" else np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Cached matrix contains non-finite weights")
    return matrix, {"tensor": key, "dtype": entry["dtype"], "shape": shape, "tensor_bytes_read": end - start}


def _frequency_selection(shape, k, generator):
    rows, columns = shape
    row, column = np.ogrid[:rows, :columns]
    ids = row * columns + column
    conjugates = ((-row) % rows) * columns + ((-column) % columns)
    pairs = np.flatnonzero(ids < conjugates)
    singles = np.flatnonzero(ids == conjugates)
    singleton_count = max(k % 2, k - 2 * len(pairs))
    pair_count = (k - singleton_count) // 2
    radius = (np.fft.fftfreq(rows)[:, None] ** 2 + np.fft.fftfreq(columns)[None, :] ** 2).ravel()
    low_pairs = pairs[np.argsort(radius[pairs], kind="stable")[:pair_count]]
    low_singles = singles[np.argsort(radius[singles], kind="stable")[:singleton_count]]
    random_pairs = generator.choice(pairs, size=pair_count, replace=False)
    random_singles = generator.choice(singles, size=singleton_count, replace=False)
    return {"lowfreq": (low_singles, low_pairs), "random_freq": (random_singles, random_pairs)}


def _energy(matrix, selection):
    spectrum = np.fft.fft2(matrix.astype(np.float64, copy=False), norm="ortho").ravel()
    total = float(np.einsum("ij,ij->", matrix, matrix, dtype=np.float64))
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Matrix has no finite spectral energy")
    # Orthogonal real-mode projection includes each conjugate pair in full.
    result = {"weight_frobenius_l2": math.sqrt(total), "dc_energy_fraction": float(abs(spectrum[0]) ** 2) / total}
    for name, (singles, pairs) in selection.items():
        power = np.abs(spectrum[singles]) ** 2
        pair_power = np.abs(spectrum[pairs]) ** 2
        captured = min(1., float(power.sum(dtype=np.float64) + 2 * pair_power.sum(dtype=np.float64)) / total)
        result[name] = {
            "real_dof": int(len(singles) + 2 * len(pairs)),
            "self_conjugates": len(singles),
            "conjugate_pairs": len(pairs),
            "energy_fraction": captured,
            "relative_reconstruction_frobenius_error": math.sqrt(1 - captured),
        }
    return result


def _cache_roots():
    roots = [Path.home() / ".cache/huggingface/hub"]
    if value := os.getenv("HF_HOME"):
        roots.insert(0, Path(value).expanduser() / "hub")
    if value := os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE"):
        roots.insert(0, Path(value).expanduser())
    return dict.fromkeys(roots)


def real_weight_spectrum(k, seed):
    attempts = []
    for root in _cache_roots():
        for model_dir, keys in MODEL_KEYS.items():
            model = root / model_dir
            for snapshot in sorted((model / "snapshots").glob("*")):
                for shard in sorted(snapshot.glob("*.safetensors")):
                    try:
                        if not shard.resolve(strict=True).is_relative_to(model.resolve()):
                            raise ValueError("Safetensors symlink leaves its model cache")
                        loaded = _read_matrix(shard, keys)
                        if loaded is None:
                            continue
                        matrix, metadata = loaded
                        if not 1 <= k <= math.prod(matrix.shape):
                            raise ValueError("Requested real DOF exceeds the cached matrix shape")
                        generator = np.random.default_rng(seed)
                        modes = _frequency_selection(matrix.shape, k, generator)
                        permuted = matrix[np.ix_(
                            generator.permutation(matrix.shape[0]), generator.permutation(matrix.shape[1]),
                        )]
                        return {
                            "status": "completed",
                            "offline": True,
                            "device": "cpu",
                            "cache_repository": model_dir.removeprefix("models--").replace("--", "/"),
                            "snapshot": snapshot.name,
                            "shard": shard.name,
                            "seed": seed,
                            "equal_real_dof": k,
                            **metadata,
                            "original": _energy(matrix, modes),
                            "row_column_permuted": _energy(permuted, modes),
                        }
                    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
                        attempts.append(f"{model_dir}/{snapshot.name}/{shard.name}: {error}")
    return {
        "status": "skipped",
        "offline": True,
        "reason": "No safely readable cached GPT-2 or Qwen3.5-0.8B projection tensor was found",
        "read_errors": attempts,
    }
