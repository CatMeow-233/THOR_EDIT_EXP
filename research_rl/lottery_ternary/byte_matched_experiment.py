"""Compare LM training and adaptation with actual serialized deployment bytes."""

from __future__ import annotations

import hashlib
import math
import platform
import struct
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call

from research_rl.optim_lab.lm_tasks import LMConfig, check_isolation, fingerprint_tensors, make_batches, make_model

from . import equivariant_searcher as search, packed_formats as packing
from .pruning_baselines import assert_shuffled, eligible_parameters, run_sparse, select_masks, validate_masks
from .ternary_bitnet import (
    BLOCK_SIZE,
    GROUP_SIZE,
    enable_per_token_a8,
    fp16_ste,
    fp8_block_ste,
    grouped_int2_ste,
    ternary_codes,
    ternary_weight_ste,
)


_ARCHITECTURES = {"2x64": LMConfig(dim=64, layers=2), "4x128": LMConfig(dim=128, layers=4)}
_CANDIDATES = (0.12, 0.24)
_MOMENTUM = 0.9
_FORMAT_ALTERNATES = {
    "ternary_trit5": ("ternary_2bit",),
    "unstructured_fp16_bitmask": ("unstructured_fp16_csr16",),
}
_MODEL_HEADER = struct.Struct("<4sI")
_RECORD_HEADER = struct.Struct("<HI")


@dataclass(frozen=True)
class _Method:
    name: str
    format: str
    topology: str | None = None

    @property
    def block_size(self):
        return BLOCK_SIZE if self.format.startswith("block_") else 1


_DENSE = _Method("dense_fp16_ref", "dense_fp16")
_BITNET = _Method("bitnet_b158_qat", "ternary_trit5")
_UNSTRUCTURED = _Method("unstructured_10pct_fp16", "unstructured_fp16_bitmask", "magnitude")
_MATCHED_UNSTRUCTURED = _Method("unstructured_matched_fp16_bitmask", "unstructured_fp16_bitmask", "magnitude")
_BLOCK_METHODS = (
    _Method("block_10pct_fp16_eq", "block_fp16", "eq"),
    _Method("block_10pct_fp16_shuffle", "block_fp16", "shuffle"),
    _Method("block_10pct_fp16_rigl", "block_fp16", "rigl"),
    _Method("block_10pct_fp16_imp", "block_fp16", "imp"),
    _Method("block_20pct_fp8_eq", "block_fp8", "eq"),
)
_NATIVE = (_DENSE, _BITNET, _Method("int2_group_qat", "grouped_int2"), _UNSTRUCTURED, *_BLOCK_METHODS)
_STRICT = (*_BLOCK_METHODS, _MATCHED_UNSTRUCTURED)


def _embedding_forward(self, tokens):
    return F.embedding(tokens, fp16_ste(self.weight))


def _rms_forward(self, x):
    return F.rms_norm(x, self.normalized_shape, fp16_ste(self.weight), self.eps)


def _relu_block_forward(self, x):
    batch, length, dim = x.shape
    qkv = self.qkv(self.attention_norm(x))
    q, k, v = qkv.reshape(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
    attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    x = x + self.attention_out(attended.transpose(1, 2).reshape(batch, length, dim))
    normalized = self.ffn_norm(x)
    return x + self.down(F.relu(self.gate(normalized)) * self.up(normalized))


def _model(config, seed, method=_DENSE):
    model = make_model(config, seed, "cpu")
    for block in model.blocks:
        block.forward = MethodType(_relu_block_forward, block)
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            module.forward = MethodType(_embedding_forward, module)
        elif isinstance(module, torch.nn.RMSNorm):
            module.forward = MethodType(_rms_forward, module)
    if method == _BITNET:
        enable_per_token_a8(model, eligible_parameters(model))
    return model


def _loss(model, batch):
    x, y = batch
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, -2), y.flatten())


def _effective_weight(method, weight, mask=None):
    if method == _BITNET:
        return ternary_weight_ste(weight)
    if method.format == "grouped_int2":
        return grouped_int2_ste(weight)
    if method.format == "block_fp8":
        return fp8_block_ste(weight, mask)
    return fp16_ste(weight)


def _pack_weight(weight, format, mask=None, padding=0):
    if format in {"ternary_trit5", "ternary_2bit"}:
        codes, scale = ternary_codes(weight)
        return packing.pack_matrix(codes, format, scale=scale, codes=True)
    if format.startswith("block_"):
        mask = mask[::BLOCK_SIZE, ::BLOCK_SIZE]
    return packing.pack_matrix(weight, format, mask=mask, padding_bytes=padding, group_size=GROUP_SIZE)


def _write_model(records):
    chunks = [_MODEL_HEADER.pack(b"LTLM", len(records))]
    for name, packed in records.items():
        label, payload = name.encode("utf-8"), packed.to_bytes()
        chunks.extend((_RECORD_HEADER.pack(len(label), len(payload)), label, payload))
    return b"".join(chunks)


def _read_model(buffer, shapes):
    magic, count = _MODEL_HEADER.unpack_from(buffer)
    if magic != b"LTLM" or count != len(shapes):
        raise ValueError("invalid model header")
    records, decoded = {}, {}
    pos = _MODEL_HEADER.size
    for _ in range(count):
        label_bytes, payload_bytes = _RECORD_HEADER.unpack_from(buffer, pos)
        pos += _RECORD_HEADER.size
        name = buffer[pos:pos + label_bytes].decode("utf-8")
        pos += label_bytes
        if name in records or name not in shapes:
            raise ValueError("unexpected parameter name")
        packed = packing.PackedMatrix.from_bytes(buffer[pos:pos + payload_bytes])
        pos += payload_bytes
        original_shape = shapes[name]
        expected_shape = tuple(original_shape) if len(original_shape) == 2 else (1, math.prod(original_shape))
        if packed.shape != expected_shape:
            raise ValueError("invalid decoded parameter shape")
        records[name] = packed
        decoded[name] = packing.unpack_matrix(packed).reshape(original_shape)
    if pos != len(buffer):
        raise ValueError("unexpected model trailer")
    return records, decoded


def require_equal_deployment_bytes(reference: bytes, contender: bytes) -> None:
    """Require identical whole-model byte counts on actual immutable streams."""
    if type(reference) is not bytes or type(contender) is not bytes:
        raise TypeError("both deployments must be serialized byte buffers")
    if len(reference) != len(contender):
        raise ValueError(f"deployment byte mismatch: {len(reference)} vs {len(contender)}")


def _wire_selection(packed, live_mask):
    """Recount the read-back positions and compare them directly with the live mask."""
    block_size = packed.block_size or 1
    rows, cols = packed.shape
    if rows % block_size or cols % block_size:
        raise ValueError("LM tensors must use complete serialized blocks")
    capacity = (rows // block_size) * (cols // block_size)
    if packed.mask:
        bits = np.unpackbits(np.frombuffer(packed.mask, dtype=np.uint8), bitorder="little")
        if np.any(bits[capacity:]):
            raise ValueError("nonzero bits outside the deployment lattice")
        selected_bits = bits[:capacity]
        selected = int(np.count_nonzero(selected_bits))
        expected = live_mask.detach().cpu().numpy()[::block_size, ::block_size] if live_mask is not None else None
        if expected is None or not np.array_equal(selected_bits, expected.reshape(-1)):
            raise ValueError("serialized bitmap positions differ from the live training mask")
        source = "bitmap_popcount"
    elif packed.row_ptr:
        pointers = np.frombuffer(packed.row_ptr, dtype="<u4")
        columns = np.frombuffer(packed.indices, dtype="<u2")
        selected = len(columns)
        if live_mask is None:
            raise ValueError("serialized CSR has no live training mask")
        expected_rows, expected_columns = np.nonzero(live_mask.detach().cpu().numpy())
        if (not np.array_equal(columns, expected_columns)
                or not np.array_equal(np.diff(pointers), np.bincount(expected_rows, minlength=rows))):
            raise ValueError("serialized CSR positions differ from the live training mask")
        source = "csr_column_count_and_row_pointers"
    else:
        if live_mask is not None:
            raise ValueError("live sparse mask lacks serialized selection data")
        selected = capacity
        source = "all_slots_encoded"
    if selected != packed.selected_count:
        raise ValueError("recounted deployment positions differ from the serialized header")
    return {"selected_count": selected, "unit_capacity": capacity,
            "selected_weights": selected * block_size**2, "unit_density": selected / capacity,
            "unit_kind": "block" if block_size > 1 else "weight", "selection_source": source}


def _byte_match_controls():
    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 16
    ternary = _pack_weight(weight, "ternary_trit5")
    aligned = _pack_weight(weight, "ternary_2bit")
    reference = _write_model({"weight": ternary})
    contender = _write_model({"weight": aligned})
    bitmap_format = _MATCHED_UNSTRUCTURED.format
    bitmap_mask = torch.zeros_like(weight, dtype=torch.bool)
    bitmap_mask.flatten()[:3] = True
    bitmap = _pack_weight(weight, bitmap_format, bitmap_mask, padding=1)
    bitmap_buffer = _write_model({"weight": bitmap})
    require_equal_deployment_bytes(reference, bitmap_buffer)
    records, decoded = _read_model(bitmap_buffer, {"weight": weight.shape})
    positive = (_wire_selection(records["weight"], bitmap_mask)["selected_count"] == 3
                and int(torch.count_nonzero(decoded["weight"])) == 2)
    next_mask = bitmap_mask.clone()
    next_mask.flatten()[3] = True
    one_extra = _write_model({"weight": _pack_weight(weight, bitmap_format, next_mask)})
    negatives = {}
    for name, buffer in {"different_real_codec": contender, "missing_last_byte": reference[:-1],
                         "one_extra_bitmap_weight": one_extra}.items():
        try:
            require_equal_deployment_bytes(reference, buffer)
        except ValueError:
            negatives[name] = True
        else:
            negatives[name] = False
    try:
        _read_model(reference[:-1], {"weight": weight.shape})
    except ValueError:
        negatives["truncated_stream_rejected"] = True
    else:
        negatives["truncated_stream_rejected"] = False

    misplaced_mask = bitmap_mask.roll(1, dims=1)
    misplaced = _write_model({"weight": _pack_weight(weight, bitmap_format, misplaced_mask, padding=1)})
    require_equal_deployment_bytes(bitmap_buffer, misplaced)
    misplaced_records, _ = _read_model(misplaced, {"weight": weight.shape})
    try:
        _wire_selection(misplaced_records["weight"], bitmap_mask)
    except ValueError:
        negatives["same_size_and_k_wrong_positions_rejected"] = True
    else:
        negatives["same_size_and_k_wrong_positions_rejected"] = False

    bitmap_offset = len(bitmap_buffer) - len(bitmap.padding) - len(bitmap.mask)
    wrong_popcount = (bitmap_buffer[:bitmap_offset] + bytes([bitmap_buffer[bitmap_offset] ^ 1])
                      + bitmap_buffer[bitmap_offset + 1:])
    try:
        _read_model(wrong_popcount, {"weight": weight.shape})
    except ValueError:
        negatives["same_size_wrong_bitmap_population_rejected"] = True
    else:
        negatives["same_size_wrong_bitmap_population_rejected"] = False
    return {"passed": positive and all(negatives.values()), "reference_bytes": len(reference),
            "aligned_bytes": len(contender), "bitmap_bytes": len(bitmap_buffer),
            "positives": {"matched_bitmap_counts_selected_zero_weight": positive}, "negatives": negatives}


def _serialized(model, method, format, masks, padding, *, tensor_details=True):
    compressible = set(eligible_parameters(model))
    weights = dict(model.named_parameters())
    shapes = {name: weight.shape for name, weight in weights.items()}
    records = {
        name: _pack_weight(weight if weight.ndim == 2 else weight.reshape(1, -1),
                           format if name in compressible else "dense_fp16",
                           masks.get(name), padding.get(name, 0))
        for name, weight in weights.items()
    }
    buffer = _write_model(records)
    reread, decoded = _read_model(buffer, shapes)
    effective = {}
    scopes = {"eligible": Counter(), "common": Counter()}
    details = {}
    for name, weight in weights.items():
        is_eligible = name in compressible
        mask = masks.get(name)
        source = weight.detach()
        if is_eligible:
            if mask is not None:
                source = source.masked_fill(~mask, 0)
            effective[name] = _effective_weight(method, source, mask)
        else:
            effective[name] = fp16_ste(source)
        if not torch.equal(decoded[name], effective[name]):
            diff = (decoded[name] - effective[name]).abs().max().item()
            raise RuntimeError(f"serialized {format} differs from the effective weight {name}: {diff}")
        packed = reread[name]
        selection = _wire_selection(packed, mask)
        audit = {
            "original_params": weight.numel(),
            "selected_weights": selection["selected_weights"],
            "value_bytes": len(packed.values),
            "scale_bytes": len(packed.scales),
            "mask_bytes": len(packed.mask),
            "index_bytes": len(packed.indices),
            "row_pointer_bytes": len(packed.row_ptr),
            "padding_bytes": len(packed.padding),
            "matrix_header_bytes": len(packed.to_bytes()) - sum(map(len, packed.components)),
            "record_header_and_name_bytes": _RECORD_HEADER.size + len(name.encode("utf-8")),
        }
        audit["total_bytes"] = sum(value for key, value in audit.items() if key.endswith("_bytes"))
        if tensor_details:
            details[name] = {**audit, "shape": list(shapes[name]), "format": packed.format,
                             **selection,
                             "scope": "eligible" if is_eligible else "common"}
        scopes["eligible" if is_eligible else "common"].update(audit)
    totals = scopes["eligible"].copy()
    totals.update(scopes["common"])
    totals["model_header_bytes"] = _MODEL_HEADER.size
    totals["total_bytes"] += _MODEL_HEADER.size
    if totals["total_bytes"] != len(buffer):
        raise RuntimeError("packed byte breakdown does not reconcile with the actual model buffer")
    for scope in (totals, *scopes.values()):
        scope["effective_bits_per_param"] = 8 * scope["total_bytes"] / scope["original_params"]
        scope["weight_retention"] = scope["selected_weights"] / scope["original_params"]
        scope["scale_and_index_bytes"] = sum(scope[key] for key in
                                                   ("scale_bytes", "mask_bytes", "index_bytes", "row_pointer_bytes"))
    audit = {"format": format, **totals, "eligible": dict(scopes["eligible"]), "common": dict(scopes["common"]),
             "sha256": hashlib.sha256(buffer).hexdigest(), "roundtrip_weights_exact": True,
             "wire_selection_matches_training_mask": True, "matrices": details}
    return buffer, decoded, effective, audit


@torch.no_grad()
def _score(model, weights, batches):
    # Evaluate the concatenation once. Attention is independent across examples.
    xs, ys = zip(*batches, strict=True)
    loss = float(_loss(lambda x: functional_call(model, weights, (x,)), (torch.cat(xs), torch.cat(ys))))
    if not math.isfinite(loss):
        raise RuntimeError("serialized inference produced nonfinite token NLL")
    ppl = math.exp(loss) if loss <= math.log(sys.float_info.max) else None
    return {"nll": loss, "ppl": ppl, "status": "ok" if ppl is not None else "ppl_overflow"}


def _checkpoint(model, method, masks, padding, streams, *, alternatives, reference=None):
    start = time.perf_counter()
    buffer, decoded, effective, audit = _serialized(model, method, method.format, masks, padding)
    if reference is not None:
        require_equal_deployment_bytes(reference, buffer)
    x, _ = streams["old"][0]
    with torch.no_grad():
        real = functional_call(model, decoded, (x,))
        shadow = functional_call(model, effective, (x,))
        if not torch.equal(real, shadow):
            raise RuntimeError("serialized and training-effective ReLU/STE forward disagree")
    formats = {method.format: audit}
    if alternatives and method != _MATCHED_UNSTRUCTURED:
        for format in _FORMAT_ALTERNATES.get(method.format, ()):
            _, _, _, formats[format] = _serialized(model, method, format, masks, padding)
    pack_seconds = time.perf_counter() - start
    score = {domain: _score(model, decoded, batches) for domain, batches in streams.items()}
    return {"metrics": score, "storage": formats, "roundtrip_logits_exact": True,
            "pack_and_audit_seconds": pack_seconds,
            "assessment_seconds": time.perf_counter() - start - pack_seconds}, buffer


class _ObservedBatches(Sequence):
    def __init__(self, source):
        self.source = source
        self.hashes = []

    def __getitem__(self, index):
        batch = self.source[index]
        self.hashes.append(fingerprint_tensors(batch))
        return batch

    def __len__(self):
        return len(self.source)

    @property
    def order_hash(self):
        return fingerprint_tensors(tuple(self.hashes))


class _TrainingDiverged(FloatingPointError):
    def __init__(self, method, step, batch_order_hash, losses):
        super().__init__(f"nonfinite training loss for {method} at step {step}")
        self.evidence = {"status": "nonfinite_training_loss", "failed_step": step,
                         "optimizer_steps": len(losses), "attempted_batch_order_hash": batch_order_hash,
                         "last_finite_train_nll": losses[-1] if losses else None}


def _train(model, method, batches, lr, masks=None, *, rigl_steps=(), probe_steps=(), probe=None):
    start = time.perf_counter()
    actual = _ObservedBatches(batches)
    if masks is not None:
        current_masks = {}

        def transform(name, weight, mask):
            current_masks[name] = mask
            return _effective_weight(method, weight, mask)

        result = run_sparse(
            model, masks, actual, _loss, lr=lr, momentum=_MOMENTUM, train_common=True,
            rigl_steps=rigl_steps, block_size=method.block_size, probe_steps=probe_steps,
            probe=(lambda _unused: probe(len(actual.hashes), current_masks)) if probe is not None else None,
            transform=transform,
        )
        masks = result.pop("masks")
    else:
        weights = eligible_parameters(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=_MOMENTUM)
        losses = []
        probes = {}
        train_seconds = probe_seconds = 0.0
        for step, batch in enumerate(actual, 1):
            step_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            effective = {name: _effective_weight(method, weight) for name, weight in weights.items()}
            loss = _loss(lambda x: functional_call(model, effective, (x,)), batch)
            if not torch.isfinite(loss):
                raise _TrainingDiverged(method.name, step, actual.order_hash, losses)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            train_seconds += time.perf_counter() - step_start
            if step in probe_steps:
                observation_started = time.perf_counter()
                probes[step] = probe(step, {})
                probe_seconds += time.perf_counter() - observation_started
        result = {"steps": len(losses), "optimizer_steps": len(losses), "train_losses": losses,
                  "training_forwards": len(losses), "training_backwards": len(losses),
                  "training_seconds": train_seconds, "rigl_events": [],
                  "probe_steps": probes, "probe_seconds": probe_seconds}
    result["batch_order_hash"] = actual.order_hash
    result["consumed_batch_hashes"] = actual.hashes
    result["wall_seconds"] = time.perf_counter() - start
    expected_order = getattr(batches, "batch_order_hash", None)
    if expected_order is None:
        expected_order = fingerprint_tensors(tuple(fingerprint_tensors(batch) for batch in batches))
    if result["steps"] != len(batches) or result["batch_order_hash"] != expected_order:
        raise RuntimeError("actual training batches differ from the assigned ordered stream")
    return result, masks


def _join_pretrain(first, continuation, stream, lr, elapsed):
    hashes = first["consumed_batch_hashes"] + continuation["consumed_batch_hashes"]
    order_hash = fingerprint_tensors(tuple(hashes))
    if order_hash != stream.batch_order_hash:
        raise RuntimeError("continued pretraining changed its actual ordered batch stream")
    offset = first["optimizer_steps"]
    summed = {key: first[key] + continuation[key] for key in (
        "steps", "optimizer_steps", "training_forwards", "training_backwards", "training_seconds", "probe_seconds",
    )}
    joined = {**first, **summed, "batch_order_hash": order_hash, "consumed_batch_hashes": hashes,
              "wall_seconds": elapsed, "train_losses": first["train_losses"] + continuation["train_losses"],
              "optimizer_segments": [
                  {"first_step": 1, "last_step": offset, "lr": lr},
                  {"first_step": offset + 1, "last_step": summed["optimizer_steps"], "lr": lr * 0.25},
              ]}
    for key in ("step_audit", "rigl_events"):
        if key in first:
            joined[key] = first[key] + [{**entry, "step": entry["step"] + offset} for entry in continuation[key]]
    if "final_mask_hash" in first:
        if first["final_mask_hash"] != continuation["initial_mask_hash"]:
            raise RuntimeError("pretrain optimizer restart changed the sparse mask")
        joined.update({"final_mask_hash": continuation["final_mask_hash"], "layer_units": continuation["layer_units"]})
    return joined


def _seed(*identity):
    return int(fingerprint_tensors(("byte-matched-v1", identity))[:15], 16)


def _stream(config, identity, role, *, kind="old", steps, size):
    return make_batches(config, _seed(identity, role), f"byte_matched/{identity}/{role}", kind,
                        steps=steps, batch_size=size)


def _fit_searcher(quick, partition_streams):
    started = time.perf_counter()
    config = _ARCHITECTURES["2x64"]
    examples = {"search_fit": [], "search_dev": []}
    tasks = []
    for role, repeats in (("search_fit", 1 if quick else 2), ("search_dev", 1)):
        for index in range(repeats):
            identity = f"{role}/{index}"
            model_seed = _seed(identity, "model")
            model = _model(config, model_seed)
            weights = eligible_parameters(model)
            axes, fixed = search.tiny_causal_lm_axes(tuple(weights))
            initial = {name: weight.detach().clone() for name, weight in weights.items()}
            snapshot = search.Snapshot(tuple(initial.values()), axes=axes, fixed_axes=fixed, sample_id=identity)
            stream = _stream(config, identity, role, steps=2 if quick else 4, size=4)
            partition_streams[role].append(stream)
            teacher, _ = _train(model, _DENSE, stream, 0.12)
            changes = [(weight.detach() - initial[name]).abs() for name, weight in weights.items()]
            scale = sum(float(change.sum()) for change in changes) / sum(change.numel() for change in changes)
            targets = tuple(change / (change + max(scale, 1e-12)) for change in changes)
            examples[role].append(search.FitExample(snapshot, targets, identity))
            tasks.append({"model_seed": model_seed, "stream": stream.summary, "teacher": teacher})
    fitted = search.fit_searchers(examples["search_fit"], examples["search_dev"], width=4,
                                  epochs=1 if quick else 2, seed=_seed("search-fit"))
    return fitted, {"fit": fitted.fit_report, "teacher_runs": tasks, "total_seconds": time.perf_counter() - started}


def _frozen_state(fitted):
    return fingerprint_tensors({str(key): model.state_dict() for key, model in fitted.models.items()})


def _predict_scores(model, fitted, identity):
    weights = eligible_parameters(model)
    axes, fixed = search.tiny_causal_lm_axes(tuple(weights))
    snapshot = search.Snapshot(tuple(weight.detach() for weight in weights.values()),
                               axes=axes, fixed_axes=fixed, sample_id=identity)
    return dict(zip(weights, fitted.predict(snapshot, stage="init"), strict=True))


def _discover_imp(initial, stream, keep):
    """Use an early rewind for iterative discovery; discard all discovery weights."""
    started = time.perf_counter()
    rewound = deepcopy(initial)
    warmup, _ = _train(rewound, _DENSE, stream[:1], 0.12)
    rewind_hash = fingerprint_tensors(rewound.state_dict())
    masks = select_masks(rewound, density=1.0, block_size=BLOCK_SIZE)
    capacity = sum(mask.numel() for mask in masks.values()) // BLOCK_SIZE**2
    halfway = max(keep, round(math.sqrt(capacity * keep)))
    rounds = []
    round_steps = (len(stream) - 1) // 2
    method = _Method("imp_discovery", "block_fp16", "imp")
    for index, target in enumerate((halfway, keep)):
        model = deepcopy(rewound)
        if fingerprint_tensors(model.state_dict()) != rewind_hash:
            raise RuntimeError("IMP discovery failed to rewind")
        start = 1 + index * round_steps
        trained, _ = _train(model, method, stream[start:start + round_steps], 0.12, masks)
        scores = {name: weight.detach().abs().masked_fill(~masks[name], -1)
                  for name, weight in eligible_parameters(model).items()}
        picked = select_masks(model, "scores", scores=scores, block_size=BLOCK_SIZE, keep_units=target)
        if any(torch.count_nonzero(mask & ~masks[name]) for name, mask in picked.items()):
            raise RuntimeError("IMP selected an already pruned block")
        masks = picked
        rounds.append({"active_units": target, "rewind_state_hash": rewind_hash, "train": trained})
    return masks, {"rounds": rounds, "warmup": warmup, "optimizer_steps": 1 + 2 * round_steps,
                   "wall_seconds": time.perf_counter() - started, "formal_rewind": "original_common_theta0"}


def _make_masks(model, method, budget, scores, discovery, seed):
    started = time.perf_counter()
    size = method.block_size
    keep = budget.get("active_units")
    topology = method.topology
    if topology is None:
        return None, {"wall_seconds": time.perf_counter() - started}
    if topology == "imp":
        return _discover_imp(model, discovery, keep)
    moved = {}
    if topology in {"eq", "shuffle"}:
        masks = select_masks(model, "scores", scores=scores, block_size=size, keep_units=keep)
        if topology == "shuffle":
            shuffled = select_masks(model, "shuffle", reference=masks, keep_units=keep, block_size=size, seed=seed)
            moved = assert_shuffled(model, shuffled, masks, block_size=size)
            masks = shuffled
    else:
        method_name = "random" if topology == "rigl" else "magnitude"
        masks = select_masks(model, method_name, block_size=size, keep_units=keep, seed=seed)
    counts = validate_masks(model, masks, block_size=size, expected_units=keep)
    return masks, {"layer_units": counts, "shuffle_moved_units": moved,
                   "wall_seconds": time.perf_counter() - started}


def _budget(initial, method, reference, target_bytes, *, strict):
    weights = eligible_parameters(initial)
    params = sum(weight.numel() for weight in weights.values())
    model_params = sum(weight.numel() for weight in initial.parameters())
    weights_per_unit = method.block_size**2
    choice = {"regime": "strict" if strict else "native", "target_bytes": target_bytes if strict else None,
              "padding": {}, "eligible_params": params, "original_model_params": model_params,
              "common_fp16_params": model_params - params,
              "eligible_unit_capacity": params // weights_per_unit,
              "weights_per_unit": weights_per_unit}
    if method.topology is not None:
        # Common parameters and enclosing record metadata come from the trit5 read-back ledger.
        fixed = (reference["common"]["total_bytes"] + reference["model_header_bytes"]
                 + reference["eligible"]["record_header_and_name_bytes"])
        density = 0.2 if method.format == "block_fp8" else 0.1
        policy = {"target_bytes": target_bytes} if strict else {"nominal_density": density}
        shapes = [tuple(weight.shape) for weight in weights.values()]
        if method.block_size > 1:
            plan = packing.plan_block_budgets(shapes, method.format, block_size=method.block_size,
                                             fixed_bytes=fixed, **policy)
        else:
            plan = packing.plan_sparse_budgets(shapes, method.format, fixed_bytes=fixed, **policy)
        active = sum(item.selected_count for item in plan.plans)
        target_policy = "maximum global count under the exact deployment-byte target"
        if not strict:
            target_policy = "sum of nominal nearest-unit layer references"
            if method == _UNSTRUCTURED:
                active = math.floor(params * density + 0.5)
                target_policy = "nominal nearest-weight count over all eligible tensors"
        padding = {name: item.padding_bytes for name, item in zip(weights, plan.plans, strict=True)
                   if item.padding_bytes}
        fp8 = method.format == "block_fp8"
        unit_payload = weights_per_unit * (1 if fp8 else 2)
        unit_cost = unit_payload + (2 if fp8 else 0)
        planned_bytes = plan.minimum_serialized_bytes + active * unit_cost + plan.padding_bytes
        if strict and not (planned_bytes == plan.serialized_bytes == target_bytes
                           and 0 <= plan.padding_bytes < unit_cost):
            raise RuntimeError("strict sparse budget does not fit canonical padding")
        reference_by_layer = {
            name: {"selected_units_reference": item.selected_count, "unit_capacity": item.capacity,
                   "padding_bytes": item.padding_bytes}
            for name, item in zip(weights, plan.plans, strict=True)
        }
        choice.update({"padding": padding, "padding_bytes": plan.padding_bytes, "active_units": active,
                       "active_eligible_weights": active * weights_per_unit, "planned_bytes": planned_bytes,
                       "fixed_serialized_bytes": fixed, "unit_bytes": unit_cost, "unit_value_bytes": unit_payload,
                       "nominal_density": density if method != _MATCHED_UNSTRUCTURED else None,
                       "density_scope": "global eligible weights; strict rows use the exact byte target",
                       "global_unit_count_policy": target_policy, "layer_plan_reference": reference_by_layer,
                       "layer_plan_reference_policy": "proportional largest remainder" if strict else "nearest nominal units",
                       "layer_plan_reference_is_constraint": False})
    else:
        choice.update({"active_units": params, "active_eligible_weights": params, "nominal_density": 1.0})
    choice["eligible_retention"] = choice["active_eligible_weights"] / params
    choice["full_model_active_weights"] = choice["active_eligible_weights"] + choice["common_fp16_params"]
    choice["full_model_retention"] = choice["full_model_active_weights"] / model_params
    return choice


def _dev_select(dev_initial, method, budget, dev_masks, train, evaluation):
    started = time.perf_counter()
    candidates = []
    for lr in _CANDIDATES:
        model = deepcopy(dev_initial)
        run, masks = _train(model, method, train, lr, dev_masks,
                            rigl_steps=(1,) if method.topology == "rigl" else ())
        _, decoded, _, _ = _serialized(model, method, method.format, masks or {}, budget["padding"],
                                       tensor_details=False)
        result = _score(model, decoded, evaluation)
        candidates.append({"lr": lr, "metrics": result, "actual_training": run})
    selected = min(candidates, key=lambda item: item["metrics"]["nll"])
    return selected["lr"], {"candidates": candidates, "selected_lr": selected["lr"],
                            "seconds": time.perf_counter() - started}


def _progress_curve(train, begin, late, end):
    losses = train["train_losses"]
    span = max(1, len(losses) // 4)
    windows = []
    for index in range(0, len(losses), span):
        window = losses[index:index + span]
        windows.append({"first_step": index + 1, "last_step": index + len(window),
                        "mean_train_nll": math.fsum(window) / len(window)})
    tail_change = windows[-1]["mean_train_nll"] - windows[-2]["mean_train_nll"] if len(windows) > 1 else None
    late_deltas = {domain: end["metrics"][domain]["nll"] - late["metrics"][domain]["nll"]
                   for domain in ("old", "new")}
    return {"actual_training_windows": windows, "last_window_minus_previous": tail_change,
            "serialized_old_nll_change": end["metrics"]["old"]["nll"] - begin["metrics"]["old"]["nll"],
            "serialized_last_interval_nll_changes": late_deltas,
            "both_tail_changes_at_most_0_02_nll": all(abs(value) <= 0.02 for value in late_deltas.values()),
            "convergence_established": False,
            "interpretation": "Fixed short budget with a packed late checkpoint and a complete streaming training curve."}


def _case_streams(config, architecture, seed, quick, partition_streams):
    identity = f"{architecture}/{seed}"
    settings = {
        "topology_fit": ("old", 3 if quick else 7, 4),
        "candidate_topology_fit": ("old", 3 if quick else 7, 4),
        "candidate_train": ("old", 2, 4),
        "candidate_dev": ("old", 1 if quick else 2, 8),
        "formal_pretrain": ("old", 4 if quick else 72, 4),
        "formal_finetune": ("new", 2 if quick else 8, 4),
        "formal_eval_old": ("old", 1 if quick else 3, 12),
        "formal_eval_new": ("new", 1 if quick else 3, 12),
    }
    streams = {}
    for role, (kind, steps, size) in settings.items():
        streams[role] = _stream(config, identity, role, kind=kind, steps=steps, size=size)
        partition_streams[role].append(streams[role])
    return streams


def _replay_constant_lr(initial, method, stream, lr, official):
    started = time.perf_counter()
    model = deepcopy(initial)
    late = {}

    def observe(_step, _masks):
        late["checkpoint_56"], _ = _checkpoint(model, method, {}, {}, official, alternatives=False)

    try:
        result, _ = _train(model, method, stream, lr, probe_steps=(56,), probe=observe)
    except _TrainingDiverged as exc:
        result = exc.evidence
    else:
        late["checkpoint_72"], _ = _checkpoint(model, method, {}, {}, official, alternatives=False)
        result["status"] = "ok"
    return {**result, **late, "constant_lr": lr, "wall_seconds": time.perf_counter() - started}


def _run_row(initial, dev_initial, architecture, seed, method, budget, scores, dev_scores,
             streams, *, reference=None, quick=False):
    started = time.perf_counter()
    model = deepcopy(initial)
    masks, topology_audit = _make_masks(
        model, method, budget, scores, streams["topology_fit"], _seed(architecture, seed, method.name))
    dev_masks, dev_topology = _make_masks(
        dev_initial, method, budget, dev_scores, streams["candidate_topology_fit"],
        _seed(architecture, seed, method.name, "candidate"))
    lr, selection = _dev_select(dev_initial, method, budget, dev_masks, streams["candidate_train"],
                                streams["candidate_dev"])
    selection["topology"] = dev_topology
    if method.topology is not None:
        validate_masks(model, masks, block_size=method.block_size, expected_units=budget["active_units"])
    official = {"old": streams["formal_eval_old"], "new": streams["formal_eval_new"]}
    phases, buffers = {}, {}

    def checkpoint(phase, state, current_masks, *, alternatives=True):
        expected = reference[phase] if reference is not None else None
        phases[phase], buffers[phase] = _checkpoint(state, method, current_masks or {}, budget["padding"], official,
                                                    alternatives=alternatives, reference=expected)
        audit = phases[phase]["storage"][method.format]
        if "planned_bytes" in budget and audit["total_bytes"] != budget["planned_bytes"]:
            raise RuntimeError("actual deployment differs from the planned total byte budget")
        selected = sum(item["selected_count"] for item in audit["matrices"].values() if item["scope"] == "eligible")
        if (selected != budget["active_units"]
                or audit["eligible"]["selected_weights"] != budget["active_eligible_weights"]
                or audit["selected_weights"] != budget["full_model_active_weights"]):
            raise RuntimeError("wire selection differs from the training and full-model budgets")

    finetune_lr = lr * 0.5
    short_adaptation = None
    late_step = 3 if quick else 56

    def observe_pretrain(_step, live_masks):
        checkpoint("pretrain_late", model, live_masks, alternatives=False)
        phases["pretrain_late"]["optimizer_step"] = late_step

    initial_hash = fingerprint_tensors(model.state_dict())
    checkpoint("initial", model, masks)
    pretrain_start = time.perf_counter()
    pretrain_stream = streams["formal_pretrain"]
    rigl = method.topology == "rigl"
    if quick:
        train, masks = _train(model, method, pretrain_stream, lr, masks, rigl_steps=(2,) if rigl else (),
                              probe_steps=(late_step,), probe=observe_pretrain)
        train["probe_steps"] = [late_step]
    else:
        first, masks = _train(model, method, pretrain_stream[:32], lr, masks,
                              rigl_steps=(8, 16, 24) if rigl else ())
        checkpoint("pretrain_32", model, masks)
        phases["pretrain_32"]["optimizer_step"] = 32
        short_model = deepcopy(model)
        short_adaptation, short_masks = _train(short_model, method, streams["formal_finetune"], finetune_lr, masks)
        checkpoint("finetune_32", short_model, short_masks)
        continuation, masks = _train(model, method, pretrain_stream[32:], lr * 0.25, masks,
                                     rigl_steps=(8, 24) if rigl else (),
                                     probe_steps=(late_step - 32,), probe=observe_pretrain)
        train = _join_pretrain(first, continuation, pretrain_stream, lr, time.perf_counter() - pretrain_start)
        train["probe_steps"] = [32, late_step]
    checkpoint("pretrain", model, masks)
    adaptation, masks = _train(model, method, streams["formal_finetune"], finetune_lr, masks)
    checkpoint("finetune", model, masks)
    pretrain, finetune = phases["pretrain"], phases["finetune"]
    old_delta = finetune["metrics"]["old"]["nll"] - pretrain["metrics"]["old"]["nll"]
    new_delta = finetune["metrics"]["new"]["nll"] - pretrain["metrics"]["new"]["nll"]
    pilot = None
    if short_adaptation is not None:
        pilot = {"finetune": short_adaptation,
                 "pretrain_steps": 32,
                 "old_delta_nll": phases["finetune_32"]["metrics"]["old"]["nll"]
                 - phases["pretrain_32"]["metrics"]["old"]["nll"],
                 "new_delta_nll": phases["finetune_32"]["metrics"]["new"]["nll"]
                 - phases["pretrain_32"]["metrics"]["new"]["nll"]}
    constant_lr_replay = None
    if method.format == "grouped_int2" and architecture == "4x128" and not quick:
        constant_lr_replay = _replay_constant_lr(initial, method, pretrain_stream, lr, official)
    estimate = None
    if method.format == _UNSTRUCTURED.format:
        density = budget["eligible_retention"]
        estimate = {"theoretical_eligible_bits_per_param": 16 * density - density * math.log2(density)
                    - (1 - density) * math.log2(1 - density),
                    "scope": "Bernoulli entropy plus active FP16 values; no matrix metadata"}
    row = {"architecture": architecture, "seed": seed, "method": method.name, "format": method.format,
           "topology": method.topology, "budget": budget, "initial_fp32_hash": initial_hash,
           "development": selection, "discovery": topology_audit, "stages": phases,
           "pretrain": train, "finetune": adaptation, "finetune_lr": finetune_lr,
           "short_training_pilot": pilot, "constant_lr_continuation_diagnostic": constant_lr_replay,
           "old_delta_nll": old_delta, "new_delta_nll": new_delta, "new_improvement_nll": -new_delta,
           "convergence": _progress_curve(train, phases["initial"], phases["pretrain_late"], pretrain),
           "strict_total_byte_match": reference is not None, "entropy_reference": estimate,
           "wall_seconds": time.perf_counter() - started}
    return row, buffers


def _run_case(architecture, config, seed, fitted, partition_streams, quick):
    started = time.perf_counter()
    streams = _case_streams(config, architecture, seed, quick, partition_streams)
    dev_seed = _seed(architecture, seed, "candidate-model")
    initial, dev_initial = _model(config, seed), _model(config, dev_seed)
    eligible = eligible_parameters(initial)
    expected_hash = fingerprint_tensors(initial.state_dict())
    dev_hash = fingerprint_tensors(dev_initial.state_dict())
    if expected_hash == dev_hash:
        raise RuntimeError("training and development share their initialization")
    score_start = time.perf_counter()
    scores = _predict_scores(initial, fitted, f"formal/{architecture}/{seed}")
    dev_scores = _predict_scores(dev_initial, fitted, f"candidate/{architecture}/{seed}")
    score_seconds = time.perf_counter() - score_start
    bitnet = _model(config, seed, _BITNET)
    envelope, _, _, storage = _serialized(bitnet, _BITNET, _BITNET.format, {}, {}, tensor_details=False)
    target_bytes = len(envelope)
    native, strict = {}, {}
    bitnet_buffers = None
    for method in _NATIVE:
        model_start = bitnet if method == _BITNET else initial
        dev_start = _model(config, dev_seed, _BITNET) if method == _BITNET else dev_initial
        budget = _budget(model_start, method, storage, target_bytes, strict=False)
        row, buffers = _run_row(model_start, dev_start, architecture, seed, method, budget, scores,
                                dev_scores, streams, quick=quick)
        native[method.name] = row
        if method == _BITNET:
            bitnet_buffers = buffers
    for method in _STRICT:
        budget = _budget(initial, method, storage, target_bytes, strict=True)
        row, _ = _run_row(initial, dev_initial, architecture, seed, method, budget, scores, dev_scores, streams,
                          reference=bitnet_buffers, quick=quick)
        strict[method.name] = row

    layer_names = list(eligible)
    if any(row["initial_fp32_hash"] != expected_hash for row in (*native.values(), *strict.values())):
        raise RuntimeError("different contenders received different FP32 initial states")
    return {
        "architecture": architecture, "config": vars(config), "seed": seed, "initial_fp32_hash": expected_hash,
        "dev_model_seed": dev_seed, "dev_initial_fp32_hash": dev_hash, "trit5_target_bytes": target_bytes,
        "native": native, "strict": strict, "strict_reference_method": _BITNET.name,
        "input_streams": {role: stream.summary for role, stream in streams.items()},
        "eligible_tensor_names": layer_names,
        "eligible_weights": sum(weight.numel() for weight in eligible.values()),
        "common_params": {name: weight.numel() for name, weight in initial.named_parameters() if name not in eligible},
        "frozen_search_inference_seconds": score_seconds, "wall_seconds": time.perf_counter() - started,
    }


def _comparison_tables(cases, regime):
    groups = {}
    for case in cases:
        reference = case["native"][_BITNET.name]
        for method, row in case[regime].items():
            key = (case["architecture"], method)
            storage = row["stages"]["pretrain"]["storage"][row["format"]]
            pretrain = row["stages"]["pretrain"]["metrics"]
            finetune = row["stages"]["finetune"]["metrics"]
            comparison = {
                "seed": case["seed"], "total_bytes": storage["total_bytes"],
                "diff_bytes_vs_bitnet": storage["total_bytes"] - case["trit5_target_bytes"],
                "effective_bits_per_param": storage["effective_bits_per_param"],
                "eligible_bits_per_param": storage["eligible"]["effective_bits_per_param"],
                "eligible_retention": storage["eligible"]["weight_retention"],
                "full_model_retention": storage["weight_retention"],
                "actual_selected_eligible_weights": storage["eligible"]["selected_weights"],
                "actual_selected_model_weights": storage["selected_weights"],
                "pretrain_old_nll": pretrain["old"]["nll"], "pretrain_new_nll": pretrain["new"]["nll"],
                "finetune_old_nll": finetune["old"]["nll"], "finetune_new_nll": finetune["new"]["nll"],
                "new_delta_nll": row["new_delta_nll"], "old_delta_nll": row["old_delta_nll"],
                "pretrain_train_seconds": row["pretrain"]["training_seconds"],
                "finetune_train_seconds": row["finetune"]["training_seconds"],
                "pretrain_wall_seconds_with_audit_and_probe": row["pretrain"]["wall_seconds"],
                "finetune_wall_seconds_with_audit": row["finetune"]["wall_seconds"],
                "old_nll_diff_vs_bitnet": pretrain["old"]["nll"] - reference["stages"]["pretrain"]["metrics"]["old"]["nll"],
                "new_nll_diff_vs_bitnet": pretrain["new"]["nll"] - reference["stages"]["pretrain"]["metrics"]["new"]["nll"],
                "new_adaptation_delta_diff_vs_bitnet": row["new_delta_nll"] - reference["new_delta_nll"],
                "old_forgetting_delta_diff_vs_bitnet": row["old_delta_nll"] - reference["old_delta_nll"],
            }
            groups.setdefault(key, []).append(comparison)
    return [{"architecture": architecture, "method": method, "seeds": samples,
             "mean": {metric: math.fsum(item[metric] for item in samples) / len(samples)
                      for metric in samples[0] if metric != "seed"}}
            for (architecture, method), samples in groups.items()]


def _verify_roles(partition_streams):
    seeds = {role: [stream.seed for stream in streams] for role, streams in partition_streams.items()}
    if sum(map(len, seeds.values())) != len({seed for values in seeds.values() for seed in values}):
        raise RuntimeError("two LM data streams share a seed")
    result = check_isolation(partition_streams, seeds)
    if not result["passed"]:
        raise RuntimeError(f"LM dataset partition isolation failed: {result['errors']}")
    return result


def _wire_ledger_ok(storage):
    matrices = storage["matrices"].values()
    if not storage["wire_selection_matches_training_mask"] or not all(
        0 <= item["selected_count"] <= item["unit_capacity"]
        and item["original_params"] % item["unit_capacity"] == 0
        and item["selected_weights"] == item["selected_count"] * (item["original_params"] // item["unit_capacity"])
        and item["unit_density"] == item["selected_count"] / item["unit_capacity"]
        for item in matrices
    ):
        return False
    for scope in ("eligible", "common"):
        portion = [item for item in matrices if item["scope"] == scope]
        if any(storage[scope][key] != sum(item[key] for item in portion)
               for key in ("original_params", "selected_weights")):
            return False
    return (storage["selected_weights"] == sum(item["selected_weights"] for item in matrices)
            and storage["common"]["weight_retention"] == 1.0
            and storage["weight_retention"] == storage["selected_weights"] / storage["original_params"])


def run_byte_matched(seeds, device="cpu", *, quick=False):
    """Run native storage and strict trit5-matched LM tracks on an audited CPU path."""
    started = time.perf_counter()
    seeds = tuple(seeds)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0 for seed in seeds):
        raise ValueError("at least one nonnegative integer seed is required")
    seeds = tuple(map(int, seeds))
    if len(set(seeds)) != len(seeds):
        raise ValueError("replicate seeds must be distinct")
    if torch.device(device) != torch.device("cpu"):
        raise ValueError("this byte-matched training path is audited on CPU")
    partitions = {role: [] for role in (
        "search_fit", "search_dev", "topology_fit", "candidate_topology_fit", "candidate_train",
        "candidate_dev", "formal_pretrain", "formal_finetune", "formal_eval_old", "formal_eval_new",
    )}
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fitted, fit_report = _fit_searcher(quick, partitions)
        frozen_before = _frozen_state(fitted)
        cases = [_run_case(name, config, seed, fitted, partitions, quick)
                 for name, config in _ARCHITECTURES.items() for seed in seeds]
        frozen_after = _frozen_state(fitted)
        if frozen_before != frozen_after or any(p.requires_grad for model in fitted.models.values() for p in model.parameters()):
            raise RuntimeError("the frozen searcher changed during candidate selection or formal training")
        isolation = _verify_roles(partitions)
        controls = _byte_match_controls()
        if not controls["passed"]:
            raise RuntimeError("a strict serialized-byte negative control unexpectedly passed")
    finally:
        torch.set_num_threads(previous_threads)

    def gate(value):
        return {"pass": bool(value)}

    rows = [row for case in cases for regime in ("native", "strict") for row in case[regime].values()]
    strict_rows = [row for case in cases for row in case["strict"].values()]
    bitmap_rows = [row for row in strict_rows if row["method"] == _MATCHED_UNSTRUCTURED.name]
    storages = [storage for row in rows for stage in row["stages"].values() for storage in stage["storage"].values()]
    sparse_rows = [row for row in rows if row["topology"] is not None]
    gates = {
        "isolated_live_data_seed_and_content": gate(isolation["passed"]),
        "searcher_frozen": gate(frozen_before == frozen_after),
        "fixed_equal_dev_candidate_count": gate(all(len(row["development"]["candidates"]) == len(_CANDIDATES) for row in rows)),
        "serial_weight_and_relu_logits_exact": gate(all(stage["roundtrip_logits_exact"] for row in rows
                                                        for stage in row["stages"].values())),
        "whole_model_strict_byte_match_all_phases": gate(all(
            row["strict_total_byte_match"]
            and all(stage["storage"][row["format"]]["total_bytes"] == case["trit5_target_bytes"]
                    for stage in row["stages"].values())
            for case in cases for row in case["strict"].values())),
        "strict_padding_smaller_than_one_block_value_payload": gate(all(
            0 <= row["budget"]["padding_bytes"] < row["budget"]["unit_value_bytes"]
            for row in strict_rows if row["budget"]["weights_per_unit"] > 1)),
        "strict_bitmap_uses_real_training_and_at_most_one_padding_byte": gate(len(bitmap_rows) == len(cases) and all(
            0 <= row["budget"]["padding_bytes"] < row["budget"]["unit_value_bytes"] == 2
            and row["pretrain"]["optimizer_steps"] == (4 if quick else 72)
            and row["finetune"]["optimizer_steps"] == (2 if quick else 8)
            and all(set(stage["storage"]) == {_MATCHED_UNSTRUCTURED.format} for stage in row["stages"].values())
            for row in bitmap_rows)),
        "layer_wire_selection_and_full_model_density_reconcile": {
            **gate(all(_wire_ledger_ok(storage) for storage in storages)),
            "checked_matrix_records": sum(len(storage["matrices"]) for storage in storages),
        },
        "rejects_unequal_or_truncated_buffers": gate(controls["passed"]),
        "actual_sparse_state_and_gradients_stay_on_mask": gate(all(
            len(row[stage]["step_audit"]) == row[stage]["optimizer_steps"] and all(
                step["active_units"] == row["budget"]["active_units"]
                and (step["weight"], step["gradient"], step["optimizer_state"]) == (0, 0, 0)
                for step in row[stage]["step_audit"])
            for row in sparse_rows for stage in ("pretrain", "finetune"))),
        "finetune_preserves_pretrained_mask": gate(all(
            row["pretrain"]["final_mask_hash"] == row["finetune"]["initial_mask_hash"]
            == row["finetune"]["final_mask_hash"] for row in sparse_rows)),
        "formal_batch_order_and_steps": gate(all(
            row[stage]["batch_order_hash"] == case["input_streams"][stream]["batch_order_hash"]
            and row[stage]["optimizer_steps"] == case["input_streams"][stream]["steps"]
            for case in cases for regime in ("native", "strict") for row in case[regime].values()
            for stage, stream in (("pretrain", "formal_pretrain"), ("finetune", "formal_finetune")))),
        "short_pilot_preserved": gate(quick or all(
            row["short_training_pilot"]["finetune"]["batch_order_hash"]
            == row["finetune"]["batch_order_hash"]
            and row["short_training_pilot"]["pretrain_steps"] == 32
            for row in rows)),
    }
    cpu_model = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=False, capture_output=True,
                               text=True).stdout.strip() if sys.platform == "darwin" else platform.processor()
    return {
        "status": "ok" if all(item["pass"] for item in gates.values()) else "failed",
        "device": "cpu", "torch_cpu_threads": 1, "platform": platform.platform(), "cpu_model": cpu_model,
        "python_executable": sys.executable, "python_version": platform.python_version(),
        "torch_version": str(torch.__version__), "command": list(sys.orig_argv), "seeds": list(seeds),
        "quick": bool(quick), "gates": gates, "case_count": len(cases), "cases": cases,
        "native": _comparison_tables(cases, "native"), "strict": _comparison_tables(cases, "strict"),
        "fit_and_freeze": {**fit_report, "state_before": frozen_before, "state_after": frozen_after},
        "data_isolation": isolation, "byte_match_negative_controls": controls,
        "protocol": {
            "data": "Synthetic next-token toy LM from optim_lab.lm_tasks",
            "model": "TinyCausalLM initialization and topology with a shared ReLU-gated FFN",
            "scope": "Every original Linear weight including the head is eligible. Embeddings and norms use shared FP16 storage and are trained in all rows.",
            "bitnet": "W1.58 with binary16 absmean scale and weight STE, A8 symmetric per-token absmax at each eligible linear input, FP32 eager arithmetic. The other methods use FP32 activations.",
            "int2": "Group 128, symmetric levels {-3,-1,+1,+3}, binary16 group scales and weight STE.",
            "fp8": "Actual E4M3FN one-byte values and binary16 block scales; training simulates effective FP8 weights in FP32.",
            "optimization": "Shared SGD and momentum. Equal main optimizer steps and ordered batches; IMP search and RigL growth work are separately charged.",
            "pretraining_horizon": "After the 32-step pilot still moved and a constant-LR extension produced nonfinite INT2 loss, every method keeps the initial 32 steps and restarts SGD at one-quarter LR for steps 33–72. Each row preserves the short adaptation, and the wide INT2 rows replay the unreduced extension.",
            "adaptation": "Transfer final pretrain FP32 training shadows and the current sparse mask, restart SGD state, freeze topology during new-domain updates.",
            "byte_scope": "Model/matrix headers, UTF-8 parameter names, values, metadata, and common FP16 weights are serialized. The graph and runtime objects are shared by configuration.",
            "strict_scope": "Five block methods and one FP16 unstructured bitmap method match the same serialized trit5 model; the reference is trained once. Native 10% unstructured retains a separate CSR16 deployment comparison.",
            "density_scope": "A native 10% or 20% label applies across eligible weights. Layer budget slots and proportional counts are planning references. Each stage reports actual recounted wire positions and both eligible-only and total-model retention, with all common FP16 parameters retained.",
        },
        "unverified_items": ["Synthetic short training does not establish convergence or task transfer to real LMs.",
                             "Native CPU GEMM or inference throughput cannot be inferred from eager simulation timings."],
        "wall_seconds": time.perf_counter() - started,
    }
