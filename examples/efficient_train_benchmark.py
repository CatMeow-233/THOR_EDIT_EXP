"""Benchmark local Qwen3.5-0.8B SwiGLU training and bounded routing checks."""

from __future__ import annotations

from argparse import ArgumentParser
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter

PROCESS_STARTED = perf_counter()

import psutil
from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_ID = "Qwen/Qwen3.5-0.8B"
HF_MODEL_DIR = "models--Qwen--Qwen3.5-0.8B"
PREFIX = "model.language_model.layers"
PROJECTION_SHAPES = {
    "gate_proj": (3584, 1024),
    "up_proj": (3584, 1024),
    "down_proj": (1024, 3584),
}
FP32_MAX_ABS = 1e-5
INPUT_SHAPE = (1, 32, 1024)
WARMUPS = 5
REPEATS = 20
SEED = 20261201
WALL_LIMIT_S = 30.0


class QwenMLP(nn.Module):
    def __init__(self, weights):
        super().__init__()
        for name, weight in weights.items():
            out_features, in_features = weight.shape
            projection = nn.Linear(in_features, out_features, bias=False, device="meta")
            projection.weight = nn.Parameter(weight)
            setattr(self, name, projection)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _find_qwen_shard(keys, shard):
    if shard is not None:
        candidates = [Path(shard).expanduser().absolute()]
    else:
        hf_home = Path(os.getenv("HF_HOME") or Path.home() / ".cache" / "huggingface")
        cache = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or hf_home / "hub")
        model_dir = cache.expanduser() / HF_MODEL_DIR
        candidates = sorted((model_dir / "snapshots").glob("*/*.safetensors"))
        main = model_dir / "refs" / "main"
        if main.is_file():
            revision = main.read_text().strip()
            candidates.sort(key=lambda path: path.parent.name != revision)

    for path in candidates:
        if path.is_file():
            with safe_open(path, framework="pt", device="cpu") as handle:
                if set(keys).issubset(handle.keys()):
                    return path
    raise FileNotFoundError(f"No local Qwen safetensors shard contains all requested weights: {keys}")


def load_qwen_mlp(shard=None, *, layer=0, device="cpu", dtype=torch.float32):
    """Return a bias-free eager MLP and provenance from three local tensors."""
    if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < 24:
        raise ValueError("Qwen3.5-0.8B layer must be an integer from 0 to 23")
    keys = {name: f"{PREFIX}.{layer}.mlp.{name}.weight" for name in PROJECTION_SHAPES}
    path = _find_qwen_shard(keys.values(), shard)
    weights, tensor_meta = {}, {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for name, key in keys.items():
            shape = list(handle.get_slice(key).get_shape())
            if tuple(shape) != PROJECTION_SHAPES[name]:
                raise ValueError(f"Unexpected tensor shape for {key}: {shape}")
            stored_dtype = handle.get_slice(key).get_dtype()
            tensor_meta[key] = {"shape": shape, "stored_dtype": stored_dtype}
            weights[name] = handle.get_tensor(key).to(device=device, dtype=dtype, copy=True)
    return QwenMLP(weights), {
        "model": MODEL_ID,
        "layer": layer,
        "shard": str(path),
        "resolved_shard": str(path.resolve()),
        "tensors": tensor_meta,
    }


def _synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def _clear_gradients(model, x):
    model.zero_grad(set_to_none=True)
    x.grad = None


def _loss(model, x, target):
    output = model(x)
    return output, F.mse_loss(output.float(), target)


def _memory_sample(process, device):
    _synchronize(device)
    sample = {"rss_bytes": process.memory_info().rss}
    if device == "mps":
        sample["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
        sample["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
    return sample


def _measure_memory(model, x, target, device):
    process = psutil.Process()
    if device == "mps":
        _synchronize(device)
        torch.mps.empty_cache()
    samples = {"before_forward": _memory_sample(process, device)}
    output, loss = _loss(model, x, target)
    samples["forward_graph_retained"] = _memory_sample(process, device)
    loss.backward()
    samples["after_backward"] = _memory_sample(process, device)
    del output, loss
    _clear_gradients(model, x)
    samples["after_cleanup"] = _memory_sample(process, device)
    initial = samples["before_forward"]
    peak = {key: max(sample[key] for sample in samples.values()) for key in initial}
    return {
        "samples": samples,
        "sampled_peak_bytes": peak,
        "sampled_growth_from_before_forward_bytes": {
            key: peak[key] - initial[key] for key in initial
        },
    }


def _measure_variant(model, inputs, target, device):
    x = inputs.detach().clone().requires_grad_(True)
    timings = []
    for step in range(WARMUPS + REPEATS):
        _clear_gradients(model, x)
        _synchronize(device)
        start = perf_counter()
        output, loss = _loss(model, x, target)
        loss.backward()
        _synchronize(device)
        elapsed_ms = (perf_counter() - start) * 1e3
        if step >= WARMUPS:
            timings.append(elapsed_ms)
        del output, loss
    _clear_gradients(model, x)
    memory = _measure_memory(model, x, target, device)
    return {
        "forward_backward_median_ms": statistics.median(timings),
        "forward_backward_samples_ms": timings,
        "memory": memory,
    }


def _values_for_comparison(model, inputs, target, *, packed):
    x = inputs.detach().clone().requires_grad_(True)
    output, loss = _loss(model, x, target)
    loss.backward()
    if packed:
        # Copy the full allocation before slicing: MPS can misread the up view's storage offset.
        packed_grad = model.gate_up_proj.weight.grad.detach().cpu()
        gate_grad, up_grad = packed_grad.chunk(2, dim=0)
    else:
        gate_grad, up_grad = model.gate_proj.weight.grad, model.up_proj.weight.grad
    values = {
        "output": output,
        "input_grad": x.grad,
        "gate_proj.weight_grad": gate_grad,
        "up_proj.weight_grad": up_grad,
        "down_proj.weight_grad": model.down_proj.weight.grad,
    }
    return loss.item(), {
        name: value.detach().to(device="cpu", dtype=torch.float32, copy=True)
        for name, value in values.items()
    }


def _compare(reference, actual):
    if set(reference) != set(actual):
        raise ValueError("Reference and fused output or gradient keys differ")
    metrics = {}
    for name, expected in reference.items():
        observed = actual[name]
        if expected.shape != observed.shape:
            raise ValueError(f"Shape mismatch for {name}: {expected.shape} != {observed.shape}")
        difference = (observed - expected).abs()
        finite = bool(torch.isfinite(difference).all().item())
        max_abs = difference.max().item() if finite else None
        reference_max_abs = expected.abs().max().item() if finite else None
        metrics[name] = {
            "finite": finite,
            "max_abs": max_abs,
            "rms": difference.square().mean().sqrt().item() if finite else None,
            "reference_max_abs": reference_max_abs,
            "fused_max_abs": observed.abs().max().item() if finite else None,
            "max_abs_over_reference_max_abs": max_abs / reference_max_abs if reference_max_abs else None,
        }
    return metrics


def _fp32_gate(metrics):
    return all(value["finite"] and value["max_abs"] < FP32_MAX_ABS for value in metrics.values())


def _run_ffn_dtype(cpu_mlp, inputs, target, device, dtype):
    from research_rl.models.efficient_ffn import FusedSwiGLUMLP

    inputs = inputs.to(device=device, dtype=dtype)
    target = target.to(device=device)
    baseline = deepcopy(cpu_mlp).to(device=device, dtype=dtype)
    baseline_result = _measure_variant(baseline, inputs, target, device)
    del baseline
    fused = FusedSwiGLUMLP.from_mlp(cpu_mlp).to(device=device, dtype=dtype)
    fused_result = _measure_variant(fused, inputs, target, device)
    fused_result["loss"], fused_values = _values_for_comparison(fused, inputs, target, packed=True)
    del fused
    baseline = deepcopy(cpu_mlp).to(device=device, dtype=dtype)
    baseline_result["loss"], baseline_values = _values_for_comparison(baseline, inputs, target, packed=False)
    del baseline
    if device == "mps":
        _synchronize(device)
        torch.mps.empty_cache()

    comparison = _compare(baseline_values, fused_values)
    baseline_ms = baseline_result["forward_backward_median_ms"]
    fused_ms = fused_result["forward_backward_median_ms"]
    memory_deltas = {}
    for metric in ("sampled_peak_bytes", "sampled_growth_from_before_forward_bytes"):
        baseline_memory = baseline_result["memory"][metric]
        fused_memory = fused_result["memory"][metric]
        memory_deltas[metric] = {key: fused_memory[key] - value for key, value in baseline_memory.items()}
    row = {
        "device": device,
        "dtype": str(dtype).removeprefix("torch."),
        "status": "MEASURED",
        "baseline": baseline_result,
        "fused": fused_result,
        "fused_minus_baseline": {
            "forward_backward_median_ms": fused_ms - baseline_ms,
            **memory_deltas,
        },
        "baseline_over_fused_speedup": baseline_ms / fused_ms,
        "comparison": comparison,
    }
    if dtype == torch.float32:
        row["fp32_max_abs_lt_1e_5"] = _fp32_gate(comparison)
        perturbed = fused_values["output"].clone()
        perturbed.flatten()[0] += 4 * FP32_MAX_ABS
        bad_values = dict(fused_values, output=perturbed)
        row["fp32_perturbed_output_rejected"] = not _fp32_gate(_compare(baseline_values, bad_values))
    else:
        row["numerical_equivalence"] = "NOT_ASSERTED"
    return row


def run_ffn(shard=None, *, layer=0):
    cpu_mlp, source = load_qwen_mlp(shard, layer=layer)
    generator = torch.Generator().manual_seed(SEED)
    inputs = torch.randn(INPUT_SHAPE, generator=generator)
    target = 0.1 * torch.randn(INPUT_SHAPE, generator=generator)
    matrix = [_run_ffn_dtype(cpu_mlp, inputs, target, "cpu", torch.float32)]
    for dtype in (torch.float16, torch.bfloat16):
        if torch.backends.mps.is_available():
            matrix.append(_run_ffn_dtype(cpu_mlp, inputs, target, "mps", dtype))
        else:
            matrix.append({
                "device": "mps", "dtype": str(dtype).removeprefix("torch."),
                "status": "NOT_TESTED", "reason": "MPS unavailable",
            })
    return source, matrix


def run_router_smoke() -> dict:
    """Train on eight CPU samples and audit predictions on eight held-out samples."""
    from research_rl.models.efficient_ffn import (
        CrestMarginExpertRouter,
        FusedSwiGLUMLP,
        backbone_snapshot,
        check_backbone_unchanged,
    )

    started = perf_counter()
    base = FusedSwiGLUMLP(4, 4, bias=True)
    with torch.no_grad():
        gate, up = base.gate_up_proj.weight.chunk(2)
        gate.zero_()
        gate[0, 0] = -0.0
        up.zero_()
        up[:, 3] = 1.0
        base.gate_up_proj.bias.copy_(torch.tensor([1.0] * 4 + [0.0] * 4))
        base.down_proj.weight.copy_(torch.tensor([
            [-1.0, -0.2, -0.1, -0.05], [1.0, 0.2, 0.1, 0.05],
            [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
        ]))
        base.down_proj.bias.zero_()
    base.register_buffer("frozen_marker", torch.tensor(2.0))
    baseline = deepcopy(base).eval()
    experts = [deepcopy(base) for _ in range(3)]

    def projection_weights(expert):
        gate_weight, up_weight = expert.gate_up_proj.weight.detach().chunk(2)
        return {"gate": gate_weight, "up": up_weight, "down": expert.down_proj.weight.detach()}

    projections_before = [
        {name: weight.clone() for name, weight in projection_weights(expert).items()}
        for expert in experts
    ]
    e0, e1, e2, _ = torch.eye(4)
    prototypes = torch.stack([torch.stack([e0, e1]), torch.stack([-e0, -e1]), torch.stack([e2, -e2])])
    model = CrestMarginExpertRouter(base, experts, prototypes, min_similarity=0.65, margin=0.20)
    model.train()

    train_x = torch.tensor([
        [0.03, 0.02, 0.04, 1.30], [-0.05, 0.02, 0.03, -1.20],
        [0.70, -0.70, 0.01, 0.15], [-0.80, 0.80, 0.00, -0.17],
        [1.55, 0.11, 0.04, -0.25], [0.09, 1.35, -0.07, -0.32],
        [-1.45, -0.12, -0.06, 0.26], [-0.16, -1.60, 0.04, 0.34],
    ])
    train_y = torch.tensor([1, 0, 1, 0, 1, 1, 0, 0])
    eval_x = torch.tensor([
        [0.02, -0.04, 0.02, 0.95], [0.08, 0.06, -0.05, -1.06],
        [0.68, -0.68, 0.01, -0.20], [-0.86, 0.86, 0.05, 0.21],
        [1.28, 0.10, -0.03, -0.27], [0.13, 1.48, 0.09, -0.23],
        [-1.32, -0.17, 0.08, 0.29], [-0.09, -1.38, -0.04, 0.31],
    ])
    eval_y = torch.tensor([1, 0, 0, 1, 1, 1, 0, 0])
    expected_slots = torch.tensor([-1, -1, -1, -1, 0, 0, 1, 1])
    probe_x = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.81, -0.80, 0.0, 0.0]])

    base_before = backbone_snapshot(model.base)
    experts_before = [backbone_snapshot(expert) for expert in experts]
    router_buffers_before = model.prototypes.detach().clone()
    calls = [[] for _ in experts]
    hooks = []

    def record_expert_input(slot):
        def record(_module, args):
            calls[slot].append(args[0].detach().tolist())
        return record

    with torch.no_grad():
        baseline_output = baseline(eval_x)
        baseline_logits = baseline_output[:, :2]
        pretrain_logits = model(eval_x)[:, :2]
    for slot, expert in enumerate(experts):
        hooks.append(expert.register_forward_pre_hook(record_expert_input(slot)))
    learning_rate, weight_decay = 0.35, 0.1
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    optimizer.zero_grad(set_to_none=True)
    train_logits = model(train_x)[:, :2]
    loss = F.cross_entropy(train_logits, train_y)
    loss.backward()
    base_grad_none = all(parameter.grad is None for parameter in model.base.parameters())
    inactive_grad_none = all(parameter.grad is None for parameter in experts[2].parameters())
    gradients = []
    for expert in experts:
        packed_gradient = expert.gate_up_proj.weight.grad
        gate_grad, up_grad = (None, None) if packed_gradient is None else packed_gradient.chunk(2)
        gradients.append({"gate": gate_grad, "up": up_grad, "down": expert.down_proj.weight.grad})
    optimizer.step()
    for hook in hooks:
        hook.remove()

    base_after = backbone_snapshot(model.base)
    experts_after = [backbone_snapshot(expert) for expert in experts]
    projection_updates = []
    for slot, (expert, before, grads) in enumerate(zip(experts, projections_before, gradients, strict=True)):
        evidence = {}
        for name, after in projection_weights(expert).items():
            grad = grads[name]
            decay_only = before[name] * (1.0 - learning_rate * weight_decay) if grad is not None else before[name]
            evidence[name] = {
                "gradient_nonzero_elements": torch.count_nonzero(grad).item() if grad is not None else 0,
                "gradient_l2": grad.norm().item() if grad is not None else 0.0,
                "gradient_is_none": grad is None,
                "max_abs_weight_change": (after - before[name]).abs().max().item(),
                "max_abs_change_vs_decay_only": (after - decay_only).abs().max().item(),
            }
        projection_updates.append({"slot": slot, "projections": evidence})
    with torch.no_grad():
        training_loss_after = F.cross_entropy(model(train_x)[:, :2], train_y).item()
        actual_slots = model.route(eval_x)
        trained_output = model(eval_x)
        trained_logits = trained_output[:, :2]
        probe_slots = model.route(probe_x)
        train_slots = model.route(train_x)
        original_record = {"tokens": eval_x, "task_id": "new", "labels": eval_y}
        replaced_record = {"tokens": eval_x, "task_id": "old", "labels": 1 - eval_y}
        stripped_record = {"tokens": eval_x}
        metadata_invariance = all(
            torch.equal(model(record["tokens"]), trained_output)
            and torch.equal(model.route(record["tokens"]), actual_slots)
            for record in (original_record, replaced_record, stripped_record)
        )
    injection_rejections = {}
    for name, inject in {
        "route_task_id_keyword": lambda: model.route(eval_x, task_id="new"),
        "forward_task_id_keyword": lambda: model(eval_x, task_id="new"),
        "route_metadata_object": lambda: model.route(original_record),
        "forward_metadata_object": lambda: model(original_record),
    }.items():
        try:
            inject()
        except TypeError:
            injection_rejections[name] = True
        else:
            injection_rejections[name] = False

    sign_probe = deepcopy(model.base)
    bit_probe = deepcopy(model.base)
    with torch.no_grad():
        sign_probe.gate_up_proj.weight.view(torch.int32)[0, 0].bitwise_xor_(-(2**31))
        bit_probe.down_proj.weight.view(torch.int32)[1, 0].bitwise_xor_(1)
    signed_zero_rejected = torch.equal(sign_probe.gate_up_proj.weight, model.base.gate_up_proj.weight) and not check_backbone_unchanged(sign_probe, base_before)
    one_bit_rejected = torch.allclose(bit_probe.down_proj.weight, model.base.down_proj.weight) and not check_backbone_unchanged(bit_probe, base_before)

    baseline_predictions = baseline_logits.argmax(dim=-1)
    pretrain_predictions = pretrain_logits.argmax(dim=-1)
    trained_predictions = trained_logits.argmax(dim=-1)
    old_baseline_correct = int((baseline_predictions[:4] == eval_y[:4]).sum())
    old_trained_correct = int((trained_predictions[:4] == eval_y[:4]).sum())
    new_baseline_correct = int((baseline_predictions[4:] == eval_y[4:]).sum())
    new_pretrain_correct = int((pretrain_predictions[4:] == eval_y[4:]).sum())
    new_trained_correct = int((trained_predictions[4:] == eval_y[4:]).sum())
    split_is_disjoint = set(map(tuple, train_x.tolist())).isdisjoint(map(tuple, eval_x.tolist()))
    active_experts_changed = [before != after for before, after in zip(experts_before[:2], experts_after[:2])]
    active_projection_evidence = [
        projection for expert in projection_updates[:2] for projection in expert["projections"].values()
    ]
    expected_expert_inputs = [[train_x[expected_slots == slot].tolist()] if slot < 2 else [] for slot in range(3)]
    gates = {
        "disjoint_samples": split_is_disjoint,
        "route_matches_expected_slots": torch.equal(actual_slots, expected_slots) and torch.equal(train_slots, expected_slots),
        "zero_margin_tie_and_reserved_expert_probes": probe_slots.tolist() == [-1, 2, -1],
        "old_logits_exactly_match_baseline": torch.equal(trained_logits[:4], baseline_logits[:4]),
        "old_ffn_outputs_exactly_match_baseline": torch.equal(trained_output[:4], baseline_output[:4]),
        "old_accuracy_matches_baseline": old_baseline_correct == old_trained_correct == 4,
        "new_heldout_predictions_improved": new_baseline_correct == new_pretrain_correct == 0 and new_trained_correct == 4,
        "training_loss_decreased": training_loss_after < loss.item(),
        "backbone_frozen_and_byte_identical": not model.base.training
        and all(not parameter.requires_grad for parameter in model.base.parameters())
        and base_grad_none and check_backbone_unchanged(model.base, base_before),
        "prototypes_frozen_and_unchanged": "prototypes" in dict(model.named_buffers())
        and not model.prototypes.requires_grad and torch.equal(model.prototypes, router_buffers_before),
        "inactive_expert_untouched": inactive_grad_none and experts_before[2] == experts_after[2]
        and all(parameter not in optimizer.state for parameter in experts[2].parameters()),
        "all_experts_are_fused_swiglu": all(isinstance(expert, FusedSwiGLUMLP) for expert in experts),
        "active_experts_updated": all(active_experts_changed),
        "active_gate_up_down_gradients_and_updates": all(
            item["gradient_nonzero_elements"] > 0 and 0.0 < item["gradient_l2"] < float("inf")
            and item["max_abs_weight_change"] > 0.0 and item["max_abs_change_vs_decay_only"] > 0.0
            for item in active_projection_evidence
        ),
        "experts_received_only_selected_samples": calls == expected_expert_inputs,
        "task_id_injection_rejected": all(injection_rejections.values()),
        "outside_metadata_invariant": metadata_invariance,
        "backbone_sign_bit_change_detected": signed_zero_rejected,
        "backbone_single_bit_change_detected": one_bit_rejected,
    }
    failed = [name for name, passed in gates.items() if not passed]
    if failed:
        raise AssertionError(f"Router smoke gates failed: {', '.join(failed)}")

    return {
        "passed": True,
        "device": "cpu",
        "dataset": "synthetic_binary_classification",
        "expert_architecture": type(experts[0]).__name__,
        "expert_count": len(experts),
        "expert_hidden_size": base.hidden_size,
        "expert_intermediate_size": base.intermediate_size,
        "active_projection_updates": projection_updates,
        "n_train": len(train_x),
        "n_validation": len(eval_x),
        "n_train_old": 4,
        "n_train_new": 4,
        "n_validation_old": 4,
        "n_validation_new": 4,
        "optimizer_steps": 1,
        "training_loss_before": loss.item(),
        "training_loss_after": training_loss_after,
        "old_baseline_accuracy": old_baseline_correct / 4,
        "old_trained_accuracy": old_trained_correct / 4,
        "new_baseline_accuracy": new_baseline_correct / 4,
        "new_pretrain_accuracy": new_pretrain_correct / 4,
        "new_trained_accuracy": new_trained_correct / 4,
        "n_train_tokens_per_expert": [sum(len(batch) for batch in batches) for batches in calls],
        "validation_samples": [
            {
                "features": eval_x[index].tolist(),
                "split": "old" if index < 4 else "new",
                "label": eval_y[index].item(),
                "slot": actual_slots[index].item(),
                "baseline_prediction": baseline_predictions[index].item(),
                "untrained_router_prediction": pretrain_predictions[index].item(),
                "trained_router_prediction": trained_predictions[index].item(),
                "baseline_logits": baseline_logits[index].tolist(),
                "trained_logits": trained_logits[index].tolist(),
            }
            for index in range(len(eval_x))
        ],
        "backbone_snapshot_before": base_before,
        "backbone_snapshot_after": base_after,
        "expert_snapshots_before": experts_before,
        "expert_snapshots_after": experts_after,
        "task_id_injection_rejections": injection_rejections,
        "gates": gates,
        "wall_seconds": perf_counter() - started,
    }


def _chip_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor() or platform.machine()


def _print_report(report, out):
    print("Device / dtype       Baseline ms    Fused ms    Speedup    Max abs error")
    for row in report["matrix"]:
        label = f"{row['device']} / {row['dtype']}"
        if row["status"] != "MEASURED":
            print(f"{label:<20} {row['status']}")
            continue
        baseline = row["baseline"]["forward_backward_median_ms"]
        fused = row["fused"]["forward_backward_median_ms"]
        max_abs = max((value["max_abs"] for value in row["comparison"].values() if value["finite"]), default=float("nan"))
        print(f"{label:<20} {baseline:11.4f} {fused:11.4f} {row['baseline_over_fused_speedup']:9.3f}x {max_abs:16.4g}")
        if row["device"] == "mps":
            up = row["comparison"]["up_proj.weight_grad"]
            ratio = up["max_abs_over_reference_max_abs"]
            if ratio is not None:
                print(f"  up.weight grad max error {up['max_abs']:.9g} / reference max {up['reference_max_abs']:.9g} = {ratio:.6%}")
    router = report["router"]
    print(f"Router old accuracy {router['old_baseline_accuracy']:.0%} -> {router['old_trained_accuracy']:.0%}, "
          f"new accuracy {router['new_baseline_accuracy']:.0%} -> {router['new_trained_accuracy']:.0%}")
    passed = sum(report["gates"].values())
    print(f"Gates {passed}/{len(report['gates'])}; internal wall {report['meta']['internal_wall_seconds']:.3f} s")
    print(f"Results {out}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Path for the measured JSON report")
    parser.add_argument("--shard", type=Path, help="Optional explicit local Qwen3.5-0.8B safetensors shard")
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source, matrix = run_ffn(args.shard, layer=args.layer)
    router = run_router_smoke()
    measured = [row for row in matrix if row["status"] == "MEASURED"]
    gates = {
        "cpu_fp32_max_abs_lt_1e_5": matrix[0]["fp32_max_abs_lt_1e_5"],
        "cpu_fp32_perturbed_output_rejected": matrix[0]["fp32_perturbed_output_rejected"],
        "measured_outputs_and_gradients_finite": all(
            value["finite"] for row in measured for value in row["comparison"].values()
        ),
        **{f"router_{name}": passed for name, passed in router["gates"].items()},
    }
    report = {
        "meta": {
            "model_weights": source,
            "platform": platform.platform(),
            "chip": _chip_name(),
            "system_physical_memory_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "torch": str(torch.__version__),
            "cpu_threads": torch.get_num_threads(),
            "mps_available": torch.backends.mps.is_available(),
            "input_shape": list(INPUT_SHAPE),
            "input_seed": SEED,
            "objective": "Mean squared error of float32 output against a fixed synthetic float32 target",
            "warmups_per_variant": WARMUPS,
            "timed_repetitions_per_variant": REPEATS,
            "timing_scope": "Eager forward, scalar loss and backward. Synchronized before and after each MPS step.",
            "comparison_scope": "Per tensor, max absolute difference divided by the reference tensor's max absolute value is a normalized error. CPU FP32 is gated; MPS errors are measured without an equivalence threshold.",
            "packed_gradient_readback": "Transfer gate_up_proj.weight.grad to CPU at its native dtype before splitting and converting to float32 for comparison.",
            "memory_scope": {
                "sampling": "A separate untimed step after warmups and timing. One measured variant live at a time. The maximum of the sampled phases is a lower bound on the transient peak.",
                "rss_bytes": "Host process RSS from psutil. Warmed process pages and allocator state can persist across variants.",
                "mps_current_allocated_bytes": "MPS allocator bytes occupied by live tensors.",
                "mps_driver_allocated_bytes": "Metal driver allocation including cached pools and framework allocations. MPS cache is cleared before each sampled step.",
                "unified_memory": "The CPU RSS and MPS figures can overlap on unified memory. Interpret each metric separately.",
            },
            "wall_limit_seconds": WALL_LIMIT_S,
        },
        "gates": gates,
        "matrix": matrix,
        "router": router,
        "not_tested": {
            "torch_compile": {"status": "NOT_TESTED", "reason": "Eager benchmark within wall-clock budget"},
            "rtx_5090_cuda_fp8": {"status": "NOT_TESTED", "reason": "CUDA/RTX 5090 unavailable on this host"},
            "cuda_profiler_true_peak": {"status": "NOT_TESTED", "reason": "CPU RSS and MPS phase samples only"},
            "whole_model_training": {"status": "NOT_TESTED", "reason": "Single cached Qwen layer and a synthetic router fixture"},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    internal_wall = perf_counter() - PROCESS_STARTED
    report["meta"]["internal_wall_seconds"] = internal_wall
    gates["internal_wall_under_30s"] = internal_wall < WALL_LIMIT_S
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _print_report(report, args.out)
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
