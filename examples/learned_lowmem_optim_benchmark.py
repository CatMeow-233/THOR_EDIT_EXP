"""Run both learned low-memory optimizer tracks on one physical device."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import struct
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_OUTPUT = ROOT / "runs/learned_lowmem_optim/results.json"
SYSTEM_PYTHON = "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"
DEFAULT_SEEDS = (0, 1, 2)
TRACKS = (
    ("exp_finetune_lowmem", "loss_predictor_opt", "run_finetune"),
    ("exp_pretrain_lowmem", "pretrain_opt", "run_pretrain"),
)
HISTORICAL_SHA256 = {
    "runs/efficient_train/results.json": "bd8f4fac99861f74d3d46e4c6244652a039d5b62954961550d74b71c4e0930fd",
    "runs/v2_followup/results.json": "a5d644a926796573f41928e3e7ee4ad61211ee92c5390445520bc895d46814bc",
    "runs/synthesis_v2/results.json": "4f65f9eafe7b2d47b23d3ac59b97804293a02eb64c7dfaaded8d8ad4f99b1bd1",
    "runs/core_algo_suite/results.json": "5cea2298b265f3dba88c094b4909415449ea8daacf39c32c2a7ad62c6328e247",
    "runs/se_minimal/se_benchmark_results.json": "e3c1d5f2cd6f78f05ab795873a1f2fd650f74c786f78815d4728297df547aa55",
    "runs/v3_bio_transfer/results.json": "839d7217c39c58208704d52c820f4de2c9ca0a8809550d5504fe00e5174877ed",
    "runs/fast_matmul/results.json": "2d00ca3112495995a27c298f7cfce556a0414f83cfd9d9639d4723ce97dd7297",
}
BLAS_THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)
SOURCE_FILES = (
    "examples/learned_lowmem_optim_benchmark.py",
    "tests/research_rl/test_learned_lowmem_optim.py",
    "research_rl/optim_lab/lm_tasks.py",
    "research_rl/optim_lab/baselines.py",
    "research_rl/optim_lab/memory_audit.py",
    "research_rl/optim_lab/loss_predictor_opt.py",
    "research_rl/optim_lab/ft_experiment.py",
    "research_rl/optim_lab/pretrain_opt.py",
    "research_rl/optim_lab/pt_experiment.py",
)


class GateFailure(RuntimeError):
    """A hard protocol requirement failed."""


def parse_seeds(value):
    try:
        seeds = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if min(seeds) < 0 or max(seeds) >= 2**63 or len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("seeds must be distinct integers in [0, 2**63)")
    return seeds


def historical_gate(root=ROOT):
    checks = {}
    for name, expected in HISTORICAL_SHA256.items():
        try:
            actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        except FileNotFoundError:
            actual = None
        checks[name] = {"expected_sha256": expected, "actual_sha256": actual, "pass": actual == expected}
    return {"pass": all(check["pass"] for check in checks.values()), "files": checks}


def require_history(stage):
    check = historical_gate()
    if not check["pass"]:
        changed = ", ".join(name for name, row in check["files"].items() if not row["pass"])
        raise GateFailure(f"historical results changed {stage}: {changed}")
    return check


def fingerprint_sources():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def validate_output(destination, *, canonical):
    if destination is None:
        return
    if any(destination == (ROOT / name).resolve() or (
        destination.exists() and destination.samefile(ROOT / name)
    ) for name in HISTORICAL_SHA256):
        raise GateFailure("the output path points to a protected historical result")
    if destination == OFFICIAL_OUTPUT.resolve() and not canonical:
        raise GateFailure("the official output requires the default three-seed formal protocol")


def runtime(requested):
    # Set controls before loading either numerical library in the CLI process.
    os.environ.update(dict.fromkeys(BLAS_THREAD_VARIABLES, "1"))
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import numpy as np
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = "cpu" if requested == "auto" else requested
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise GateFailure("MPS was requested and is unavailable")
        x = torch.ones(2, device=device, requires_grad=True)
        (x @ x).backward()
        torch.mps.synchronize()
        if x.grad is None or x.grad.device.type != "mps" or x.grad.tolist() != [2.0, 2.0]:
            raise GateFailure("real MPS forward/backward probe failed")
    return device, {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_no_bytecode": sys.flags.dont_write_bytecode == 1,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "blas_environment": {name: os.environ[name] for name in BLAS_THREAD_VARIABLES},
        "mps_available": torch.backends.mps.is_available(),
        "mps_backward_probe": "passed" if device == "mps" else "not_run",
        "mps_cpu_fallback_enabled": False,
        "os": platform.platform(),
        "machine": platform.machine(),
        "hardware_model": sysctl("hw.model"),
        "processor": sysctl("machdep.cpu.brand_string"),
        "physical_memory_bytes": sysctl("hw.memsize", int),
    }


def sysctl(name, convert=str):
    if sys.platform != "darwin":
        return None
    result = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=False)
    return convert(result.stdout.strip()) if result.returncode == 0 else None


def gate_passes(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        # A parent can summarize a decision without treating evidence as subgates.
        for key in ("pass", "passed", "ok"):
            if key in value:
                return value[key] is True
        if isinstance(value.get("status"), str):
            return value["status"].lower() in {"pass", "passed", "ok", "success", "succeeded"}
        if value:
            return all(gate_passes(check) for check in value.values())
    return False


def run_track(module_name, entry, seeds, device, *, quick):
    module = importlib.import_module(f"research_rl.optim_lab.{module_name}")
    start = perf_counter()
    result = getattr(module, entry)(seeds, device, quick=quick)
    elapsed = perf_counter() - start
    if not isinstance(result, dict) or not isinstance(result.get("gates"), dict) or not result["gates"]:
        raise GateFailure(f"{entry} returned no auditable hard gates")
    failed = [name for name, check in result["gates"].items() if not gate_passes(check)
              and not (quick and name == "equal_wall_clock_observed")]
    if failed:
        raise GateFailure(f"{entry} failed hard gates: {', '.join(failed)}")
    return result, elapsed


def strict_json(document):
    return json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def validate_step_trace(forwards, steps):
    if type(steps) is not int or steps <= 0 or len(forwards) != steps or any(
        type(count) is not int or count != 1 for count in forwards
    ):
        raise GateFailure("expected one observed training forward in every step")


def verify_lr_grids(grids, *, identical_pair):
    """Require equal search budgets and a common grid for the fitted ablation."""
    if len(grids) < 2 or any(len(rates) != 3 or len(set(rates)) != 3 or any(
        not math.isfinite(lr) or lr <= 0 for lr in rates
    ) for rates in grids.values()):
        raise GateFailure("every optimizer must receive three distinct positive LR trials")
    skeleton, fitted = identical_pair
    if grids.get(skeleton) != grids.get(fitted) or skeleton not in grids or fitted not in grids:
        raise GateFailure("the fitted optimizer and skeleton must use the same LR grid")


def coefficient_freeze_gate(expected, before, after):
    return isinstance(expected, str) and len(expected) == 64 and before == after == expected


def observed_forward_regression(device):
    import torch
    from research_rl.optim_lab import lm_tasks

    config = lm_tasks.LMConfig(dim=16, layers=1, heads=2, vocab_size=24, seq_len=12)
    train = lm_tasks.make_batches(config, 90021, "regression/train", "ood", steps=3, device=device)
    validation = lm_tasks.make_batches(config, 90022, "regression/validation", "ood", steps=2, device=device)

    def trial(inject_extra):
        model = lm_tasks.make_model(config, 90023, device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        if inject_extra:
            def extra_forward(_optimizer, _args, _kwargs):
                with torch.no_grad():
                    model(train[0][0])

            optimizer.register_step_pre_hook(extra_forward)
        result = lm_tasks.run_trial(model, optimizer, train, validation, device=device)
        return {key: result[key] for key in (
            "status", "steps_planned", "steps_completed", "forward_calls_per_step",
            "eval_forward_calls", "initial_state_hash", "batch_order_hash", "consumed_batch_order_hash",
            "eval_batch_order_hash", "spike_schedule",
        )}

    clean = trial(False)
    broken = trial(True)
    validate_step_trace(clean["forward_calls_per_step"], clean["steps_planned"])
    passed = clean["status"] == "ok" and broken["status"] == "forward_budget_exceeded" and (
        broken["forward_calls_per_step"] == [2]
    )
    return {"passed": passed, "clean": clean, "injected_extra_forward": broken}


def validate_wide_wall_protocol(pre, seeds, *, quick):
    from research_rl.optim_lab.pt_experiment import FITTED

    wall = pre["wide_matched_wall"]
    budget = 0.25 if quick else 0.5
    step_cap = wall["safety_max_steps"]
    cases = wall["cases"]
    if (wall["status"] != "ok" or wall["wall_budget_seconds"] != budget
            or (wall["model"]["layers"], wall["model"]["dim"]) != (4, 128)
            or [case["seed"] for case in cases] != list(seeds)):
        raise GateFailure("wide fixed-wall matrix differs from the declared budget, model, or seeds")
    fixed_step_cases = {case["seed"]: case for case in pre["formal"]["ood_cross_size_4x128"]["cases"]}
    for case in cases:
        runs = case["runs"]
        fixed_step_data = fixed_step_cases[case["seed"]]["data"]
        if (case["status"] != "ok" or not gate_passes(case["gates"])
                or set(runs) != set(pre["methods"]) or case["wall_budget_seconds"] != budget
                or case["safety_max_steps"] != step_cap or case["model"] != wall["model"]
                or case["data"]["train"]["batch_order_hash"] == fixed_step_data["train"]["batch_order_hash"]
                or case["data"]["model_seed"] == fixed_step_data["model_seed"]):
            raise GateFailure("wide fixed-wall case is incomplete or reused fixed-step inputs")
        for method, run in runs.items():
            if run["status"] != "ok" or not gate_passes(run["gates"]) or run["wall_budget_seconds"] != budget:
                raise GateFailure(f"{method} did not pass the wide fixed-wall budget")
            attempted = run["train_steps"]
            validate_step_trace(run["forward_calls_per_step"], attempted)
            counts = run["step_completion_train_seconds"]
            if (not 0 < attempted < step_cap or attempted != len(counts)
                    or not all(0 < before < after for before, after in zip(counts, counts[1:]))
                    or counts[-1] != run["train_seconds"] or counts[-1] < budget
                    or any(value >= budget for value in counts[:-1])):
                raise GateFailure(f"{method} stopped outside the wide fixed-wall deadline rules")
            samples = run["time_samples"]
            if not samples or not all(positive_checkpoint(row, budget, attempted)
                                      and row["train_seconds"] == counts[row["step"] - 1] for row in samples):
                raise GateFailure(f"{method} has an invalid positive-step evaluation at the wide fixed-wall deadline")
            actual = max(samples, key=lambda row: (row["train_seconds"], row["step"]))
            if (run["final_validation"] != actual or run["selected_step"] != actual["step"]
                    or run["selected_train_seconds"] != actual["train_seconds"]
                    or run["sampling_lag_seconds"] != budget - actual["train_seconds"]
                    or run["val_loss"] != actual["loss"] or run["val_ppl"] != actual["val_ppl"]):
                raise GateFailure(f"{method} did not select the latest actual checkpoint on or before the deadline")
            if method == FITTED and not coefficient_freeze_gate(
                pre["fit"]["selected_coefficients_sha256"],
                run["coefficients_sha256_before"], run["coefficients_sha256_after"],
            ):
                raise GateFailure("frozen pretraining law changed during a wide fixed-wall trial")
    return {"passed": True, "budget_seconds": budget, "safety_max_steps": step_cap,
            "seeds": list(seeds), "positive_checkpoint_count": len(cases) * len(pre["methods"])}


def validate_formal_protocol(fine, pre, seeds, *, quick):
    from research_rl.optim_lab.ft_experiment import CANDIDATE, SKELETON
    from research_rl.optim_lab.pt_experiment import FITTED, SKELETON as PRETRAIN_SKELETON

    fine_grid = {method: [row["lr"] for row in grid["candidates"]] for method, grid in fine["dev"]["grid"].items()}
    pre_grid = {method: [row["lr"] for row in grid] for method, grid in pre["dev"]["trials"].items()}
    verify_lr_grids(fine_grid, identical_pair=(SKELETON, CANDIDATE))
    verify_lr_grids(pre_grid, identical_pair=(PRETRAIN_SKELETON, FITTED))
    fine_budget, pre_budget = fine["meta"]["budget"], pre["budget"]
    fine_rows = fine["formal"]["trials"]
    fine_expected = {(case, scenario, method, seed)
                     for case in ("short", "long_ood", "cross_size") for scenario in ("clean", "stress")
                     for method in fine_grid for seed in seeds}
    observed = [(row["case"], row["scenario"], row["method"], row["seed"]) for row in fine_rows]
    if len(observed) != len(fine_expected) or set(observed) != fine_expected:
        raise GateFailure("the fine-tuning trial matrix is incomplete or duplicated")
    for row in fine_rows:
        expected_steps = fine_budget[{"long_ood": "long", "cross_size": "cross"}.get(row["case"], row["case"])]
        if row["steps_completed"] != expected_steps:
            raise GateFailure("a fine-tuning trial did not complete the declared step budget")
        if row["forward_calls"] != expected_steps or row["forward_calls_per_step"] != 1:
            raise GateFailure("a fine-tuning trial exceeded its training forward budget")
        validate_step_trace([frame["forward_calls"] for frame in row["step_metrics"]], expected_steps)
        if row["method"] == CANDIDATE:
            if not coefficient_freeze_gate(
                fine["fit"]["coefficient_sha256"], row["coefficients_sha256_before"], row["coefficients_sha256_after"]
            ):
                raise GateFailure("frozen fine-tuning predictor coefficients changed")
            if not coefficient_freeze_gate(
                fine["fit"]["controller_sha256"], row["controller_sha256_before"], row["controller_sha256_after"]
            ) or row["controller_runtime_checks"] != expected_steps:
                raise GateFailure("fine-tuning risk threshold or other frozen controller parameters changed")
    pre_models = {}
    for name, key, shape in (("ood_long_2x64", "long_steps", (2, 64)),
                             ("ood_cross_size_4x128", "wide_steps", (4, 128))):
        cases = pre["formal"][name]["cases"]
        if [case["seed"] for case in cases] != list(seeds):
            raise GateFailure("pretraining did not cover the declared seed sequence")
        for case in cases:
            model = case["model"]
            if set(case["runs"]) != set(pre_grid) or (model["layers"], model["dim"]) != shape:
                raise GateFailure("pretraining model size or method matrix differs from protocol")
            pre_models[name] = model
            for method, run in case["runs"].items():
                if run["train_steps"] != pre_budget[key]:
                    raise GateFailure(f"{method} did not complete the declared pretraining step budget")
                validate_step_trace(run["forward_calls_per_step"], pre_budget[key])
                if method == FITTED and not coefficient_freeze_gate(
                    pre["fit"]["selected_coefficients_sha256"], run["coefficients_sha256_before"],
                    run["coefficients_sha256_after"],
                ):
                    raise GateFailure("frozen pretraining law coefficients changed")
    fine_models = {name: fine["meta"][f"{name}_model"] for name in ("small", "large")}
    if [(model["layers"], model["dim"]) for model in fine_models.values()] != [(2, 64), (4, 128)]:
        raise GateFailure("fine-tuning model shapes differ from protocol")
    if not quick and (fine_budget["fit"], fine_budget["short"], fine_budget["long"],
                      pre_budget["fit_steps"], pre_budget["long_steps"]) != (48, 48, 336, 48, 336):
        raise GateFailure("formal fitting and long OOD budgets must be 48 and 336 steps")
    if not quick and (fine_budget["cross"], pre_budget["wide_steps"]) != (48, 100):
        raise GateFailure("formal cross-size fixed-step budgets must be 48 and 100 steps")
    if not quick and any(not 12 <= model["seq_len"] <= 16 for model in (*fine_models.values(), *pre_models.values())):
        raise GateFailure("formal sequence length is outside the declared range")
    return {
        "passed": True,
        "finetune_models": fine_models, "pretrain_models": pre_models,
        "finetune_budget": {**fine_budget, "batch_size": fine["meta"]["batch_size"]},
        "pretrain_budget": pre_budget,
        "formal_long_to_fit_ratio": {"finetune": fine_budget["long"] / fine_budget["fit"],
                                     "pretrain": pre_budget["long_steps"] / pre_budget["fit_steps"]},
        "finetune_dev_lr_grids": fine_grid, "pretrain_dev_lr_grids": pre_grid,
        "finetune_trial_count": len(fine_rows),
        "pretrain_trial_count": sum(len(case["runs"]) for block in pre["formal"].values() for case in block["cases"]),
        "pretrain_independent_wide_fixed_wall": validate_wide_wall_protocol(pre, seeds, quick=quick),
        "holdout": {"status": "procedurally_isolated_in_this_run",
                    "cryptographically_sealed_from_experiment_author": False,
                    "source": "fit/dev/formal partition gates; locally generated deterministic holdouts"},
    }


def qwen_text_header():
    """Inspect local safetensors metadata without mapping or reading weights."""
    hf_home = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
    hf_hub = Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", hf_home / "hub")))
    snapshots = hf_hub.expanduser() / "models--Qwen--Qwen3.5-0.8B/snapshots"
    for snapshot in sorted(snapshots.glob("*")):
        shards = sorted(snapshot.glob("*.safetensors"))
        if not shards or not (snapshot / "config.json").is_file():
            continue
        config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["text_config"]
        tensors, shard_headers = {}, {}
        for shard in shards:
            with shard.open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                if header_len > 100_000_000:
                    raise ValueError(f"invalid safetensors header size in {shard.name}")
                raw_header = handle.read(header_len)
            if len(raw_header) != header_len:
                raise ValueError(f"truncated safetensors header in {shard.name}")
            shard_headers[shard.name] = hashlib.sha256(raw_header).hexdigest()
            for name, tensor in json.loads(raw_header).items():
                if name.startswith("model.language_model."):
                    if name in tensors:
                        raise ValueError(f"duplicate text tensor in cached Qwen checkpoint: {name}")
                    tensors[name] = tensor
        embedding = tensors.get("model.language_model.embed_tokens.weight", {})
        layer_ids = {int(name.split(".")[3]) for name in tensors if name.startswith("model.language_model.layers.")}
        if config.get("tie_word_embeddings") is not True or embedding.get("shape") != [
            config["vocab_size"], config["hidden_size"]
        ] or layer_ids != set(range(config["num_hidden_layers"])):
            continue
        return tensors, {
            "status": "derived_from_local_checkpoint_metadata",
            "model_id": "Qwen/Qwen3.5-0.8B",
            "revision": snapshot.name,
            "source": str(snapshot),
            "safetensors_header_sha256": shard_headers,
            "scope": "text stack; tied embedding/head counted once; vision and MTP excluded",
            "text_layers": len(layer_ids),
            "text_hidden_size": config["hidden_size"],
            "vocab_size": config["vocab_size"],
            "parameter_tensors": len(tensors),
            "parameters": sum(math.prod(tensor["shape"]) for tensor in tensors.values()),
            "checkpoint_text_tensor_bytes": sum(
                tensor["data_offsets"][1] - tensor["data_offsets"][0] for tensor in tensors.values()
            ),
        }
    return None, {"status": "not_measured", "reason": "local Qwen checkpoint metadata unavailable"}


def memory_row(audit):
    return {key: audit[key] for key in (
        "status", "parameter_count", "actual_optimizer_state_bytes", "bytes_per_param", "ratio_vs_adamw_fp32",
    )}


def measured_memory_summary(fine, pre, qwen):
    def stable_layout(audits):
        summaries = [memory_row(audit) for audit in audits]
        if not summaries or any(row != summaries[0] for row in summaries[1:]):
            raise GateFailure("optimizer tensor layout differs across equivalent trials")
        return {**summaries[0], "measured_trials": len(summaries)}

    fine_rows = fine["formal"]["trials"]
    finetune_small = {
        size: {method: stable_layout(row["memory"] for row in fine_rows if row["method"] == method
                                    and (row["case"] == "cross_size") == large)
               for method in fine["meta"]["methods"]}
        for size, large in (("2x64", False), ("4x128", True))
    }
    pretrain_small = {
        case: {method: stable_layout(row["runs"][method]["memory"] for row in group["cases"])
               for method in pre["methods"]}
        for case, group in pre["formal"].items()
    }
    def qwen_summary(real):
        return {"status": real["status"], "methods": {
            method: row["optimizer_state"] if row["status"] == "derived_from_state_layout"
            else memory_row(row["optimizer_state"]) for method, row in real["methods"].items()
        }}

    return {
        "finetune": {"small_lm": finetune_small, "qwen_layer_zero_ffn": qwen_summary(fine["formal"]["real_model_memory"])},
        "pretrain": {"small_lm": pretrain_small, "qwen_layer_zero_ffn": qwen_summary(qwen)},
    }


def pretrain_qwen_ledger(pre, device):
    import torch
    from research_rl.optim_lab import ft_experiment, memory_audit, pt_experiment

    started = perf_counter()
    weights, source = ft_experiment._real_weights()
    if weights is None:
        return {"status": source["status"], "source": source, "methods": {}, "wall_seconds": perf_counter() - started}
    generator = torch.Generator(device="cpu").manual_seed(83001)
    inputs = torch.randn((2, 3, 1024), generator=generator, dtype=torch.float32).to(device)
    targets = torch.randn((2, 3, 1024), generator=generator, dtype=torch.float32).to(device)
    selected = pre["dev"]["selected_lr"]
    coefficients = pre["fit"]["selected_coefficients"]
    methods = {}
    for method, lr in selected.items():
        if method == "muon_adamw_hybrid":
            # The FFN only contains 2-D matrices, so this hybrid routes all three to Muon.
            count = source["parameters"]
            methods[method] = {"status": "derived_from_state_layout", "train_step_seconds": None,
                               "optimizer_state": {"status": "derived_from_state_layout", "parameter_count": count,
                                   "actual_optimizer_state_bytes": None, "projected_optimizer_state_bytes": count * 4,
                                   "source": "one FP32 Muon momentum per matrix element; no AdamW-routed tensors"}}
            continue
        model = ft_experiment._QwenMLP(weights, device)
        optimizer = pt_experiment._optimizer(method, model, lr, coefficients)
        freeze_digest = getattr(optimizer, "coefficient_sha256", None)
        before = freeze_digest() if freeze_digest else None
        if device == "mps":
            torch.mps.synchronize()
        start_step = perf_counter()
        loss = torch.nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        if device == "mps":
            torch.mps.synchronize()
        step_seconds = perf_counter() - start_step
        finite_and_changed = all(
            weight.grad is not None and torch.isfinite(weight.grad).all().item() and weight.grad.any().item()
            and torch.isfinite(weight).all().item()
            and not torch.equal(weight.detach().cpu(), weights[name])
            for name, weight in ((key, layer.weight) for key, layer in model.named_children())
        )
        loss_value = float(loss.detach())
        passed = finite_and_changed and math.isfinite(loss_value)
        methods[method] = {
            "status": "completed" if passed else "failed",
            "train_step_seconds": step_seconds,
            "loss_before_step": loss_value if math.isfinite(loss_value) else None,
            "optimizer_state": memory_audit.audit_optimizer(optimizer, model),
            "coefficients_sha256_before": before,
            "coefficients_sha256_after": freeze_digest() if freeze_digest else None,
        }
    reference = methods["adamw_fp32"]["optimizer_state"]["actual_optimizer_state_bytes"]
    measured = [method for method in methods.values() if method["status"] != "derived_from_state_layout"]
    for method in measured:
        audit = method["optimizer_state"]
        budget = memory_audit.check_budget(audit["actual_optimizer_state_bytes"], reference)
        audit.update(reference_bytes=reference, ratio_vs_adamw_fp32=budget["ratio"])
        audit["gates"]["memory_budget"] = budget
    fitted = methods[pt_experiment.FITTED]
    skeleton = methods[pt_experiment.SKELETON]
    gates = {
        "actual_update_and_auditable_state": all(row["status"] == "completed" and
            row["optimizer_state"]["gates"]["complete_scan"]["passed"] for row in measured),
        "candidate_at_most_half_adamw": fitted["optimizer_state"]["gates"]["memory_budget"]["passed"],
        "candidate_and_skeleton_same_storage": fitted["optimizer_state"]["actual_optimizer_state_bytes"] ==
            skeleton["optimizer_state"]["actual_optimizer_state_bytes"],
        "fitted_coefficients_frozen": coefficient_freeze_gate(pre["fit"]["selected_coefficients_sha256"],
            fitted["coefficients_sha256_before"], fitted["coefficients_sha256_after"]),
    }
    if not all(gates.values()):
        raise GateFailure(f"pretraining audit of local Qwen weights failed: {gates}")
    return {"status": "completed", "source": source, "methods": methods, "gates": gates,
            "gradient_objective": "same local FP32 SwiGLU forward/backward MSE inputs and targets as fine-tuning",
            "wall_seconds": perf_counter() - started}


def mean(values):
    values = list(values)
    return statistics.mean(values) if values and all(value is not None for value in values) else None


def difference(value, reference):
    return value - reference if value is not None and reference is not None else None


def nll_to_ppl(value):
    return math.exp(value) if value is not None and value < 709 else None


def summarize_finetune(fine):
    from research_rl.optim_lab import ft_experiment as ft

    fit_seconds = fine["fit"]["outer_fit_seconds"]
    times = {}
    for row in fine["formal"]["trials"]:
        key = (row["case"], row["scenario"], row["method"])
        times.setdefault(key, []).append(row["train_seconds"] + row["validation_seconds"])
    table = {}
    for case, scenarios in fine["summary"].items():
        table[case] = {}
        for scenario, methods in scenarios.items():
            candidate_nll = methods[ft.CANDIDATE]["mean_validation_nll"]
            table[case][scenario] = {
                method: {
                    "status": "measured" if row["nonfinite"] == row["severely_diverged"] == 0 else "unstable",
                    "mean_validation_nll": row["mean_validation_nll"],
                    "geometric_mean_validation_ppl": {kind: nll_to_ppl(loss) for kind, loss in row["mean_validation_nll"].items()},
                    "mean_validation_nll_delta_from_initial": row["mean_validation_nll_delta"],
                    "mean_train_step_milliseconds": row["mean_seconds_per_train_step"] * 1000,
                    "mean_train_and_eval_seconds": mean(times[case, scenario, method]),
                    "first_run_train_eval_and_extra_fit_seconds": mean(times[case, scenario, method])
                    + (fit_seconds if method == ft.CANDIDATE else 0),
                    "fitted_minus_method_nll": {kind: difference(candidate_nll[kind], reference)
                                              for kind, reference in row["mean_validation_nll"].items()},
                } for method, row in methods.items()
            }
    comparison_cells = [(case, scenario, methods) for case, scenarios in table.items()
                        for scenario, methods in scenarios.items()]
    ablation_deltas = [methods[ft.SKELETON]["fitted_minus_method_nll"]["new"]
                       for _, _, methods in comparison_cells]
    return {"status": "measured", "fixed_step_comparisons": table,
            "fitted_beats_skeleton_in_every_new_domain_cell": all(delta is not None and delta < 0 for delta in ablation_deltas),
            "one_time_fit_wall_seconds": fit_seconds,
            "fit_time_source": "outer_fit_seconds includes base preparation, fit trajectories and regression"}


def positive_checkpoint(row, target, step_cap):
    return (
        row.get("status") == "ok"
        and type(row.get("step")) is int and 0 < row["step"] <= step_cap
        and row.get("train_seconds") is not None and 0 < row["train_seconds"] <= target
        and all(row.get(key) is not None and math.isfinite(row[key]) for key in ("loss", "val_ppl"))
    )


def summarize_train_endpoints(cases, key, candidate):
    methods = tuple(cases[0]["runs"])
    by_seed = []
    for case in cases:
        endpoint = case["equal_wall_clock"].get(key)
        if endpoint is None:
            continue
        target = endpoint["target_train_seconds"]
        rows = {}
        for method, run in case["runs"].items():
            step_cap = run["budget_train_steps"]
            row = endpoint["methods"].get(method, {})
            valid = target is not None and positive_checkpoint(row, target, step_cap)
            if row.get("status") == "ok" and not valid:
                raise GateFailure(f"invalid positive-step pretraining endpoint for {method}")
            rows[method] = {
                "status": "measured" if valid else row.get("status", "unavailable"),
                "step_cap": step_cap,
                "step": row["step"] if valid else None,
                "reached_step_cap": row["step"] == step_cap if valid else None,
                "checkpoint_train_seconds": row["train_seconds"] if valid else None,
                "sampling_lag_seconds": target - row["train_seconds"] if valid else None,
                "validation_nll": row["loss"] if valid else None,
                "validation_ppl": row["val_ppl"] if valid else None,
            }
        by_seed.append({"seed": case["seed"], "target_train_seconds": target, "methods": rows})

    summary = {}
    for method in methods:
        observed = [seed["methods"][method] for seed in by_seed if seed["methods"][method]["status"] == "measured"]
        paired_deltas = [
            seed["methods"][candidate]["validation_ppl"] - seed["methods"][method]["validation_ppl"]
            for seed in by_seed if all(seed["methods"][name]["status"] == "measured" for name in (candidate, method))
        ]
        summary[method] = {
            "available_seed_count": len(observed),
            "unavailable_seed_count": len(by_seed) - len(observed),
            "step_cap_reached_count": sum(row["reached_step_cap"] for row in observed),
            "mean_validation_nll": mean(row["validation_nll"] for row in observed),
            "mean_validation_ppl": mean(row["validation_ppl"] for row in observed),
            "paired_seeds_with_fitted": len(paired_deltas),
            "mean_fitted_minus_method_ppl": mean(paired_deltas),
        }
    complete = sum(all(row["status"] == "measured" for row in seed["methods"].values()) for seed in by_seed)
    return {
        "status": ("not_needed" if not by_seed else "measured" if complete == len(by_seed)
                   else "some_methods_missing_positive_steps"),
        "available_all_method_seed_count": complete,
        "unavailable_all_method_seed_count": len(by_seed) - complete,
        "not_applicable_seed_count": len(cases) - len(by_seed),
        "by_seed": by_seed,
        "methods": summary,
    }


def summarize_equal_train_seconds(cases, candidate):
    checkpoints = [{row["target_train_seconds"]: row["methods"] for row in case["equal_wall_clock"]["points"]}
                   for case in cases]
    common_targets = sorted(set.intersection(*(set(rows) for rows in checkpoints)))
    table = []
    for target in common_targets:
        rows = [checkpoints_for_seed[target] for checkpoints_for_seed in checkpoints]
        if any(cell.get("step") in (None, 0) or cell.get("val_ppl") is None for row in rows for cell in row.values()):
            continue
        fitted_ppl = mean(row[candidate]["val_ppl"] for row in rows)
        table.append({"target_train_seconds": target, "methods": {
            method: {
                "mean_validation_nll": mean(row[method]["loss"] for row in rows),
                "mean_validation_ppl": ppl,
                "fitted_minus_method_ppl": difference(fitted_ppl, ppl),
                "mean_completed_steps": mean(row[method]["step"] for row in rows),
                "max_sampling_lag_seconds": max(row[method]["sampling_lag_seconds"] for row in rows),
            } for method in rows[0] if (ppl := mean(row[method]["val_ppl"] for row in rows)) is not None
        }})
    return {"status": "measured" if table else "no_nonzero_common_registered_checkpoint", "points": table,
            "strict_duration_endpoint": summarize_train_endpoints(cases, "endpoint", candidate),
            "step_capped_endpoint": summarize_train_endpoints(cases, "step_capped_endpoint", candidate)}


def summarize_wide_wall(wall, candidate):
    cases = wall["cases"]
    fitted = mean(case["runs"][candidate]["val_ppl"] for case in cases)
    methods = {}
    for method in cases[0]["runs"]:
        runs = [case["runs"][method] for case in cases]
        ppl = mean(run["val_ppl"] for run in runs)
        methods[method] = {
            "status": "measured", "seed_count": len(runs),
            "mean_validation_nll": mean(run["val_loss"] for run in runs),
            "mean_validation_ppl": ppl, "fitted_minus_method_ppl": difference(fitted, ppl),
            "by_seed": [{"seed": case["seed"], **{key: run[key] for key in (
                "wall_budget_seconds", "selected_step", "selected_train_seconds", "sampling_lag_seconds",
                "selected_train_tokens", "train_steps", "completion_overshoot_seconds", "val_loss", "val_ppl",
            )}} for case, run in zip(cases, runs, strict=True)],
        }
    return {
        "status": "measured", "seeds": [case["seed"] for case in cases],
        "protocol": wall["protocol"], "model": wall["model"], "wall_budget_seconds": wall["wall_budget_seconds"],
        "safety_max_steps": wall["safety_max_steps"], "checkpoint_selection": wall["checkpoint_selection"],
        "distinct_fixed_step_protocol": "the original cross-size trial uses 100 fixed steps in the formal matrix",
        "methods": methods,
    }


def summarize_pretrain(pre):
    from research_rl.optim_lab import pt_experiment as pt

    fit_seconds = pre["fit"]["wall_seconds"]
    table, equal_time = {}, {}
    for group, data in pre["formal"].items():
        cases = data["cases"]
        candidate = data["summary"][pt.FITTED]["mean_val_ppl"]
        method_rows = {}
        for method, stats in data["summary"].items():
            runs = [case["runs"][method] for case in cases]
            method_rows[method] = {
                **stats, "mean_validation_nll": mean(run["val_loss"] for run in runs),
                "mean_train_step_milliseconds": mean(run["train_seconds"] * 1000 / run["train_steps"] for run in runs),
                "mean_train_and_eval_seconds": mean(run["train_seconds"] + run["evaluation_seconds"] for run in runs),
                "first_run_train_eval_and_extra_fit_seconds": mean(
                    run["train_seconds"] + run["evaluation_seconds"] for run in runs
                ) + (fit_seconds if method == pt.FITTED else 0),
                "fitted_minus_method_ppl": difference(candidate, stats["mean_val_ppl"]),
            }
        table[group] = method_rows
        equal_time[group] = summarize_equal_train_seconds(cases, pt.FITTED)
    return {"status": "measured", "fixed_step_comparisons": table,
            "equal_train_seconds_comparisons": equal_time,
            "independent_wide_matched_wall": summarize_wide_wall(pre["wide_matched_wall"], pt.FITTED),
            "fitted_beats_skeleton_in_both_fixed_step_groups": all(
                methods[pt.SKELETON]["fitted_minus_method_ppl"] is not None and
                methods[pt.SKELETON]["fitted_minus_method_ppl"] < 0 for methods in table.values()
            ),
            "one_time_fit_wall_seconds": fit_seconds,
            "fit_train_and_eval_seconds": sum(trial["train_seconds"] + trial["evaluation_seconds"]
                                             for trial in pre["fit"]["trials"]),
            "fit_time_source": "outer fit wall, with synchronized train and validation subtotal over every candidate"}


def benchmark(seeds, requested, *, quick):
    started = perf_counter()
    before = require_history("before run")
    sources = fingerprint_sources()
    device, hardware = runtime(requested)
    tracks, walls = {}, {}
    for label, module, entry in TRACKS:
        print(f"{label}: starting on {device}", file=sys.stderr, flush=True)
        tracks[label], walls[label] = run_track(module, entry, seeds, device, quick=quick)
        print(f"{label}: {walls[label]:.3f} s", file=sys.stderr, flush=True)
    from research_rl.optim_lab.memory_audit import run_memory_audit_regression

    fine, pre = (tracks[label] for label, _, _ in TRACKS)
    formal_protocol = validate_formal_protocol(fine, pre, seeds, quick=quick)
    memory_regression = run_memory_audit_regression(device)
    forward_regression = observed_forward_regression(device)
    if not (gate_passes(memory_regression["gates"]) and forward_regression["passed"]):
        raise GateFailure("live positive and negative protocol regression failed")
    qwen = pretrain_qwen_ledger(pre, device)
    pre["real_model_memory"] = qwen
    _, qwen_checkpoint = qwen_text_header()
    conclusions = {
        "finetune": summarize_finetune(fine),
        "pretrain": summarize_pretrain(pre),
    }
    unverified = [
        {"item": "independent_formal_replay", "status": "not_verified"},
        {"item": "full_Qwen_language_model_training", "status": "not_run",
         "scope_measured": "one real layer-0 FFN update; no downloaded weights"},
        {"item": "natural_language_or_production_quality", "status": "not_run", "datasets": "synthetic LM"},
        {"item": "externally_sealed_holdout", "status": "not_run", "current_holdout": "procedurally isolated"},
    ]
    if device == "cpu":
        unverified.append({"item": "formal_MPS_matrix", "status": "not_run"})
    if qwen["status"] != "completed":
        unverified.append({"item": "pretrain_Qwen_FFN_optimizer_storage", "status": qwen["status"]})
    else:
        unverified.append({"item": "pretrain_Muon_Qwen_FFN_actual_update", "status": "not_run",
                           "reported_measurement": "shape-derived persistent state; small-model Muon used real updates"})
    after = require_history("after run")
    if fingerprint_sources() != sources:
        raise GateFailure("benchmark sources changed during the run")
    return {
        "schema_version": 1,
        "meta": {
            **hardware,
            "status": "smoke" if quick else "formal",
            "independent_verification_status": "not_applicable_to_smoke" if quick else "awaiting_independent_replay",
            "canonical_seed_set": seeds == DEFAULT_SEEDS,
            "seeds": list(seeds),
            "requested_device": requested,
            "device": device,
            "auto_device_policy": "CPU for reproducible single-thread small-model timing",
            "track_wall_seconds": walls,
            "benchmark_wall_seconds": perf_counter() - started,
            "wall_time_source": "perf_counter; tracks executed sequentially in one process",
            "train_step_clock": "summed on-device synchronized train step time; validation and batch-hash audits timed separately",
            "models_and_budgets": formal_protocol,
            "measurement_units": {"latency": "milliseconds per train step or seconds as named",
                                  "loss": "mean next-token negative log-likelihood in nats",
                                  "ppl": "exp(NLL)", "memory": "bytes of unique persistent optimizer tensor storage"},
            "qwen_checkpoint": qwen_checkpoint,
            "source_sha256": sources,
            "reproduction_command": [sys.executable, "-B", "examples/learned_lowmem_optim_benchmark.py",
                                     "--seeds", ",".join(map(str, seeds)), "--device", device, "--out", "-",
                                     *(["--quick"] if quick else [])],
        },
        "gates": {"history_before": before, "history_after": after, "formal_protocol": formal_protocol,
                  "live_forward_regression": forward_regression,
                  "live_memory_regression": {"passed": True, "checks": memory_regression["gates"],
                                             "clean": memory_row(memory_regression["clean"]),
                                             "hidden": memory_row(memory_regression["hidden"])},
                  "pretrain_Qwen_FFN": qwen.get("gates", {"status": qwen["status"]}), **{
            label: {"pass": True, "checks": result["gates"]} for label, result in tracks.items()
        }},
        **tracks,
        "conclusions": conclusions,
        "memory_summary": measured_memory_summary(fine, pre, qwen),
        "unverified_items": unverified,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=parse_seeds, default=DEFAULT_SEEDS)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--out", help="JSON file or '-' for stdout")
    parser.add_argument("--quick", action="store_true", help="run genuine reduced-budget smoke trials")
    args = parser.parse_args(argv)
    canonical = not args.quick and args.seeds == DEFAULT_SEEDS
    out = args.out if args.out is not None else (str(OFFICIAL_OUTPUT) if canonical else "-")
    destination = None if out == "-" else Path(out).expanduser().resolve()
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        require_history("before output selection")
        validate_output(destination, canonical=canonical)
        document = benchmark(args.seeds, args.device, quick=args.quick)
        payload = strict_json(document)
        if destination is None:
            sys.stdout.write(payload)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(payload, encoding="utf-8")
    except (GateFailure, ValueError, RuntimeError, OSError) as error:
        print(f"benchmark rejected: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
