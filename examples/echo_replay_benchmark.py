"""Run the Echo Replay CPU benchmark and publish a protected, strict JSON report."""

from __future__ import annotations

from time import perf_counter

CLI_STARTED = perf_counter()

import argparse
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
ENTRY = "examples/echo_replay_benchmark.py"
FORMAL_OUTPUT = Path("runs/echo_replay/results.json")
LOTTERY_OUTPUT = Path("runs/lottery_ternary/results.json")
LOTTERY_DIRS = (LOTTERY_OUTPUT.parent, Path("research_rl/lottery_ternary"))
FORMAL_SEEDS = (0, 1, 2)
FORMAL_LIMIT_SECONDS = 60
THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)
HISTORICAL_SHA256 = {
    "runs/se_minimal/se_benchmark_results.json": "e3c1d5f2cd6f78f05ab795873a1f2fd650f74c786f78815d4728297df547aa55",
    "runs/core_algo_suite/results.json": "5cea2298b265f3dba88c094b4909415449ea8daacf39c32c2a7ad62c6328e247",
    "runs/synthesis_v2/results.json": "4f65f9eafe7b2d47b23d3ac59b97804293a02eb64c7dfaaded8d8ad4f99b1bd1",
    "runs/v2_followup/results.json": "a5d644a926796573f41928e3e7ee4ad61211ee92c5390445520bc895d46814bc",
    "runs/v3_bio_transfer/results.json": "839d7217c39c58208704d52c820f4de2c9ca0a8809550d5504fe00e5174877ed",
    "runs/fast_matmul/results.json": "2d00ca3112495995a27c298f7cfce556a0414f83cfd9d9639d4723ce97dd7297",
    "runs/efficient_train/results.json": "bd8f4fac99861f74d3d46e4c6244652a039d5b62954961550d74b71c4e0930fd",
    "runs/learned_lowmem_optim/results.json": "18e28d183e85c979a1c1e9d3add48dfbd8dffdd1d23e73948fbbe15f82e3f5a3",
    "runs/stabilizer_ufr/results.json": "668a13d7e025fcd5140b9844fd9762f60c5988d766d73183f5e1c514f7340780",
    "runs/forward_only/results.json": "d134f01b68c2ab14d66af9858dab2cdaa54b74454b66cc3d5f6880503b6fdf07",
}
RUNNERS = {
    "hel": ("hel_experiment", "run_hel"),
    "replay": ("replay_ssm", "run_replay"),
    "precision": ("precision_separation", "run_precision"),
}


class ProtocolError(RuntimeError):
    """The benchmark cannot publish evidence for this invocation."""


def parse_seeds(value):
    try:
        seeds = tuple(int(part) for part in value.split(","))
        _check_profile(seeds, "cpu")
    except (ValueError, ProtocolError) as error:
        raise argparse.ArgumentTypeError("seeds must be distinct nonnegative integers") from error
    return seeds


def _check_profile(seeds, device):
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(seeds) != len(set(seeds)):
        raise ProtocolError("seeds must be distinct nonnegative integers")
    if device != "cpu":
        raise ProtocolError("the benchmark supports CPU only")


def _identity(info):
    return info.st_dev, info.st_ino


def _file_identity(path):
    try:
        return _identity(path.stat())
    except (FileNotFoundError, NotADirectoryError):
        return None


def _path_key(path):
    absolute = os.path.abspath(path)
    return Path(absolute.casefold() if sys.platform == "darwin" else absolute)


def _is_alias(path, resolved, inode, protected):
    if _path_key(path) == _path_key(protected) or _path_key(resolved) == _path_key(protected.resolve()):
        return True
    return inode is not None and inode == _file_identity(protected)


def validate_output(destination, *, formal):
    """Validate both names and live inode aliases, including absent protected paths."""
    path = Path(destination).absolute()
    resolved = path.resolve()
    inode = _file_identity(path)
    for relative in (*HISTORICAL_SHA256, LOTTERY_OUTPUT):
        if _is_alias(path, resolved, inode, ROOT / relative):
            raise ProtocolError(f"output would overwrite a protected result: {relative}")
    absolute = _path_key(path)
    for relative in LOTTERY_DIRS:
        directory = ROOT / relative
        if absolute.is_relative_to(_path_key(directory)) or _path_key(resolved).is_relative_to(_path_key(directory.resolve())):
            raise ProtocolError(f"output is inside a protected lottery directory: {relative}")
    if not formal and _is_alias(path, resolved, inode, ROOT / FORMAL_OUTPUT):
        raise ProtocolError("the official result requires the formal CPU profile and seeds 0,1,2")
    return resolved


def _fingerprint(path):
    with path.open("rb") as file:
        info = os.fstat(file.fileno())
        return {"sha256": hashlib.file_digest(file, "sha256").hexdigest(), "bytes": info.st_size}


def history_snapshot(stage):
    proofs = {}
    lottery = ROOT / LOTTERY_OUTPUT
    for relative, expected in HISTORICAL_SHA256.items():
        path = ROOT / relative
        if _is_alias(path, path.resolve(), _file_identity(path), lottery):
            raise ProtocolError(f"historical result aliases the active lottery result: {relative}")
        try:
            with path.open("rb") as file:
                if _identity(os.fstat(file.fileno())) == _file_identity(lottery):
                    raise ProtocolError(f"historical result aliases the active lottery result: {relative}")
                actual = hashlib.file_digest(file, "sha256").hexdigest()
        except FileNotFoundError as error:
            raise ProtocolError(f"historical result is missing {stage}: {relative}") from error
        if actual != expected:
            raise ProtocolError(f"historical result SHA-256 changed {stage}: {relative} ({actual})")
        proofs[relative] = actual
    return proofs


def _source_snapshot():
    paths = [
        ROOT / ENTRY,
        ROOT / "tests/research_rl/test_echo_replay.py",
        ROOT / "research_rl/__init__.py",
        ROOT / "research_rl/forward_only/__init__.py",
        ROOT / "research_rl/forward_only/guards.py",
        *sorted((ROOT / "research_rl/echo_replay").glob("*.py")),
    ]
    return {str(path.relative_to(ROOT)): _fingerprint(path) for path in paths}


def _prepare_cpu():
    for variable in THREAD_ENV:
        os.environ[variable] = "1"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    cpu = platform.processor()
    if sys.platform == "darwin":
        model = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                               capture_output=True, text=True, check=False)
        cpu = model.stdout.strip() or cpu
    return {
        "device": "cpu", "processor": cpu, "platform": platform.platform(),
        "python": platform.python_version(), "python_executable": sys.executable,
        "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "thread_env": {name: os.environ[name] for name in THREAD_ENV},
    }


def _normalized_gates(track, result):
    gates = result.get("gates")
    if not isinstance(gates, dict) or not gates:
        raise ProtocolError(f"{track} returned no gates")
    normalized = {}
    for name, value in gates.items():
        row = value.copy() if isinstance(value, dict) else {"pass": value}
        passed = row.get("pass", row.get("passed"))
        if type(passed) is not bool or ("pass" in row and "passed" in row and row["passed"] != passed):
            raise ProtocolError(f"{track}.{name} did not return a Boolean pass status")
        row.pop("passed", None)
        normalized[f"{track}.{name}"] = {**row, "pass": passed}
    return normalized


def _command(seeds, device, quick, output=None):
    args = [sys.executable, "-B", ENTRY, "--seeds", ",".join(map(str, seeds)), "--device", device]
    if quick:
        args.append("--quick")
    if output is not None:
        args.extend(("--out", str(output)))
    return shlex.join(args)


def _conclusions(methods):
    hel = methods["hel"]
    replay = methods["replay"]
    precision = methods["precision"]
    hel_cells = [cell["recurrent_global"] for row in hel["methods"]["gradient_grid"]
                 if row["dtype"] == "float64" for cell in row["comparisons"]
                 if cell["estimator"] == "central" and cell["epsilon"] == 1e-3]
    longest = max(precision["lengths"])
    return {
        "hel": {
            "float64_central_epsilon_1e-3": {
                "recurrent_gradient_cells": len(hel_cells),
                "passed": sum(cell["passed"] for cell in hel_cells),
                "minimum_cosine": min((cell["cosine"] for cell in hel_cells if cell["cosine"] is not None), default=None),
                "maximum_relative_l2": max((cell["relative_l2"] for cell in hel_cells
                                            if cell["relative_l2"] is not None), default=None),
            },
            "copy_paste_final_heldout": hel["summary"]["mean_copy_paste_final_heldout"],
            "observed_auxiliary_storage_constant_in_tested_T": hel["gates"]["logical_hel_storage_is_constant_and_reuses_input"],
        },
        "replay": {
            "numerical_and_rollback_gates": {key: replay["gates"][key] for key in (
                "all_outputs_match_eager", "all_final_states_match_eager", "rollback_matches_independent_eager_branches")},
            "throughput_cases_faster_than_eager": sum(row["replay_over_eager_throughput"] > 1 for row in replay["performance"]),
            "throughput_cases": len(replay["performance"]),
            "throughput_ratio_range": [replay["summary"][key] for key in (
                "minimum_replay_over_eager_throughput", "maximum_replay_over_eager_throughput")],
        },
        "precision": {
            "longest_T": longest,
            "paired_output_rmse_mean_gain_positive_is_better": [
                {"scenario": row["scenario"], "protocol": row["protocol"], **{
                    pair: detail["metrics"]["output_rmse"]["mean_gain_positive_is_better"]
                    for pair, detail in row["paired_comparisons"].items()
                }} for row in precision["summary"] if row["T"] == longest
            ],
        },
    }


def _numeric_diagnostics(value, path):
    if isinstance(value, dict):
        for key, child in value.items():
            field = f"{path}.{key}"
            if child is not None:
                yield from _numeric_diagnostics(child, field)
            elif key == "cosine":
                norm_a, norm_b = value.get("hel_l2"), value.get("bptt_l2")
                reason = "zero gradient norm" if 0.0 in (norm_a, norm_b) else "non-finite norm or norm product"
                yield {"field": field, "reason": reason}
            elif key in {"max_absolute_error", "max_relative_error"}:
                reason = "comparison shapes differ" if value.get("shape_matches") is False else (
                    "non-finite comparison operands" if any(value.get(status, 0) for status in (
                        "actual_nan", "reference_nan", "actual_inf", "reference_inf")) else
                    "non-finite difference or no finite comparison available")
                yield {"field": field, "reason": reason}
            elif key in {"relative_l2", "hel_l2", "bptt_l2", "x_max_abs", "v_max_abs",
                         "x_relative_l2", "v_relative_l2", "loss_abs_difference"}:
                yield {"field": field, "reason": "non-finite diagnostic"}
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _numeric_diagnostics(child, f"{path}[{index}]")


def run_benchmark(seeds=FORMAL_SEEDS, device="cpu", *, quick=False):
    """Run all three tracks sequentially and return JSON-compatible evidence."""
    started = perf_counter()
    seeds = tuple(seeds)
    _check_profile(seeds, device)
    source_before = _source_snapshot()
    hardware = _prepare_cpu()
    methods, gates, track_seconds = {}, {}, {}
    for track, (module_name, entry) in RUNNERS.items():
        track_started = perf_counter()
        module = import_module(f"research_rl.echo_replay.{module_name}")
        result = getattr(module, entry)(seeds, device, quick=quick)
        track_seconds[track] = perf_counter() - track_started
        gates.update(_normalized_gates(track, result))
        methods[track] = result
    source_after = _source_snapshot()
    if source_before != source_after:
        raise ProtocolError("benchmark sources changed during execution")
    proof = {
        path: {"before_sha256": row["sha256"], "after_sha256": source_after[path]["sha256"],
               "bytes": row["bytes"], "pass": True}
        for path, row in source_before.items()
    }
    gates["source_fingerprints"] = {"pass": True, "files": len(proof)}
    gates["single_thread_cpu"] = {
        "pass": hardware["torch_threads"] == hardware["torch_interop_threads"] == 1,
        "torch_threads": hardware["torch_threads"], "torch_interop_threads": hardware["torch_interop_threads"],
        "thread_env": hardware["thread_env"],
    }
    report = {
        "meta": {
            "schema_version": 1, "profile": "quick" if quick else "formal", "seeds": list(seeds),
            "hardware": hardware, "source_sha256": {path: row["sha256"] for path, row in source_before.items()},
            "source_proof": proof, "working_directory": str(ROOT),
            "reproduction_command": _command(seeds, device, quick),
        },
        "gates": gates,
        "all_passed": all(row["pass"] for row in gates.values()),
        "methods": methods,
        "summary": {name: result.get("summary", {}) for name, result in methods.items()},
        "wall_clock": {
            "run_benchmark_seconds": perf_counter() - started,
            "track_seconds": track_seconds,
            "scope": "Sequential synchronous CPU tracks. Track totals include import, setup, audits and evaluation; "
                     "per-method timing scopes are recorded in each track.",
        },
        "conclusions": _conclusions(methods),
        "undefined_numeric_diagnostics": list(_numeric_diagnostics(methods, "methods")),
        "unverified_items": {
            "hel": ["Full-scale language-model training, native allocator peak memory and accelerator timing."],
            "replay": ["Fused accelerator kernels, physical memory traffic and deployment in an existing model."],
            "precision": ["Native FP4/FP8 acceleration, physical memory traffic and real-model quality."],
        },
    }
    _render(report)
    return report


def _render(report):
    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _history_gate(before, after):
    return {
        "pass": before == after == HISTORICAL_SHA256,
        "files": {
            path: {"expected_sha256": expected, "before_sha256": before[path], "after_sha256": after[path],
                   "pass": before[path] == after[path] == expected}
            for path, expected in HISTORICAL_SHA256.items()
        },
    }


def _refresh_acceptance(report, before, *, formal, started):
    report["gates"]["historical_results"] = _history_gate(before, history_snapshot("after computation"))
    elapsed = perf_counter() - started
    report["wall_clock"]["cli_to_precommit_seconds"] = elapsed
    report["wall_clock"]["cli_to_precommit_scope"] = (
        "Entry, argument and path checks, historical SHA-256, module imports, trials, evaluation and precommit checks. "
        "External time includes interpreter startup, final serialization, fsync, atomic rename and process exit."
    )
    if formal:
        report["gates"]["formal_time_limit"] = {"pass": elapsed <= FORMAL_LIMIT_SECONDS,
                                               "limit_seconds": FORMAL_LIMIT_SECONDS, "observed_seconds": elapsed}
    failed = [name for name, value in report["gates"].items() if not value["pass"]]
    report["all_passed"] = not failed
    if failed:
        raise ProtocolError("benchmark gates failed: " + ", ".join(failed))


def _publish(destination, resolved, report, before, *, formal, started):
    """Keep the staging file and atomic rename on the preflight directory inode."""
    if validate_output(destination, formal=formal) != resolved:
        raise ProtocolError("output path changed since preflight")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(resolved.parent, os.O_RDONLY | os.O_DIRECTORY)
    temporary = f".{resolved.name}.{uuid4().hex}.tmp"
    created = False
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        created = True
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            _refresh_acceptance(report, before, formal=formal, started=started)
            stream.write(_render(report))
            stream.flush()
            os.fsync(stream.fileno())
        if validate_output(destination, formal=formal) != resolved:
            raise ProtocolError("output path changed since preflight")
        if _identity(os.fstat(directory)) != _identity(resolved.parent.stat()):
            raise ProtocolError("output directory changed during staging")
        if formal and perf_counter() - started > FORMAL_LIMIT_SECONDS:
            raise ProtocolError("formal time limit exceeded before atomic commit")
        os.replace(temporary, resolved.name, src_dir_fd=directory, dst_dir_fd=directory)
        created = False
    finally:
        try:
            if created:
                os.unlink(temporary, dir_fd=directory)
        finally:
            os.close(directory)


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--seeds", type=parse_seeds, default=FORMAL_SEEDS)
    args.add_argument("--device", choices=("cpu",), default="cpu")
    args.add_argument("--quick", action="store_true", help="run the smoke profile; default output is stdout")
    args.add_argument("--out", type=Path, help=f"JSON destination; formal default: {FORMAL_OUTPUT}")
    options = args.parse_args(argv)
    formal = not options.quick and options.seeds == FORMAL_SEEDS
    destination = options.out
    if destination is None and not options.quick:
        destination = ROOT / FORMAL_OUTPUT
    try:
        resolved = None if destination is None else validate_output(destination, formal=formal)
        before = history_snapshot("before computation")
        report = run_benchmark(options.seeds, options.device, quick=options.quick)
        report["meta"]["reproduction_command"] = _command(
            options.seeds, options.device, options.quick, options.out or (FORMAL_OUTPUT if destination else None))
        if destination is None:
            _refresh_acceptance(report, before, formal=formal, started=CLI_STARTED)
            sys.stdout.write(_render(report))
        else:
            _publish(destination, resolved, report, before, formal=formal, started=CLI_STARTED)
            print(f"{len(report['gates'])} gates passed in {perf_counter() - CLI_STARTED:.3f}s; {destination}")
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        args.exit(1, f"echo replay benchmark: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
