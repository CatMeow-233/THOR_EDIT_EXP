"""Run the lottery-ticket and byte-matched ternary benchmarks on one CPU thread."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
from html import escape
from importlib import import_module
from inspect import signature
import json
import math
import os
from pathlib import Path
import platform
import secrets
import shlex
import stat
from statistics import median
import subprocess
import sys
from time import perf_counter, process_time
import traceback


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_OUTPUT = ROOT / "runs/lottery_ternary/results.json"
OFFICIAL_SEEDS = (0, 1, 2)
SYSTEM_PYTHON = "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"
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
    "ticket": ("ticket_experiment", "run_ticket"),
    "byte_matched": ("byte_matched_experiment", "run_byte_matched"),
    "throughput": ("throughput", "run_throughput"),
    "qwen_probe": ("qwen_probe", "run_qwen_probe"),
}


class ProtocolError(RuntimeError):
    """An output path, report, or experiment violated the benchmark contract."""


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def history_snapshot():
    return {name: _sha256(ROOT / name) for name in HISTORICAL_SHA256}


def source_snapshot():
    sources = [Path(__file__).resolve(), ROOT / "tests/research_rl/test_lottery_vs_ternary.py",
               ROOT / "research_rl/__init__.py", ROOT / "research_rl/optim_lab/__init__.py",
               ROOT / "research_rl/optim_lab/lm_tasks.py"]
    sources.extend(sorted((ROOT / "research_rl/lottery_ternary").glob("*.py")))
    return {path.relative_to(ROOT).as_posix(): _sha256(path) for path in sources}


def _absolute_request(requested):
    path = Path(requested)
    if path.name in ("", ".."):
        raise ProtocolError("输出路径必须指向普通文件")
    return path if path.is_absolute() else Path.cwd() / path


@contextmanager
def _output_parent(path, *, create=False):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        components = path.parts[1:-1]
        for index, part in enumerate(components):
            try:
                next_fd = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    if ".." in components[index + 1:]:
                        raise ProtocolError("输出路径经由尚不存在的目录返回上级") from None
                    yield None
                    return
                try:
                    os.mkdir(part, dir_fd=fd)
                except FileExistsError:
                    pass
                next_fd = os.open(part, flags, dir_fd=fd)
            except OSError as error:
                raise ProtocolError(f"输出父级必须是真实目录，禁止符号链接：{part}") from error
            os.close(fd)
            fd = next_fd
        yield fd
    finally:
        os.close(fd)


def _check_output_entry(fd, path):
    if path in (ROOT / name for name in HISTORICAL_SHA256):
        raise ProtocolError(f"输出指向受保护的历史结果：{path}")
    if fd is None:
        return
    try:
        entry = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ProtocolError(f"输出必须是无链接的普通文件，禁止符号链接或硬链接：{path}")
    identity = (entry.st_dev, entry.st_ino)
    for name in HISTORICAL_SHA256:
        historical = (ROOT / name).stat()
        if identity == (historical.st_dev, historical.st_ino):
            raise ProtocolError(f"输出指向受保护的历史结果：{name}")


def validate_output(requested):
    """Reject linked path components before normalization or computation."""
    raw = _absolute_request(requested)
    canonical = Path(os.path.normpath(raw))
    with _output_parent(raw) as fd:
        _check_output_entry(fd, canonical)
    return canonical


def _invalid_json(value):
    raise ValueError(f"非法 JSON 数值 {value}")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        _invalid_json(value)
    return result


def load_report(stream):
    """Read strict JSON and reject float overflows as well as NaN/Infinity tokens."""
    return json.load(stream, parse_constant=_invalid_json, parse_float=_finite_float)


def write_report(requested, destination, report):
    """Serialize strictly and replace using a pinned, no-follow directory handle."""
    if validate_output(requested) != destination:
        raise ProtocolError("输出路径在计算期间改变")
    raw = _absolute_request(requested)
    with _output_parent(raw, create=True) as parent:
        _check_output_entry(parent, destination)
        temporary = f".lottery-report-{secrets.token_hex(12)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(temporary, flags, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            with _output_parent(raw) as current:
                if current is None or not os.path.samestat(os.fstat(parent), os.fstat(current)):
                    raise ProtocolError("输出父目录在保存期间改变")
                _check_output_entry(parent, destination)
                os.replace(temporary, destination.name, src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            try:
                os.unlink(temporary, dir_fd=parent)
            except FileNotFoundError:
                pass


def _parse_seeds(text):
    try:
        seeds = tuple(map(int, text.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("种子须为逗号分隔的整数") from error
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise argparse.ArgumentTypeError("种子须互异且位于 [0, 2³²) 内")
    return seeds


def _cpu_model():
    if platform.system() == "Darwin":
        result = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True, check=False)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return platform.processor() or platform.machine()


def _thread_snapshot(torch):
    return {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads(),
            "environment": {key: os.environ.get(key) for key in THREAD_ENV}}


def _one_thread(snapshot):
    return (snapshot["intraop"] == snapshot["interop"] == 1
            and all(value == "1" for value in snapshot["environment"].values()))


def _run_track(module_name, runner_name, args):
    module = import_module(f"research_rl.lottery_ternary.{module_name}")
    runner = getattr(module, runner_name)
    parameters = signature(runner).parameters
    options = {"seeds": args.seeds, "device": args.device, "quick": args.quick}
    kwargs = {key: value for key, value in options.items() if key in parameters}
    if "seed" in parameters and "seeds" not in parameters:
        per_seed = []
        for seed in args.seeds:
            row = runner(seed=seed, **kwargs)
            if not isinstance(row, dict) or row.get("seed") != seed:
                raise ProtocolError(f"{runner_name} 没有回报实际种子 {seed}")
            per_seed.append(row)
        statuses = {_status(row) for row in per_seed}
        result = {"seeds": list(args.seeds), "per_seed": per_seed}
        if statuses == {"skipped"}:
            result.update(status="skipped", reason="；".join(dict.fromkeys(row["reason"] for row in per_seed)))
        else:
            result["status"] = "ok" if statuses == {"ok"} else "failed"
    else:
        result = runner(**kwargs)
    if not isinstance(result, dict) or not result:
        raise ProtocolError(f"{runner_name} 没有返回非空报告对象")
    json.dumps(result, allow_nan=False)
    return result


def _gate(passed, **details):
    return {"pass": passed, **details}


def _status(track):
    return {"PASS": "ok", "NOT_TESTED": "skipped", "FAIL": "failed"}.get(track.get("status"),
                                                                       track.get("status", "ok"))


def _module_gates(name, track):
    if "per_seed" in track:
        return {key: gate for row in track["per_seed"]
                for key, gate in _module_gates(f"{name}.seed_{row['seed']}", row).items()}
    reported = track.get("gates", {})
    if name.startswith("qwen_probe.") and _status(track) == "ok":
        reported = track.get("audit", {})
    if not isinstance(reported, dict):
        return {f"{name}.gate_schema": _gate(False)}
    gates = {}
    for key, result in reported.items():
        if key == "all_passed" and result is True:
            continue
        if type(result) is bool:
            result = _gate(result)
        if not isinstance(result, dict) or (type(result.get("pass")) is not bool
                                            and not (result.get("pass") is None
                                                     and result.get("applicable") is False)):
            result = _gate(False, invalid=result)
        gates[f"{name}.{key}"] = result
    return gates


def _run(args, destination, history_before, started):
    sources_before = source_snapshot()
    for variable in THREAD_ENV:
        os.environ[variable] = "1"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import numpy
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    threads = {"before": _thread_snapshot(torch)}
    tracks, timings, gates = {}, {}, {}
    for name, (module, runner) in RUNNERS.items():
        wall, cpu = perf_counter(), process_time()
        try:
            track = _run_track(module, runner, args)
        except Exception as error:
            traceback.print_exc()
            track = {"status": "error", "error_type": type(error).__name__, "reason": str(error)}
        timings[name] = {"wall_seconds": perf_counter() - wall, "process_cpu_seconds": process_time() - cpu}
        tracks[name] = track
        threads[name] = _thread_snapshot(torch)
        gates.update(_module_gates(name, track))
        print(f"{name} {timings[name]['wall_seconds']:.3f} 秒 {track.get('status', 'ok')}", file=sys.stderr)

    tables, figures, conclusions, unverified, experiment_gates = summarize(tracks, args.seeds, args.quick)
    gates.update(experiment_gates)
    history_after = history_snapshot()
    sources_after = source_snapshot()
    cpu_model = _cpu_model()
    runner_threads = {
        "ticket": tracks["ticket"].get("protocol", {}).get("cpu_threads"),
        "byte_matched": tracks["byte_matched"].get("torch_cpu_threads"),
        **{f"throughput_{row['seed']}": row.get("environment", {}).get("torch_intraop_threads")
           for row in tracks["throughput"].get("per_seed", ())},
        **{f"qwen_probe_{row['seed']}": row.get("environment", {}).get("torch_intraop_threads")
           for row in tracks["qwen_probe"].get("per_seed", ()) if _status(row) == "ok"},
    }
    elapsed = perf_counter() - started
    formal = not args.quick and args.seeds == OFFICIAL_SEEDS
    gates.update({
        "historical_sha256": _gate(history_before == history_after == HISTORICAL_SHA256,
                                   before=history_before, after=history_after, expected=HISTORICAL_SHA256),
        "source_sha256": _gate(sources_before == sources_after, after=sources_after),
        "cpu_single_thread": _gate(args.device == "cpu" and all(map(_one_thread, threads.values()))
                                   and all(value == 1 for value in runner_threads.values()),
                                   observations=threads, runner_intraop_threads=runner_threads),
        "formal_budget_seconds": _gate(elapsed <= 90 if formal else None, applicable=formal,
                                       measured_through_checks=elapsed, limit=90),
        "formal_environment": _gate(
            sys.executable == SYSTEM_PYTHON and sys.dont_write_bytecode and cpu_model == "Apple M5 Pro"
            if formal else None, applicable=formal),
    })
    gates["all_passed"] = all(entry["pass"] is not False for entry in gates.values())
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--seeds", ",".join(map(str, args.seeds)),
               "--device", args.device]
    if args.quick:
        command.append("--quick")
    if destination is not None:
        command.extend(("--out", str(destination)))
    report = {
        "meta": {"schema_version": 1, "profile": "quick" if args.quick else "formal", "official": formal,
                 "seeds": list(args.seeds), "device": args.device, "cpu_model": cpu_model,
                 "platform": platform.platform(), "python_executable": sys.executable,
                 "python_version": platform.python_version(), "python_no_bytecode": sys.dont_write_bytecode,
                 "torch_version": str(torch.__version__), "numpy_version": str(numpy.__version__),
                 "command": command, "source_sha256": sources_before, "track_timing": timings,
                 "wall_seconds_through_checks": elapsed},
        "reproduction_command": shlex.join(command), "gates": gates,
        "tracks": tracks, "tables": tables, "figures": figures,
        "conclusions": conclusions, "unverified_items": unverified,
    }
    report["meta"]["deterministic_evidence_sha256"] = deterministic_evidence_sha256(report)
    return report


def deterministic_evidence_sha256(report):
    """Fingerprint substantive evidence for replay, with timing samples kept separately."""
    tracks = report["tracks"]
    ticket = [
        ({key: case[key] for key in ("task", "layout", "seed", "parameter_accounting")},
         {name: {key: trial[key] for key in ("initial_mask_hash", "final_mask_hash", "held_out", "train_losses",
                                             "step_audit", "train_order_hash")}
          for name, trial in case["trials"].items()})
        for case in tracks["ticket"].get("cases", ())
    ]
    storage = [
        (case["architecture"], case["seed"], regime, name, phase, stage["metrics"],
         {codec: (data["sha256"], data["total_bytes"]) for codec, data in stage["storage"].items()})
        for case in tracks["byte_matched"].get("cases", ()) for regime in ("strict", "native")
        for name, trial in case[regime].items() for phase, stage in trial["stages"].items()
    ]
    throughput = [
        (run["seed"], [(row["width"], row["name"], row.get("math_error"), len(row["samples_ms"]))
                       for row in run.get("rows", ())])
        for run in tracks["throughput"].get("per_seed", ())
    ]
    probe = report["tables"]["qwen_probe"]
    evidence = {"ticket": ticket, "byte_matched": storage, "throughput_accuracy": throughput,
                "qwen_probe": probe, "meta_seeds": report["meta"]["seeds"]}
    data = json.dumps(evidence, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _tally(deltas):
    return {"wins": sum(value < 0 for value in deltas), "ties": sum(value == 0 for value in deltas),
            "losses": sum(value > 0 for value in deltas), "n": len(deltas)}


def _chart(title, unit, series):
    """Create an SVG bar chart and its exact underlying values for the JSON artifact."""
    if not series:
        return None
    width, row_height, start, span = 800, 27, 340, 390
    height = 80 + row_height * len(series)
    low = min(0, *(value for _, value in series))
    high = max(0, *(value for _, value in series))
    scale = span / (high - low or 1)
    zero = start - low * scale
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
             f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="#f7f8fb"/>',
             '<g font-family="system-ui,sans-serif" fill="#17263b">',
             f'<text x="20" y="31" font-size="18" font-weight="700">{escape(title)}</text>',
             f'<text x="20" y="53" font-size="13">{escape(unit)}</text>',
             f'<path d="M {zero:.2f} 59 V {height - 12}" stroke="#b4bfcb"/>']
    for index, (label, value) in enumerate(series):
        y = 66 + row_height * index
        edge = zero + value * scale
        color = "#087d7d" if value < 0 else "#3152a1"
        parts.extend((f'<text x="20" y="{y + 14}" font-size="12">{escape(str(label))}</text>',
                      f'<rect x="{min(zero, edge):.2f}" y="{y}" width="{abs(edge - zero):.2f}" '
                      f'height="17" fill="{color}"/>',
                      f'<text x="{max(zero, edge) + 4:.2f}" y="{y + 14}" font-size="12">{value:.5g}</text>'))
    parts.append("</g></svg>")
    return {"title": title, "unit": unit, "series": [{"label": label, "value": value} for label, value in series],
            "svg": "".join(parts)}


def _ticket_tables(track, seeds):
    rows, pairs, buckets = [], [], defaultdict(list)
    cases = track.get("cases", ())
    for case in cases:
        identity = {key: case[key] for key in ("task", "layout", "seed")}
        methods = case["trials"]
        for name, trial in methods.items():
            held = trial["held_out"]
            rows.append({**identity, "method": name, "iid": held["eval_iid"], "ood": held["eval_ood"],
                         "loss_delta_vs_dense": trial["held_out_iid_loss_delta_vs_dense"],
                         "optimizer_steps_with_selection": trial["standalone_optimizer_steps_including_selection"],
                         "training_seconds": trial["training_seconds"],
                         "total_eligible_weights": case["parameter_accounting"].get("eligible_weights"),
                         "active_eligible_weights": trial["step_audit"][0]["active_weights"]})
            if not name.startswith(("equivariant_", "imp")) or name.endswith(("_shuffle", "_theta0_prime")):
                continue
            for label, other in (("layerwise_shuffle", f"{name}_shuffle"), ("same_mask_reinit", f"{name}_theta0_prime"),
                                 ("dense", "dense"), ("random", "random")):
                if other not in methods:
                    continue
                for split in ("eval_iid", "eval_ood"):
                    delta = held[split]["loss"] - methods[other]["held_out"][split]["loss"]
                    pairs.append({**identity, "method": name, "control": label, "split": split, "loss_delta": delta})
                    buckets[(name, label, split)].append(delta)
    claims = [{"method": method, "control": control, "split": split, **_tally(values)}
              for (method, control, split), values in buckets.items()]
    case_keys = {(case["task"], case["layout"], case["seed"]) for case in cases}
    tasks = ("mlp_classification_h64", "mlp_classification_h128", "mlp_regression_h64", "mlp_regression_h128",
             "lm_2x64", "lm_4x128")
    expected = {(task, layout, seed) for task in tasks for layout in ("unstructured", "block_8x8") for seed in seeds}
    required = {"dense", "random", "rigl", "snip", "synflow", "magnitude_init", "imp", "imp_theta0_prime",
                "equivariant_init", "equivariant_early_probe", "equivariant_init_shuffle",
                "equivariant_early_probe_shuffle", "flat_mlp_init", "flat_mlp_early_probe"}
    return {"quality": rows, "paired_deltas": pairs, "per_task_medians": track.get("summary", [])}, claims, {
        "ticket.same_case_contract": _gate(case_keys == expected
             and len(case_keys) == len(cases) and set(track.get("seeds", ())) == set(seeds)
             and all(required <= case["trials"].keys() for case in cases)),
        "ticket.actual_width_transfer": _gate(bool(cases) and all(
            case["trials"].get(f"{method}_{stage}", {}).get("selection", {}).get("fit_group") == source
            and f"{method}_{stage}_shuffle" in case["trials"]
            for case in cases for target, method, source in (
                ("lm_4x128", "equivariant_transfer_lm_2x64_to_4x128", "lm_2x64"),
                ("mlp_classification_h128", "equivariant_transfer_h64", "mlp_h64"),
                ("mlp_regression_h128", "equivariant_transfer_h64", "mlp_h64"))
            if case["task"] == target for stage in ("init", "early_probe"))),
    }


def _byte_tables(track, seeds):
    rows, phases, deltas = [], [], defaultdict(list)
    exact, accounting, convergence = [], [], []
    expected_exact = 0
    reference = "bitnet_b158_qat"
    checkpoints = {"initial", "pretrain_late", "pretrain", "finetune"}
    cases = track.get("cases", ())
    for case in cases:
        architecture, seed = case["architecture"], case["seed"]
        baseline = case["native"][reference]
        expected_exact += len(case["strict"]) * len(baseline["stages"])
        for regime in ("native", "strict"):
            for name, trial in case[regime].items():
                identity = {"architecture": architecture, "seed": seed, "regime": regime, "method": name}
                primary = trial["format"]
                for phase, stage in trial["stages"].items():
                    for codec, storage in stage["storage"].items():
                        if regime == "strict" and codec == primary:
                            exact.append(storage["total_bytes"] == case["trit5_target_bytes"])
                        eligible, common = storage["eligible"], storage["common"]
                        accounting.append(storage["total_bytes"] == eligible["total_bytes"] + common["total_bytes"]
                                          + storage["model_header_bytes"]
                                          and eligible["original_params"] == case["eligible_weights"]
                                          and common["original_params"] == sum(case["common_params"].values())
                                          and set(storage["matrices"]) == (set(case["eligible_tensor_names"])
                                                                            | set(case["common_params"]))
                                          and sum(matrix["total_bytes"] for matrix in storage["matrices"].values())
                                          + storage["model_header_bytes"] == storage["total_bytes"])
                        phases.append({**identity, "checkpoint": phase, "format": codec, "metrics": stage["metrics"],
                                       "total_bytes": storage["total_bytes"], "trit5_target_bytes": case["trit5_target_bytes"],
                                       "byte_delta_vs_trit5": storage["total_bytes"] - case["trit5_target_bytes"],
                                       "effective_bits_per_model_param": storage["effective_bits_per_param"],
                                       "effective_bits_per_eligible_param": eligible["effective_bits_per_param"],
                                       "eligible_bytes": eligible["total_bytes"], "common_fp16_bytes": common["value_bytes"],
                                       "common_storage_bytes": common["total_bytes"],
                                       "actual_tensor_count": len(storage["matrices"]), "padding_bytes": storage["padding_bytes"]})
                pre = trial["stages"]["pretrain"]["metrics"]
                post = trial["stages"]["finetune"]["metrics"]
                convergence.append(trial["convergence"]["convergence_established"])
                comparisons = {"pretrain_old_nll": pre["old"]["nll"] - baseline["stages"]["pretrain"]["metrics"]["old"]["nll"],
                               "pretrain_new_nll": pre["new"]["nll"] - baseline["stages"]["pretrain"]["metrics"]["new"]["nll"],
                               "new_adaptation_nll_delta": trial["new_delta_nll"] - baseline["new_delta_nll"],
                               "old_forgetting_nll_delta": trial["old_delta_nll"] - baseline["old_delta_nll"]}
                rows.append({**identity, "pretrain": pre, "finetune": post,
                             "new_adaptation_nll_delta": trial["new_delta_nll"],
                             "old_forgetting_nll_delta": trial["old_delta_nll"],
                             "train_seconds": trial["pretrain"]["training_seconds"],
                             "adapt_seconds": trial["finetune"]["training_seconds"],
                             "delta_vs_ternary": comparisons})
                for metric, delta in comparisons.items():
                    deltas[(architecture, regime, name, metric)].append(delta)
    claims = [{"architecture": architecture, "regime": regime, "method": method, "metric": metric,
               "median_nll_delta_vs_ternary": median(values), **_tally(values)}
              for (architecture, regime, method, metric), values in deltas.items()]
    series = [(f"{row['architecture']} {row['method']}", row["median_nll_delta_vs_ternary"]) for row in claims
              if row["regime"] == "strict" and row["metric"] == "pretrain_old_nll"]
    methods = {"block_10pct_fp16_eq", "block_10pct_fp16_shuffle", "block_10pct_fp16_rigl",
               "block_10pct_fp16_imp", "block_20pct_fp8_eq"}
    native_all = methods | {reference, "dense_fp16_ref", "int2_group_qat", "unstructured_10pct_fp16"}
    expected = {(arch, seed) for arch in ("2x64", "4x128") for seed in seeds}
    byte_deltas = [row["byte_delta_vs_trit5"] for row in phases if row["regime"] == "strict"]
    return {"quality_and_adaptation": rows, "actual_storage_and_perplexity": phases,
            "native_mean": track.get("native", []), "strict_mean": track.get("strict", [])}, {
        "signed_pairs_lower_is_better": claims,
        "reference": reference,
        "strict_byte_delta_min_max": [min(byte_deltas), max(byte_deltas)] if byte_deltas else None,
        "convergence_established": all(convergence) if convergence else None,
        "adaptation_scope": "从固定短预算的预训练终点继续，以适应后减适应前的 NLL 衡量新域变化与旧域遗忘。",
    }, _chart("严格等实存字节的旧域预训练质量", "相对三元化的 NLL 差，负值为 NLL 较低", series), {
        "byte_matched.same_case_contract": _gate({(c["architecture"], c["seed"]) for c in cases} == expected
             and len(cases) == len(expected) and all(methods <= c["strict"].keys() and native_all <= c["native"].keys()
                and checkpoints <= c["native"][reference]["stages"].keys()
                and all(row["stages"].keys() == c["native"][reference]["stages"].keys()
                        for table in (c["strict"], c["native"]) for row in table.values()) for c in cases)),
        "byte_matched.exact_serialized_storage": _gate(
            bool(exact) and len(exact) == expected_exact and all(exact), checked_checkpoints=len(exact)),
        "byte_matched.native_and_matched_unstructured": _gate(bool(cases) and all(
            sum(row["format"] == "unstructured_fp16_bitmask" for row in c["strict"].values()) == 1
            and c["native"]["unstructured_10pct_fp16"]["stages"]["pretrain"]["storage"]
                ["unstructured_fp16_bitmask"]["total_bytes"] > c["trit5_target_bytes"] for c in cases)),
        "byte_matched.same_actual_tensor_and_common_accounting": _gate(bool(accounting) and all(accounting),
                                                                       checked_serializations=len(accounting)),
    }


def _throughput_tables(track, seeds, quick):
    rows = [{"seed": run["seed"], **row} for run in track.get("per_seed", ()) for row in run.get("rows", ())]
    comparisons = []
    for seed in seeds:
        for width in ((128,) if quick else (512, 1024)):
            samples = {row["name"]: row for row in rows if row["seed"] == seed and row["width"] == width}
            for method, control in (("block_prepacked", "dense_block_matched_fp32"), ("csr", "dense_csr_matched_fp32"),
                                    ("ternary5_predecoded", "dense_ternary_matched_fp32"),
                                    ("ternary5_unpack_per_call", "dense_ternary_matched_fp32"),
                                    ("dense_fp16", "dense_fp32")):
                if method in samples and control in samples:
                    elapsed, baseline = samples[method]["median_ms"], samples[control]["median_ms"]
                    comparisons.append({"seed": seed, "width": width, "method": method, "control": control,
                                        "median_ms": elapsed, "control_median_ms": baseline,
                                        "control_ms_over_method_ms": baseline / elapsed})
    claims = []
    for key in dict.fromkeys((row["width"], row["method"], row["control"]) for row in comparisons):
        width, method, control = key
        group = [row for row in comparisons if (row["width"], row["method"], row["control"]) == key]
        claims.append({"width": width, "method": method, "control": control,
                       "median_of_seed_medians_ms": median(row["median_ms"] for row in group),
                       "control_median_of_seed_medians_ms": median(row["control_median_ms"] for row in group),
                       **_tally([row["median_ms"] - row["control_median_ms"] for row in group])})
    widths = 1 if quick else 2
    width_to_plot = 128 if quick else 1024
    series = [(method, median(samples)) for method in (
        "dense_fp32", "dense_fp16", "block_prepacked", "block_unpack_per_call", "csr", "ternary5_predecoded",
        "ternary5_unpack_per_call") if (samples := [row["median_ms"] for row in rows
            if row["width"] == width_to_plot and row["name"] == method])]
    figures = _chart(f"CPU 同步线性层耗时 · {width_to_plot}²", "毫秒，种子内样本中位数再取中位数", series)
    return {"samples": rows, "paired_speed": comparisons}, claims, figures, {
        "throughput.complete_paired_timings": _gate(len(comparisons) == len(seeds) * widths * 5
             and all(row["median_ms"] > 0 and row["p95_ms"] >= row["median_ms"] for row in rows)),
    }


def _qwen_tables(track, seeds):
    if _status(track) == "skipped":
        return [], {"status": "未验证", "reason": track.get("reason")}, None, {}
    measurements, rows = track.get("per_seed", ()), []
    for run in measurements:
        for method, result in run.get("methods", {}).items():
            rows.append({"seed": run["seed"], "method": method, "storage": result["storage"],
                         "errors": result["errors"], "roundtrip_verified": result["roundtrip_verified"]})
    winners = {}
    for metric in ("weight", "xw_normal", "xw_outlier"):
        names = dict.fromkeys(row["method"] for row in rows if row["storage"]["matched"])
        values = {name: median(row["errors"][metric]["relative_frobenius"] for row in rows if row["method"] == name)
                  for name in names}
        if values:
            best = min(values, key=values.get)
            winners[metric] = {"best_method": best, "best_median_relative_l2": values[best],
                               "ternary_median_relative_l2": values["ternary_absmean"]}
    series = [(row["method"], row["errors"]["xw_outlier"]["relative_frobenius"]) for row in rows
              if row["seed"] == seeds[0] and row["storage"]["matched"]]
    return rows, {"status": _status(track), "lowest_equal_byte_errors": winners}, _chart(
        "Qwen 首层离群输入的重构误差", f"相对 L2，实存相同，种子 {seeds[0]}", series), {
        "qwen_probe.available_local_payload_and_strict_budget": _gate(len(measurements) == len(seeds) and all(
            run.get("timing_seconds", {}).get("total", math.inf) < 2
            and run.get("audit", {}).get("exact_storage_match") is True
            and run.get("audit", {}).get("only_one_weight_payload_read") is True for run in measurements)),
    }


def summarize(tracks, seeds, quick):
    tables, figures, conclusions, unverified, gates = {}, {}, {}, [], {}
    for name, track in tracks.items():
        status = _status(track)
        if name == "qwen_probe" and status == "skipped" and track.get("reason"):
            gates[f"{name}.execution"] = _gate(None, applicable=False, reason=track["reason"])
            unverified.append(f"本地 Qwen 单层探测缺少支持的权重缓存。{track['reason']}")
        else:
            gates[f"{name}.execution"] = _gate(status == "ok", status=status)
    tables["ticket"], conclusions["ticket"], ticket_gates = _ticket_tables(tracks["ticket"], seeds)
    tables["byte_matched"], conclusions["byte_matched"], figures["byte_matched"], byte_gates = _byte_tables(
        tracks["byte_matched"], seeds)
    tables["throughput"], conclusions["throughput"], figures["throughput"], timing_gates = _throughput_tables(
        tracks["throughput"], seeds, quick)
    tables["qwen_probe"], conclusions["qwen_probe"], figures["qwen_probe"], qwen_gates = _qwen_tables(
        tracks["qwen_probe"], seeds)
    shuffle_claims = [row for row in conclusions["ticket"] if row["control"] == "layerwise_shuffle"
                      and row["split"] == "eval_iid"]
    figures["ticket"] = _chart("搜索器通过逐层打乱对照的次数", "同任务、同种子、同逐层预算，原掩码 IID 损失更低",
                              [(row["method"], row["wins"]) for row in shuffle_claims])
    conclusions["lottery_findings"] = [
        {"method": row["method"], "beats_all_iid_layerwise_shuffles": row["wins"] == row["n"],
         "strict_wins_vs_shuffle": row["wins"], "paired_cases": row["n"]} for row in shuffle_claims
    ]
    figures = {name: figure for name, figure in figures.items() if figure is not None}
    conclusions["scope"] = [
        "彩票搜索与等字节质量只覆盖报告内的合成任务、共同初始化、有限训练步数和实际记录的共同参数方案。",
        "任意隐层置换只对应边分数。固定物理分块只在保留块结构的置换下等变。",
        "训练 STE、稀疏掩码和 FP8 模拟测质量。吞吐结论来自单独的同步 CPU 测量，并区分预解码和每次解码。",
        "活跃率以可压缩 Linear 权重为分母。整模型实存包含公共权重、矩阵头和布局元数据，并同时公布两种比特口径。",
        "Qwen 只测一个真实权重张量，使用相互独立的合成校准、正常和离群激活；探测量与合成 LM 的整模型字节分开。",
    ]
    if not quick:
        unverified.append("72 步方案是共享的试验续跑，结果同时保留最初的 32 步检查点与恒定学习率失败诊断。收敛后的迁移和独立确认仍待验证。")
    unverified.extend(("长训练、规模扩展、真实语料与端到端 Qwen 模型质量。",
                       "专用融合 BitNet、FP8 或块稀疏硬件内核、GPU、跨机器吞吐和部署峰值内存。",
                       "更多种子、置信区间与三种质量差异的统计显著性。"))
    gates.update(ticket_gates | byte_gates | timing_gates | qwen_gates)
    return tables, figures, conclusions, unverified, gates


def main(argv=None):
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="运行减小预算的全链路烟测")
    parser.add_argument("--seeds", type=_parse_seeds)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    args.seeds = args.seeds or ((0,) if args.quick else OFFICIAL_SEEDS)
    requested = args.out if args.out is not None or args.quick else OFFICIAL_OUTPUT
    try:
        destination = validate_output(requested) if requested is not None else None
        history_before = history_snapshot()
        if history_before != HISTORICAL_SHA256:
            changed = [name for name, digest in history_before.items() if digest != HISTORICAL_SHA256[name]]
            raise ProtocolError(f"历史 SHA-256 不匹配：{changed}")
        report = _run(args, destination, history_before, started)
        if not report["gates"]["historical_sha256"]["pass"]:
            raise ProtocolError("历史结果在执行期间改变")
        if destination is None:
            json.dump(report, sys.stdout, ensure_ascii=False, allow_nan=False)
            print()
        else:
            write_report(requested, destination, report)
            with destination.open(encoding="utf-8") as stream:
                load_report(stream)
        elapsed = perf_counter() - started
        count = sum(entry["pass"] is True for entry in report["gates"].values() if isinstance(entry, dict))
        skipped = sum(entry["pass"] is None for entry in report["gates"].values() if isinstance(entry, dict))
        failed = [key for key, entry in report["gates"].items() if isinstance(entry, dict) and entry["pass"] is False]
        print(f"{destination or 'stdout'}：{elapsed:.3f} 秒，{count} 道门禁通过，{skipped} 道不适用",
              file=sys.stderr)
        if failed:
            print("未通过门禁 " + ", ".join(failed), file=sys.stderr)
        return 0 if report["gates"]["all_passed"] and (not report["meta"]["official"] or elapsed <= 90) else 1
    except (OSError, ValueError, ProtocolError) as error:
        print(f"拒绝执行或写出报告：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
