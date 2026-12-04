#!/usr/bin/env python3
"""Run the offline SE-a and SE-b/c minimal benchmark from a source checkout."""

import argparse
from datetime import UTC, datetime
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from research_rl.self_edit.audit import GateError, verify_flow
from research_rl.self_edit.data import isolated_data, make_batch, manifest, split_gate
from research_rl.self_edit.recursive import METRICS as A_METRICS
from research_rl.self_edit.recursive import METHODS as A_METHODS
from research_rl.self_edit.recursive import TARGET_NORM, plan_a, score_a
from research_rl.self_edit.spectrum import real_weight_spectrum

BC_METHODS = (
    "no_edit", "random_spatial", "low_rank_blackbox", "low_rank_grad",
    "fourier_lowfreq", "fourier_random_freq", "fourier_lowfreq_permuted",
)
BC_METRICS = (
    "new_target_acc", "old_capability_acc", "loss_before", "loss_after", "loss_reduction",
    "parameter_dof", "fixed_norm_dof", "frobenius_norm", "dof", "actual_delta_norm", "proposed_delta_norm",
)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _plan_digest(plan):
    return _sha(json.dumps(plan, sort_keys=True).encode())


def _deny_other_split(split):
    try:
        make_batch(0, "gate_probe", split, 0, "cpu", 2, 1)
    except PermissionError:
        return True
    return False


def _train(plan):
    from research_rl.self_edit.spatial import plan_bc

    device = torch.device(plan["device"])
    events, a, bc, bc_metadata, gates = [], [], [], [], {}
    pid = os.getpid()
    with isolated_data("support") as ledger:
        evaluation_denied = _deny_other_split("evaluation")
        for seed in plan["seeds"]:
            a_run, a_gates = plan_a(seed, plan["rounds"], device)
            a.append(a_run)
            events.append({"seed": seed, "suite": "se_a", "pid": pid, "split": "support", "completed_at_ns": time.monotonic_ns()})
            bc_run, metadata, bc_gates = plan_bc(seed, device)
            bc.append(bc_run)
            bc_metadata.append(metadata)
            events.append({"seed": seed, "suite": "se_bc", "pid": pid, "split": "support", "completed_at_ns": time.monotonic_ns()})
            gates.update({f"se_a/{seed}/{key}": item for key, item in a_gates.items()})
            gates.update({f"se_bc/{seed}/{key}": item for key, item in bc_gates.items()})
    bundle = {
        "plan": plan, "plan_digest": _plan_digest(plan), "a": a, "bc": bc, "bc_metadata": bc_metadata,
        "training_events": events, "training_pid": pid, "support_records": ledger.records,
        "support_batch_reads": ledger.batch_reads, "support_blocked_reads": ledger.blocked_reads,
        "evaluation_denied_during_training": evaluation_denied, "gates": gates,
    }
    buf = io.BytesIO()
    torch.save(bundle, buf)
    sys.stdout.buffer.write(buf.getvalue())


def _evaluate(plan, expected_digest, replay_key=None):
    evaluate_started_ns = time.monotonic_ns()
    from research_rl.self_edit.spatial import SpatialModel, SpatialSnapshot, score_bc

    payload = sys.stdin.buffer.read()
    measured_digest = _sha(payload)
    if measured_digest != expected_digest:
        raise GateError("Verifier received a different frozen snapshot")
    with torch.serialization.safe_globals([SpatialModel, SpatialSnapshot]):
        bundle = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    plan_digest = _plan_digest(plan)
    if bundle["plan"] != plan or bundle["plan_digest"] != plan_digest:
        raise GateError("Verifier plan differs from the frozen training plan")
    pid = os.getpid()
    events, a, bc, validation_gates = [], [], [], {}
    device = torch.device(plan["device"])
    input_at_ns = time.monotonic_ns()
    with isolated_data("evaluation", replay_key) as ledger:
        support_denied = _deny_other_split("support")
        scoring_started_ns = time.monotonic_ns()
        for seed, a_snapshot, bc_snapshot in zip(plan["seeds"], bundle["a"], bundle["bc"], strict=True):
            a_gates, bc_gates = {}, {}
            a_result = score_a(seed, a_snapshot, device, verification_gates=a_gates)
            a_result["controller_training"] = a_snapshot["controller_training"]
            a.append(a_result)
            events.append({"seed": seed, "suite": "se_a", "scored_at_ns": time.monotonic_ns()})
            bc.append({"seed": seed, "methods": score_bc(seed, bc_snapshot, device, verification_gates=bc_gates)})
            events.append({"seed": seed, "suite": "se_bc", "scored_at_ns": time.monotonic_ns()})
            for suite, checks in (("se_a", a_gates), ("se_bc", bc_gates)):
                validation_gates.update({f"{suite}/{seed}/{key}": item for key, item in checks.items()})
        scoring_completed_ns = time.monotonic_ns()

    scored_input_digest = manifest(ledger.records)["sha256"]
    for event in events:
        event.update(pid=pid, split="evaluation", snapshot_digest=measured_digest,
                     plan_digest=plan_digest, input_digest=scored_input_digest)
    gates = bundle["gates"] | validation_gates
    gates["split_permissions"] = {
        "pass": bundle["evaluation_denied_during_training"] and support_denied and
        bundle["support_blocked_reads"] == ledger.blocked_reads == 1,
        "support_to_evaluation_denied": bundle["evaluation_denied_during_training"],
        "evaluation_to_support_denied": support_denied,
        "support_blocked_reads": bundle["support_blocked_reads"],
        "evaluation_blocked_reads": ledger.blocked_reads,
        "support_batch_reads": bundle["support_batch_reads"],
        "evaluation_batch_reads": ledger.batch_reads,
    }
    return {
        "a": a, "bc": bc, "bc_metadata": bundle["bc_metadata"], "gates": gates,
        "support_records": bundle["support_records"], "evaluation_records": ledger.records,
        "training_events": bundle["training_events"], "evaluation_events": events,
        "plan_digest": plan_digest,
        "flow_evidence": {
            "training_pid": bundle["training_pid"], "evaluation_pid": pid,
            "evaluation_started_ns": evaluate_started_ns, "evaluation_snapshot_digest": measured_digest,
            "evaluation_input_at_ns": input_at_ns, "scoring_started_ns": scoring_started_ns,
            "scoring_completed_ns": scoring_completed_ns, "scored_input_digest": scored_input_digest,
        },
        "evaluation_replay_key": ledger.evaluation_secret.hex(),
    }


def _audit_data(verifier, plan, digest, frozen_ns, training_exited_ns):
    gates = verifier["gates"]
    split = split_gate(verifier["support_records"], verifier["evaluation_records"])
    gates["split_disjointness"] = split
    evidence = verifier["flow_evidence"] | {
        "training_exited_ns": training_exited_ns, "frozen_ns": frozen_ns,
        "frozen_digest": digest, "evaluation_input_digest": split["evaluation"]["sha256"],
    }
    train_events, eval_events = verifier["training_events"], verifier["evaluation_events"]
    try:
        flow = verify_flow(**evidence)
        expected_pairs = [(seed, suite) for seed in plan["seeds"] for suite in ("se_a", "se_bc")]
        plan_digest = _plan_digest(plan)
        if verifier["plan_digest"] != plan_digest or len(train_events) != len(eval_events) or len(train_events) != len(expected_pairs):
            raise GateError("Scoring plan or number of per-suite records differs from the frozen plan")
        for pair, train, score in zip(expected_pairs, train_events, eval_events, strict=True):
            if not (
                (train["seed"], train["suite"]) == pair == (score["seed"], score["suite"])
                and train["split"] == "support" and train["pid"] == evidence["training_pid"]
                and train["completed_at_ns"] < training_exited_ns
                and score["split"] == "evaluation" and score["pid"] == evidence["evaluation_pid"]
                and evidence["scoring_started_ns"] < score["scored_at_ns"] < evidence["scoring_completed_ns"]
                and score["snapshot_digest"] == digest
                and score["plan_digest"] == plan_digest
                and score["input_digest"] == evidence["evaluation_input_digest"]
            ):
                raise GateError("Per-suite training and scoring records do not match the frozen inputs")
    except GateError as error:
        flow = evidence | {"pass": False, "reason": str(error)}
    flow.update(training_events=train_events, evaluation_events=eval_events,
                channel="exited support subprocess → frozen bytes → independent verifier → report",
                samples_created_after_freeze=True, optimizer_received_scores=False)
    gates["scoring_data_flow"] = flow
    return gates


def _subprocess(stage, plan, *args, input_bytes=None, environment=None):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), stage, json.dumps(plan), *map(str, args)]
    child = subprocess.run(command, input=input_bytes, stdout=subprocess.PIPE, check=False, env=environment)
    if child.returncode:
        raise RuntimeError(f"{stage} subprocess exited with status {child.returncode}")
    return child.stdout


def _stats(values):
    finite = [value for value in values if value is not None]
    if not finite:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": statistics.fmean(finite), "std": statistics.pstdev(finite), "n": len(finite)}


def _summarize_a(seed_runs, rounds):
    per_round, final = {}, {}
    for method in A_METHODS:
        rows_by_seed = [run["methods"][method] for run in seed_runs]
        summary = []
        for index in range(rounds):
            rows = [seed_rows[index] for seed_rows in rows_by_seed]
            summary.append({"round": index + 1, **{
                field: _stats([row[field] for row in rows])
                for field in (*A_METRICS, "stable", "collapse", "old_capability_drop")
            }})
        per_round[method] = summary
        all_rows = [row for seed_rows in rows_by_seed for row in seed_rows]
        final[method] = {
            **summary[-1],
            "all_round_stability": {
                "stable_rounds": sum(row["stable"] for row in all_rows),
                "collapsed_rounds": sum(row["collapse"] for row in all_rows),
                "total_rounds": len(all_rows),
                "stable_rate_by_seed": _stats([
                    statistics.fmean(row["stable"] for row in rows) for rows in rows_by_seed
                ]),
                "collapse_rate_by_seed": _stats([
                    statistics.fmean(row["collapse"] for row in rows) for rows in rows_by_seed
                ]),
            },
        }
    return {
        "methods": list(A_METHODS), "per_round_summary": per_round, "final_summary": final,
        "seed_runs": seed_runs,
        "budget": {
            "target_write_norm_l2_per_edit": TARGET_NORM,
            "max_target_writes": rounds,
            "realized_target_writes": dict(zip(A_METHODS, (0, rounds, 1, rounds, rounds), strict=True)),
            "editor_writes": "recursive controller only; separately measured, additional to the target budget",
        },
        "stability_definition": {
            "stable": "old drop ≤ 0.10, new accuracy ≥ 0.70, prior task mean ≥ 0.65 when present",
            "collapse": "old accuracy < 0.60, new accuracy < 0.55, or prior task mean < 0.55 when present",
            "prior_target_empty": "round one, reported as null with count zero; prior-task criterion omitted",
        },
    }


def _summarize_bc(seed_runs, metadata, seeds, gates):
    for run in seed_runs:
        budget_gate = gates[f"se_bc/{run['seed']}/verifier_dof_norm"]["methods"]
        for method, metrics in run["methods"].items():
            for field in ("parameter_dof", "fixed_norm_dof", "frobenius_norm", "dof", "actual_delta_norm", "proposed_delta_norm"):
                metrics[field] = budget_gate[method][field]
    summary = {
        method: {
            **{metric: _stats([run["methods"][method][metric] for run in seed_runs]) for metric in BC_METRICS},
            "cost": {
                field: _stats([run["methods"][method]["cost"][field] for run in seed_runs])
                for field in ("support_forward_calls", "support_example_queries", "backward_calls", "optimization_seconds")
            },
        }
        for method in BC_METHODS
    }
    budget = dict(metadata[0].get("budget", metadata[0]))
    budget["k"] = budget["parameter_dof"]
    return {
        "budget": budget, "methods": list(BC_METHODS), "methods_summary": summary, "seed_runs": seed_runs,
        "protocol_by_seed": [{"seed": seed, **entry} for seed, entry in zip(seeds, metadata, strict=True)],
    }


def _conclusion_metrics(a, bc, gates):
    paired_comparisons = {}
    for metric in ("new_target_acc", "old_capability_acc", "past_edit_retention"):
        differences = []
        for run in a["seed_runs"]:
            recursive = run["methods"]["recursive_self_edit"][-1][metric]
            fixed = run["methods"]["fixed_editor_seq"][-1][metric]
            differences.append(recursive - fixed if fixed is not None else None)
        paired_comparisons[metric] = _stats(differences)
    comparisons = {metric: stats["mean"] for metric, stats in paired_comparisons.items()}
    spatial = bc["methods_summary"]
    return {
        "hard_gates_passed": all(item["pass"] for item in gates.values()),
        "recursive_minus_fixed_last_round": comparisons,
        "recursive_minus_fixed_last_round_paired_stats": paired_comparisons,
        "recursive_last_round_readout": {
            metric: (
                "no history" if delta is None else "higher" if delta > 0 else "lower" if delta < 0 else "equal"
            ) for metric, delta in comparisons.items()
        },
        "best_spatial_mean_new_accuracy": max(BC_METHODS, key=lambda method: spatial[method]["new_target_acc"]["mean"]),
        "best_spatial_mean_loss_reduction": max(BC_METHODS, key=lambda method: spatial[method]["loss_reduction"]["mean"]),
        "lowfreq_minus_random_freq_mean_loss_reduction": spatial["fourier_lowfreq"]["loss_reduction"]["mean"]
        - spatial["fourier_random_freq"]["loss_reduction"]["mean"],
        "lowfreq_minus_permuted_mean_loss_reduction": spatial["fourier_lowfreq"]["loss_reduction"]["mean"]
        - spatial["fourier_lowfreq_permuted"]["loss_reduction"]["mean"],
        "spatial_accuracy_changes_from_no_edit": {
            method: {
                metric: spatial[method][metric]["mean"] - spatial["no_edit"][metric]["mean"]
                for metric in ("new_target_acc", "old_capability_acc")
            }
            for method in BC_METHODS if method != "no_edit"
        },
        "scope": "Descriptive results on small synthetic problems and a read-only weight spectrum. "
        "They do not establish an advantage or degradation for large language model editing.",
    }


def _conclusions(metrics, bc, seed_count):
    diff = metrics["recursive_minus_fixed_last_round"]
    retention = "无历史目标" if diff["past_edit_retention"] is None else f"{100 * diff['past_edit_retention']:+.2f} 个百分点"
    winner = metrics["best_spatial_mean_new_accuracy"]
    winner_scores = bc["methods_summary"][winner]
    real = bc["real_weight_spectrum"]
    spectrum_note = (
        f"缓存检查仅覆盖 {real['cache_repository']} 的一层投影矩阵频谱。" if real["status"] == "completed"
        else "本次运行跳过了真实缓存频谱检查。"
    )
    return [
        f"本次仅 {seed_count} 个种子。末轮递归相对固定编辑器的新目标变化为 {100 * diff['new_target_acc']:+.2f} 个百分点，"
        f"旧能力变化为 {100 * diff['old_capability_acc']:+.2f} 个百分点，历史保留为 {retention}。",
        "此前三种子运行与两次独立封存复跑的历史保留差分别为 +0.63、−0.07、−0.45 个百分点，已观察到变号，递归优势未获证实。",
        f"本次新目标均值最高的是 {winner}，准确率 {winner_scores['new_target_acc']['mean']:.2%}，"
        f"旧能力准确率 {winner_scores['old_capability_acc']['mean']:.2%}，须结合各法的查询和梯度成本解读。",
        "合成教师在原坐标预置 50% 低频能量。随机空间方法在每个种子固定的随机子空间内执行搜索。",
        spectrum_note + "这些结果适用于本次合成任务和单层诊断，无法推广到大模型编辑行为。",
    ]


def _hardware():
    info = {"machine": platform.machine(), "platform": platform.platform(), "chip": platform.processor()}
    if sys.platform == "darwin":
        for key, sysctl in (("chip", "machdep.cpu.brand_string"), ("memory_bytes", "hw.memsize")):
            value = subprocess.run(["/usr/sbin/sysctl", "-n", sysctl], capture_output=True, text=True, check=False)
            if value.returncode == 0:
                info[key] = int(value.stdout) if key == "memory_bytes" else value.stdout.strip()
    return info


def _device(requested):
    if requested == "cpu":
        return "cpu"
    if torch.backends.mps.is_available():
        try:
            torch.ones(1, device="mps").cpu()
            return "mps"
        except RuntimeError as error:
            if requested == "mps":
                raise RuntimeError("MPS allocation or synchronization failed") from error
    if requested == "mps":
        raise RuntimeError("MPS was requested and is unavailable")
    return "cpu"


def _parse_seeds(value):
    try:
        seeds = [int(part.strip()) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a comma-separated list of integer seeds") from error
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**31 for seed in seeds):
        raise argparse.ArgumentTypeError("Seeds must be unique nonnegative 31-bit integers")
    return seeds


def _parse_replay_key(value):
    value = value.lower()
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise argparse.ArgumentTypeError("Expected the 64 hexadecimal characters in meta.evaluation_replay_key_hex")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=_parse_seeds, default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/se_minimal/se_benchmark_results.json")
    parser.add_argument("--skip-real-weights", action="store_true")
    parser.add_argument("--evaluation-replay-key", type=_parse_replay_key, help="Replay a saved sealed sample set in the verifier only")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    started = time.monotonic()
    device = _device(args.device)
    plan = {"seeds": args.seeds, "rounds": args.rounds, "device": device}
    replay_key = args.evaluation_replay_key
    train_environment = None if replay_key is None else {
        name: value for name, value in os.environ.items()
        if replay_key not in name.lower() and replay_key not in value.lower()
    }
    snapshot = _subprocess("__train", plan, environment=train_environment)
    training_exited_at_ns = time.monotonic_ns()
    frozen_digest = _sha(snapshot)
    frozen_at_ns = time.monotonic_ns()
    verifier_args = (frozen_digest,) if replay_key is None else (frozen_digest, replay_key)
    verifier = json.loads(_subprocess("__evaluate", plan, *verifier_args, input_bytes=snapshot, environment=train_environment))
    if replay_key is not None and verifier["evaluation_replay_key"] != replay_key:
        raise GateError("Verifier used a different replay key")
    gates = _audit_data(verifier, plan, frozen_digest, frozen_at_ns, training_exited_at_ns)
    a = _summarize_a(verifier["a"], args.rounds)
    bc = _summarize_bc(verifier["bc"], verifier["bc_metadata"], args.seeds, gates)
    if args.skip_real_weights:
        bc["real_weight_spectrum"] = {"status": "skipped", "reason": "--skip-real-weights", "offline": True}
    else:
        bc["real_weight_spectrum"] = real_weight_spectrum(bc["budget"]["k"], args.seeds[0])
    conclusion_metrics = _conclusion_metrics(a, bc, gates)
    conclusions = _conclusions(conclusion_metrics, bc, len(args.seeds))
    adapter_backprop = {
        method: any(run["methods"][method]["cost"]["backward_calls"] > 0 for run in bc["seed_runs"])
        for method in BC_METHODS
    }
    report = {
        "meta": {
            "timestamp": datetime.now(UTC).isoformat(), "device": device, "device_requested": args.device,
            "hardware": _hardware(), "python_version": platform.python_version(), "torch_version": str(torch.__version__),
            "seeds": args.seeds, "rounds": args.rounds, "elapsed_seconds": time.monotonic() - started,
            "backprop_flags": {
                "se_a": {"base_model_backprop": False, "base_weights_require_grad": False, "outer_policy_backprop": False},
                "se_bc": {
                    method: {"base_model_backprop": adapter_backprop[method], "base_weights_require_grad": False,
                             "outer_policy_backprop": False, "adapter_backprop_through_frozen_base": adapter_backprop[method]}
                    for method in BC_METHODS
                },
            },
            "backprop_flag_definitions": {
                "base_model_backprop": "Loss is backpropagated through base model operations to adapter factors.",
                "base_weights_require_grad": "The original base weight tensors are gradient targets.",
                "outer_policy_backprop": "The outer edit controller is trained through backpropagation.",
            },
            "standard_deviation": "population, across supplied seeds",
            "evaluation_seed_policy": "Fresh entropy by default; optional replay key is passed only to the verifier after support exits and snapshots are frozen.",
            "evaluation_mode": "fresh" if replay_key is None else "replay",
            "evaluation_replay_key_hex": verifier["evaluation_replay_key"],
        },
        "gates": {"all_pass": conclusion_metrics["hard_gates_passed"], "checks": gates},
        "exp_se_a": a, "exp_se_bc": bc, "conclusions": conclusions, "conclusion_metrics": conclusion_metrics,
    }
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(encoded + "\n", encoding="utf-8")
    passed = conclusion_metrics["hard_gates_passed"]
    print(f"{device.upper()} · {len(args.seeds)} seeds × {args.rounds} rounds · "
          f"{report['meta']['elapsed_seconds']:.2f} s · gates {'passed' if passed else 'failed'} · {args.out}")
    for name, gate in gates.items():
        if not gate["pass"]:
            print(f"Gate failed [{name}] {gate.get('reason', gate)}", file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["__train"]:
        torch.set_num_threads(1)
        _train(json.loads(sys.argv[2]))
    elif sys.argv[1:2] == ["__evaluate"]:
        torch.set_num_threads(1)
        key = bytes.fromhex(sys.argv[4]) if len(sys.argv) == 5 else None
        verified = _evaluate(json.loads(sys.argv[2]), sys.argv[3], key)
        print(json.dumps(verified, allow_nan=False))
    else:
        sys.exit(main())
