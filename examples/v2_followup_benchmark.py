#!/usr/bin/env python3
"""运行双轨 V2 合成基准，先冻结候选，再在独立进程评分。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import re
import secrets
import statistics
import subprocess
import sys
import tempfile
import time

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.algo_suite.benchmark_gates import canonical_json, check_record_isolation, sha256


HISTORIES = {
    "block_rl_v2": ROOT / "runs/core_algo_suite/results.json",
    "soft_route_v2": ROOT / "runs/synthesis_v2/results.json",
}
TRACKS = tuple(HISTORIES)
RECORD_NAMESPACES = {"block_rl_v2": "block_rl", "soft_route_v2": "soft_route_v2"}
DEFAULT_OUT = ROOT / "runs/v2_followup/results.json"
ACCURACY_FIELDS = {
    "block_rl_v2": ("unseen_ood_acc", "no_scaffold_acc", "counterfactual_acc",
                    "old_capability_acc", "overfit_gap"),
    "soft_route_v2": ("unseen_combo_acc", "two_unseen_combo_acc", "merged_task_mean_acc", "old_capability_acc",
                      "old_capability_drop", "logit_kl", "collapse_rate"),
}
HISTORICAL_METHODS = {
    "block_rl_v2": {"v1_vanilla_full_rl": "vanilla_full_rl",
                    "v1_block_rl_searched": "block_rl_searched",
                    "v1_block_rl_anti_overfit": "block_rl_anti_overfit"},
    "soft_route_v2": {"v1_block_routed_synthesis": "v1_block_routed_synthesis",
                      "v2_hard_top1_routed": "v2_isolated_expert_routed"},
}


def _module(track: str):
    if track not in TRACKS:
        raise ValueError(f"未知轨道 {track}")
    return import_module(f"research_rl.algo_suite.{track}")


def _algorithm_digests() -> dict:
    directory = ROOT / "research_rl/algo_suite"
    return {track: sha256((directory / f"{track}.py").read_bytes()) for track in TRACKS}


def _plan(plan: dict) -> dict:
    module = _module(plan["track"])
    runs = [{"seed": seed, "state": module.plan_seed(seed)} for seed in plan["seeds"]]
    return {"plan": plan, "runs": runs, "pid": os.getpid(), "finished_ns": time.monotonic_ns()}


def _verify(request: dict) -> dict:
    started_ns = time.monotonic_ns()
    snapshot = request["snapshot"].encode()
    if sha256(snapshot) != request["snapshot_sha256"]:
        raise ValueError("冻结快照 SHA256 不一致")
    candidate = json.loads(snapshot)
    plan = candidate["plan"]
    if (sha256(canonical_json(plan)) != request["plan_sha256"]
            or [row["seed"] for row in candidate["runs"]] != plan["seeds"]):
        raise ValueError("冻结快照中的轨道或种子与计划不一致")
    key = request["key"]
    if not isinstance(key, str) or not key:
        raise ValueError("评分密钥须为非空字符串")
    module = _module(plan["track"])
    runs = [{"seed": row["seed"], "score": module.score_seed(row["seed"], key, row["state"])}
            for row in candidate["runs"]]
    return {"plan": plan, "runs": runs, "pid": os.getpid(), "started_ns": started_ns,
            "finished_ns": time.monotonic_ns(), "snapshot_sha256": sha256(snapshot),
            "plan_sha256": sha256(canonical_json(plan)), "evaluation_key_sha256": sha256(key.encode())}


def _stage(stage: str, request: dict) -> bytes:
    # The absolute interpreter path needs no inherited environment. Keys travel only
    # on the scoring worker's stdin, after both training workers have exited.
    return subprocess.run([sys.executable, "-B", str(SCRIPT), stage], input=canonical_json(request),
                          env={}, cwd=ROOT, stdout=subprocess.PIPE, check=True).stdout


def _train(track: str, seeds: list[int]) -> dict:
    plan = {"track": track, "seeds": seeds}
    started_ns = time.monotonic_ns()
    snapshot = _stage("__plan", plan)
    exited_ns = time.monotonic_ns()
    snapshot_sha256 = sha256(snapshot)
    return {"plan": plan, "plan_sha256": sha256(canonical_json(plan)),
            "snapshot": snapshot, "snapshot_sha256": snapshot_sha256,
            "started_ns": started_ns, "exited_ns": exited_ns, "frozen_ns": time.monotonic_ns()}


def _score(training: dict, key: str, all_frozen_ns: int) -> tuple[dict, dict, dict]:
    response = _stage("__verify", {"snapshot": training["snapshot"].decode(),
                                  "snapshot_sha256": training["snapshot_sha256"],
                                  "plan_sha256": training["plan_sha256"], "key": key})
    exited_ns = time.monotonic_ns()
    candidate, evaluation = json.loads(training["snapshot"]), json.loads(response)
    plan = training["plan"]
    gate = {
        "pass": (
            len({os.getpid(), candidate["pid"], evaluation["pid"]}) == 3
            and candidate["finished_ns"] <= training["exited_ns"] <= training["frozen_ns"]
            <= all_frozen_ns <= evaluation["started_ns"] <= evaluation["finished_ns"] <= exited_ns
            and candidate["plan"] == evaluation["plan"] == plan
            and [row["seed"] for row in evaluation["runs"]] == plan["seeds"]
            and evaluation["plan_sha256"] == training["plan_sha256"]
            and evaluation["snapshot_sha256"] == training["snapshot_sha256"]
            and evaluation["evaluation_key_sha256"] == sha256(key.encode())
        ),
        "parent_pid": os.getpid(), "training_pid": candidate["pid"], "scoring_pid": evaluation["pid"],
        "training_finished_ns": candidate["finished_ns"], "training_exited_ns": training["exited_ns"],
        "frozen_ns": training["frozen_ns"], "both_tracks_frozen_ns": all_frozen_ns,
        "scoring_started_ns": evaluation["started_ns"], "scoring_exited_ns": exited_ns,
        "training_seconds": (training["exited_ns"] - training["started_ns"]) / 1e9,
        "scoring_seconds": (evaluation["finished_ns"] - evaluation["started_ns"]) / 1e9,
        "plan_sha256": training["plan_sha256"], "snapshot_sha256": training["snapshot_sha256"],
        "scores_sha256": sha256(response), "evaluation_key_sha256": evaluation["evaluation_key_sha256"],
        "candidate_state_sha256_by_seed": {
            str(row["seed"]): sha256(canonical_json(row["state"])) for row in candidate["runs"]
        },
    }
    return candidate, evaluation, gate


def _isolation(track: str, candidate: dict, evaluation: dict) -> dict:
    # The historical audit checks ID namespace and duplicate IDs across seeds,
    # role-free content hashes across phases, and overlap between heldout roles.
    ledgers = [(phase, RECORD_NAMESPACES[track], row["seed"], row[field].get("records"))
               for phase, field, runs in (("support", "state", candidate["runs"]),
                                          ("evaluation", "score", evaluation["runs"]))
               for row in runs]
    return check_record_isolation(ledgers)


def _historical_replay(track: str, history: dict, evaluation: dict, isolation: dict) -> dict:
    """Verify exact sample manifests and independently compare published anchor metrics."""
    is_block = track == "block_rl_v2"
    namespace = "block_rl" if is_block else "synthesis_v2"
    old_manifests = {(row["seed"], row["role"]): (row["count"], row["sha256"])
                     for row in history["gates"]["checks"]["record_isolation"]["roles"]
                     if row["phase"] == "evaluation" and row["module"] == namespace}
    old_runs = ({row["seed"]: row["methods"] for row in history["exp_block_rl"]["seed_runs"]}
                if is_block else history["methods_summary"])
    fields = (("train_acc", *ACCURACY_FIELDS[track]) if is_block else
              ("unseen_combo_acc", "unseen_combo_task_acc", "task_acc", "merged_task_mean_acc",
               "old_capability_acc", "old_capability_drop", "logit_kl", "collapse_rate",
               "actual_write_norm", "actual_written_parameter_count"))
    if is_block:
        manifests = {(row["seed"], row["role"]): (row["count"], row["sha256"])
                     for row in isolation["roles"] if row["phase"] == "evaluation"}
    else:
        # Track B uses the historical inputs with a new ID namespace.
        groups = defaultdict(list)
        for run in evaluation["runs"]:
            for record in run["score"]["records"]:
                old_id = record["id"].replace(":soft_route_v2:", ":synthesis_v2:", 1)
                groups[run["seed"], record["role"]].append((old_id, record["content_sha256"].lower()))
        manifests = {key: (len(rows), sha256(canonical_json(sorted(rows)))) for key, rows in groups.items()}

    shared = sorted({row["seed"] for row in evaluation["runs"]} & set(history["meta"]["seeds"]))
    expected = {key: row for key, row in old_manifests.items() if key[0] in shared}
    observed = {key: row for key, row in manifests.items() if key[0] in shared}
    manifest_differences = sorted(key for key in expected.keys() | observed.keys()
                                  if expected.get(key) != observed.get(key))
    count, roundoff, errors = 0, 0, []
    for run in evaluation["runs"]:
        seed = run["seed"]
        if seed not in shared:
            continue
        for current, old in HISTORICAL_METHODS[track].items():
            metrics = run["score"]["methods"].get(current, {})
            actual = [metrics] if is_block else metrics.get("prefixes", [])
            reference = [old_runs[seed][old]] if is_block else old_runs[old]["by_seed"][str(seed)]
            if len(actual) != len(reference):
                errors.append([seed, current, "prefix count mismatch"])
                continue
            for index, (left, right) in enumerate(zip(actual, reference, strict=True), 1):
                for field in fields:
                    count += 1
                    a, b = left.get(field), right[field]
                    if a == b:
                        continue
                    if type(a) in (int, float) and type(b) in (int, float) and abs(a - b) <= 1e-12:
                        roundoff += 1
                    else:
                        errors.append([seed, current, index, field, a, b])
    return {"pass": not (manifest_differences or errors), "compared_seeds": shared,
            "evaluation_role_manifests_compared": len(expected), "manifest_differences": manifest_differences,
            "metrics_compared": count, "metrics_with_roundoff_only": roundoff, "metric_differences": errors}


def _stats(rows: list[dict]) -> dict:
    """Summarize JSON numeric leaves by path, preserving nulls in the raw rows."""
    out = {}
    for name in sorted({name for row in rows for name in row} - {"prefixes"}):
        values = [row.get(name) for row in rows]
        numbers = [value for value in values if type(value) in (int, float)]
        nested = [value for value in values if isinstance(value, dict)]
        if numbers:
            out[name] = {"n": len(numbers), "mean": statistics.mean(numbers),
                         "std": statistics.pstdev(numbers), "values": numbers}
        elif nested:
            summary = _stats(nested)
            if summary:
                out[name] = summary
    return out


def _summarize(track: str, evaluation: dict, seeds: list[int]) -> tuple[dict, dict]:
    seed_runs, grouped, module_gates, invalid = [], defaultdict(dict), defaultdict(dict), []
    for entry in evaluation["runs"]:
        seed, score = entry["seed"], entry["score"]
        methods, gates, protocol = (score.get(field) for field in ("methods", "gates", "protocol"))
        if not isinstance(methods, dict) or not methods:
            invalid.append([seed, "missing methods"])
            methods = {}
        for name, metrics in methods.items():
            if not isinstance(metrics, dict) or not metrics:
                invalid.append([seed, name, "missing metrics"])
                continue
            grouped[name][seed] = metrics
        if not isinstance(gates, dict) or not gates:
            invalid.append([seed, "missing algorithm gates"])
            gates = {}
        for name, gate in gates.items():
            if not isinstance(gate, dict) or type(gate.get("pass")) is not bool:
                invalid.append([seed, name, "invalid algorithm gate"])
                continue
            module_gates[name][str(seed)] = gate
        if not isinstance(protocol, dict):
            invalid.append([seed, "invalid protocol"])
        seed_runs.append({"seed": seed, "methods": methods, "gates": gates, "protocol": protocol})

    summaries = {}
    for name, by_seed in sorted(grouped.items()):
        if list(by_seed) != seeds:
            invalid.append([name, "method missing from one or more seeds", list(by_seed)])
        rows = list(by_seed.values())
        summary = _stats(rows)
        if track == "soft_route_v2":
            prefixes = [row.get("prefixes") for row in rows]
            if (not all(isinstance(items, list) and items and all(isinstance(item, dict) and item for item in items)
                        for items in prefixes) or len({len(items) for items in prefixes}) != 1):
                invalid.append([name, "missing or inconsistent prefixes"])
            else:
                rows_by_prefix = list(zip(*prefixes))
                summary["prefixes"] = []
                for index, prefix_rows in enumerate(rows_by_prefix, 1):
                    identifiers = [row.get("prefix", row.get("prefix_length", index)) for row in prefix_rows]
                    if len(set(identifiers)) != 1:
                        invalid.append([name, index, "prefix identifiers differ across seeds"])
                    summary["prefixes"].append({"prefix": identifiers[0], "metrics": _stats(list(prefix_rows))})
        summaries[name] = summary

    checks = {
        name: {"pass": all(str(seed) in by_seed and by_seed[str(seed)]["pass"] for seed in seeds),
               "by_seed": by_seed, "missing_seeds": [seed for seed in seeds if str(seed) not in by_seed]}
        for name, by_seed in sorted(module_gates.items())
    }
    checks["report_schema"] = {"pass": not invalid and [row["seed"] for row in seed_runs] == seeds,
                               "errors": invalid}
    return {"methods_summary": summaries, "seed_runs": seed_runs}, checks


def _conclusions(experiments: dict, checks: dict) -> list[str]:
    conclusions = []
    for track, experiment in experiments.items():
        rows = []
        for method, summary in experiment["methods_summary"].items():
            prefixes = summary.get("prefixes")
            final = prefixes[-1]["metrics"] if prefixes else {}
            measured = {**final, **summary}
            fields = [f"{name}={measured[name]['mean']:.5g}" for name in ACCURACY_FIELDS[track]
                      if isinstance(measured.get(name), dict) and "mean" in measured[name]]
            if fields:
                rows.append(f"{method}（{'，'.join(fields)}）")
        if rows:
            conclusions.append(f"{track} 的跨种子均值为" + "；".join(rows) + "。")
        methods = experiment["methods_summary"]
        if track == "block_rl_v2":
            control = next((name for name in ("block_rl_anti_overfit", "v1_block_rl_anti_overfit")
                            if name in methods), None)
            if control:
                baseline = methods[control].get("unseen_ood_acc", {}).get("mean")
                if baseline is not None:
                    negative = [name for name, row in methods.items() if name.startswith("v2_")
                                and row.get("unseen_ood_acc", {}).get("mean", float("inf")) <= baseline]
                    if negative:
                        conclusions.append("未见组合准确率未超过 V1 反过拟合对照的方法包括" + "、".join(negative) + "。")
                legacy = methods[control].get("old_capability_acc", {}).get("mean")
                if legacy is not None:
                    lower = [name for name, row in methods.items() if name.startswith("v2_")
                             and row.get("old_capability_acc", {}).get("mean", float("inf")) < legacy]
                    if lower:
                        conclusions.append("旧能力准确率低于 V1 反过拟合对照的方法包括" + "、".join(lower) + "。")
        else:
            collapsed = [name for name, row in methods.items()
                         if row.get("collapse_rate", {}).get("mean", 0) > 0]
            if collapsed:
                conclusions.append("仍有前缀触发坍塌阈值的方法包括" + "、".join(collapsed) + "。")
            baseline = methods.get("v1_block_routed_synthesis", {}).get("unseen_combo_acc", {}).get("mean")
            if baseline is not None:
                lower = [name for name, row in methods.items() if name.startswith("v2_")
                         and row.get("unseen_combo_acc", {}).get("mean", float("inf")) < baseline]
                if lower:
                    conclusions.append("全部未见组合准确率低于 V1 静态块路由对照的方法包括" + "、".join(lower) + "。")
    failed = [name for name, gate in checks.items() if not gate["pass"]]
    if failed:
        conclusions.append("门禁失败项目包括" + "、".join(failed) + "。")
    return conclusions


def _write_report(path: Path, report: dict) -> None:
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _parse_seeds(value: str) -> list[int]:
    if not re.fullmatch(r"\s*\d+(\s*,\s*\d+)*\s*", value):
        raise argparse.ArgumentTypeError("种子须为逗号分隔的非负整数")
    seeds = [int(part) for part in value.split(",")]
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("种子不能重复")
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=_parse_seeds, default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--historical-keys", action="store_true", help="重放每条轨道历史报告的评分密钥")
    parser.add_argument("--block-rl-key", help="显式指定轨道 A 的评分密钥")
    parser.add_argument("--soft-route-key", help="显式指定轨道 B 的评分密钥")
    args = parser.parse_args(argv)
    explicit = dict(zip(TRACKS, (args.block_rl_key, args.soft_route_key)))
    if any(value == "" for value in explicit.values()):
        parser.error("评分密钥须为非空字符串")
    if args.historical_keys and any(value is not None for value in explicit.values()):
        parser.error("历史重放和显式密钥不能同时指定")
    if args.block_rl_key is not None and args.block_rl_key == args.soft_route_key:
        parser.error("两条轨道必须使用不同的评分密钥")
    protected_dirs = (ROOT / "runs/se_minimal", ROOT / "runs/core_algo_suite", ROOT / "runs/synthesis_v2")
    if any(args.out.resolve().is_relative_to(path.resolve()) for path in protected_dirs):
        parser.error("输出路径不能写入历史结果目录")

    started = time.monotonic()
    initial_digests = _algorithm_digests()
    trained = {track: _train(track, args.seeds) for track in TRACKS}
    all_frozen_ns = max(row["frozen_ns"] for row in trained.values())
    experiments, checks, key_meta, keys, history = {}, {}, {}, {}, {}
    for track in TRACKS:
        if args.historical_keys:
            original = HISTORIES[track].read_bytes()
            history[track] = json.loads(original)
            key = history[track]["meta"]["evaluation_replay_key"]
            mode = "historical"
        else:
            key = explicit[track] if explicit[track] is not None else secrets.token_hex(32)
            mode = "explicit" if explicit[track] is not None else "fresh"
        keys[track] = key
        key_meta[track] = {"mode": mode, "evaluation_replay_key": key, "evaluation_key_sha256": sha256(key.encode())}
        if args.historical_keys:
            key_meta[track]["historical_report_sha256"] = sha256(original)
    checks["track_key_separation"] = {"pass": len(set(keys.values())) == len(TRACKS),
                                      "evaluation_key_sha256_by_track": {
                                          track: row["evaluation_key_sha256"] for track, row in key_meta.items()}}
    for track in TRACKS:
        candidate, evaluation, flow = _score(trained[track], keys[track], all_frozen_ns)
        experiment, module_checks = _summarize(track, evaluation, args.seeds)
        isolation = _isolation(track, candidate, evaluation)
        flow["evaluation_records_sha256"] = isolation["evaluation"]["sha256"]
        experiments[track] = experiment
        if args.historical_keys:
            module_checks["historical_anchor_replay"] = _historical_replay(track, history[track], evaluation, isolation)
        checks.update({f"{track}.{name}": gate for name, gate in
                       {"scoring_data_flow": flow, "record_isolation": isolation, **module_checks}.items()})

    final_digests = _algorithm_digests()
    checks["algorithm_source_stability"] = {"pass": initial_digests == final_digests,
                                            "before_training": initial_digests, "after_scoring": final_digests}
    passed = all(gate["pass"] for gate in checks.values())
    report = {
        "meta": {"schema_version": 2, "seeds": args.seeds, "evaluation_keys": key_meta,
                 "standard_deviation": "跨种子总体标准差", "timestamp": datetime.now(timezone.utc).isoformat(),
                 "python_executable": sys.executable, "python_version": platform.python_version(),
                 "platform": platform.platform(), "elapsed_seconds": time.monotonic() - started},
        "gates": {"all_pass": passed, "checks": checks},
        **{f"exp_{track}": experiment for track, experiment in experiments.items()},
        "conclusions": _conclusions(experiments, checks),
        "unverified_items": [
            {"path": "scale", "status": "NOT_TESTED", "reason": "小型合成任务上的结果能否扩展到大模型和长编辑序列。"},
            {"path": "policy_gain", "status": "NOT_TESTED", "reason": "真实任务中的策略收益及其统计稳定性。"},
            {"path": "cost", "status": "NOT_TESTED", "reason": "真实矩阵吞吐量、峰值内存及路由的端到端部署开销。"},
        ],
    }
    _write_report(args.out, report)
    for name, gate in checks.items():
        if not gate["pass"]:
            print(f"门禁失败 {name}", file=sys.stderr)
    print(f"{args.out}（{'门禁通过' if passed else '门禁失败'}）")
    return 0 if passed else 1


def _child(stage: str) -> None:
    request = json.load(sys.stdin.buffer)
    with redirect_stdout(sys.stderr):
        result = _plan(request) if stage == "__plan" else _verify(request)
    sys.stdout.buffer.write(canonical_json(result))


if __name__ == "__main__":
    try:
        if sys.argv[1:] in (["__plan"], ["__verify"]):
            _child(sys.argv[1])
        else:
            sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(f"阶段 {error.cmd[-1]} 退出码为 {error.returncode}")
