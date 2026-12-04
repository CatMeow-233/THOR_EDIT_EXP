#!/usr/bin/env python3
"""在独立验证进程运行 V2 权重合成基准并生成审计报告。"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.algo_suite.benchmark_gates import canonical_json, check_record_isolation, sha256  # noqa: E402

METHODS = (
    "v1_naive_sum", "v1_protected_subspace_r4", "v1_block_routed_synthesis",
    "v2_adaptive_protected_kl_gate", "v2_isolated_expert_routed",
    "v2_isolated_expert_oracle_upper_bound", "v2_p03_small_rank_repair",
    "v2_combined_route_repair",
)
V1_HISTORY = dict(zip(METHODS, ("naive_sum", "protected_subspace_failure", "block_routed_synthesis")))
HISTORY_PATH = ROOT / "runs/core_algo_suite/results.json"
PREFIXES = 4
THRESHOLDS = {"old_capability_drop_gte": 0.15, "logit_kl_gte": 0.075}
REQUIRED_METRICS = {
    "merged_task_mean_acc", "old_capability_acc", "old_capability_drop", "logit_kl",
    "collapse_rate", "extra_params", "actual_write_norm", "unseen_combo_acc",
}
TASK_GROUPS = tuple(map(str, range(PREFIXES)))
RETRIEVAL_GROUPS = tuple(map(str, range(16)))
RECORD_GROUPS = {
    "support": (
        ("train_old_support", ("old",), 240), ("train_gate_old_probe", ("old",), 240),
        ("train_router_old_support", ("old",), 240), ("train_repair_old_support", ("old",), 240),
        ("train_adaptation_support", TASK_GROUPS, 88), ("train_router_new_support", TASK_GROUPS, 88),
        ("train_repair_new_support", TASK_GROUPS, 88), ("train_edit_request", TASK_GROUPS, 1),
        ("train_retrieval_support", RETRIEVAL_GROUPS, 56), ("train_retrieval_request", RETRIEVAL_GROUPS, 1),
    ),
    "evaluation": (
        ("eval_old_probe", ("old",), 640), ("eval_new_target", TASK_GROUPS, 320),
        ("eval_paraphrase_behavior", TASK_GROUPS, 320), ("eval_paraphrase_request", TASK_GROUPS, 1),
        ("eval_unseen_combo", ("0-5", "1-5", "1-6", "2-5", "2-6", "3-6", "3-7", "4-7"), 320),
    ),
}


def _plan(seeds: list[int]) -> dict:
    from research_rl.algo_suite.synthesis_v2 import plan_seed

    return {"seeds": seeds, "runs": [{"seed": seed, "state": plan_seed(seed)} for seed in seeds],
            "pid": os.getpid(), "finished_ns": time.monotonic_ns()}


def _threshold_contract(check_thresholds) -> dict:
    drop = THRESHOLDS["old_capability_drop_gte"]
    kl = THRESHOLDS["logit_kl_gte"]
    cases = {"just_below": (math.nextafter(drop, -math.inf), math.nextafter(kl, -math.inf)),
             "old_drop_boundary": (drop, 0.0), "kl_boundary": (0.0, kl)}
    by_case = {name: check_thresholds(*values) for name, values in cases.items()}
    passed = all(gate.get("pass") is (name == "just_below")
                 and gate.get("collapsed") is (name != "just_below")
                 and gate.get("old_drop_gte") == drop and gate.get("logit_kl_gte") == kl
                 for name, gate in by_case.items())
    return {"pass": passed, "expected": THRESHOLDS, "by_case": by_case}


def _verify(snapshot: bytes, snapshot_sha: str, plan_sha: str, replay_key: str | None) -> dict:
    started_ns = time.monotonic_ns()
    if sha256(snapshot) != snapshot_sha:
        raise ValueError("冻结快照 SHA256 不一致")
    plan = json.loads(snapshot)
    seeds = plan["seeds"]
    if sha256(canonical_json(seeds)) != plan_sha or [run["seed"] for run in plan["runs"]] != seeds:
        raise ValueError("冻结快照的种子与计划不一致")

    from research_rl.algo_suite.synthesis_v2 import check_thresholds, score_seed

    key = secrets.token_hex(32) if replay_key is None else replay_key
    return {
        "runs": [{"seed": row["seed"], "score": score_seed(row["seed"], key, row["state"])}
                 for row in plan["runs"]],
        "threshold_contract": _threshold_contract(check_thresholds),
        "pid": os.getpid(), "started_ns": started_ns, "finished_ns": time.monotonic_ns(),
        "evaluation_replay_key": key, "snapshot_sha256": snapshot_sha, "plan_sha256": plan_sha,
    }


def _stage(name: str, payload: bytes, env: dict, *args: str) -> bytes:
    completed = subprocess.run([sys.executable, "-B", str(SCRIPT), name, *args], input=payload,
                               stdout=subprocess.PIPE, env=env, check=True)
    return completed.stdout


def _sealed_score(seeds: list[int], replay_key: str | None) -> tuple[dict, dict, dict]:
    env = {name: value for name, value in os.environ.items()
           if name.upper() not in {"EVALUATION_KEY", "EVALUATION_REPLAY_KEY"}
           and (replay_key is None or replay_key not in value and replay_key not in name)}
    plan_bytes = canonical_json(seeds)
    snapshot = _stage("__plan", plan_bytes, env)
    training_exited_ns = time.monotonic_ns()
    snapshot_sha = sha256(snapshot)
    plan_sha = sha256(plan_bytes)
    frozen_ns = time.monotonic_ns()
    verifier_args = (snapshot_sha, plan_sha) if replay_key is None else (snapshot_sha, plan_sha, replay_key)
    score_bytes = _stage("__verify", snapshot, env, *verifier_args)
    verification_exited_ns = time.monotonic_ns()
    candidates = json.loads(snapshot)
    scores = json.loads(score_bytes)
    key = scores["evaluation_replay_key"]
    flow = {
        "pass": (len({os.getpid(), candidates["pid"], scores["pid"]}) == 3
                 and candidates["finished_ns"] <= training_exited_ns <= frozen_ns
                 <= scores["started_ns"] <= scores["finished_ns"] <= verification_exited_ns
                 and candidates["seeds"] == seeds and scores["plan_sha256"] == plan_sha
                 and scores["snapshot_sha256"] == snapshot_sha and bool(key)
                 and (replay_key is None or key == replay_key)),
        "parent_pid": os.getpid(), "training_pid": candidates["pid"], "verifier_pid": scores["pid"],
        "training_exited_ns": training_exited_ns, "frozen_ns": frozen_ns,
        "verification_started_ns": scores["started_ns"], "verification_exited_ns": verification_exited_ns,
        "snapshot_sha256": snapshot_sha, "plan_sha256": plan_sha, "scores_sha256": sha256(score_bytes),
        "candidate_state_sha256_by_seed": {str(row["seed"]): sha256(canonical_json(row["state"]))
                                           for row in candidates["runs"]},
    }
    return candidates, scores, flow


def _record_isolation(candidates: dict, scores: dict) -> dict:
    ledgers = [(phase, "synthesis_v2", row["seed"], row[field].get("records"))
               for phase, field, source in (("support", "state", candidates), ("evaluation", "score", scores))
               for row in source["runs"]]
    gate = check_record_isolation(ledgers)
    groups_by_hash = defaultdict(set)
    manifests, inconsistencies = [], []
    for phase, _, seed, records in ledgers:
        groups_by_role = defaultdict(lambda: defaultdict(list))
        for record in records if isinstance(records, list) else ():
            if not isinstance(record, dict):
                continue
            sample_id, role, digest = (record.get(field) for field in ("id", "role", "content_sha256"))
            if not all(isinstance(value, str) for value in (sample_id, role, digest)):
                continue
            segments = sample_id.split(":")
            if len(segments) < 5:
                continue
            group, digest = segments[4], digest.lower()
            groups_by_role[role][group].append((sample_id, digest))
            groups_by_hash[digest].add((phase, role, group))

        for role, expected_groups, count in RECORD_GROUPS[phase]:
            groups = groups_by_role[role]
            observed = {group: len(rows) for group, rows in groups.items()}
            expected = dict.fromkeys(expected_groups, count)
            if observed != expected:
                inconsistencies.append({"phase": phase, "seed": seed, "role": role,
                                        "expected": expected, "observed": observed})
            for group, rows in sorted(groups.items()):
                manifests.append({"phase": phase, "seed": seed, "role": role, "group": group,
                                  "count": len(rows), "sha256": sha256(canonical_json(sorted(rows)))})

    overlaps = [{"content_sha256": digest, "groups": sorted(groups)}
                for digest, groups in sorted(groups_by_hash.items()) if len(groups) > 1]
    return {**gate, "pass": gate["pass"] and not overlaps and not inconsistencies,
            "group_content_overlap": len(overlaps), "group_content_examples": overlaps[:10],
            "group_count_inconsistencies": inconsistencies, "groups": manifests}


def _numeric_stats(rows: list[dict]) -> dict:
    stats = {}
    for field in sorted({field for row in rows for field in row}):
        values = [row[field] for row in rows if row.get(field) is not None]
        if values and all(isinstance(value, dict) for value in values):
            stats[field] = _numeric_stats(values)
        elif values and all(type(value) in (int, float) for value in values):
            stats[field] = {"mean": statistics.fmean(values), "std": statistics.pstdev(values), "n": len(values)}
    return stats


def _methods(scores: dict, seeds: list[int]) -> tuple[dict, dict]:
    if [row["seed"] for row in scores["runs"]] != seeds:
        raise ValueError("验证结果的种子与计划不一致")
    by_method = {name: {} for name in METHODS}
    problems = []
    for run in scores["runs"]:
        seed = run["seed"]
        methods = run["score"]["methods"]
        if methods.keys() != by_method.keys():
            problems.append({"seed": seed, "missing_methods": sorted(by_method.keys() - methods.keys()),
                             "unexpected_methods": sorted(methods.keys() - by_method.keys())})
        for name, prefixes in methods.items():
            if name not in by_method:
                continue
            if (not isinstance(prefixes, list) or len(prefixes) != PREFIXES
                    or any(not isinstance(row, dict) for row in prefixes)):
                problems.append({"seed": seed, "method": name, "error": "逐前缀结果数量不符"})
                continue
            prefixes = [row.copy() for row in prefixes]
            by_method[name][str(seed)] = prefixes
            collapse_count = 0
            for prefix, row in enumerate(prefixes, 1):
                context = {"seed": seed, "method": name, "prefix": prefix}
                required = REQUIRED_METRICS.copy()
                if name in ("v2_isolated_expert_routed", "v2_combined_route_repair"):
                    required.add("router_acc")
                if name in ("v2_p03_small_rank_repair", "v2_combined_route_repair"):
                    required.add("repair_rank")
                invalid = sorted(field for field in required
                                 if type(row.get(field)) not in (int, float) or not math.isfinite(row[field]))
                if invalid:
                    problems.append({**context, "invalid_metrics": invalid})
                    continue
                if type(row["extra_params"]) is not int or row["extra_params"] < 0:
                    problems.append({**context, "error": "额外参数数目须为非负整数"})
                collapsed = (row["old_capability_drop"] >= THRESHOLDS["old_capability_drop_gte"]
                             or row["logit_kl"] >= THRESHOLDS["logit_kl_gte"])
                collapse_count += collapsed
                if (row["collapse_rate"] != collapse_count / prefix or row.get("collapsed", collapsed) != collapsed
                        or row.get("collapse_count", collapse_count) != collapse_count
                        or row.get("prefix", row.get("tasks", prefix)) != prefix):
                    problems.append({**context, "error": "前缀或坍塌计数与固定阈值不符"})
                row.setdefault("collapsed", collapsed)
                row.setdefault("collapse_count", collapse_count)

    methods_summary = {}
    for name, by_seed in by_method.items():
        prefixes = []
        for i in range(PREFIXES):
            rows = [metrics[i] for metrics in by_seed.values()]
            prefixes.append({"prefix": i + 1, "metrics": _numeric_stats(rows),
                             "collapsed_seed_count": sum(row.get("collapsed") is True for row in rows),
                             "cumulative_collapse_count": sum(row.get("collapse_count", 0) for row in rows),
                             "seed_count": len(rows)})
        methods_summary[name] = {"prefixes": prefixes, "final": prefixes[-1], "by_seed": by_seed}
    return methods_summary, {"pass": not problems, "problems": problems}


def _module_gates(scores: dict, seeds: list[int]) -> dict:
    by_name = defaultdict(dict)
    for run in scores["runs"]:
        gates = run["score"]["gates"]
        if not isinstance(gates, dict) or not gates:
            raise ValueError(f"种子 {run['seed']} 缺少模块门禁")
        for name, gate in gates.items():
            if not isinstance(gate, dict) or type(gate.get("pass")) is not bool:
                raise ValueError(f"种子 {run['seed']} 的门禁 {name} 缺少布尔判定")
            by_name[f"synthesis_v2.{name}"][str(run["seed"])] = gate
    return {name: {"pass": len(evidence) == len(seeds) and all(gate["pass"] for gate in evidence.values()),
                   "by_seed": evidence, "missing_seeds": [seed for seed in seeds if str(seed) not in evidence]}
            for name, evidence in sorted(by_name.items())}


def _history(key: str) -> dict:
    data = HISTORY_PATH.read_bytes()
    history = json.loads(data)
    synthesis = history["exp_safe_synthesis"]
    return {"path": str(HISTORY_PATH.relative_to(ROOT)), "sha256": sha256(data),
            "seeds": history["meta"]["seeds"], "same_evaluation_key": key == history["meta"]["evaluation_replay_key"],
            "methods": {name: {field: synthesis["methods"][old_name][field]
                               for field in sorted(REQUIRED_METRICS - {"extra_params", "unseen_combo_acc"})
                               if field in synthesis["methods"][old_name]}
                        for name, old_name in V1_HISTORY.items()},
            "collapse_counts": {name: sum(row["collapsed"] for run in synthesis["seed_runs"]
                                          for row in run["methods"][old_name]["prefixes"])
                                for name, old_name in V1_HISTORY.items()}}


def _conclusions(methods: dict, checks: dict, diagnosis: dict) -> list[str]:
    conclusions = []
    failed = [name for name, gate in checks.items() if not gate["pass"]]
    if failed:
        conclusions.append("硬门禁未通过，涉及 " + "、".join(failed) + "。")
    if not checks["prefix_metrics"]["pass"]:
        return conclusions

    v1_diagnoses = list(diagnosis["by_seed"].values())
    triggers = [item["collapse_threshold_triggers"] for item in v1_diagnoses]
    causes = {field: sum(item[field] for item in triggers) for field in triggers[0]}
    half_norm_recoveries = sum(item["half_norm_recovers_collapsed_prefixes"] for item in v1_diagnoses)
    r4_coverage = statistics.fmean(item["r4_failure_spectrum_coverage"] for item in v1_diagnoses)
    conclusions.append(f"当前封存集的 V1 坍塌共 {causes['total_collapsed']} 次，"
                       f"仅旧能力下降触发 {causes['old_drop_only']} 次，仅 KL 触发 {causes['kl_only']} 次，"
                       f"两者同时触发 {causes['both']} 次。固定方向并将范数减半时，"
                       f"{half_norm_recoveries} 个坍塌前缀回到阈值内。"
                       f"秩 4 覆盖的失败梯度谱能量均值为 {r4_coverage:.2%}。")

    for name in (*METHODS[:5], *METHODS[6:], METHODS[5]):
        final = methods[name]["final"]
        values = final["metrics"]

        def mean(field):
            return values[field]["mean"]

        record = (f"{name} 末轮任务准确率 {mean('merged_task_mean_acc'):.2%}，"
                  f"旧能力准确率 {mean('old_capability_acc'):.2%}，"
                  f"旧能力下降 {mean('old_capability_drop') * 100:.2f} 个百分点，"
                  f"KL {mean('logit_kl'):.5f}，逐前缀坍塌 {final['cumulative_collapse_count']}/"
                  f"{final['seed_count'] * PREFIXES}，未见组合准确率 {mean('unseen_combo_acc'):.2%}，"
                  f"实际写入范数 {mean('actual_write_norm'):.5f}，额外参数均值 {mean('extra_params'):.2f}")
        if "router_acc" in values:
            record += f"，路由准确率 {mean('router_acc'):.2%}"
        if "repair_rank" in values:
            record += f"，实际修复秩均值 {mean('repair_rank'):.2f}"
        if name == METHODS[5]:
            record += "。金标路由仅作 oracle 上界对照"
        conclusions.append(record + "。")

    for name in (*METHODS[3:5], *METHODS[6:]):
        metrics = methods[name]["final"]["metrics"]
        costs = metrics["costs"]
        line = (f"{name} 末轮额外存储标量均值中，专家 {metrics['expert_extra_params']['mean']:.2f}，"
                f"路由器 {metrics['router_extra_params']['mean']:.2f}，修复因子 {metrics['repair_extra_params']['mean']:.2f}。"
                f"共享底座写入范数均值 {metrics['shared_base_write_norm']['mean']:.5f}，"
                f"修复写入范数均值 {metrics['repair_write_norm']['mean']:.5f}。")
        if "step_scale" in metrics:
            line += (f"通过安全预检的步长缩放均值 {metrics['step_scale']['mean']:.3f}，"
                     f"探针候选判定样本查询均值 {costs['safety_probe_analytic_candidate_example_queries']['mean']:.0f}。")
        if costs["repair_fit_candidate_example_queries"]["mean"]:
            line += f"修复拟合候选样本查询均值 {costs['repair_fit_candidate_example_queries']['mean']:.0f}。"
        if "router_ms" in metrics:
            line += (f"每轮路由验证样本均值 {metrics['router_inference_queries']['mean']:.0f}，"
                     f"本机路由预测用时均值 {metrics['router_ms']['mean']:.3f} ms。")
        conclusions.append(line)

    baseline = methods["v1_block_routed_synthesis"]["final"]
    for name in (*METHODS[3:5], *METHODS[6:]):
        final = methods[name]["final"]
        task_delta = (final["metrics"]["merged_task_mean_acc"]["mean"]
                      - baseline["metrics"]["merged_task_mean_acc"]["mean"])
        unseen_delta = (final["metrics"]["unseen_combo_acc"]["mean"]
                        - baseline["metrics"]["unseen_combo_acc"]["mean"])
        collapse_delta = final["cumulative_collapse_count"] - baseline["cumulative_collapse_count"]
        conclusions.append(f"{name} 相对同轮 V1 分块路由的末轮任务准确率差为 {task_delta * 100:+.2f} 个百分点，"
                           f"未见组合准确率差为 {unseen_delta * 100:+.2f} 个百分点，"
                           f"累计坍塌次数差为 {collapse_delta:+d}。")
    history = diagnosis["historical_v1"]
    counts = "、".join(f"{name} 为 {count} 次" for name, count in history["collapse_counts"].items())
    key_note = "本轮重放该评测密钥" if history["same_evaluation_key"] else "本轮使用独立封存密钥"
    conclusions.append(f"只读 V1 历史报告的前缀坍塌计数为 {counts}。{key_note}。")
    return conclusions


def _write_report(path: Path, report: dict) -> None:
    contents = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(part) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("种子须为逗号分隔的整数") from error
    if len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("种子须互不相同")
    return seeds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=_parse_seeds, default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/synthesis_v2/results.json")
    parser.add_argument("--evaluation-replay-key", help="训练退出并冻结快照后，仅向验证子进程传入重放密钥")
    args = parser.parse_args(argv)
    if args.evaluation_replay_key == "":
        parser.error("评测重放密钥须为非空字符串")

    started = time.monotonic()
    candidates, scores, flow = _sealed_score(args.seeds, args.evaluation_replay_key)
    key = scores["evaluation_replay_key"]
    history = _history(key)
    methods, metrics = _methods(scores, args.seeds)
    isolation = _record_isolation(candidates, scores)
    flow["evaluation_records_sha256"] = isolation["evaluation"]["sha256"]
    checks = {"scoring_data_flow": flow, "record_isolation": isolation, "prefix_metrics": metrics,
              "threshold_contract": scores["threshold_contract"],
              **_module_gates(scores, args.seeds)}
    passed = all(gate["pass"] for gate in checks.values())
    diagnosis = {"by_seed": {str(run["seed"]): run["score"]["diagnosis"] for run in scores["runs"]},
                 "historical_v1": history}
    report = {
        "meta": {"schema_version": 2, "seeds": args.seeds, "prefix_count": PREFIXES,
                 "collapse_thresholds": THRESHOLDS, "standard_deviation": "跨种子的总体标准差",
                 "evaluation_mode": "fresh" if args.evaluation_replay_key is None else "replay",
                 "evaluation_replay_key": key, "evaluation_key_sha256": sha256(key.encode()),
                 "timestamp": datetime.now(timezone.utc).isoformat(), "python_version": platform.python_version(),
                 "python_executable": sys.executable, "platform": platform.platform(),
                 "elapsed_seconds": time.monotonic() - started},
        "gates": {"all_pass": passed, "checks": checks},
        "diagnosis": diagnosis,
        "methods_summary": methods,
        "conclusions": _conclusions(methods, checks, diagnosis),
        "unverified_items": [
            {"path": "synthetic_to_real", "status": "NOT_TESTED", "reason": "实验覆盖合成线性小模型，真实任务与分布外推广尚未验证。"},
            {"path": "hardware_scope", "status": "NOT_TESTED", "reason": "当前测量覆盖本机 CPU，其他硬件与端到端吞吐量尚未验证。"},
            {"path": "routing_scale", "status": "NOT_TESTED", "reason": "当前路由覆盖四个任务的累积前缀，大规模专家与持续编辑尚未验证。"},
            {"path": "large_models", "status": "NOT_TESTED", "reason": "真实语言模型的权重合成、保留率与部署开销尚未验证。"},
        ],
    }
    _write_report(args.out, report)
    for name, gate in checks.items():
        if not gate["pass"]:
            print(f"硬门禁失败 {name}", file=sys.stderr)
    print(f"{args.out}（{'门禁通过' if passed else '门禁失败'}）")
    return 0 if passed else 1


def _child(stage: str, args: list[str]) -> None:
    payload = sys.stdin.buffer.read()
    with redirect_stdout(sys.stderr):
        result = (_plan(json.loads(payload)) if stage == "__plan"
                  else _verify(payload, args[0], args[1], args[2] if len(args) == 3 else None))
    sys.stdout.buffer.write(canonical_json(result))


if __name__ == "__main__":
    try:
        if sys.argv[1:2] in (["__plan"], ["__verify"]):
            _child(sys.argv[1], sys.argv[2:])
        else:
            sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(f"阶段 {error.cmd[3]} 退出码为 {error.returncode}")
