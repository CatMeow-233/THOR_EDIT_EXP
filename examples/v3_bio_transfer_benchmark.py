#!/usr/bin/env python3
"""运行 V3 双轨合成算法基准，在独立进程中冻结候选并评分。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
import time

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
sys.path.insert(0, str(ROOT))

from examples.v2_followup_benchmark import _parse_seeds, _write_report
from research_rl.algo_suite.benchmark_gates import canonical_json, sha256


TRACKS = {
    "epd_commit": ("exp_epd_commit",),
    "three_interface_crest_icer": ("exp_three_interface", "exp_crest_icer_routing"),
}
DEFAULT_OUT = ROOT / "runs/v3_bio_transfer/results.json"
HISTORICAL_ANCHOR = ROOT / "runs/synthesis_v2/results.json"
ROUTING_TRACK = "three_interface_crest_icer"
PROTECTED = ("runs/se_minimal", "runs/core_algo_suite", "runs/synthesis_v2", "runs/v2_followup",
             "dashboard", "research_rl", "examples", "tests")
DIGEST = re.compile(r"[0-9a-fA-F]{64}")
SEQUENCE_LABELS = ("scenario", "condition", "prefix", "prefix_length", "round", "round_index",
                   "round_id", "step", "episode")
ALTERNATE_LABELS = ("task", "task_id", "name")
ORDERED_METRICS = {"task_acc", "seen_task_acc", "unseen_combo_task_acc"}
V1_RL_PUBLIC_ROLES = {("support", "search", "rl"), ("support", "train", "rl")}
INTERFACE_NAME_MAPPING = {
    "original": ["interface_1_original_head"],
    "fixed_trunk_head": ["interface_2_realigned_head", "p03_readout_only_repair"],
    "separability": ["interface_3_repr_separability"],
    "p03_hidden": ["p03_hidden_repair"],
}


def _module(track: str):
    if track not in TRACKS:
        raise ValueError(f"未知轨道 {track}")
    return import_module(f"research_rl.algo_suite.{track}")


def _source_digests() -> dict:
    directory = ROOT / "research_rl/algo_suite"
    result = {}
    for name in TRACKS:
        try:
            result[name] = sha256((directory / f"{name}.py").read_bytes())
        except OSError as error:
            result[name] = {"error": str(error)}
    return result


def _plan(plan: dict) -> dict:
    module = _module(plan["track"])
    runs = [{"seed": seed, "state": module.plan_seed(seed)} for seed in plan["seeds"]]
    return {"plan": plan, "runs": runs, "pid": os.getpid(), "finished_ns": time.monotonic_ns()}


def _verify(request: dict) -> dict:
    started_ns = time.monotonic_ns()
    snapshot = request["snapshot"].encode()
    if sha256(snapshot) != request["snapshot_sha256"]:
        raise ValueError("冻结候选 SHA256 不一致")
    candidate = json.loads(snapshot)
    plan = candidate["plan"]
    if (sha256(canonical_json(plan)) != request["plan_sha256"]
            or [row["seed"] for row in candidate["runs"]] != plan["seeds"]):
        raise ValueError("冻结候选与计划不一致")
    key = request["key"]
    if not isinstance(key, str) or not key:
        raise ValueError("评分密钥须为非空字符串")
    module = _module(plan["track"])
    runs = [{"seed": row["seed"], "score": module.score_seed(row["seed"], key, row["state"])}
            for row in candidate["runs"]]
    return {"plan": plan, "runs": runs, "pid": os.getpid(), "started_ns": started_ns,
            "finished_ns": time.monotonic_ns(), "plan_sha256": request["plan_sha256"],
            "snapshot_sha256": request["snapshot_sha256"], "evaluation_key_sha256": sha256(key.encode())}


def _stage(stage: str, request: dict) -> tuple[bytes | None, dict]:
    started_ns = time.monotonic_ns()
    try:
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), stage],
                                input=canonical_json(request), env={}, cwd=ROOT, timeout=60,
                                capture_output=True)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return None, {"pass": False, "stage": stage, "error": type(error).__name__, "detail": str(error)}
    exited_ns = time.monotonic_ns()
    gate = {"pass": result.returncode == 0, "stage": stage, "returncode": result.returncode,
            "started_ns": started_ns, "exited_ns": exited_ns,
            "elapsed_seconds": (exited_ns - started_ns) / 1e9}
    if result.stderr:
        gate["stderr_tail"] = result.stderr[-6000:].decode(errors="replace")
    return (result.stdout if gate["pass"] else None), gate


def _score(plan: dict, snapshot: bytes, hashes: dict, frozen_ns: int, training: dict,
           key: str) -> tuple[dict, dict, dict]:
    key_hash = sha256(key.encode())
    candidate = json.loads(snapshot)
    response, scoring = _stage("__verify", {"snapshot": snapshot.decode(), **hashes, "key": key})
    flow = {"pass": False, "training": training, "scoring": scoring, "frozen_ns": frozen_ns,
            **hashes, "evaluation_key_sha256": key_hash,
            "candidate_state_sha256_by_seed": {
                str(row["seed"]): sha256(canonical_json(row["state"])) for row in candidate["runs"]
            }}
    if response is None:
        return candidate, {"runs": []}, flow
    evaluation = json.loads(response)
    flow.update({
        "pass": (
            len({os.getpid(), candidate["pid"], evaluation["pid"]}) == 3
            and training["started_ns"] <= candidate["finished_ns"] <= training["exited_ns"]
            <= frozen_ns <= scoring["started_ns"] <= evaluation["started_ns"]
            <= evaluation["finished_ns"] <= scoring["exited_ns"]
            and candidate["plan"] == evaluation["plan"] == plan
            and [row["seed"] for row in evaluation["runs"]] == plan["seeds"]
            and all(evaluation[name] == digest for name, digest in hashes.items())
            and evaluation["evaluation_key_sha256"] == key_hash
        ),
        "parent_pid": os.getpid(), "training_pid": candidate["pid"], "scoring_pid": evaluation["pid"],
        "training_finished_ns": candidate["finished_ns"], "scoring_started_ns": evaluation["started_ns"],
        "scoring_finished_ns": evaluation["finished_ns"], "scores_sha256": sha256(response),
    })
    return candidate, evaluation, flow


def _record_isolation(track: str, candidate: dict, evaluation: dict) -> dict:
    """审计每轨所有种子的实际账本，按阶段、角色及可选角色组检查内容。"""
    manifests = defaultdict(list)
    id_counts = Counter()
    by_content = defaultdict(list)
    invalid = []
    for phase, field, bundle in (("support", "state", candidate), ("evaluation", "score", evaluation)):
        for run in bundle["runs"]:
            seed = run["seed"]
            payload = run[field]
            records = payload.get("records") if isinstance(payload, dict) else None
            if not isinstance(records, list) or not records:
                invalid.append({"phase": phase, "seed": seed, "reason": "账本为空或格式错误"})
                continue
            for index, record in enumerate(records):
                if not isinstance(record, dict):
                    invalid.append({"phase": phase, "seed": seed, "index": index, "reason": "记录格式错误"})
                    continue
                sample_id = record.get("id")
                role = record.get("role")
                content = record.get("content_sha256")
                input_hash = record.get("input_sha256")
                group = record.get("role_group", record.get("role-group", record.get("group", "")))
                if (not all(isinstance(value, str) and value.strip() for value in (sample_id, role, content))
                        or not DIGEST.fullmatch(content) or not isinstance(group, str)
                        or (input_hash is not None
                            and (not isinstance(input_hash, str) or not DIGEST.fullmatch(input_hash)))):
                    invalid.append({"phase": phase, "seed": seed, "index": index, "reason": "ID、角色或哈希无效"})
                    continue
                content = content.lower()
                id_counts[sample_id] += 1
                manifests[phase, seed, role, group].append((sample_id, content, (input_hash or "").lower()))
                by_content[content].append((phase, seed, role, group, sample_id))
    duplicate_ids = sorted(sample_id for sample_id, count in id_counts.items() if count > 1)
    cross_roles, public_reuse = [], []
    for digest, records in sorted(by_content.items()):
        roles = {(phase, role, group) for phase, _, role, group, _ in records}
        if len(roles) <= 1:
            continue
        evidence = {"content_sha256": digest, "roles": sorted(roles),
                    "records": [{"phase": phase, "seed": seed, "role": role, "role_group": group, "id": sample_id}
                                for phase, seed, role, group, sample_id in sorted(records)]}
        roles_by_seed = {(seed, role) for _, seed, role, _, _ in records}
        public_cross_seed = (
            track == "epd_commit" and roles == V1_RL_PUBLIC_ROLES
            and len(roles_by_seed) == len({seed for _, seed, _, _, _ in records})
            and all(id_counts[sample_id] == 1 for _, _, _, _, sample_id in records)
        )
        (public_reuse if public_cross_seed else cross_roles).append(evidence)
    counts = {phase: sum(len(rows) for key, rows in manifests.items() if key[0] == phase)
              for phase in ("support", "evaluation")}
    return {"pass": all(counts.values()) and not (invalid or duplicate_ids or cross_roles),
            "counts": counts, "invalid_record_count": len(invalid), "invalid_record_examples": invalid[:10],
            "duplicate_id_count": len(duplicate_ids), "duplicate_id_examples": duplicate_ids[:10],
            "cross_role_content_count": len(cross_roles), "cross_role_content_examples": cross_roles[:10],
            "cross_seed_rl_public_support_reuse_count": len(public_reuse),
            "cross_seed_rl_public_support_reuse": public_reuse,
            "roles": [{"phase": phase, "seed": seed, "role": role, "role_group": group,
                       "count": len(rows), "sha256": sha256(canonical_json(sorted(rows)))}
                      for (phase, seed, role, group), rows in sorted(manifests.items())]}


def _sequence_stats(sequences: list[list], index_label: str) -> list:
    groups = defaultdict(list)
    labels = {}
    for sequence in sequences:
        occurrences = Counter()
        for index, row in enumerate(sequence, 1):
            label = {key: row[key] for key in SEQUENCE_LABELS
                     if key in row and type(row[key]) in (str, int)}
            if not label:
                label = {key: row[key] for key in ALTERNATE_LABELS
                         if key in row and type(row[key]) in (str, int)} or {index_label: index}
            identifier = canonical_json(label)
            occurrences[identifier] += 1
            group = (identifier, occurrences[identifier])
            labels[group] = label
            groups[group].append(row)
    return [{**labels[group], **({"occurrence": group[1]} if group[1] > 1 else {}),
             "metrics": _stats(rows, SEQUENCE_LABELS + ALTERNATE_LABELS)}
            for group, rows in groups.items()]


def _stats(rows: list[dict], exclude=()) -> dict:
    summary = {}
    for name in sorted({key for row in rows for key in row} - set(exclude)):
        values = [row[name] for row in rows if row.get(name) is not None]
        if not values:
            continue
        if all(type(value) in (int, float) for value in values):
            summary[name] = {"mean": statistics.mean(values), "std": statistics.pstdev(values),
                             "n": len(values), "values": values}
        elif all(isinstance(value, dict) for value in values):
            nested = _stats(values)
            if nested:
                summary[name] = nested
        elif all(isinstance(value, list) and all(isinstance(item, dict) for item in value) for value in values):
            grouped = _sequence_stats(values, "update" if name == "per_update" else "index")
            if grouped:
                summary[name] = grouped
        elif name in ORDERED_METRICS and all(isinstance(value, list) for value in values):
            grouped = [[{"acc": value} for value in sequence] for sequence in values]
            summary[name] = _sequence_stats(grouped, "task_index")
    return summary


def _summarize(track: str, evaluation: dict, seeds: list[int]) -> tuple[dict, dict]:
    errors = []
    gate_rows = defaultdict(dict)
    runs = {name: [] for name in TRACKS[track]}
    for row in evaluation["runs"]:
        seed, score = row["seed"], row["score"]
        if not isinstance(score, dict):
            errors.append([seed, "评分结果格式错误"])
            continue
        gates = score.get("gates")
        if not isinstance(gates, dict) or not gates:
            errors.append([seed, "缺少算法门禁"])
        else:
            for name, gate in gates.items():
                if not isinstance(gate, dict) or type(gate.get("pass")) is not bool:
                    errors.append([seed, name, "门禁格式错误"])
                else:
                    gate_rows[name][str(seed)] = gate
        for name in runs:
            experiment = score.get(name)
            if not isinstance(experiment, dict):
                errors.append([seed, name, "缺少实验"])
                continue
            methods, protocol = experiment.get("methods"), experiment.get("protocol")
            if (not isinstance(methods, dict) or not methods
                    or any(not isinstance(row, dict) or not row for row in methods.values())
                    or not isinstance(protocol, dict)):
                errors.append([seed, name, "方法、指标或协议格式错误"])
                continue
            runs[name].append({**experiment, "seed": seed})

    experiments = {}
    for name, seed_runs in runs.items():
        if [row["seed"] for row in seed_runs] != seeds:
            errors.append([name, "缺少可用种子结果", [row["seed"] for row in seed_runs]])
        method_rows = defaultdict(list)
        for row in seed_runs:
            for method, metrics in row["methods"].items():
                method_rows[method].append(metrics)
        for method, metrics in method_rows.items():
            if len(metrics) != len(seeds):
                errors.append([name, method, "方法未覆盖全部种子"])
        experiments[name] = {"seed_runs": seed_runs,
                             "methods_summary": {method: _stats(rows) for method, rows in method_rows.items()}}
        if name == "exp_three_interface":
            experiments[name]["protocol"] = {"interface_name_mapping": INTERFACE_NAME_MAPPING}
    checks = {}
    for name, by_seed in sorted(gate_rows.items()):
        missing = [seed for seed in seeds if str(seed) not in by_seed]
        checks[f"algorithm.{name}"] = {"pass": not missing and all(gate["pass"] for gate in by_seed.values()),
                                       "by_seed": by_seed, "missing_seeds": missing}
    checks["report_schema"] = {"pass": not errors, "errors": errors}
    return experiments, checks


def _historical_routing_key() -> tuple[str, dict]:
    archived = HISTORICAL_ANCHOR.read_bytes()
    meta = json.loads(archived)["meta"]
    key = meta["evaluation_replay_key"]
    if not isinstance(key, str) or not key or sha256(key.encode()) != meta["evaluation_key_sha256"]:
        raise ValueError("存档评分密钥摘要不匹配")
    return key, {"historical_report_sha256": sha256(archived), "historical_seeds": meta["seeds"]}


def _historical_anchor_gate(history: dict, seeds: list[int], checks: dict) -> dict:
    expected = [seed for seed in seeds if seed in history.get("historical_seeds", ())]
    native = checks.get(f"{ROUTING_TRACK}.algorithm.historical_anchor_replay", {})
    by_seed = native.get("by_seed", {})
    observed = [seed for seed in seeds if by_seed.get(str(seed), {}).get("archive_count", 0) > 0]
    return {**history, "pass": bool(expected) and observed == expected and native.get("pass") is True,
            "expected_seeds": expected, "replayed_seeds": observed}


def _mean(rows: dict, *path: str) -> float | None:
    for name in path:
        rows = rows.get(name, {})
    return rows.get("mean")


def _epd_conclusions(experiment: dict) -> list[str]:
    methods = experiment["methods_summary"]
    lines = []
    for scope, label, fields in (
        ("edit", "语义编辑", (("mean_new_target_acc", "各轮新目标准确率"),
                            ("final_old_capability_acc", "末轮旧能力准确率"),
                            ("final_history_retention_acc", "末轮历史目标保留率"))),
        ("rl", "块强化学习", (("unseen_ood_acc", "未见组合准确率"), ("old_capability_acc", "旧能力准确率"),
                               ("counterfactual_acc", "反事实准确率"))),
    ):
        details = []
        for method in ("epd_full", "direct_write", "hard_rollback", "soft_kl_scale",
                       "epd_no_accum", "epd_random_release", "epd_no_reset"):
            row = methods.get(method, {}).get(scope, {})
            values = [_mean(row, metric) for metric, _ in fields]
            if any(value is None for value in values):
                continue
            details.append(f"{method}（" + "、".join(f"{value:.2%}" for value in values) + "）")
        if details:
            descriptions = "、".join(label for _, label in fields)
            lines.append(f"EPD 在{label}中的{descriptions}依次为" + "，".join(details) + "。")
    if experiment["seed_runs"]:
        protocol = experiment["seed_runs"][0]["protocol"]
        edit, controller = protocol.get("edit", {}), protocol.get("controller", {})
        if "top_k_by_scope" in controller and "basis_columns" in edit and "editable_blocks" in edit:
            top_k = {scope: "、".join(map(str, sorted({
                row["protocol"]["controller"]["top_k_by_scope"][scope] for row in experiment["seed_runs"]
            }))) for scope in ("edit", "rl")}
            lines.append(f"语义编辑限于 {len(edit['editable_blocks'])} 个块各自的 "
                         f"{len(edit['basis_columns'])} 维固定基，完整 EPD 每次最多释放 {top_k['edit']} 个系数。"
                         f"块强化学习限于支持搜索选中的块，各种子每次释放的坐标数上限为 {top_k['rl']}。"
                         "两种场景各方法匹配梯度与探针预算。成本指标包含残差、掩码和审计字节数，"
                         "所有方法仍计算完整上游候选。")
    return lines


def _interface_conclusions(experiment: dict) -> list[str]:
    methods = experiment["methods_summary"]
    if not methods:
        return []
    lines = []
    for method, row in methods.items():
        names = ("original", "fixed_trunk_head", "separability", "p03_hidden", "unedited_separability")
        old = [_mean(row, name, "old_capability_acc") for name in names]
        target = [_mean(row, name, "merged_task_mean_acc") for name in names]
        if any(value is None for value in (*old, *target)):
            continue
        lines.append(f"{method} 最后一前缀的旧能力准确率在原读出、固定主干新读出、可分性诊断、P03 "
                     f"和未编辑可分性对照下分别为 {old[0]:.2%}、{old[1]:.2%}、{old[2]:.2%}、"
                     f"{old[3]:.2%}、{old[4]:.2%}。原读出、新读出和 P03 的目标准确率分别为 "
                     f"{target[0]:.2%}、{target[1]:.2%}、{target[3]:.2%}。")
    protocol = experiment["seed_runs"][0]["protocol"]
    if all(name in protocol for name in ("p03_fit_parameters_per_arm", "frozen_representation_dims",
                                          "exact_sum_roundoff_sidecar_dims", "repair_support_examples_per_fit")):
        lines.append(f"三接口在 V1 合成线性模型上比较。固定表征保留 {protocol['frozen_representation_dims']} "
                     f"个块贡献和 {protocol['exact_sum_roundoff_sidecar_dims']} 个舍入修正标量。"
                     f"固定主干读出与秩 1 的 P03 各用 {protocol['repair_support_examples_per_fit']} "
                     f"个修复支持样本拟合 {protocol['p03_fit_parameters_per_arm']} 个参数。")
    return lines


def _routing_conclusions(experiment: dict) -> list[str]:
    methods = experiment["methods_summary"]
    rows = []
    for method, row in methods.items():
        false_trigger = _mean(row, "old_false_trigger_rate")
        recall = _mean(row, "correct_route_recall")
        unseen = _mean(row, "unseen_combo_acc")
        if any(value is None for value in (false_trigger, recall, unseen)):
            continue
        collapse = row.get("collapse_count", {}).get("values", [])
        evaluated = row.get("collapse_evaluated_prefixes", {}).get("values", [])
        rows.append(f"{method}（{false_trigger:.2%}、{recall:.2%}、{unseen:.2%}，"
                    f"坍塌 {sum(collapse)}/{sum(evaluated)}）")
    return (["各路由最后一前缀的旧样本误触发率、正确路由召回率和未见组合准确率依次为"
             + "，".join(rows) + "。坍塌计数汇总了实际运行种子的全部前缀。",
             "路由实验复用冻结底座和同一批专家。方法指标记录各前缀的附加参数、"
             "存储字节、拟合样本步数和单批 CPU 推理时间。"] if rows else [])


def _conclusions(experiments: dict, checks: dict) -> list[str]:
    conclusions = [*_epd_conclusions(experiments["exp_epd_commit"]),
                   *_interface_conclusions(experiments["exp_three_interface"]),
                   *_routing_conclusions(experiments["exp_crest_icer_routing"])]
    reuse = checks["epd_commit.record_isolation"]["cross_seed_rl_public_support_reuse_count"]
    if reuse:
        conclusions.append(f"EPD 沿用 V1 的公开块强化学习支持。{reuse} 个内容哈希在不同种子间分别用于搜索和训练，"
                           "各自在每个种子只占一个角色。账本列出了对应记录。")
    failed = [name for name, gate in checks.items() if not gate["pass"]]
    if failed:
        conclusions.append("未通过的工程门禁包括" + "、".join(failed) + "。")
    return conclusions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=_parse_seeds, default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epd-key", "--epd-commit-key", help="显式设置 EPD 评分密钥")
    parser.add_argument("--crest-icer-key", "--three-interface-crest-icer-key", help="显式设置三接口与 CREST/ICER 评分密钥")
    parser.add_argument("--historical-v1-anchors", action="store_true", help="额外重放仓库中存档的 V1 对照")
    args = parser.parse_args(argv)
    explicit = dict(zip(TRACKS, (args.epd_key, args.crest_icer_key), strict=True))
    if any(key == "" for key in explicit.values()):
        parser.error("评分密钥须为非空字符串")
    if args.epd_key is not None and args.epd_key == args.crest_icer_key:
        parser.error("两条轨道的评分密钥须独立")
    if args.historical_v1_anchors and args.crest_icer_key is not None:
        parser.error("历史对照重放已指定路由评分密钥")
    if any(args.out.resolve().is_relative_to((ROOT / name).resolve()) for name in PROTECTED):
        parser.error("输出路径属于受保护目录")

    started = time.monotonic()
    initial_sources = _source_digests()
    plans = {track: {"track": track, "seeds": args.seeds} for track in TRACKS}
    candidates = {track: _stage("__plan", plan) for track, plan in plans.items()}
    frozen = {track: {"snapshot_sha256": sha256(snapshot), "plan_sha256": sha256(canonical_json(plans[track]))}
              for track, (snapshot, _) in candidates.items() if snapshot is not None}
    frozen_ns = time.monotonic_ns()
    history = {}
    modes = {track: "explicit" if key is not None else "fresh" for track, key in explicit.items()}
    if args.historical_v1_anchors:
        try:
            explicit[ROUTING_TRACK], history = _historical_routing_key()
        except (OSError, ValueError, KeyError, TypeError) as error:
            history = {"error": str(error)}
        else:
            modes[ROUTING_TRACK] = "historical"
    keys = {track: explicit[track] if explicit[track] is not None else secrets.token_hex(32) for track in TRACKS}
    key_meta = {track: {"mode": modes[track],
                        "evaluation_replay_key": key, "evaluation_key_sha256": sha256(key.encode())}
                for track, key in keys.items()}
    checks = {
        "track_key_separation": {"pass": len(set(keys.values())) == len(TRACKS)},
        "candidate_freeze_barrier": {
            "pass": len(frozen) == len(TRACKS)
            and all(gate["exited_ns"] <= frozen_ns for _, gate in candidates.values()),
            "frozen_ns": frozen_ns,
            "training_exit_ns_by_track": {track: gate.get("exited_ns") for track, (_, gate) in candidates.items()},
            "digests_by_track": frozen,
        },
    }
    experiments = {}
    for track, (snapshot, training) in candidates.items():
        candidate, evaluation = {"runs": []}, {"runs": []}
        flow = {"pass": False, "training": training, "frozen_ns": frozen_ns}
        if snapshot is not None:
            candidate, evaluation, flow = _score(plans[track], snapshot, frozen[track], frozen_ns, training, keys[track])
        checks[f"{track}.scoring_data_flow"] = flow
        checks[f"{track}.record_isolation"] = _record_isolation(track, candidate, evaluation)
        results, module_checks = _summarize(track, evaluation, args.seeds)
        experiments.update(results)
        checks.update({f"{track}.{name}": gate for name, gate in module_checks.items()})
    if args.historical_v1_anchors:
        checks["historical_v1_anchors"] = _historical_anchor_gate(history, args.seeds, checks)
    final_sources = _source_digests()
    checks["algorithm_source_stability"] = {
        "pass": initial_sources == final_sources and all(isinstance(item, str) for item in final_sources.values()),
        "before_training": initial_sources, "after_scoring": final_sources,
    }
    passed = all(gate["pass"] for gate in checks.values())
    report = {
        "meta": {"schema_version": 3, "seeds": args.seeds, "evaluation_keys": key_meta,
                 "standard_deviation": "跨种子总体标准差", "timestamp": datetime.now(timezone.utc).isoformat(),
                 "python_executable": sys.executable, "python_version": platform.python_version(),
                 "platform": platform.platform(), "elapsed_seconds": time.monotonic() - started},
        "gates": {"all_pass": passed, "checks": checks},
        **experiments,
        "conclusions": _conclusions(experiments, checks),
        "unverified_items": [
            {"path": "model_scale", "status": "NOT_TESTED", "reason": "大模型、长序列和真实任务上的迁移与保留。"},
            {"path": "epd_sparse_compute", "status": "NOT_TESTED", "reason": "稀疏释放在实际稀疏内核上的计算和内存收益。"},
            {"path": "deployment_cost", "status": "NOT_TESTED", "reason": "GPU 吞吐、峰值内存和动态路由的端到端开销。"},
        ],
    }
    _write_report(args.out, report)
    for name, gate in checks.items():
        if not gate["pass"]:
            print(f"门禁失败 {name}", file=sys.stderr)
    print(f"{args.out}（{'门禁通过' if passed else '门禁失败'}）")
    return 0 if passed else 1


if __name__ == "__main__":
    if sys.argv[1:] in (["__plan"], ["__verify"]):
        request = json.load(sys.stdin.buffer)
        with redirect_stdout(sys.stderr):
            result = _plan(request) if sys.argv[1] == "__plan" else _verify(request)
        sys.stdout.buffer.write(canonical_json(result))
    else:
        sys.exit(main())
