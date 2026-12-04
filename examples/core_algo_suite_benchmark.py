#!/usr/bin/env python3
"""Run four offline research benchmarks and write one audited JSON report."""

from __future__ import annotations

import argparse
import json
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
from importlib import import_module
from pathlib import Path

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.algo_suite.benchmark_gates import canonical_json, check_record_isolation, sha256  # noqa: E402

EXPERIMENTS = {
    "editing": ("exp_weight_search", "exp_safe_synthesis"),
    "block_rl": ("exp_block_rl",),
    "matmul": ("exp_matmul_speed",),
}
SEALED_MODULES = ("editing", "block_rl")
UNVERIFIED_STATUSES = {"unsupported", "not_tested", "unavailable", "skipped"}


def _module(name: str):
    return import_module(f"research_rl.algo_suite.{name}")


def _train(plan: dict) -> dict:
    planners = {name: getattr(_module(name), f"plan_{name}") for name in SEALED_MODULES}
    runs = [
        {"seed": seed, "modules": {name: fn(seed, quick=plan["quick"]) for name, fn in planners.items()}}
        for seed in plan["seeds"]
    ]
    return {"plan": plan, "runs": runs, "pid": os.getpid(), "completed_ns": time.monotonic_ns()}


def _verify(snapshot: bytes, snapshot_sha: str, plan_sha: str, replay_key: str | None) -> dict:
    started_ns = time.monotonic_ns()
    if sha256(snapshot) != snapshot_sha:
        raise ValueError("Verifier received different candidate bytes")
    bundle = json.loads(snapshot)
    plan = bundle["plan"]
    if sha256(canonical_json(plan)) != plan_sha:
        raise ValueError("Verifier received a different plan")
    key = secrets.token_hex(32) if replay_key is None else replay_key
    scorers = {name: getattr(_module(name), f"score_{name}") for name in SEALED_MODULES}
    runs = []
    for seed, row in zip(plan["seeds"], bundle["runs"], strict=True):
        if row["seed"] != seed or set(row["modules"]) != set(scorers):
            raise ValueError("Candidate bundle does not cover the frozen plan")
        modules = {
            name: fn(seed, key, row["modules"][name], quick=plan["quick"])
            for name, fn in scorers.items()
        }
        runs.append({"seed": seed, "modules": modules})
    return {
        "runs": runs, "pid": os.getpid(), "started_ns": started_ns, "completed_ns": time.monotonic_ns(),
        "evaluation_replay_key": key, "snapshot_sha256": snapshot_sha, "plan_sha256": plan_sha,
    }


def _matmul(plan: dict) -> list:
    run_matmul = _module("matmul").run_matmul
    return [
        {"seed": seed, "modules": {"matmul": run_matmul(seed, quick=plan["quick"])}}
        for seed in plan["seeds"]
    ]


def _run_stage(stage: str, payload: bytes, output: Path, env: dict, *args: str) -> bytes:
    with output.open("wb") as stream:
        subprocess.run([sys.executable, "-B", str(SCRIPT), stage, *args], input=payload, stdout=stream,
                       env=env, check=True)
    return output.read_bytes()


def _child_environment(replay_key: str | None) -> dict:
    return {
        name: value for name, value in os.environ.items()
        if name.upper() not in {"EVALUATION_KEY", "EVALUATION_REPLAY_KEY"}
        and (replay_key is None or replay_key not in value and replay_key not in name)
    }


def _score_sealed(plan: dict, replay_key: str | None, workspace: Path, env: dict) -> tuple[dict, dict, dict]:
    plan_bytes = canonical_json(plan)
    snapshot = _run_stage("__train", plan_bytes, workspace / "candidates.json", env)
    train_exited_ns = time.monotonic_ns()
    snapshot_sha = sha256(snapshot)
    plan_sha = sha256(plan_bytes)
    frozen_ns = time.monotonic_ns()
    verifier_args = (snapshot_sha, plan_sha) if replay_key is None else (snapshot_sha, plan_sha, replay_key)
    score_bytes = _run_stage("__verify", snapshot, workspace / "scores.json", env, *verifier_args)
    verify_exited_ns = time.monotonic_ns()
    scores, candidates = json.loads(score_bytes), json.loads(snapshot)

    ledgers = []
    for phase, artifact in (("support", candidates), ("evaluation", scores)):
        for seed, row in zip(plan["seeds"], artifact["runs"], strict=True):
            if row["seed"] != seed or set(row["modules"]) != set(SEALED_MODULES):
                raise ValueError(f"{phase} results do not cover the frozen plan")
            for name, module in row["modules"].items():
                ledgers.append((phase, name, seed, module.get("records")))
    isolation = check_record_isolation(ledgers)
    used_key = scores["evaluation_replay_key"]
    flow = {
        "pass": (
            len({candidates["pid"], scores["pid"], os.getpid()}) == 3
            and candidates["completed_ns"] <= train_exited_ns <= frozen_ns <= scores["started_ns"]
            <= scores["completed_ns"] <= verify_exited_ns
            and candidates["plan"] == plan and scores["plan_sha256"] == plan_sha
            and scores["snapshot_sha256"] == snapshot_sha
            and bool(used_key) and (replay_key is None or used_key == replay_key)
        ),
        "training_pid": candidates["pid"], "verifier_pid": scores["pid"], "parent_pid": os.getpid(),
        "training_exited_ns": train_exited_ns, "frozen_ns": frozen_ns,
        "verification_started_ns": scores["started_ns"], "verification_exited_ns": verify_exited_ns,
        "plan_sha256": plan_sha, "snapshot_sha256": snapshot_sha, "scores_sha256": sha256(score_bytes),
        "evaluation_records_sha256": isolation["evaluation"]["sha256"],
    }
    meta = {
        "evaluation_mode": "fresh" if replay_key is None else "replay",
        "evaluation_replay_key": used_key,
        "evaluation_key_sha256": sha256(used_key.encode()),
    }
    return scores, {"scoring_data_flow": flow, "record_isolation": isolation}, meta


def _numeric_stats(rows: list) -> dict:
    """Aggregate numeric leaves of metric dictionaries across available seeds."""
    summary = {}
    for key in sorted({key for row in rows for key in row}):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values and all(isinstance(value, dict) for value in values):
            summary[key] = _numeric_stats(values)
        elif all(isinstance(value, (int, float)) for value in values):
            summary[key] = {
                "mean": statistics.fmean(values) if values else None,
                "std": statistics.pstdev(values) if values else None,
                "n": len(values),
            }
    return summary


def _seed_run(experiment: dict, seed: int) -> dict:
    if "methods" in experiment:
        return {**experiment, "seed": seed}
    # Matrix metrics are independent for each shape, even when the method name matches.
    methods: dict[str, dict] = defaultdict(dict)
    shapes = {}
    for shape, result in experiment["shapes"].items():
        shapes[shape] = {key: value for key, value in result.items() if key != "methods"}
        for method, metrics in result["methods"].items():
            methods[method][shape] = metrics
    protocol = {key: value for key, value in experiment.items() if key not in {"seed", "shapes"}}
    return {"seed": seed, "methods": dict(methods), "protocol": {**protocol, "shapes": shapes}}


def _summarize(sealed: list, matrix: list, seeds: list[int], checks: dict) -> dict:
    experiments: dict[str, list] = defaultdict(list)
    module_gates: dict[str, dict] = defaultdict(dict)
    for run in (*sealed, *matrix):
        seed = run["seed"]
        for module, result in run["modules"].items():
            for experiment in EXPERIMENTS[module]:
                experiments[experiment].append(_seed_run(result[experiment], seed))
            gates = result["gates"]
            if not isinstance(gates, dict) or not gates:
                raise ValueError(f"{module}, seed {seed}: expected module gate evidence")
            for name, gate in gates.items():
                if not isinstance(gate, dict) or type(gate.get("pass")) is not bool:
                    raise ValueError(f"{module}.{name}, seed {seed}: expected a boolean gate verdict")
                module_gates[f"{module}.{name}"][str(seed)] = gate
    for name, evidence in sorted(module_gates.items()):
        missing = [seed for seed in seeds if str(seed) not in evidence]
        checks[name] = {"pass": not missing and all(gate["pass"] for gate in evidence.values()),
                        "by_seed": evidence, "missing_seeds": missing}
    report = {}
    for experiment, runs in experiments.items():
        if [run["seed"] for run in runs] != seeds:
            raise ValueError(f"{experiment}: missing seed results")
        methods: dict[str, list] = defaultdict(list)
        for run in runs:
            for name, metrics in run["methods"].items():
                methods[name].append(metrics)
        report[experiment] = {"seed_runs": runs, "methods": {name: _numeric_stats(rows) for name, rows in methods.items()}}
    return report


def _unverified(value, path: str = ""):
    if isinstance(value, dict):
        status = value.get("status")
        if isinstance(status, str) and status.lower() in UNVERIFIED_STATUSES:
            yield {"path": path, "status": status, "reason": value.get("reason")}
            return
        for key, item in value.items():
            yield from _unverified(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _unverified(item, f"{path}/{index}")


def _tradeoffs(experiments: dict, seed_count: int):
    comparisons = (
        ("exp_weight_search", "pareto_safe_search", "target_grad_topk",
         ("new_target_acc", "old_capability_acc")),
        ("exp_weight_search", "vocab_semantic_retriever", "target_grad_topk", ("paraphrase_unseen_acc",)),
        ("exp_safe_synthesis", "protected_subspace_failure", "naive_sum",
         ("merged_task_mean_acc", "old_capability_acc", "logit_kl", "collapse_rate")),
        ("exp_safe_synthesis", "block_routed_synthesis", "protected_subspace_failure",
         ("merged_task_mean_acc", "old_capability_acc", "logit_kl", "collapse_rate")),
        ("exp_block_rl", "block_rl_anti_overfit", "block_rl_searched",
         ("unseen_ood_acc", "no_scaffold_acc", "counterfactual_acc", "old_capability_acc", "overfit_gap")),
        ("exp_block_rl", "block_rl_anti_overfit", "vanilla_full_rl",
         ("unseen_ood_acc", "no_scaffold_acc", "counterfactual_acc", "old_capability_acc")),
    )
    for experiment, candidate, baseline, fields in comparisons:
        methods = experiments[experiment]["methods"]
        values = []
        for field in fields:
            current = methods.get(candidate, {}).get(field, {})
            reference = methods.get(baseline, {}).get(field, {})
            if current.get("n") == reference.get("n") == seed_count:
                a, b = current["mean"], reference["mean"]
                values.append(f"{field} 为 {a:.4g} 对 {b:.4g}（差 {a - b:+.4g}）")
        if values:
            yield f"{experiment} 的 {candidate} 对 {baseline}，" + "，".join(values) + "。"


def _conclusions(experiments: dict, checks: dict, seed_count: int) -> list[str]:
    conclusions = []
    failed = [name for name, evidence in checks.items() if not evidence["pass"]]
    if failed:
        conclusions.append("门禁失败：" + "、".join(failed) + "。")
    conclusions.extend(_tradeoffs(experiments, seed_count))
    observed: dict[tuple, list] = defaultdict(list)
    for run in experiments["exp_matmul_speed"]["seed_runs"]:
        for method, metrics in run["methods"].items():
            cases = metrics.items() if all(isinstance(row, dict) for row in metrics.values()) else (
                ("当前形状", metrics),
            )
            for shape, row in cases:
                ratio = row.get("speedup")
                baseline = row.get("speedup_baseline")
                if ratio is not None and baseline and method != baseline:
                    observed[shape, baseline].append((ratio, method, run["seed"]))
    for (shape, baseline), values in sorted(observed.items()):
        low, high = min(values), max(values)
        slower = sum(ratio < 1 for ratio, _, _ in values)
        conclusions.append(f"矩阵 {shape} 相对 {baseline} 的实测比值为 {low[0]:.3g} 至 {high[0]:.3g}，"
                           f"最低为 {low[1]}（种子 {low[2]}），最高为 {high[1]}（种子 {high[2]}）。"
                           f"{len(values)} 项方法与种子比较中有 {slower} 项慢于基线。")
    synth_protocol = experiments["exp_safe_synthesis"]["seed_runs"][0]["protocol"]
    if thresholds := synth_protocol.get("collapse_thresholds"):
        drop = thresholds["old_capability_drop_gte"] * 100
        kl = thresholds["logit_kl_gte"]
        conclusions.append(f"合成的坍塌率按累积前缀计数，每个前缀在旧能力准确率下降至少 {drop:g} 个百分点"
                           f"或 logit KL 至少 {kl:g} 时判为坍塌。")
    conclusions.extend((
        "保护投影只约束已选坐标上的写入方向，旧能力准确率和 logit KL 仍须用封存样本独立测量。",
        "权重寻址和合成使用人工别名与线性合成模型，检索评估覆盖已知概念的新搭配；分块强化学习评估覆盖所列三步模板及其反事实。",
        "矩阵计时适用范围限于报告所列设备、形状、精度和计时协议。",
        "稀疏加速比只比较预打包的 25% 激活块与同掩码的 MLX FP16 稠密基线，掩码相同且矩阵输出经过等价性验证。",
    ))
    return conclusions


def _write_report(path: Path, report: dict) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(seed) for seed in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integer seeds") from error
    if len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("seeds must be distinct")
    return seeds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=_parse_seeds, default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/core_algo_suite/results.json")
    parser.add_argument("--quick", action="store_true", help="run smoke-size experiments")
    parser.add_argument("--evaluation-replay-key", help="pass a replay key only to the verifier after freezing")
    args = parser.parse_args(argv)
    if args.evaluation_replay_key == "":
        parser.error("--evaluation-replay-key must be nonempty")

    started = time.monotonic()
    plan = {"seeds": args.seeds, "quick": args.quick}
    env = _child_environment(args.evaluation_replay_key)
    with tempfile.TemporaryDirectory(prefix="core-algo-suite-") as directory:
        workspace = Path(directory)
        scores, checks, seal_meta = _score_sealed(plan, args.evaluation_replay_key, workspace, env)
        matrix_started_ns = time.monotonic_ns()
        matrix = json.loads(_run_stage("__matmul", canonical_json(plan), workspace / "matrix.json", env))
        matrix_completed_ns = time.monotonic_ns()
    experiments = _summarize(scores["runs"], matrix, args.seeds, checks)
    passed = all(gate["pass"] for gate in checks.values())
    report = {
        "meta": {
            "schema_version": 1, **plan, **seal_meta, "timestamp": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(), "platform": platform.platform(),
            "elapsed_seconds": time.monotonic() - started, "matrix_stage_started_ns": matrix_started_ns,
            "matrix_stage_completed_ns": matrix_completed_ns,
            "standard_deviation": "population, across available seed results",
        },
        "gates": {"all_pass": passed, "checks": checks},
        **experiments,
        "conclusions": _conclusions(experiments, checks, len(args.seeds)),
        "unverified_items": [
            {"path": "cuda", "status": "NOT_TESTED", "reason": "真实 RTX 5090 上的 CUDA BF16、FP8、torch.compile 和 GPU 训练步尚无实测。"},
            {"path": "dynamic_sparse_routing", "status": "NOT_TESTED", "reason": "固定预打包以外的动态路由、索引、收集及散布开销尚无实测。"},
            {"path": "large_models", "status": "NOT_TESTED", "reason": "真实大模型的权重修改、合成、分块强化学习和端到端推理尚无实测。"},
            *_unverified(experiments),
        ],
    }
    _write_report(args.out, report)
    for name, gate in checks.items():
        if not gate["pass"]:
            print(f"Gate failed: {name}", file=sys.stderr)
    print(f"{args.out} ({'gates passed' if passed else 'gates failed'})")
    return 0 if passed else 1


def _child_main(stage: str, args: list[str]) -> None:
    payload = sys.stdin.buffer.read()
    with redirect_stdout(sys.stderr):
        if stage == "__train":
            result = _train(json.loads(payload))
        elif stage == "__verify":
            result = _verify(payload, args[0], args[1], args[2] if len(args) == 3 else None)
        else:
            result = _matmul(json.loads(payload))
    sys.stdout.buffer.write(canonical_json(result))


if __name__ == "__main__":
    if sys.argv[1:2] in (["__train"], ["__verify"], ["__matmul"]):
        _child_main(sys.argv[1], sys.argv[2:])
    else:
        try:
            sys.exit(main())
        except subprocess.CalledProcessError as error:
            sys.exit(f"{error.cmd[3]} subprocess exited with status {error.returncode}")
