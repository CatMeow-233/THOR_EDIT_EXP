#!/usr/bin/env python3
"""核对 Qwen 优化器正式归档的名称、学习证据与计时边界。"""

import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import mean, median
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FORMAL_RESULT = ROOT / "runs/real_opt_watchdog/results.json"
FORMAL_SHA256 = "28b73cbb172a2d56c308d6e0f7102f8caff8138576a6b92e495fb1a9e4c61cff"
NAMES = {
    "adamw_ref": "AdamW",
    "adafactor_autoclip": "Adafactor+AutoClip",
    "tri_hybrid_opt": "TriHybridOpt",
    "tri_hybrid_opt_v2": "AdafactorAutoClipV2",
}
TIMED_EVENTS = ("synchronize", "forward_backward", "optimizer_audit", "snapshot", "adapter_hash", "synchronize")


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def verify_events(events, detailed_steps):
    for attempt, actual in events.items():
        expected = [(name, {"details": attempt in detailed_steps, "optional_update_evidence": False}
                     if name == "optimizer_audit" else {})
                    for name in TIMED_EVENTS]
        require(actual == expected, f"第 {attempt} 步计时边界事件不一致，实际 {actual!r}")


@contextmanager
def trace_training_events(events):
    """Observe the existing training path without changing its timed operations."""
    from research_rl.real_opt_watchdog import training

    active_attempt = None
    original_scope = training.RootForwardLedger.train_attempt

    @contextmanager
    def scope(ledger, attempt):
        nonlocal active_attempt
        require(active_attempt is None and attempt not in events, "重复或嵌套的训练计时段")
        active_attempt = attempt
        events[attempt] = []
        try:
            with original_scope(ledger, attempt):
                yield
        finally:
            active_attempt = None

    def wrap(original, name):
        def observed(*args, **kwargs):
            if active_attempt is not None:
                info = {}
                if name == "optimizer_audit":
                    info = {"details": kwargs["include_details"], "optional_update_evidence":
                            getattr(args[0], "record_update_evidence", False)}
                events[active_attempt].append((name, info))
            return original(*args, **kwargs)
        return observed

    targets = {"synchronize": "synchronize", "loss_backward": "forward_backward",
               "audited_optimizer_step": "optimizer_audit", "copy_parameters": "snapshot",
               "adapter_digest": "adapter_hash"}
    with ExitStack() as stack:
        stack.enter_context(patch.object(training.RootForwardLedger, "train_attempt", scope))
        for attribute, name in targets.items():
            stack.enter_context(patch.object(training, attribute, wrap(getattr(training, attribute), name)))
        yield


def learning_evidence(steps):
    evidence = []
    for row in steps:
        gradients = row["applied_gradient_by_factor"]
        displacements = row["displacement_l2_beyond_wd_by_factor"]
        for values in (gradients, displacements):
            require(set(values) == {"a", "b"} and all(isfinite(value) and value >= 0 for value in values.values()),
                    "LoRA 梯度或位移证据缺失")
        evidence.append({"attempt": row["attempt"], "batch": row["batch"],
                         "applied_gradient_l2": gradients, "displacement_l2_beyond_weight_decay": displacements})
    positive = {factor: sum(row["applied_gradient_l2"][factor] > 0 and
                            row["displacement_l2_beyond_weight_decay"][factor] > 0 for row in evidence)
                for factor in ("a", "b")}
    require(all(positive.values()), "A、B 均须在某个同一步有非零梯度和扣除权重衰减后的位移")
    return {"positive_steps_both_measurements": positive, "first_two_steps": evidence[:2]}


def summarize_frozen(report, result):
    protocol = report["protocol"]
    attempts = protocol["attempts"]
    checkpoints = (protocol["quarter_attempt"], attempts)
    comparisons = []
    for seed in report["by_seed"]:
        expected_batches = None
        for method, name in NAMES.items():
            arm = seed["optimizer"][method]
            steps = arm["steps"]
            timing = arm["training_root_budget"]["training"]
            require([row["attempt"] for row in steps] == list(range(1, attempts + 1)), "正式轨迹不连续")
            require(all(row["adapter_sha256"] for row in steps), "某个已计时步骤缺少 LoRA SHA")
            require(tuple(row["attempt"] for row in steps if "allocations" in row["optimizer_state"])
                    == checkpoints, "优化器存储详细审计步骤不一致")
            require(all((clock["elapsed_seconds"], clock["forwards"], clock["completed"]) ==
                        (step["elapsed_seconds"], 1, True) for clock, step in zip(timing, steps, strict=True)),
                    "计时与根前向账本不一致")
            require(median(row["elapsed_seconds"] for row in timing) == arm["p50_step_seconds"], "p50 复算不符")
            batches = [row["batch"] for row in steps]
            if expected_batches is None:
                expected_batches = batches
            require(batches == expected_batches, "四臂的真实训练批次不同")
            comparisons.append({"seed": seed["seed"], "method_key": method, "display_name": name,
                                "optimizer_class": arm["optimizer_class"],
                                "timed_steps_with_adapter_sha256": len(steps), "detailed_storage_audit_steps": checkpoints,
                                **learning_evidence(steps)})
    named_rows = [dict(row, display_name=NAMES[row["method"]]) for row in report["optimizer_table"]]
    return {"formal_result": str(result), "formal_sha256": FORMAL_SHA256, "optimizer_display_names": NAMES,
            "v2_identity": "从 Adafactor+AutoClip 的 RMS 相对步幅出发，增加早期短窗和平滑趋势修正。TriHybridOpt 单独列示。",
            "optimizer_table": named_rows, "formal_learning_and_timing_evidence": comparisons,
            "watchdog_checkpoint_selection": "可信训练批上最低已观察损失所对应的更新前权重和优化器状态。",
            "timing_scope": "含每步训练前后同步、梯度与冻结核查、优化器存储审计、LoRA 复制和 SHA，以及扣除权重衰减后的位移。按第 21、84 步记录详细存储。",
            "optimizer_algorithm_sync": "优化器自身依算法执行 norm().item() 等同步操作。正式运行关闭各法的可选逐参数更新证据。",
            "watchdog_timing_scope": "训练墙钟包含实际复制完整检查点、拒收时恢复及同步。另列预算外留出复算。",
            "watchdog_table": report["watchdog_table"], "watchdog_conclusions": report["conclusions"]}


def repeat_real_batch(report, coord_dir):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
    from research_rl.blackbox_tlc_nsr.real_tasks import build_tasks
    from research_rl.real_opt_watchdog.guards import MODEL_LOCK, accepted_history, file_lock, source_snapshot
    from research_rl.real_opt_watchdog import training

    source_seal = report["meta"]["source_sha256"]
    require(source_snapshot() == source_seal, "正式源码摘要不一致")
    protocol = report["protocol"]
    seed = report["by_seed"][0]
    model_path = report["models"][0]["snapshot"]
    first_batch = seed["optimizer"]["adamw_ref"]["steps"][0]["batch"]
    cases = build_tasks(quick=False)
    by_id = {task.id: task for name in ("train_a", "train_b") for task in cases[name]}
    results = []
    with file_lock(MODEL_LOCK) as lock:
        history, _ = accepted_history(coord_dir)
        require(history == report["meta"]["predecessor_17_sha256"], "17 份历史摘要不一致")
        runtime = QwenRuntime.load(model_path, "mps", dtype="float32", top_blocks=protocol["top_blocks"])
        matched_files = runtime.identity["files"] == report["models"][0]["files"]
        require(matched_files, "诊断所加载的本地权重快照与正式快照不同")
        batch = training.encode(runtime, [by_id[id_] for id_ in first_batch["ids"]])
        require(training.batch_info(batch) == first_batch, "正式首批 token 摘要复现失败")
        for method, name in NAMES.items():
            options = seed["optimizer"][method]
            events = {}
            with trace_training_events(events):
                arm = training.train(runtime, method, options["lr"], (batch, batch), training.Pressure("clean"),
                                     adapter_seed=seed["adapter_seed"], rank=protocol["lora_rank"],
                                     alpha=protocol["lora_alpha"], weight_decay=options["weight_decay"],
                                     capture_every=True, audit=True).report
            verify_events(events, {2})
            require(set(events) == {1, 2}, "重复批次诊断缺少实际步骤")
            require(arm["start_adapter_sha256"] == options["start_adapter_sha256"], "诊断和正式 LoRA 起点不同")
            require(all(step["batch"] == first_batch for step in arm["steps"]), "诊断训练批次变化")
            results.append({"method_key": method, "display_name": name, "timed_events": events,
                            "root_calls": arm["training_root_budget"]["totals"]["training"],
                            **learning_evidence(arm["steps"])})
        frozen = runtime.assert_pristine(deep=True)
    require(source_snapshot() == source_seal, "诊断过程中正式源码摘要变化")
    return {"device": str(runtime.device), "dtype": str(runtime.dtype), "shared_batch": first_batch,
            "model_files_match_formal": matched_files, "native_frozen": frozen, "model_lock": lock,
            "by_method": results}


def as_markdown(audit):
    lines = ["# Qwen 优化器正式结果名称与计时复核", "",
             f"正式文件 SHA-256 为 `{audit['formal_sha256']}`。", "", audit["v2_identity"], "",
             "| 优化器 | 正式内部键 | 种子 | 第 21 步 NLL | 第 84 步 NLL | 同步 p50（毫秒） |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in audit["optimizer_table"]:
        lines.append(f"| {row['display_name']} | `{row['method']}` | {row['seed']} | {row['quarter_nll']:.5f} | "
                     f"{row['final_nll']:.5f} | {1000 * row['p50_step_seconds']:.1f} |")
    lines.extend(("", audit["timing_scope"], audit["optimizer_algorithm_sync"], "",
                  audit["watchdog_checkpoint_selection"], audit["watchdog_timing_scope"]))
    lines.extend(("", "| 看门狗工况 | 等尝试 ΔNLL | 等墙钟 ΔNLL | 实际终点 ΔNLL |",
                  "| --- | --- | --- | --- |"))
    for scenario, label in (("clean", "清洁"), ("spike", "尖峰"), ("persistent", "持续退化")):
        rows = [row for row in audit["watchdog_table"] if row["scenario"] == scenario]
        deltas = []
        for scope in ("equal_attempts", "equal_wall", "full_budget_endpoint"):
            values = [row["comparisons"][scope]["nll"] for row in rows]
            deltas.append(f"{mean(guarded - bare for bare, guarded in values):+.5f}")
        lines.append(f"| {label} | " + " | ".join(deltas) + " |")
    lines.extend(("", "ΔNLL 为三个正式种子的留出成绩之差，按看门狗减裸臂计算。",
                  "下列同批诊断只计数实际操作，正式 p50 来自封存训练轨迹。"))
    for row in audit.get("repeated_real_batch", {}).get("by_method", ()):
        second = row["first_two_steps"][1]
        g = second["applied_gradient_l2"]
        d = second["displacement_l2_beyond_weight_decay"]
        lines.extend(("", f"{row['display_name']} 同批第 2 步，A、B 梯度 L2 为 {g['a']:.8g}、{g['b']:.8g}，"
                      f"扣除权重衰减后的位移 L2 为 {d['a']:.8g}、{d['b']:.8g}。"))
    return "\n".join(lines) + "\n"


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--result", type=Path, default=FORMAL_RESULT)
    cli.add_argument("--coord-dir", type=Path, help="用于独占真实设备的可信前序验收目录")
    cli.add_argument("--repeat-real-batch", action="store_true", help="对正式首批重复两次真实 MPS 更新")
    cli.add_argument("--json-out", type=Path)
    cli.add_argument("--table-out", type=Path)
    args = cli.parse_args(argv)
    if args.repeat_real_batch and args.coord_dir is None:
        cli.error("真实同批诊断须提供 --coord-dir")
    source = args.result.read_bytes()
    require(sha256(source).hexdigest() == FORMAL_SHA256, "正式结果 SHA-256 不一致")
    report = json.loads(source)
    audit = summarize_frozen(report, args.result.resolve())
    if args.repeat_real_batch:
        audit["repeated_real_batch"] = repeat_real_batch(report, args.coord_dir)
        require(sha256(args.result.read_bytes()).hexdigest() == FORMAL_SHA256, "诊断期间正式文件变化")
    payload = json.dumps(audit, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.json_out is None:
        print(payload, end="")
    else:
        with args.json_out.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    if args.table_out is not None:
        with args.table_out.open("x", encoding="utf-8") as stream:
            stream.write(as_markdown(audit))


if __name__ == "__main__":
    main()
