"""ROTE timing controls on the shared TLC four-task classification experiment."""

from __future__ import annotations

from math import isclose, log2
from statistics import fmean, median
from time import perf_counter

import torch
from torch import nn

from research_rl.forward_only.guards import AuditViolation, check_partition_disjoint, fingerprint_tree
from research_rl.tlc_rote_sparc.rote_router import RoteRouter, RouterStepState


_DEVELOPMENT_SEED = 104729
_PERIODS = (4, 8, 16)
_ROUTER_LR = 0.24
_SCENES = {"pure_soft": ("overlap", "soft"), "crest_margin": ("overlap", "crest")}
_PRESSURE_BIAS = 1.5
_PRESSURE_THRESHOLD = 0.55


def _config(method: str, T: int) -> dict:
    return {
        "method": method,
        "T": T,
        "lr": _ROUTER_LR,
        "ema": (T - 1) / (T + 1) if method == "ema" else 0.0,
    }


def audit_router_updates() -> dict:
    """Run analytical controls and a single-bit write through the production step path."""
    arithmetic = {}
    configs = [_config("timescale", T) for T in (1, *_PERIODS)]
    configs += [_config(method, T) for T in _PERIODS for method in ("scaled_lr", "ema")]
    for config in configs:
        method, period = config["method"], config["T"]
        lr, decay = 0.25, config["ema"]
        with torch.random.fork_rng(devices=[]):
            linear = nn.Linear(2, 1, bias=False, dtype=torch.float32)
        with torch.no_grad():
            linear.weight.copy_(torch.tensor([[0.75, -0.5]]))
        expected = linear.weight.detach().clone()
        window, average = [], torch.zeros_like(expected)
        state = RouterStepState(linear, **{**config, "lr": lr})
        steps = 2 * period + 3
        max_error = 0.0
        cleared = True
        for tick in range(1, steps + 1):
            gradient = torch.tensor([[tick / 64, -((tick % 7) + 1) / 32]])
            (linear.weight * gradient).sum().backward()
            row = state.step(tick)
            if method == "timescale":
                window.append(gradient)
                if tick % period == 0:
                    expected -= lr * torch.cat(window).mean(dim=0)
                    window.clear()
            elif method == "scaled_lr":
                expected -= lr * gradient / period
            else:
                average = decay * average + (1 - decay) * gradient
                expected -= (lr / period) * average / (1 - decay**tick)
            max_error = max(max_error, (linear.weight.detach() - expected).abs().max().item())
            cleared = cleared and linear.weight.grad is None

        commits = [row["step"] for row in state.audit if row["commit"]]
        commit_stride = period if method == "timescale" else 1
        expected_commits = list(range(commit_stride, steps + 1, commit_stride))
        arithmetic[f"{method}_T{period}"] = {
            "steps": steps,
            "commits": commits,
            "expected_commits": expected_commits,
            "pending_after_final_step": state.pending,
            "actual_buffer_bytes": state.buffer_bytes,
            "max_abs_error": max_error,
            "grads_cleared": cleared,
            "pass": bool(
                max_error <= 2e-7 and commits == expected_commits and cleared
                and state.pending == (steps % period if method == "timescale" else 0)
                and state.buffer_bytes == (8 if method == "ema" or (method == "timescale" and period > 1) else 0)
                and all(
                    row["before_sha256"] == row["after_sha256"]
                    for row in state.audit if not row["commit"]
                )
            ),
        }

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(87)
        victim = nn.Linear(2, 1, bias=False, dtype=torch.float32)
    audit = RouterStepState(victim, T=4)
    victim.weight.sum().backward()
    audit.step(1)
    victim.weight.sum().backward()
    with torch.no_grad():
        victim.weight.detach().view(torch.uint8)[0, 0].bitwise_xor_(1)
    failure = None
    try:
        audit.step(2)
    except AuditViolation as error:
        failure = str(error)
    router = RoteRouter(3, seed=87)
    features = torch.tensor([[1.0, -2.0, 1.0], [0.1, 1.0, 0.3]])
    candidate = torch.tensor([[False, True, False, False], [False, False, False, False]])
    probability = router(features, candidate)
    probability[0, 2].backward()
    differentiable_mask = bool(
        torch.equal(probability[0, [1, 3, 4]], torch.zeros(3))
        and 0 < probability[0, 2].item() < 1
        and torch.equal(probability[1], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))
        and any(parameter.grad.count_nonzero().item() > 0 for parameter in router.parameters())
    )
    return {
        "true_average": all(arithmetic[f"timescale_T{T}"]["pass"] for T in (1, *_PERIODS)),
        "scaled_lr_and_ema": all(
            arithmetic[f"{method}_T{T}"]["pass"] for T in _PERIODS for method in ("scaled_lr", "ema")
        ),
        "noncommit_bit_flip_rejected": (
            failure == "router changed outside its scheduled writer at step 2" and audit.steps == 1
        ),
        "single_bit_probe": {"step": 2, "T": 4, "xor": 1, "failure": failure},
        "single_candidate_and_reject_differentiable": differentiable_mask,
        "single_candidate_probabilities": probability.detach().tolist(),
        "arithmetic": arithmetic,
    }


def _factory(seed: int, config: dict, *, pressure_evidence: dict | None = None):
    def build(*, hidden_size, n_experts, device):
        router = RoteRouter(hidden_size, n_experts, seed=seed, include_reject=True).to(device)
        if pressure_evidence is not None:
            bias_before = router.output.bias.detach().tolist()
        with torch.no_grad():
            router.output.bias[1].add_(_PRESSURE_BIAS)
        state = RouterStepState(router, **config)
        if pressure_evidence is not None:
            pressure_evidence.update(
                expert_index=0, output_index=1, bias_before=bias_before,
                bias_after=router.output.bias.detach().tolist(), initial_sha256=state.initial_sha,
            )
        return router, state
    return build


def _config_name(config):
    return f"{config['method']}_T{config['T']}"


def _ordered_training_sha(row):
    return fingerprint_tree(tuple(
        (step["task"], step["step"], step["live_batch_sha256"], step["train_batch_sha256"])
        for step in row["steps"]
    ))


def _make_trial(seed, scene, config, *, split, quick, device):
    from research_rl.tlc_rote_sparc.tlc_core import run_class_trial

    scenario, routing_mode = _SCENES[scene]
    pressure = {"scenario": scenario, "routing_mode": routing_mode}
    factory = None if config is None else _factory(seed, config, pressure_evidence=pressure)
    row = run_class_trial(
        seed, split=split, quick=quick, device=device, scenario=scenario,
        routing_mode=routing_mode, router_factory=factory,
    )
    if factory is not None:
        row["pressure_initialization"] = pressure
    return row


def _select(quick, device):
    candidates = []
    for period in _PERIODS:
        config = _config("timescale", period)
        profiles = {
            scene: _make_trial(_DEVELOPMENT_SEED, scene, config, split="development",
                               quick=quick, device=device)
            for scene in _SCENES
        }
        candidates.append({
            "config": config,
            "scenes": {
                scene: {
                    "metrics": row["metrics"],
                    "data_sha256": row["data_sha256"],
                    "initial_sha256": row["initial_sha256"],
                    "initial_full_sha256": row["initial_full_sha256"],
                    "ordered_training_batches_sha256": _ordered_training_sha(row),
                }
                for scene, row in profiles.items()
            },
            "selection_score": fmean(
                row["metrics"][key]
                for row in profiles.values()
                for key in ("old_accuracy", "new_accuracy", "composition_accuracy")
            ),
            "selection_ood_false_fire": fmean(
                row["metrics"]["false_fire_ood"] for row in profiles.values()
            ),
        })
    winner = max(candidates, key=lambda row: (
        row["selection_score"], -row["selection_ood_false_fire"], -row["config"]["T"],
    ))
    return {
        "config": winner["config"],
        "development_seed": _DEVELOPMENT_SEED,
        "dataset_split": "development",
        "scenarios": list(_SCENES),
        "selection_rule": "对三个延迟窗口比较两场景等权的旧类、新类及组合准确率；平分时取较低 OOD 误触发率，再取较小 T。",
        "candidates": candidates,
    }


def _data_isolation(seeds, *, quick):
    from research_rl.tlc_rote_sparc.tlc_core import make_classification_data

    def records(seed, split):
        data = make_classification_data(seed, split=split, scenario="overlap", quick=quick)
        batches = {
            f"{role}/{task}": pair
            for role in ("train", "calibration")
            for task, pair in enumerate(data[role])
        }
        batches.update({role: data[role] for role in ("joint", "composition", "unseen", "ood")})
        manifest = {
            f"{split}/{seed}/{role}/{index}": vector
            for role, (features, _) in batches.items()
            for index, vector in enumerate(features.unbind())
        }
        return manifest, fingerprint_tree(tuple(batches.items()))

    dev, dev_digest = records(_DEVELOPMENT_SEED, "development")
    formal, formal_digests = {}, {}
    for seed in seeds:
        values, digest = records(seed, "formal")
        formal.update(values)
        formal_digests[str(seed)] = digest
    return {
        **check_partition_disjoint(
            dev_seeds=(_DEVELOPMENT_SEED,), formal_seeds=seeds, dev_ids=dev, formal_ids=formal,
            dev_samples=dev.values(), formal_samples=formal.values(),
        ),
        "development_ordered_labeled_data_sha256": dev_digest,
        "formal_ordered_labeled_data_sha256": formal_digests,
    }


def _usage(counts):
    total = sum(counts)
    shares = [count / total for count in counts] if total else [0.0 for _ in counts]
    return shares, -sum(share * log2(share) for share in shares if share), max(shares)


def _enrich_trial(row, config, seed, scene):
    row["seed"] = seed
    row["scene"] = scene
    row["router_config"] = config
    row["ordered_training_batches_sha256"] = _ordered_training_sha(row)
    utilization = {}
    for role, values in row["route"].items():
        shares, entropy, maximum = _usage(values["top1_counts"])
        soft_shares, soft_entropy, soft_maximum = _usage(values["weight_mass"])
        utilization[role] = {
            "top1_expert_shares": shares,
            "top1_expert_entropy_bits": entropy,
            "max_top1_expert_share": maximum,
            "routed_rows": sum(values["top1_counts"]),
            "soft_expert_shares": soft_shares,
            "soft_expert_entropy_bits": soft_entropy,
            "max_soft_expert_share": soft_maximum,
        }
    row["expert_utilization"] = utilization
    ordinary = [seconds * 1000 for seconds in row["step_seconds"]]
    router_events = row["router_audit"] or []
    commits = [value for value, event in zip(ordinary, router_events) if event["commit"]]
    between = [value for value, event in zip(ordinary, router_events) if not event["commit"]]
    row["timing_ms"] = {
        "ordinary_step_p50": median(ordinary),
        "router_commit_step_p50": median(commits) if commits else None,
        "intervening_step_p50": median(between) if between else None,
        "ordinary_step_samples": len(ordinary),
        "router_commit_step_samples": len(commits),
        "intervening_step_samples": len(between),
    }
    row["router_storage"] = {
        "parameter_count": router_events[0]["router_parameter_count"] if router_events else 0,
        "parameter_bytes": router_events[0]["actual_parameter_bytes"] if router_events else 0,
        "peak_update_buffer_bytes": max((event["actual_buffer_bytes"] for event in router_events), default=0),
    }
    return row


def _group_summary(rows):
    return {
        "mean_metrics": {
            metric: fmean(row["metrics"][metric] for row in rows)
            for metric in rows[0]["metrics"]
        },
        "mean_joint_top1_expert_entropy_bits": fmean(
            row["expert_utilization"]["joint"]["top1_expert_entropy_bits"] for row in rows
        ),
        "mean_joint_max_top1_expert_share": fmean(
            row["expert_utilization"]["joint"]["max_top1_expert_share"] for row in rows
        ),
        "joint_max_top1_expert_share_by_seed": [
            row["expert_utilization"]["joint"]["max_top1_expert_share"] for row in rows
        ],
        "ordinary_step_p50_ms": 1000 * median(
            seconds for row in rows for seconds in row["step_seconds"]
        ),
        "ordinary_step_samples": sum(len(row["step_seconds"]) for row in rows),
        **rows[0]["router_storage"],
    }


def _pressure_coverage(rows):
    by_seed = []
    for row in rows:
        route = row["route"]["joint"]
        counts = route["top1_counts"]
        routed = sum(counts)
        maximum = max(counts) / routed if routed else 0.0
        by_seed.append({
            "seed": row["seed"],
            "top1_counts": counts,
            "routed_rows": routed,
            "fallback_rate": route["fallback_rate"],
            "max_top1_expert_share": maximum,
            "pass": maximum > _PRESSURE_THRESHOLD,
        })
    failed = [row["seed"] for row in by_seed if not row["pass"]]
    passed = len(by_seed) - len(failed)
    return {
        "scene": "pure_soft",
        "control": "timescale_T1",
        "partition": "joint",
        "threshold": _PRESSURE_THRESHOLD,
        "comparison": ">",
        "by_seed": by_seed,
        "passing_seed_count": passed,
        "total_seed_count": len(by_seed),
        "failed_seeds": failed,
        "all_seed_pass": not failed,
        "scope": (
            f"预设的首选专家最大占用严格超过 55% 在 {passed}/{len(by_seed)} 个种子中实现。"
            f"慢路由和全部对照的汇总均使用全部 {len(by_seed)} 个种子。"
        ),
    }


def _pressure_config_verified(row):
    pressure = row["pressure_initialization"]
    before, after = pressure["bias_before"], pressure["bias_after"]
    return (
        row["router_config"] == _config("timescale", 1)
        and (pressure["scenario"], pressure["routing_mode"]) == _SCENES["pure_soft"]
        and (pressure["expert_index"], pressure["output_index"]) == (0, 1)
        and len(before) == len(after) == 5
        and before[:1] + before[2:] == after[:1] + after[2:]
        and isclose(after[1], before[1] + _PRESSURE_BIAS, rel_tol=0.0, abs_tol=2**-23)
        and pressure["initial_sha256"] == row["router_audit"][0]["before_sha256"]
    )


def _scheduled(row, config):
    audit = row["router_audit"]
    period = config["T"] if config["method"] == "timescale" else 1
    if not audit:
        return False
    return (
        len(audit) % 4 == 0
        and audit[-1]["pending_gradients"] == 0
        and any(event["after_sha256"] != event["before_sha256"] for event in audit)
        and all(
            event["step"] == index
            and event["commit"] == (index % period == 0)
            and event["pending_gradients"] == index % period
            and (event["commit"] or event["before_sha256"] == event["after_sha256"])
            and (index == 1 or audit[index - 2]["after_sha256"] == event["before_sha256"])
            for index, event in enumerate(audit, 1)
        )
    )


def _run(seeds, device, quick):
    started = perf_counter()
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct integer seeds")
    if _DEVELOPMENT_SEED in seeds:
        raise ValueError("formal seeds overlap the fixed development seed")

    selection = _select(quick, device)
    isolation = _data_isolation(seeds, quick=quick)
    arithmetic = audit_router_updates()
    configs = [_config("timescale", T) for T in (1, *_PERIODS)]
    configs += [_config(method, T) for T in _PERIODS for method in ("scaled_lr", "ema")]
    trials = {}
    for scene in _SCENES:
        groups = {}
        variants = [(_config_name(config), config) for config in configs]
        if scene == "crest_margin":
            variants.append(("native_A", None))
        for name, config in variants:
            groups[name] = [
                _enrich_trial(
                    _make_trial(seed, scene, config, split="formal", quick=quick, device=device),
                    config, seed, scene,
                )
                for seed in seeds
            ]
        trials[scene] = groups

    by_seed = {
        seed: [group[index] for groups in trials.values() for group in groups.values()]
        for index, seed in enumerate(seeds)
    }
    flat = [row for rows in by_seed.values() for row in rows]
    learned = [row for row in flat if row["router_config"] is not None]
    dev_trials = [scene for candidate in selection["candidates"] for scene in candidate["scenes"].values()]
    summary = {
        scene: {name: _group_summary(rows) for name, rows in groups.items()}
        for scene, groups in trials.items()
    }
    pressure_trials = trials["pure_soft"]["timescale_T1"]
    pressure = _pressure_coverage(pressure_trials)
    pressure_summary = summary["pure_soft"]["timescale_T1"]
    reported_shares = pressure_summary["joint_max_top1_expert_share_by_seed"]
    gates = {
        "true_mean_and_no_flush": arithmetic["true_average"],
        "scaled_lr_and_ema_arithmetic": arithmetic["scaled_lr_and_ema"],
        "noncommit_single_bit_mutation_rejected": arithmetic["noncommit_bit_flip_rejected"],
        "single_candidate_remains_differentiable_with_reject": arithmetic["single_candidate_and_reject_differentiable"],
        "development_formal_content_disjoint": all(
            isolation[field]["overlap"] == 0 for field in ("seed", "id", "content")
        ),
        "paired_data_order_and_shared_initial_state": all(
            len({fingerprint_tree(row[key]) for row in rows}) == 1
            for rows in by_seed.values() for key in (
                "data_sha256", "initial_sha256", "ordered_training_batches_sha256",
            )
        ),
        "development_trials_paired_before_selection": all(
            len({fingerprint_tree(row[key]) for row in dev_trials}) == 1
            for key in ("data_sha256", "initial_full_sha256", "ordered_training_batches_sha256")
        ),
        "paired_actual_router_initial_state": all(
            len({row["initial_full_sha256"] for row in rows if row["router_config"]}) == 1
            and len({row["router_audit"][0]["before_sha256"] for row in rows if row["router_config"]}) == 1
            for rows in by_seed.values()
        ),
        "four_equal_global_step_budgets": all(
            row["data_rows"]["gradient_steps"] == len(row["steps"]) == 4 * (4 if quick else 16)
            for row in flat
        ),
        "global_router_commit_schedule": all(_scheduled(row, row["router_config"]) for row in learned),
        "soft_gate_receives_training_gradient": all(
            any(event["nonzero_gradient_elements"] > 0 for event in row["router_audit"])
            for row in learned
        ),
        "every_step_current_expert_updates_and_frozen_paths_hold": all(
            event["active_expert_changed"] and event["prior_experts_unchanged"]
            and event["frozen_trunk_head_vocab"] and event["old_weight_grad_nonzero"] == 0
            and event["frozen_base_grad_is_none"] and event["old_expert_grad_is_none"]
            for row in flat for event in row["steps"]
        ),
        "router_fp32_parameter_and_update_storage": all(
            abs(row["router_storage"]["parameter_count"] - 274) <= 4
            and row["router_storage"]["parameter_bytes"] == 4 * row["router_storage"]["parameter_count"]
            and row["router_storage"]["peak_update_buffer_bytes"] == (
                row["router_storage"]["parameter_bytes"] if (
                    row["router_config"]["method"] == "ema" or (
                        row["router_config"]["method"] == "timescale" and row["router_config"]["T"] > 1
                    )
                ) else 0
            )
            for row in learned
        ),
        "pure_soft_pressure_configuration_verified": all(map(_pressure_config_verified, pressure_trials)),
        "pure_soft_pressure_measurements_reconcile": (
            pressure["threshold"] == _PRESSURE_THRESHOLD
            and pressure["comparison"] == ">"
            and [entry["max_top1_expert_share"] for entry in pressure["by_seed"]] == reported_shares
            and fmean(reported_shares) == pressure_summary["mean_joint_max_top1_expert_share"]
            and all(
                entry["routed_rows"] == row["expert_utilization"]["joint"]["routed_rows"]
                and entry["routed_rows"] <= row["route"]["joint"]["rows_with_nonzero_expert_mix"]
                and entry["pass"] == (share > _PRESSURE_THRESHOLD)
                for entry, row, share in zip(pressure["by_seed"], pressure_trials, reported_shares, strict=True)
            )
        ),
        "pure_soft_pressure_results_and_timing_comparisons_retain_all_seeds": (
            tuple(entry["seed"] for entry in pressure["by_seed"]) == seeds
            and pressure["failed_seeds"] == [
                seed for seed, share in zip(seeds, reported_shares, strict=True)
                if share <= _PRESSURE_THRESHOLD
            ]
            and pressure["all_seed_pass"] == (not pressure["failed_seeds"])
            and all(tuple(row["seed"] for row in rows) == seeds
                    for groups in trials.values() for rows in groups.values())
        ),
        "native_A_and_six_per_step_controls_present": (
            "native_A" in trials["crest_margin"] and all(
                _config_name(_config(method, period)) in groups
                for groups in trials.values() for method in ("scaled_lr", "ema") for period in _PERIODS
            )
        ),
        "crest_calibration_matches_native_A": all(
            [stage["crest"] for stage in row["stages"]]
            == [stage["crest"] for stage in trials["crest_margin"]["native_A"][index]["stages"]]
            for rows in trials["crest_margin"].values() for index, row in enumerate(rows)
        ),
        "shared_tlc_trial_audits": all(
            bool(gate["pass"] if isinstance(gate, dict) else gate)
            for row in flat for gate in row["gates"].values()
        ),
    }
    return {
        "seeds": list(seeds), "device": str(device), "quick": quick, "torch_threads": torch.get_num_threads(),
        "development_selection": selection,
        "isolation": isolation,
        "update_arithmetic": arithmetic,
        "formal_configs": configs,
        "router_controls": {
            "nominal_window_lr": _ROUTER_LR,
            "per_step_lr": {str(T): _ROUTER_LR / T for T in _PERIODS},
            "fixed_ema_decay": {str(T): _config("ema", T)["ema"] for T in _PERIODS},
            "ema_rule": "每步用带偏差校正的梯度 EMA 更新，梯度历史的平均滞后与长 T 的等权窗口一致。",
            "expert_zero_initial_logit_bias": _PRESSURE_BIAS,
            "ordinary_step_definition": (
                "从缓存冻结主干表示的训练批抽样到反传、参数更新及逐步审计，"
                "排除阶段主干编码、校准与评估。"
            ),
            "ood_false_fire_definition": "独立 OOD 上混合前向实际含非零专家权重的比例；另报首选专家压过回退的比例。",
            "update_buffer_definition": "每步结束保留的独立张量存储字节，包括梯度累积或 EMA，参数存储单列。",
            "accuracy_definition": "联合测试中的旧类为任务 0，新类为任务 1–3，另单列最后任务准确率。",
        },
        "summary": summary,
        "trials": trials,
        "science_diagnostics": {"pure_soft_t1_pressure_coverage": pressure},
        "gates": gates,
        "elapsed_s": perf_counter() - started,
        "scope": "四个顺序合成分类任务上的 TLC 增量实验。原生 A 使用共享冻结 CREST 多原型与边距门控及独立 SwiGLU 专家。历史冻结主干和独立专家结果用于背景对照。",
    }


def run_rote(seeds=(0, 1, 2), device="cpu", *, quick=False) -> dict:
    """Select a timescale on development data, then evaluate paired formal controls."""
    threads = torch.get_num_threads()
    if threads == 1:
        return _run(seeds, device, quick)
    try:
        torch.set_num_threads(1)
        return _run(seeds, device, quick)
    finally:
        torch.set_num_threads(threads)

