"""Run the preregistered train, calibration and held-out evaluation protocol."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from statistics import fmean
from time import perf_counter

import torch

from .data import (
    CLASSES, FEATURES, LONG_LENGTHS, SHORT_LENGTHS, TASKS, documents, evaluation_batches,
    split_audit, training_batches,
)
from .diagnostics import causal_controls
from .negative_synthesis import (
    DRO_RATE, MARGIN, MARGIN_WEIGHT, RESOURCE_WEIGHT, TEACHERS, GroupDRO, TeacherLeakError, evaluation_scope,
    freeze_training_teacher, label_failures, query_logits, supervised_terms,
)
from .super_operator import (
    ModelConfig, StateCapExceeded, audit_stream, build_model, check_stream_equivalence, extract_recipe, parameter_activity,
)


ERM = "superop_standard_erm"
NEGATIVE = "superop_failure_negatives"
COMPACT = "extracted_compact_operator"
UNBOUNDED = "unbounded_full_attn_ref"
BASELINES = (*TEACHERS, "handcrafted_hybrid_3_1", UNBOUNDED)
METHODS = (*BASELINES, ERM, NEGATIVE, COMPACT)
DIAGNOSTICS = (
    ("pure_mamba_ssm", "pure_delta_net"),
    ("pure_bounded_attn", UNBOUNDED),
    ("local_conv", "pure_mamba_ssm"),
    ("pure_delta_net", "handcrafted_hybrid_3_1"),
)
REFERENCE_MIN = 0.50
WEAKNESS_MIN_GAP = 0.10
FLOPS_PER_PARAMETER_CEILING = 4


@dataclass(frozen=True)
class Protocol:
    steps: int
    examples_per_group_batch: int
    learning_rates: tuple[float, ...]
    dev_per_task_length: int
    calibration_per_task_length: int
    formal_per_task_length: int


FORMAL = Protocol(18, 3, (0.004, 0.012), 8, 24, 20)
QUICK = Protocol(2, 2, (0.004, 0.012), 2, 3, 2)
CONFIG = ModelConfig(FEATURES, (CLASSES, CLASSES), d=16, layers=4, window=8, memory_dim=8)


def model_hash(model):
    digest = sha256()
    for name, parameter in model.named_parameters():
        value = parameter.detach().contiguous()
        digest.update(name.encode() + b"\0" + str(tuple(value.shape)).encode() + b"\0")
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def batch_hash(batches):
    return sha256("\n".join(" ".join(batch.fingerprints) for batch in batches).encode()).hexdigest()


@torch.no_grad()
def evaluate(model, batches, *, injection=None):
    """The same teacher-free inference entry point serves dev and all held-out tests."""
    counts = torch.zeros(len(TASKS), 6, dtype=torch.int64)
    with evaluation_scope(model):
        model.eval()
        for batch in batches:
            if injection is not None:
                injection(model, batch)
            predicted = query_logits(model, batch).argmax(dim=-1)
            valid = batch.targets >= 0
            correct = (predicted == batch.targets) & valid
            exact = (correct | ~valid).all(dim=1)
            rows = torch.column_stack((valid, correct, exact, torch.ones_like(exact))).long()
            counts.index_add_(0, batch.groups, rows)
    groups = {}
    for task, (recall, track, recall_ok, track_ok, exact_ok, total) in zip(TASKS, counts.tolist(), strict=True):
        if total:
            groups[task] = {
                "documents": total,
                "recall": {"correct": recall_ok, "count": recall, "accuracy": recall_ok / recall if recall else None},
                "tracking": {"correct": track_ok, "count": track, "accuracy": track_ok / track if track else None},
                "exact": {"correct": exact_ok, "count": total, "accuracy": exact_ok / total},
            }
    return {"groups": groups, "macro_exact": fmean(item["exact"]["accuracy"] for item in groups.values())}


def weakness_diagnostics(models, calibration):
    if any(doc.split != "calibration" or doc.task >= 4 for doc in calibration):
        raise ValueError("弱点判别只能使用独立判别文档")
    start = perf_counter()
    short_batches = evaluation_batches(doc for doc in calibration if len(doc.events) == 64)
    long_batches = evaluation_batches(doc for doc in calibration if len(doc.events) == 192)
    names = sorted({name for pair in DIAGNOSTICS for name in pair})
    scores = {name: {"T64": evaluate(models[name], short_batches), "T192": evaluate(models[name], long_batches)}
              for name in names}
    checks = {}
    for task, (weak, reference) in zip(TASKS[:4], DIAGNOSTICS, strict=True):
        weak_result = scores[weak]["T192"]["groups"][task]["exact"]
        ref_result = scores[reference]["T192"]["groups"][task]["exact"]
        gap = ref_result["accuracy"] - weak_result["accuracy"]
        checks[task] = {
            "weak_method": weak, "paired_reference": reference,
            "weak": weak_result, "reference": ref_result, "gap": gap,
            "exposed": ref_result["accuracy"] >= REFERENCE_MIN and gap >= WEAKNESS_MIN_GAP,
        }
    return {"checks": checks, "scores": scores, "reference_min_exact": REFERENCE_MIN,
            "gap_min": WEAKNESS_MIN_GAP, "seconds": perf_counter() - start}


def train_candidate(name, seed, batches, dev, learning_rate, *, failures=None, recipe=None):
    if (name == NEGATIVE) != (failures is not None) or (failures is not None and len(failures) != len(batches)):
        raise ValueError("负例机制必须与选定训练路径和步数匹配")
    if any(doc.split != "dev" or doc.task >= 4 for batch in dev for doc in batch.docs):
        raise ValueError("开发候选只能使用注册的四类开发文档")
    expected_fit = "baseline_fit" if name in BASELINES else "fit"
    if any(doc.split != expected_fit or doc.task >= 4 for batch in batches for doc in batch.docs):
        raise ValueError("训练候选只接受对应拟合数据和四个已见任务")
    model_name = {ERM: "super_operator", NEGATIVE: "super_operator", UNBOUNDED: "unbounded_attention"}.get(name, name)
    torch.manual_seed(seed)
    model = build_model(model_name, CONFIG, recipe=recipe)
    initial = model_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    training = []
    objective = GroupDRO() if failures is not None else None
    fit_start = perf_counter()
    costs = {"forward": 0.0, "objective": 0.0, "backward_and_optimizer": 0.0}
    for step, batch in enumerate(batches):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        started = perf_counter()
        output = query_logits(model, batch, evidence=objective is not None)
        costs["forward"] += perf_counter() - started
        started = perf_counter()
        if objective is None:
            _, terms = supervised_terms(output, batch.targets)
            loss = terms.mean()
            record = {"base_supervised": float(loss.detach()), "total": float(loss.detach())}
        else:
            logits, evidence = output
            loss, record = objective.objective(logits, batch, failures[step], evidence["resource_cost"])
            record["soft_state_cost"] = float(evidence["soft_state_cost"].detach())
            record["soft_compute_cost"] = float(evidence["soft_compute_cost"].detach())
        costs["objective"] += perf_counter() - started
        started = perf_counter()
        loss.backward()
        optimizer.step()
        costs["backward_and_optimizer"] += perf_counter() - started
        training.append(record)
    fit_seconds = perf_counter() - fit_start
    dev_start = perf_counter()
    dev_metrics = evaluate(model, dev)
    return model, {
        "learning_rate": learning_rate, "initialization_seed": seed, "initial_sha256": initial,
        "trained_sha256": model_hash(model), "optimizer_steps": len(batches),
        "training_batch_sha256": batch_hash(batches), "dev_batch_sha256": batch_hash(dev),
        "parameters": model.num_trainable_parameters, "step_metrics": training,
        "fit_seconds": fit_seconds, "fit_substage_seconds": costs, "dev_seconds": perf_counter() - dev_start,
        "dev": dev_metrics,
    }


def select(candidates):
    return max(range(len(candidates)), key=lambda index: candidates[index][1]["dev"]["macro_exact"])


def build_candidates(name, seed, batches, dev, protocol, **options):
    # Both learning rates branch from the same initial parameters for each method.
    return tuple(train_candidate(name, seed, batches, dev, rate, **options) for rate in protocol.learning_rates)


def resource_report(model, short, long, activity_features):
    with evaluation_scope(model):
        report = {
            "T64": audit_stream(model, short, fail_on_cap=model.bounded),
            "T256": audit_stream(model, long, fail_on_cap=model.bounded),
            "vector_stream_equivalence": check_stream_equivalence(model, short[:, :12]),
            "parameter_activity": parameter_activity(model, activity_features),
        }
    ceiling = FLOPS_PER_PARAMETER_CEILING * model.num_trainable_parameters if model.bounded else None
    report["inference_flops_per_token_ceiling"] = ceiling
    if ceiling is not None and any(report[length]["inference_flops_per_token"] > ceiling for length in ("T64", "T256")):
        raise RuntimeError("实际流式推理 FLOPs 超出每 token 硬预算")
    return report


def audit_escape_rejection(models, batch):
    """Exercise the same inference and stream guards used by the reported experiment."""
    teacher = deepcopy(models[TEACHERS[0]])
    bound_forward, bound_step = teacher.forward, teacher.step
    leaf = teacher.layers[0].branches["ssm"]
    bound_leaf_forward, bound_leaf_step = leaf.forward, leaf.step
    frozen = freeze_training_teacher(teacher)
    reached = {"encoder": 0, "leaf_projection": 0}

    def count_entrance(name):
        def count(module, args):
            reached[name] += 1
        return count

    frozen.encoder.register_forward_pre_hook(count_entrance("encoder"), prepend=True)
    leaf.project.register_forward_pre_hook(count_entrance("leaf_projection"), prepend=True)
    frozen(batch.features)
    outside_calls = dict(reached)
    if outside_calls != {"encoder": 1, "leaf_projection": 1}:
        raise RuntimeError("评测外冻结教师前向对照未执行")
    checks = {}
    for name in (NEGATIVE, COMPACT):
        candidate = models[name]
        candidate._teacher_probe = {"nested": [frozen]}
        try:
            try:
                evaluate(candidate, (batch,))
            except TeacherLeakError as error:
                if "引用" not in str(error):
                    raise
            else:
                raise RuntimeError("评测入口未拒绝容器中的冻结教师引用")
        finally:
            del candidate._teacher_probe

        caught = []

        def swallow_injection(model, item):
            # These methods were captured before freeze. The caller suppresses each error.
            hidden = item.features[..., :CONFIG.d]
            for callback, arguments in (
                (bound_forward, (item.features,)), (bound_step, (item.features[:, 0],)),
                (bound_leaf_forward, (hidden,)), (bound_leaf_step, (hidden[:, 0], None)),
            ):
                try:
                    callback(*arguments)
                except TeacherLeakError as error:
                    caught.append(str(error))

        try:
            evaluate(candidate, (batch,), injection=swallow_injection)
        except TeacherLeakError as error:
            if len(caught) != 4 or "企图 4 次" not in str(error) or reached != outside_calls:
                raise RuntimeError("冻结教师直接调用或错误吞咽未被完整审计") from error
        else:
            raise RuntimeError("评测入口未拒绝调用者吞掉的冻结教师错误")
        checks[name] = {"nested_reference_rejected": True, "direct_prebound_calls_blocked": len(caught),
                        "teacher_encoder_calls_during_eval": reached["encoder"] - outside_calls["encoder"],
                        "teacher_leaf_calls_during_eval": reached["leaf_projection"] - outside_calls["leaf_projection"],
                        "suppressed_errors_still_rejected": True}

    candidate = models[NEGATIVE]
    layer_class = type(candidate.layers[0])
    probe_attribute = "_failure_seq_class_cache_probe"

    def class_view(model, states, index):
        if index == 0:
            hidden = torch.zeros(1, 256, CONFIG.d)[:, :1]
            setattr(layer_class, probe_attribute, {"nested": [hidden]})

    try:
        audit_stream(candidate, batch.features[:1, :2], injection=class_view, fail_on_cap=True,
                     measure_training=False)
    except StateCapExceeded:
        class_cache_rejected = True
    else:
        raise RuntimeError("资源审计未拒绝类属性持有的超额缓存视图")
    finally:
        if probe_attribute in vars(layer_class):
            delattr(layer_class, probe_attribute)
    return {"teacher_checks": checks, "class_owned_nested_cache_view_rejected": class_cache_rejected}


def run_seed(seed, protocol, *, log):
    start = perf_counter()
    fit_size = (protocol.steps + 2) // 3 * protocol.examples_per_group_batch
    splits = {
        "baseline_fit": tuple(documents(seed, "baseline_fit", SHORT_LENGTHS, fit_size)),
        "fit": tuple(documents(seed, "fit", SHORT_LENGTHS, fit_size)),
        "calibration": tuple(documents(seed, "calibration", (64, 192), protocol.calibration_per_task_length)),
        "extraction_fit": tuple(documents(seed, "extraction_fit", SHORT_LENGTHS, 4)),
        "dev": tuple(documents(seed, "dev", SHORT_LENGTHS, protocol.dev_per_task_length)),
    }
    split_audit(splits)
    fit = training_batches(splits["fit"], protocol.steps, seed, protocol.examples_per_group_batch)
    baseline_fit = training_batches(splits["baseline_fit"], protocol.steps, seed, protocol.examples_per_group_batch)
    dev = evaluation_batches(splits["dev"])
    base_rng = 100_000 + 100 * seed
    trials = {name: build_candidates(name, base_rng + index, baseline_fit, dev, protocol)
              for index, name in enumerate(BASELINES)}
    selected = {name: select(candidates) for name, candidates in trials.items()}
    models = {name: trials[name][index][0] for name, index in selected.items()}
    diagnostics = weakness_diagnostics(models, splits["calibration"])
    log("weakness_calibration", seed=seed,
        exposed={name: row["exposed"] for name, row in diagnostics["checks"].items()})

    teachers = {name: freeze_training_teacher(deepcopy(models[name])) for name in TEACHERS}
    teacher_hashes = {name: model_hash(model) for name, model in teachers.items()}
    failures, mining = label_failures(teachers, fit)
    mining["teacher_sha256"] = teacher_hashes
    mining["teacher_parameters_unchanged"] = all(model_hash(model) == teacher_hashes[name] for name, model in teachers.items())
    del teachers

    trials[ERM] = build_candidates(ERM, base_rng + 20, fit, dev, protocol)
    trials[NEGATIVE] = build_candidates(NEGATIVE, base_rng + 20, fit, dev, protocol, failures=failures)
    selected[ERM] = select(trials[ERM])
    selected[NEGATIVE] = selected[ERM]
    for name in (ERM, NEGATIVE):
        models[name] = trials[name][selected[name]][0]
    del failures

    started = perf_counter()
    extraction = evaluation_batches(splits["extraction_fit"])
    frozen_super = freeze_training_teacher(deepcopy(models[NEGATIVE]))
    recipe = extract_recipe(frozen_super, (batch.features for batch in extraction))
    del frozen_super
    extraction_record = {"recipe": recipe, "training_features_sha256": batch_hash(extraction),
                         "teacher_training_sha256": model_hash(models[NEGATIVE]),
                         "seconds": perf_counter() - started, "copied_parameters": 0}
    trials[COMPACT] = build_candidates(COMPACT, base_rng + 40, fit, dev, protocol, recipe=recipe)
    selected[COMPACT] = select(trials[COMPACT])
    models[COMPACT] = trials[COMPACT][selected[COMPACT]][0]
    escape_audit = audit_escape_rejection(models, dev[-1])
    controls = causal_controls(models, splits["calibration"], CONFIG)

    # Held-out and fifth-group sequences are first instantiated after all training and extraction.
    for name, lengths in (("short", SHORT_LENGTHS), ("long", LONG_LENGTHS), ("unseen", LONG_LENGTHS)):
        splits[name] = tuple(documents(seed, name, lengths, protocol.formal_per_task_length))
    audit, data_seeds, data_contents = split_audit(splits)
    eval_splits = {name: evaluation_batches(splits[name]) for name in ("short", "long", "unseen")}
    sample_short = eval_splits["short"][-1].features[:1].clone()
    sample_long = eval_splits["long"][-1].features[:1].clone()
    activity_features = eval_splits["short"][-1].features[::protocol.formal_per_task_length].clone()

    def report(name):
        model = models[name]
        result = {split: evaluate(model, batches) for split, batches in eval_splits.items()}
        result["by_length"] = {split: {str(batch.features.shape[1]): evaluate(model, (batch,)) for batch in batches}
                               for split, batches in eval_splits.items()}
        return {
            "selected_candidate": selected[name], "candidates": [record for _, record in trials[name]],
            "selection": "由标准 ERM 的同种子开发选择锁定" if name in (ERM, NEGATIVE)
            else "开发集宏平均 exact，平分时取第一项",
            "formal_scores": result,
            "resources": resource_report(model, sample_short, sample_long, activity_features),
        }

    methods = {name: report(name) for name in METHODS if name != UNBOUNDED}
    reference = report(UNBOUNDED)
    for measure in ("peak_total_bytes", "inference_flops"):
        reference[f"T256_over_T64_{measure}"] = reference["resources"]["T256"][measure] / reference["resources"]["T64"][measure]
    difference = {
        split: {task: methods[NEGATIVE]["formal_scores"][split]["groups"][task]["exact"]["accuracy"] -
                methods[ERM]["formal_scores"][split]["groups"][task]["exact"]["accuracy"]
                for task in (TASKS[4:] if split == "unseen" else TASKS[:4])}
        for split in eval_splits
    }
    record = {
        "seed": seed, "split_audit": audit, "weakness_diagnostics": diagnostics, "negative_mining": mining,
        "recipe_extraction": extraction_record, "methods": methods, "unbounded_reference": reference,
        "negative_minus_erm_exact": difference, "escape_audit": escape_audit,
        "causal_controls": controls, "seconds": perf_counter() - start,
    }
    log("seed_complete", seed=seed, seconds=record["seconds"])
    return record, data_seeds, data_contents


def run(seeds, protocol, *, log):
    records, all_seeds, all_contents = [], set(), set()
    for seed in seeds:
        record, data_seeds, data_contents = run_seed(seed, protocol, log=log)
        if all_seeds & data_seeds or all_contents & data_contents:
            raise ValueError("跨正式种子的数据或内容指纹重叠")
        all_seeds.update(data_seeds)
        all_contents.update(data_contents)
        records.append(record)
    return summarize(records, protocol)


def summarize(records, protocol):
    rows, paired = [], []
    for record in records:
        for name, method in (*record["methods"].items(), (UNBOUNDED, record["unbounded_reference"])):
            scores = method["formal_scores"]
            rows.append({"seed": record["seed"], "method": name, "bounded": name != UNBOUNDED,
                         "short_exact": scores["short"]["macro_exact"], "long_exact": scores["long"]["macro_exact"],
                         "unseen_exact": scores["unseen"]["macro_exact"],
                         "long_task_exact": {key: row["exact"]["accuracy"] for key, row in scores["long"]["groups"].items()}})
        paired.append({"seed": record["seed"], **record["negative_minus_erm_exact"]})
    gates = {
        "seed_and_content_isolation": True,
        "equal_effective_parameter_count": all(
            len({m["candidates"][m["selected_candidate"]]["parameters"] for m in row["methods"].values()}) == 1 for row in records
        ),
        "same_steps_and_dev_candidates": all(
            len(m["candidates"]) == len(protocol.learning_rates) and all(
                candidate["optimizer_steps"] == protocol.steps and
                candidate["dev_batch_sha256"] == row["methods"][ERM]["candidates"][0]["dev_batch_sha256"]
                for candidate in m["candidates"])
            for row in records for m in (*row["methods"].values(), row["unbounded_reference"])
        ),
        "paired_initial_batches_steps_and_candidate": all(
            row["methods"][ERM]["selected_candidate"] == row["methods"][NEGATIVE]["selected_candidate"] and all(
                a[key] == b[key]
                for a, b in zip(row["methods"][ERM]["candidates"], row["methods"][NEGATIVE]["candidates"], strict=True)
                for key in ("initial_sha256", "training_batch_sha256", "optimizer_steps", "learning_rate")
            ) for row in records
        ),
        "bounded_state_T64_T256": all(
            m["resources"][length]["within_cap"] for row in records for m in row["methods"].values()
            for length in ("T64", "T256")
        ),
        "class_owned_nested_cache_view_rejected": all(
            row["escape_audit"]["class_owned_nested_cache_view_rejected"] for row in records
        ),
        "evaluation_teacher_alias_direct_and_swallowed_attempts_rejected": all(
            attempt["nested_reference_rejected"] and attempt["direct_prebound_calls_blocked"] == 4 and
            attempt["teacher_encoder_calls_during_eval"] == 0 and attempt["teacher_leaf_calls_during_eval"] == 0 and
            attempt["suppressed_errors_still_rejected"]
            for row in records for attempt in row["escape_audit"]["teacher_checks"].values()
        ),
        "bounded_inference_flops_T64_T256": all(
            m["resources"][length]["inference_flops_per_token"] <= m["resources"]["inference_flops_per_token_ceiling"]
            for row in records for m in row["methods"].values() for length in ("T64", "T256")
        ),
        "vector_stream_and_causal_equivalence": all(
            m["resources"]["vector_stream_equivalence"]["passed"]
            for row in records for m in (*row["methods"].values(), row["unbounded_reference"])
        ),
        "all_bounded_parameters_active_under_probe": all(
            m["resources"]["parameter_activity"]["passed"] for row in records for m in row["methods"].values()
        ),
        "negative_mechanisms_observed": all(
            all(any(step[key] for step in candidate["step_metrics"]) for key in (
                "nonuniform_weights", "weighting_differs_from_uniform", "failure_upweighted_documents",
                "margin_nonzero_events", "resource_nonzero"))
            for row in records for candidate in row["methods"][NEGATIVE]["candidates"]
        ),
        "compact_fresh_initialization_and_retraining": all(
            row["recipe_extraction"]["copied_parameters"] == 0 and all(
                candidate["initial_sha256"] != selected["initial_sha256"] and
                candidate["initialization_seed"] != selected["initialization_seed"] and
                candidate["initial_sha256"] != candidate["trained_sha256"]
                for candidate in row["methods"][COMPACT]["candidates"]
                for selected in row["methods"][NEGATIVE]["candidates"]
            ) for row in records
        ),
        "weakness_exposure_on_calibration": {
            name: all(row["weakness_diagnostics"]["checks"][name]["exposed"] for row in records) for name in TASKS[:4]
        },
        "symbolic_reference_solves_all_isolated_calibration_examples": all(
            task["documents"] > 0 and task["exact_correct"] == task["documents"]
            for row in records for scores in row["causal_controls"]["symbolic_positive_reference"]["scores"].values()
            for task in scores.values()
        ),
        "actual_local_models_have_bounded_receptive_field": all(
            row["causal_controls"][name]["passed"] for row in records
            for name in ("bounded_attention_counterfactual", "local_conv_counterfactual")
        ),
    }
    macro_delta = {split: fmean(fmean(row[split].values()) for row in paired) for split in ("short", "long", "unseen")}
    compact_delta = {
        split: {name: fmean(
            row["methods"][COMPACT]["formal_scores"][split]["macro_exact"] -
            row["methods"][name]["formal_scores"][split]["macro_exact"] for row in records
        ) for name in (ERM, NEGATIVE)} for split in ("short", "long", "unseen")
    }
    per_method_seconds = {
        name: sum(candidate["fit_seconds"] for row in records for candidate in (
            row["unbounded_reference"] if name == UNBOUNDED else row["methods"][name]
        )["candidates"]) for name in METHODS
    }
    n_steps = [step for row in records for candidate in row["methods"][NEGATIVE]["candidates"]
               for step in candidate["step_metrics"]]
    observed_negative_events = {key: sum(step[key] for step in n_steps) for key in (
        "nonuniform_weights", "weighting_differs_from_uniform", "failure_upweighted_documents",
        "failure_events", "margin_nonzero_events", "resource_nonzero",
    )}
    unverified = ["有限种子及人工合成机制，未作统计显著性或真实语料泛化验证。",
                  "训练前向 FLOPs 只含算子常规前向，负例证据、损失及反向开销以实测耗时单列。",
                  "训练反向 FLOPs、分配器峰值、GPU 及在线吞吐未测。"]
    for name, passed in gates["weakness_exposure_on_calibration"].items():
        if not passed:
            unverified.append(f"{name} 未在全部种子的独立判别集上通过预先固定的弱点暴露标准。")
    return {
        "protocol": {**asdict(protocol), "model": asdict(CONFIG), "per_layer_cap_bytes": CONFIG.cap_bytes(),
                     "inference_flops_per_token_ceiling_multiple_of_parameters": FLOPS_PER_PARAMETER_CEILING,
                     "negative_objective": {"dro_rate": DRO_RATE, "margin": MARGIN, "margin_weight": MARGIN_WEIGHT,
                                            "resource_weight": RESOURCE_WEIGHT, "teacher_failure_weight": 2.0,
                                            "resource_proxy": "各路全量执行。用门控加权状态字节和估算分支计算的均值正则化；真实状态、FLOPs 独立硬核查。"}},
        "gates": gates, "seeds": records, "core_table": rows, "negative_vs_erm_by_seed": paired,
        "fit_cost": {"all_candidates_per_method_seconds": per_method_seconds,
                     "frozen_baseline_fit_seconds": sum(per_method_seconds[name] for name in TEACHERS),
                     "negative_labeling_seconds": sum(row["negative_mining"]["seconds"] for row in records),
                     "recipe_extraction_seconds": sum(row["recipe_extraction"]["seconds"] for row in records),
                     "negative_training_extra_vs_erm_seconds": per_method_seconds[NEGATIVE] - per_method_seconds[ERM],
                     "negative_objective_nonzero_events": observed_negative_events},
        "conclusions": {"negative_minus_erm_macro_exact": macro_delta,
                        "negative_wins_long_mean": macro_delta["long"] > 0.0,
                        "negative_wins_unseen_mean": macro_delta["unseen"] > 0.0,
                        "compact_minus_comparators_macro_exact": compact_delta,
                        "weakness_gate_all_passed": all(gates["weakness_exposure_on_calibration"].values()),
                        "trained_weaknesses_qualified": sum(gates["weakness_exposure_on_calibration"].values())},
        "unverified_items": unverified,
    }
