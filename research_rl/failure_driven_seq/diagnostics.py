"""Training-independent causal and receptive-field controls on calibration tokens."""

from __future__ import annotations

from dataclasses import replace

import torch

from .data import ADD, ANCHOR, CLASSES, JOINT, KEYS, NOISE, NONE, RECALL, TASKS, TRACK, WRITE, make_batch
from .negative_synthesis import evaluation_scope, query_logits
from .primitives import CausalDepthwiseConv


def symbolic_queries(observed_events):
    """Decode the public token grammar with fixed integer state, without labels or task IDs."""
    values = [NONE] * KEYS
    counters = [0] * KEYS
    pointer = NONE
    answers = {}
    for position, (opcode, recall_key, tracking_key, payload) in enumerate(observed_events):
        if opcode == WRITE:
            values[recall_key] = payload
        elif opcode == ADD:
            counters[tracking_key] = (counters[tracking_key] + payload) % CLASSES
        elif opcode == ANCHOR:
            pointer = recall_key
        elif opcode in (RECALL, TRACK, JOINT):
            key = pointer if recall_key == NONE else recall_key
            recalled = values[key] if opcode in (RECALL, JOINT) and key != NONE else NONE
            tracked = counters[tracking_key] if opcode in (TRACK, JOINT) else NONE
            answers[position] = recalled, tracked
    return answers


def _replace_observed_tokens(doc, events):
    events = tuple(events)
    return replace(doc, events=events, target=symbolic_queries(events[:doc.query + 1])[doc.query])


def _grade(predictions, documents):
    component_correct = [0, 0]
    component_count = [0, 0]
    exact = 0
    for predicted, doc in zip(predictions, documents, strict=True):
        correct = True
        for component, answer in enumerate(doc.target):
            if answer != NONE:
                matches = predicted[component] == answer
                component_correct[component] += int(matches)
                component_count[component] += 1
                correct &= matches
        exact += int(correct)
    return {"exact_correct": exact, "documents": len(documents), "recall_correct": component_correct[0],
            "recall_count": component_count[0], "tracking_correct": component_correct[1],
            "tracking_count": component_count[1]}


@torch.no_grad()
def _predict(model, documents):
    with evaluation_scope(model):
        return query_logits(model, make_batch(documents))


def _remote_label_edit(doc, *, anchored):
    events = list(doc.events)
    prefix = events[:doc.query]
    if anchored:
        addressed = next(event[1] for event in reversed(prefix) if event[0] == ANCHOR)
        position = max(i for i, event in enumerate(prefix) if event[:2] == (WRITE, addressed))
        increment = (events[position][3] + 1) % CLASSES
    else:
        tracked = events[doc.query][2]
        position = next(i for i, event in enumerate(prefix) if (event[0], event[2]) == (ADD, tracked))
        increment = events[position][3] % (CLASSES - 1) + 1
    events[position] = (*events[position][:3], increment)
    return _replace_observed_tokens(doc, events), doc.query - position


def _receptive_field_control(model, documents, lookback, *, anchored):
    edited = [_remote_label_edit(doc, anchored=anchored) for doc in documents]
    alternates, distances = zip(*edited, strict=True)
    suffix_equal, label_changed = 0, 0
    for doc, other in zip(documents, alternates, strict=True):
        start = doc.query - lookback
        suffix_equal += int(doc.events[start:doc.query + 1] == other.events[start:other.query + 1])
        base_label = symbolic_queries(doc.events[:doc.query + 1])[doc.query]
        label_changed += int(base_label != other.target)
    logits = _predict(model, (*documents, *alternates))
    first, second = logits.split(len(documents))
    before, after = first.argmax(-1).tolist(), second.argmax(-1).tolist()
    def exact(prediction, target):
        return all(observed == answer for observed, answer in zip(prediction, target, strict=True) if answer != NONE)

    correct_on_both = sum(exact(left, doc.target) and exact(right, other.target)
                          for left, right, doc, other in zip(before, after, documents, alternates, strict=True))
    paired_matches = (first == second).flatten(1).all(1)
    return {
        "pairs": len(documents), "receptive_field_including_query_tokens": lookback + 1,
        "remote_edit_distance_min": min(distances), "remote_edit_distance_max": max(distances),
        "same_suffix_pairs": suffix_equal, "different_oracle_label_pairs": label_changed,
        "bitwise_equal_logits_pairs": int(paired_matches.sum()),
        "max_absolute_logit_difference": float((first - second).abs().max()),
        "original_model_accuracy": _grade(before, documents), "alternate_model_accuracy": _grade(after, alternates),
        "model_correct_on_both": correct_on_both,
        "passed": min(distances) > lookback and suffix_equal == label_changed == len(documents)
        and bool(paired_matches.all()) and correct_on_both == 0,
    }


def _ssm_key_load_control(model, documents):
    by_load = {}
    for load in range(1, KEYS + 1):
        transformed = []
        for doc in documents:
            retained = [doc.events[doc.query][1]]
            for event in doc.events[:doc.query]:
                if event[0] == WRITE and event[1] not in retained and len(retained) < load:
                    retained.append(event[1])
            if len(retained) != load:
                continue
            prefix = [(NOISE, key, track, payload) if op == WRITE and key not in retained else (op, key, track, payload)
                      for op, key, track, payload in doc.events[:doc.query]]
            edited = _replace_observed_tokens(doc, (*prefix, *doc.events[doc.query:]))
            if edited.target != doc.target:
                raise ValueError("SSM 干扰键探针改写了查询键的标签")
            transformed.append(edited)
        if transformed:
            by_load[str(load)] = _grade(_predict(model, transformed).argmax(-1).tolist(), transformed)
    return {"recall_by_distinct_write_keys": by_load,
            "intervention": "同一 T192 校准文档保留查询键和指定数目的干扰写键，其余写操作替为噪声；序列长度、查询及因果标签不变。",
            "limitation": "探针同时改变有效写操作比例，最多四键，只量化已训练 SSM 的行为，无法证明连续状态的容量上界或溢出。"}


def causal_controls(models, calibration, config):
    """Keep controls in held-out calibration and outside all training and selection."""
    if not calibration or any(doc.split != "calibration" or doc.task >= 4 for doc in calibration):
        raise ValueError("独立科学对照只使用四类校准文档")
    symbolic = {}
    for length in sorted({len(doc.events) for doc in calibration}):
        symbolic[str(length)] = {}
        for index, name in enumerate(TASKS[:4]):
            subset = tuple(doc for doc in calibration if doc.task == index and len(doc.events) == length)
            labels = [symbolic_queries(doc.events[:doc.query + 1])[doc.query] for doc in subset]
            symbolic[str(length)][name] = _grade(labels, subset)
    long_tasks = {index: tuple(doc for doc in calibration if doc.task == index and len(doc.events) == 192)
                  for index in (0, 1, 2)}
    return {
        "symbolic_positive_reference": {
            "scores": symbolic,
            "input": "可见原始 token 前缀；求解器没有样本标签、任务 ID、批次分组或模型参数。",
            "formula": "写入更新 V[k]=v；加法更新 S[k]=(S[k]+v) mod 4；锚点更新 a=k；查询读取 V[k 或 a] 和/或 S[k]。",
            "integer_state_slots": 2 * KEYS + 1,
            "state_scope": "4 个键值、4 个模状态和 1 个锚点的概念整数状态，与受训练模型预算分开记录。",
            "included_in_model_ranking": False,
        },
        "bounded_attention_counterfactual": _receptive_field_control(
            models["pure_bounded_attn"], long_tasks[1], config.layers * (config.window - 1), anchored=True),
        "local_conv_counterfactual": _receptive_field_control(
            models["local_conv"], long_tasks[2], config.layers * (CausalDepthwiseConv.kernel_size - 1), anchored=False),
        "ssm_key_load": _ssm_key_load_control(models["pure_mamba_ssm"], long_tasks[0]),
        "feeds_training_selection_or_distillation": False,
    }
