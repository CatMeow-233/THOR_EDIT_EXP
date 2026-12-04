"""Five paired arms over offline models and three held-out NLU suites."""

from collections import defaultdict
import hashlib
import math
from statistics import mean, median
import sys
from time import perf_counter

import numpy as np
import torch

from .causal import Backbone, verified_pair
from .guards import BackwardForbidden, ProtocolError, frozen_autograd_guard
from .nlu_suites import Item, assert_disjoint, build_split
from .online_audit import (
    CommittedScoreAudit, assert_future_invariance, audit_control_storage, audit_full_vocabulary, audit_mixer_score,
    audit_observation, audit_prefix, run_negative_controls,
)
from .online_models import CausalFrame, OnlinePredictor, Prediction
from .pretrained import GPT2, QWEN, model_sha256, try_local_pretrained
from .ttt_baseline import OutputHeadTTT


FROZEN = ("frozen", "fixed_cache", "mixer", "mixer_sse")
ARMS = (*FROZEN, "ttt")
CANDIDATES = {
    "frozen": ({}, {}),
    "fixed_cache": ({"fixed_weight": 0.10}, {"fixed_weight": 0.25}),
    "mixer": ({"learning_rate": 0.08}, {"learning_rate": 0.16}),
    "mixer_sse": ({"learning_rate": 0.08}, {"learning_rate": 0.16}),
    "ttt": ({"learning_rate": 0.25}, {"learning_rate": 0.80}),
}
BLOCK_SIZE = 16
DEVELOPMENT_SEED = 809


def _predictor(backbone, method, settings):
    return OnlinePredictor(backbone.vocab, method, hidden_size=backbone.width,
                           cache_size=128, **settings)


def _require_accounted_state(predictor):
    if type(predictor) is not OnlinePredictor:
        raise ProtocolError("预测器的额外类型状态未纳入存储审计")
    for state in (predictor, predictor._stats, predictor._neural, predictor._mixer, predictor._sse):
        if getattr(state, "__dict__", {}):
            raise ProtocolError("预测器包含未登记的实例字典")


def _adapter(backbone, settings):
    return OutputHeadTTT(backbone.width, backbone.vocab, seed=5293, block_size=BLOCK_SIZE, **settings)


def _classification(probabilities, gold):
    winner = int(np.argmax(probabilities))
    targets = np.arange(len(probabilities)) == gold
    return {
        "nll": -math.log(float(probabilities[gold])),
        "brier": float(np.square(probabilities - targets).sum()),
        "confidence": float(probabilities[winner]), "correct": winner == gold,
    }


def _summary(records):
    bins = [[0, 0.0, 0] for _ in range(10)]
    for row in records:
        slot = bins[min(int(10 * row["confidence"]), 9)]
        slot[0] += 1
        slot[1] += row["confidence"]
        slot[2] += int(row["correct"])
    denominator = len(records)
    return {
        "n": denominator, "correct": sum(int(row["correct"]) for row in records),
        "accuracy": mean(int(row["correct"]) for row in records),
        "nll": mean(row["nll"] for row in records), "brier": mean(row["brier"] for row in records),
        "ece_10_equal_width": sum(abs(confidence - correct) for _, confidence, correct in bins) / denominator,
        "ece_bins_n_confidence_sum_correct": bins,
    }


def _answer_result(item, scores, suffixes):
    ordered = sorted(range(len(scores)), key=lambda i: item.options[i])
    sorted_scores = np.array([scores[i] for i in ordered], dtype=np.float64)
    probability = np.exp(sorted_scores - sorted_scores.max())
    probability /= probability.sum()
    inverse = {index: rank for rank, index in enumerate(ordered)}
    gold = inverse[item.gold]
    winner = ordered[int(probability.argmax())]
    return {
        **_classification(probability, gold), "item": item.key, "family": item.family,
        "pair": item.pair, "fingerprint": item.content_hash(), "options": list(item.options),
        "gold_index": item.gold, "predicted_index": winner, "option_token_ids": suffixes,
        "option_full_sequence_log_likelihood": scores,
        "option_probabilities": [float(probability[inverse[i]]) for i in range(len(scores))],
    }


def _step(predictor, position, logits, hidden, token, *, metrics, learn=True, audit=None):
    raw = np.asarray(memoryview(logits).toreadonly())
    frame = CausalFrame(position, position - 1, raw, hidden)
    if frame.log_probs is not raw:
        audit_full_vocabulary(frame, raw)
    if audit is not None:
        return audit.step(predictor, frame, token, metrics=metrics, learn=learn)
    start = perf_counter()
    prediction = predictor.score(frame)
    score_time = perf_counter() - start
    record = prediction.metrics(token) if metrics else None
    log_probability = prediction.log_probability(token)
    start = perf_counter()
    predictor.observe(token, position=position, learn=learn)
    return record, log_probability, score_time, perf_counter() - start


def _continuation_logits(backbone, prepared):
    first = backbone.project(prepared.prefix_hidden[-1:]).numpy()
    rows = []
    for hidden in prepared.branch_hidden:
        rest = backbone.project(hidden[1:]).numpy() if len(hidden) > 1 else None
        rows.append(np.concatenate((first, rest)) if rest is not None else first)
    return rows


def evaluate(backbone, prepared, selected, *, shared_prefix_logits=None, shared_branch_logits=None):
    """All arms share the exact projected rows. The target enters only after score."""
    frozen = {method: _predictor(backbone, method, selected[method])
              for method in FROZEN if method in selected}
    for predictor in frozen.values():
        _require_accounted_state(predictor)
    audits = {name: CommittedScoreAudit() for name in ("mixer", "mixer_sse") if name in frozen}
    initial_frozen = {name: hashlib.sha256(b"".join(predictor.control_snapshot())).hexdigest()
                      for name, predictor in frozen.items()}
    adapter = _adapter(backbone, selected["ttt"]) if "ttt" in selected else None
    initial = adapter.state_sha256() if adapter else None
    records = {method: [] for method in selected}
    timings = {method: {"score_seconds": 0.0, "scoring_with_independent_audit_seconds": 0.0,
                        "guarded_observe_seconds": 0.0} for method in frozen}
    stream = prepared.item.family == "C"
    for start in range(0, len(prepared.tokens), BLOCK_SIZE):
        tokens = prepared.tokens[start:start + BLOCK_SIZE]
        features = prepared.prefix_hidden[start:start + len(tokens)]
        with frozen_autograd_guard():
            logits = (backbone.project(features) if shared_prefix_logits is None
                      else shared_prefix_logits[start:start + len(tokens)])
            np_logits = logits.numpy()
            np_features = features.float().numpy()
            for name, predictor in frozen.items():
                for i, token in enumerate(tokens):
                    row, _, score_time, update_time = _step(
                        predictor, start + i, np_logits[i], np_features[i], token,
                        metrics=stream, audit=audits.get(name))
                    score_key = "scoring_with_independent_audit_seconds" if name in audits else "score_seconds"
                    timings[name][score_key] += score_time
                    timings[name]["guarded_observe_seconds"] += update_time
                    if stream:
                        records[name].append(row)
        if adapter:
            scores = adapter.predict(logits, features, retain_graph=True)
            if stream:
                normalized = torch.log_softmax(scores.detach(), dim=-1).numpy()
                records["ttt"].extend(Prediction(start + i, normalized[i]).metrics(token)
                                      for i, token in enumerate(tokens))
            adapter.learn_arrived(scores, tokens)

    storage = {}
    branch_audits = defaultdict(list)
    with frozen_autograd_guard():
        for name, predictor in frozen.items():
            _require_accounted_state(predictor)
            storage[name] = audit_control_storage(predictor)
            if name in audits:
                storage[name]["score_audit"] = audits[name].storage_report()
            storage[name]["controller_initial_sha256"] = initial_frozen[name]
            storage[name]["controller_final_sha256"] = hashlib.sha256(
                b"".join(predictor.control_snapshot())).hexdigest()
            audit_prefix(predictor, prepared.tokens,
                         hidden_rows=prepared.prefix_hidden[:len(prepared.tokens)].float().numpy()
                         if name == "fixed_cache" else None)

    if stream:
        result = {name: {**_summary(rows), "perplexity": math.exp(mean(row["nll"] for row in rows)),
                         "vocabulary_size": backbone.vocab} for name, rows in records.items()}
    else:
        scores = {method: [] for method in selected}
        with frozen_autograd_guard():
            branch_logits = (_continuation_logits(backbone, prepared) if shared_branch_logits is None
                             else shared_branch_logits)
            for name, predictor in frozen.items():
                parent = predictor.fingerprint()
                controls = predictor.control_snapshot()
                for ids, features, logits in zip(prepared.options, prepared.branch_hidden, branch_logits):
                    branch = predictor.fork()
                    audit = audits[name].fork() if name in audits else None
                    total = 0.0
                    for i, token in enumerate(ids):
                        _, value, score_time, update_time = _step(
                            branch, len(prepared.tokens) + i, logits[i], features[i].float().numpy(),
                            token, metrics=False, learn=False, audit=audit)
                        total += value
                        score_key = "scoring_with_independent_audit_seconds" if audit else "score_seconds"
                        timings[name][score_key] += score_time
                        timings[name]["guarded_observe_seconds"] += update_time
                    if audit:
                        branch_audits[name].append({"option_verified_tokens": len(ids), **audit.storage_report()})
                    if controls != branch.control_snapshot() or parent != predictor.fingerprint():
                        raise ProtocolError("选项评分改变了正式适应状态或其他分支")
                    scores[name].append(total)
        if adapter:
            digest = adapter.state_sha256()
            for ids, features, logits in zip(prepared.options, prepared.branch_hidden, branch_logits):
                outputs = adapter.predict(torch.from_numpy(logits), features)
                values = torch.log_softmax(outputs, dim=-1)
                scores["ttt"].append(float(values[torch.arange(len(ids)), list(ids)].sum()))
            if adapter.state_sha256() != digest:
                raise ProtocolError("TTT 选项评分写入了适配权重")
        result = {name: _answer_result(prepared.item, values, prepared.options) for name, values in scores.items()}

    ttt_report = adapter.report() if adapter else None
    if ttt_report is not None:
        ttt_report["adapter_initial_sha256"] = initial
        ttt_report["updated"] = initial != ttt_report["adapter_sha256"]
        if not ttt_report["updated"] or ttt_report["trained_tokens"] != len(prepared.tokens):
            raise ProtocolError("TTT 动态更新没有按已到达 token 写入适配参数")
    return result, {"frozen_online_wall": timings, "storage": storage, "ttt": ttt_report,
                    "option_branch_score_audits": dict(branch_audits),
                    "natural_tokens": len(prepared.tokens),
                    "answer_branch_tokens": sum(map(len, prepared.options))}, records


def _prepare(backbone, items):
    groups = ([items[0]], [items[1]], items[2:-1], [items[-1]])
    return [prepared for group in groups for prepared in backbone.prepare(group)]


def _choose(backbone, items):
    started = perf_counter()
    with frozen_autograd_guard():
        documents = []
        for prepared in _prepare(backbone, items):
            natural = prepared.prefix_hidden[:len(prepared.tokens)]
            prefix_logits = torch.cat([backbone.project(rows) for rows in natural.split(BLOCK_SIZE)])
            branch_logits = _continuation_logits(backbone, prepared) if prepared.options else None
            documents.append((prepared, prefix_logits, branch_logits))
    precompute_seconds = perf_counter() - started
    scores, chosen = {}, {}
    for name, options in CANDIDATES.items():
        candidates = []
        for i, settings in enumerate(options):
            start = perf_counter()
            nll_by_family = defaultdict(list)
            for doc, prefix, branches in documents:
                metrics, _, _ = evaluate(backbone, doc, {name: settings}, shared_prefix_logits=prefix,
                                         shared_branch_logits=branches)
                nll_by_family[doc.item.family].append(metrics[name]["nll"])
            suite_nll = {family: mean(rows) for family, rows in nll_by_family.items()}
            candidates.append({"candidate": i, "settings": settings, "nll": mean(suite_nll.values()),
                               "suite_nll": suite_nll,
                               "trial_wall_seconds": perf_counter() - start})
        selected = min(candidates, key=lambda row: (row["nll"], row["candidate"]))
        scores[name] = {"trials": candidates, "selected_candidate": selected["candidate"]}
        chosen[name] = selected["settings"]
    tied = ("mixer", "mixer_sse")
    joint = min(range(len(CANDIDATES["mixer"])), key=lambda i: (
        mean(scores[name]["trials"][i]["nll"] for name in tied), i))
    for name in tied:
        scores[name]["selected_candidate"] = joint
        chosen[name] = CANDIDATES[name][joint]
    return chosen, scores, precompute_seconds


def _arm_trap_negative_controls():
    tensor = torch.tensor(1.0, requires_grad=True)
    bound = (tensor.backward, torch.autograd.backward, torch.autograd.grad,
             torch.autograd.Variable._execution_engine.run_backward)
    arguments = ((), (tensor,), (tensor, tensor), ((tensor,), (torch.ones_like(tensor),), False, False, (), True, True))
    results = []
    reference_hook = sys.getprofile()
    for function, args in zip(bound, arguments):
        try:
            with frozen_autograd_guard():
                function(*args)
        except BackwardForbidden:
            results.append(True)
        else:
            raise ProtocolError("提前绑定的反向入口避过了冻结守卫")
    try:
        with frozen_autograd_guard():
            raise LookupError("injected non-autograd error")
    except LookupError:
        if sys.getprofile() is not reference_hook or not torch.is_grad_enabled():
            raise ProtocolError("异常后未恢复正常 autograd 状态")
    (tensor * 2).backward()
    return {"all_early_bound_functions_rejected": all(results), "exception_cleanup_and_real_backward": True}


def causal_audit(backbone):
    base = ("This quiet cobalt compass stays above the silver table. "
            "The compass measures cobalt in the same way every day. ")
    tokens = tuple(backbone.tokenizer.encode(base * 5, add_special_tokens=False))
    cut = 66
    alternate = tokens[:cut] + tuple((token + 17) % backbone.vocab for token in tokens[cut:])
    with frozen_autograd_guard():
        a, b = verified_pair(backbone, tokens, alternate, cut)
        for name in FROZEN:
            def frame(rows, position):
                return CausalFrame(position, position - 1, rows[0][position], rows[1][position])

            assert_future_invariance(lambda: _predictor(backbone, name, {}), tokens, alternate,
                                     lambda p: frame(a, p), lambda p: frame(b, p), through=cut)
        live = _predictor(backbone, "mixer_sse", {})
        for p in range(3):
            raw = frame(a, p)
            audit_full_vocabulary(raw, a[0][p])
            audit_mixer_score(live, raw)
            audit_observation(live, tokens[p], position=p)
        try:
            verified_pair(backbone, tokens, alternate, cut, injected_shift=1)
        except ProtocolError:
            rejected = True
        else:
            raise ProtocolError("真实偷读注入未被拒绝")
        option_item = Item("causal-multitoken", "A", "A label for the old instrument is:",
                           (" cobalt compass key", " silver recording axis"), 0)
        prepared = backbone.prepare([option_item])[0]
        scoped = _continuation_logits(backbone, prepared)
        differences = []
        for suffix, forked in zip(prepared.options, scoped):
            full_hidden, _ = backbone.features([(backbone.bos, *prepared.tokens, *suffix[:-1])])
            complete = backbone.project(full_hidden[0, -len(suffix):])
            children = torch.from_numpy(forked)
            rows = torch.arange(len(suffix))
            expected = torch.log_softmax(complete, dim=-1)[rows, list(suffix)].sum()
            actual = torch.log_softmax(children, dim=-1)[rows, list(suffix)].sum()
            error = abs(float(actual - expected))
            if len(suffix) <= 1 or error > 0.002:
                raise ProtocolError(f"缓存选项的完整似然未通过独立重算 {error}")
            differences.append(error)
    return {"cut": cut, "comparisons_per_arm": cut + 1,
            "actual_hidden_and_logit_bytes_invariant": True, "prediction_and_control_bytes_invariant": True,
            "forged_metadata_with_true_future_row_rejected": rejected,
            "independent_full_sequence_option_nll_absolute_errors": differences}


def _independent(backbone, selected, stream_item):
    # The short shared content is evaluated afresh under each method. No rows reused across methods.
    item = Item("latency", "C", stream_item.segments[0].split(".")[0] + ".")
    repeats = defaultdict(list)
    for rotation in (0, 2, 4):
        for name in (*ARMS[rotation:], *ARMS[:rotation]):
            forward_before = backbone.report()
            start = perf_counter()
            with frozen_autograd_guard():
                prepared = backbone.prepare([item])[0]
            _, costs, _ = evaluate(backbone, prepared, {name: selected[name]})
            elapsed = perf_counter() - start
            pure_backbone = sum(
                backbone.report()[key] - forward_before[key]
                for key in ("feature_wall_seconds", "vocab_projection_wall_seconds"))
            repeats[name].append({
                "seconds": elapsed, "tokens": len(prepared.tokens), "milliseconds_per_token":
                    1000 * elapsed / len(prepared.tokens),
                "backbone_feature_and_head_wall_seconds": pure_backbone, "arm_timing": costs,
            })
    return {
        name: {"trials": rows, "milliseconds_per_token_median": median(
            row["milliseconds_per_token"] for row in rows),
            "extra_milliseconds_per_token_median_paired_vs_frozen": median(
                row["milliseconds_per_token"] - base["milliseconds_per_token"]
                for row, base in zip(rows, repeats["frozen"])),
        } for name, rows in repeats.items()
    }


def _drift(backbone, settings, stream_item):
    old, *shift = stream_item.segments
    old_train, old_holdout = old.split(". ", 1)
    texts = [old_train + ".", *shift, old_holdout]
    items = [Item(f"drift-{i}", "C", text) for i, text in enumerate(texts)]
    with frozen_autograd_guard():
        prepared = backbone.prepare(items)
        rows = [(backbone.project(item.prefix_hidden), item.prefix_hidden, item.tokens) for item in prepared]
    old_training, *middle, heldout = rows
    carry = _adapter(backbone, settings)
    reset = _adapter(backbone, settings)

    def learn(adapter, row):
        logits, hidden, ids = row
        for start in range(0, len(ids), BLOCK_SIZE):
            batch = ids[start:start + BLOCK_SIZE]
            scores = adapter.predict(logits[start:start + len(batch)], hidden[start:start + len(batch)],
                                     retain_graph=True)
            adapter.learn_arrived(scores, batch)

    def old_nll(adapter):
        logits, hidden, ids = heldout
        return float(torch.nn.functional.cross_entropy(adapter.predict(logits, hidden), torch.tensor(ids)))

    reset_initial = reset.state_sha256()
    cold = old_nll(reset)
    learn(carry, old_training)
    adapted = old_nll(carry)
    for row in middle:
        learn(carry, row)
        reset.reset()
        learn(reset, row)
    reset_before_old_eval = old_nll(reset)
    reset.reset()
    return {"heldout_tokens": len(heldout[-1]), "intervening_documents": len(middle),
            "old_nll_cold": cold, "old_nll_after_old_adaptation": adapted,
            "old_nll_after_new_domains_carry": old_nll(carry),
            "old_nll_after_last_domain_only": reset_before_old_eval,
            "old_nll_with_reset": old_nll(reset), "reset_recovers_initial_bytes": reset.state_sha256() == reset_initial,
            "old_domain_drift_nll": old_nll(carry) - adapted, "carry": carry.report()}


def _family_result(items, stream):
    paired = defaultdict(list)
    for row in items["B"]:
        paired[row["pair"]].append(row)
    b = _summary(items["B"])
    b["wording_pairs"] = sum(len(group) == 2 for group in paired.values())
    b["both_correct_pairs"] = sum(len(group) == 2 and all(row["correct"] for row in group)
                                  for group in paired.values())
    b["negation"] = _summary([row for row in items["B"] if row["pair"].startswith("negation")])
    b["counterfactual"] = _summary([row for row in items["B"] if row["pair"].startswith("counterfactual")])
    c = _summary(stream)
    c["perplexity"] = math.exp(c["nll"])
    a = _summary(items["A"])
    a["entity_bindings"] = _summary([row for row in items["A"] if row["item"].endswith("-entities")])
    a["code_and_rule"] = _summary([row for row in items["A"] if row["item"].endswith("-code-rule")])
    return {"A": a, "B": b, "C": c}


def _model_run(pretrained, evidence, development, formal):
    model, tokenizer = pretrained
    shared = Backbone(model, tokenizer)
    audit = causal_audit(shared)
    fit_started = perf_counter()
    selected, search, dev_forward_wall = _choose(shared, development)
    fit_wall = perf_counter() - fit_started
    seed_rows, merged, streams = {}, {arm: {"A": [], "B": []} for arm in ARMS}, defaultdict(list)
    for seed, items in formal.items():
        started = perf_counter()
        with frozen_autograd_guard():
            prepared = _prepare(shared, items)
        detail = {name: {"A": [], "B": []} for name in ARMS}
        stream_metrics = {}
        costs = []
        for doc in prepared:
            reports, ledger, per_token = evaluate(shared, doc, selected)
            costs.append({"key": doc.item.key, **ledger})
            for name, report in reports.items():
                if doc.item.family == "C":
                    stream_metrics[name] = report
                    streams[name].extend(per_token[name])
                else:
                    detail[name][doc.item.family].append(report)
                    merged[name][doc.item.family].append(report)
        per_seed = {}
        for name in ARMS:
            metrics = _family_result(detail[name], streams[name][-stream_metrics[name]["n"]:])
            per_seed[name] = {**metrics, "answer_items": detail[name], "C": stream_metrics[name]}
        seed_rows[str(seed)] = {"arms": per_seed, "documents": costs, "wall_seconds": perf_counter() - started}
        print(f"{evidence['repo']} seed {seed} {seed_rows[str(seed)]['wall_seconds']:.3f}s", flush=True)
    shared_cost = shared.report()
    independent = _independent(Backbone(model, tokenizer), selected, next(iter(formal.values()))[-1])
    drift = _drift(Backbone(model, tokenizer), selected["ttt"], next(iter(formal.values()))[-1])
    start = perf_counter()
    evidence["model_sha256_after"] = model_sha256(model)
    evidence["model_final_hash_wall_seconds"] = perf_counter() - start
    if evidence["model_sha256_after"] != evidence["model_sha256_before"]:
        raise ProtocolError("主干权重/缓冲区前后 SHA-256 改变")
    aggregates = {name: _family_result(merged[name], streams[name]) for name in ARMS}
    variability = {}
    for method in ("mixer", "mixer_sse"):
        variability[method] = {}
        for baseline in ("frozen", "fixed_cache", "ttt"):
            variability[method][baseline] = {
                family: {metric: [result["arms"][method][family][metric] - result["arms"][baseline][family][metric]
                                  for result in seed_rows.values()] for metric in ("accuracy", "nll", "brier")}
                for family in ("A", "B", "C")
            }
    return {"pretrained": evidence, "seed_results": seed_rows, "summary": aggregates,
            "paired_per_seed_differences": variability, "causal_audit": audit,
            "development": {"objective": "mean of A/B answer NLL and C full-vocabulary prequential NLL",
                            "candidate_count_per_arm": 2,
                            "shared_mixer_rate_selected_by_mean_nll_of_both_ablation_arms": True,
                            "same_development_logits_reused": True,
                            "native_trials_repeat_identical_no_parameter_config": True,
                            "shared_dev_forward_wall_seconds": dev_forward_wall,
                            "total_wall_seconds": fit_wall, "arms": search},
            "shared_backbone_including_development_and_audit": shared_cost,
            "independent_single_document_latency": independent, "ttt_no_reset_drift": drift}


def run(seeds, hub, *, quick=False):
    dev = {DEVELOPMENT_SEED: build_split("development", DEVELOPMENT_SEED)}
    formal = {seed: build_split("quick" if quick else "formal", seed) for seed in seeds}
    fingerprint = assert_disjoint(dev, formal)
    result = {"models": {}, "model_availability": {}, "split_fingerprints": fingerprint,
              "ablation": {"mixer": "online logistic mixture", "mixer_sse": "same mixture plus SSE"}}
    traps = _arm_trap_negative_controls()
    negatives = run_negative_controls()
    if not all(negatives.values()):
        raise ProtocolError(f"在线预测器反例未全部通过 {negatives}")
    fixtures = []
    for spec in (GPT2, QWEN):
        pretrained, evidence = try_local_pretrained(spec, hub)
        result["model_availability"][spec.repo] = evidence
        if pretrained is not None:
            fixtures.append((pretrained, evidence))
        print(f"{spec.repo}: {evidence['status']}", flush=True)
    if not fixtures:
        raise ProtocolError("没有离线验证通过的真实主干")
    for pretrained, evidence in fixtures:
        result["models"][evidence["repo"]] = _model_run(pretrained, evidence, dev[DEVELOPMENT_SEED], formal)
    result["gates"] = {"pass": True, "offline_pretrained_all_available": all(
        spec.repo in result["models"] for spec in (GPT2, QWEN)),
        "evaluated_models_real_and_bitwise_frozen": True, "causal_audit_pass": True,
        "disjoint_development_and_formal_fingerprints": True, "zero_autograd_negative_controls": traps,
        "online_negative_controls": negatives, "same_items_and_option_token_ids": True,
        "isolated_answer_forks_and_no_option_learning": True, "ttt_real_backward_and_parameter_write": True,
        "production_full_vocabulary_guard_active": True, "production_controller_updates_verified": True,
        "production_storage_inventory_guard_active": True,
        "production_full_prefix_transition_reads_and_writes_verified": True,
        "production_full_vocabulary_sse_transform_verified_on_every_adaptive_score": True}
    return result
