"""Train, evaluate, and account for both stages on one resident Qwen model."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from math import exp, isfinite
import random
import resource
import sys
from threading import Event, Thread
from time import perf_counter

import torch

from .guards import ProtocolError
from .real_tasks import build_tasks, verify_answer


@dataclass(frozen=True, slots=True)
class Protocol:
    quick: bool
    expert_steps: int
    population: int
    rl_updates: int
    max_new_tokens: int
    generations: int = 2
    expert_batch: int = 2
    expert_lr: float = 0.001
    lora_rank: int = 8
    lora_alpha: float = 16.0
    draws: int = 4
    rollout_prompts: int = 2
    temperature: float = 0.8
    top_p: float = 1.0
    eval_prompt_batch: int = 8
    use_eval_cache: bool = True
    collapse_macro_drop: float = 0.25
    collapse_lm_retention: float = 0.8

    @classmethod
    def for_mode(cls, quick):
        return cls(quick, 2 if quick else 16, 2 if quick else 6,
                   1 if quick else 4, 16 if quick else 24)


TRAIN = ("train_a", "train_b")
DEV = ("dev_a", "dev_b", "lm_dev")
HELDOUT = ("test_a", "test_b", "test_combo", "commonsense_test", "lm_test")
COMPARISONS = ("test_a", "test_b", "test_combo", "commonsense_test")
RL_NAMES = ("stage1_only", "standard_grpo", "psr_positive_only",
            "nsr_negative_only", "w_reinforce_cw_nsr")


def _rng(seed, label):
    return int.from_bytes(sha256(f"{seed}/{label}".encode()).digest()[:8], "big") % (2**63)


def split_seeds(seeds, rank, world_size):
    if world_size < 1 or not 0 <= rank < world_size or len(set(seeds)) != len(seeds):
        raise ProtocolError("非法种子分配")
    return tuple(seeds[rank::world_size])


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


class DeviceMeasurements:
    """Measure complete seed work and highest observed device allocation."""

    def __init__(self, device):
        self.device = device
        self.mps = {"active_sampled_bytes": 0, "driver_sampled_bytes": 0, "samples": 0}
        self.stop = Event()
        self.thread = None

    def _sample(self):
        self.mps["active_sampled_bytes"] = max(self.mps["active_sampled_bytes"],
                                                torch.mps.current_allocated_memory())
        self.mps["driver_sampled_bytes"] = max(self.mps["driver_sampled_bytes"],
                                                torch.mps.driver_allocated_memory())
        self.mps["samples"] += 1

    def _sample_loop(self):
        while not self.stop.wait(0.05):
            self._sample()

    def __enter__(self):
        _sync(self.device)
        self.t0 = perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if self.device.type == "mps":
            self._sample()
            self.thread = Thread(target=self._sample_loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        if self.thread:
            self.stop.set()
            self.thread.join()
            self._sample()
        _sync(self.device)
        self.wall = perf_counter() - self.t0

    def report(self):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result = {"wall_seconds": self.wall,
                  "cpu_rss_process_lifetime_high_water_bytes": rss if sys.platform == "darwin" else rss * 1024}
        if self.device.type == "mps":
            result["mps"] = {**self.mps, "sample_interval_seconds": 0.05,
                             "meaning": "Observed allocator active and Metal driver high-water samples; transient peaks may occur between samples."}
        if self.device.type == "cuda":
            result["cuda"] = {"native_allocated_peak_bytes": torch.cuda.max_memory_allocated(self.device),
                              "native_reserved_peak_bytes": torch.cuda.max_memory_reserved(self.device)}
        return result


class ForwardAudit:
    """Root eager forward counts from a hook independent of each method's counters."""

    def __init__(self, model):
        self.model = model
        self.scope = None
        self.rows = {}
        self.hook = None

    def _pre(self, module, args, kwargs):
        if self.scope is None:
            raise ProtocolError("根模型前向出现在未登记阶段")
        tokens = kwargs.get("input_ids")
        if tokens is None and args:
            tokens = args[0]
        if tokens is None or tokens.ndim != 2:
            raise ProtocolError("根模型前向未提供二维 input_ids")
        row = self.rows[self.scope]
        row["calls"] += 1
        row["sequence_rows"] += tokens.shape[0]
        row["physical_input_tokens"] += tokens.numel()
        row["grad_enabled_calls"] += int(torch.is_grad_enabled())
        row["cache_input_calls"] += int(kwargs.get("past_key_values") is not None)

    def __enter__(self):
        self.hook = self.model.register_forward_pre_hook(self._pre, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.hook.remove()

    @contextmanager
    def phase(self, name):
        previous = self.scope
        if name in self.rows:
            raise ProtocolError(f"阶段重复登记 {name}")
        self.rows[name] = dict.fromkeys(
            ("calls", "sequence_rows", "physical_input_tokens", "grad_enabled_calls", "cache_input_calls"), 0)
        self.scope = name
        try:
            yield self.rows[name]
        finally:
            self.scope = previous


def _forward_budget(events):
    def counts(rows):
        return {
            "calls": len(rows),
            "sequence_rows": sum(r["rows"] for r in rows),
            "physical_input_tokens": sum(r["physical_tokens"] for r in rows),
            "effective_input_tokens": sum(r["effective_tokens"] for r in rows),
            "cache_input_calls": sum(int(r["cache_reused"]) for r in rows),
            "prefix_tokens_reused": sum(r["prefix_tokens_reused"] for r in rows),
        }
    return {**counts(events), "by_kind": {
        kind: counts([row for row in events if row["kind"] == kind])
        for kind in sorted({row["kind"] for row in events})
    }}


def _completion_record(runtime, case, row):
    verification = verify_answer(case, row.text)
    count = len(row.completion_ids)
    if (not count or len(row.model_logprobs) != count or len(row.sampling_logprobs) != count
            or any(not isfinite(x) for x in (*row.model_logprobs, *row.sampling_logprobs))
            or row.eos == row.truncated):
        raise ProtocolError(f"生成没有完备的长度、停机或对数概率证据 {case.id}")
    tokenizer = runtime.tokenizer
    configured_eos = runtime.model.generation_config.eos_token_id
    stops = set(configured_eos if isinstance(configured_eos, (list, tuple)) else [configured_eos])
    stops.add(tokenizer.eos_token_id)
    if any(token in stops for token in row.completion_ids[:-1]) or (
        (row.completion_ids[-1] in stops) != row.eos
    ):
        raise ProtocolError(f"生成 EOS 与实际 token 不一致 {case.id}")
    confidence = exp(sum(row.model_logprobs) / count)
    return {
        "draw_index": row.draw_index,
        "text": row.text,
        "completion_ids": list(row.completion_ids),
        "model_token_logprob": list(row.model_logprobs),
        "behavior_token_logprob": list(row.sampling_logprobs),
        "model_confidence_geometric_mean_including_eos": confidence,
        "natural_eos": row.eos, "truncated": row.truncated, "stop_reason": row.stop_reason,
        **verification,
    }


def aggregate_generation(items, *, draws):
    count = len(items)
    denom = count * draws
    if not count or any([row["draw_index"] for row in item["draws"]] != list(range(draws))
                        for item in items):
        raise ProtocolError("候选分母或第一个采样槽不一致")
    raw = [row for item in items for row in item["draws"]]
    first = sum(int(item["draws"][0]["correct"]) for item in items)
    any_match = sum(any(row["correct"] for row in item["draws"]) for item in items)
    any_eos_match = sum(any(row["correct"] and row["natural_eos"] for row in item["draws"]) for item in items)
    field_counts = {key: sum(int(r[key]) for r in raw)
                    for key in ("natural_eos", "truncated", "garbled", "format_ok", "correct")}
    return {
        "question_denominator": count, "completion_denominator": denom,
        "pass_at_1_count": first, "pass_at_1": first / count,
        f"pass_at_{draws}_count": any_match, f"pass_at_{draws}": any_match / count,
        "any_naturally_terminated_exact_match_count": any_eos_match,
        "question_with_diverse_token_draws_count": sum(
            len({tuple(row["completion_ids"]) for row in item["draws"]}) > 1 for item in items),
        "completion_counts": field_counts,
        "completion_rates": {k: v / denom for k, v in field_counts.items()},
    }


def evaluate_generation(runtime, cases, *, seed, draws, max_new_tokens, temperature,
                        on_forward=None, use_cache=False, fixed_steps=False, batch_prompts=None):
    """Score every sampled response; public API also supports fixed-development search."""
    cases = tuple(cases)
    batch_prompts = len(cases) if batch_prompts is None else batch_prompts
    if not cases or batch_prompts < 1:
        raise ProtocolError("生成评测须提供样本与正批尺寸")
    events = []
    items = []
    started = perf_counter()
    for start in range(0, len(cases), batch_prompts):
        subset = cases[start:start + batch_prompts]
        sample_seed = _rng(seed, f"sample-batch-{start}")
        def record(row):
            events.append({**row, "task_start": start, "sample_seed": sample_seed})
            if on_forward is not None:
                on_forward(row)

        generated = runtime.generate(
            [case.prompt for case in subset], draws=draws, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=1.0, seed=sample_seed, on_forward=record,
            use_cache=use_cache, fixed_steps=fixed_steps,
        )
        expected = [(i, j) for i in range(len(subset)) for j in range(draws)]
        if [(row.prompt_index, row.draw_index) for row in generated] != expected:
            raise ProtocolError("模型输出行与固定题目／采样槽位不一致")
        for i, case in enumerate(subset):
            rows = generated[i * draws:(i + 1) * draws]
            if any(len(row.completion_ids) > max_new_tokens or (
                row.truncated and len(row.completion_ids) != max_new_tokens) for row in rows):
                raise ProtocolError(f"生成完成长度超出协议 {case.id}")
            items.append({
                "task_id": case.id, "expected": case.answer, "answer_style": case.answer_style,
                "sample_seed": sample_seed,
                "prompt_ids": list(rows[0].prompt_ids),
                "draws": [_completion_record(runtime, case, row) for row in rows],
            })
    return {"aggregate": aggregate_generation(items, draws=draws), "items": items,
            "budget": _forward_budget(events), "forward_events": events,
            "wall_seconds": perf_counter() - started}


@torch.no_grad()
def evaluate_lm(runtime, cases, *, on_forward=None):
    """Compute the old-domain token-weighted unconditional continuation NLL."""
    events = []
    items = []
    started = perf_counter()
    for case in cases:
        ids = runtime.encode_text(case.prompt)
        if len(ids) < 2:
            raise ProtocolError(f"旧域片段没有可评分 token {case.id}")
        logprobs = runtime.teacher_forcing(ids[:1], ids[1:])
        if len(logprobs) != len(ids) - 1:
            raise ProtocolError("旧域 token 分母不一致")
        values = [float(value) for value in logprobs.detach().cpu().tolist()]
        if any(not isfinite(value) for value in values):
            raise ProtocolError(f"旧域 NLL 输入非有限 {case.id}")
        event = {"kind": "old_lm", "step": len(items), "rows": 1,
                 "physical_tokens": len(values), "effective_tokens": len(values),
                 "cache_reused": False, "prefix_tokens_reused": 0, "active_rows": 1,
                 "input_shape": [1, len(values)]}
        events.append(event)
        if on_forward is not None:
            on_forward(event)
        items.append({"task_id": case.id, "source": case.source, "ids": ids,
                      "target_logprobs": values, "nll_sum": -sum(values),
                      "target_tokens": len(values)})
    nll_total = sum(item["nll_sum"] for item in items)
    tokens = sum(item["target_tokens"] for item in items)
    if not tokens:
        raise ProtocolError("旧域 NLL 分母为空")
    return {"nll": nll_total / tokens, "nll_sum": nll_total, "target_tokens": tokens,
            "document_count": len(items), "items": items, "budget": _forward_budget(events),
            "wall_seconds": perf_counter() - started}


def _score_model(runtime, heldout, seed, protocol, base_nll=None):
    generation = {
        group: evaluate_generation(
            runtime, heldout[group], seed=_rng(seed, group), draws=protocol.draws,
            max_new_tokens=protocol.max_new_tokens, temperature=protocol.temperature,
            batch_prompts=protocol.eval_prompt_batch, use_cache=protocol.use_eval_cache,
        )
        for group in COMPARISONS
    }
    lm = evaluate_lm(runtime, heldout["lm_test"])
    lm["retention_ratio"] = 1.0 if base_nll is None else exp(base_nll - lm["nll"])
    return {**generation, "lm_test": lm}


def _eval_checks(report, observed):
    budgets = [row["budget"] for row in report.values()]
    dimensions = ("calls", "sequence_rows", "physical_input_tokens", "cache_input_calls")
    if any(sum(budget[key] for budget in budgets) != observed[key] for key in dimensions):
        raise ProtocolError(f"评估账本与根模型 hook 不符 {observed}")
    if observed["grad_enabled_calls"]:
        raise ProtocolError("评估阶段出现可微前向")


def _train_batches(tasks, seed, count):
    streams = [list(tasks[key]) for key in TRAIN]
    for key, stream in zip(TRAIN, streams, strict=True):
        random.Random(_rng(seed, f"training-rollouts/{key}")).shuffle(stream)
    return tuple(tuple(stream[i] for stream in streams) for i in range(count))


def _qa_macro(report, metric):
    return sum(report[key]["aggregate"][metric] for key in ("test_a", "test_b")) / 2


def _compare_heldout(report, reference, protocol):
    return {
        "pass_at_1_change": {key: report[key]["aggregate"]["pass_at_1"] -
                              reference[key]["aggregate"]["pass_at_1"] for key in COMPARISONS},
        "pass_at_4_change": {key: report[key]["aggregate"]["pass_at_4"] -
                              reference[key]["aggregate"]["pass_at_4"] for key in COMPARISONS},
        "macro_ab_pass_at_1_change": _qa_macro(report, "pass_at_1") - _qa_macro(reference, "pass_at_1"),
        "nll_change": report["lm_test"]["nll"] - reference["lm_test"]["nll"],
        "retention_vs_stage_start": exp(reference["lm_test"]["nll"] - report["lm_test"]["nll"]),
        "preregistered_collapse": (
            _qa_macro(reference, "pass_at_1") - _qa_macro(report, "pass_at_1") >= protocol.collapse_macro_drop
            or exp(reference["lm_test"]["nll"] - report["lm_test"]["nll"]) < protocol.collapse_lm_retention),
    }


def run_seed(runtime, tasks, seed, protocol):
    from .blackbox_merger import MergeConfig, run_merger
    from .negative_rl import RLConfig, run_arms

    runtime.restore_base()
    runtime.assert_frozen()
    initial = runtime.weight_fingerprint()
    development = {key: tasks[key] for key in DEV}
    heldout = {key: tasks[key] for key in HELDOUT}
    with DeviceMeasurements(runtime.device) as measures, ForwardAudit(runtime.model) as forward:
        experts, expert_walls = {}, {}
        for domain, key in zip(("a", "b"), TRAIN, strict=True):
            with forward.phase(f"expert_train_{domain}"):
                t0 = perf_counter()
                experts[domain] = runtime.train_expert(
                    tasks[key], seed=_rng(seed, f"sft/{domain}"), steps=protocol.expert_steps,
                    batch_size=protocol.expert_batch, lr=protocol.expert_lr, rank=protocol.lora_rank,
                    alpha=protocol.lora_alpha,
                )
                _sync(runtime.device)
                expert_walls[domain] = perf_counter() - t0
            if runtime.weight_fingerprint() != initial:
                raise ProtocolError("专家训练后基础权重没有精确恢复")
            print(f"seed={seed} expert={domain} wall={expert_walls[domain]:.3f}s", flush=True)
        t0 = perf_counter()
        merge_config = MergeConfig(population_size=protocol.population, generations=protocol.generations,
                                   max_new_tokens=protocol.max_new_tokens, use_cache=protocol.use_eval_cache)
        with forward.phase("merger_development"):
            merge = run_merger(runtime, experts["a"], experts["b"], development,
                               seed=seed, config=merge_config)
        _sync(runtime.device)
        merger_wall = perf_counter() - t0
        print(f"seed={seed} merger={merge.selected_arm}[{merge.selected_index}] wall={merger_wall:.3f}s", flush=True)
        if forward.rows["merger_development"]["grad_enabled_calls"]:
            raise ProtocolError("黑箱合并有可微根模型前向")
        if runtime.weight_fingerprint() != initial:
            raise ProtocolError("合并开发后基础权重没有精确恢复")

        with forward.phase("heldout/base") as audit:
            base = _score_model(runtime, heldout, seed, protocol)
        _eval_checks(base, audit)
        reference_nll = base["lm_test"]["nll"]
        eval_counter = 0

        def evaluate(runtime):
            nonlocal eval_counter
            phase = f"heldout/rl/{eval_counter}"
            eval_counter += 1
            with forward.phase(phase) as audit:
                row = _score_model(runtime, heldout, seed, protocol, reference_nll)
            _eval_checks(row, audit)
            print(f"seed={seed} rl_heldout={RL_NAMES[eval_counter - 1]} forwards={audit['calls']}", flush=True)
            return row

        t0 = perf_counter()
        rl_config = RLConfig(draws=protocol.draws, max_new_tokens=protocol.max_new_tokens,
                             temperature=protocol.temperature, top_p=protocol.top_p,
                             use_cache=protocol.use_eval_cache)
        train_batches = _train_batches(tasks, seed, protocol.rl_updates)
        with forward.phase("rl_train"):
            rl = run_arms(runtime, merge.deltas, train_batches, seed=seed,
                          config=rl_config, verify=verify_answer, evaluate=evaluate)
        _sync(runtime.device)
        rl_wall = perf_counter() - t0
        if eval_counter != len(RL_NAMES) or set(rl) != set(RL_NAMES):
            raise ProtocolError("第二阶段未完成所有配对臂")
        if runtime.weight_fingerprint() != initial:
            raise ProtocolError("第二阶段未精确恢复基础权重")

        stage1_models = {"base": base}
        t0 = perf_counter()
        for name, deltas in {
            "expert_a": experts["a"].deltas, "expert_b": experts["b"].deltas,
            **merge.arm_deltas,
        }.items():
            with runtime.use_delta(deltas):
                with forward.phase(f"heldout/stage1/{name}") as audit:
                    row = _score_model(runtime, heldout, seed, protocol, reference_nll)
                _eval_checks(row, audit)
                stage1_models[name] = row
        _sync(runtime.device)
        stage1_eval_wall = perf_counter() - t0
        runtime.assert_frozen()
        if runtime.weight_fingerprint() != initial:
            raise ProtocolError("留出评测后基础权重没有精确恢复")
    oracle = {"test_a": "expert_a", "test_b": "expert_b", "test_combo": "linear_half",
              "combo_is_upper_bound": False,
              "definition": "A/B 按题域指派专家。组合与朴素等权合并是同次评测，不适用作上限。两专家各自的组合原始输出独立列出。"}
    reference = rl["stage1_only"]["heldout"]
    selected_check = {key: (
        stage1_models[merge.selected_arm][key]["items"] == reference[key]["items"])
        for key in COMPARISONS}
    if not all(selected_check.values()) or stage1_models[merge.selected_arm]["lm_test"]["nll"] != reference["lm_test"]["nll"]:
        raise ProtocolError("选中合并体与第二阶段零更新对照结果不一致")
    for arm in RL_NAMES:
        rl[arm]["heldout_change_vs_stage1_only"] = _compare_heldout(rl[arm]["heldout"], reference, protocol)
        counts = rl[arm]["budget"]
        counts["mixed_reward_groups"] = counts["rollout_groups"] - counts["zero_grpo_advantage_groups"]
        counts["zero_parameter_gradient_attempts"] = sum(
            attempt["nonzero_parameter_gradient_entries"] == 0
            for step in rl[arm]["steps"] for attempt in step["attempts"]
        )
    return {
        "seed": seed, "base_target_sha256": initial, "restored_target_sha256": runtime.weight_fingerprint(),
        "model": {**runtime.identity, "target_manifest": runtime.target_manifest},
        "wall_and_memory": measures.report(),
        "stage1": {
            "experts": {domain: result.audit for domain, result in experts.items()},
            "expert_train_wall_seconds": expert_walls, "merge_wall_seconds": merger_wall,
            "merge": merge.report, "selected_arm": merge.selected_arm, "selected_index": merge.selected_index,
            "heldout": stage1_models, "oracle_method_by_group": oracle,
            "heldout_post_rl_wall_seconds": stage1_eval_wall,
            "zero_update_selected_replay": selected_check,
            "heldout_change_vs_base": {name: _compare_heldout(row, base, protocol)
                                       for name, row in stage1_models.items()},
        },
        "stage2": {"arms": rl, "wall_seconds_including_paired_heldout": rl_wall,
                   "train_task_ids_by_attempt": [[task.id for task in batch] for batch in train_batches]},
        "root_forward_budget": forward.rows,
    }


def run_rank(*, seeds, quick, device, model_path, local_rank, dtype=None, persist_seed=None):
    from .qwen_experts import QwenRuntime

    started = perf_counter()
    protocol = Protocol.for_mode(quick)
    tasks = build_tasks(quick=quick)
    runtime = QwenRuntime.load(model_path, device, local_rank=local_rank, dtype=dtype)
    results = []
    for seed in seeds:
        print(f"Qwen device={runtime.device} seed={seed} begin", flush=True)
        result = run_seed(runtime, tasks, seed, protocol)
        if persist_seed is not None:
            persist_seed(result)
        results.append(result)
        print(f"Qwen device={runtime.device} seed={seed} complete", flush=True)
    runtime.assert_pristine(deep=True)
    return {"seeds": results, "offline_frozen_deep_rehash": True,
            "wall_seconds": perf_counter() - started}


def aggregate_ranks(payloads, seeds):
    by_seed = {}
    for rank, result in enumerate(payloads):
        if not result.get("offline_frozen_deep_rehash"):
            raise ProtocolError(f"rank {rank} 未完整验证载入后参数")
        assigned = split_seeds(seeds, rank, len(payloads))
        if tuple(row["seed"] for row in result["seeds"]) != assigned:
            raise ProtocolError(f"rank {rank} 的实际种子与固定分配不一致")
        for row in result["seeds"]:
            by_seed[row["seed"]] = row
    phases = {}
    for row in by_seed.values():
        for phase, counts in row["root_forward_budget"].items():
            phases.setdefault(phase, Counter()).update(counts)
    totals = Counter()
    partitions = {}
    for phase, budget in phases.items():
        totals.update(budget)
        group = "heldout" if phase.startswith("heldout/") else (
            "stage1_expert_train_and_fold" if phase.startswith("expert_train_") else
            "stage1_development_selection" if phase == "merger_development" else "stage2_rollout_training_and_fold")
        partitions.setdefault(group, Counter()).update(budget)
    return [by_seed[seed] for seed in seeds], {
        "total": dict(totals), "by_phase": {key: dict(value) for key, value in phases.items()},
        "by_partition": {key: dict(value) for key, value in partitions.items()},
        "scope": "实际根 Qwen eager 前向，包含选参、训练、折回校验及全部留出评测。序列行和物理输入 token 含填充。",
    }


def _pair(rows, key, left, right):
    differences = [{"seed": row["seed"], "delta": left(row) - right(row)} for row in rows]
    return {key: differences,
            "wins": sum(item["delta"] > 0 for item in differences),
            "ties": sum(item["delta"] == 0 for item in differences),
            "losses": sum(item["delta"] < 0 for item in differences)}


def summarize_runs(rows, protocol):
    expected_candidates = protocol.population * protocol.generations
    expected_rollouts = protocol.rl_updates * protocol.rollout_prompts * protocol.draws
    gates = {
        "seed_base_weights_exactly_restored": all(
            row["base_target_sha256"] == row["restored_target_sha256"] for row in rows),
        "stage1_to_stage2_exact_dense_handoff": all(
            arm["start_fingerprint"] == arm["reference_fingerprint"] ==
            row["stage1"]["merge"]["selection"]["dense_sha256"]
            for row in rows for arm in row["stage2"]["arms"].values()),
        "stage1_independent_forward_budget": all(
            row["stage1"]["merge"]["forward_ledger"]["observed_forwards"] ==
            row["stage1"]["merge"]["forward_ledger"]["claimed_forwards"] ==
            row["root_forward_budget"]["merger_development"]["calls"]
            and row["root_forward_budget"]["merger_development"]["grad_enabled_calls"] == 0
            for row in rows),
        "stage1_actual_search_candidate_budget": all(
            len(row["stage1"]["merge"]["methods"][name]["candidates"]) == expected_candidates
            for row in rows for name in ("sep_cma_es", "negative_cma_es",
                                         "negative_without_archive", "negative_without_weights")),
        "stage1_expert_updates": all(
            len(expert["steps"]) == protocol.expert_steps
            and any(v["a_changed"] or v["b_changed"] for v in expert["updates"].values())
            and expert["fold"]["passes"]
            for row in rows for expert in row["stage1"]["experts"].values()),
        "stage1_expert_training_and_fold_forward_budget": all(
            row["root_forward_budget"][f"expert_train_{domain}"]["calls"] == protocol.expert_steps + 2
            and row["root_forward_budget"][f"expert_train_{domain}"]["grad_enabled_calls"] == protocol.expert_steps
            for row in rows for domain in ("a", "b")),
        "stage2_equal_planned_and_observed_rollouts": all(
            arm["budget"]["optimizer_attempts"] == protocol.rl_updates and
            arm["budget"]["verifier_calls"] == arm["budget"]["rollout_samples"] == expected_rollouts
            for row in rows for name, arm in row["stage2"]["arms"].items() if name != "stage1_only"),
        "stage2_root_forward_budget": all(
            sum(arm["budget"]["forward_calls_before_fold"] + arm["budget"]["fold_audit_forward_calls"]
                for arm in row["stage2"]["arms"].values()) == row["root_forward_budget"]["rl_train"]["calls"]
            for row in rows),
        "stage2_dense_fold_equivalence": all(
            arm["fold"]["passes"] for row in rows
            for name, arm in row["stage2"]["arms"].items() if name != "stage1_only"),
        "zero_update_stage1_eval_replay": all(
            row["stage2"]["arms"]["stage1_only"]["budget"]["actual_updates"] == 0
            and row["stage2"]["arms"]["stage1_only"]["budget"]["rollout_samples"] == 0
            and all(row["stage1"]["zero_update_selected_replay"].values()) for row in rows),
        "negative_only_and_positive_only_mask_gradients_verified": all(
            sample["logprob_gradient_max_abs"] == 0.0
            for row in rows for name, expected_reward in (("psr_positive_only", 0), ("nsr_negative_only", 1))
            for step in row["stage2"]["arms"][name]["steps"] for attempt in step["attempts"]
            for sample, rollout in zip(attempt["samples"], step["samples"], strict=True)
            if rollout["reward"] == expected_reward),
    }
    if not all(gates.values()):
        raise ProtocolError(f"完整性检查未通过 {[name for name, passed in gates.items() if not passed]}")
    stage1 = {
        "selected_methods": [{"seed": row["seed"], "arm": row["stage1"]["selected_arm"],
                              "candidate": row["stage1"]["selected_index"]} for row in rows],
        "negative_vs_sep": _pair(rows, "macro_ab_pass_at_1_change",
                                  lambda row: _qa_macro(row["stage1"]["heldout"]["negative_cma_es"], "pass_at_1"),
                                  lambda row: _qa_macro(row["stage1"]["heldout"]["sep_cma_es"], "pass_at_1")),
        "specialization": [
            {"seed": row["seed"], "domain": domain,
             "base_pass_at_1": row["stage1"]["heldout"]["base"][group]["aggregate"]["pass_at_1"],
             "expert_pass_at_1": row["stage1"]["heldout"][f"expert_{domain}"][group]["aggregate"]["pass_at_1"],
             "other_expert_pass_at_1": row["stage1"]["heldout"][f"expert_{other}"][group]["aggregate"]["pass_at_1"]}
            for row in rows for domain, other, group in (("a", "b", "test_a"), ("b", "a", "test_b"))
        ],
        "real_failure_feedback_by_seed": [{
            "seed": row["seed"],
            "batches_with_applied_archive_shift": sum(any(generation["archive_shift_used"])
                                                      for generation in generations),
            "batches_with_applied_nonuniform_weights": sum(
                generation["weights_used"][0] != generation["weights_used"][1] for generation in generations),
            "batches_changing_recombination_parents": sum(
                generation["weight_changed_parents"] for generation in generations),
        } for row in rows for generations in (
            row["stage1"]["merge"]["methods"]["negative_cma_es"]["generations"],)],
    }
    stage2 = {"aggregate_by_arm": {}, "collapse_rule": {
        "ab_macro_pass_at_1_drop_at_least": protocol.collapse_macro_drop,
        "old_lm_retention_relative_to_stage_start_below": protocol.collapse_lm_retention,
    }}
    for name in RL_NAMES:
        arms = [row["stage2"]["arms"][name] for row in rows]
        rolled = sum(arm["budget"]["rollout_samples"] for arm in arms)
        found = sum(arm["budget"]["reward_ones"] for arm in arms)
        stage2["aggregate_by_arm"][name] = {
            "seed_count": len(arms), "rewards_correct": found, "rollout_samples": rolled,
            "rewards_incorrect": sum(arm["budget"]["reward_zeros"] for arm in arms),
            "rollout_groups": sum(arm["budget"]["rollout_groups"] for arm in arms),
            "mixed_reward_groups": sum(arm["budget"]["mixed_reward_groups"] for arm in arms),
            "zero_grpo_advantage_groups": sum(arm["budget"]["zero_grpo_advantage_groups"] for arm in arms),
            "zero_objective_advantage_groups": sum(arm["budget"]["zero_objective_advantage_groups"] for arm in arms),
            "zero_parameter_gradient_attempts": sum(arm["budget"]["zero_parameter_gradient_attempts"] for arm in arms),
            "reward_rate": found / rolled if rolled else None,
            "optimizer_attempts": sum(arm["budget"]["optimizer_attempts"] for arm in arms),
            "effective_gradient_attempts": sum(arm["budget"]["effective_gradient_attempts"] for arm in arms),
            "actual_updates": sum(arm["budget"]["actual_updates"] for arm in arms),
            "excluded_rollout_objective_gradient_samples": (
                sum(arm["budget"]["reward_zeros" if name == "psr_positive_only" else "reward_ones"]
                    for arm in arms) if name in ("psr_positive_only", "nsr_negative_only") else None),
            "dense_changed_seeds": [arm["seed"] for arm in arms if arm["dense_changed"]],
            "collapse_seeds": [arm["seed"] for arm in arms if
                               arm["heldout_change_vs_stage1_only"]["preregistered_collapse"]],
            "pass_at_1": {group: sum(arm["heldout"][group]["aggregate"]["pass_at_1"] for arm in arms) / len(arms)
                          for group in COMPARISONS},
            "pass_at_4": {group: sum(arm["heldout"][group]["aggregate"]["pass_at_4"] for arm in arms) / len(arms)
                          for group in COMPARISONS},
            "macro_ab_pass_at_1_vs_stage1_only": _pair(
                rows, "macro_ab_pass_at_1_change",
                lambda row: _qa_macro(row["stage2"]["arms"][name]["heldout"], "pass_at_1"),
                lambda row: _qa_macro(row["stage2"]["arms"]["stage1_only"]["heldout"], "pass_at_1")),
        }
    pair = stage1["negative_vs_sep"]
    strict_specialization = sum(
        item["expert_pass_at_1"] > max(item["base_pass_at_1"], item["other_expert_pass_at_1"])
        for item in stage1["specialization"])
    conclusions = [
        f"按自域固定留出的 pass@1 同时优于基础模型和另一专家定义专精，"
        f"满足 {strict_specialization}/{len(stage1['specialization'])} 个种子×专家。",
        f"负档 CMA-ES 相对普通 Sep-CMA-ES 的 A/B 宏平均 pass@1 逐种子胜/平/负为 "
        f"{pair['wins']}/{pair['ties']}/{pair['losses']}。",
    ]
    feedback = stage1["real_failure_feedback_by_seed"]
    conclusions.append(
        f"负档位移实际用于 {sum(x['batches_with_applied_archive_shift'] for x in feedback)} 个评分批次，"
        f"不等域权重用于 {sum(x['batches_with_applied_nonuniform_weights'] for x in feedback)} 个批次，"
        f"其中 {sum(x['batches_changing_recombination_parents'] for x in feedback)} 个批次改变重组父代。"
    )
    for name, stats in stage2["aggregate_by_arm"].items():
        if name == "stage1_only":
            continue
        diffs = stats["macro_ab_pass_at_1_vs_stage1_only"]
        conclusions.append(
            f"{name} 收到 {stats['rewards_correct']}/{stats['rollout_samples']} 条正奖励，"
            f"接受 {stats['actual_updates']}/{stats['optimizer_attempts']} 次参数更新，"
            f"相对 stage1_only 的 A/B 宏平均 pass@1 胜/平/负为 "
            f"{diffs['wins']}/{diffs['ties']}/{diffs['losses']}，"
            f"达到预定塌缩阈值的种子有 {len(stats['collapse_seeds'])}/{len(rows)} 个。"
        )
    unverified = [
        "跨模型尺寸、其他语域和更长训练过程的外推待测。",
        "本地题模划分检测实际文本及代码重复。通用预训练阶段的样本暴露无法追查。",
        "旧域是有限的中英历史文段与常识集，MPS 设备内存为采样峰值。",
    ]
    if len({row["model"]["device"] for row in rows if row["model"]["device"].startswith("cuda")}) < 2:
        unverified.append("双 5090 只验证了 CPU/Gloo 进程分流与对账逻辑，GPU 实机吞吐与数值一致性待测。")
    if not all(
        "candidate_logprobs" in attempt
        for row in rows for arm in row["stage2"]["arms"].values()
        for step in arm["steps"] for attempt in step["attempts"]
    ):
        unverified.append("报告可从生成和策略重算 token 分数核对采样与置信度。候选更新后的逐 token KL 输入未封存，单凭报告无法重算这部分 KL。")
    if protocol.quick:
        unverified.append("本结果仅覆盖 quick 缩减协议。")
    return stage1, stage2, gates, conclusions, unverified

