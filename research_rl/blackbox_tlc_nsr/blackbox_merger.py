"""Dev-only black-box model selection on folded Qwen task vectors."""

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
from hashlib import sha256
import json
import math
import re
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from research_rl.forward_only.guards import AuditViolation, ZeroBackpropGuard, fingerprint_tree

from .merge_search import BALANCED, FailureFeedback, SepCMAES, rank_key


@dataclass(frozen=True)
class MergeConfig:
    population_size: int = 6
    generations: int = 2
    max_new_tokens: int = 24
    initial_sigma: float = 0.7
    retention_floor: float = 0.97
    ties_density: float = 0.2
    temperature: float = 0.8
    use_cache: bool = True

    def __post_init__(self):
        if self.population_size < 2 or self.generations < 2 or self.max_new_tokens < 1:
            raise ValueError("expected at least two candidates per generation, two generations and one token")
        if not math.isfinite(self.initial_sigma) or self.initial_sigma <= 0:
            raise ValueError("initial sigma must be finite and positive")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not (0 < self.retention_floor <= 1 and 0 < self.ties_density <= 1):
            raise ValueError("retention floor and TIES density must be in (0, 1]")


@dataclass(frozen=True)
class MergeResult:
    deltas: dict[str, torch.Tensor]
    selected_arm: str
    selected_index: int
    report: dict
    arm_deltas: dict[str, dict[str, torch.Tensor]]


class MergeForwardLedger:
    """Match every actual root ``forward`` entry against a separate caller claim."""

    def __init__(self, model):
        self.model = model
        self.events = []
        self.observed_forwards = 0
        self._scope = None
        self._pending = None

    @contextmanager
    def capture(self):
        original = self.model.forward

        @wraps(original)
        def observed(*args, **kwargs):
            self.observed_forwards += 1
            if self._scope is None or self._pending is not None:
                raise AuditViolation("unclaimed Qwen forward before the next model execution")
            if torch.is_grad_enabled():
                raise AuditViolation("Qwen merge forward has gradient recording enabled")
            inputs = kwargs.get("input_ids", args[0] if args else None)
            if not isinstance(inputs, torch.Tensor) or inputs.ndim != 2:
                raise AuditViolation("Qwen forward lacks batched input_ids")
            mask = kwargs.get("attention_mask")
            self._pending = {
                "input_shape": list(inputs.shape), "rows": inputs.shape[0],
                "physical_tokens": inputs.numel(),
                "cache_reused": kwargs.get("past_key_values") is not None,
                "attention_width": inputs.shape[1] if mask is None else mask.shape[1],
            }
            return original(*args, **kwargs)

        with patch.object(self.model, "forward", observed):
            yield self
            if self._pending is not None or self.observed_forwards != len(self.events):
                raise AuditViolation("Qwen merge actual/claimed forward counts differ")

    @contextmanager
    def scope(self, arm, index, phase, expected):
        if self._scope is not None:
            raise AuditViolation("nested Qwen forward accounting scopes")
        self._scope = (arm, index, phase)
        offset = len(self.events)
        try:
            yield
            if self._pending is not None or len(self.events) - offset != expected:
                raise AuditViolation(f"Qwen merge forward budget mismatch in {self._scope}")
        finally:
            self._scope = None

    def record(self, event):
        if self._pending is None or self._scope is None:
            raise AuditViolation("forward claim without an observed execution")
        arm, index, phase = self._scope
        metadata = self._pending
        for key in ("input_shape", "rows", "physical_tokens", "cache_reused"):
            if event[key] != metadata[key]:
                raise AuditViolation(f"Qwen forward claim differs from observed {key}")
        if not (0 <= event["effective_tokens"] <= event["physical_tokens"]
                and 0 <= event["active_rows"] <= event["rows"]
                and 0 <= event["prefix_tokens_reused"] <= event["rows"] * metadata["attention_width"]):
            raise AuditViolation("impossible token accounting")
        if not event["cache_reused"] and event["prefix_tokens_reused"]:
            raise AuditViolation("prefix reuse requires an actual supplied cache")
        self.events.append({**event, **metadata, "arm": arm, "index": index, "phase": phase})
        self._pending = None

    def report(self):
        def summarize(events):
            counts = Counter(row["kind"] for row in events)
            return {
                "forwards": len(events), "by_kind": dict(counts),
                "sequence_rows": sum(row["rows"] for row in events),
                "physical_input_tokens": sum(row["physical_tokens"] for row in events),
                "effective_input_tokens": sum(row["effective_tokens"] for row in events),
                "cache_reused_forwards": sum(row["cache_reused"] for row in events),
                "prefix_tokens_reused": sum(row["prefix_tokens_reused"] for row in events),
            }

        per_arm = {}
        for arm in dict.fromkeys(row["arm"] for row in self.events):
            per_arm[arm] = summarize([row for row in self.events if row["arm"] == arm])
        return {"observed_forwards": self.observed_forwards, "claimed_forwards": len(self.events),
                "totals": summarize(self.events), "by_arm": per_arm, "events": self.events,
                "independent_observer": "wrapped actual Qwen root forward entry (including direct forward calls)"}


def _trim_global(deltas, density):
    names = sorted(deltas)
    count = sum(deltas[name].numel() for name in names)
    keep = max(1, math.floor(count * density))
    values = np.empty(count, dtype=np.float32)
    offset = 0
    for name in names:
        flat = deltas[name].numpy().reshape(-1)
        np.abs(flat, out=values[offset:offset + flat.size])
        offset += flat.size
    values.partition(count - keep)
    cutoff = float(values[count - keep])
    ties_left = keep - np.count_nonzero(values[count - keep:] > cutoff)
    result = {}
    for name in names:
        value = deltas[name]
        magnitude = value.abs()
        mask = magnitude > cutoff
        if ties_left and cutoff > 0:
            tied = (magnitude == cutoff).flatten()
            indices = tied.nonzero().flatten()[:ties_left]
            mask.flatten()[indices] = True
            ties_left -= indices.numel()
        result[name] = value.masked_fill(~mask, 0)
    return result


def ties_merge(expert_a, expert_b, density=0.2):
    """Global top-|delta| trim, magnitude vote, then disjoint nonzero mean."""
    a, b = _trim_global(expert_a, density), _trim_global(expert_b, density)
    merged = {}
    for name in a:
        elected = (a[name] + b[name]).sign()
        a_kept = (a[name].sign() == elected) & (a[name] != 0)
        b_kept = (b[name].sign() == elected) & (b[name] != 0)
        count = a_kept.to(torch.int8) + b_kept.to(torch.int8)
        merged[name] = (a[name] * a_kept + b[name] * b_kept) / count.clamp_min_(1)
    return merged


_DENSITY_GRID = tuple(i / 20 for i in range(4, 19))
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)\.weight$")


class RecipeSpace:
    """Continuous layer coefficients/densities/signs, module contrasts and residual scale."""

    def __init__(self, expert_a, expert_b):
        self.a, self.b = expert_a, expert_b
        self.targets = {}
        by_layer = {}
        for name in sorted(expert_a):
            match = _LAYER.search(name)
            if match is None:
                raise ValueError(f"unsupported Qwen target: {name}")
            layer, module = int(match[1]), match[2]
            self.targets[name] = (layer, module)
            by_layer.setdefault(layer, set()).add(module)
        modules = sorted(set.intersection(*by_layer.values()))
        self.module_contrasts = modules[1:]
        self.layers = sorted(by_layer)
        self.coordinates = [f"layers.{layer}.{field}" for layer in self.layers
                            for field in ("a_scale", "b_scale", "density", "losing_sign_scale")]
        self.coordinates += [f"module_contrast.{module}" for module in self.module_contrasts]
        self.coordinates.append("trimmed_residual_scale")
        if not 16 <= len(self.coordinates) <= 48:
            raise ValueError(f"merge recipe has {len(self.coordinates)} dimensions, expected 16–48")
        self.thresholds = {
            name: (self._thresholds(self.a[name]), self._thresholds(self.b[name])) for name in self.targets
        }

    @staticmethod
    def _thresholds(delta):
        absolute = np.abs(delta.numpy()).reshape(-1)
        cuts = tuple(absolute.size - max(1, math.floor(density * absolute.size)) for density in _DENSITY_GRID)
        absolute.partition(cuts)
        return [float(absolute[cut]) for cut in cuts]

    @staticmethod
    def _soft_trim(delta, thresholds, density):
        cell = (density - _DENSITY_GRID[0]) * 20
        lower = min(len(_DENSITY_GRID) - 2, max(0, math.floor(cell)))
        fraction = min(1, max(0, cell - lower))
        magnitude = delta.abs()
        lower_mask = magnitude >= thresholds[lower]
        upper_only = (magnitude < thresholds[lower]) & (magnitude >= thresholds[lower + 1])
        return delta * (lower_mask + fraction * upper_only)

    def decode(self, recipe):
        if len(recipe) != len(self.coordinates) or not np.isfinite(recipe).all():
            raise ValueError("invalid merge recipe")
        coordinates = dict(zip(self.coordinates, np.tanh(recipe), strict=True))
        values = {}
        for name, (layer, module) in self.targets.items():
            prefix = f"layers.{layer}."
            contrast = 0.15 * coordinates.get(f"module_contrast.{module}", 0)
            a_scale = 0.5 + 0.3 * coordinates[prefix + "a_scale"] + contrast
            b_scale = 0.5 + 0.3 * coordinates[prefix + "b_scale"] - contrast
            values[name] = {
                "a_scale": a_scale, "b_scale": b_scale,
                "density": 0.55 + 0.35 * coordinates[prefix + "density"],
                "losing_sign_scale": 0.5 + 0.5 * coordinates[prefix + "losing_sign_scale"],
                "trimmed_residual_scale": 0.25 + 0.2 * coordinates["trimmed_residual_scale"],
            }
        return values

    def _merge_matrix(self, name, values, a, b):
        thresholds_a, thresholds_b = self.thresholds[name]
        trimmed_a = self._soft_trim(a, thresholds_a, values["density"]) * values["a_scale"]
        trimmed_b = self._soft_trim(b, thresholds_b, values["density"]) * values["b_scale"]
        opposite = ((trimmed_a < 0) & (trimmed_b > 0)) | ((trimmed_a > 0) & (trimmed_b < 0))
        losing = torch.where(trimmed_a.abs() < trimmed_b.abs(), trimmed_a, trimmed_b)
        aligned = trimmed_a + trimmed_b
        residual = a * values["a_scale"] + b * values["b_scale"] - aligned
        aligned.sub_(losing.masked_fill_(~opposite, 0) * (1 - values["losing_sign_scale"]))
        return aligned.add_(residual, alpha=values["trimmed_residual_scale"])

    def materialize(self, recipe):
        return {name: self._merge_matrix(name, values, self.a[name], self.b[name])
                for name, values in self.decode(recipe).items()}

    def dimension_audit(self):
        samples = {}
        for name in self.targets:
            count = self.a[name].numel()
            indices = torch.linspace(0, count - 1, min(512, count), dtype=torch.float64).long()
            samples[name] = self.a[name].flatten()[indices], self.b[name].flatten()[indices]

        def project(recipe):
            return torch.cat([self._merge_matrix(name, values, *samples[name])
                              for name, values in self.decode(recipe).items()]).numpy().astype(np.float64)

        size = len(self.coordinates)
        center = project(np.zeros(size))
        step = 0.05
        sensitivities = np.stack([(project(direction) - center) / step for direction in np.eye(size) * step])
        singular = np.linalg.svd(sensitivities, compute_uv=False)
        tolerance = singular[0] * 1e-5
        return {"sampled_coordinates": len(center), "forward_difference_step": step,
                "rank_tolerance": float(tolerance), "rank_before_dtype_rounding": int(sum(singular > tolerance)),
                "singular_values": singular.tolist()}


def _dev_view(dev):
    fields = {"dev_a": "a", "dev_b": "b", "lm_dev": "lm"}
    if set(dev) != fields.keys():
        raise ValueError("merge accepts exactly dev_a, dev_b and lm_dev")
    view = {key: tuple(dev[key]) for key in fields}
    for key, domain in fields.items():
        if not view[key] or any(task.split != "dev" or task.domain != domain for task in view[key]):
            raise ValueError(f"invalid development partition {key}")
    ids = [task.id for tasks in view.values() for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate development task identifiers")
    return view


def _expert_delta(expert, runtime):
    deltas = expert if isinstance(expert, Mapping) else expert.deltas
    if set(deltas) != set(runtime.target_names):
        raise ValueError("expert deltas must match every runtime target")
    result = {}
    for key, value in deltas.items():
        if value.ndim != 2 or not bool(value.isfinite().all()):
            raise ValueError(f"invalid delta matrix {key}")
        result[key] = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return result


def _generate(runtime, tasks, config, seed, ledger, arm, index):
    from .runner import evaluate_generation

    offset = len(ledger.events)
    with ledger.scope(arm, index, "qa", config.max_new_tokens):
        evaluation = evaluate_generation(
            runtime, tasks, draws=1, max_new_tokens=config.max_new_tokens,
            temperature=config.temperature, seed=seed, on_forward=ledger.record,
            use_cache=config.use_cache, fixed_steps=True,
        )
    answers = evaluation["items"]
    prompt_lengths = [len(answer["prompt_ids"]) for answer in answers]
    completion_lengths = [len(answer["draws"][0]["completion_ids"]) for answer in answers]
    # An EOS is a sampled answer token. The runtime writes padding into the
    # model input from this row's stopping step onward, including the EOS slot.
    fed_lengths = [length - int(answer["draws"][0]["natural_eos"])
                   for length, answer in zip(completion_lengths, answers, strict=True)]
    for step, event in enumerate(ledger.events[offset:]):
        cache = config.use_cache and step > 0
        prefix_tokens = sum(prompt_lengths) + sum(min(step, size) for size in fed_lengths)
        reused_tokens = (sum(prompt_lengths) + sum(min(step - 1, size) for size in fed_lengths)
                         if cache else 0)
        expected = {
            "kind": "decode" if step else "prefill", "step": step, "rows": len(answers),
            "active_rows": sum(size > step for size in completion_lengths),
            "effective_tokens": prefix_tokens - reused_tokens, "cache_reused": cache,
            "prefix_tokens_reused": reused_tokens,
            "input_shape": [len(answers), 1 if cache else max(prompt_lengths) + step],
            "attention_width": max(prompt_lengths) + step,
        }
        mismatches = {key: (event[key], value) for key, value in expected.items() if event[key] != value}
        if mismatches:
            raise AuditViolation(f"Qwen token ledger mismatch at generation step {step}: {mismatches}")
    return [{"id": task.id, "domain": task.domain, "prompt_ids": answer["prompt_ids"],
             "sample_seed": answer["sample_seed"], **answer["draws"][0]}
            for task, answer in zip(tasks, answers, strict=True)]


def _old_domain(runtime, tasks, ledger, arm, index):
    from .runner import evaluate_lm

    with ledger.scope(arm, index, "old_lm", len(tasks)):
        return evaluate_lm(runtime, tasks, on_forward=ledger.record)


def _qa_metrics(answers):
    groups = {domain: [row for row in answers if row["domain"] == domain] for domain in ("a", "b")}
    return {
        "accuracy_a": sum(row["correct"] for row in groups["a"]) / len(groups["a"]),
        "accuracy_b": sum(row["correct"] for row in groups["b"]) / len(groups["b"]),
        "failed_ids": {domain: [row["id"] for row in rows if not row["correct"]]
                       for domain, rows in groups.items()},
        "answers": answers,
    }


def _search(arm, recipe_space, evaluate, shared_noise, config, flags):
    dimension = len(recipe_space.coordinates)
    state = SepCMAES(dimension, config.population_size, config.initial_sigma)
    feedback = None if flags is None else FailureFeedback(use_archive=flags[0], use_weights=flags[1])
    shift = np.zeros(dimension)
    candidates, generations = [], []
    initial = state.snapshot()
    for generation, noise in enumerate(shared_noise):
        before = state.snapshot()
        used_shift = shift.tolist()
        population = state.sample(noise, shift)
        rows = []
        weights = BALANCED if feedback is None else feedback.weights
        for member, recipe in enumerate(population):
            index = generation * config.population_size + member
            row = evaluate(arm, index, recipe_space.materialize(recipe))
            row.update({"generation": generation, "member": member, "recipe": recipe.tolist()})
            row["balanced_score"] = rank_key(row, BALANCED)[1]
            row["weighted_score"] = rank_key(row, weights)[1]
            row["weight_score_delta"] = row["weighted_score"] - row["balanced_score"]
            rows.append(row)
        order = sorted(range(len(rows)), key=lambda i: rank_key(rows[i], weights), reverse=True)
        balanced_order = sorted(range(len(rows)), key=lambda i: rank_key(rows[i], BALANCED), reverse=True)
        state.update(population, order)
        generation_row = {
            "generation": generation, "state_before": before, "state_after": state.snapshot(),
            "noise_sha256": fingerprint_tree(noise.tolist()), "weights_used": list(weights),
            "archive_shift_used": used_shift,
            "ranked_indices": [rows[i]["index"] for i in order],
            "balanced_ranked_indices": [rows[i]["index"] for i in balanced_order],
            "recombination_indices": [rows[i]["index"] for i in order[:state.mu]],
            "weight_changed_parents": set(order[:state.mu]) != set(balanced_order[:state.mu]),
        }
        if feedback is not None:
            shift, detail = feedback.update(population, rows, state)
            generation_row["feedback_for_next_batch"] = detail
            detail["next_batch_in_budget"] = generation + 1 < config.generations
        candidates.extend(rows)
        generations.append(generation_row)
    best = max(candidates, key=lambda row: rank_key(row, BALANCED))
    return {
        "initial_cma": initial, "effective_candidates": len({row["dense_sha256"] for row in candidates}),
        "evaluated_candidates": len(candidates), "best_index": best["index"],
        "candidates": candidates, "generations": generations,
        "negative_archive_enabled": bool(feedback and feedback.use_archive),
        "dynamic_weights_enabled": bool(feedback and feedback.use_weights),
        "negative_archive": [] if feedback is None else feedback.archive,
    }


def _paired(full, control):
    pairs = []
    for active, disabled in zip(full["candidates"], control["candidates"], strict=True):
        if active["index"] != disabled["index"]:
            raise AuditViolation("paired search candidate indices differ")
        pairs.append({
            "index": active["index"], "generation": active["generation"],
            "same_delta": active["delta_sha256"] == disabled["delta_sha256"],
            "same_folded_dense": active["dense_sha256"] == disabled["dense_sha256"],
            "balanced_score_delta": active["balanced_score"] - disabled["balanced_score"],
            "accuracy_a_delta": active["accuracy_a"] - disabled["accuracy_a"],
            "accuracy_b_delta": active["accuracy_b"] - disabled["accuracy_b"],
            "retention_delta": active["retention"] - disabled["retention"],
        })
    return pairs


def run_merger(runtime, expert_a, expert_b, dev, *, seed, config=None):
    """Score genuine dense merges with dev only, leaving the runtime at base."""
    config = MergeConfig() if config is None else config
    dev = _dev_view(dev)
    start = perf_counter()
    guard = ZeroBackpropGuard(runtime.model)
    ledger = MergeForwardLedger(runtime.model)
    with guard, ledger.capture():
        runtime.restore_base()
        if runtime.model.training:
            raise ValueError("black-box candidates require the model in evaluation mode")
        initial_dense = runtime.weight_fingerprint()
        a, b = (_expert_delta(expert, runtime) for expert in (expert_a, expert_b))
        if any(a[name].shape != b[name].shape for name in a):
            raise ValueError("paired expert target shapes differ")
        space = RecipeSpace(a, b)
        dimension_audit = space.dimension_audit()
        qa = dev["dev_a"] + dev["dev_b"]
        old_tasks = dev["lm_dev"]
        base = {**_qa_metrics(_generate(runtime, qa, config, seed, ledger, "base", 0)),
                "old_domain": _old_domain(runtime, old_tasks, ledger, "base", 0)}
        base_nll = base["old_domain"]["nll"]

        def evaluate(arm, index, deltas):
            with runtime.use_delta(deltas):
                delta_hash = fingerprint_tree(deltas)
                dense_hash = runtime.weight_fingerprint()
                answers = _generate(runtime, qa, config, seed, ledger, arm, index)
                old_domain = _old_domain(runtime, old_tasks, ledger, arm, index)
            retention = math.exp(base_nll - old_domain["nll"])
            return {
                **_qa_metrics(answers), "old_domain": old_domain, "retention": retention,
                "retention_shortfall": max(0.0, config.retention_floor - retention),
                "index": index, "delta_sha256": delta_hash, "dense_sha256": dense_hash,
            }

        methods = {}
        arm_deltas = {"linear_half": {name: 0.5 * (a[name] + b[name]) for name in a},
                      "ties": ties_merge(a, b, config.ties_density)}
        for arm, deltas in arm_deltas.items():
            methods[arm] = {"candidates": [evaluate(arm, 0, deltas)], "best_index": 0,
                            "effective_candidates": 1, "evaluated_candidates": 1}
        del deltas
        noise = np.random.default_rng(seed).standard_normal((
            config.generations, config.population_size, len(space.coordinates),
        ))
        arms = {
            "sep_cma_es": None, "negative_cma_es": (True, True),
            "negative_without_archive": (False, True), "negative_without_weights": (True, False),
        }
        for arm, flags in arms.items():
            methods[arm] = _search(arm, space, evaluate, noise, config, flags)
        oracle_answers = []
        for domain, delta in (("a", a), ("b", b)):
            with runtime.use_delta(delta):
                oracle_answers.extend(_generate(runtime, dev[f"dev_{domain}"], config, seed,
                                                ledger, "oracle_by_domain", 0))
        oracle = _qa_metrics(oracle_answers)
        search_ledger = ledger.report()["by_arm"]
        # Effective tokens can vary with observed EOS under a fixed execution budget.
        fixed = ("forwards", "by_kind", "sequence_rows", "physical_input_tokens", "cache_reused_forwards")
        for arm in arms:
            if any(search_ledger[arm][key] != search_ledger["sep_cma_es"][key] for key in fixed):
                raise AuditViolation(f"search arm {arm} differed from the shared actual model budget")
            for first, paired in zip(methods["sep_cma_es"]["candidates"][:config.population_size],
                                     methods[arm]["candidates"][:config.population_size], strict=True):
                if first["dense_sha256"] != paired["dense_sha256"]:
                    raise AuditViolation(f"search arm {arm} did not replay the paired first generation")

        eligible = ("linear_half", "ties", "sep_cma_es", "negative_cma_es")
        selected_arm, selected = max(
            ((arm, candidate) for arm in eligible for candidate in methods[arm]["candidates"]),
            key=lambda choice: rank_key(choice[1], BALANCED),
        )
        for arm in arms:
            best = methods[arm]["candidates"][methods[arm]["best_index"]]
            arm_deltas[arm] = space.materialize(best["recipe"])
        handoff = arm_deltas[selected_arm]
        with runtime.use_delta(handoff):
            handoff_dense = runtime.weight_fingerprint()
            frozen = runtime.assert_frozen()
        if runtime.weight_fingerprint() != initial_dense:
            raise AuditViolation("Qwen dense base changed during merge search")
        handoff_hash = fingerprint_tree(handoff)
        if handoff_hash != selected["delta_sha256"] or handoff_dense != selected["dense_sha256"]:
            raise AuditViolation("recreated merge differs from the selected candidate")

    dev_manifest = {group: [asdict(task) for task in tasks] for group, tasks in dev.items()}
    return MergeResult(handoff, selected_arm, selected["index"], {
        "seed": seed, "config": asdict(config), "wall_seconds": perf_counter() - start,
        "dimension": len(space.coordinates), "coordinates": space.coordinates, "dimension_audit": dimension_audit,
        "dev_ids": {group: [task.id for task in tasks] for group, tasks in dev.items()},
        "dev_sha256": sha256(json.dumps(dev_manifest, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "base_dense_sha256": initial_dense, "base": base, "methods": methods,
        "oracle": {**oracle, "arm": "oracle_by_domain", "a": "expert_a", "b": "expert_b",
                   "combo": "runner uses linear_half on the composite prompt and reports the standalone experts separately",
                   "cost": search_ledger["oracle_by_domain"]},
        "paired_ablations": {
            arm: _paired(methods["negative_cma_es"], methods[arm])
            for arm in ("negative_without_archive", "negative_without_weights")
        },
        "selection": {
            "arm": selected_arm, "index": selected["index"], "delta_sha256": handoff_hash,
            "dense_sha256": handoff_dense, "eligible_arms_in_tie_break_order": list(eligible),
            "criterion": "minimum retention shortfall, maximum macro accuracy, worst-domain accuracy, retention, first arm/index",
            "old_retention": "exp(base_token_mean_nll - candidate_token_mean_nll)",
        },
        "forward_ledger": ledger.report(), "zero_backprop": guard.report(), "frozen_dense": frozen,
    }, arm_deltas)
