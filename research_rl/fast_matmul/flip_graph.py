"""Budgeted exact flip-graph walks from the row-major unit decomposition."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations
from math import isfinite
from random import Random
from time import perf_counter

import numpy as np

from .exact_verifier import verify_exact, verify_naive_start
from .tensor_ops import naive_decomposition


_AXES = ((1, 2), (2, 0), (0, 1))
_METHODS = {
    "flip_graph_from_naive": "flip_graph_uniform",
    "flip_graph_uniform": "flip_graph_uniform",
    "neural_guided_flip_graph": "neural_guided_flip_graph",
}
_COEFFICIENT_CAP = 8
_PROBES_PER_DECISION = 2
_DECISIONS_PER_UPDATE = 8
_RESTART_AFTER = 256
_EXPLORATION_RATE = 0.20


def _support(factor):
    if isinstance(factor, int):
        return factor
    return sum(1 << index for index, value in enumerate(factor) if value)


def _add(first, second, sign=1):
    if isinstance(first, int):
        return first ^ second
    return tuple(x + sign * y for x, y in zip(first, second))


def _signed(factor, sign):
    return factor if sign == 1 else tuple(-value for value in factor)


def _key_and_sign(factor):
    if isinstance(factor, int):
        return factor, 1
    sign = -1 if next((value for value in factor if value), 0) < 0 else 1
    return _signed(factor, sign), sign


def _canonical(term):
    if isinstance(term[0], int):
        return term
    u, sign_u = _key_and_sign(term[0])
    v, sign_v = _key_and_sign(term[1])
    return u, v, _signed(term[2], sign_u * sign_v)


def _term_keys(term):
    u, v, w = term
    key_w, sign_w = _key_and_sign(w)
    return (u, v, key_w), sign_w


def _within_cap(factor):
    return isinstance(factor, int) or all(-_COEFFICIENT_CAP <= x <= _COEFFICIENT_CAP for x in factor)


def _encode(candidate):
    terms = zip(candidate["U"], candidate["V"], candidate["W"])
    if candidate["field"] == "F2":
        return tuple(sorted(tuple(_support(row) for row in term) for term in terms))
    return tuple(sorted(tuple(tuple(row) for row in term) for term in terms))


def _decode(state, shape, field, widths):
    candidate = {"shape": list(shape), "field": field}
    for axis, (name, width) in enumerate(zip(("U", "V", "W"), widths)):
        if field == "F2":
            candidate[name] = [[(term[axis] >> bit) & 1 for bit in range(width)] for term in state]
        else:
            candidate[name] = [list(term[axis]) for term in state]
    return candidate


class _Graph:
    def __init__(self, state, field):
        self.state = state
        self.groups = [defaultdict(list) for _ in _AXES]
        self.pairs = [defaultdict(list) for _ in _AXES]
        self.keys = []
        self.signs_w = []
        for index, term in enumerate(state):
            keys, sign_w = _term_keys(term)
            self.keys.append(keys)
            self.signs_w.append(sign_w)
            for axis, (left, right) in enumerate(_AXES):
                self.groups[axis][keys[axis]].append(index)
                self.pairs[axis][keys[left], keys[right]].append(index)
        directions = (1,) if field == "F2" else (1, -1)
        self.actions = [
            (axis, first, second, direction)
            for axis, groups in enumerate(self.groups)
            for indices in groups.values()
            for first, second in permutations(indices, 2)
            for direction in directions
        ]

    def flip(self, action):
        axis, first, second, direction = action
        left, right = _AXES[axis]
        one = list(self.state[first])
        two = list(self.state[second])
        if axis == 2:
            # Move the sign of W to the left factor so the shared factors agree.
            for term, index in ((one, first), (two, second)):
                term[axis] = self.keys[index][axis]
                term[left] = _signed(term[left], self.signs_w[index])
        # b⊗c + d⊗e = (b+s*d)⊗c + d⊗(e-s*c), for either s.
        one[left] = _add(one[left], two[left], direction)
        two[right] = _add(two[right], one[right], -direction)
        if not _within_cap(one[left]) or not _within_cap(two[right]):
            return None
        return _canonical(tuple(one)), _canonical(tuple(two))

    def _merge(self, term, second, second_sign_w, differing, keys, sign_w):
        sign_is_shared = differing != 2
        first_factor = _signed(term[differing], sign_w if sign_is_shared else 1)
        second_factor = _signed(second[differing], second_sign_w if sign_is_shared else 1)
        merged = _add(first_factor, second_factor)
        if not _within_cap(merged):
            return None
        result = list(keys)
        result[differing] = merged
        return _canonical(tuple(result))

    def reduce(self, action, replacements, counts):
        # Unchanged pairs retain their original indices. Only inserted terms
        # and terms they merge with can expose a new reduction.
        removed = {action[1], action[2]}
        added = []
        for replacement in replacements:
            term = replacement
            while all(_support(factor) for factor in term):
                keys, sign_w = _term_keys(term)
                for differing, (left, right) in enumerate(_AXES):
                    pair = keys[left], keys[right]
                    merged = None
                    for index in self.pairs[differing].get(pair, ()):
                        if index in removed:
                            continue
                        merged = self._merge(
                            term, self.state[index], self.signs_w[index], differing, keys, sign_w,
                        )
                        if merged is not None:
                            removed.add(index)
                            break
                        counts["reduction_cap_skips"] += 1
                    if merged is None and added:
                        other_keys, other_sign_w = _term_keys(added[0])
                        if pair == (other_keys[left], other_keys[right]):
                            merged = self._merge(term, added[0], other_sign_w, differing, keys, sign_w)
                            if merged is not None:
                                added.pop()
                            else:
                                counts["reduction_cap_skips"] += 1
                    if merged is not None:
                        break
                if merged is None:
                    added.append(term)
                    break
                counts["reductions"] += 1
                term = merged
            else:
                counts["zero_terms_removed"] += 1

        kept = [term for index, term in enumerate(self.state) if index not in removed]
        return tuple(sorted(kept + added))

    def features(self, action, replacements, origin_rank, widths):
        axis, first, second, direction = action
        left, right = _AXES[axis]
        key_one, key_two = self.keys[first], self.keys[second]
        support_one = [_support(factor) for factor in key_one]
        support_two = [_support(factor) for factor in key_two]
        rank = len(self.state)
        return (
            *(float(axis == dim) for dim in range(3)),
            float(direction),
            rank / origin_rank,
            support_one[axis].bit_count() / widths[axis],
            *(supports[dim].bit_count() / widths[dim]
              for supports in (support_one, support_two) for dim in (left, right)),
            *((support_one[dim] & support_two[dim]).bit_count() / widths[dim]
              for dim in (left, right)),
            _support(replacements[0][left]).bit_count() / widths[left],
            _support(replacements[1][right]).bit_count() / widths[right],
            *(len(self.groups[dim][keys[dim]]) / rank
              for keys in (key_one, key_two) for dim in (axis, left, right)),
        )


class _Policy:
    """One hidden tanh layer, trained on rank drops and novel graph states."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(Random(seed).getrandbits(64))
        self.observations = []
        self.weights = None
        self.updates = 0

    def _hidden(self, inputs):
        if self.weights is None:
            self.weights = self.rng.normal(0, 0.15, (inputs.shape[1], 16))
            self.bias = np.zeros(16)
            self.output = self.rng.normal(0, 0.08, 16)
            self.offset = 0.0
        return np.tanh(inputs @ self.weights + self.bias)

    def score(self, rows):
        return self._hidden(np.asarray(rows, dtype=np.float64)) @ self.output + self.offset

    def train(self):
        rows, rank_drops, novel = zip(*self.observations)
        inputs = np.asarray(rows, dtype=np.float64)
        targets = np.asarray(rank_drops, dtype=np.float64) + np.where(novel, 0.125, -0.125)
        hidden = self._hidden(inputs)
        error = hidden @ self.output + self.offset - targets
        gradient = 2.0 * error / len(targets)
        through_hidden = gradient[:, None] * self.output * (1.0 - hidden ** 2)
        self.weights -= 0.08 * (inputs.T @ through_hidden)
        self.bias -= 0.08 * through_hidden.sum(axis=0)
        self.output -= 0.08 * (hidden.T @ gradient)
        self.offset -= 0.08 * float(gradient.sum())
        self.updates += 1
        self.observations.clear()
        updated_error = self._hidden(inputs) @ self.output + self.offset - targets
        return {
            "samples": len(targets),
            "rank_drop_outcomes": sum(rank_drops),
            "novel_outcomes": sum(novel),
            "mse_before": float(np.mean(error ** 2)),
            "mse_after": float(np.mean(updated_error ** 2)),
        }


@dataclass(frozen=True, slots=True)
class _Probe:
    action: tuple
    replacements: tuple


def _draw_probes(graph, rng, count, deadline, counts, *, max_draws=None):
    probes = []
    draw_end = counts["actions_drawn"] + (len(graph.actions) if max_draws is None else max_draws)
    while (graph.actions and len(probes) < count and counts["actions_drawn"] < draw_end
           and perf_counter() < deadline):
        index = rng.randrange(len(graph.actions))
        action = graph.actions[index]
        graph.actions[index] = graph.actions[-1]
        graph.actions.pop()
        counts["actions_drawn"] += 1
        replacements = graph.flip(action)
        if replacements is None:
            counts["flip_cap_skips"] += 1
        else:
            counts["candidates_constructed"] += 1
            probes.append(_Probe(action, replacements))
    return probes


def search(shape, field, method, seed, *, budget_steps, time_limit_s) -> dict:
    """Return the exact best algorithm and evidence for a shared probe budget.

    Both policies draw uniformly from the same pool of legal ordered flips.
    Each sampled action, including a coefficient rejection, costs one step.
    An action score and an online update also cost one step each. An incumbent
    is available at the charged step of its entire batch and at verification time.
    The wall limit is checked before work units, and returned wall time also
    includes setup, completed in-flight work, and output verification.
    """
    started = perf_counter()
    if field not in ("F2", "Z"):
        raise ValueError("flip-graph search supports F2 and Z")
    if method not in _METHODS:
        raise ValueError(f"unknown flip-graph method: {method}")
    if type(seed) is not int:
        raise ValueError("seed must be a Python integer")
    if type(budget_steps) is not int or budget_steps < 0:
        raise ValueError("budget_steps must be a nonnegative Python integer")
    if time_limit_s is not None and (
        type(time_limit_s) not in (float, int) or not isfinite(time_limit_s) or time_limit_s < 0
    ):
        raise ValueError("time_limit_s must be finite and nonnegative, or None")
    wall_limit = time_limit_s if time_limit_s is not None else float("inf")
    deadline = started + wall_limit
    origin = naive_decomposition(shape, field)
    canonical = verify_naive_start(origin)
    exact = verify_exact(origin, coefficient_cap=_COEFFICIENT_CAP)
    naive = _encode(origin)
    origin_rank = len(naive)
    if not canonical["pass"] or not exact["pass"] or exact["rank"] != origin_rank:
        raise RuntimeError("generated canonical unit decomposition failed independent verification")

    m, n, p = origin["shape"]
    widths = (m * n, n * p, m * p)
    rng, exploration = Random(seed), Random(seed ^ 0x2D32BF61)
    guided = _METHODS[method] == "neural_guided_flip_graph"
    policy = _Policy(seed) if guided else None
    current = best = naive
    seen = {naive}
    algorithm, best_validation = origin, exact
    counts = Counter(dict.fromkeys((
        "graphs", "raw_actions", "actions_drawn", "flip_cap_skips", "candidates_constructed", "flips",
        "scored_actions", "reductions", "reduction_cap_skips", "zero_terms_removed", "exact_checks", "restarts",
        "training_updates", "training_samples", "novel_states", "over_deadline_candidates",
    ), 0))
    counts["exact_checks"] = 1
    stages = dict.fromkeys(("setup", "generate", "draw", "features", "score", "evaluate", "verify", "train"), 0.0)
    stages["setup"] = perf_counter() - started
    steps = evaluated = decision_count = last_progress = 0
    decisions, training, restarts = [], [], []
    rank_trace = [{"step": 0, "time_s": 0.0, "elapsed_s": 0.0, "rank": origin_rank}]
    stop_reason = "step_budget"
    while steps < budget_steps:
        if perf_counter() >= deadline:
            stop_reason = "time_budget"
            break
        if decision_count - last_progress >= _RESTART_AFTER and current != naive:
            counts["restarts"] += 1
            restarts.append({"step": steps, "time_s": perf_counter() - started, "reason": "plateau"})
            current = naive
            last_progress = decision_count

        began = perf_counter()
        graph = _Graph(current, field)
        counts["graphs"] += 1
        counts["raw_actions"] += len(graph.actions)
        stages["generate"] += perf_counter() - began
        began = perf_counter()
        remaining = budget_steps - steps
        scored_batch_size = min(_PROBES_PER_DECISION, remaining // 2)
        can_score = policy is not None and policy.updates > 0 and scored_batch_size >= 2
        batch_size = scored_batch_size if can_score else min(_PROBES_PER_DECISION, remaining)
        draws_before = counts["actions_drawn"]
        probes = _draw_probes(graph, rng, batch_size, deadline, counts, max_draws=remaining)
        stages["draw"] += perf_counter() - began
        drawn = counts["actions_drawn"] - draws_before
        steps += drawn
        if probes:
            decision_count += 1

        uniform_index = rng.randrange(len(probes)) if probes else None
        chosen_index = uniform_index
        features, scores, model_index = [], None, None
        policy_used = False
        if policy is not None and probes and perf_counter() < deadline:
            began = perf_counter()
            features = [graph.features(probe.action, probe.replacements, origin_rank, widths) for probe in probes]
            stages["features"] += perf_counter() - began
        if (can_score and len(probes) > 1 and steps + len(probes) <= budget_steps
                and features and perf_counter() < deadline):
            began = perf_counter()
            steps += len(probes)
            counts["scored_actions"] += len(probes)
            scores = policy.score(features).tolist()
            model_index = max(range(len(scores)), key=scores.__getitem__)
            policy_used = exploration.random() >= _EXPLORATION_RATE
            if policy_used:
                chosen_index = model_index
            stages["score"] += perf_counter() - began

        parent_rank = len(current)
        outcomes = []
        for index, probe in enumerate(probes):
            axis, first, second, direction = probe.action
            step = steps - len(probes) + index + 1
            outcome = {
                "step": step, "axis": axis, "terms": [first, second], "direction": direction,
                "rank": None, "time_s": None, "novel": None, "within_time_budget": None,
            }
            outcomes.append(outcome)
            if perf_counter() >= deadline:
                continue
            began = perf_counter()
            state = graph.reduce(probe.action, probe.replacements, counts)
            counts["flips"] += 1
            evaluated += 1
            rank = len(state)
            novel = state not in seen
            if novel:
                seen.add(state)
                counts["novel_states"] += 1
            stages["evaluate"] += perf_counter() - began
            finished = perf_counter() - started
            if finished <= wall_limit and rank < len(best):
                began = perf_counter()
                candidate = _decode(state, origin["shape"], field, widths)
                validation = verify_exact(candidate, coefficient_cap=_COEFFICIENT_CAP)
                counts["exact_checks"] += 1
                verified_at = perf_counter()
                stages["verify"] += verified_at - began
                finished = verified_at - started
                if not validation["pass"] or validation["rank"] != rank:
                    raise RuntimeError(f"flip-graph move at step {step} failed independent verification")
                if finished <= wall_limit:
                    best, algorithm, best_validation = state, candidate, validation
                    rank_trace.append({
                        "step": steps, "probe_step": step, "time_s": finished, "elapsed_s": finished, "rank": rank,
                    })
                    last_progress = decision_count
            within_budget = finished <= wall_limit
            outcome.update(rank=rank, time_s=finished, novel=novel, within_time_budget=within_budget)
            if not within_budget:
                counts["over_deadline_candidates"] += 1
                continue
            if index == chosen_index:
                current = state
            if features:
                policy.observations.append((features[index], rank < parent_rank, novel))

        if drawn:
            decisions.append({
                "step": steps, "time_s": perf_counter() - started,
                "parent_rank": parent_rank, "rank": len(current), "best_rank": len(best),
                "uniform_index": uniform_index, "chosen_index": chosen_index, "model_index": model_index,
                "model_used": policy_used, "training_updates": policy.updates if policy is not None else 0,
                "scores": scores, "score_steps": len(scores) if scores is not None else 0,
                "actions_drawn": drawn, "flip_cap_skips": drawn - len(probes),
                "candidates_constructed": len(probes), "probes": outcomes,
            })
        if not probes:
            if perf_counter() >= deadline:
                stop_reason = "time_budget"
                break
            if steps == budget_steps:
                break
            if current == naive:
                stop_reason = "no_legal_actions"
                break
            counts["restarts"] += 1
            restarts.append({"step": steps, "time_s": perf_counter() - started, "reason": "no_legal_actions"})
            current = naive
            last_progress = decision_count
            continue
        if (policy is not None and policy.observations and decision_count % _DECISIONS_PER_UPDATE == 0
                and steps < budget_steps and perf_counter() < deadline):
            began = perf_counter()
            steps += 1
            record = policy.train()
            elapsed = perf_counter() - began
            stages["train"] += elapsed
            counts["training_updates"] += 1
            counts["training_samples"] += record["samples"]
            training.append(dict(record, step=steps, time_s=perf_counter() - started, wall_s=elapsed))

    counts["candidate_probes"] = counts["actions_drawn"]
    unfinished = counts["candidates_constructed"] - evaluated
    budget_operations = {
        "candidate_probe": counts["candidate_probes"],
        "policy_score": counts["scored_actions"],
        "policy_fit": counts["training_updates"],
    }
    if unfinished or counts["over_deadline_candidates"]:
        stop_reason = "time_budget"
    hit = len(best) < origin_rank
    decision_summary = {
        "total": decision_count,
        "model_used": sum(d["model_used"] for d in decisions),
        "different_from_uniform": sum(d["chosen_index"] != d["uniform_index"] for d in decisions),
    }
    wall = perf_counter() - started
    return {
        "algorithm": algorithm, "candidate": algorithm, "shape": origin["shape"], "field": field,
        "method": method, "resolved_method": _METHODS[method], "seed": seed,
        "origin": "canonical_mnp_unit_basis", "origin_rank": origin_rank,
        "start_verified": True, "origin_validated": True,
        "origin_validation": {"pass": True, "canonical": canonical, "exact": exact},
        "best_validation": best_validation, "best_rank": len(best), "rank": len(best),
        "hit": hit, "hit_step": rank_trace[1]["step"] if hit else None,
        "hit_time_s": rank_trace[1]["time_s"] if hit else None, "rank_trace": rank_trace,
        "fallback": not hit, "fallback_reason": None if hit else "no_verified_rank_improvement",
        "steps": steps, "evaluated_candidates": evaluated, "unfinished_probes": unfinished,
        "budget_steps": budget_steps, "time_limit_s": time_limit_s, "wall_s": wall,
        "budget": {
            "steps_used": sum(budget_operations.values()),
            "operations": budget_operations,
            "policy_fit_elapsed_s": stages["train"],
        },
        "time_budget_overrun_s": max(0.0, wall - time_limit_s) if time_limit_s is not None else 0.0,
        "stop_reason": stop_reason, "operation_counts": dict(counts), "operation_time_s": stages,
        "coefficient_cap": _COEFFICIENT_CAP, "restarts": restarts,
        "decisions": decisions, "decision_summary": decision_summary, "neural_training": training,
    }
