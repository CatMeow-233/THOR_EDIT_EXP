"""Run the CPU-only exact matrix multiplication benchmark for stages A and B."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import platform
from fractions import Fraction
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.fast_matmul import exact_verifier, flip_graph, lifting, neural_train, tensor_ops


SMALL = (2, 2, 2)
MEDIUM = (3, 3, 3)
FRONTIER = ((2, 3, 3), (3, 3, 4), (4, 4, 4))
SHAPES = (SMALL, MEDIUM, *FRONTIER)
NEURAL = {
    SMALL: ("continuous_sgd_r7", "discrete_neural_strassennet", "continuous_prune_8to7"),
    MEDIUM: ("continuous_sgd_r23", "discrete_neural_r23"),
}
UNIFORM = "flip_graph_uniform"
GUIDED = "neural_guided_flip_graph"
LIFT = "lift_mod2"
A1_SEARCH = "flip_graph_from_naive"
FIELDS = ("F2", "Z", "Q")
REFERENCE_RANKS = {
    SMALL: {"F2": 7, "Z": 7, "Q": 7},
    MEDIUM: {"F2": 23, "Z": 23, "Q": 23},
    FRONTIER[0]: {"F2": 15, "Z": 15, "Q": 15},
    FRONTIER[1]: {"F2": 29, "Z": 29, "Q": 29},
    FRONTIER[2]: {"F2": 47, "Z": 49, "Q": 48},
}
FACTOR_KEYS = ("shape", "field", "U", "V", "W")
TRIAL_SEED = 20261201


def shape_name(shape):
    return "x".join(map(str, shape))


def rank(candidate):
    return len(candidate["U"])


def accepted(report):
    return report["pass"]


def plain_factor(candidate):
    return {key: candidate[key] for key in FACTOR_KEYS}


def factor_id(candidate):
    data = json.dumps(plain_factor(candidate), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def factor_metrics(candidate):
    term_nnz = {
        key: [sum(Fraction(entry) != 0 for entry in term) for term in candidate[key]]
        for key in ("U", "V", "W")
    }
    outputs = [
        sum(Fraction(row[index]) != 0 for row in candidate["W"])
        for index in range(candidate["shape"][0] * candidate["shape"][2])
    ]
    additions = {key: sum(max(nnz - 1, 0) for nnz in term_nnz[key]) for key in ("U", "V")}
    additions["output"] = sum(max(nnz - 1, 0) for nnz in outputs)
    coefficients = [
        Fraction(entry)
        for key in ("U", "V", "W")
        for row in candidate[key]
        for entry in row
        if Fraction(entry) != 0
    ]
    maximum = max(map(abs, coefficients), default=Fraction(0))
    return {
        "rank": rank(candidate),
        "matrix_scalar_products": rank(candidate),
        "additions": {**additions, "total": sum(additions.values())},
        "nonzero_counts_by_term": term_nnz,
        "output_summands": outputs,
        "max_abs_coefficient": str(maximum) if maximum.denominator != 1 else int(maximum),
        "nonunit_coefficient_scalings": sum(abs(x) != 1 for x in coefficients),
        "coefficient_negations": sum(x == -1 for x in coefficients),
        "max_coefficient_denominator": max((x.denominator for x in coefficients), default=1),
    }


def control_cases():
    integer = tensor_ops.naive_decomposition(SMALL, "Z")
    binary = tensor_ops.naive_decomposition(SMALL, "F2")
    changed = deepcopy(integer)
    index = changed["W"][0].index(1)
    changed["W"][0][index] = 0
    rational = tensor_ops.naive_decomposition(SMALL, "Q")
    almost = deepcopy(rational)
    u_index = almost["U"][0].index(1)
    v_index = almost["V"][0].index(1)
    almost["U"][0][u_index] = "100001/100000"
    floating = deepcopy(almost)
    floating["U"][0][u_index] = 1.00001
    giant = deepcopy(rational)
    giant["U"][0][u_index] = 1001
    giant["V"][0][v_index] = "1/1001"

    forged = deepcopy(binary)
    for key in ("U", "V", "W"):
        forged[key][0] = deepcopy(forged[key][1])
    reduced_origins = []
    for shape, false_rank in ((MEDIUM, 23), (FRONTIER[2], 49)):
        candidate = tensor_ops.naive_decomposition(shape, "F2")
        for key in ("U", "V", "W"):
            candidate[key] = candidate[key][:false_rank]
        reduced_origins.append(candidate)
    return integer, binary, changed, almost, floating, giant, forged, reduced_origins


def gate_rejects(verification, candidate):
    try:
        return not accepted(verification(candidate))
    except (TypeError, ValueError):
        return True


def control_gates():
    integer, binary, changed, almost, floating, giant, forged, reduced = control_cases()
    return {
        "canonical_exact_Z": accepted(exact_verifier.verify_exact(integer)),
        "canonical_exact_F2": accepted(exact_verifier.verify_exact(binary)),
        "changed_nonzero_term_rejected": gate_rejects(exact_verifier.verify_exact, changed),
        "exact_rational_error_1e_5_rejected": gate_rejects(exact_verifier.verify_exact, almost),
        "floating_error_1e_5_rejected": gate_rejects(exact_verifier.verify_exact, floating),
        "coefficient_over_1000_rejected": gate_rejects(exact_verifier.verify_exact, giant),
        "canonical_origin_accepted": accepted(exact_verifier.verify_naive_start(binary)),
        "forged_mnp_origin_rejected": gate_rejects(exact_verifier.verify_naive_start, forged),
        "forged_rank_23_origin_rejected": gate_rejects(exact_verifier.verify_naive_start, reduced[0]),
        "forged_rank_49_origin_rejected": gate_rejects(exact_verifier.verify_naive_start, reduced[1]),
    }


def register_factor(factors, candidate, origin):
    candidate = plain_factor(candidate)
    identity = factor_id(candidate)
    if identity not in factors:
        gate = exact_verifier.verify_exact(candidate)
        if not accepted(gate):
            raise ValueError(f"claimed exact factor {identity} failed independent gate: {gate}")
        factors[identity] = {
            "factor_id": identity,
            "candidate": candidate,
            "exact_gate": gate,
            "metrics": factor_metrics(candidate),
            "provenance": [],
        }
    factors[identity]["provenance"].append(origin)
    return identity


def seed_run(shape, method, field, seed, budget, factors, source=None):
    start = perf_counter()
    if source is not None:
        report = lifting.lift_mod2(factors[source]["candidate"], seed=seed, **budget)
    elif method in NEURAL.get(shape, ()):
        report = neural_train.train(shape, method, seed, **budget)
    else:
        report = flip_graph.search(shape, field, method, seed, **budget)
    elapsed = perf_counter() - start
    return collect_run(shape, field, method, seed, budget, elapsed, report, factors, source)


def collect_run(shape, field, method, seed, budget, elapsed, report, factors, source=None):
    kind = "lift" if source else "neural" if method in NEURAL.get(shape, ()) else "search"
    candidate = report.get("candidate", report.get("algorithm"))
    if candidate is not None and candidate["shape"] != list(shape):
        raise ValueError("candidate shape does not match run shape")
    details = {
        key: val for key, val in report.items()
        if key not in {"candidate", "algorithm", "decisions"}
    }
    if kind == "search":
        evidence = search_decision_evidence(report)
        details["decision_evidence"] = evidence
        details["rank_trace"] = [
            report["rank_trace"][0].copy(), *(hit.copy() for hit in evidence["verified_hits"]),
        ]
        ledger = report["budget"]
        effective = {
            **ledger, "elapsed_s": report["wall_s"], "termination": report["stop_reason"],
            "overrun_s": report["time_budget_overrun_s"],
            "truncated": report["stop_reason"] in {"step_budget", "time_budget"},
        }
    elif kind == "neural":
        effective = {
            "optimizer_steps": report["steps"], "rounding_attempts": report["rounding_attempts"],
            "optimizer_step_cap": report["budget_steps"],
            "projection_attempt_cap": report["rounding_attempt_limit"],
            "projection_exact_checks": report["exact_attempts"],
            "elapsed_s": report["elapsed_s"], "termination": report["stop_reason"],
            "overrun_s": report["wall_overrun_s"],
            "truncated": report["stop_reason"] in {"step_budget", "time_limit"},
        }
    else:
        effective = {
            "steps_used": report["attempted"], "elapsed_s": report["elapsed_s"],
            "termination": report["termination"],
            "overrun_s": max(0.0, report["elapsed_s"] - budget["time_limit_s"]),
            "truncated": report["termination"] in {"budget_exhausted", "time_limit"},
        }
    origin = {"method": method, "seed": seed, "kind": kind, "source_factor_id": source}
    identity = register_factor(factors, candidate, origin) if candidate is not None else None
    entry = factors[identity] if identity else None
    actual_field = entry["candidate"]["field"] if entry else None
    actual_rank = entry["metrics"]["rank"] if entry else None
    target = REFERENCE_RANKS[shape][actual_field or field]
    trace_key = "wall_s" if kind == "search" else "elapsed_s"
    target_elapsed = next(
        (event["elapsed_s"] for event in details.get("rank_trace", []) if event["rank"] <= target),
        report[trace_key] if actual_rank is not None and actual_rank <= target else None,
    )
    row = {
        "shape": list(shape),
        "method": method,
        "kind": kind,
        "seed": seed,
        "requested_field": field,
        "exact_field": actual_field,
        "factor_id": identity,
        "source_factor_id": source,
        "exact_rank": actual_rank,
        "target_rank": target,
        "target_hit": actual_rank is not None and actual_rank <= target,
        "target_hit_elapsed_s": target_elapsed,
        "improvement_over_naive": actual_rank is not None and actual_rank < math.prod(shape),
        "additions": entry["metrics"]["additions"]["total"] if entry else None,
        "max_abs_coefficient": entry["metrics"]["max_abs_coefficient"] if entry else None,
        "elapsed_s": elapsed,
        "nominal_budget": budget,
        "effective_budget": effective,
        "report": details,
    }
    if kind == "search" and not search_budget_ok(row):
        raise ValueError(f"invalid search budget or incumbent trace for {shape}/{field}/{method}/{seed}")
    return row


def budget_ledger(row):
    return row["report"]["budget"]


def search_decision_evidence(report):
    """Reconcile native batches and retain the charged step of each verified incumbent."""
    trace_hits = {(event["elapsed_s"], event["rank"]): event for event in report["rank_trace"][1:]}
    operations = dict.fromkeys(("candidate_probe", "policy_score", "policy_fit"), 0)
    training = iter(report["neural_training"])
    fit = next(training, None)
    charged = evaluated = rejected = constructed = late = 0
    hits = []
    for decision in report["decisions"]:
        while fit is not None and fit["step"] < decision["step"]:
            charged += 1
            if fit["step"] != charged:
                raise ValueError("invalid training step in search ledger")
            operations["policy_fit"] += 1
            fit = next(training, None)
        probes = decision["probes"]
        draws = decision["actions_drawn"]
        skips = decision["flip_cap_skips"]
        if skips < 0 or draws != skips + len(probes) or len(probes) != decision["candidates_constructed"]:
            raise ValueError("invalid coefficient precheck counts")
        score_count = len(decision["scores"] or [])
        if score_count not in (0, len(probes)) or decision["score_steps"] != score_count:
            raise ValueError("invalid charged policy scores in search decision")
        operations["candidate_probe"] += draws
        operations["policy_score"] += score_count
        rejected += skips
        constructed += len(probes)
        charged += draws + score_count
        if charged != decision["step"]:
            raise ValueError("invalid charged decision step")
        for index, probe in enumerate(probes, start=1):
            if probe["step"] != charged - len(probes) + index:
                raise ValueError("invalid candidate step inside charged decision")
            if probe["rank"] is None:
                continue
            evaluated += 1
            within = probe["time_s"] <= report["time_limit_s"]
            if probe["within_time_budget"] != within or probe["time_s"] > decision["time_s"]:
                raise ValueError("invalid probe completion time")
            late += not within
            mark = trace_hits.pop((probe["time_s"], probe["rank"]), None)
            if mark is None:
                continue
            if not within or mark["step"] != charged or mark["probe_step"] != probe["step"]:
                raise ValueError("invalid step or deadline of verified incumbent")
            hits.append(mark)
    if fit is not None:
        charged += 1
        operations["policy_fit"] += 1
        if fit["step"] != charged or next(training, None) is not None:
            raise ValueError("invalid final training step in search ledger")
    if trace_hits or len(hits) != len(report["rank_trace"]) - 1:
        raise ValueError("verified incumbent has no corresponding probe")
    return {
        "operations": operations, "constructed": constructed, "precheck_rejections": rejected,
        "evaluated": evaluated, "late": late, "verified_hits": hits,
    }


def search_budget_ok(row):
    report = row["report"]
    ledger = budget_ledger(row)
    operations = ledger["operations"]
    used = ledger["steps_used"]
    trace = report["rank_trace"]
    counts = report["operation_counts"]
    timing = report["operation_time_s"]
    evidence = report["decision_evidence"]
    training = report["neural_training"]
    nominal = row["nominal_budget"]
    wall = report["wall_s"]
    limit = nominal["time_limit_s"]
    fit_steps = [fit["step"] for fit in training]
    fit_times = [fit["wall_s"] for fit in training]
    return (
        row["kind"] == "search"
        and row["method"] in {A1_SEARCH, UNIFORM, GUIDED}
        and (row["shape"], row["requested_field"], row["seed"], row["method"])
        == (report["shape"], report["field"], report["seed"], report["method"])
        and row["exact_field"] == row["requested_field"] in {"F2", "Z"}
        and (report["budget_steps"], report["time_limit_s"]) == (nominal["budget_steps"], limit)
        and 0 <= used <= nominal["budget_steps"]
        and used == sum(operations.values()) == report["steps"]
        and set(operations) == {"candidate_probe", "policy_score", "policy_fit"}
        and operations == evidence["operations"]
        and all(type(count) is int and count >= 0 for count in operations.values())
        and operations["candidate_probe"] == counts["candidate_probes"] == counts["actions_drawn"]
        == evidence["constructed"] + evidence["precheck_rejections"]
        and evidence["precheck_rejections"] == counts["flip_cap_skips"]
        and evidence["constructed"] == counts["candidates_constructed"]
        == report["evaluated_candidates"] + report["unfinished_probes"]
        and evidence["evaluated"] == report["evaluated_candidates"] == counts["flips"]
        and evidence["late"] == counts["over_deadline_candidates"]
        and operations["policy_score"] == counts["scored_actions"]
        and operations["policy_fit"] == counts["training_updates"] == len(training)
        and (row["method"] == GUIDED or operations["policy_score"] == operations["policy_fit"] == 0)
        and len(fit_steps) == len(set(fit_steps)) and fit_steps == sorted(fit_steps)
        and all(0 < fit["step"] <= used and 0 < fit["wall_s"] <= fit["time_s"] <= wall for fit in training)
        and math.isclose(ledger["policy_fit_elapsed_s"], timing["train"], rel_tol=1e-9)
        and math.isclose(timing["train"], math.fsum(fit_times), rel_tol=1e-9)
        and bool(timing["score"]) == bool(operations["policy_score"])
        and all(0 <= phase <= wall for phase in timing.values())
        and math.fsum(timing.values()) <= wall + 1e-9
        and 0 <= wall <= row["elapsed_s"]
        and math.isclose(report["time_budget_overrun_s"], max(0.0, wall - limit), abs_tol=1e-9)
        and bool(trace) and trace[0] == {
            "step": 0, "time_s": 0.0, "elapsed_s": 0.0, "rank": math.prod(row["shape"]),
        }
        and trace[1:] == evidence["verified_hits"]
        and all(
            a["step"] <= b["step"] and a["elapsed_s"] < b["elapsed_s"] and a["rank"] > b["rank"]
            for a, b in zip(trace, trace[1:])
        )
        and all(
            0 < event["rank"] and 0 < event["probe_step"] <= event["step"] <= used
            and 0 < event["elapsed_s"] == event["time_s"] <= min(wall, limit)
            for event in trace[1:]
        )
        and trace[-1]["rank"] == row["exact_rank"] == report["best_validation"]["rank"]
        and accepted(report["best_validation"])
    )


def neural_budget_ok(row):
    report = row["report"]
    nominal = row["nominal_budget"]
    return (
        0 <= report["steps"] <= report["budget_steps"] == nominal["budget_steps"]
        and 0 <= report["exact_attempts"] <= report["rounding_attempts"]
        <= report["rounding_attempt_limit"] == nominal["budget_steps"]
        and report["time_limit_s"] == nominal["time_limit_s"]
        and 0 <= report["elapsed_s"] <= row["elapsed_s"]
    )


def rank_at(trace, key, limit):
    return min(event["rank"] for event in trace if event[key] <= limit)


def pair_comparison(uniform, guided):
    identity = ("shape", "requested_field", "seed", "nominal_budget")
    if (
        (uniform["method"], guided["method"]) != (UNIFORM, GUIDED)
        or any(uniform[key] != guided[key] for key in identity)
        or not all(search_budget_ok(row) for row in (uniform, guided))
    ):
        raise ValueError("comparison requires valid uniform/guided runs with matching shape, domain, seed and caps")
    uniform_budget, guided_budget = budget_ledger(uniform), budget_ledger(guided)
    wall = uniform["nominal_budget"]["time_limit_s"]
    common_steps = min(uniform_budget["steps_used"], guided_budget["steps_used"])
    nominal_steps = uniform["nominal_budget"]["budget_steps"]
    traces = (uniform["report"]["rank_trace"], guided["report"]["rank_trace"])
    wall_trace = [
        {"elapsed_s": wall * fraction, "uniform_rank": rank_at(traces[0], "elapsed_s", wall * fraction),
         "guided_rank": rank_at(traces[1], "elapsed_s", wall * fraction)}
        for fraction in (0, 0.25, 0.5, 0.75, 1)
    ]
    step_trace = [
        {"step": step, "uniform_rank": rank_at(traces[0], "step", step),
         "guided_rank": rank_at(traces[1], "step", step)}
        for step in sorted({0, common_steps // 4, common_steps // 2, 3 * common_steps // 4, common_steps})
    ]
    policy_steps = guided_budget["operations"].get("policy_fit", 0)
    policy_elapsed = guided_budget.get("policy_fit_elapsed_s", 0.0)
    score_steps = guided_budget["operations"].get("policy_score", 0)
    score_elapsed = guided["report"]["operation_time_s"]["score"]
    return {
        "shape": uniform["shape"],
        "seed": uniform["seed"],
        "field": uniform["requested_field"],
        "wall_limit_s": wall,
        "step_cap": nominal_steps,
        "same_caps": True,
        "same_identity": True,
        "common_consumed_steps": common_steps,
        "uniform_steps": uniform_budget["steps_used"],
        "guided_steps": guided_budget["steps_used"],
        "policy_fit_steps": policy_steps,
        "policy_fit_elapsed_s": policy_elapsed,
        "policy_score_steps": score_steps,
        "policy_score_elapsed_s": score_elapsed,
        "policy_cost_included": True,
        "wall_checkpoints": wall_trace,
        "step_checkpoints": step_trace,
        "guided_beats_uniform_at_wall_cap": wall_trace[-1]["guided_rank"] < wall_trace[-1]["uniform_rank"],
        "guided_beats_uniform_at_equal_consumed_steps": step_trace[-1]["guided_rank"] < step_trace[-1]["uniform_rank"],
    }


def mean_or_none(values):
    return statistics.mean(values) if values else None


def summarize(rows):
    grouped = {}
    for row in rows:
        key = (row["method"], row["requested_field"])
        grouped.setdefault(key, []).append(row)
    output = []
    for (method, field), group in grouped.items():
        exact = [row for row in group if row["exact_rank"] is not None]
        best = min(exact, key=lambda row: (row["exact_rank"], row["additions"])) if exact else None
        reports = [row["report"] for row in group]
        rounding = [
            report["rounding_status"] == "failed" for report in reports
            if report.get("rounding_status") in {"failed", "exact_verified"}
        ]
        diagnostics = [r["best_float_diagnostics"] for r in reports if r.get("best_float_diagnostics") is not None]
        coefficient_risk = [d["extreme_raw_coefficient"] or d["extreme_balanced_coefficient"] for d in diagnostics]
        cancellation_risk = [d["extreme_cancellation"] for d in diagnostics]
        suspect = [a or b for a, b in zip(coefficient_risk, cancellation_risk, strict=True)]
        mse = [report["final_mse"] for report in reports if report.get("final_mse") is not None]
        best_mse = [report["best_mse"] for report in reports if report.get("best_mse") is not None]
        low_mse = [report["low_float_loss"] for report in reports if report.get("best_mse") is not None]
        low_mse_thresholds = sorted({r["low_float_loss_threshold"] for r in reports if "low_float_loss_threshold" in r})
        mse_drop = [report["relative_mse_drop"] for report in reports if report.get("relative_mse_drop") is not None]
        rounding_attempts = sum(report.get("rounding_attempts", 0) for report in reports)
        rounding_failures = sum(report.get("rounding_failures", 0) for report in reports)
        hit_count = sum(row["target_hit"] for row in group)
        hit_times = [row["target_hit_elapsed_s"] for row in group if row["target_hit"]]
        output.append({
            "method": method,
            "requested_field": field,
            "exact_result_fields": sorted({row["exact_field"] for row in exact}),
            "runs": len(group),
            "exact_success_count": len(exact),
            "improvement_count": sum(row["improvement_over_naive"] for row in group),
            "improvement_hit_rate": sum(row["improvement_over_naive"] for row in group) / len(group),
            "target_hits": hit_count,
            "target_hit_rate": hit_count / len(group),
            "best_exact_rank": best["exact_rank"] if best else None,
            "best_add_count": best["additions"] if best else None,
            "best_max_abs_coefficient": best["max_abs_coefficient"] if best else None,
            "best_factor_id": best["factor_id"] if best else None,
            "elapsed_total_s": sum(row["elapsed_s"] for row in group),
            "elapsed_mean_s": statistics.mean(row["elapsed_s"] for row in group),
            "target_hit_elapsed_mean_s": mean_or_none(hit_times),
            "target_hit_elapsed_min_s": min(hit_times, default=None),
            "target_hit_elapsed_max_s": max(hit_times, default=None),
            "final_mse_mean": mean_or_none(mse),
            "best_mse_min": min(best_mse, default=None),
            "relative_mse_drop_mean": mean_or_none(mse_drop),
            "low_mse_thresholds": low_mse_thresholds,
            "low_mse_evaluated_trials": len(low_mse),
            "low_mse_hits": sum(low_mse),
            "low_mse_convergence_rate": mean_or_none(low_mse),
            "rounding_evaluated_trials": len(rounding),
            "rounding_failure_rate": mean_or_none(rounding),
            "rounding_failure_per_attempt": rounding_failures / rounding_attempts if rounding_attempts else None,
            "ordinary_rounding_failure_rate": mean_or_none([
                report["ordinary_rounding_failure"] for report in reports
                if report.get("rounding_status") in {"failed", "exact_verified"}
            ]),
            "border_rank_suspect_rate": mean_or_none(suspect),
            "explosive_coefficient_rate": mean_or_none(coefficient_risk),
            "cancellation_risk_rate": mean_or_none(cancellation_risk),
            "largest_observed_raw_coefficient": max(
                (d["max_raw_coefficient"] for d in diagnostics if d["max_raw_coefficient"] is not None),
                default=None,
            ),
            "largest_observed_balanced_coefficient": max(
                (d["max_balanced_coefficient"] for d in diagnostics if d["max_balanced_coefficient"] is not None),
                default=None,
            ),
        })
    return output


def selected_lifts(rows):
    successful = [row for row in rows if row["factor_id"]]
    genuine = [row for row in successful if row["improvement_over_naive"]]
    unchanged = [row for row in successful if not row["improvement_over_naive"]]
    by_source = {
        name: summarize([row for row in rows if row["source_method"] == name])[0]
        for name in sorted({row["source_method"] for row in rows})
    }
    return {
        "attempts": len(rows),
        "exact_successes": len(successful),
        "exact_success_rate": len(successful) / len(rows) if rows else None,
        "improved_successes": len(genuine),
        "no_improvement_successes": len(unchanged),
        "best_exact_rank": min((row["exact_rank"] for row in successful), default=None),
        "by_source_method": by_source,
    }


def comparison_counts(pairs):
    counts = {}
    for name, key in (("fixed_wall", "wall_checkpoints"), ("equal_consumed_steps", "step_checkpoints")):
        endpoints = [pair[key][-1] for pair in pairs]
        guided_wins = sum(p["guided_rank"] < p["uniform_rank"] for p in endpoints)
        uniform_wins = sum(p["guided_rank"] > p["uniform_rank"] for p in endpoints)
        counts[name] = {
            "guided_wins": guided_wins, "uniform_wins": uniform_wins,
            "ties": len(endpoints) - guided_wins - uniform_wins,
        }
    return counts


def run_stage(shape, seeds, budget, factors, notify):
    rows = []
    comparisons = []
    lifts = []
    for seed in seeds:
        for method in NEURAL.get(shape, ()):
            rows.append(seed_run(shape, method, "Q", seed, budget, factors))
        if shape == SMALL:
            for field in ("F2", "Z"):
                rows.append(seed_run(shape, A1_SEARCH, field, seed, budget, factors))
        else:
            # Alternate execution order while keeping the seed and caps the same.
            methods = (UNIFORM, GUIDED) if seed % 2 == 0 else (GUIDED, UNIFORM)
            paired = {
                method: seed_run(shape, method, "F2", seed, budget, factors)
                for method in methods
            }
            rows.extend(paired.values())
            comparisons.append(pair_comparison(paired[UNIFORM], paired[GUIDED]))
            for method, row in paired.items():
                if row["factor_id"] is None:
                    continue
                lifted = seed_run(shape, LIFT, "Z", seed, budget, factors, source=row["factor_id"])
                lifted["source_method"] = method
                lifted["source_rank"] = row["exact_rank"]
                lifted["source_is_naive_rank_fallback"] = not row["improvement_over_naive"]
                lifts.append(lifted)
        notify(f"{shape_name(shape)} 种子 {seed} 完成")
    return {
        "shape": list(shape),
        "naive_rank": math.prod(shape),
        "reference_ranks": REFERENCE_RANKS[shape],
        "runs": rows,
        "summary": summarize(rows),
        "paired_comparisons": comparisons,
        "paired_comparison_counts": comparison_counts(comparisons),
        "lifts": lifts,
        "lift_summary": selected_lifts(lifts),
    }


def audit_factors(factors):
    for entry in factors.values():
        candidate = entry["candidate"]
        a1 = tuple(candidate["shape"]) == SMALL
        modular = candidate["field"] == "F2"
        trials = 1000 if a1 else 64
        cross_field = a1 and modular
        audit = exact_verifier.audit_execution(
            candidate, TRIAL_SEED, trial_count=trials, include_cross_field_fp64=cross_field,
        )
        entry["audit"] = audit
        entry["audit_scope"] = {
            "seed": TRIAL_SEED,
            "trial_count": trials,
            "exact_arithmetic": "F2" if modular else "fractions.Fraction",
            "floating_point": None if modular else "FP64",
            "real_execution_applicable": not modular,
            "cross_field_fp64_scope": "跨域不保证实数恒等式" if cross_field else None,
        }

def register_rational_extensions(factors):
    integer_improvements = tuple(
        entry for entry in factors.values()
        if entry["candidate"]["field"] == "Z" and entry["metrics"]["rank"] < math.prod(entry["candidate"]["shape"])
    )
    for entry in integer_improvements:
        register_factor(
            factors,
            {**entry["candidate"], "field": "Q"},
            {"kind": "coefficient_extension", "method": "Z_to_Q", "seed": None,
             "source_factor_id": entry["factor_id"]},
        )


def is_mod2_lift(source, candidate):
    return (
        source["field"] == "F2" and candidate["field"] == "Z"
        and source["shape"] == candidate["shape"]
        and all(
            source[key] == [[entry % 2 for entry in row] for row in candidate[key]]
            for key in ("U", "V", "W")
        )
    )


def export_best(factors):
    exports = []
    for shape in SHAPES:
        for field in FIELDS:
            group = [
                entry for entry in factors.values()
                if entry["candidate"]["shape"] == list(shape) and entry["candidate"]["field"] == field
            ]
            if not group:
                continue
            # Tie-break by additions and measured coefficient size, then by digest.
            entry = min(group, key=lambda item: (
                item["metrics"]["rank"], item["metrics"]["additions"]["total"],
                Fraction(item["metrics"]["max_abs_coefficient"]), item["factor_id"],
            ))
            exports.append({
                **entry,
                "improvement_over_naive": entry["metrics"]["rank"] < math.prod(shape),
                "naive_rank": math.prod(shape),
                "reference_rank": REFERENCE_RANKS[shape][field],
                "target_hit": entry["metrics"]["rank"] <= REFERENCE_RANKS[shape][field],
            })
    return exports


def readback_ok(path, expected):
    with path.open(encoding="utf-8") as handle:
        reopened = json.load(handle)
    if reopened["algorithms"] != expected:
        return False
    return all(
        factor_id(entry["candidate"]) == entry["factor_id"]
        and accepted(exact_verifier.verify_exact(entry["candidate"]))
        for entry in reopened["algorithms"]
    )


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    destination = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            destination = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        destination.replace(path)
    finally:
        if destination is not None:
            destination.unlink(missing_ok=True)


def cpu_name():
    if platform.system() == "Darwin":
        probe = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                               capture_output=True, text=True, check=False)
        if probe.returncode == 0:
            return probe.stdout.strip()
    return platform.processor() or platform.machine()


def benchmark(seeds, a1_seeds, budget_steps, time_limit_s, out, *, notify=print):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    start = perf_counter()
    budget = {"budget_steps": budget_steps, "time_limit_s": time_limit_s}
    gates = control_gates()
    if not all(gates.values()):
        raise RuntimeError(f"control gate failure: {gates}")

    factors = {}
    for shape in SHAPES:
        for field in FIELDS:
            register_factor(factors, tensor_ops.naive_decomposition(shape, field),
                            {"kind": "canonical_fallback", "method": "canonical_mnp", "seed": None})
    stages = {
        shape: run_stage(shape, a1_seeds if shape == SMALL else seeds, budget, factors, notify)
        for shape in SHAPES
    }
    register_rational_extensions(factors)
    notify(f"执行审计覆盖 {len(factors)} 组不同精确因子")
    audit_factors(factors)
    exact_a1 = [entry for entry in factors.values() if entry["candidate"]["shape"] == list(SMALL)]
    comparisons = [pair for stage in stages.values() for pair in stage["paired_comparisons"]]
    rows = [row for stage in stages.values() for row in stage["runs"] + stage["lifts"]]
    gates.update({
        "all_search_starts_canonical": all(
            row["report"]["start_verified"]
            and accepted(row["report"]["origin_validation"]["canonical"])
            and row["report"]["origin_rank"] == math.prod(row["shape"])
            for row in rows if row["kind"] == "search"
        ),
        "search_budget_ledger_and_anytime_traces": all(
            search_budget_ok(row) for row in rows if row["kind"] == "search"
        ),
        "neural_separate_optimizer_and_projection_caps": all(
            neural_budget_ok(row) for row in rows if row["kind"] == "neural"
        ),
        "paired_search_same_caps": bool(comparisons) and all(pair["same_caps"] for pair in comparisons),
        "paired_search_same_identity": all(pair["same_identity"] for pair in comparisons),
        "policy_fit_cost_in_budget": all(pair["policy_cost_included"] for pair in comparisons),
        "all_associated_factors_exact": all(accepted(entry["exact_gate"]) for entry in factors.values()),
        "all_associated_factors_execute": all(accepted(entry["audit"]) for entry in factors.values()),
        "exact_lifts_match_source_mod2": all(
            is_mod2_lift(factors[row["source_factor_id"]]["candidate"], factors[row["factor_id"]]["candidate"])
            for row in rows if row["kind"] == "lift" and row["factor_id"] is not None
        ),
        "a1_real_audit_coverage": all(
            entry["audit"]["fp64"]["trial_count"] == 1000
            for entry in exact_a1 if entry["candidate"]["field"] != "F2"
        ),
        "a1_f2_cross_field_diagnostics_coverage": all(
            entry["audit"]["fp64"] is None
            and (cross := entry["audit"]["cross_field_fp64"])["trial_count"] == 1000
            and cross["diagnostic_only"] and not cross["affects_pass"] and not cross["real_identity_certified"]
            for entry in exact_a1 if entry["candidate"]["field"] == "F2"
        ),
        "audit_fp64_normalized_error_at_most_1e_9": all(
            entry["audit"]["fp64"]["max_normalized_error"] <= 1e-9
            for entry in factors.values() if entry["audit"]["fp64"] is not None
        ),
    })
    if not all(gates.values()):
        raise RuntimeError(f"benchmark gate failure: {gates}")
    algorithms = export_best(factors)
    exported = {
        "schema_version": 1,
        "factor_convention": {
            "shape": "[m,n,p]",
            "vectors": "row-major A[i*n+k], B[k*p+j], C[i*p+j]",
            "factors": "rows of U/V/W share one scalar product per rank term",
            "coefficient_encoding": "JSON integers or reduced fractions, a/b",
            "addition_model": "left, right and output sums; coefficient scalings listed separately",
        },
        "algorithms": algorithms,
    }
    export_path = out.with_name("discovered_algorithms.json")
    write_json(export_path, exported)
    gates["export_reopened_and_verified"] = readback_ok(export_path, algorithms)
    for shape, stage in stages.items():
        stage["best_exports"] = [
            {
                "field": entry["candidate"]["field"],
                "factor_id": entry["factor_id"],
                "rank": entry["metrics"]["rank"],
                "additions": entry["metrics"]["additions"]["total"],
                "improvement_over_naive": entry["improvement_over_naive"],
                "provenance_kinds": sorted({item["kind"] for item in entry["provenance"]}),
            }
            for entry in algorithms if entry["candidate"]["shape"] == list(shape)
        ]
    exact_index = {
        identity: {
            "shape": entry["candidate"]["shape"], "field": entry["candidate"]["field"],
            "candidate": entry["candidate"],
            "provenance": entry["provenance"], "metrics": entry["metrics"],
            "exact_gate": entry["exact_gate"], "audit": entry["audit"],
            "audit_scope": entry["audit_scope"],
        }
        for identity, entry in factors.items()
    }
    results = {
        "meta": {
            "schema_version": 1,
            "device": "CPU",
            "machine": cpu_name(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "seeds": list(seeds),
            "a1_seeds": list(a1_seeds),
            "nominal_per_run_budget": budget,
            "trial_seed": TRIAL_SEED,
            "wall_elapsed_s": perf_counter() - start,
            "search_runs_are_sequential": True,
            "pair_checkpoint_semantics": "best observed rank carried forward through fixed wall window",
            "rank_trace_step_semantics": "an incumbent is charged every probe and score in its decision batch",
            "budget_units": {
                "search_steps": [
                    "sampled candidate probes, including coefficient precheck rejections",
                    "individual policy scores",
                    "policy fit batches",
                ],
                "search_wall_only": [
                    "graph construction", "feature extraction", "exact verification", "other search orchestration",
                ],
                "neural_steps": "optimizer updates and projection attempts have separate caps; exact projection checks are a subset of projection attempts",
                "lift_steps": "fully checked integer representatives; mod-4 setup and solving are included in the wall clock",
                "shared_wall_cap": "search, training and lift wall times include their own work; registration and execution audits are in total benchmark time",
            },
            "exact_factor_count": len(factors),
            "export_file": export_path.name,
        },
        "gates": {**gates, "all_passed": all(gates.values())},
        "exp_a_2x2": stages[SMALL],
        "exp_a_3x3": stages[MEDIUM],
        "exp_b_frontier": {shape_name(shape): stages[shape] for shape in FRONTIER},
        "exact_factor_index": exact_index,
        "conclusions": {
            "reference_status": {
                "2x2x2": "rank 7 is the established exact optimum",
                "3x3x3": "rank 23 over F2 is proved in arXiv:2610.11823v3; 23 is an upper bound over Z/Q/R; reduction modulo 2 also gives the Z lower bound, with no corresponding conclusion over Q/R",
                "2x3x3": "rank 15 is a known achievement/search reference",
                "3x3x4": "rank 29 is a known achievement/search reference",
                "4x4x4": "47 over F2, 49 over Z and 48 over Q/R are known upper bounds; the Q/R reference uses 1/2 (arXiv:2609.12027v2)",
            },
            "target_hits_total": sum(row["target_hit"] for row in rows),
            "neural_target_hits": sum(row["target_hit"] for row in rows if row["kind"] == "neural"),
            "paired_trials": len(comparisons),
            "paired_comparison_counts": comparison_counts(comparisons),
            "guided_wins_at_wall_cap": sum(pair["guided_beats_uniform_at_wall_cap"] for pair in comparisons),
            "guided_wins_at_equal_consumed_steps": sum(
                pair["guided_beats_uniform_at_equal_consumed_steps"] for pair in comparisons
            ),
            "finite_budget_scope": "outcomes measure this seed set and budget",
            "reference_sources": ["https://arxiv.org/abs/2610.11823v3", "https://arxiv.org/abs/2609.12027v2"],
        },
        "unverified_items": [
            "RTX 5090, CUDA and multi-GPU behavior",
            "performance beyond the sampled seeds and CPU budget",
            "matrix-size extrapolation and asymptotic methods",
            "native integer flip-graph search for A2 and B; these stages use exact integer lifts",
        ],
    }
    write_json(out, results)
    return results


def parse_seeds(value):
    try:
        seeds = tuple(int(seed) for seed in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("种子必须是逗号分隔的整数") from exc
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise argparse.ArgumentTypeError("种子必须互异且位于 [0, 2³²) 内")
    return seeds


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("步数必须为正整数")
    return count


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("墙钟预算必须是有限正数")
    return seconds


def main(argv=None):
    parser = argparse.ArgumentParser(description="在 CPU 上运行精确矩阵乘法 A+B 基准。")
    parser.add_argument("--seeds", type=parse_seeds, default=(0, 1, 2), help="A2 与 B 的种子")
    parser.add_argument("--a1-seeds", type=parse_seeds, default=tuple(range(10)), help="A1 的独立种子")
    parser.add_argument("--budget-steps", type=positive_int, default=18000, help="每次运行的工作步数上限")
    parser.add_argument("--time-limit-s", type=positive_seconds, default=3.0, help="每次运行的墙钟秒数上限")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/fast_matmul/results.json", help="结果 JSON 路径")
    args = parser.parse_args(argv)
    if args.out.name == "discovered_algorithms.json":
        parser.error("--out 需使用与 discovered_algorithms.json 不同的文件名")
    results = benchmark(
        args.seeds, args.a1_seeds, args.budget_steps, args.time_limit_s, args.out,
        notify=lambda message: print(message, flush=True),
    )
    print(f"基准用时 {results['meta']['wall_elapsed_s']:.3f} 秒，门禁状态 {results['gates']['all_passed']}。")
    return 0 if results["gates"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

