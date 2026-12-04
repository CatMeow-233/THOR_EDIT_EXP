"""Focused native and subprocess checks for the exact fast-matmul benchmark."""

from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from time import sleep
import unittest
from unittest.mock import patch

from examples import fast_matmul_benchmark as bench
from research_rl.fast_matmul import exact_verifier, flip_graph, lifting, tensor_ops


ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "examples/fast_matmul_benchmark.py"


def strict_json(path):
    def reject_constant(value):
        raise ValueError(f"non-JSON constant: {value}")

    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject_constant)


def compiled_terms(candidate, convert):
    return [
        tuple(tuple((index, convert(value)) for index, value in enumerate(row) if value)
              for row in term)
        for term in zip(candidate["U"], candidate["V"], candidate["W"], strict=True)
    ]


def direct_bilinear(terms, left, right, shape, *, modulo=None):
    m, _, p = shape
    left_entries = sum(left, [])
    right_entries = sum(right, [])
    result = [0] * (m * p)
    for u, v, w in terms:
        product = sum(c * left_entries[i] for i, c in u) * sum(c * right_entries[j] for j, c in v)
        for index, coefficient in w:
            result[index] += coefficient * product
    return [x % modulo for x in result] if modulo else result


def direct_matmul(left, right, shape, *, modulo=None):
    m, n, p = shape
    entries = [sum(left[i][k] * right[k][j] for k in range(n)) for i in range(m) for j in range(p)]
    return [x % modulo for x in entries] if modulo else entries


def basis_matrix(rows, columns, index):
    return [[int(i * columns + j == index) for j in range(columns)] for i in range(rows)]


def assert_equal_execution(terms, left, right, shape, modulo, description):
    actual = direct_bilinear(terms, left, right, shape, modulo=modulo)
    expected = direct_matmul(left, right, shape, modulo=modulo)
    if actual != expected:
        raise AssertionError(f"{description}: {actual!r} versus {expected!r}")


def audit_export_independently(path, *, exact_trials=16, fp64_trials=24):
    """Reopen factor JSON and evaluate with stdlib arithmetic, without verifier code."""
    document = strict_json(path)
    if document["schema_version"] != 1:
        raise AssertionError("unexpected factor schema version")
    entries = document["algorithms"]
    if not entries:
        raise AssertionError("empty factor export")
    rows = []
    seen = set()
    for entry in entries:
        candidate = entry["candidate"]
        shape = candidate["shape"]
        m, n, p = shape
        field = candidate["field"]
        key = (tuple(shape), field)
        if key in seen or field not in {"F2", "Q", "Z"}:
            raise AssertionError(f"duplicate or unsupported shape/domain {key}")
        seen.add(key)
        description = f"{shape}/{field}"
        modulo = 2 if field == "F2" else None
        convert = int if modulo else Fraction
        sizes = (m * n, n * p, m * p)
        for factor, width in zip(("U", "V", "W"), sizes, strict=True):
            if len(candidate[factor]) != entry["metrics"]["rank"]:
                raise AssertionError(f"{description}: inconsistent factor rank")
            for term in candidate[factor]:
                if len(term) != width or not any(term):
                    raise AssertionError(f"{description}: invalid term or vector width")
                for value in term:
                    if field == "F2" and (type(value) is not int or value not in {0, 1}):
                        raise AssertionError(f"{description}: nonbinary coefficient")
                    if field == "Z" and type(value) is not int:
                        raise AssertionError(f"{description}: nonintegral coefficient")
                    if field == "Q" and type(value) is not int:
                        if type(value) is not str or "/" not in value or str(Fraction(value)) != value:
                            raise AssertionError(f"{description}: noncanonical rational coefficient")
                    if abs(convert(value)) > 1000:
                        raise AssertionError(f"{description}: coefficient exceeds cap")
        terms = compiled_terms(candidate, convert)
        for i in range(m * n):
            for j in range(n * p):
                left = basis_matrix(m, n, i)
                right = basis_matrix(n, p, j)
                assert_equal_execution(terms, left, right, shape, modulo, description)

        rng = random.Random(20261202)

        def value():
            return rng.randint(-20, 20) if modulo else Fraction(rng.randint(-20, 20), rng.randint(1, 9))

        for _ in range(exact_trials):
            left = [[value() for _ in range(n)] for _ in range(m)]
            right = [[value() for _ in range(p)] for _ in range(n)]
            assert_equal_execution(terms, left, right, shape, modulo, description)

        max_normalized_error = None
        if not modulo:
            max_normalized_error = 0.0
            float_terms = compiled_terms(candidate, lambda value: float(Fraction(value)))
            for index in range(fp64_trials):
                scale_a, scale_b = [(1.0, 1.0), (1e45, 1e30), (1e65, 1e-20)][index % 3]
                left = [[rng.uniform(-scale_a, scale_a) for _ in range(n)] for _ in range(m)]
                right = [[rng.uniform(-scale_b, scale_b) for _ in range(p)] for _ in range(n)]
                if n > 1 and index % 3 == 2:
                    for row in left:
                        row[1] = row[0] * (1 + 1e-12)
                    right[1] = [-x for x in right[0]]
                actual = direct_bilinear(float_terms, left, right, shape)
                expected = direct_matmul(left, right, shape)
                norm = max(sum(map(abs, row)) for row in left) * max(sum(map(abs, row)) for row in right)
                error = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
                normalized = error / norm if norm else error
                if not all(map(math.isfinite, actual)) or not math.isfinite(normalized) or normalized > 1e-9:
                    raise AssertionError(f"{description}: FP64 normalized error {normalized}")
                max_normalized_error = max(max_normalized_error, normalized)

        rows.append({
            "shape": shape,
            "field": field,
            "rank": entry["metrics"]["rank"],
            "basis_pairs": m * n * n * p,
            "random_exact_pairs": exact_trials,
            "fp64_pairs": 0 if modulo else fp64_trials,
            "fp64_max_normalized_error": max_normalized_error,
        })
    return rows


class ExactGateTests(unittest.TestCase):
    def test_exact_controls_distinguish_residual_and_coefficient_cap(self):
        valid, binary, changed, almost, floating, giant, _, _ = bench.control_cases()
        verifier = exact_verifier.verify_exact
        for candidate in (valid, binary):
            result = verifier(candidate)
            self.assertTrue(result["pass"], result)
            self.assertEqual(result["tensor_error"]["mismatch_count"], 0)
        changed_result = verifier(changed)
        self.assertFalse(changed_result["pass"])
        self.assertGreater(changed_result["tensor_error"]["mismatch_count"], 0)
        almost_result = verifier(almost)
        self.assertFalse(almost_result["pass"])
        self.assertEqual(almost_result["tensor_error"]["max_abs_error"], "1/100000")
        self.assertFalse(verifier(floating)["pass"])
        giant_result = verifier(giant)
        self.assertEqual(giant_result["tensor_error"]["mismatch_count"], 0)
        self.assertEqual(giant_result["max_coefficient"], 1001)
        self.assertFalse(giant_result["pass"])
        self.assertTrue(verifier(giant, coefficient_cap=1001)["pass"])

    def test_naive_origin_requires_all_distinct_unit_triples(self):
        _, canonical, _, _, _, _, forged, reduced = bench.control_cases()
        verify_origin = exact_verifier.verify_naive_start
        self.assertTrue(verify_origin(canonical)["pass"])
        self.assertFalse(verify_origin(forged)["pass"])
        for candidate, rank in zip(reduced, (23, 49), strict=True):
            self.assertEqual(len(candidate["U"]), rank)
            self.assertFalse(verify_origin(candidate)["pass"])

    def test_exact_executor_agrees_for_binary_and_fractional_inputs(self):
        shape = (2, 3, 3)
        left = [[1, 4, -11], [0, -7, 13]]
        right = [[2, -3, 5], [1, 7, 9], [3, -17, 23]]
        for field in ("F2", "Z", "Q"):
            with self.subTest(field=field):
                candidate = tensor_ops.naive_decomposition(shape, field)
                a = left if field == "F2" else [[Fraction(x, 7) for x in row] for row in left]
                b = right if field == "F2" else [[Fraction(x, 9) for x in row] for row in right]
                raw = sum(exact_verifier.execute_exact(candidate, a, b), [])
                self.assertEqual(raw, direct_matmul(a, b, shape, modulo=2 if field == "F2" else None))

    def test_audit_respects_field_and_runs_actual_fp64(self):
        for field in ("F2", "Q", "Z"):
            with self.subTest(field=field):
                candidate = tensor_ops.naive_decomposition((2, 2, 2), field)
                result = exact_verifier.audit_execution(candidate, 9, trial_count=36)
                self.assertTrue(result["pass"], result)
                if field == "F2":
                    self.assertIsNone(result["fp64"])
                else:
                    self.assertEqual(result["fp64"]["trial_count"], 36)
                    self.assertEqual(set(result["fp64"]["scenarios"]), {"random", "scaled", "ill_conditioned"})

    def test_f2_cross_field_diagnostic_has_separate_gate_and_precision(self):
        report = flip_graph.search(bench.SMALL, "F2", bench.UNIFORM, 0, budget_steps=1800, time_limit_s=0.7)
        self.assertEqual(report["best_rank"], 7)
        result = exact_verifier.audit_execution(
            report["candidate"], 9, trial_count=1000, include_cross_field_fp64=True,
        )
        self.assertTrue(result["pass"])
        self.assertIsNone(result["fp64"])
        cross = result["cross_field_fp64"]
        self.assertEqual((cross["source_field"], cross["evaluation_field"], cross["precision"]), ("F2", "R", "FP64"))
        self.assertEqual(cross["trial_count"], 1000)
        self.assertGreater(cross["max_normalized_error"], 0)
        self.assertTrue(cross["diagnostic_only"])
        self.assertFalse(cross["real_identity_certified"])
        self.assertFalse(cross["affects_pass"])

    def test_lifting_rejects_wrong_field_and_broken_identity(self):
        kwargs = {"seed": 0, "budget_steps": 24, "time_limit_s": 0.4}
        binary = tensor_ops.naive_decomposition((2, 2, 2), "F2")
        integer = tensor_ops.naive_decomposition((2, 2, 2), "Z")
        result = lifting.lift_mod2(binary, **kwargs)
        self.assertIsNotNone(result["algorithm"], result)
        self.assertEqual(result["algorithm"]["field"], "Z")
        self.assertTrue(exact_verifier.verify_exact(result["algorithm"])["pass"])
        invalid = deepcopy(binary)
        invalid["W"][0][0] = 0
        for candidate in (invalid, integer):
            with self.subTest(field=candidate["field"]):
                try:
                    failed = lifting.lift_mod2(candidate, **kwargs)
                except ValueError:
                    continue
                self.assertIsNone(failed["algorithm"], failed)


class BudgetTests(unittest.TestCase):
    def test_optimizer_steps_and_projection_attempts_have_separate_caps(self):
        nominal = {"budget_steps": 18, "time_limit_s": 0.7}
        row = bench.seed_run(bench.SMALL, "continuous_sgd_r7", "Q", 0, nominal, {})
        effective = row["effective_budget"]
        self.assertEqual(effective["optimizer_steps"], effective["optimizer_step_cap"])
        self.assertGreater(effective["rounding_attempts"], 0)
        self.assertTrue(bench.neural_budget_ok(row))
        broken = deepcopy(row)
        broken["report"]["rounding_attempts"] = nominal["budget_steps"] + 1
        self.assertFalse(bench.neural_budget_ok(broken))

    def test_paired_budget_counts_policy_auxiliary_work(self):
        shape = bench.MEDIUM
        nominal = {"budget_steps": 140, "time_limit_s": 0.7}
        factors = {}
        rows = []
        for method in (bench.UNIFORM, bench.GUIDED):
            report = flip_graph.search(shape, "F2", method, 0, **nominal)
            operations = report["budget"]["operations"]
            self.assertEqual(operations["candidate_probe"], sum(d["actions_drawn"] for d in report["decisions"]))
            self.assertEqual(operations["policy_score"], sum(d["score_steps"] for d in report["decisions"]))
            self.assertEqual(operations["policy_fit"], len(report["neural_training"]))
            self.assertAlmostEqual(
                report["budget"]["policy_fit_elapsed_s"], sum(d["wall_s"] for d in report["neural_training"]),
            )
            rows.append(bench.collect_run(shape, "F2", method, 0, nominal, report["wall_s"], report, factors))
        uniform, guided = rows
        for row in (uniform, guided):
            self.assertTrue(bench.search_budget_ok(row), row)
        comparison = bench.pair_comparison(uniform, guided)
        self.assertTrue(comparison["same_caps"])
        self.assertEqual(comparison["wall_checkpoints"][-1]["elapsed_s"], nominal["time_limit_s"])
        self.assertTrue(comparison["policy_cost_included"])
        self.assertGreater(comparison["policy_fit_steps"], 0, comparison)
        self.assertGreater(comparison["policy_fit_elapsed_s"], 0, comparison)
        self.assertGreater(comparison["policy_score_steps"], 0, comparison)
        self.assertGreater(comparison["policy_score_elapsed_s"], 0, comparison)
        broken = deepcopy(guided)
        ledger = bench.budget_ledger(broken)
        ledger["steps_used"] -= 1
        self.assertFalse(bench.search_budget_ok(broken))

    def test_policy_ledger_rejects_erased_scores_and_training(self):
        nominal = {"budget_steps": 180, "time_limit_s": 0.7}
        factors = {}
        uniform, guided = (
            bench.seed_run(bench.MEDIUM, method, "F2", 0, nominal, factors)
            for method in (bench.UNIFORM, bench.GUIDED)
        )
        self.assertTrue(bench.search_budget_ok(guided))
        erased = deepcopy(guided)
        report = erased["report"]
        ledger = report["budget"]
        self.assertGreater(ledger["operations"]["policy_fit"], 0)
        self.assertGreater(ledger["operations"]["policy_score"], 0)
        ledger["operations"].update(policy_fit=0, policy_score=0)
        ledger["policy_fit_elapsed_s"] = 0
        ledger["steps_used"] = report["steps"] = ledger["operations"]["candidate_probe"]
        report["operation_counts"].update(training_updates=0, scored_actions=0)
        self.assertFalse(bench.search_budget_ok(erased))
        with self.assertRaises(ValueError):
            bench.pair_comparison(uniform, erased)

        for phase in ("score", "train"):
            with self.subTest(phase=phase):
                erased_phase = deepcopy(guided)
                erased_phase["report"]["operation_time_s"][phase] = 0.0
                self.assertFalse(bench.search_budget_ok(erased_phase))

    def test_rejects_mismatched_pair_identity_and_roles(self):
        nominal = {"budget_steps": 64, "time_limit_s": 0.7}
        factors = {}
        uniform = bench.seed_run(bench.MEDIUM, bench.UNIFORM, "F2", 0, nominal, factors)
        guided = bench.seed_run(bench.MEDIUM, bench.GUIDED, "F2", 0, nominal, factors)
        self.assertTrue(bench.pair_comparison(uniform, guided)["same_identity"])
        for shape, field, seed in [(bench.SMALL, "F2", 0), (bench.MEDIUM, "Z", 0), (bench.MEDIUM, "F2", 1)]:
            with self.subTest(shape=shape, field=field, seed=seed):
                mismatch = bench.seed_run(shape, bench.GUIDED, field, seed, nominal, factors)
                self.assertTrue(bench.search_budget_ok(mismatch))
                with self.assertRaises(ValueError):
                    bench.pair_comparison(uniform, mismatch)
        for first, second in ((guided, uniform), (uniform, uniform)):
            with self.assertRaises(ValueError):
                bench.pair_comparison(first, second)

    def test_trace_charges_full_batch_and_rejects_late_or_early_hits(self):
        nominal = {"budget_steps": 1800, "time_limit_s": 0.7}
        report = flip_graph.search(bench.SMALL, "F2", bench.UNIFORM, 0, **nominal)
        row = bench.collect_run(bench.SMALL, "F2", bench.UNIFORM, 0, nominal, report["wall_s"], report, {})
        trace = row["report"]["rank_trace"]
        hit = trace[1]
        self.assertEqual(hit["rank"], 7)
        self.assertGreater(hit["step"], hit["probe_step"])
        self.assertEqual(bench.rank_at(trace, "step", hit["step"] - 1), 8)
        self.assertEqual(bench.rank_at(trace, "step", hit["step"]), 7)

        stale = deepcopy(row)
        late = nominal["time_limit_s"] + 0.01
        hit_record = stale["report"]["rank_trace"][1]
        hit_record.update(time_s=late, elapsed_s=late)
        stale["report"]["decision_evidence"]["verified_hits"][0].update(hit_record)
        stale["elapsed_s"] = stale["report"]["wall_s"] = late + 0.01
        stale["report"]["time_budget_overrun_s"] = stale["report"]["wall_s"] - nominal["time_limit_s"]
        self.assertFalse(bench.search_budget_ok(stale))

        premature = deepcopy(row)
        premature["report"]["rank_trace"][1]["step"] = hit["probe_step"]
        self.assertFalse(bench.search_budget_ok(premature))

        malformed = deepcopy(report)
        malformed["rank_trace"][1].update(time_s=late, elapsed_s=late)
        with self.assertRaises(ValueError):
            bench.collect_run(bench.SMALL, "F2", bench.UNIFORM, 0, nominal, late + 0.01, malformed, {})

        malformed = deepcopy(report)
        malformed["rank_trace"][1]["step"] = hit["probe_step"]
        with self.assertRaises(ValueError):
            bench.collect_run(bench.SMALL, "F2", bench.UNIFORM, 0, nominal, report["wall_s"], malformed, {})

    def test_integer_precheck_rejections_are_charged_and_cannot_be_erased(self):
        nominal = {"budget_steps": 1800, "time_limit_s": 0.7}
        report = flip_graph.search(bench.SMALL, "Z", bench.UNIFORM, 0, **nominal)
        row = bench.collect_run(bench.SMALL, "Z", bench.UNIFORM, 0, nominal, report["wall_s"], report, {})
        evidence = row["report"]["decision_evidence"]
        self.assertGreater(evidence["precheck_rejections"], 0)
        self.assertEqual(evidence["operations"]["candidate_probe"], evidence["constructed"] + evidence["precheck_rejections"])
        self.assertTrue(bench.search_budget_ok(row))
        erased = deepcopy(row)
        ledger = bench.budget_ledger(erased)
        ledger["steps_used"] = ledger["operations"]["candidate_probe"] = evidence["constructed"]
        erased["report"]["steps"] = evidence["constructed"]
        self.assertFalse(bench.search_budget_ok(erased))

    def test_atomic_overrun_is_allowed_without_accepting_late_candidate(self):
        nominal = {"budget_steps": 1800, "time_limit_s": 0.20}
        original = exact_verifier.verify_exact

        def delayed_verify(candidate, **kwargs):
            if len(candidate["U"]) < 8:
                sleep(0.22)
            return original(candidate, **kwargs)

        with patch.object(flip_graph, "verify_exact", side_effect=delayed_verify):
            report = flip_graph.search(bench.SMALL, "F2", bench.UNIFORM, 0, **nominal)
        self.assertGreater(report["wall_s"], nominal["time_limit_s"])
        self.assertGreater(report["operation_counts"]["over_deadline_candidates"], 0)
        row = bench.collect_run(bench.SMALL, "F2", bench.UNIFORM, 0, nominal, report["wall_s"], report, {})
        self.assertTrue(bench.search_budget_ok(row))
        self.assertEqual(row["exact_rank"], 8)
        self.assertEqual(len(row["report"]["rank_trace"]), 1)

    def test_search_handles_one_step_without_unbudgeted_policy_work(self):
        for method in (bench.UNIFORM, bench.GUIDED):
            with self.subTest(method=method):
                report = flip_graph.search(
                    (3, 3, 3), "F2", method, 1, budget_steps=1, time_limit_s=0.2,
                )
                self.assertIn("candidate", report)
                self.assertTrue(exact_verifier.verify_exact(report["candidate"])["pass"])


class CliTests(unittest.TestCase):
    def test_cli_smoke_schema_and_independent_factor_execution(self):
        with tempfile.TemporaryDirectory(prefix="thor-fast-matmul-") as temporary:
            out = Path(temporary) / "results.json"
            run = subprocess.run(
                [sys.executable, "-B", str(CLI), "--seeds", "0", "--a1-seeds", "0",
                 "--budget-steps", "18", "--time-limit-s", "0.20", "--out", str(out)],
                cwd=ROOT, capture_output=True, text=True, timeout=50, check=False,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            results = strict_json(out)
            self.assertTrue({
                "meta", "gates", "exp_a_2x2", "exp_a_3x3", "exp_b_frontier", "conclusions",
                "unverified_items",
            }.issubset(results))
            self.assertTrue(results["gates"]["all_passed"], results["gates"])
            self.assertEqual(results["meta"]["a1_seeds"], [0])
            self.assertEqual(results["meta"]["seeds"], [0])
            stages = [results["exp_a_2x2"], results["exp_a_3x3"], *results["exp_b_frontier"].values()]
            self.assertEqual([tuple(stage["shape"]) for stage in stages], list(bench.SHAPES))
            self.assertEqual([len(stage["runs"]) for stage in stages], [5, 4, 2, 2, 2])
            self.assertEqual([len(stage["lifts"]) for stage in stages], [0, 2, 2, 2, 2])
            for factor in results["exact_factor_index"].values():
                if factor["shape"] == [2, 2, 2] and factor["field"] == "F2":
                    self.assertEqual(factor["audit"]["cross_field_fp64"]["trial_count"], 1000)
                    self.assertEqual(factor["audit_scope"]["cross_field_fp64_scope"], "跨域不保证实数恒等式")
            for stage in stages:
                self.assertEqual({row["field"] for row in stage["best_exports"]}, {"F2", "Z", "Q"})
                for best in stage["best_exports"]:
                    self.assertIn(best["factor_id"], results["exact_factor_index"])
                    self.assertEqual(best["improvement_over_naive"], best["rank"] < stage["naive_rank"])
                for lift in stage["lifts"]:
                    source = results["exact_factor_index"][lift["source_factor_id"]]["candidate"]
                    if lift["factor_id"] is not None:
                        candidate = results["exact_factor_index"][lift["factor_id"]]["candidate"]
                        for key in ("U", "V", "W"):
                            self.assertEqual(source[key], [[int(x) % 2 for x in row] for row in candidate[key]])
            verified = audit_export_independently(out.with_name("discovered_algorithms.json"))
            self.assertEqual(len(verified), 15)
            self.assertTrue(all(row["fp64_pairs"] > 0 for row in verified if row["field"] != "F2"))

    def test_cli_rejects_nonpositive_budget(self):
        run = subprocess.run(
            [sys.executable, "-B", str(CLI), "--budget-steps", "0"],
            cwd=ROOT, capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(run.returncode, 2, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()

