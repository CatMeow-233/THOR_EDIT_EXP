"""用真实合成实现、门禁和 CLI 验证封存评测协议。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import numpy as np

from examples import synthesis_v2_benchmark as cli
from research_rl.algo_suite import editing, synthesis_v2 as v2
from research_rl.algo_suite.benchmark_gates import canonical_json, sha256

KEY = "synthesis-v2-unit-evaluation-key"


class ThresholdTests(unittest.TestCase):
    def test_fixed_boundaries_are_inclusive(self):
        drop = math.nextafter(0.15, -math.inf)
        kl = math.nextafter(0.075, -math.inf)
        self.assertTrue(v2.check_thresholds(drop, kl)["pass"])
        for values, crossed in (((0.15, kl), "old_drop_crossed"), ((drop, 0.075), "kl_crossed"),
                                ((0.20, 0.09), "old_drop_crossed")):
            with self.subTest(values=values):
                gate = v2.check_thresholds(*values)
                self.assertFalse(gate["pass"], gate)
                self.assertTrue(gate["collapsed"], gate)
                self.assertTrue(gate[crossed], gate)

    def test_independent_contract_rejects_modified_thresholds(self):
        self.assertTrue(cli._threshold_contract(v2.check_thresholds)["pass"])
        for field in ("_COLLAPSE_ACC_DROP", "_COLLAPSE_KL"):
            with self.subTest(field=field), patch.object(editing, field, 0.95):
                gate = cli._threshold_contract(v2.check_thresholds)
                self.assertFalse(gate["pass"], gate)


class RealSynthesisGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = v2.plan_seed(0)
        cls.score = v2.score_seed(0, KEY, cls.state)

    def test_real_materialized_repairs_and_fixed_rank_budget(self):
        for method in (v2.REPAIR, v2.COMBINED):
            for prefix, candidate in enumerate(self.state["methods"][method], 1):
                with self.subTest(method=method, prefix=prefix):
                    matrix = v2._repair_matrix(candidate["repair"])
                    gate = v2.check_repair_rank(matrix, v2.REPAIR_RANK)
                    measured = int(np.linalg.matrix_rank(matrix))
                    self.assertTrue(gate["pass"], gate)
                    self.assertEqual(gate["actual_rank"], measured)
                    self.assertEqual(self.score["methods"][method][prefix - 1]["repair_rank"], measured)
                    left, _, right = np.linalg.svd(matrix, full_matrices=False)
                    exceeded = matrix.copy()
                    for index in range(measured, v2.REPAIR_RANK + 1):
                        exceeded += np.outer(left[:, index], right[index])
                    over_budget = v2.check_repair_rank(exceeded, v2.REPAIR_RANK)
                    self.assertFalse(over_budget["pass"], over_budget)
                    self.assertEqual(over_budget["actual_rank"], v2.REPAIR_RANK + 1)

    def test_actual_shared_weight_write_budget_detects_extra_write(self):
        base = editing._world(0).base
        for method in ("v1_naive_sum", "v1_protected_subspace_r4", "v1_block_routed_synthesis",
                       v2.REPAIR, v2.COMBINED):
            for prefix, candidate in enumerate(self.state["methods"][method], 1):
                with self.subTest(method=method, prefix=prefix):
                    shared = np.asarray(candidate.get("weights", base))
                    allowed = 0.0 if method == v2.COMBINED else 1.55
                    actual = v2.check_write_budget(base, shared, allowed)
                    self.assertTrue(actual["pass"], actual)
                    self.assertAlmostEqual(actual["shared_base_write_norm"], allowed)
                    exceeded = shared.copy()
                    exceeded[0, 0] = base[0, 0] + allowed + 0.1
                    over_budget = v2.check_write_budget(base, exceeded, allowed)
                    self.assertFalse(over_budget["pass"], over_budget)
                    self.assertGreater(over_budget["shared_base_write_norm"], allowed)

    def test_both_nonoracle_routers_ignore_sample_task_metadata(self):
        world = editing._world(0)
        evaluation = v2._evaluation_data(0, KEY, world)
        targets = evaluation.tasks
        scored_gate = self.score["gates"]["router_metadata_isolation"]
        self.assertTrue(scored_gate["pass"], scored_gate)
        for method in (v2.ISOLATED, v2.COMBINED):
            candidate = self.state["methods"][method][-1]
            self.assertIn("router_acc", self.score["methods"][method][-1])
            with patch.object(v2, "predict_router", wraps=v2.predict_router) as prediction_entry:
                routes, _ = v2._route_metrics(evaluation, candidate, oracle=False)
            prediction_entry.assert_called_once()
            self.assertIs(prediction_entry.call_args.args[0], evaluation.features)
            self.assertIs(prediction_entry.call_args.args[1], candidate["router"])
            self.assertEqual(prediction_entry.call_args.kwargs, {})
            audit = next(check for check in scored_gate["checks"]
                         if check["method"] == method and check["prefix"] == len(targets))
            self.assertEqual(audit["metadata_removed_match_count"], len(routes))
            self.assertEqual(audit["metadata_modified_and_reordered_match_count"], len(routes))
            self.assertTrue(audit["prediction_model_rejects_injected_fields"], audit)
            for task, target in enumerate(targets):
                with self.subTest(method=method, task=task):
                    original = {"features": target.x, "task_id": task}
                    altered = {**original, "task_id": (task + 1) % len(targets)}
                    stripped = {"features": target.x}
                    predictions = [v2.predict_router(sample["features"], candidate["router"])
                                   for sample in (original, altered, stripped)]
                    np.testing.assert_array_equal(predictions[0], predictions[1])
                    np.testing.assert_array_equal(predictions[0], predictions[2])
                    self.assertTrue(v2.check_router_metadata({})["pass"])
                    gate = v2.check_router_metadata({"task_id": altered["task_id"]})
                    self.assertFalse(gate["pass"], gate)
                    self.assertEqual(gate["rejected_keys"], ["task_id"])
                    with self.assertRaises(TypeError):
                        v2.predict_router(target.x, candidate["router"], task_id=task)
                    with self.assertRaisesRegex(ValueError, "unexpected router model fields"):
                        v2.predict_router(target.x, {**candidate["router"], "task_id": task})

    def test_real_repair_support_isolated_from_each_evaluation_role(self):
        support = self.state["records"]
        repair = [row for row in support if "repair" in row["role"]]
        other_support = [row for row in support if "repair" not in row["role"]]
        evaluation = self.score["records"]
        self.assertGreater(len(repair), 0)
        self.assertGreater(len(evaluation), 0)
        baseline = v2.check_repair_support_isolation(repair, evaluation, other_support)
        self.assertTrue(baseline["pass"], baseline)
        candidate_bundle = {"runs": [{"seed": 0, "state": self.state}]}
        score_bundle = {"runs": [{"seed": 0, "score": self.score}]}
        baseline = cli._record_isolation(candidate_bundle, score_bundle)
        self.assertTrue(baseline["pass"], baseline)
        for role in sorted({row["role"] for row in evaluation}):
            index = next(i for i, row in enumerate(evaluation) if row["role"] == role)
            for field, evidence, global_evidence in (
                ("id", "evaluation_id_overlap", "duplicate_id_count"),
                ("content_sha256", "evaluation_content_overlap", "support_evaluation_content_overlap"),
            ):
                with self.subTest(role=role, leaked_field=field):
                    contaminated = evaluation.copy()
                    contaminated[index] = {**evaluation[index], field: repair[0][field]}
                    method_gate = v2.check_repair_support_isolation(repair, contaminated, other_support)
                    self.assertFalse(method_gate["pass"], method_gate)
                    self.assertEqual(method_gate[evidence], 1, method_gate)
                    leaked_scores = {"runs": [{"seed": 0, "score": {"records": contaminated}}]}
                    process_gate = cli._record_isolation(candidate_bundle, leaked_scores)
                    self.assertFalse(process_gate["pass"], process_gate)
                    self.assertEqual(process_gate[global_evidence], 1, process_gate)

    def test_content_copied_between_actual_task_groups_is_rejected(self):
        evaluation = self.score["records"].copy()
        old_index, new_index = (next(i for i, row in enumerate(evaluation)
                                     if f":eval_new_target:{task}:" in row["id"]) for task in (0, 1))
        evaluation[new_index] = {**evaluation[new_index], "content_sha256": evaluation[old_index]["content_sha256"]}
        gate = cli._record_isolation({"runs": [{"seed": 0, "state": self.state}]},
                                     {"runs": [{"seed": 0, "score": {"records": evaluation}}]})
        self.assertFalse(gate["pass"], gate)
        self.assertEqual(gate["group_content_overlap"], 1)
        self.assertEqual(gate["duplicate_id_count"], 0)


class RealCLITests(unittest.TestCase):
    def _run(self, output: Path, *args: str, env=None):
        return subprocess.run([sys.executable, "-B", str(cli.SCRIPT), "--out", str(output), *args],
                              cwd=output.parent, env=env, capture_output=True, text=True, timeout=60, check=False)

    def assertReport(self, report: dict, expected_pass: bool) -> None:
        self.assertEqual(set(report), {"meta", "gates", "diagnosis", "methods_summary", "conclusions", "unverified_items"})
        self.assertEqual(report["meta"]["seeds"], [0])
        self.assertEqual(report["meta"]["collapse_thresholds"], {"old_capability_drop_gte": 0.15, "logit_kl_gte": 0.075})
        self.assertEqual(report["gates"]["all_pass"], expected_pass)
        self.assertEqual(report["gates"]["all_pass"], all(gate["pass"] for gate in report["gates"]["checks"].values()))
        flow = report["gates"]["checks"]["scoring_data_flow"]
        self.assertTrue(flow["pass"], flow)
        self.assertEqual(len({flow["parent_pid"], flow["training_pid"], flow["verifier_pid"]}), 3)
        milestones = [flow[field] for field in ("training_exited_ns", "frozen_ns", "verification_started_ns", "verification_exited_ns")]
        self.assertEqual(milestones, sorted(milestones))
        for field in ("snapshot_sha256", "plan_sha256", "scores_sha256"):
            self.assertRegex(flow[field], r"^[0-9a-f]{64}$")
        self.assertEqual(report["meta"]["evaluation_key_sha256"], sha256(report["meta"]["evaluation_replay_key"].encode()))
        self.assertEqual(set(report["methods_summary"]), set(v2.METHODS))

    def test_replay_cli_runs_real_methods_and_writes_strict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            output = workspace / "nested" / "result.json"
            output.parent.mkdir()
            (workspace / "sitecustomize.py").write_text(dedent(f"""
                import os
                import sys

                if sys.argv[1:2] == ["__plan"] and (
                    len(sys.argv) != 2 or any({KEY!r} in value for value in os.environ.values())
                    or "EVALUATION_KEY" in os.environ
                ):
                    raise SystemExit("training received evaluator key")
            """), encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(workspace), "EVALUATION_KEY": KEY, "SANITY_KEY_COPY": KEY}
            completed = self._run(output, "--seeds", "0", "--evaluation-replay-key", KEY, env=env)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            content = output.read_bytes()
            report = json.loads(content, parse_constant=self.fail)
            self.assertReport(report, True)
            self.assertEqual(report["meta"]["evaluation_mode"], "replay")
            self.assertEqual(report["meta"]["evaluation_replay_key"], KEY)
            self.assertEqual(list(output.parent.iterdir()), [output])
            for method, result in report["methods_summary"].items():
                with self.subTest(method=method):
                    self.assertEqual(result["final"], result["prefixes"][-1])
                    self.assertEqual([row["prefix"] for row in result["prefixes"]], [1, 2, 3, 4])
                    self.assertEqual(len(result["by_seed"]["0"]), 4)
                    for entry in result["prefixes"]:
                        self.assertEqual(entry["seed_count"], 1)
                        for field in cli.REQUIRED_METRICS:
                            self.assertEqual(entry["metrics"][field]["n"], 1)
                            self.assertEqual(entry["metrics"][field]["std"], 0)
            invalid = self._run(output, "--seeds", "0,0")
            self.assertEqual(invalid.returncode, 2, invalid.stdout + invalid.stderr)
            self.assertEqual(output.read_bytes(), content)

    def test_real_cli_fails_nonzero_and_reports_changed_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            output = workspace / "failure.json"
            (workspace / "sitecustomize.py").write_text(dedent(f"""
                import sys

                if sys.argv[1:2] == ["__verify"]:
                    sys.path.insert(0, {str(cli.ROOT)!r})
                    from research_rl.algo_suite import editing
                    editing._COLLAPSE_ACC_DROP = 0.95
            """), encoding="utf-8")
            completed = self._run(output, "--seeds", "0", env={**os.environ, "PYTHONPATH": str(workspace)})
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            report = json.loads(output.read_bytes(), parse_constant=self.fail)
            self.assertReport(report, False)
            self.assertEqual(report["meta"]["evaluation_mode"], "fresh")
            self.assertRegex(report["meta"]["evaluation_replay_key"], r"^[0-9a-f]{64}$")
            gate = report["gates"]["checks"]["threshold_contract"]
            self.assertFalse(gate["pass"], gate)
            self.assertIn("threshold_contract", completed.stderr)

    def test_verifier_rejects_altered_snapshot_and_seed_plan(self):
        payload = canonical_json({"seeds": [0], "runs": [{"seed": 0, "state": {}}]})
        plan_sha = sha256(canonical_json([0]))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            cli._verify(payload + b" ", sha256(payload), plan_sha, KEY)
        with self.assertRaisesRegex(ValueError, "种子与计划"):
            cli._verify(payload, sha256(payload), sha256(canonical_json([1])), KEY)


if __name__ == "__main__":
    unittest.main()
