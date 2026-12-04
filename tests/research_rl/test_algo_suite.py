"""Unittest coverage for sealed algorithm-suite reports and real gate functions."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent

from research_rl.algo_suite.benchmark_gates import canonical_json, check_record_isolation, sha256

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "examples/core_algo_suite_benchmark.py"
CUDA_SCRIPT = ROOT / "scripts/gpu/matmul_speed_benchmark.py"


def _record(module, seed, role, content, index=0):
    return {"id": f"seed:{seed}:{module}:{role}:{index}", "role": role, "content_sha256": sha256(content.encode())}


def _run(script, output, *args, env=None):
    return subprocess.run([sys.executable, "-B", str(script), *args, "--out", str(output)],
                          cwd=output.parent, env=env, capture_output=True, text=True, check=False, timeout=120)


def _assert_protocol(test, report, seeds):
    test.assertEqual(set(report), {"meta", "gates", "exp_weight_search", "exp_safe_synthesis", "exp_block_rl",
                                   "exp_matmul_speed", "conclusions", "unverified_items"})
    test.assertEqual(report["meta"]["seeds"], seeds)
    test.assertTrue(report["meta"]["quick"])
    test.assertEqual(report["meta"]["evaluation_key_sha256"], sha256(report["meta"]["evaluation_replay_key"].encode()))
    test.assertTrue(report["conclusions"])
    test.assertIn("NOT_TESTED", [item["status"] for item in report["unverified_items"]])
    checks = report["gates"]["checks"]
    test.assertEqual(report["gates"]["all_pass"], all(gate["pass"] for gate in checks.values()))
    flow = checks["scoring_data_flow"]
    test.assertTrue(flow["pass"], flow)
    test.assertEqual(len({flow["training_pid"], flow["verifier_pid"], flow["parent_pid"]}), 3)
    test.assertLessEqual(flow["training_exited_ns"], flow["frozen_ns"])
    test.assertLessEqual(flow["frozen_ns"], flow["verification_started_ns"])
    test.assertLessEqual(flow["verification_exited_ns"], report["meta"]["matrix_stage_started_ns"])
    for key in ("plan_sha256", "snapshot_sha256", "scores_sha256", "evaluation_records_sha256"):
        test.assertRegex(flow[key], r"^[0-9a-f]{64}$")
    for exp in ("exp_weight_search", "exp_safe_synthesis", "exp_block_rl", "exp_matmul_speed"):
        test.assertEqual([run["seed"] for run in report[exp]["seed_runs"]], seeds)
        test.assertTrue(report[exp]["methods"], exp)
        for run in report[exp]["seed_runs"]:
            test.assertIsInstance(run["methods"], dict)
            test.assertIsInstance(run["protocol"], dict)


class RecordIsolationTests(unittest.TestCase):
    def setUp(self):
        self.support = [_record("block_rl", 0, "train", "training"),
                        _record("block_rl", 0, "old_probe", "training legacy")]
        self.evaluation = [_record("block_rl", 1, role, role) for role in (
            "train_templates", "unseen_ood_eval", "no_scaffold_eval", "counterfactual_eval", "old_capability_eval",
        )]

    def _gate(self):
        return check_record_isolation([
            ("support", "block_rl", 0, self.support), ("evaluation", "block_rl", 1, self.evaluation),
        ])

    def test_disjoint_roles_and_stable_manifests(self):
        first = self._gate()
        self.assertTrue(first["pass"], first)
        self.assertEqual(first["support"]["count"], 2)
        self.assertEqual(first["evaluation"]["count"], 5)
        self.assertEqual(len(first["roles"]), 7)
        self.evaluation.reverse()
        self.assertEqual(first, self._gate())

    def test_training_and_old_probe_leaks_are_detected_across_seeds(self):
        for index, support in ((1, self.support[0]), (3, self.support[0]), (4, self.support[1])):
            with self.subTest(role=self.evaluation[index]["role"]):
                old = self.evaluation[index]
                self.evaluation[index] = {**old, "content_sha256": support["content_sha256"].upper()}
                gate = self._gate()
                self.assertFalse(gate["pass"])
                self.assertEqual(gate["duplicate_id_count"], 0)
                self.assertEqual(gate["support_evaluation_content_overlap"], 1)
                self.evaluation[index] = old

    def test_independent_evaluation_roles_cannot_share_content(self):
        self.evaluation[3]["content_sha256"] = self.evaluation[2]["content_sha256"]
        gate = self._gate()
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["evaluation_role_content_overlap"], 1)
        self.assertEqual(gate["support_evaluation_content_overlap"], 0)

    def test_injection_in_actual_block_rl_ledgers_across_seeds(self):
        from research_rl.algo_suite import block_rl

        cfg = block_rl._config(quick=True)
        records = {}
        for seed in (0, 1):
            support = block_rl._support(seed, cfg)
            data = block_rl._evaluation(seed, "block-rl-role-test-key", cfg, support)
            records["support", seed] = block_rl._records(support)
            records["evaluation", seed] = block_rl._records(data)

        def audit():
            return check_record_isolation([
                (phase, "block_rl", seed, rows) for (phase, seed), rows in records.items()
            ])

        self.assertTrue(audit()["pass"])
        for source_phase, source_role, target_role, field in (
            ("support", "train", "unseen_ood_eval", "support_evaluation_content_overlap"),
            ("support", "train", "counterfactual_eval", "support_evaluation_content_overlap"),
            ("support", "old_probe", "old_capability_eval", "support_evaluation_content_overlap"),
            ("evaluation", "no_scaffold_eval", "counterfactual_eval", "evaluation_role_content_overlap"),
        ):
            with self.subTest(source=source_role, target=target_role):
                source = next(row for row in records[source_phase, 0] if row["role"] == source_role)
                target = next(row for row in records["evaluation", 1] if row["role"] == target_role)
                original = target["content_sha256"]
                target["content_sha256"] = source["content_sha256"]
                gate = audit()
                self.assertFalse(gate["pass"])
                self.assertEqual(gate[field], 1)
                self.assertEqual(gate["duplicate_id_count"], 0)
                target["content_sha256"] = original

    def test_reused_id_rejected_even_with_distinct_content(self):
        self.support.append({**self.support[0], "content_sha256": sha256(b"different input")})
        gate = self._gate()
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["duplicate_id_count"], 1)

    def test_wrong_phase_seed_and_invalid_digest_are_rejected(self):
        self.support.extend([_record("block_rl", 0, "unseen_ood_eval", "wrong phase"),
                             _record("block_rl", 9, "train", "wrong seed")])
        self.evaluation[0]["content_sha256"] = "bad digest"
        gate = self._gate()
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["invalid_record_count"], 3)


class RealGateTests(unittest.TestCase):
    def test_editing_write_budget_and_frozen_bytes(self):
        from research_rl.algo_suite.editing import check_edit_budget, check_frozen_blocks

        base = [[0.0, 0.0], [0.0, 0.0]]
        edit = [[0.6, 0.8], [0.0, 0.0]]
        self.assertTrue(check_edit_budget(base, edit, [0], k=1, target_norm=1.0)["pass"])
        self.assertFalse(check_edit_budget(base, edit, [0], k=2, target_norm=1.0)["pass"])
        self.assertFalse(check_edit_budget(base, edit, [0], k=1, target_norm=0.5)["pass"])
        self.assertTrue(check_frozen_blocks(base, edit, [0])["pass"])
        edit[1][1] = -0.0
        gate = check_frozen_blocks(base, edit, [0])
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["frozen_block_max_abs_diff"], 0.0)

    def test_editing_protected_residual(self):
        from research_rl.algo_suite.editing import check_protected_residual, project_protected_update

        base = [[0.0, 0.0]]
        basis = [[1.0], [0.0]]
        projected = project_protected_update([[1.0, 1.0]], [0], basis, target_norm=1.0)
        self.assertTrue(check_protected_residual(base, projected, basis)["pass"])
        result = check_protected_residual(base, [[0.1, 1.0]], basis)
        self.assertFalse(result["pass"])
        self.assertGreater(result["protected_residual_norm"], result["tolerance"])

    def test_block_rl_frozen_bytes(self):
        from research_rl.algo_suite.block_rl import BLOCK_SHAPES, frozen_block_gate

        base = [[[0.0] * width for _ in range(rows)] for rows, width in BLOCK_SHAPES]
        edit = [[row.copy() for row in block] for block in base]
        edit[0][0][0] = 1.0
        self.assertTrue(frozen_block_gate(base, edit, [0])["pass"])
        edit[1][0][0] = -0.0
        gate = frozen_block_gate(base, edit, [0])
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["changed_frozen_blocks"], [1])
        self.assertEqual(gate["frozen_block_max_abs_diff"], 0.0)

    def test_block_rl_rejects_agreed_false_budget(self):
        from research_rl.algo_suite.block_rl import METHODS, block_rl_budget_gate, plan_block_rl

        candidates = plan_block_rl(0, quick=True)["candidates"]
        self.assertTrue(block_rl_budget_gate(candidates, quick=True)["pass"])
        for row in candidates.values():
            row["budget"]["environment_steps"] += 1
        bad = block_rl_budget_gate(candidates, quick=True)
        self.assertFalse(bad["pass"])
        self.assertEqual(set(bad["methods"]), set(METHODS))
        self.assertFalse(any(row["pass"] for row in bad["methods"].values()))

    def test_synthesis_routes_from_actual_sealed_pareto_addresses(self):
        from research_rl.algo_suite.editing import check_routing_priority, plan_editing, score_editing

        snapshot = plan_editing(0, quick=True)
        key = "routing-chain-gate-test-key"
        gate_name = "safe_synthesis_upstream_routing"
        verified = score_editing(0, key, snapshot, quick=True)
        self.assertTrue(verified["gates"][gate_name]["pass"])
        upstream = snapshot["exp_weight_search"]["methods"]["pareto_safe_search"]
        trace = snapshot["exp_safe_synthesis"]["prefix_trace"]
        for prefix in trace:
            for decision, task in zip(prefix["routing_decisions"], upstream[:prefix["tasks"]], strict=True):
                self.assertEqual(decision["upstream_blocks"], task["blocks"])
                self.assertTrue(check_routing_priority(task["blocks"], decision["isolated_from_blocks"],
                                                       decision["block"])["pass"])
        first = trace[0]["routing_decisions"][0]
        first["block"] = upstream[0]["blocks"][1]
        self.assertFalse(check_routing_priority(upstream[0]["blocks"], [], first["block"])["pass"])
        self.assertFalse(score_editing(0, key, snapshot, quick=True)["gates"][gate_name]["pass"])

    def test_sparse_guard_requires_two_of_eight_blocks(self):
        from research_rl.algo_suite.matmul import check_sparse_block_selection

        valid = check_sparse_block_selection(4096, [1, 6])
        self.assertTrue(valid["pass"])
        self.assertEqual(valid["active_fraction"], 0.25)
        over_budget = check_sparse_block_selection(4096, list(range(6)))
        self.assertFalse(over_budget["pass"])
        self.assertEqual(over_budget["active_fraction"], 0.75)
        self.assertFalse(check_sparse_block_selection(4096, [0, 0])["pass"])


class RealCLITests(unittest.TestCase):
    def test_quick_cli_writes_audited_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            completed = _run(CLI, output, "--quick", "--seeds", "0")
            self.assertTrue(output.is_file(), completed.stdout + completed.stderr)
            report = json.loads(output.read_text())
            _assert_protocol(self, report, [0])
            self.assertTrue(report["gates"]["checks"]["record_isolation"]["pass"], completed.stderr)
            self.assertEqual(completed.returncode, 0 if report["gates"]["all_pass"] else 1, completed.stderr)
            self.assertTrue(report["gates"]["all_pass"], [
                name for name, gate in report["gates"]["checks"].items() if not gate["pass"]
            ])
            matrix = report["exp_matmul_speed"]["seed_runs"][0]
            self.assertEqual(set(matrix["protocol"]["shapes"]), {"decode", "mid", "prefill", "qwen3.5_0.8b_ffn"})
            for shape, config in matrix["protocol"]["shapes"].items():
                self.assertLessEqual(config["k"], 128)
                self.assertEqual(config["sparse_activation"]["active_fraction"], 0.25)
                cpu = matrix["methods"]["torch_cpu_fp32"][shape]
                self.assertEqual(cpu["status"], "ok")
                self.assertGreater(cpu["median_ms"], 0)

    def test_cuda_guard_keeps_cuda_results_unmeasured(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "cuda.json"
            completed = _run(CUDA_SCRIPT, output, "--quick", env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            result = json.loads(output.read_text())
            self.assertEqual(result, json.loads(completed.stdout))
            self.assertEqual(result["status"], "NOT_TESTED")
            self.assertEqual(result["measured_device_count"], 0)
            self.assertEqual(result["devices"], [])


_FIXTURE_MODULE = dedent('''
    import hashlib
    import os
    import sys
    from pathlib import Path

    name = __name__.rsplit(".", 1)[1]
    experiments = {"editing": ("exp_weight_search", "exp_safe_synthesis"), "block_rl": ("exp_block_rl",)}

    def trace(stage, seed):
        with Path(os.environ["SUITE_TRACE_FILE"]).open("a") as stream:
            stream.write(f"{stage}:{name}:{seed}\\n")

    def record(seed, role, payload):
        return {"id": f"seed:{seed}:{name}:{role}:0", "role": role,
                "content_sha256": hashlib.sha256(payload.encode()).hexdigest()}

    def plan(seed, *, quick):
        assert sys.argv[1:] == ["__train"]
        assert "SUITE_KEY_COPY" not in os.environ and "EVALUATION_REPLAY_KEY" not in os.environ
        assert quick
        trace("train", seed)
        return {"records": [record(seed, "support", f"{name}:{seed}")]}

    def score(seed, key, state, *, quick):
        assert sys.argv[1] == "__verify" and "SUITE_KEY_COPY" not in os.environ
        assert state["records"] == [record(seed, "support", f"{name}:{seed}")]
        assert quick and key
        trace("score", seed)
        payload = f"{key}:{name}:{seed}"
        if seed == 1 and name == "block_rl" and os.environ.get("SUITE_LEAK"):
            payload = "editing:0"
        return {"records": [record(seed, "ood_evaluation", payload)],
                "gates": {"fixture": {"pass": True, "marker": seed}},
                **{exp: {"methods": {"baseline": {"accuracy": seed / 2}}, "protocol": {}}
                   for exp in experiments[name]}}

    plan_editing = plan_block_rl = plan
    score_editing = score_block_rl = score

    def run_matmul(seed, *, quick):
        assert sys.argv[1:] == ["__matmul"] and "SUITE_KEY_COPY" not in os.environ
        trace("matrix", seed)
        return {"exp_matmul_speed": {"shapes": {"decode": {"methods": {
                    "cpu": {"status": "ok", "median_ms": seed + 1},
                    "gpu": {"status": "unsupported", "reason": "fixture"}}}}},
                "gates": {"fixture": {"pass": True}}}
''')


class FixtureCLITests(unittest.TestCase):
    def test_verifier_rejects_tampered_snapshot_or_plan(self):
        plan = {"seeds": [0], "quick": True}
        snapshot = canonical_json({"plan": plan})
        for payload, plan_digest, reason in (
            (snapshot + b"\n", sha256(canonical_json(plan)), b"different candidate bytes"),
            (snapshot, sha256(b"altered plan"), b"different plan"),
        ):
            with self.subTest(reason=reason):
                result = subprocess.run([sys.executable, "-B", str(CLI), "__verify", sha256(snapshot), plan_digest],
                                        input=payload, capture_output=True, check=False, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
                self.assertIn(reason, result.stderr)

    def test_subprocess_order_replay_and_failed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "examples" / CLI.name
            script.parent.mkdir()
            shutil.copyfile(CLI, script)
            package = root / "research_rl/algo_suite"
            package.mkdir(parents=True)
            (package.parent / "__init__.py").touch()
            shutil.copyfile(ROOT / "research_rl/algo_suite/__init__.py", package / "__init__.py")
            shutil.copyfile(ROOT / "research_rl/algo_suite/benchmark_gates.py", package / "benchmark_gates.py")
            for module in ("editing", "block_rl", "matmul"):
                (package / f"{module}.py").write_text(_FIXTURE_MODULE)
            key = "fixture-verifier-only-replay-key"
            trace = root / "trace.log"
            env = {**os.environ, "SUITE_TRACE_FILE": str(trace), "SUITE_KEY_COPY": key,
                   "EVALUATION_REPLAY_KEY": key}

            def run(filename, environment):
                output = root / filename
                completed = _run(script, output, "--quick", "--seeds", "0,1", "--evaluation-replay-key", key,
                                 env=environment)
                self.assertTrue(output.is_file(), completed.stdout + completed.stderr)
                report = json.loads(output.read_text())
                self.assertEqual(report["meta"]["evaluation_replay_key"], key)
                _assert_protocol(self, report, [0, 1])
                return completed, report

            completed, report = run("first.json", env)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(trace.read_text().splitlines(), [
                "train:editing:0", "train:block_rl:0", "train:editing:1", "train:block_rl:1",
                "score:editing:0", "score:block_rl:0", "score:editing:1", "score:block_rl:1",
                "matrix:matmul:0", "matrix:matmul:1",
            ])
            self.assertEqual(report["meta"]["evaluation_key_sha256"], sha256(key.encode()))
            self.assertEqual(report["exp_weight_search"]["methods"]["baseline"]["accuracy"],
                             {"mean": 0.25, "std": 0.25, "n": 2})
            self.assertEqual(report["exp_matmul_speed"]["methods"]["cpu"]["decode"]["median_ms"],
                             {"mean": 1.5, "std": 0.5, "n": 2})
            self.assertEqual(report["gates"]["checks"]["editing.fixture"]["by_seed"]["1"]["marker"], 1)
            self.assertIn("unsupported", [row["status"] for row in report["unverified_items"]])
            _, replayed = run("replayed.json", env)
            first_digest = report["gates"]["checks"]["record_isolation"]["evaluation"]["sha256"]
            self.assertEqual(replayed["gates"]["checks"]["record_isolation"]["evaluation"]["sha256"], first_digest)
            failed, leaked = run("failed.json", {**env, "SUITE_LEAK": "1"})
            self.assertEqual(failed.returncode, 1, failed.stderr)
            self.assertFalse(leaked["gates"]["all_pass"])
            self.assertEqual(leaked["gates"]["checks"]["record_isolation"]["support_evaluation_content_overlap"], 1)
            self.assertFalse(list(root.glob(".failed.json.*")))

            fresh_fingerprints = set()
            for index in range(2):
                fresh_output = root / f"fresh-{index}.json"
                fresh = _run(script, fresh_output, "--quick", "--seeds", "0",
                             env={**os.environ, "SUITE_TRACE_FILE": str(trace), "EVALUATION_REPLAY_KEY": key})
                self.assertEqual(fresh.returncode, 0, fresh.stderr)
                meta = json.loads(fresh_output.read_text())["meta"]
                self.assertEqual(meta["evaluation_mode"], "fresh")
                fresh_fingerprints.add(meta["evaluation_key_sha256"])
            self.assertEqual(len(fresh_fingerprints), 2)
            self.assertNotIn(sha256(key.encode()), fresh_fingerprints)


if __name__ == "__main__":
    unittest.main()
