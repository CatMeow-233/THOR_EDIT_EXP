"""双轨 V2 CLI 的进程隔离、账本和算法门禁回归。"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from textwrap import dedent
import unittest
from unittest.mock import patch

import numpy as np

from examples import v2_followup_benchmark as cli
from research_rl.algo_suite.benchmark_gates import canonical_json, sha256


def _run(script, output, *args, env=None):
    return subprocess.run([sys.executable, "-B", str(script), "--out", str(output), *args],
                          cwd=output.parent, env=env, capture_output=True, text=True, timeout=90)


def _bundle(seed, state, score):
    return {"runs": [{"seed": seed, "state": state}]}, {"runs": [{"seed": seed, "score": score}]}


def _fail_constant(value):
    raise ValueError(f"报告包含无效 JSON 数字 {value}")


def _load_report(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_fail_constant)


def _assert_report(test, report, seeds):
    test.assertEqual(set(report), {"meta", "gates", "exp_block_rl_v2", "exp_soft_route_v2",
                                   "conclusions", "unverified_items"})
    test.assertEqual(report["meta"]["seeds"], seeds)
    checks = report["gates"]["checks"]
    test.assertTrue(checks["track_key_separation"]["pass"])
    sources = checks["algorithm_source_stability"]
    test.assertTrue(sources["pass"], sources)
    test.assertEqual(set(sources["before_training"]), set(cli.TRACKS))
    test.assertEqual(sources["before_training"], sources["after_scoring"])
    test.assertEqual(report["gates"]["all_pass"], all(gate["pass"] for gate in checks.values()))
    test.assertTrue(report["conclusions"])
    test.assertTrue(all(item["status"] == "NOT_TESTED" for item in report["unverified_items"]))
    scoring_starts, freeze_times, processes = [], [], set()
    key_hashes = set()
    for track in cli.TRACKS:
        key = report["meta"]["evaluation_keys"][track]
        key_hashes.add(key["evaluation_key_sha256"])
        test.assertEqual(key["evaluation_key_sha256"], sha256(key["evaluation_replay_key"].encode()))
        flow = checks[f"{track}.scoring_data_flow"]
        test.assertTrue(flow["pass"], flow)
        test.assertEqual(flow["evaluation_key_sha256"], key["evaluation_key_sha256"])
        test.assertEqual(len({flow["parent_pid"], flow["training_pid"], flow["scoring_pid"]}), 3)
        processes.update((flow["training_pid"], flow["scoring_pid"]))
        test.assertLessEqual(flow["training_exited_ns"], flow["frozen_ns"])
        freeze_times.append(flow["frozen_ns"])
        scoring_starts.append(flow["scoring_started_ns"])
        test.assertEqual(flow["plan_sha256"], sha256(canonical_json({"track": track, "seeds": seeds})))
        test.assertRegex(flow["snapshot_sha256"], r"^[0-9a-f]{64}$")
        test.assertEqual(set(flow["candidate_state_sha256_by_seed"]), set(map(str, seeds)))
        test.assertTrue(checks[f"{track}.record_isolation"]["pass"])
        experiment = report[f"exp_{track}"]
        test.assertEqual([row["seed"] for row in experiment["seed_runs"]], seeds)
        test.assertTrue(experiment["methods_summary"])
        for method, summary in experiment["methods_summary"].items():
            raw = [row["methods"][method] for row in experiment["seed_runs"]]
            if track == "soft_route_v2":
                test.assertTrue(summary["prefixes"])
                test.assertTrue(all(len(row["prefixes"]) == len(summary["prefixes"]) for row in raw))
                for prefix in summary["prefixes"]:
                    test.assertTrue(prefix["metrics"])
                    test.assertTrue(any(val.get("n") == len(seeds) for val in prefix["metrics"].values()))
    test.assertEqual(len(processes), 4)
    test.assertEqual(len(key_hashes), 2)
    test.assertLessEqual(max(freeze_times), min(scoring_starts))


class CLIProtocolTests(unittest.TestCase):
    def test_verifier_rejects_snapshot_bit_flip_and_invalid_plan(self):
        plan = {"track": "block_rl_v2", "seeds": [0]}
        snapshot = canonical_json({"plan": plan, "runs": [{"seed": 0, "state": {}}]})
        request = {"key": "score-only", "snapshot": snapshot.decode(),
                   "snapshot_sha256": sha256(snapshot), "plan_sha256": sha256(canonical_json(plan))}
        changed = bytearray(snapshot)
        changed[changed.index(b"0")] ^= 1
        with self.assertRaisesRegex(ValueError, "SHA256"):
            cli._verify({**request, "snapshot": changed.decode()})
        with self.assertRaisesRegex(ValueError, "计划"):
            cli._verify({**request, "plan_sha256": sha256(canonical_json({**plan, "seeds": [1]}))})

    def test_strict_atomic_writer_preserves_existing_result_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            cli._write_report(path, {"n": 1})
            original = path.read_bytes()
            with self.assertRaises(ValueError):
                cli._write_report(path, {"n": float("nan")})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_fixture_training_cannot_read_explicit_key_and_failed_gate_propagates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "examples" / cli.SCRIPT.name
            script.parent.mkdir()
            script.write_bytes(cli.SCRIPT.read_bytes())
            modules = root / "research_rl" / "algo_suite"
            modules.mkdir(parents=True)
            shutil.copyfile(cli.ROOT / "research_rl/algo_suite/benchmark_gates.py", modules / "benchmark_gates.py")
            fixture = dedent("""
                import hashlib
                import os
                import sys

                def record(seed, role, source):
                    track = __name__.split(".")[-1]
                    if track == "block_rl_v2":
                        track = "block_rl"
                    return {"id": f"seed:{seed}:{track}:{role}:0", "role": role,
                            "content_sha256": hashlib.sha256(f"{seed}:{source}".encode()).hexdigest()}

                def plan_seed(seed):
                    assert "never-in-trainer" not in repr((dict(os.environ), sys.argv))
                    assert "THOR_TEST_SECRET" not in os.environ
                    return {"records": [record(seed, "old_probe", "support")]}

                def score_seed(seed, key, state):
                    assert key.startswith("never-in-trainer")
                    assert key not in repr((dict(os.environ), sys.argv))
                    metric = {"unseen_ood_acc": float(seed)}
                    if __name__.endswith("soft_route_v2"):
                        metric = {"prefixes": [{"prefix": 1, "unseen_combo_acc": float(seed)}]}
                    source = "support" if key.endswith("leak") else "sealed"
                    return {"methods": {"fixture": metric}, "protocol": {},
                            "records": [record(seed, "heldout_eval", source)],
                            "gates": {"measured_fixture": {"pass": not key.endswith("fail")}}}
            """)
            for track in cli.TRACKS:
                (modules / f"{track}.py").write_text(fixture, encoding="utf-8")
            path = root / "result.json"
            options = ("--seeds", "0,1,2", "--block-rl-key", "never-in-trainer-a", "--soft-route-key")
            env = {**os.environ, "THOR_TEST_SECRET": "never-in-trainer-a"}
            good = _run(script, path, *options, "never-in-trainer-b", env=env)
            self.assertEqual(good.returncode, 0, good.stderr)
            report = _load_report(path)
            _assert_report(self, report, [0, 1, 2])
            prefix = report["exp_soft_route_v2"]["methods_summary"]["fixture"]["prefixes"][0]
            self.assertEqual(prefix["metrics"]["unseen_combo_acc"]["values"], [0.0, 1.0, 2.0])
            self.assertEqual(prefix["metrics"]["unseen_combo_acc"]["mean"], 1.0)
            self.assertAlmostEqual(prefix["metrics"]["unseen_combo_acc"]["std"], (2 / 3) ** 0.5)
            for suffix, failed_gate in (("leak", "record_isolation"), ("fail", "measured_fixture")):
                bad = _run(script, path, *options, f"never-in-trainer-{suffix}", env=env)
                self.assertEqual(bad.returncode, 1, bad.stderr)
                failed = _load_report(path)
                self.assertFalse(failed["gates"]["all_pass"])
                self.assertFalse(failed["gates"]["checks"][f"soft_route_v2.{failed_gate}"]["pass"])


class RealCLIIntegrationTests(unittest.TestCase):
    def test_fresh_one_seed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "fresh.json"
            completed = _run(cli.SCRIPT, output, "--seeds", "0")
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = _load_report(output)
            _assert_report(self, report, [0])
            self.assertTrue(report["gates"]["all_pass"])
            self.assertEqual({item["mode"] for item in report["meta"]["evaluation_keys"].values()}, {"fresh"})


class BlockRLGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from research_rl.algo_suite import block_rl as v1, block_rl_v2 as v2

        cls.v1, cls.v2 = v1, v2
        cls.state = v2.plan_seed(0)

    def test_single_bit_flip_in_frozen_block(self):
        row = self.state["candidates"][self.v2.COMBINED]
        base = self.v1._base(0)
        blocks = [self.v1._decode_block(block).clone() for block in row["blocks"]]
        baseline = self.v2.frozen_block_gate(base, blocks, row["selected_blocks"])
        self.assertTrue(baseline["pass"], baseline)
        index = baseline["unselected_blocks"][0]
        flat = blocks[index].view(-1)
        original = struct.unpack("=Q", struct.pack("=d", flat[0].item()))[0]
        flat[0] = struct.unpack("=d", struct.pack("=Q", original ^ 1))[0]
        verdict = self.v2.frozen_block_gate(base, blocks, row["selected_blocks"])
        self.assertFalse(verdict["pass"], verdict)
        self.assertEqual(verdict["changed_frozen_blocks"], [index])

    def test_actual_budget_rejects_environment_or_verifier_over_v1(self):
        candidates = self.state["candidates"]
        baseline = self.v2.block_rl_budget_gate(candidates)
        self.assertTrue(baseline["pass"], baseline)
        for field in ("environment_steps", "reward_verifier_calls"):
            row = candidates[self.v2.COMBINED]
            v1_limit = candidates["v1_block_rl_anti_overfit"]["budget"][field]
            self.assertEqual(row["budget"][field], v1_limit)
            with self.subTest(field=field):
                changed = {**row, "budget": {**row["budget"], field: v1_limit + 1}}
                rejected = self.v2.block_rl_budget_gate({**candidates, self.v2.COMBINED: changed})
                self.assertFalse(rejected["pass"], rejected)
                self.assertFalse(rejected["methods"][self.v2.COMBINED]["pass"])

    def test_actual_training_and_legacy_probe_cannot_leak_into_sealed_roles(self):
        support = self.state["records"]
        cfg = self.v1._config(quick=False)
        evaluation = self.v1._records(self.v1._evaluation(
            0, "followup-rl-unit-key", cfg, self.v1._support(0, cfg)))
        self.assertTrue(self.v2.record_isolation_gate(0, support, evaluation)["pass"])
        cases = (("train", "unseen_ood_eval", "id"), ("train", "counterfactual_eval", "content_sha256"),
                 ("old_probe", "old_capability_eval", "content_sha256"))
        for source_role, target_role, field in cases:
            with self.subTest(source=source_role, target=target_role, field=field):
                original = next(row for row in support if row["role"] == source_role)
                poisoned = deepcopy(evaluation)
                next(row for row in poisoned if row["role"] == target_role)[field] = original[field]
                track = self.v2.record_isolation_gate(0, support, poisoned)
                unified = cli._isolation("block_rl_v2", *_bundle(0, self.state, {"records": poisoned}))
                evidence = "duplicate_id_count" if field == "id" else "support_evaluation_content_overlap"
                for gate in (track, unified):
                    self.assertFalse(gate["pass"], gate)
                    self.assertEqual(gate[evidence], 1)


class SoftRouteGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from research_rl.algo_suite import editing, soft_route_v2, synthesis_v2

        cls.editing, cls.route, cls.synthesis = editing, soft_route_v2, synthesis_v2
        cls.state = soft_route_v2.plan_seed(0)
        cls.world = editing._world(0)
        cls.evaluation = synthesis_v2._evaluation_data(0, "followup-route-unit-key", cls.world)
        cls.records = soft_route_v2._evaluation_records(cls.evaluation)

    def test_unchanged_inclusive_thresholds_reject_tampering(self):
        baseline = self.route.check_threshold_contract()
        self.assertTrue(baseline["pass"], baseline)
        for field in ("_COLLAPSE_ACC_DROP", "_COLLAPSE_KL"):
            with self.subTest(field=field), patch.object(self.editing, field, 0.9):
                changed = self.route.check_threshold_contract()
                self.assertFalse(changed["pass"], changed)
        tampered = deepcopy(self.state)
        tampered["calibration"][-1]["min_base_margin"] += 1
        self.assertTrue(self.route.check_frozen_state(self.state, self.state)["pass"])
        self.assertFalse(self.route.check_frozen_state(tampered, self.state)["pass"])

    def test_feature_only_predictions_survive_metadata_replacement_and_stripping(self):
        hard = self.state["methods"][self.route.HARD][-1]
        coefficients = self.route.mixture_coefficients(self.world.base, hard, self.state["calibration"][-1])
        features = np.concatenate((self.evaluation.old.x[:32], self.evaluation.tasks[0].x[:32],
                                   self.evaluation.unseen[0].x[:32]))
        original = {"features": features, "task_id": np.repeat([0, 1, 2], 32)}
        replaced = {"features": features.copy(), "task_id": (original["task_id"] + 1) % 4}
        stripped = {"features": features.copy()}
        predictors = ((self.synthesis.predict_router, hard["router"]),
                      (self.route.predict_soft_temp_mixture, coefficients),
                      (self.route.predict_topk_confidence_mix, coefficients))
        for predict, model in predictors:
            with self.subTest(predict=predict.__name__):
                rows = [predict(batch["features"], model) for batch in (original, replaced, stripped)]
                if isinstance(rows[0], np.ndarray):
                    for altered in rows[1:]:
                        np.testing.assert_array_equal(rows[0], altered)
                else:
                    for altered in rows[1:]:
                        for expected, actual in zip(rows[0], altered, strict=True):
                            np.testing.assert_array_equal(expected, actual)
                for field in ("task_id", "sample_task", "target_task"):
                    with self.subTest(field=field):
                        with self.assertRaises(TypeError):
                            predict(features, model, **{field: 1})
                        with self.assertRaisesRegex(ValueError, "fields"):
                            predict(features, {**model, field: 1})

    def test_actual_unseen_combo_rejects_leaked_id_content_and_input(self):
        support = self.state["records"]
        baseline = self.route.check_unseen_isolation(support, self.records)
        self.assertTrue(baseline["pass"], baseline)
        self.assertTrue(cli._isolation("soft_route_v2", *_bundle(0, self.state, {"records": self.records}))["pass"])
        probe = next(row for row in support if row["role"] == "train_gate_old_probe" and "input_sha256" in row)
        for field in ("id", "content_sha256", "input_sha256"):
            with self.subTest(field=field):
                poisoned = deepcopy(self.records)
                target = next(row for row in poisoned if row["role"] == "eval_unseen_combo")
                target[field] = probe[field]
                rejected = self.route.check_unseen_isolation(support, poisoned)
                self.assertFalse(rejected["pass"], rejected)
                if field == "input_sha256":
                    self.assertEqual(rejected["input_overlap_by_role"]["eval_unseen_combo"], 1)
                else:
                    common = cli._isolation("soft_route_v2", *_bundle(0, self.state, {"records": poisoned}))
                    self.assertFalse(common["pass"], common)


if __name__ == "__main__":
    unittest.main()
