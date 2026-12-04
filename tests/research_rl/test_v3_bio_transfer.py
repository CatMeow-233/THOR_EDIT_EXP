"""V3 双轨基准的真实算法门禁与进程隔离回归。"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples import v3_bio_transfer_benchmark as cli
from research_rl.algo_suite import epd_commit as epd
from research_rl.algo_suite import three_interface_crest_icer as routing
from research_rl.algo_suite.benchmark_gates import canonical_json, sha256


def _invalid_json_number(value):
    raise ValueError(f"报告包含无效数字 {value}")


def _read(path):
    return json.loads(path.read_bytes(), parse_constant=_invalid_json_number)


def _run(output, *args):
    return subprocess.run([sys.executable, "-B", str(cli.SCRIPT), "--out", str(output), *args],
                          cwd=output.parent, capture_output=True, text=True, timeout=60)


def _stat_rows(value):
    if isinstance(value, dict):
        if set(value) == {"mean", "std", "n", "values"}:
            yield value
        else:
            for row in value.values():
                yield from _stat_rows(row)
    elif isinstance(value, list):
        for row in value:
            yield from _stat_rows(row)


class CLIProtocolTests(unittest.TestCase):
    def test_verifier_rejects_changed_snapshot_and_plan_before_scoring(self):
        track = "epd_commit"
        plan = {"track": track, "seeds": [0]}
        snapshot = canonical_json({"plan": plan, "runs": [{"seed": 0, "state": {}}]})
        request = {"key": "scorer-only", "snapshot": snapshot.decode(), "snapshot_sha256": sha256(snapshot),
                   "plan_sha256": sha256(canonical_json(plan))}
        changed = bytearray(snapshot)
        changed[changed.index(b"0")] ^= 1
        with self.assertRaisesRegex(ValueError, "SHA256"):
            cli._verify({**request, "snapshot": changed.decode()})
        with self.assertRaisesRegex(ValueError, "计划"):
            cli._verify({**request, "plan_sha256": sha256(canonical_json({**plan, "seeds": [1]}))})

    def test_strict_atomic_writer_preserves_existing_result(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            cli._write_report(output, {"value": 1})
            original = output.read_bytes()
            with self.assertRaises(ValueError):
                cli._write_report(output, {"value": float("nan")})
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_fresh_cli_runs_real_methods_and_writes_strict_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "fresh.json"
            result = _run(output, "--seeds", "0")
            self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
            report = _read(output)
        names = {name for experiments in cli.TRACKS.values() for name in experiments}
        self.assertEqual(set(report), {"meta", "gates", "conclusions", "unverified_items", *names})
        self.assertEqual(report["meta"]["schema_version"], 3)
        self.assertEqual(report["meta"]["seeds"], [0])
        self.assertTrue(report["conclusions"])
        self.assertTrue(report["unverified_items"])
        self.assertTrue(all(row["status"] == "NOT_TESTED" for row in report["unverified_items"]))
        checks = report["gates"]["checks"]
        self.assertTrue(report["gates"]["all_pass"])
        self.assertTrue(all(row["pass"] for row in checks.values()))
        frozen = checks["candidate_freeze_barrier"]
        self.assertLessEqual(max(frozen["training_exit_ns_by_track"].values()), frozen["frozen_ns"])
        sources = checks["algorithm_source_stability"]
        self.assertEqual(sources["before_training"], sources["after_scoring"])
        self.assertEqual(set(sources["before_training"]), set(cli.TRACKS))
        active_pids = set()
        hash_set = set()
        for track, experiments in cli.TRACKS.items():
            key = report["meta"]["evaluation_keys"][track]
            self.assertEqual(key["mode"], "fresh")
            self.assertEqual(sha256(key["evaluation_replay_key"].encode()), key["evaluation_key_sha256"])
            hash_set.add(key["evaluation_key_sha256"])
            flow = checks[f"{track}.scoring_data_flow"]
            self.assertEqual(flow["evaluation_key_sha256"], key["evaluation_key_sha256"])
            self.assertEqual(len({flow["parent_pid"], flow["training_pid"], flow["scoring_pid"]}), 3)
            active_pids.update((flow["training_pid"], flow["scoring_pid"]))
            self.assertLessEqual(frozen["frozen_ns"], flow["scoring_started_ns"])
            self.assertEqual(flow["plan_sha256"], sha256(canonical_json({"track": track, "seeds": [0]})))
            self.assertEqual(flow["snapshot_sha256"], frozen["digests_by_track"][track]["snapshot_sha256"])
            self.assertEqual(set(flow["candidate_state_sha256_by_seed"]), {"0"})
            ledger = checks[f"{track}.record_isolation"]
            self.assertTrue(all(ledger["counts"].values()))
            self.assertEqual(sum(role["count"] for role in ledger["roles"]), sum(ledger["counts"].values()))
            for name in experiments:
                experiment = report[name]
                self.assertEqual([run["seed"] for run in experiment["seed_runs"]], [0])
                original = experiment["seed_runs"][0]
                self.assertTrue(original["protocol"])
                self.assertEqual(set(original["methods"]), set(experiment["methods_summary"]))
                for summary in experiment["methods_summary"].values():
                    stats = list(_stat_rows(summary))
                    self.assertTrue(stats)
                    self.assertTrue(all(row["n"] == 1 and row["std"] == 0 and row["values"] == [row["mean"]]
                                        for row in stats))
        self.assertEqual(len(active_pids), 4)
        self.assertEqual(len(hash_set), 2)
        for method in report["exp_epd_commit"]["methods_summary"].values():
            self.assertEqual([row["round"] for row in method["edit"]["rounds"]], [1, 2, 3, 4])
            self.assertEqual(len(method["rl"]["per_update"]), method["rl"]["nominal_candidate_calls"]["mean"])
        for name in ("exp_three_interface", "exp_crest_icer_routing"):
            for method in report[name]["methods_summary"].values():
                self.assertEqual([row["prefix"] for row in method["prefixes"]], [1, 2, 3, 4])
        self.assertEqual(report["exp_three_interface"]["protocol"]["interface_name_mapping"], {
            "original": ["interface_1_original_head"],
            "fixed_trunk_head": ["interface_2_realigned_head", "p03_readout_only_repair"],
            "separability": ["interface_3_repr_separability"],
            "p03_hidden": ["p03_hidden_repair"],
        })

    def test_cli_returns_nonzero_and_writes_failure_evidence(self):
        execute = cli._stage

        def change_trainer_output(stage, request):
            payload, evidence = execute(stage, request)
            if payload is not None and stage == "__plan" and request["track"] == "epd_commit":
                candidate = json.loads(payload)
                budget = candidate["runs"][0]["state"]["candidates"]["epd_full"]["rl"]["budget"]
                budget["environment_steps"] += 1
                payload = canonical_json(candidate)
            return payload, evidence

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "failure.json"
            with patch.object(cli, "_stage", side_effect=change_trainer_output):
                exit_code = cli.main(["--out", str(output), "--seeds", "0", "--epd-key", "epd-audit",
                                      "--crest-icer-key", "interface-audit"])
            self.assertEqual(exit_code, 1)
            report = _read(output)
        self.assertFalse(report["gates"]["all_pass"])
        checks = report["gates"]["checks"]
        self.assertTrue(checks["epd_commit.scoring_data_flow"]["pass"])
        failed_gate = checks["epd_commit.algorithm.epd_snapshot_replay"]
        self.assertFalse(failed_gate["pass"])
        self.assertFalse(failed_gate["by_seed"]["0"]["methods"]["epd_full"]["pass"])
        self.assertTrue(checks["three_interface_crest_icer.scoring_data_flow"]["pass"])
        self.assertTrue(report["exp_three_interface"]["seed_runs"])


class EPDTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([True, True, True, False])
        self.before = np.array([0.0, 0.0, 1.0, -0.0])
        self.proposal = np.array([-2.0, 2.0, 1.0, 99.0])

    def _gate(self, after, event, residual, **kwargs):
        return epd.epd_step_gate(self.before, after, event["accumulated"], residual,
                                 event["released"], self.mask, top_k=1, **kwargs)

    def test_topk_requires_the_actual_ranked_writes(self):
        controller = epd.EPDController(self.mask, top_k=1)
        after, event = controller.step(self.before, self.proposal)
        self.assertEqual(event["released"], [0])
        self.assertTrue(self._gate(after, event, controller.z)["pass"])
        changed = after.copy()
        changed[1] += 1.0
        escaped = self._gate(changed, event, controller.z)
        self.assertFalse(escaped["pass"])
        self.assertFalse(escaped["unselected_bytes"]["pass"])
        self.assertTrue(escaped["locked_bytes"]["pass"])
        wrong_rank, wrong_z = self.before.copy(), event["accumulated"].copy()
        wrong_rank[2] += wrong_z[2]
        wrong_z[2] = 0.0
        wrong = self._gate(wrong_rank, {**event, "released": [2]}, wrong_z)
        self.assertFalse(wrong["release_mask"]["pass"])
        self.assertTrue(wrong["actual_write"]["pass"])

    def test_single_bit_in_locked_weight_is_rejected(self):
        controller = epd.EPDController(self.mask, top_k=1)
        after, event = controller.step(self.before, self.proposal)
        changed = after.copy()
        changed.view(np.uint64)[-1] ^= np.uint64(1 << 63)
        np.testing.assert_array_equal(after, changed)
        violation = self._gate(changed, event, controller.z)
        self.assertFalse(violation["pass"])
        self.assertEqual(violation["locked_bytes"]["changed_entries"], 1)

    def test_missing_reset_is_detected_without_rejecting_the_ablation(self):
        controller = epd.EPDController(self.mask, top_k=1, reset=False)
        after, event = controller.step(self.before, self.proposal)
        dirty = self._gate(after, event, controller.z)
        self.assertFalse(dirty["residual"]["pass"])
        self.assertFalse(dirty["selected_exact_zero"]["pass"])
        self.assertTrue(self._gate(after, event, controller.z, reset=False)["pass"])

    def test_write_budget_measures_actual_effective_norm(self):
        controller = epd.EPDController(self.mask, top_k=1)
        after, event = controller.step(self.before, self.proposal)
        overstated = self._gate(after, event, controller.z, max_write_norm=1.0)
        self.assertFalse(overstated["actual_write"]["pass"])
        self.assertFalse(overstated["write_budget"]["pass"])
        self.assertEqual(overstated["write_budget"]["effective_write_norm"], 2.0)
        capped = epd.EPDController(self.mask, top_k=1, max_write_norm=1.0)
        bounded, event = capped.step(self.before, self.proposal)
        self.assertTrue(self._gate(bounded, event, capped.z, max_write_norm=1.0)["pass"])

        controls = epd.epd_negative_controls()
        uncapped = controls["uncapped_accumulation"]
        self.assertTrue(controls["pass"], controls)
        self.assertTrue(uncapped["pass"], uncapped)
        self.assertAlmostEqual(uncapped["released_accumulated_norm"], 1.48)
        full, clipped = uncapped["full_write"], uncapped["clipped_write"]
        self.assertTrue(full["pass"])
        self.assertTrue(full["actual_write"]["pass"])
        self.assertIsNone(full["write_budget"]["max_write_norm"])
        self.assertAlmostEqual(full["write_budget"]["effective_write_norm"], 1.48)
        self.assertFalse(clipped["pass"])
        self.assertFalse(clipped["actual_write"]["pass"])
        self.assertTrue(clipped["write_budget"]["pass"])
        self.assertAlmostEqual(clipped["write_budget"]["effective_write_norm"], 1.00)

    def test_matched_but_fabricated_rl_budgets_fail_the_independent_limits(self):
        state = epd.plan_seed(0)
        candidates, search = state["candidates"], state["rl_search_budget"]
        valid = epd._budget_gate(candidates, search)
        self.assertTrue(valid["pass"], valid)
        expected = valid["expected_rl_per_method"]["environment_steps"]
        for candidate in candidates.values():
            candidate["rl"]["budget"]["environment_steps"] = expected + 1
        fabricated = epd._budget_gate(candidates, search)
        self.assertFalse(fabricated["pass"])
        self.assertEqual(fabricated["expected_rl_per_method"]["environment_steps"], expected)
        for method in fabricated["methods"].values():
            self.assertFalse(method["pass"])
            self.assertEqual(method["rl_budget"]["environment_steps"], expected + 1)


class EPDRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        support, evaluation = [], []
        for seed in (0, 1, 2):
            world, _, _, _, rl_support, records = epd._public_support(seed)
            key = "v3-public-support-audit"
            edit_eval = epd._edit_eval(seed, key, world)[-1]
            rl_eval = epd.rl._evaluation(seed, key, epd.rl._config(quick=False), rl_support)
            support.append({"seed": seed, "state": {"records": records}})
            evaluation.append({"seed": seed, "score": {"records": [*edit_eval, *epd._rl_records(rl_eval)]}})
        cls.support, cls.evaluation = {"runs": support}, {"runs": evaluation}
        cls.gate = cli._record_isolation("epd_commit", cls.support, cls.evaluation)

    @staticmethod
    def _replace_record(bundle, field, seed, choose, **changes):
        runs = list(bundle["runs"])
        index = next(i for i, row in enumerate(runs) if row["seed"] == seed)
        records = list(runs[index][field]["records"])
        record_index = next(i for i, record in enumerate(records) if choose(record))
        records[record_index] = {**records[record_index], **changes}
        runs[index] = {**runs[index], field: {"records": records}}
        return {"runs": runs}

    def test_original_public_rl_cross_seed_support_reuse_is_audited_and_allowed(self):
        self.assertTrue(self.gate["pass"], self.gate["cross_role_content_examples"])
        self.assertEqual(self.gate["cross_role_content_count"], 0)
        matches = self.gate["cross_seed_rl_public_support_reuse"]
        self.assertGreater(len(matches), 0)
        self.assertEqual(len({row["content_sha256"] for row in matches}),
                         self.gate["cross_seed_rl_public_support_reuse_count"])
        for row in matches:
            self.assertEqual({tuple(role) for role in row["roles"]},
                             {("support", "train", "rl"), ("support", "search", "rl")})
            self.assertEqual(len({(item["seed"], item["role"]) for item in row["records"]}),
                             len({item["seed"] for item in row["records"]}))

    def test_public_support_exception_never_masks_seed_role_eval_or_id_collisions(self):
        evidence = self.gate["cross_seed_rl_public_support_reuse"][0]
        digest = evidence["content_sha256"]
        search = next(row for row in evidence["records"] if row["role"] == "search")
        seed = search["seed"]
        reused = {row["content_sha256"] for row in self.gate["cross_seed_rl_public_support_reuse"]}
        train = lambda row: row["role"] == "train" and row["content_sha256"] not in reused
        same_seed = self._replace_record(self.support, "state", seed, train, content_sha256=digest)
        other_role = self._replace_record(self.support, "state", seed, lambda row: row["role"] == "old_probe",
                                          content_sha256=digest)
        evaluation = self._replace_record(self.evaluation, "score", seed, lambda row: True, content_sha256=digest)
        duplicate = self._replace_record(self.support, "state", seed, train, id=search["id"])
        for case, support, scored, duplicates in (
            ("同种子", same_seed, self.evaluation, 0), ("其他角色", other_role, self.evaluation, 0),
            ("进入评测", self.support, evaluation, 0), ("重复 ID", duplicate, self.evaluation, 1),
        ):
            with self.subTest(case=case):
                gate = cli._record_isolation("epd_commit", support, scored)
                self.assertFalse(gate["pass"])
                self.assertEqual(gate["duplicate_id_count"], duplicates)
                self.assertEqual(gate["cross_role_content_count"], 1)
                self.assertEqual(gate["cross_role_content_examples"][0]["content_sha256"], digest)
                self.assertEqual(gate["cross_seed_rl_public_support_reuse_count"],
                                 self.gate["cross_seed_rl_public_support_reuse_count"] - 1)
        actual_evaluation = self.evaluation["runs"][0]["score"]["records"]
        task = next(row for row in actual_evaluation if row["role"] == "eval_edit_targets")
        cross_group = self._replace_record(
            self.evaluation, "score", 0, lambda row: row["role"] == task["role"] and row["group"] != task["group"],
            content_sha256=task["content_sha256"],
        )
        gate = cli._record_isolation("epd_commit", self.support, cross_group)
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["cross_role_content_count"], 1)
        self.assertEqual(gate["cross_seed_rl_public_support_reuse_count"], len(reused))


class ThreeInterfaceRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed, cls.key = 0, "v3-interface-test"
        cls.state = routing.plan_seed(cls.seed)
        cls.score = routing.score_seed(cls.seed, cls.key, cls.state)

    def test_fixed_trunk_rejects_one_bit_change_in_actual_v1_candidate(self):
        method = routing.INTERFACE_METHODS[0]
        _, trunk = routing.v1._candidate(self.state["interfaces"][method][0])
        tampered = trunk.copy(order="C")
        tampered.view(np.uint8).flat[0] ^= 1
        valid = routing.check_frozen_trunk(trunk, trunk.copy())
        self.assertTrue(valid["pass"])
        fault = routing.check_frozen_trunk(trunk, tampered)
        self.assertFalse(fault["pass"])
        self.assertEqual(fault["changed_bytes"], 1)
        self.assertTrue(self.score["gates"]["fixed_trunk_bytes"]["pass"])

    def test_real_repair_support_leak_is_rejected(self):
        support = self.state["records"]
        evaluation = self.score["records"]
        repair_index = next(i for i, row in enumerate(support) if row["role"] == routing._REPAIR_ROLE)
        old = next(row for row in evaluation if row["role"] == "eval_old_probe")
        base = routing._check_repair_isolation(support, evaluation)
        self.assertTrue(base["pass"])
        self.assertGreater(base["repair_support_count"], 0)
        leaked = list(support)
        leaked[repair_index] = {**support[repair_index], "content_sha256": old["content_sha256"],
                                "input_sha256": old["input_sha256"]}
        fault = routing._check_repair_isolation(leaked, evaluation)
        self.assertFalse(fault["pass"])
        self.assertEqual(fault["evaluation_id_overlap"], 0)
        self.assertEqual(fault["evaluation_content_overlap"], 1)
        self.assertEqual(fault["evaluation_input_overlap"], 1)
        score = {"runs": [{"seed": self.seed, "score": self.score}]}
        candidate = {"runs": [{"seed": self.seed, "state": {**self.state, "records": leaked}}]}
        ledger = cli._record_isolation(cli.ROUTING_TRACK, candidate, score)
        self.assertFalse(ledger["pass"])
        self.assertEqual(ledger["duplicate_id_count"], 0)
        self.assertEqual(ledger["cross_role_content_count"], 1)

    def test_p03_and_readout_fit_the_same_number_of_actual_parameters(self):
        gate = self.score["gates"]["p03_equal_budget"]
        self.assertTrue(gate["pass"], gate)
        methods = self.score["exp_three_interface"]["methods"]
        self.assertEqual(gate["check_count"], sum(len(row["prefixes"]) for row in methods.values()))
        for method in methods.values():
            for prefix in method["prefixes"]:
                p03 = prefix["p03"]
                self.assertEqual(p03["hidden_fit_params"], len(prefix["hidden_fit_parameters"]))
                self.assertEqual(p03["readout_fit_params"], len(prefix["fixed_head_parameters"]))
                self.assertEqual(p03["hidden_fit_params"], p03["readout_fit_params"])
                self.assertEqual(p03["hidden_rank"], 1)

    def test_crest_collapse_threshold_contract_rejects_tampering(self):
        self.assertTrue(self.score["gates"]["collapse_threshold_boundaries"]["pass"])
        with patch.object(routing.v1, "_COLLAPSE_KL", 0.08):
            changed = routing.score_seed(self.seed, self.key, self.state)
        gate = changed["gates"]["collapse_threshold_boundaries"]
        self.assertFalse(gate["pass"])
        self.assertFalse(gate["by_case"]["exact_logit_kl"]["collapsed"])

    def test_real_routes_are_elementwise_invariant_and_reject_task_id_injection(self):
        audit = self.score["gates"]["route_metadata_and_whitelist"]
        self.assertTrue(audit["pass"], audit)
        self.assertEqual({row["method"] for row in audit["checks"]}, set(routing.ROUTING_METHODS))
        for row in audit["checks"]:
            self.assertGreater(row["examples_checked_elementwise"], 0)
            self.assertGreater(row["weights_checked_elementwise"], 0)
            self.assertEqual(set(row["matches"]), {"removed", "replaced", "reversed"})
            for variant in row["matches"].values():
                self.assertEqual(variant["logit_match_count"], row["examples_checked_elementwise"])
                self.assertEqual(variant["weight_match_count"], row["weights_checked_elementwise"])
            self.assertEqual(row["injection_rejections"]["task_id"], {"coefficients": True, "keyword": True})
            self.assertTrue(row["input_envelope_rejected"])

    def test_frozen_encoder_rejects_a_single_bit_in_the_actual_snapshot(self):
        encoder = np.array(self.state["encoder"], dtype=np.float64)
        tampered = encoder.copy()
        tampered.view(np.uint8).flat[0] ^= 1
        fault = routing.check_frozen_encoder(encoder, tampered)
        self.assertFalse(fault["pass"])
        self.assertEqual(fault["changed_bytes"], 1)
        self.assertTrue(self.score["gates"]["fixed_encoder_bytes"]["pass"])
        with self.assertRaisesRegex(ValueError, "frozen candidate"):
            routing.score_seed(self.seed, self.key, {**self.state, "encoder": tampered.tolist()})

    def test_unseen_input_cannot_be_relabelled_into_support(self):
        support, evaluation = self.state["records"], self.score["records"]
        unseen = next(row for row in evaluation if row["role"] == "eval_unseen_combo")
        original = routing.check_unseen_isolation(support, evaluation)
        self.assertTrue(original["pass"])
        self.assertEqual(len(original["evaluation_unseen_groups"]), 8)
        leak = {**support[0], "input_sha256": unseen["input_sha256"]}
        fault = routing.check_unseen_isolation([leak, *support[1:]], evaluation)
        self.assertFalse(fault["pass"])
        self.assertEqual(fault["id_overlap"], 0)
        self.assertEqual(fault["content_overlap"], 0)
        self.assertEqual(fault["input_overlap_by_role"], {"eval_unseen_combo": 1})


if __name__ == "__main__":
    unittest.main()
