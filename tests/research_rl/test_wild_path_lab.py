"""Integration checks for the real training, accounting and publication paths."""

from contextlib import redirect_stderr
from hashlib import sha256
import io
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples import wild_path_benchmark as cli
from research_rl.wild_path_lab import guards


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.history = {}
        for name in (*guards.HISTORY, *guards.OTHER_RESULTS):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            contents = (name + "\n").encode()
            path.write_bytes(contents)
            if name in guards.HISTORY:
                self.history[name] = sha256(contents).hexdigest()
        self.options = {"root": self.root, "history": self.history}

    def test_positive_atomic_strict_json_and_protected_postflight(self):
        before = guards.protected_snapshot("开始", **self.options)
        self.assertEqual(len(before), 15)
        out = self.root / "fresh" / "quick.json"
        resolved = guards.validate_output(out, formal=False, **self.options)
        guards.publish_result(out, resolved, {"valid": [1, None]}, formal=False, before=before, **self.options)
        self.assertEqual(json.loads(out.read_bytes()), {"valid": [1, None]})
        self.assertEqual(list(out.parent.iterdir()), [out])
        self.assertEqual(before, guards.protected_snapshot("完成", **self.options))
        with self.assertRaises(ValueError):
            guards.publish_result(out, resolved, {"bad": float("nan")}, formal=False, before=before, **self.options)
        self.assertEqual(json.loads(out.read_bytes()), {"valid": [1, None]})

    def test_all_protected_result_aliases_before_training(self):
        for number, name in enumerate((*guards.HISTORY, *guards.OTHER_RESULTS)):
            target = self.root / name
            parent_link = self.root / f"parent-{number}"
            parent_link.symlink_to(target.parent, target_is_directory=True)
            leaf_link = self.root / f"leaf-{number}.json"
            leaf_link.symlink_to(target)
            hard_link = self.root / f"hard-{number}.json"
            os.link(target, hard_link)
            paths = (target, Path(os.path.relpath(target)), leaf_link, parent_link / target.name, hard_link)
            for alias in paths:
                with self.subTest(name=name, alias=alias), patch.object(
                    cli, "validate_output", side_effect=lambda path, **options: guards.validate_output(
                        path, **options, **self.options
                    ),
                ), patch.object(cli, "protected_snapshot") as snapshot, patch.object(cli, "build_report") as train:
                    with self.assertRaises(SystemExit) as exit_code, redirect_stderr(io.StringIO()) as stderr:
                        cli.main(["--quick", "--out", str(alias)])
                    self.assertEqual(exit_code.exception.code, 2)
                    self.assertIn("受保护文件", stderr.getvalue())
                    snapshot.assert_not_called()
                    train.assert_not_called()

    def test_quick_refuses_its_own_formal_path_and_alias(self):
        official = self.root / guards.OFFICIAL_OUTPUT
        official.parent.mkdir()
        official.write_text("original")
        link = self.root / "alias.json"
        os.link(official, link)
        for out in (official, link):
            with self.assertRaises(guards.ProtocolError):
                guards.validate_output(out, formal=False, **self.options)
        self.assertEqual(official.read_text(), "original")

    def test_mirror_hash_drift_blocks_at_start_and_before_replace(self):
        before = guards.protected_snapshot("开始", **self.options)
        out = self.root / "next.json"
        out.write_text("original")
        relative = guards.OTHER_RESULTS[0]
        (self.root / relative).write_text("changed closeout")
        with self.assertRaisesRegex(guards.ProtocolError, "原子提交前"):
            guards.publish_result(out, out, {"valid": True}, formal=False, before=before, **self.options)
        self.assertEqual(out.read_text(), "original")
        self.assertEqual(list(out.parent.glob(".next.json.*.tmp")), [])
        (self.root / next(iter(self.history))).write_text("changed history")
        with self.assertRaisesRegex(guards.ProtocolError, "SHA-256 不符"):
            guards.protected_snapshot("开始", **self.options)

    def test_new_symlink_at_publication_boundary_cannot_replace_history(self):
        before = guards.protected_snapshot("开始", **self.options)
        out = self.root / "next.json"
        target = self.root / next(iter(self.history))
        original_snapshot = guards.protected_snapshot

        def change_destination(stage, **options):
            out.symlink_to(target)
            return original_snapshot(stage, **options)

        with patch.object(guards, "protected_snapshot", side_effect=change_destination):
            with self.assertRaisesRegex(guards.ProtocolError, "受保护文件"):
                guards.publish_result(out, out, {"valid": True}, formal=False, before=before, **self.options)
        self.assertTrue(out.is_symlink())
        self.assertEqual(before, guards.protected_snapshot("完成", **self.options))

    def test_lock_preflight_refuses_existing_test_process(self):
        foreign = 99998 if os.getpid() != 99998 and os.getppid() != 99998 else 99997
        process_list = (f"{os.getpid()} Python python -B examples/wild_path_benchmark.py\n"
                        f"{foreign} Python python -B -m pytest -q tests/research_rl\n")
        with patch.object(cli.subprocess, "check_output", return_value=process_list):
            with self.assertRaisesRegex(guards.ProtocolError, "正式锁内检测到外部训练或测试进程"):
                cli._check_external_tests_before_training()
        with patch.object(cli.subprocess, "check_output", return_value="10 zsh python -m pytest\n"):
            cli._check_external_tests_before_training()


class WatchdogTests(unittest.TestCase):
    def test_real_periodic_backprop_sparse_blanks_and_pure_steps(self):
        from research_rl.wild_path_lab.hybrid_watchdog import run_watchdog_trial

        methods = (
            "pure_forward_100pct", "sparse_backprop_only_20pct", "periodic_hybrid_80_20",
        )
        trials = [run_watchdog_trial(task="mlp", seed=0, scenario="normal_clean", method=method) for method in methods]
        pure, sparse, periodic = trials
        self.assertEqual(pure["backward_calls"], 0)
        self.assertEqual(pure["pure_steps"], pure["planned_steps"])
        self.assertEqual(sparse["backward_calls"], sparse["planned_steps"] // 5)
        self.assertEqual(sparse["blank_steps"], sparse["planned_steps"] - sparse["backward_calls"])
        self.assertEqual(sparse["updates"], sparse["backward_calls"])
        self.assertEqual(periodic["backward_calls"], periodic["planned_steps"] // 5)
        self.assertEqual(periodic["pure_steps"], periodic["planned_steps"] - periodic["backward_calls"])
        self.assertTrue(all(cli._watchdog_trial_counts(row) for row in trials))
        self.assertTrue(all(cli._watchdog_executed_step_budget(row) for row in trials))
        bad_counts = {**sparse, "forward_counts": {**sparse["forward_counts"], "train_forward": 1}}
        self.assertFalse(cli._watchdog_trial_counts(bad_counts))
        events = [dict(event) for event in sparse["events"]]
        events[0]["backward_calls_after"] = 1
        self.assertFalse(cli._watchdog_executed_step_budget({**sparse, "events": events}))

    def test_actual_rescue_is_consecutive_and_rolls_back_best_checkpoint(self):
        from research_rl.wild_path_lab.hybrid_watchdog import run_watchdog_rollback_trial

        row = run_watchdog_rollback_trial()
        self.assertTrue(row["stopped"])
        self.assertLess(row["walked_steps"], row["planned_steps"])
        self.assertTrue(cli._watchdog_executed_step_budget(row))
        steps = row["events"][-2:]
        self.assertEqual([event["path"] for event in steps], ["rescue", "rescue"])
        self.assertEqual([event["consecutive_rescue_misses"] for event in steps], [1, 2])
        restore = steps[-1]
        self.assertEqual(restore["rollback_actual_sha256"], restore["rollback_expected_sha256"])
        self.assertEqual(row["heldout"]["checkpoint_sha256"], restore["rollback_expected_sha256"])

    def test_injections_run_through_watchdog_and_no_grad_path(self):
        from research_rl.forward_only.guards import AuditViolation
        from research_rl.wild_path_lab.hybrid_watchdog import exercise_watchdog_fault

        for fault in (
            "noop_watchdog", "negative_state_write", "bad_restore", "pure_forward_autograd",
            "tensor_backward", "autograd_backward", "grad_write",
        ):
            with self.subTest(fault=fault), self.assertRaises(AuditViolation):
                exercise_watchdog_fault(fault)


class OptimizerTests(unittest.TestCase):
    def test_reference_updates_and_matrix_state_negative_control(self):
        import torch

        from research_rl.wild_path_lab.optimizer_accounting import assert_no_dense_matrix_state, optimizer_state_ledger
        from research_rl.wild_path_lab.tri_hybrid_opt import audit_tri_hybrid_updates, make_optimizer

        audits = audit_tri_hybrid_updates(seeds=(0, 1, 2))
        self.assertTrue(audits["passed"], audits)
        matrix = torch.nn.Parameter(torch.arange(120, dtype=torch.float32).reshape(10, 12) / 100)
        optimizer = make_optimizer("tri_hybrid_opt", [matrix], lr=0.01)
        matrix.square().mean().backward()
        optimizer.step()
        ledger = optimizer_state_ledger(optimizer)
        self.assertGreater(ledger["persistent_bytes"], 0)
        assert_no_dense_matrix_state(optimizer)
        optimizer.state[matrix]["hidden_dense_view"] = torch.zeros_like(matrix).reshape(-1)[:1]
        with self.assertRaises(AssertionError):
            assert_no_dense_matrix_state(optimizer)

    def test_reordered_training_batches_and_ppl_overflow(self):
        from dataclasses import replace

        import torch

        from research_rl.wild_path_lab.optimizer_experiment import _metrics
        from research_rl.wild_path_lab.stress_tasks import SMALL, StressDataLedger, audit_trial_isolation, make_trial

        trial = make_trial(StressDataLedger(torch.device("cpu")), "development", 2001, SMALL, steps=4, eval_steps=2)
        self.assertTrue(audit_trial_isolation((trial,))["passed"])
        reordered = replace(trial.train, batches=tuple(reversed(trial.train.batches)))
        self.assertFalse(audit_trial_isolation((replace(trial, train=reordered),))["passed"])
        metrics = _metrics(900.0, 10.0)
        self.assertEqual(metrics["nll"], 900.0)
        self.assertIsNone(metrics["ppl"])
        self.assertTrue(metrics["ppl_overflow"])

    def test_formal_matrix_refuses_duplicate_or_missing_actual_run(self):
        from research_rl.wild_path_lab.tri_hybrid_opt import OPTIMIZER_NAMES

        seeds = (0, 1, 2)
        budgets = {"small_2x64": 168, "wide_4x128": 48}
        regimes = ("normal", "stress")
        report = {
            "protocol": {"formal_steps_per_run": budgets, "architectures": {
                "small_2x64": {"layers": 2, "dim": 64}, "wide_4x128": {"layers": 4, "dim": 128},
            }},
            "runs": [
                {"seed": seed, "architecture": architecture, "regime": regime, "method": method,
                 "train_steps": budgets[architecture], "endpoint": dict(old={}, new={}),
                 "checkpoints": [{"fraction": fraction} for fraction in (0.25, 0.5, 0.75, 1.0)]}
                for seed, architecture, regime, method in product(seeds, budgets, regimes, OPTIMIZER_NAMES)
            ],
            "development": {"methods": {
                method: {"candidates": [{"runs": [{"regime": regime} for regime in regimes]} for _ in range(3)]}
                for method in OPTIMIZER_NAMES
            }},
        }
        self.assertTrue(cli._check_optimizer_matrix(report, seeds, quick=False))
        report["runs"][-1] = report["runs"][0]
        self.assertEqual(len(report["runs"]), 72)
        self.assertFalse(cli._check_optimizer_matrix(report, seeds, quick=False))


class ReportSchemaTests(unittest.TestCase):
    def test_real_quick_report_has_required_fields_and_conclusions(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / "quick.json"
            subprocess.run([sys.executable, "-B", cli.ENTRY, "--quick", "--seeds", "0", "--out", str(out)],
                           cwd=cli.ROOT, check=True, capture_output=True, text=True)
            report = json.loads(out.read_bytes())
        self.assertEqual(report["meta"]["source_sha256"], report["provenance"]["project_sha256"])
        self.assertIn(cli.ENTRY, report["meta"]["source_sha256"])
        self.assertEqual(report["gates"], report["engineering_gates"])
        self.assertEqual(report["unverified_items"], report["unverified"])
        self.assertIn("watchdog.strict_backprop_limit_on_executed_steps", report["gates"])
        self.assertTrue(report["gates"]["watchdog.strict_backprop_limit_on_executed_steps"])
        conclusions = report["conclusions"]
        self.assertEqual(conclusions["watchdog_vs_sparse_20pct"]["pairs"], 6)
        all_conditions = conclusions["tri_vs_baselines"]["paired_mean_nll_win_tie_loss_by_condition"]
        self.assertEqual(len(all_conditions), 4)
        self.assertTrue(all(len(baselines) == 5 for baselines in all_conditions.values()))


if __name__ == "__main__":
    unittest.main()
