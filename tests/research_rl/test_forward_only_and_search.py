"""Verify live forward-only guards and output protection through production paths."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from examples import forward_only_and_search_benchmark as cli
from research_rl.forward_only import guards


class RuntimeGuardTests(unittest.TestCase):
    def test_explicit_backward_and_grad_assignment_are_intercepted(self):
        model = torch.nn.Linear(2, 1)
        loss = model(torch.ones(1, 2)).sum()
        operations = (
            (loss.backward, "Tensor.backward"),
            (lambda: torch.autograd.grad(loss, model.weight), "torch.autograd.grad"),
            (lambda: setattr(model.weight, "grad", torch.ones_like(model.weight)), "Tensor.grad assignment"),
        )
        for operation, expected in operations:
            guard = guards.ZeroBackpropGuard(model)
            with self.subTest(operation=expected), self.assertRaisesRegex(guards.AuditViolation, "audit rejected"):
                with guard:
                    self.assertFalse(torch.is_grad_enabled())
                    with self.assertRaisesRegex(guards.AuditViolation, expected):
                        operation()
                    self.assertEqual(guard.attempts, (expected,))
            self.assertIsNone(model.weight.grad)
            self.assertTrue(torch.is_grad_enabled())

    def test_caught_attempts_still_fail_guard_exit(self):
        parameter = torch.nn.Parameter(torch.ones(2))
        guard = guards.ZeroBackpropGuard(parameter)
        with self.assertRaisesRegex(guards.AuditViolation, "audit rejected"):
            with guard:
                try:
                    parameter.grad = None
                except RuntimeError:
                    pass
        self.assertEqual(guard.report()["attempt_counts"], {"Tensor.grad assignment": 1})
        self.assertEqual(guard.report()["tracked_tensors"], 1)

    def test_unclaimed_direct_model_forward_fails_phase_budget(self):
        model = torch.nn.Linear(2, 1)
        data = torch.ones(1, 2)
        budget = guards.ForwardBudget()
        budget.observe(model)
        with self.assertRaisesRegex(guards.AuditViolation, "observed 3 executions"):
            with budget, budget.phase("probe", step=0):
                model(data)
                model(data)
                budget.record("target", 2)
                model.forward(data)
                budget.check_formal(k=1, steps=1, common_queries=0, total_budget=2, step_forwards=0)
        self.assertEqual(budget.counts, {"target": 3})
        self.assertEqual(budget.claimed, {"target": 2})

    def test_unclaimed_learned_proposer_forward_fails_actual_budget(self):
        proposer = torch.nn.Linear(2, 3)
        features = {"input": torch.ones(1, 2)}
        budget = guards.ForwardBudget({"learned_proposer": 1})
        budget.observe(proposer, kind="learned_proposer")
        with self.assertRaisesRegex(guards.AuditViolation, "differs from observed|differ from observed"):
            with budget:
                guards.call_proposer(proposer, features, {"input"})
                budget.record("learned_proposer")
                proposer.forward(**features)
        self.assertEqual(budget.counts, {"learned_proposer": 2})
        self.assertEqual(budget.claimed, {"learned_proposer": 1})

    def test_partition_rejects_seed_id_and_actual_tensor_content_collisions(self):
        cases = {
            "dev/formal seeds": {"formal_seeds": (41,)},
            "dev/formal IDs": {"formal_ids": ("dev-task",)},
            "dev/formal contents": {"formal_samples": (torch.tensor([1.0, 2.0]),)},
        }
        clean = {
            "dev_seeds": (41,), "formal_seeds": (0,), "dev_ids": ("dev-task",),
            "formal_ids": ("formal-task",), "dev_samples": (torch.tensor([1.0, 2.0]),),
            "formal_samples": (torch.tensor([3.0, 2.0]),),
        }
        self.assertTrue(all(row["overlap"] == 0 for row in guards.check_partition_disjoint(**clean).values()))
        for expected, replacement in cases.items():
            with self.subTest(collision=expected), self.assertRaisesRegex(guards.AuditViolation, expected):
                guards.check_partition_disjoint(**{**clean, **replacement})

    def test_actual_support_and_query_content_collision_is_rejected(self):
        from research_rl.forward_only import pepita_local_forward as pepita

        task = pepita._make_task("formal", 0, 2)
        with self.subTest(negative=False):
            self.assertEqual(pepita._audit_partitions((task,), [task.manifest()]),
                             len(task.support_x) + len(task.heldout_x))
        task.heldout_x[0].copy_(task.support_x[0])
        with self.assertRaisesRegex(guards.AuditViolation, "sample input content overlap"):
            pepita._audit_partitions((task,), [task.manifest()])

    def test_frozen_check_rejects_bit_flip_in_actual_parameter_storage(self):
        model = torch.nn.Linear(2, 1)
        original = guards.fingerprint_tree(model.state_dict())
        self.assertEqual(guards.check_frozen(model.state_dict(), original), original)
        model.weight.detach().view(torch.uint8)[0, 0].bitwise_xor_(1)
        with self.assertRaisesRegex(guards.AuditViolation, "frozen parameter fingerprint changed"):
            guards.check_frozen(model.state_dict(), original, label="frozen parameter")

    def test_formal_pepita_rejects_mutation_of_the_fitted_rule_it_uses(self):
        from research_rl.forward_only import pepita_local_forward as pepita

        original_trial = pepita._trial
        mutations = []

        def trial_with_mutated_rule(task, widths, steps, method, hp, rule, **kwargs):
            if task.phase == "formal" and method == "pepita_fitted" and not mutations:
                mutations.append((rule, rule.early_gain))
                object.__setattr__(rule, "early_gain", math.nextafter(rule.early_gain, math.inf))
            return original_trial(task, widths, steps, method, hp, rule, **kwargs)

        try:
            with patch.object(pepita, "_trial", side_effect=trial_with_mutated_rule):
                with self.assertRaisesRegex(guards.AuditViolation, "fitted rule.*fingerprint changed"):
                    pepita.run_pepita((0,), "cpu", quick=False)
            self.assertEqual(len(mutations), 1)
        finally:
            for rule, gain in mutations:
                object.__setattr__(rule, "early_gain", gain)

    def test_hidden_cosine_must_be_reported_independently_of_output_cosine(self):
        self.assertEqual(guards.check_cosines({"output_cosine": 0.75, "hidden_cosine": -0.25}),
                         {"output_cosine": 0.75, "hidden_cosine": -0.25})
        with self.assertRaisesRegex(guards.AuditViolation, "missing layer cosine: hidden_cosine"):
            guards.check_cosines({"output_cosine": 0.75})
        diagnostics = {layer: {"cosine": 0.25, "status": "ok"}
                       for layer in ("output", "hidden_combined", "hidden_one", "hidden_two")}
        self.assertTrue(cli._layer_diagnostic_valid(diagnostics))
        del diagnostics["hidden_two"]
        with self.assertRaisesRegex(cli.ProtocolError, "缺少独立层诊断 hidden_two"):
            cli._layer_diagnostic_valid(diagnostics)

    def test_public_formal_pepita_detects_grad_leak_from_real_update_step(self):
        from research_rl.forward_only import pepita_local_forward as pepita

        original_commit = pepita._commit
        formal_models = []
        raw_grad = torch._C.TensorBase.grad

        def commit_with_leak(model, direction, rate):
            result = original_commit(model, direction, rate)
            if model.shapes[0][0] == 32 and not formal_models:
                self.assertIsInstance(model.weights, torch.nn.Parameter)
                self.assertFalse(torch.is_grad_enabled())
                formal_models.append(model)
                raw_grad.__set__(model.weights, torch.ones_like(model.weights))
            return result

        try:
            with patch.object(pepita, "_commit", side_effect=commit_with_leak):
                with self.assertRaisesRegex(guards.AuditViolation, "tracked gradient state changed"):
                    pepita.run_pepita((0,), "cpu", quick=False)
            self.assertEqual(len(formal_models), 1)
        finally:
            for model in formal_models:
                raw_grad.__set__(model.weights, None)


class ProductionBoundaryTests(unittest.TestCase):
    def test_actual_zo_and_backprop_step_p50_includes_audit_and_excludes_heldout(self):
        from research_rl.forward_only import fitted_zo_update as zo

        task = zo._make_task("formal", 0, zo._SMALL, 4)
        original_loss = zo._cross_entropy
        original_fingerprint = zo.fingerprint_tensors
        train_step_ms = (1, 3, 7, 25)
        audit_step_ms = (1, 5, 6, 8)
        expected_step_ms = [train + audit for train, audit in zip(train_step_ms, audit_step_ms)]
        for method, passes_per_step in ((zo._BARE, 2), (zo._BP, 1)):
            elapsed_ms = 0
            compute = iter(step_ms / passes_per_step for step_ms in train_step_ms for _ in range(passes_per_step))
            audit = iter(audit_step_ms)

            def loss_with_timing(model, x, y, *args, **kwargs):
                nonlocal elapsed_ms
                result = original_loss(model, x, y, *args, **kwargs)
                elapsed_ms += next(compute) if len(x) == zo._BATCH_SIZE else 100
                return result

            def fingerprint_with_timing(material):
                nonlocal elapsed_ms
                result = original_fingerprint(material)
                if isinstance(material, tuple) and len(material[0]) == zo._BATCH_SIZE:
                    elapsed_ms += next(audit)
                return result

            clock = SimpleNamespace(perf_counter=lambda: elapsed_ms / 1000)
            with (
                self.subTest(method=method),
                patch.object(zo, "time", clock),
                patch.object(zo, "_cross_entropy", loss_with_timing),
                patch.object(zo, "fingerprint_tensors", fingerprint_with_timing),
            ):
                row = zo._trial(method, zo._DEV_RECIPES[method][0], task, False, hash_points=True)
                self.assertEqual(row["steps_attempted"], len(expected_step_ms))
                self.assertEqual(row["forward_main_calls"], passes_per_step * len(expected_step_ms))
                self.assertIsNone(next(compute, None))
                self.assertIsNone(next(audit, None))
                measured = [event["elapsed_ms"] for event in row["events"]]
                for actual, expected in zip(measured, expected_step_ms, strict=True):
                    self.assertAlmostEqual(actual, expected)
                self.assertAlmostEqual(row["timing_ms"]["step_with_audit_median"], median(measured))
                self.assertAlmostEqual(row["timing_ms"]["step_with_audit_median"], 10.5)
                self.assertAlmostEqual(row["timing_ms"]["heldout_eval_with_audit"], 2400)

    def test_gradient_search_rejects_prebound_duplicate_real_kernels(self):
        from research_rl.forward_only import grad_search as grad

        episode = grad._episodes("formal", (0,), ("unseen_iid",), 1)[0]
        predictor, _ = grad._fit(grad._episodes("fit", grad._FIT_SEEDS[:1], ("unseen_iid",), 1), 1)
        kernels = ((grad, "_mlp"), (grad, "_propose"), (type(predictor), "map"))
        for owner, name in kernels:
            original = getattr(owner, name)

            def twice(*args, **kwargs):
                output = original(*args, **kwargs)
                original(*args, **kwargs)
                return output

            with self.subTest(kernel=name), patch.object(owner, name, twice):
                with self.assertRaisesRegex(guards.AuditViolation, "budget|allocation|extra|rejected|excess"):
                    with grad._forward_scope((episode.theta,), []):
                        grad._run_episode(episode, "learned_grad_searcher", predictor, 0.1, 1, details=True)

    def test_gradient_search_rejects_true_detached_gradient_as_formal_history(self):
        from research_rl.forward_only import grad_search as grad

        episode = grad._episodes("formal", (0,), ("unseen_iid",), 1)[0]
        predictor, _ = grad._fit(grad._episodes("fit", grad._FIT_SEEDS[:1], ("unseen_iid",), 1), 1)
        x, y = episode.data.batch(0)
        *_, diagnostic_gradient = grad._exact(episode.layout, episode.theta, x, y)
        self.assertGreater(float(diagnostic_gradient.norm()), 0)
        original = grad._feature_map

        def forged_history(*args, **kwargs):
            return {**original(*args, **kwargs), "history": diagnostic_gradient.detach().clone()}

        with patch.object(grad, "_feature_map", forged_history):
            with self.assertRaisesRegex(guards.AuditViolation, "history.*runner-sealed|rejected"):
                with grad._forward_scope((episode.theta,), []):
                    grad._run_episode(episode, "learned_grad_searcher", predictor, 0.1, 1, details=True)

    def test_zo_rejects_real_prebound_target_duplicate_in_probe_and_heldout(self):
        from research_rl.forward_only import fitted_zo_update as zo

        task = zo._make_task("formal", 0, zo._SMALL, 1)
        model_class = type(zo._flat_model(task)[0])
        prebound = model_class.forward
        for phase, batch_size in (("probe", zo._BATCH_SIZE), ("initial", zo._EVAL_BATCH_SIZE)):
            def repeat(model, tokens):
                if tokens.shape[0] == batch_size:
                    prebound(model, tokens)
                return prebound(model, tokens)

            with self.subTest(batch_size=batch_size), patch.object(model_class, "forward", repeat):
                with self.assertRaisesRegex(guards.AuditViolation, rf"{phase}:.*token_embedding 2 times"):
                    zo._run_zo_trial(zo._BARE, zo._DEV_RECIPES[zo._BARE][0], task, False, hash_points=True)

    def test_zo_and_pepita_reject_swallowed_backward_at_actual_evaluation(self):
        from research_rl.forward_only import fitted_zo_update as zo
        from research_rl.forward_only import pepita_local_forward as pepita

        zo_task = zo._make_task("formal", 0, zo._SMALL, 1)
        zo_model, _ = zo._flat_model(zo_task)
        zo_forward = type(zo_model).forward
        pepita_forward = pepita._MLP.forward
        pepita_task = pepita._make_task("formal", 0, 1)

        def eval_with_backward(forward, heldout_size):
            def invoke(model, x, *args, **kwargs):
                outputs = forward(model, x, *args, **kwargs)
                if len(x) == heldout_size:
                    with self.assertRaisesRegex(guards.AuditViolation, "Tensor.backward"):
                        logits = outputs[-1] if isinstance(outputs, tuple) else outputs
                        logits.sum().backward()
                return outputs

            return invoke

        with patch.object(type(zo_model), "forward", eval_with_backward(zo_forward, zo._EVAL_BATCH_SIZE)):
            for phase in ("initial", "final"):
                with self.subTest(track="zo", phase=phase):
                    with self.assertRaisesRegex(guards.AuditViolation, "audit rejected: Tensor.backward"):
                        zo._guarded_scores(zo_model, zo_task, phase)
        with patch.object(pepita._MLP, "forward", eval_with_backward(pepita_forward, pepita._HELDOUT)):
            with self.assertRaisesRegex(guards.AuditViolation, "audit rejected: Tensor.backward"):
                pepita._trial(pepita_task, (32, 24), 1, "pepita_fitted",
                             pepita._PEPITA_GRID[0], pepita._VANILLA, detailed_audit=True)

    def test_weight_production_rejects_ood_relabeling_prebound_and_query_attacks(self):
        from research_rl.forward_only import weight_search as weight

        report = weight._audit_self_test()
        self.assertEqual(report["status"], "passed")
        expected = {
            "ood_output_sign_flip_replaced_by_id", "ood_input_mix_and_label_map_replaced_by_id",
            "proposer_nested_network_called_twice", "proposer_prebound_network_called_twice",
            "prebound_target_forward_twice_support", "prebound_target_forward_twice_query",
            "prebound_target_forward_twice_pre_refinement_query", "principal_query_backward_attempt",
        }
        self.assertLessEqual(expected, report["rejections"].keys())


class OutputProtectionTests(unittest.TestCase):
    def test_all_historical_outputs_reject_absolute_and_relative_writes(self):
        self.assertEqual(len(cli.HISTORICAL_SHA256), 9)
        self.assertEqual(cli.historical_snapshot(), cli.HISTORICAL_SHA256)
        for relative in cli.HISTORICAL_SHA256:
            target = cli.ROOT / relative
            for path in (target, Path(os.path.relpath(target))):
                with self.subTest(path=path), self.assertRaisesRegex(cli.ProtocolError, "历史结果"):
                    cli.validate_output(path, official=True)

    def test_historical_outputs_reject_file_symlink_parent_symlink_and_hardlink(self):
        source = cli.ROOT / next(iter(cli.HISTORICAL_SHA256))
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            base = Path(directory)
            file_link, parent_link, hard_link = (base / name for name in ("file", "parent", "hard"))
            file_link.symlink_to(source)
            parent_link.symlink_to(source.parent, target_is_directory=True)
            os.link(source, hard_link)
            self.assertEqual(hard_link.stat().st_ino, source.stat().st_ino)
            for path in (file_link, parent_link / source.name, hard_link):
                with self.subTest(path=path), self.assertRaisesRegex(cli.ProtocolError, "历史结果"):
                    cli.validate_output(path, official=True)
        self.assertEqual(cli.historical_snapshot(), cli.HISTORICAL_SHA256)

    def test_cli_refuses_history_without_launching_experiments(self):
        history = next(iter(cli.HISTORICAL_SHA256))
        result = subprocess.run(
            [sys.executable, "-B", str(cli.ROOT / "examples/forward_only_and_search_benchmark.py"),
             "--quick", "--out", history], cwd=cli.ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("受保护的历史结果", result.stderr)
        self.assertEqual(cli.historical_snapshot(), cli.HISTORICAL_SHA256)

    def test_aliases_of_new_output_are_resolved_without_history_restriction(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            base = Path(directory)
            file_link, parent_link = base / "result", base / "parent"
            file_link.symlink_to(cli.OFFICIAL_OUTPUT)
            parent_link.symlink_to(cli.OFFICIAL_OUTPUT.parent, target_is_directory=True)
            for path in (file_link, parent_link / cli.OFFICIAL_OUTPUT.name):
                with self.subTest(path=path):
                    self.assertEqual(cli.validate_output(path, official=True), cli.OFFICIAL_OUTPUT.resolve())

    def test_report_replaces_atomically_and_rejects_nonfinite_json_before_writing(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            requested = Path(directory) / "report.json"
            requested.write_text("old\n", encoding="utf-8")
            destination = cli.validate_output(requested, official=False)
            real_replace = os.replace

            def verify_replace(source, target):
                self.assertEqual(target.read_text(encoding="utf-8"), "old\n")
                self.assertEqual(json.loads(source.read_text(encoding="utf-8")), {"value": -0.25})
                self.assertEqual(source.parent, target.parent)
                real_replace(source, target)

            with patch.object(cli.os, "replace", side_effect=verify_replace) as replace:
                cli.write_report(requested, destination, {"value": -0.25}, official=False)
                replace.assert_called_once()
                with self.assertRaises(ValueError):
                    cli.write_report(requested, destination, {"value": float("nan")}, official=False)
                replace.assert_called_once()
            self.assertEqual(json.loads(requested.read_text(encoding="utf-8")), {"value": -0.25})
            self.assertEqual(list(Path(directory).iterdir()), [requested])


class CliSmokeTests(unittest.TestCase):
    def test_real_quick_cli(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            output = Path(directory) / "quick.json"
            result = subprocess.run(
                [sys.executable, "-B", str(cli.ROOT / "examples/forward_only_and_search_benchmark.py"),
                 "--quick", "--seeds", "0,1,2", "--device", "cpu", "--out", str(output)],
                cwd=cli.ROOT, capture_output=True, text=True, check=False, timeout=90,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            def reject_nonfinite(value):
                self.fail(f"结果包含非严格 JSON 常量 {value}")

            report = json.loads(output.read_text(encoding="utf-8"), parse_constant=reject_nonfinite)
        self.assertEqual(report["meta"]["profile"], "quick")
        self.assertEqual(report["meta"]["seeds"], [0, 1, 2])
        self.assertFalse(report["meta"]["official_three_seed_run"])
        self.assertEqual(report["meta"]["source_sha256"], report["meta"]["source_sha256_after"])
        self.assertEqual(report["gates"]["historical_results_sha256"]["before"], cli.HISTORICAL_SHA256)
        self.assertEqual(report["gates"]["historical_results_sha256"]["after"], cli.HISTORICAL_SHA256)
        self.assertTrue(report["gates"]["all_passed"])
        self.assertIn("--quick", report["reproduction_command"])
        self.assertEqual(set(report["exp_fitted_forward_update"]), {"zo", "pepita"})
        self.assertIn("exp_grad_search", report)
        self.assertIn("exp_weight_search", report)
        for panel, timings in report["conclusions"]["zo"]["panels"].items():
            architecture, condition = panel.split("/")
            rows = [row for row in report["exp_fitted_forward_update"]["zo"]["formal"]
                    if row["architecture"] == architecture and row["stressed"] == (condition == "stress")]
            reference = "backprop_adamw_ref"
            for method in (*cli.ZO_METHODS, reference):
                pooled = []
                for row in rows:
                    trial = row["trials"][method]
                    samples = [event["elapsed_ms"] for event in trial["events"]]
                    pooled.extend(samples)
                    seed = str(row["seed"])
                    individual = (timings["backprop_reference"][seed] if method == reference else
                                  timings["forward_only_per_seed"][seed][method])
                    self.assertEqual(len(samples), trial["steps_attempted"])
                    self.assertEqual(individual["step_with_audit_p50_ms"], median(samples))
                result = timings["pooled_step_with_audit_p50_ms"]
                counts = timings["pooled_step_timing_samples"]
                if method == reference:
                    self.assertEqual(result["backprop_reference"], median(pooled))
                    self.assertEqual(counts["backprop_reference"], len(pooled))
                else:
                    self.assertEqual(result["forward_only"][method], median(pooled))
                    self.assertEqual(counts["forward_only"][method], len(pooled))


if __name__ == "__main__":
    unittest.main()
