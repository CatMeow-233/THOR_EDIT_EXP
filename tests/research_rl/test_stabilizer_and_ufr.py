"""Exercise the benchmark gates and its real CLI without touching prior runs."""

from __future__ import annotations

from dataclasses import replace
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from examples.stabilizer_and_ufr_benchmark import _formal_high_lr_stress
from research_rl.next_experiments import neural_stabilizer as neural
from research_rl.next_experiments import stabilizer_experiment as stabilizer
from research_rl.next_experiments import ufr_editability as scalar
from research_rl.next_experiments import ufr_multifactor as multi


ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "examples/stabilizer_and_ufr_benchmark.py"


def _observe_completed_sgd_steps(calls):
    def count(optimizer, _args, _kwargs):
        if isinstance(optimizer, torch.optim.SGD):
            calls.append(1)

    return register_optimizer_step_post_hook(count)


class StabilizerProductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.ledger = stabilizer._DataLedger()
        budget = stabilizer._budget(quick=True)
        cls.trial_cases = stabilizer._cases(
            cls.ledger, "fit", "2x64", 1000, 1000, 10000, budget.fit_steps, budget,
        )
        cls.fitted = neural.fit_neural_stabilizer(
            torch.tensor([[0.0, 0.5, 0.1, 0.02], [2.0, -0.4, 1.0, 0.4]]),
            torch.tensor([1.0, 0.4]), rounds=3,
        )

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def run_neural(self):
        return stabilizer._run_trial(self.trial_cases["clean_normal_lr"], "adafactor", neural.NEURAL, 0.035,
                                     candidate=1.0, fitted=self.fitted)

    def test_high_lr_report_includes_a_qualified_and_nominal_only_real_pair(self):
        cases = stabilizer._formal_cases(stabilizer._DataLedger(), (0, 2), stabilizer._budget(quick=False))
        rates = {"clean_normal_lr": 0.09, "aggressive_high_lr": 1.20}
        trials = [stabilizer._run_trial(case, "adafactor", neural.BARE, rates[case.scenario])
                  for case in cases if case.model_id == "4x128" and case.scenario in rates]
        report = _formal_high_lr_stress(trials)

        self.assertTrue(report["report_only"])
        self.assertEqual((report["qualified_pairs"], report["total_pairs"]), (1, 2))
        self.assertEqual(report["nominal_only_pairs"], [{"model": "4x128", "engine": "adafactor", "seed": 0}])
        nominal, qualified = report["per_pair"]
        self.assertFalse(nominal["qualified"])
        self.assertLess(nominal["objective_delta_wrt_clean"], 0)
        self.assertLess(nominal["loss_jump_p90_delta"], 0)
        self.assertEqual(nominal["high_lr_bare"]["native_rho_from_schedule"],
                         {"first_update": 1.0, "last_update": 28**-0.5, "capped_updates": 28})
        self.assertTrue(qualified["qualified"])
        self.assertEqual(qualified["seed"], 2)
        self.assertGreaterEqual(qualified["loss_jump_p90_delta"], stabilizer.OSCILLATION_EXCESS)
        self.assertIn("ρ_t", report["nominal_only_note"])

    def test_real_optimizer_updates_at_one_forward_and_with_frozen_controller(self):
        row = self.run_neural()
        budget, frozen, data = row["budget"], row["frozen_controller"], row["data"]
        self.assertGreater(row["optimizer_updates"], 0)
        self.assertEqual(row["planned_steps"], row["optimizer_updates"])
        self.assertEqual(budget["forward_calls_per_step"], 1)
        self.assertEqual(budget["train_forward_calls"], row["optimizer_updates"])
        self.assertEqual(budget["train_backward_calls"], row["optimizer_updates"])
        self.assertEqual(budget["evaluation_forward_calls"], 4)
        self.assertEqual(budget["outside_forward_calls"], 0)
        self.assertTrue(budget["passed"])
        self.assertGreater(budget["persistent_state_bytes"], budget["trainable_parameter_bytes"])
        self.assertLessEqual(budget["persistent_state_bytes"], 2048)
        self.assertEqual(frozen["checks"]["before_update"], row["optimizer_updates"])
        self.assertEqual(set(frozen["actual_sha256"].values()), {frozen["expected_sha256"]})
        self.assertEqual(data["first_actual_xy_sha256"], data["first_expected_xy_sha256"])
        self.assertEqual(data["actual_consumed_xy_sha256"], data["expected_consumed_xy_sha256"])

    def test_autoclip_reduces_actual_spike_gradients_and_optimizer_rates(self):
        lr = 0.035
        row = stabilizer._run_trial(self.trial_cases["heterogeneous_spike"], "adafactor", neural.AUTOCLIP, lr,
                                    candidate=(1.15, 0.20))
        self.assertTrue(any(
            event["observed_target_gradient_scale_at_engine"] < 0.999
            and all(rate < lr for rate in event["applied_group_lrs_at_engine"])
            for event in row["data"]["injected"]
        ))

    def test_rejects_private_nested_tensor_storage_on_training_path(self):
        enforce = neural.Stabilizer._enforce_budget

        def hide_then_enforce(controller):
            controller._private_helper = {"cached": [torch.zeros(513, dtype=torch.float32)]}
            return enforce(controller)

        with patch.object(neural.Stabilizer, "_enforce_budget", hide_then_enforce):
            with self.assertRaisesRegex(RuntimeError, "backing storage exceeds the budget"):
                self.run_neural()

    def test_rejects_real_second_forward_in_training(self):
        model_class = stabilizer.lm_tasks.TinyCausalLM
        forward = model_class.forward
        extra_calls = 0

        def add_forward(model, tokens):
            nonlocal extra_calls
            if torch.is_grad_enabled() and not extra_calls:
                extra_calls += 1
                model(tokens)
            return forward(model, tokens)

        with patch.object(model_class, "forward", add_forward):
            with self.assertRaisesRegex(RuntimeError, "[Ff]orward|invocation"):
                self.run_neural()
        self.assertEqual(extra_calls, 1)

    def test_rejects_weight_bit_flip_and_live_threshold_bit_flip_at_optimizer_step(self):
        controller_step = neural.Stabilizer.step

        for target in ("weight", "threshold"):
            with self.subTest(target=target):
                def flip_then_step(controller, *args, **kwargs):
                    value = (controller.weights[0].view(-1)[:1] if target == "weight"
                             else controller.scale_config[3:4])
                    value.view(torch.uint8)[0].bitwise_xor_(1)
                    return controller_step(controller, *args, **kwargs)

                with patch.object(neural.Stabilizer, "step", flip_then_step):
                    with self.assertRaisesRegex(RuntimeError, "[Ff]rozen|[Tt]hreshold"):
                        self.run_neural()

    def test_fit_evaluation_ledger_rejects_seed_id_and_live_content_overlap(self):
        tasks = stabilizer.lm_tasks
        make_batches = tasks.make_batches

        for kind, error in (("seed", "seed shared"), ("id", "record_id shared"), ("content", "content_hash shared")):
            with self.subTest(kind=kind):
                fit_train = None

                def injected_batch(config, seed, shard, distribution, **kwargs):
                    nonlocal fit_train
                    stream = make_batches(config, seed, shard, distribution, **kwargs)
                    if shard == "stabilizer-v1/fit-2x64-train":
                        fit_train = stream
                    if shard != "stabilizer-v1/formal-2x64-train":
                        return stream
                    self.assertIsNotNone(fit_train)
                    if kind == "seed":
                        return replace(stream, seed=fit_train.seed)
                    record_id, content = stream.records[0]
                    if kind == "id":
                        record = tasks.BatchRecord(fit_train.record_ids[0], content)
                        return replace(stream, records=(record, *stream.records[1:]))
                    batches = (fit_train[0], *stream.batches[1:])
                    record = tasks.BatchRecord(record_id, fit_train.content_hashes[0])
                    return replace(stream, batches=batches, records=(record, *stream.records[1:]),
                                   batch_order_hash=tasks._batch_order_hash(batches))

                with patch.object(tasks, "make_batches", side_effect=injected_batch):
                    with self.assertRaisesRegex(RuntimeError, error):
                        stabilizer.run_stabilizer((0,), quick=True)


class UfrProductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_scalar_uses_positive_support_equal_actual_steps_and_shared_predictions(self):
        steps = []
        with _observe_completed_sgd_steps(steps):
            result = scalar.run_scalar_ufr((0,), quick=True)
        row = result["per_seed"][0]
        self.assertTrue(row["gates"]["passed"])
        self.assertTrue(row["gates"]["equal_observed_final_l2"])
        self.assertGreater(row["partitions"]["edit_support"]["minimum_x"], 0)
        self.assertEqual(set(row["methods"]), set(scalar.METHODS))
        self.assertEqual(len(steps),
                         len(scalar.METHODS) * len(result["protocol"]["edit_arms"]) * result["protocol"]["edit_steps"])
        for method in row["methods"].values():
            self.assertEqual(method["edit"]["steps"], result["protocol"]["edit_steps"])
            self.assertAlmostEqual(method["edit"]["delta_l2"], result["protocol"]["edit_l2_radius"], places=11)
            self.assertEqual(method["edit"]["support_sha256"], row["partitions"]["edit_support"]["sha256"])
            self.assertEqual(method["compatible"]["positive_mse"], method["incompatible"]["positive_mse"])
            self.assertNotEqual(method["compatible"]["negative_mse"], method["incompatible"]["negative_mse"])
            informed_edit = method["informed_asymmetric"]["edit"]
            self.assertEqual(informed_edit["steps"], result["protocol"]["edit_steps"])
            self.assertAlmostEqual(informed_edit["delta_l2"], result["protocol"]["edit_l2_radius"], places=11)
            self.assertEqual(informed_edit["pre_edit_parameters_sha256"], method["edit"]["pre_edit_parameters_sha256"])

    def test_scalar_rejects_zero_and_negative_points_in_actual_support(self):
        check_disjoint = scalar._check_disjoint_inputs

        for value in (0.0, -0.25):
            with self.subTest(value=value):
                def contaminate_after_disjoint_check(inputs):
                    check_disjoint(inputs)
                    inputs["edit_support"][0] = value

                with patch.object(scalar, "_check_disjoint_inputs", side_effect=contaminate_after_disjoint_check):
                    with self.assertRaisesRegex(ValueError, "requires finite x > 0"):
                        scalar.run_scalar_ufr((0,), quick=True)

    def test_scalar_rejects_a_trained_but_weakened_initial_model(self):
        pretrain = scalar._pretrain

        def weaken(model, method, *args):
            report = pretrain(model, method, *args)
            if method == scalar.METHODS[0]:
                with torch.no_grad():
                    model.output_bias.add_(0.2)
            return report

        with patch.object(scalar, "_pretrain", side_effect=weaken):
            with self.assertRaisesRegex(ValueError, "absolute accuracy gate"):
                scalar.run_scalar_ufr((0,), quick=True)

    def test_scalar_rejects_one_missing_real_edit_step(self):
        edit = scalar._edit
        calls = itertools.count()

        def shorten_first(model, inputs, labels, initial, protocol):
            if next(calls) == 0:
                protocol = replace(protocol, edit_steps=protocol.edit_steps - 1)
            return edit(model, inputs, labels, initial, protocol)

        with patch.object(scalar, "_edit", side_effect=shorten_first):
            with self.assertRaisesRegex(ValueError, "equal steps on common positive support"):
                scalar.run_scalar_ufr((0,), quick=True)

    def test_scalar_rejects_edited_weights_beyond_budget(self):
        edit = scalar._edit

        def exceed(model, *args):
            report = edit(model, *args)
            with torch.no_grad():
                model.output_bias.add_(1.0)
            return report

        with patch.object(scalar, "_edit", side_effect=exceed):
            with self.assertRaisesRegex(ValueError, "independent scalar edit L2 budget"):
                scalar.run_scalar_ufr((0,), quick=True)

    def test_multifactor_executes_both_edits_at_matched_steps_and_norm(self):
        steps = []
        with _observe_completed_sgd_steps(steps):
            result = multi.run_multifactor_ufr((0,), quick=True)
        self.assertTrue(result["gates"]["passed"])
        self.assertTrue(all(result["gates"]["negative"].values()))
        row = result["seeds"][0]
        isolation = row["gates"]["partitions"]["support_vs_holdout"]
        self.assertEqual({key: isolation[key] for key in ("id_overlap", "input_overlap", "latent_overlap")},
                         {"id_overlap": 0, "input_overlap": 0, "latent_overlap": 0})
        self.assertEqual(set(row["regimes"]), set(multi.REGIMES))
        expected_arms = len(multi.REGIMES) * (len(multi.METHODS) + 1)
        self.assertEqual(len(steps), expected_arms * result["config"]["edit_steps"])
        for regime in row["regimes"].values():
            self.assertEqual(set(regime["methods"]), set(multi.METHODS))
            for arm in (*regime["methods"].values(), regime["slot_preserved_ablation"]):
                self.assertTrue(arm["norm"]["passed"])
                self.assertAlmostEqual(arm["norm"]["actual_l2"], result["config"]["edit_epsilon"], places=6)
                self.assertEqual(arm["step_gate"]["actual_optimizer_steps"], result["config"]["edit_steps"])

    def test_multifactor_rejects_overlap_of_actual_support_and_holdout(self):
        make_partitions = multi._make_partitions

        for kind, error in (
            ("id", "sample ID overlap"),
            ("content", "input content overlap"),
            ("latent", "latent combination overlap"),
        ):
            with self.subTest(kind=kind):
                def contaminate(*args):
                    parts = make_partitions(*args)
                    support, holdout = parts.support, parts.holdout
                    if kind == "id":
                        holdout = replace(holdout, ids=(support.ids[0], *holdout.ids[1:]))
                    else:
                        inputs, labels = support.inputs.clone(), support.original_labels.clone()
                        inputs[0], labels[0] = holdout.inputs[0], holdout.original_labels[0]
                        if kind == "latent":
                            inputs[0, 2] += 0.3
                        support = replace(support, inputs=inputs, original_labels=labels)
                    return replace(parts, holdout=holdout, support=support)

                with patch.object(multi, "_make_partitions", side_effect=contaminate):
                    with self.assertRaisesRegex(ValueError, error):
                        multi.run_multifactor_ufr((0,), quick=True)

    def test_multifactor_rejects_a_trained_but_weakened_initial_model(self):
        train = multi._train

        def weaken(model, *args, **kwargs):
            report = train(model, *args, **kwargs)
            if not kwargs:
                with torch.no_grad():
                    model.output.bias[0] += 100
            return report

        with patch.object(multi, "_train", side_effect=weaken):
            with self.assertRaisesRegex(ValueError, "startup gate"):
                multi.run_multifactor_ufr((0,), quick=True)

    def test_multifactor_rejects_actual_parameter_perturbation_after_projection(self):
        place = multi._place_at_radius

        def exceed(before, parameters, epsilon, *, exact):
            norms = place(before, parameters, epsilon, exact=exact)
            if exact:
                with torch.no_grad():
                    parameters["output.bias"].add_(10 * epsilon)
            return norms

        with patch.object(multi, "_place_at_radius", side_effect=exceed):
            with self.assertRaisesRegex(ValueError, "actual L2 perturbation"):
                multi.run_multifactor_ufr((0,), quick=True)

    def test_multifactor_rejects_one_missing_real_edit_step(self):
        fit_edit = multi._fit_edit

        def shorten(base, support, targets, steps, **kwargs):
            return fit_edit(base, support, targets, steps - 1, **kwargs)

        with patch.object(multi, "_fit_edit", side_effect=shorten):
            with self.assertRaisesRegex(ValueError, "actual optimizer steps"):
                multi.run_multifactor_ufr((0,), quick=True)


class BenchmarkCliTests(unittest.TestCase):
    def test_quick_cli_runs_all_three_experiments_and_checks_history(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            completed = subprocess.run(
                [sys.executable, "-B", str(CLI), "--seeds", "0", "--device", "cpu",
                 "--quick", "--out", str(output)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertTrue(output.exists())
            result = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(result["meta"]["profile"], "quick")
        self.assertFalse(result["meta"]["official_three_seed_run"])
        self.assertEqual(result["meta"]["seeds"], [0])
        self.assertEqual(result["meta"]["device"], "cpu")
        for name in ("neural_stabilizer", "ufr_scalar", "ufr_multifactor"):
            self.assertGreater(result["meta"]["track_wall_seconds"][name], 0)
        self.assertTrue(result["exp_neural_stabilizer"])
        self.assertTrue(result["exp_ufr_editability"]["absolute_value"])
        self.assertTrue(result["exp_ufr_editability"]["multifactor"])
        coverage = result["gates"]["stabilizer_coverage_and_production_gates"]
        self.assertTrue(coverage["pass"])
        self.assertEqual(coverage["actual_trials"], 60)
        self.assertEqual(coverage["fsd_real_arms"], 6)
        self.assertEqual({model for model, _ in coverage["model_and_planned_step_counts"]}, {"2x64", "4x128"})
        stabilizer_report = result["exp_neural_stabilizer"]
        stress = result["conclusions"]["neural_stabilizer"]["formal_high_lr_stress"]
        self.assertTrue(stress["report_only"])
        self.assertEqual(stress["total_pairs"], 4)
        self.assertEqual(len(stress["per_pair"]), 4)
        self.assertNotIn("formal_high_lr_stress", result["gates"])
        self.assertTrue(stabilizer_report["config"]["muon_reference"]["actual_fsd_positions_passed"])
        self.assertEqual(stabilizer_report["data_isolation"]["collisions"],
                         {"seed": 0, "record_id": 0, "content": 0})
        ufr_coverage = result["gates"]["ufr_coverage_and_production_gates"]
        self.assertEqual(ufr_coverage["absolute_value_positive_only_target_scores"], 6)
        self.assertEqual(ufr_coverage["absolute_value_informed_real_edits_and_target_scores"], 3)
        self.assertEqual(ufr_coverage["multifactor_real_edits_and_target_scores"], 6)
        self.assertEqual(ufr_coverage["multifactor_slot_preserved_ablation_edits_and_scores"], 2)
        historical = result["gates"]["historical_results_sha256"]
        self.assertTrue(historical["pass"])
        self.assertEqual(historical["count"], 8)
        self.assertEqual(historical["before"], historical["after"])
        for check in historical["after"].values():
            self.assertTrue(check["pass"])
            self.assertEqual(len(check["expected_sha256"]), 64)
            self.assertEqual(check["actual_sha256"], check["expected_sha256"])
        self.assertTrue(result["gates"]["source_sha256_unchanged_during_execution"]["pass"])
        self.assertFalse(result["gates"]["formal_wall_time"]["applicable"])

    def test_cli_refuses_historical_output_before_experiments(self):
        protected = ROOT / "runs/learned_lowmem_optim/results.json"
        completed = subprocess.run(
            [sys.executable, "-B", str(CLI), "--seeds", "0", "--device", "cpu",
             "--quick", "--out", str(protected)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
        self.assertIn("protected historical result", completed.stderr)


if __name__ == "__main__":
    unittest.main()
