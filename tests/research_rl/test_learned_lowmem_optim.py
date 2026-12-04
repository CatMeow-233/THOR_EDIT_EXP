"""Integrated protocol and fault-injection tests for learned low-memory optimizers."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
import subprocess
import unittest

from examples import learned_lowmem_optim_benchmark as cli


def run_cli(*args):
    return subprocess.run(
        [cli.SYSTEM_PYTHON, "-B", str(cli.ROOT / "examples/learned_lowmem_optim_benchmark.py"), *args],
        cwd=cli.ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        text=True, capture_output=True, check=False,
    )


class OutputProtocolTests(unittest.TestCase):
    def test_protected_history_keeps_its_original_bytes(self):
        check = cli.historical_gate()
        self.assertTrue(check["pass"], check)
        self.assertEqual(len(check["files"]), 7)
        for row in check["files"].values():
            self.assertEqual(row["actual_sha256"], row["expected_sha256"])

    def test_quick_cannot_write_official_or_historical_output(self):
        for path in (cli.OFFICIAL_OUTPUT, cli.ROOT / "runs/fast_matmul/results.json"):
            with self.subTest(path=path):
                result = run_cli("--quick", "--out", str(path))
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("benchmark rejected", result.stderr)
                self.assertEqual(result.stdout, "")
        self.assertTrue(cli.historical_gate()["pass"])

    def test_seed_parser_and_strict_json(self):
        self.assertEqual(cli.parse_seeds("0,1,2"), cli.DEFAULT_SEEDS)
        for bad in ("", "0,0", "1,-2", "0,2,", "3.0", str(2**63)):
            with self.subTest(value=bad), self.assertRaises(argparse.ArgumentTypeError):
                cli.parse_seeds(bad)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                cli.strict_json({"value": bad})
        document = {"metric": None, "status": "unavailable"}
        self.assertEqual(json.loads(cli.strict_json(document)), document)

    def test_hard_gate_with_nested_failure(self):
        self.assertTrue(cli.gate_passes({"memory": {"passed": True}, "trace": {"status": "PASS"}}))
        for fault in ({"passed": False}, {"status": "unverified"}, {"pass": 1}, {}):
            with self.subTest(fault=fault):
                self.assertFalse(cli.gate_passes({"memory": {"passed": True}, "trace": fault}))

    def test_quick_cli_runs_real_process_and_keeps_smoke_schema(self):
        result = run_cli("--quick", "--seeds", "0", "--device", "cpu", "--out", "-")
        self.assertEqual(result.returncode, 0, result.stderr)

        def reject_constant(token):
            self.fail(f"invalid JSON constant {token}")

        document = json.loads(result.stdout, parse_constant=reject_constant)
        self.assertEqual(document["schema_version"], 1)
        meta = document["meta"]
        self.assertEqual(meta["status"], "smoke")
        self.assertEqual(meta["seeds"], [0])
        self.assertEqual(meta["device"], "cpu")
        self.assertTrue(meta["python_no_bytecode"])
        self.assertEqual(meta["torch_threads"], 1)
        self.assertEqual(meta["torch_interop_threads"], 1)
        self.assertTrue(all(count == "1" for count in meta["blas_environment"].values()))
        self.assertGreater(meta["benchmark_wall_seconds"], 0)
        for label, _, _ in cli.TRACKS:
            self.assertIn(label, document)
            self.assertGreater(meta["track_wall_seconds"][label], 0)
            self.assertTrue(document["gates"][label]["pass"])
            self.assertTrue(document[label]["gates"])
        self.assertTrue(document["gates"]["history_before"]["pass"])
        self.assertTrue(document["gates"]["history_after"]["pass"])
        protocol = document["gates"]["formal_protocol"]
        self.assertFalse(protocol["holdout"]["cryptographically_sealed_from_experiment_author"])
        self.assertEqual(protocol["finetune_models"]["large"]["layers"], 4)
        self.assertEqual(protocol["finetune_models"]["large"]["dim"], 128)
        fine = document["exp_finetune_lowmem"]
        self.assertTrue(fine["gates"]["controller_parameters_frozen"]["passed"])
        fitted = [row for row in fine["formal"]["trials"] if row["method"] == "loss_predictor"]
        self.assertTrue(fitted)
        for row in fitted:
            self.assertEqual(row["controller_sha256_before"], fine["fit"]["controller_sha256"])
            self.assertEqual(row["controller_sha256_after"], fine["fit"]["controller_sha256"])
            self.assertEqual(row["controller_runtime_checks"], row["steps_completed"])
        pre = document["exp_pretrain_lowmem"]
        self.assertGreater(pre["fit"]["wall_seconds"], 0)
        for experiment in pre["formal"].values():
            for case in experiment["cases"]:
                for row in case["runs"].values():
                    self.assertEqual(row["forward_calls_per_step"], [1] * row["train_steps"])
        wide_gate = protocol["pretrain_independent_wide_fixed_wall"]
        self.assertEqual(wide_gate, cli.validate_wide_wall_protocol(pre, [0], quick=True))
        self.assertEqual(wide_gate["positive_checkpoint_count"], 6)
        self.assertEqual(wide_gate["budget_seconds"], 0.25)
        conclusion = document["conclusions"]["pretrain"]
        wide = conclusion["independent_wide_matched_wall"]
        self.assertEqual(set(wide["methods"]), set(pre["methods"]))
        for row in wide["methods"].values():
            result_row = row["by_seed"][0]
            self.assertGreater(result_row["selected_step"], 0)
            self.assertLessEqual(result_row["selected_train_seconds"], 0.25)
            self.assertEqual(result_row["sampling_lag_seconds"], 0.25 - result_row["selected_train_seconds"])
        for group in conclusion["equal_train_seconds_comparisons"].values():
            endpoint = group["strict_duration_endpoint"]
            self.assertEqual(endpoint["available_all_method_seed_count"] + endpoint["unavailable_all_method_seed_count"], 1)
        self.assertTrue(document["unverified_items"])

        broken = deepcopy(pre)
        case = broken["wide_matched_wall"]["cases"][0]
        run = case["runs"]["adamw_fp32"]
        real_step = run["selected_step"]
        run["selected_step"] = 0
        with self.assertRaisesRegex(cli.GateFailure, "did not select the latest actual checkpoint"):
            cli.validate_wide_wall_protocol(broken, [0], quick=True)
        run["selected_step"] = real_step
        run["time_samples"].append({**run["final_validation"], "train_seconds": 0.251})
        with self.assertRaisesRegex(cli.GateFailure, "invalid positive-step evaluation"):
            cli.validate_wide_wall_protocol(broken, [0], quick=True)


class LiveGateTests(unittest.TestCase):
    def test_memory_audit_counts_hidden_shadow_and_rejects_budget(self):
        from research_rl.optim_lab.memory_audit import run_memory_audit_regression

        result = run_memory_audit_regression()
        self.assertEqual(result["status"], "passed", result["gates"])
        clean = result["clean"]
        hidden = result["hidden"]
        self.assertEqual(hidden["actual_optimizer_state_bytes"] - clean["actual_optimizer_state_bytes"], 64 * 64 * 4)
        self.assertTrue(clean["gates"]["memory_budget"]["passed"])
        self.assertFalse(hidden["gates"]["memory_budget"]["passed"])
        self.assertIn("optimizer._secret_cache", hidden["tensor_paths"])

    def test_memory_audit_rejects_registered_closure_factory_and_private_gradients(self):
        from research_rl.optim_lab.memory_audit import run_memory_audit_regression

        report = run_memory_audit_regression()
        clean_bytes = report["clean"]["actual_optimizer_state_bytes"]
        hooks, private = report["registered_hook_regression"], report["private_state_regression"]
        for gate, row, extra_bytes, path_substring in (
            ("registered_hook_clone_rejected", hooks["with_clone"], hooks["clone_bytes"], "<closure cache>"),
            ("defaultdict_factory_clone_rejected", private["with_factory"], private["factory_clone_bytes"], "default_factory"),
            ("private_predictor_gradients_rejected", private["with_gradients"],
             private["private_weight_bytes"] + private["private_gradient_bytes"], ".grad"),
        ):
            with self.subTest(gate=gate):
                self.assertTrue(report["gates"][gate])
                self.assertGreater(extra_bytes, 0)
                self.assertEqual(row["actual_optimizer_state_bytes"] - clean_bytes, extra_bytes)
                self.assertTrue(row["gates"]["complete_scan"]["passed"])
                self.assertFalse(row["gates"]["memory_budget"]["passed"])
                self.assertTrue(any(path_substring in path for path in row["tensor_paths"]))
        self.assertEqual(hooks["after_remove_bytes"], clean_bytes)
        self.assertTrue(any("canonical_gradient" in path for path in private["with_gradients"]["excluded_tensor_paths"]))

    def test_live_finetuning_rejects_batch_order_and_optimizer_lr_mutations(self):
        from research_rl.optim_lab.ft_experiment import run_training_protocol_regression

        report = run_training_protocol_regression()
        self.assertTrue(report["passed"], report)
        clean, reversed_batches = report["clean"], report["reversed_batches"]
        self.assertEqual(clean["status"], "completed")
        self.assertEqual(reversed_batches["status"], "protocol_mismatch")
        self.assertFalse(reversed_batches["batch_order_matches"])
        self.assertEqual(reversed_batches["canonical_batch_order_hash"], clean["canonical_batch_order_hash"])
        self.assertNotEqual(reversed_batches["consumed_batch_order_hash"], clean["consumed_batch_order_hash"])
        self.assertNotEqual(reversed_batches["model_observed_input_order"], clean["model_observed_input_order"])
        altered_lr = report["changed_optimizer_lr"]
        self.assertEqual(altered_lr["status"], "protocol_mismatch")
        self.assertTrue(altered_lr["batch_order_matches"])
        self.assertNotEqual(altered_lr["optimizer_group_lrs_sha256"], altered_lr["canonical_optimizer_group_lrs_sha256"])

    def test_live_predictor_rejects_one_bit_threshold_change_before_update(self):
        from research_rl.optim_lab.ft_experiment import run_training_protocol_regression
        from research_rl.optim_lab.loss_predictor_opt import SHRINK

        report = run_training_protocol_regression()
        clean = report["clean_controller"]
        self.assertEqual(clean["status"], "completed")
        self.assertEqual(clean["before"], clean["after"])
        self.assertEqual(clean["step_scale"], SHRINK)
        self.assertEqual(clean["runtime_checks"], 3)
        broken = report["controller_faults"]["controller_threshold"]
        self.assertEqual(broken["status"], "rejected")
        self.assertEqual(broken["reason"], "Frozen controller parameters changed")
        self.assertEqual(broken["verified_steps_before_rejection"], 0)

    def test_one_bit_changes_installed_frozen_predictor_and_law(self):
        import torch
        from research_rl.optim_lab.loss_predictor_opt import FEATURES, PredictorMomentum, coefficients_sha256
        from research_rl.optim_lab.pretrain_opt import PretrainLowmemOptimizer

        for method in ("predictor", "law"):
            with self.subTest(method=method):
                parameter = torch.nn.Parameter(torch.ones((4, 4)))
                if method == "predictor":
                    optimizer = PredictorMomentum([parameter], 0.001,
                        coefficients=torch.full((2, len(FEATURES) + 1), 0.125), threshold=0.45)
                    digest = lambda: coefficients_sha256(optimizer.coefficients)
                    optimizer.observe_loss(torch.tensor(1.0))
                else:
                    optimizer = PretrainLowmemOptimizer([parameter])
                    digest = optimizer.coefficient_sha256
                expected = digest()
                parameter.grad = torch.ones_like(parameter)
                optimizer.step()
                self.assertTrue(cli.coefficient_freeze_gate(expected, expected, digest()))
                self.assertFalse(optimizer.coefficients.requires_grad)
                optimizer.coefficients.view(torch.int32).reshape(-1)[0].bitwise_xor_(1)
                self.assertFalse(cli.coefficient_freeze_gate(expected, expected, digest()))

    def test_isolation_rejects_fit_formal_and_cross_seed_injections(self):
        from research_rl.optim_lab import lm_tasks

        config = lm_tasks.LMConfig(dim=16, layers=1, heads=2, seq_len=12)
        fit = lm_tasks.make_batches(config, 81001, "test/fit", "iid", steps=2)
        seed_zero = lm_tasks.make_batches(config, 0, "test/formal", "ood", steps=2)
        seed_one = lm_tasks.make_batches(config, 1, "test/formal", "ood", steps=2)
        ledgers = {"fit": fit, "formal_0": seed_zero, "formal_1": seed_one}
        seeds = {"fit": [81001], "formal_0": [0], "formal_1": [1]}
        self.assertTrue(lm_tasks.check_isolation(ledgers, seeds)["passed"])
        for left, right in (("fit", "formal_0"), ("formal_0", "formal_1")):
            source = ledgers[left].records[0]
            target = ledgers[right].records[0]
            corrupt = {
                "record_id": {**ledgers, right: [(source.record_id, target.content_hash), *ledgers[right].records[1:]]},
                "content_hash": {**ledgers, right: [(target.record_id, source.content_hash), *ledgers[right].records[1:]]},
            }
            for field, records in corrupt.items():
                with self.subTest(left=left, right=right, field=field):
                    result = lm_tasks.check_isolation(records, seeds)
                    self.assertFalse(result["passed"])
                    self.assertTrue(any(field in error for error in result["errors"]))
            result = lm_tasks.check_isolation(ledgers, {**seeds, right: [*seeds[right], *seeds[left]]})
            self.assertFalse(result["passed"])
            self.assertTrue(any("seed shared" in error for error in result["errors"]))

        spoofed = replace(seed_zero, batches=fit.batches)
        result = lm_tasks.check_isolation({**ledgers, "formal_0": spoofed}, seeds)
        self.assertFalse(result["passed"])
        self.assertTrue(any("mismatched live contents" in error for error in result["errors"]))

    def test_actual_forward_hook_detects_extra_no_grad_call(self):
        result = cli.observed_forward_regression("cpu")
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["clean"]["forward_calls_per_step"], [1, 1, 1])
        self.assertEqual(result["clean"]["eval_forward_calls"], 4)
        self.assertEqual(result["injected_extra_forward"]["forward_calls_per_step"], [2])

    def test_pretraining_trial_rejects_extra_forward_in_optimizer_update(self):
        import torch
        from torch.nn.modules.module import register_module_forward_pre_hook
        from torch.optim.optimizer import register_optimizer_step_pre_hook
        from research_rl.optim_lab import lm_tasks, pt_experiment as pt

        config = lm_tasks.LMConfig(dim=16, layers=1, heads=2, seq_len=12)
        data = pt.DataLedger(torch.device("cpu")).trial(config, "forward-test", "ood", steps=2, val_steps=2)
        arguments = (data, torch.device("cpu"), "adamw_fp32", 0.001, None)
        clean = pt._run_trial(*arguments)
        self.assertEqual(clean["forward_calls_per_step"], [1, 1])

        holder = {}

        def remember_model(module, _inputs):
            if isinstance(module, lm_tasks.TinyCausalLM):
                holder["model"] = module

        def extra_forward(_optimizer, _args, _kwargs):
            model = holder["model"]
            model.eval()
            try:
                with torch.no_grad():
                    model(data.train[0][0])
            finally:
                model.train()

        with register_module_forward_pre_hook(remember_model), register_optimizer_step_pre_hook(extra_forward):
            broken = pt._run_trial(*arguments)
        self.assertEqual(broken["status"], "forward_budget_exceeded")
        self.assertEqual(broken["forward_calls_per_step"], [2])
        self.assertFalse(broken["forward_audit_passed"])

    def test_actual_shared_model_and_order_reject_mutations(self):
        from research_rl.optim_lab import lm_tasks

        config = lm_tasks.LMConfig(dim=16, layers=1, heads=2, seq_len=12)
        stream = lm_tasks.make_batches(config, 771, "test/shared", "ood", steps=3)
        expected = {"model": lm_tasks.make_model(config, 772), "train_batches": stream}
        self.assertTrue(lm_tasks.check_shared_inputs([expected, dict(expected)])["passed"])
        for field, other in (
            ("initial_state_hash", {**expected, "model": lm_tasks.make_model(config, 773)}),
            ("batch_order_hash", {**expected, "train_batches": tuple(reversed(stream))}),
        ):
            with self.subTest(field=field):
                check = lm_tasks.check_shared_inputs([expected, other])
                self.assertFalse(check["passed"])
                self.assertTrue(any(field in error for error in check["errors"]))

    def test_equal_lr_budget_and_ablation_grid_are_enforced(self):
        pair = ("skeleton", "fitted")
        grid = [0.001, 0.002, 0.004]
        accepted = dict(skeleton=grid, fitted=grid, baseline=[0.002, 0.004, 0.008])
        cli.verify_lr_grids(accepted, identical_pair=pair)
        for broken in ({**accepted, "baseline": grid[:2]}, {**accepted, "fitted": [0.001, 0.002, 0.008]}):
            with self.subTest(broken=broken), self.assertRaises(cli.GateFailure):
                cli.verify_lr_grids(broken, identical_pair=pair)


if __name__ == "__main__":
    unittest.main()
