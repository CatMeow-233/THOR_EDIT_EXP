"""Offline hard-gate and command-line tests for the SE benchmark."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from research_rl.self_edit.audit import METHODS, GateError, editor_gate, verify_flow
from research_rl.self_edit.data import isolated_data, make_batch, split_gate
from research_rl.self_edit import recursive, spatial
from research_rl.self_edit.spatial import (
    hermitian_low_frequency_basis,
    permute_matrix,
    rank_chart_dof,
    rank_chart_matrix,
    restore_matrix,
)


ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "examples" / "se_minimal_benchmark.py"


class EditorGateTests(unittest.TestCase):
    def setUp(self):
        self.initial = torch.tensor([0.0, 1.0])
        self.written = torch.tensor([0.25, 1.0])
        self.written_twice = torch.tensor([0.5, 1.0])

    def test_all_frozen_editors_are_bit_exact_before_and_after(self):
        for method in METHODS[:-1]:
            with self.subTest(method=method):
                result = editor_gate(method, self.initial, self.initial, self.initial.clone(), 2)
                self.assertTrue(result["pass"])
                self.assertEqual(result["editor_param_drift_l2"], 0.0)
                with self.assertRaisesRegex(GateError, "changed the frozen editor"):
                    editor_gate(method, self.initial, self.initial, self.written, 1)
                with self.assertRaisesRegex(GateError, "changed the frozen editor"):
                    editor_gate(method, self.initial, self.written, self.initial, 2)
        signed_zero_change = torch.tensor([-0.0, 1.0])
        self.assertTrue(torch.equal(self.initial, signed_zero_change))
        with self.assertRaisesRegex(GateError, "changed the frozen editor"):
            editor_gate("fixed_editor_seq", self.initial, self.initial, signed_zero_change, 1)

    def test_recursive_edits_move_every_round_and_affect_applied_action(self):
        method = "recursive_self_edit"

        def policy(editor):
            return torch.outer(editor.softmax(dim=0), torch.tensor([0.2, -0.3]))

        first = editor_gate(method, self.initial, self.initial, self.written, 1)
        applied = policy(self.written)
        counterfactual = policy(self.initial)
        second = editor_gate(
            method, self.initial, self.written, self.written_twice, 2, applied, counterfactual,
            next_decision_differences={
                "with_vs_without_write_l2": 0.1,
                "with_vs_initial_controller_l2": 0.2,
                "prior_prediction_vs_actual_l2": 0.0,
            },
        )
        self.assertTrue(first["pass"] and second["pass"])
        self.assertEqual(first["editor_round_drift_l2"], 0.25)
        self.assertIsNone(first["decision_intervention_l2"])
        self.assertAlmostEqual(second["decision_intervention_l2"], (applied - counterfactual).norm().item())
        self.assertEqual(second["editor_param_drift_l2"], 0.5)

    def test_recursive_write_and_intervention_evidence_cannot_be_faked_by_counters(self):
        method = "recursive_self_edit"
        for before, after, round_index in (
            (self.initial, self.initial.clone(), 1),
            (self.written, self.written.clone(), 2),
            (self.written, self.initial, 2),
        ):
            with self.subTest(round_index=round_index, before=before, after=after):
                with self.assertRaisesRegex(GateError, "recursive editor must move"):
                    editor_gate(method, self.initial, before, after, round_index)

        with self.assertRaisesRegex(GateError, "first round must start"):
            editor_gate(method, self.initial, self.written, self.written_twice, 1)
        with self.assertRaisesRegex(GateError, "start with a drifted editor"):
            editor_gate(method, self.initial, self.initial, self.written, 2)
        with self.assertRaisesRegex(GateError, "both applied and initial-editor decision deltas"):
            editor_gate(method, self.initial, self.written, self.written_twice, 2)
        action = torch.ones(2, 2)
        with self.assertRaisesRegex(GateError, "did not change the applied decision"):
            editor_gate(method, self.initial, self.written, self.written_twice, 2, action, action.clone())
        with self.assertRaisesRegex(GateError, "previous round's drifted-editor replay"):
            editor_gate(
                method, self.initial, self.written, self.written_twice, 2, action, action * 2,
                next_decision_differences={
                    "with_vs_without_write_l2": 0.1,
                    "with_vs_initial_controller_l2": 0.2,
                    "prior_prediction_vs_actual_l2": 0.5,
                },
            )

    def test_all_named_parameters_are_checked(self):
        initial = {"routing": self.initial, "writer": torch.arange(4.0).view(2, 2)}
        frozen = {name: value.clone() for name, value in initial.items()}
        self.assertTrue(editor_gate("no_edit", initial, frozen, frozen, 1)["pass"])
        frozen["writer"][0, 0] += 1
        with self.assertRaisesRegex(GateError, "changed the frozen editor"):
            editor_gate("no_edit", initial, initial, frozen, 1)
        with self.assertRaisesRegex(GateError, "parameter names differ"):
            editor_gate("no_edit", initial, initial, {"routing": self.initial}, 1)
        with self.assertRaisesRegex(GateError, "non-finite"):
            editor_gate("no_edit", self.initial, self.initial, torch.full_like(self.initial, float("nan")), 1)


class ScoringFlowTests(unittest.TestCase):
    def setUp(self):
        frozen_digest = hashlib.sha256(b"serialized snapshots and scoring plan").hexdigest()
        evaluation_digest = hashlib.sha256(b"ledger of evaluation IDs and contents").hexdigest()
        self.evidence = {
            "training_pid": 100,
            "evaluation_pid": 200,
            "training_exited_ns": 10,
            "frozen_ns": 20,
            "evaluation_started_ns": 30,
            "evaluation_input_digest": evaluation_digest,
            "frozen_digest": frozen_digest,
            "evaluation_snapshot_digest": frozen_digest,
            "evaluation_input_at_ns": 40,
            "scoring_started_ns": 50,
            "scoring_completed_ns": 60,
            "scored_input_digest": evaluation_digest,
        }

    def test_verified_score_uses_frozen_plan_and_audited_inputs(self):
        result = verify_flow(**self.evidence)
        self.assertTrue(result["pass"])
        for key, value in self.evidence.items():
            self.assertEqual(result[key], value)

    def test_scoring_cannot_run_in_training_process_or_out_of_order(self):
        for name, value, reason in (
            ("evaluation_pid", 100, "separate processes"),
            ("training_exited_ns", 21, "training_exited_ns before frozen_ns"),
            ("evaluation_started_ns", 20, "frozen_ns before evaluation_started_ns"),
            ("evaluation_input_at_ns", 29, "evaluation_started_ns before evaluation_input_at_ns"),
            ("scoring_started_ns", 39, "evaluation_input_at_ns before scoring_started_ns"),
            ("scoring_completed_ns", 49, "scoring_started_ns before scoring_completed_ns"),
        ):
            with self.subTest(event=name), self.assertRaisesRegex(GateError, reason):
                verify_flow(**(self.evidence | {name: value}))

    def test_changed_snapshot_plan_or_input_digest_is_rejected(self):
        for field, replacement, reason in (
            ("evaluation_snapshot_digest", b"different weight snapshot", "snapshot or plan"),
            ("evaluation_snapshot_digest", b"different scoring plan", "snapshot or plan"),
            ("scored_input_digest", b"different scoring input", "audited evaluation input"),
        ):
            with self.subTest(replacement=replacement), self.assertRaisesRegex(GateError, reason):
                verify_flow(**(self.evidence | {field: hashlib.sha256(replacement).hexdigest()}))
        with self.assertRaisesRegex(GateError, "SHA-256 hex digest"):
            verify_flow(**(self.evidence | {"frozen_digest": ""}))
        snapshot_digest = self.evidence["frozen_digest"]
        with self.assertRaisesRegex(GateError, "require distinct digests"):
            verify_flow(**(self.evidence | {
                "evaluation_input_digest": snapshot_digest, "scored_input_digest": snapshot_digest,
            }))


class DataIsolationTests(unittest.TestCase):
    @staticmethod
    def batch(split):
        return make_batch(0, "isolation_test", split, 3, "cpu", 4, 8)

    def test_scopes_prevent_both_directions_of_access(self):
        with self.assertRaises(PermissionError):
            self.batch("support")
        with isolated_data("support") as trainer:
            support = self.batch("support")
            with self.assertRaises(PermissionError):
                self.batch("evaluation")
            with self.assertRaises(PermissionError), isolated_data("evaluation"):
                pass
            self.assertEqual(trainer.blocked_reads, 2)
            self.assertIsNone(trainer.evaluation_secret)
        with isolated_data("evaluation", b"s" * 32) as scorer:
            evaluation = self.batch("evaluation")
            with self.assertRaises(PermissionError):
                self.batch("support")
            with self.assertRaises(PermissionError), isolated_data("support"):
                pass
            self.assertEqual(scorer.blocked_reads, 2)
        self.assertTrue(split_gate(trainer.records, scorer.records)["pass"])
        self.assertFalse(set(support.ids) & set(evaluation.ids))
        self.assertFalse(torch.equal(support.x, evaluation.x))
        with self.assertRaises(PermissionError), isolated_data("support", b"s" * 32):
            pass

    def test_manifest_rejects_shared_ids_even_with_changed_contents(self):
        support_id = "test/0/support/3/0"
        evaluation_id = "test/0/evaluation/3/0"
        for leaked_id in (support_id, evaluation_id):
            with self.subTest(leaked_id=leaked_id):
                gate = split_gate({leaked_id: "support-content"}, {leaked_id: "evaluation-content"})
                self.assertFalse(gate["pass"])
                self.assertEqual(gate["id_overlap"], 1)
                self.assertEqual(gate["content_overlap"], 0)

    def test_manifest_rejects_same_contents_under_different_ids(self):
        support_id = "test/0/support/3/0"
        evaluation_id = "test/0/evaluation/3/0"
        for leaked_content in (b"from support", b"from evaluation"):
            with self.subTest(leaked_content=leaked_content):
                content_digest = hashlib.sha256(leaked_content).hexdigest()
                gate = split_gate({support_id: content_digest}, {evaluation_id: content_digest})
                self.assertFalse(gate["pass"])
                self.assertEqual(gate["id_overlap"], 0)
                self.assertEqual(gate["content_overlap"], 1)
        self.assertFalse(split_gate({evaluation_id: "a"}, {support_id: "b"})["pass"])
        self.assertFalse(split_gate({}, {evaluation_id: "x"})["pass"])


class SpatialParameterizationTests(unittest.TestCase):
    def test_rank_chart_has_gauge_free_dimension_and_realized_rank(self):
        rows, columns, rank = 6, 5, 2
        lower = torch.arange((rows - rank) * rank, dtype=torch.float64).reshape(rows - rank, rank) / 10
        pivot = torch.tensor([[0.2, -0.4], [0.3, 0.1]], dtype=torch.float64)
        right = torch.arange(rank * (columns - rank), dtype=torch.float64).reshape(rank, columns - rank) / 9
        matrix = rank_chart_matrix(lower, pivot, right)
        self.assertEqual(matrix.shape, (rows, columns))
        self.assertEqual(rank_chart_dof(rows, columns, rank), lower.numel() + pivot.numel() + right.numel())
        self.assertEqual(torch.linalg.matrix_rank(matrix).item(), rank)
        self.assertNotEqual(torch.linalg.det(matrix[:rank, :rank]).item(), 0.0)

    def test_signed_rank_one_chart_accepts_both_pivot_signs(self):
        lower = torch.tensor([[0.5], [-1.0]])
        right = torch.tensor([[0.2, 0.5]])
        for pivot in (-1.0, 1.0):
            matrix = rank_chart_matrix(lower, torch.tensor([[pivot]]), right)
            self.assertEqual(matrix[0, 0].item(), pivot)
            self.assertEqual(torch.linalg.matrix_rank(matrix).item(), 1)

    def test_lora_factor_jacobian_loses_one_gauge_and_one_radial_dimension(self):
        a = torch.linspace(-0.2, 0.8, 16, dtype=torch.float64)
        b = torch.linspace(0.5, -0.7, 16, dtype=torch.float64)
        axes = torch.eye(16, dtype=torch.float64)
        jacobian = torch.stack([
            *(torch.outer(direction, a).flatten() for direction in axes),
            *(torch.outer(b, direction).flatten() for direction in axes),
        ], dim=1)
        gauge_direction = torch.cat((b, -a))
        torch.testing.assert_close(jacobian @ gauge_direction, torch.zeros(256, dtype=a.dtype), atol=1e-14, rtol=0)
        self.assertEqual(jacobian.shape[1], 32)
        self.assertEqual(torch.linalg.matrix_rank(jacobian).item(), 31)
        delta = torch.outer(b, a).flatten()
        radial = delta / delta.norm()
        shell_jacobian = jacobian - radial[:, None] * (radial @ jacobian)
        self.assertEqual(torch.linalg.matrix_rank(shell_jacobian).item(), 30)

    def test_real_fourier_basis_has_requested_rank_for_odd_and_even_grids(self):
        for rows, columns, dof in ((3, 3, 1), (3, 3, 4), (4, 4, 7), (4, 4, 14), (4, 4, 16)):
            with self.subTest(rows=rows, columns=columns, dof=dof):
                basis = hermitian_low_frequency_basis(rows, columns, dof)
                self.assertEqual(basis.shape, (rows * columns, dof))
                self.assertEqual(torch.linalg.matrix_rank(basis).item(), dof)
                torch.testing.assert_close(basis.T @ basis, torch.eye(dof), atol=1e-6, rtol=0)

    def test_spatial_permutation_round_trips_both_axes(self):
        matrix = torch.arange(12).reshape(3, 4)
        rows = torch.tensor([1, 2, 0])
        columns = torch.tensor([2, 0, 3, 1])
        permuted = permute_matrix(matrix, rows, columns)
        self.assertEqual(permuted[0, 0].item(), matrix[1, 2].item())
        torch.testing.assert_close(restore_matrix(permuted, rows, columns), matrix)


class SpatialGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with isolated_data("support"):
            cls.snapshots, _, _ = spatial.plan_bc(0, "cpu")
        cls.dof = rank_chart_dof(spatial.WIDTH, spatial.WIDTH, spatial.RANK)
        cls.bases = spatial._edit_bases(0, cls.dof)
        cls.permutation = spatial._permutation(0)

    def budget(self, snapshots=None, bases=None):
        return spatial.dof_norm_gate(
            self.snapshots if snapshots is None else snapshots,
            bases=self.bases if bases is None else bases,
            permutation=self.permutation,
        )

    @staticmethod
    def model(width):
        generator = torch.Generator().manual_seed(310)
        return spatial.SpatialModel(
            torch.randn(width, width, generator=generator) / width,
            torch.randn(width, generator=generator),
            torch.randn(width, width, generator=generator) / width,
            torch.randn(width, generator=generator),
            torch.randn(width, generator=generator),
        )

    def test_budget_gate_rejects_wrong_dof_or_applied_norm(self):
        baseline = self.budget()
        self.assertTrue(baseline["pass"])
        self.assertEqual(baseline["methods"]["no_edit"]["actual_delta_norm"], 0.0)

        method = "fourier_lowfreq"
        original = self.snapshots[method]
        wrong_dof = replace(original, cost=original.cost | {"parameter_dof": self.dof + 1})
        wrong_norm = replace(original, delta=original.delta * 1.01)
        for case, modification in (("dof", wrong_dof), ("norm", wrong_norm)):
            with self.subTest(case=case):
                gate = self.budget(self.snapshots | {method: modification})
                self.assertFalse(gate["pass"])
                self.assertFalse(gate["methods"][method]["pass"])
                self.assertTrue(gate["methods"]["fourier_random_freq"]["pass"])

        basis = self.bases[method].clone()
        basis[:, -1] = basis[:, 0]
        gate = self.budget(bases=self.bases | {method: basis})
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["methods"][method]["basis_rank"], self.dof - 1)

        canceled_model = replace(original.model, weight=torch.full_like(original.model.weight, 1e10))
        canceled = replace(original, model=canceled_model)
        gate = self.budget(self.snapshots | {method: canceled})["methods"][method]
        self.assertAlmostEqual(gate["proposed_delta_norm"], spatial.NORM_RADIUS, places=5)
        self.assertEqual(gate["actual_delta_norm"], 0.0)
        self.assertFalse(gate["pass"])

    def test_matching_norm_and_claimed_dof_do_not_hide_a_fourier_span_violation(self):
        for method in ("fourier_lowfreq", "fourier_random_freq", "fourier_lowfreq_permuted"):
            with self.subTest(method=method):
                original = self.snapshots[method]
                pixel = torch.zeros_like(original.delta)
                pixel[0, 0] = spatial.NORM_RADIUS
                gate = self.budget(self.snapshots | {method: replace(original, delta=pixel)})["methods"][method]
                self.assertEqual(gate["dof"], gate["basis_rank"])
                self.assertAlmostEqual(gate["actual_delta_norm"], spatial.NORM_RADIUS, places=5)
                self.assertGreater(gate["subspace_residual_l2"], 1.0)
                self.assertFalse(gate["pass"])

    def test_verifier_rejects_any_changed_base_before_loading_evaluation_data(self):
        with isolated_data("evaluation", b"e" * 32), patch.object(spatial, "make_batch") as make_samples:
            for method, snapshot in self.snapshots.items():
                with self.subTest(method=method):
                    base = replace(snapshot.model, weight=-snapshot.model.weight)
                    tampered = self.snapshots | {method: replace(snapshot, model=base)}
                    with self.assertRaisesRegex(GateError, f"independent base mismatch for {method}"):
                        spatial.score_bc(0, tampered, "cpu")
            make_samples.assert_not_called()

    def test_se_a_verifier_rejects_changed_initial_weight_and_no_edit_snapshot(self):
        base = recursive.Problem(0, "cpu").initial_weight
        unedited = {"round": 1, "weight": base}
        snapshots = {"initial_weight": base, "methods": {"no_edit": [unedited]}}
        with isolated_data("evaluation", b"e" * 32), patch.object(recursive, "make_batch") as make_samples:
            with self.assertRaisesRegex(GateError, "independent base mismatch for initial_weight"):
                recursive.score_a(0, snapshots | {"initial_weight": -base}, "cpu")
            with self.assertRaisesRegex(GateError, "independent base mismatch for no_edit/round_1"):
                recursive.score_a(0, snapshots | {"methods": {"no_edit": [unedited | {"weight": -base}]}}, "cpu")
            make_samples.assert_not_called()

    def test_permutation_gate_rejects_omitting_an_adjacent_bias(self):
        model = self.model(4)
        inputs = torch.eye(4)
        rows, columns = torch.tensor([1, 3, 0, 2]), torch.tensor([2, 0, 3, 1])
        delta = torch.arange(16.0).view(4, 4) / 20
        correct = spatial.permutation_gate(model, inputs, rows, columns, delta)
        self.assertTrue(correct["pass"])
        self.assertLess(correct["base_forward_max_abs"], 1e-5)
        self.assertLess(correct["edited_forward_max_abs"], 1e-5)
        permuted = spatial.permute_model(model, rows, columns)
        with patch.object(spatial, "permute_model", return_value=replace(permuted, bias=model.bias)):
            corrupted = spatial.permutation_gate(model, inputs, rows, columns, delta)
        self.assertFalse(corrupted["pass"])
        self.assertGreater(corrupted["base_forward_max_abs"], 1e-5)


class BenchmarkCLITests(unittest.TestCase):
    @staticmethod
    def run_benchmark(out, prefix=(), extra=()):
        return subprocess.run(
            [sys.executable, "-B", *prefix, str(CLI), "--seeds", "0", "--rounds", "2", "--device", "cpu",
             "--skip-real-weights", "--out", str(out), *extra],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def test_real_cli_runs_both_suites_with_hard_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            process = self.run_benchmark(output)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            with output.open() as result_file:
                report = json.load(result_file, parse_constant=self.reject_nonfinite)
        self.assertTrue({"meta", "gates", "exp_se_a", "exp_se_bc", "conclusions"} <= report.keys())
        self.assertEqual(report["meta"]["seeds"], [0])
        self.assertEqual(report["meta"]["rounds"], 2)
        self.assertEqual(report["meta"]["device"], "cpu")
        self.assertTrue(report["gates"]["all_pass"])
        checks = report["gates"]["checks"]
        self.assertTrue(checks)
        self.assertTrue(all(gate["pass"] for gate in checks.values()))
        self.assertTrue(checks["split_disjointness"]["pass"])
        self.assertTrue(checks["split_permissions"]["support_to_evaluation_denied"])
        self.assertTrue(checks["split_permissions"]["evaluation_to_support_denied"])
        flow = checks["scoring_data_flow"]
        self.assertNotEqual(flow["training_pid"], flow["evaluation_pid"])
        self.assertLess(flow["training_exited_ns"], flow["frozen_ns"])
        self.assertLess(flow["frozen_ns"], flow["evaluation_input_at_ns"])
        self.assertLess(flow["evaluation_input_at_ns"], flow["scoring_started_ns"])
        self.assertEqual(flow["frozen_digest"], flow["evaluation_snapshot_digest"])
        self.assertEqual(flow["evaluation_input_digest"], flow["scored_input_digest"])
        self.assertNotEqual(flow["frozen_digest"], flow["evaluation_input_digest"])
        self.assertEqual(set(report["exp_se_a"]["methods"]), set(METHODS))
        self.assertEqual(set(report["exp_se_bc"]["methods_summary"]), set(spatial.METHODS))
        self.assertIsInstance(report["conclusions"], list)
        self.assertIn("recursive_minus_fixed_last_round", report["conclusion_metrics"])
        self.assertEqual(report["meta"]["evaluation_mode"], "fresh")
        self.assertTrue(checks["se_a/0/verifier_base"]["pass"])
        self.assertEqual(set(checks["se_bc/0/verifier_base"]["snapshots"]), set(spatial.METHODS))
        self.assertEqual(checks["se_bc/0/low_rank_common_initialization"]["difference_max_abs"], 0.0)
        for method, summary in report["exp_se_bc"]["methods_summary"].items():
            with self.subTest(method=method):
                expected_dof = 0 if method == "no_edit" else 31
                self.assertEqual(summary["dof"], {"mean": expected_dof, "std": 0.0, "n": 1})
                self.assertAlmostEqual(summary["actual_delta_norm"]["mean"], 0.0 if method == "no_edit" else 2.5, places=5)
                flags = report["meta"]["backprop_flags"]["se_bc"][method]
                self.assertEqual(flags["base_model_backprop"], method == "low_rank_grad")
                self.assertFalse(flags["base_weights_require_grad"] or flags["outer_policy_backprop"])
        methods = report["exp_se_a"]["seed_runs"][0]["methods"]
        for method in METHODS:
            with self.subTest(method=method):
                rows = methods[method]
                self.assertEqual([row["round"] for row in rows], [1, 2])
                self.assertIsNone(rows[0]["past_edit_retention"])
                self.assertIsNotNone(rows[1]["past_edit_retention"])
                for row in rows:
                    if method == "recursive_self_edit":
                        self.assertGreater(row["editor_param_drift_l2"], 0.0)
                    else:
                        self.assertEqual(row["editor_param_drift_l2"], 0.0)
        self.assertGreater(checks["se_a/0/recursive_self_edit/round_2"]["decision_intervention_l2"], 0.0)

    @staticmethod
    def reject_nonfinite(value):
        raise ValueError(f"non-finite JSON value: {value}")

    def test_replay_key_reaches_only_the_verifier_after_training_and_freeze(self):
        key = "f3" * 32
        injection = """
import hashlib
import os
import runpy
import subprocess
import sys

key = sys.argv[sys.argv.index('--evaluation-replay-key') + 1]
os.environ['SE_TEST_EXPORTED_KEY'] = 'prefix:' + key
run = subprocess.run
training_finished = False
def audited_run(command, *args, **kwargs):
    global training_finished
    if '__train' in command:
        assert all(key not in arg for arg in command)
        assert all(key not in value for value in kwargs['env'].values())
        result = run(command, *args, **kwargs)
        training_finished = result.returncode == 0
        return result
    if '__evaluate' in command:
        assert training_finished and command[-1] == key
        assert command[-2] == hashlib.sha256(kwargs['input']).hexdigest()
    return run(command, *args, **kwargs)

subprocess.run = audited_run
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            process = self.run_benchmark(output, ("-c", injection), ("--evaluation-replay-key", key))
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            report = json.loads(output.read_text(), parse_constant=self.reject_nonfinite)
        self.assertEqual(report["meta"]["evaluation_mode"], "replay")
        self.assertEqual(report["meta"]["evaluation_replay_key_hex"], key)

    def test_cli_exits_nonzero_when_the_scoring_gate_rejects_a_snapshot(self):
        # Flip a byte between the CLI's training and scoring subprocesses.
        injection = """
import runpy
import subprocess
import sys

run = subprocess.run
def run_with_tampering(command, *args, **kwargs):
    if '__evaluate' in command:
        payload = bytearray(kwargs['input'])
        payload[len(payload) // 2] ^= 1
        kwargs['input'] = bytes(payload)
    return run(command, *args, **kwargs)

subprocess.run = run_with_tampering
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            process = self.run_benchmark(output, ("-c", injection))
            self.assertNotEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertIn("different frozen snapshot", process.stdout + process.stderr)
            self.assertFalse(output.exists())

    def test_cli_rejects_a_corrupted_base_even_when_the_snapshot_seal_is_valid(self):
        injection = """
from dataclasses import replace
import io
import runpy
import subprocess
import sys

import torch

from research_rl.self_edit.spatial import SpatialModel, SpatialSnapshot

run = subprocess.run
def run_with_tampering(command, *args, **kwargs):
    result = run(command, *args, **kwargs)
    if '__train' in command and result.returncode == 0:
        with torch.serialization.safe_globals([SpatialModel, SpatialSnapshot]):
            payload = torch.load(io.BytesIO(result.stdout), weights_only=True)
        baseline = payload['bc'][0]['no_edit']
        changed_model = replace(baseline.model, weight=-baseline.model.weight)
        payload['bc'][0]['no_edit'] = replace(baseline, model=changed_model)
        stream = io.BytesIO()
        torch.save(payload, stream)
        result.stdout = stream.getvalue()
    return result

subprocess.run = run_with_tampering
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            process = self.run_benchmark(output, ("-c", injection))
            self.assertNotEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertIn("independent base mismatch for no_edit", process.stdout + process.stderr)
            self.assertFalse(output.exists())

    def test_cli_reports_early_evaluation_as_a_failed_flow_gate(self):
        injection = """
import runpy
import sys
from research_rl.self_edit import audit

verify_flow = audit.verify_flow
def verify_with_early_evaluation(**evidence):
    evidence['evaluation_input_at_ns'] = evidence['frozen_ns'] - 1
    return verify_flow(**evidence)

audit.verify_flow = verify_with_early_evaluation
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            process = self.run_benchmark(output, ("-c", injection))
            self.assertNotEqual(process.returncode, 0, process.stdout + process.stderr)
            with output.open() as result_file:
                report = json.load(result_file, parse_constant=self.reject_nonfinite)
        self.assertFalse(report["gates"]["all_pass"])
        gate = report["gates"]["checks"]["scoring_data_flow"]
        self.assertFalse(gate["pass"])
        self.assertIn("evaluation_started_ns before evaluation_input_at_ns", gate["reason"])


if __name__ == "__main__":
    unittest.main()
