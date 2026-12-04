"""Fault injection and smoke checks for the Echo Replay production paths."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from examples import echo_replay_benchmark as cli
from research_rl.echo_replay import hel_dynamics as hel
from research_rl.echo_replay import precision_separation as precision
from research_rl.echo_replay import replay_ssm as replay
from research_rl.echo_replay.guards import AuditViolation


def _hel_case():
    rng = torch.Generator().manual_seed(14)

    def normal(*shape):
        return 0.3 * torch.randn(shape, dtype=torch.float64, generator=rng)

    parameter = hel.Parameters(normal(4, 4), normal(4), normal(4, 3), normal(6, 4), normal(6))
    for tensor in parameter.tensors():
        tensor.requires_grad_()
    return parameter, normal(2, 4), normal(2, 4), normal(18, 2, 3), torch.tensor([[0, 1], [1, 2]])


class HelProductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_phase_one_and_two_reject_reverse_ad_even_on_caught_attempts(self):
        for phase in (1, 2):
            for operation in ("Tensor.backward", "torch.autograd.backward", "torch.autograd.grad",
                              "Tensor.grad assignment"):
                parameters, *inputs = _hel_case()
                source = parameters.w_raw
                loss = source.square().sum()
                attacks = {
                    "Tensor.backward": lambda: loss.backward(),
                    "torch.autograd.backward": lambda: torch.autograd.backward(loss),
                    "torch.autograd.grad": lambda: torch.autograd.grad(loss, source),
                    "Tensor.grad assignment": lambda: setattr(source, "grad", torch.ones_like(source)),
                }
                attempted = []

                def hook(observed_phase, step, _x, _v):
                    if observed_phase == phase and step == 0:
                        attempted.append(observed_phase)
                        try:
                            attacks[operation]()
                        except AuditViolation:
                            pass

                with self.subTest(phase=phase, operation=operation):
                    with self.assertRaisesRegex(AuditViolation, operation.replace(".", r"\.")):
                        hel.hel_gradient(parameters, *inputs, hel.Dynamics(), epsilon=1e-3,
                                         estimator="one_sided", step_hook=hook)
                    self.assertEqual(attempted, [phase])
                    self.assertIsNone(source.grad)
                    self.assertTrue(torch.is_grad_enabled())

    def test_direct_grad_residue_on_production_parameter_is_rejected(self):
        parameters, *inputs = _hel_case()
        source = parameters.w_raw
        descriptor = torch._C.TensorBase.grad

        def hook(phase, step, _x, _v):
            if phase == 2 and step == 0:
                descriptor.__set__(source, torch.ones_like(source))

        try:
            with self.assertRaisesRegex(AuditViolation, "tracked gradient state changed"):
                hel.hel_gradient(parameters, *inputs, hel.Dynamics(), epsilon=1e-3,
                                 estimator="one_sided", step_hook=hook)
        finally:
            descriptor.__set__(source, None)

    def test_both_phases_reject_live_trajectory_and_cloned_storage(self):
        for phase in (1, 2):
            for clone in (False, True):
                retained = []

                def hook(observed_phase, _step, x, v):
                    if phase == observed_phase:
                        retained.append((x.clone(), v.clone()) if clone else (x, v))

                with self.subTest(phase=phase, cloned=clone):
                    with self.assertRaisesRegex(RuntimeError, rf"Phase {phase}.*retained trajectory"):
                        hel.hel_gradient(*_hel_case(), hel.Dynamics(), epsilon=1e-3,
                                         estimator="one_sided", step_hook=hook)
                    self.assertTrue(retained)

    def test_verlet_round_trip_and_two_broken_dynamics(self):
        parameters, x0, v0, inputs, _targets = _hel_case()
        for kind in ("verlet", "damped", "euler"):
            with self.subTest(kind=kind):
                restored_x, restored_v = hel.free_echo(parameters, x0, v0, inputs, hel.Dynamics(kind=kind))
                error = float(max((restored_x - x0).abs().max(), (restored_v + v0).abs().max()))
                if kind == "verlet":
                    self.assertLess(error, 1e-12)
                else:
                    self.assertGreater(error, 1e-3)


class ReplayProductionTests(unittest.TestCase):
    def test_zero_and_consecutive_tiny_alpha_match_independent_recurrence(self):
        for dtype in (np.float32, np.float64):
            for alphas in ((0.8, 0.0, 0.9, 0.2, 0.0, 0.7, 0.0, 0.3, 0.5), (1e-4,) * 9):
                with self.subTest(dtype=dtype, alphas=alphas):
                    initial = np.array([[[[1.0, -3.0]]]], dtype=dtype)
                    engine = replay.ReplaySSM(initial, capacity=4)
                    expected = [1.0, -3.0]
                    for index, scalar in enumerate(alphas):
                        alpha = np.array([[scalar]], dtype=dtype)
                        key = np.array([[[0.25, -1.0 - index]]], dtype=dtype)
                        value = np.array([[[index / 4.0 - 1]]], dtype=dtype)
                        query = np.array([[[2.0, 0.5]]], dtype=dtype)
                        expected = [scalar * previous + float(value[0, 0, 0]) * float(k)
                                    for previous, k in zip(expected, key.ravel(), strict=True)]
                        result = engine.step(alpha, key, value, query)
                        np.testing.assert_allclose(result, 2 * expected[0] + 0.5 * expected[1], rtol=3e-6, atol=3e-6)
                    np.testing.assert_allclose(engine.materialize_state().ravel(), expected, rtol=3e-6, atol=3e-6)
                    self.assertEqual(engine.traffic_report()["state_write_events"], 2)

    def test_corrupted_rollback_is_caught_by_production_branch_audit(self):
        class CorruptedRollback(replay.ReplaySSM):
            def rollback(self, keep):
                super().rollback(keep)
                if keep > 0:
                    self._keys[self._count - 1].fill(0)

        valid = replay.audit_rollback(seed=0)
        invalid = replay.audit_rollback(seed=0, replay_factory=CorruptedRollback)
        self.assertTrue(valid["passed"])
        self.assertTrue(all(invalid["checks"].values()))
        self.assertFalse(invalid["passed"])
        self.assertFalse(invalid["states"]["passed"])


class PrecisionProductionTests(unittest.TestCase):
    def test_real_checkpoint_path_rejects_fp16_substituting_for_fp4(self):
        encode = precision._encode

        def substitute(value, format_, draws):
            return encode(value, precision._FP16 if format_ == precision._FP4 else format_, draws)

        episode = precision._episode(0, 0).prefix(24)
        method = precision._METHODS["fp4_read_fp16_state_rtn"]
        precision._run_method(episode, method, 0, 0, 8)
        with patch.object(precision, "_encode", side_effect=substitute):
            with self.assertRaisesRegex(RuntimeError, "expected physical fp4"):
                precision._run_method(episode, method, 0, 0, 8)

    def test_real_checkpoint_path_rejects_nearest_rounding_disguised_as_sr(self):
        encode = precision._encode
        episode = precision._episode(0, 0).prefix(24)
        method = precision._METHODS["fp4_read_fp16_state_sr"]
        precision._run_method(episode, method, 0, 0, 8)
        with patch.object(precision, "_encode", side_effect=lambda value, format_, _: encode(value, format_, None)):
            with self.assertRaisesRegex(RuntimeError, "violate stochastic rounding"):
                precision._run_method(episode, method, 0, 0, 8)


class OutputProtectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        history = {}
        for name in cli.HISTORICAL_SHA256:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            content = name.encode()
            target.write_bytes(content)
            history[name] = hashlib.sha256(content).hexdigest()
        self.enterContext(patch.object(cli, "ROOT", self.root))
        self.enterContext(patch.object(cli, "HISTORICAL_SHA256", history))
        self.lottery = self.root / cli.LOTTERY_OUTPUT
        self.before = cli.history_snapshot("fixture setup")

    def _assert_rejected_before_computation(self, path, regex="protected result"):
        with patch.object(cli, "run_benchmark") as run, redirect_stderr(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as error:
                cli.main(["--quick", "--out", str(path)])
        self.assertEqual(error.exception.code, 1)
        self.assertRegex(output.getvalue(), regex)
        run.assert_not_called()

    def test_all_ten_history_paths_and_missing_lottery_rejected_before_computation(self):
        for name in (*cli.HISTORICAL_SHA256, cli.LOTTERY_OUTPUT):
            with self.subTest(name=name):
                self._assert_rejected_before_computation(os.path.relpath(self.root / name))
        if sys.platform == "darwin":
            self._assert_rejected_before_computation(self.root / "runs/Lottery_Ternary/Results.json")
        self.assertFalse(self.lottery.parent.exists())
        self.assertEqual(cli.history_snapshot("fixture end"), self.before)

    def test_existing_lottery_and_history_reject_soft_and_hard_links_without_hashing_lottery(self):
        self.lottery.parent.mkdir(parents=True)
        self.lottery.write_bytes(b"independently updated")
        history = self.root / next(iter(cli.HISTORICAL_SHA256))
        for index, target in enumerate((self.lottery, history)):
            leaf, parent, hard = (self.root / f"{kind}{index}" for kind in ("leaf", "parent", "hard"))
            leaf.symlink_to(target)
            parent.symlink_to(target.parent, target_is_directory=True)
            hard.hardlink_to(target)
            for alias in (leaf, parent / target.name, hard):
                with self.subTest(alias=alias):
                    self._assert_rejected_before_computation(os.path.relpath(alias))
        with patch.object(Path, "open", autospec=True, side_effect=AssertionError("opened protected content")):
            self._assert_rejected_before_computation(self.lottery)
        self.assertEqual(cli.history_snapshot("fixture end"), self.before)

    def test_quick_rejects_official_path_even_via_hard_link(self):
        official = self.root / cli.FORMAL_OUTPUT
        self._assert_rejected_before_computation(official, "official result requires")
        official.parent.mkdir(parents=True)
        official.write_bytes(b"formal")
        alias = self.root / "official-alias"
        alias.hardlink_to(official)
        self._assert_rejected_before_computation(alias, "official result requires")
        self.assertEqual(official.read_bytes(), b"formal")

    def test_final_check_rejects_lottery_link_created_during_staging(self):
        self.lottery.parent.mkdir(parents=True)
        self.lottery.write_bytes(b"independent")
        destination = self.root / "target.json"
        resolved = cli.validate_output(destination, formal=False)
        render = cli._render

        def replace_link(report):
            destination.hardlink_to(self.lottery)
            return render(report)

        with patch.object(cli, "_render", side_effect=replace_link):
            with self.assertRaisesRegex(cli.ProtocolError, "protected result"):
                cli._publish(destination, resolved, {"gates": {}, "wall_clock": {}}, self.before,
                             formal=False, started=cli.perf_counter())
        self.assertTrue(destination.samefile(self.lottery))
        self.assertEqual(self.lottery.read_bytes(), b"independent")
        self.assertEqual(list(self.root.glob(".target.json.*.tmp")), [])

    def test_exact_history_bytes_checked_at_precommit(self):
        changed = self.root / next(iter(cli.HISTORICAL_SHA256))
        changed.write_bytes(b"changed after start")
        destination = self.root / "target.json"
        destination.write_bytes(b"original result")
        with self.assertRaisesRegex(cli.ProtocolError, "SHA-256 changed after computation"):
            cli._publish(destination, destination, {"gates": {}, "wall_clock": {}}, self.before,
                         formal=False, started=cli.perf_counter())
        self.assertEqual(destination.read_bytes(), b"original result")
        self.assertEqual(list(self.root.glob(".target.json.*.tmp")), [])

    def test_quick_default_writes_stdout_and_strict_failure_never_commits(self):
        def fake_run(*_args, **_kwargs):
            return {"gates": {}, "wall_clock": {}, "meta": {}}

        with patch.object(cli, "run_benchmark", side_effect=fake_run), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["--quick"]), 0)
        self.assertTrue(json.loads(output.getvalue())["gates"]["historical_results"]["pass"])
        self.assertFalse((self.root / cli.FORMAL_OUTPUT).exists())
        destination = self.root / "target.json"
        destination.write_bytes(b"original result")
        with self.assertRaisesRegex(ValueError, "Out of range float"):
            cli._publish(destination, destination, {"gates": {}, "wall_clock": {}, "metric": float("inf")},
                         self.before, formal=False, started=cli.perf_counter())
        self.assertEqual(destination.read_bytes(), b"original result")


class CliSmokeTests(unittest.TestCase):
    def test_null_numeric_metrics_report_specific_diagnostics(self):
        data = {
            "grad": {"cosine": None, "hel_l2": 0.0, "bptt_l2": 2.0},
            "state": {"max_relative_error": None, "actual_nan": 1},
            "optional": {"state_bytes_limit": None},
        }
        self.assertEqual(list(cli._numeric_diagnostics(data, "trial")), [
            {"field": "trial.grad.cosine", "reason": "zero gradient norm"},
            {"field": "trial.state.max_relative_error", "reason": "non-finite comparison operands"},
        ])

    def test_quick_subprocess_publishes_complete_strict_json(self):
        with TemporaryDirectory() as temporary:
            target = Path(temporary) / "output.json"
            complete = subprocess.run(
                [sys.executable, "-B", cli.ENTRY, "--seeds", "0", "--device", "cpu", "--quick", "--out", str(target)],
                cwd=cli.ROOT, text=True, capture_output=True, check=False, timeout=30,
            )
            self.assertEqual(complete.returncode, 0, complete.stderr)

            def reject_constant(value):
                raise AssertionError(f"invalid JSON constant {value}")

            report = json.loads(target.read_text(), parse_constant=reject_constant)
            self.assertEqual(list(Path(temporary).iterdir()), [target])
        self.assertTrue(report["all_passed"])
        self.assertTrue(all(gate["pass"] for gate in report["gates"].values()))
        self.assertEqual(set(report["methods"]), {"hel", "replay", "precision"})
        self.assertEqual(set(report["conclusions"]), set(report["methods"]))
        self.assertEqual(report["meta"]["profile"], "quick")
        self.assertEqual(report["meta"]["seeds"], [0])
        self.assertIn("--quick", report["meta"]["reproduction_command"])
        self.assertIn(str(target), report["meta"]["reproduction_command"])
        for path, expected in report["meta"]["source_sha256"].items():
            self.assertEqual(report["meta"]["source_proof"][path]["before_sha256"], expected)
            self.assertEqual(report["meta"]["source_proof"][path]["after_sha256"], expected)
        self.assertIn(cli.ENTRY, report["meta"]["source_sha256"])
        self.assertEqual(set(report["gates"]["historical_results"]["files"]), set(cli.HISTORICAL_SHA256))
        self.assertNotIn(str(cli.LOTTERY_OUTPUT), report["gates"]["historical_results"]["files"])


if __name__ == "__main__":
    unittest.main()
