"""Production-path checks for the TLC ROTE/SPARC benchmark."""

from __future__ import annotations

from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from examples import tlc_rote_sparc_benchmark as benchmark
from research_rl.tlc_rote_sparc import guards


LEGACY_TEST_SHA256 = "614e1025e7c07cc85440f80f59ff73d5e6459150cd9658ae05311228d7e715a6"


class HistoryTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.history = {}
        for relative in guards.HISTORICAL_SHA256:
            file = self.root / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            contents = relative.encode("utf-8")
            file.write_bytes(contents)
            self.history[relative] = hashlib.sha256(contents).hexdigest()
        self.options = {"root": self.root, "expected": self.history}
        self.target = self.root / next(iter(self.history))

    def test_real_history_and_legacy_test_source_hashes(self):
        self.assertEqual(len(guards.HISTORICAL_SHA256), 12)
        self.assertEqual(guards.history_snapshot("单测"), guards.HISTORICAL_SHA256)
        source = guards.ROOT / "tests/research_rl/test_efficient_train.py"
        self.assertEqual(guards.fingerprint(source), LEGACY_TEST_SHA256)

    def test_aliases_are_rejected_at_startup(self):
        other = self.root / "output"
        soft = self.root / "soft.json"
        soft.symlink_to(self.target)
        hard = self.root / "hard.json"
        hard.hardlink_to(self.target)
        linked_parent = self.root / "linked-parent"
        linked_parent.symlink_to(self.target.parent, target_is_directory=True)
        relative_output = Path(os.path.relpath(self.target, Path.cwd()))
        targets = (relative_output, self.target, soft, hard, linked_parent / self.target.name, *(
            self.root / name for name in self.history
        ))
        for output in targets:
            with self.subTest(output=output), self.assertRaisesRegex(guards.ProtocolError, "受保护"):
                guards.validate_output(output, formal=True, **self.options)
        self.assertEqual(guards.validate_output(other, formal=True, **self.options), other)
        self.assertEqual(guards.history_snapshot("单测", **self.options), self.history)

    def test_quick_cannot_replace_formal_output_or_its_alias(self):
        path = self.root / guards.OFFICIAL_OUTPUT
        soft = self.root / "already-formal.json"
        soft.symlink_to(path)
        for output in (path, soft):
            with self.subTest(output=output), self.assertRaisesRegex(guards.ProtocolError, "正式结果"):
                guards.validate_output(output, formal=False, **self.options)
        self.assertEqual(guards.validate_output(path, formal=True, **self.options), path)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"{}\n")
        hard = self.root / "formal-inode.json"
        hard.hardlink_to(path)
        with self.assertRaisesRegex(guards.ProtocolError, "正式结果"):
            guards.validate_output(hard, formal=False, **self.options)

    def test_alias_change_during_staging_leaves_history_untouched(self):
        real_fsync = os.fsync
        for kind in ("hard_link", "symlink", "parent_symlink"):
            with self.subTest(kind=kind):
                directory = self.root / f"destination-{kind}"
                directory.mkdir()
                output = directory / self.target.name
                resolved = guards.validate_output(output, formal=True, **self.options)
                displaced = self.root / "displaced"

                def swap_after_staging(descriptor):
                    real_fsync(descriptor)
                    if kind == "hard_link":
                        output.hardlink_to(self.target)
                    elif kind == "symlink":
                        output.symlink_to(self.target)
                    else:
                        directory.rename(displaced)
                        directory.symlink_to(self.target.parent, target_is_directory=True)

                with patch.object(guards.os, "fsync", swap_after_staging):
                    with self.assertRaisesRegex(guards.ProtocolError, "受保护"):
                        guards.publish_result(output, resolved, b"{}\n", formal=True, **self.options)
                self.assertEqual(guards.history_snapshot("单测", **self.options), self.history)
                for parent in (directory, displaced):
                    self.assertEqual(list(parent.glob(".*.tmp")), [])

    def test_historical_byte_change_at_commit_rejects_publication(self):
        output = self.root / "safe.json"
        output.write_bytes(b'{"existing": true}\n')
        real_fsync = os.fsync

        def tamper_after_staging(descriptor):
            real_fsync(descriptor)
            self.target.write_bytes(b"changed fixture")

        with patch.object(guards.os, "fsync", tamper_after_staging):
            with self.assertRaisesRegex(guards.ProtocolError, "历史结果 SHA-256 不符"):
                guards.publish_result(output, output, b"{}\n", formal=True, **self.options)
        self.assertEqual(output.read_bytes(), b'{"existing": true}\n')
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_publish_replaces_file_atomically(self):
        output = self.root / "safe.json"
        output.write_bytes(b'{"old": true}\n')
        with output.open("rb") as old_file:
            guards.publish_result(output, output, b'{"new": true}\n', formal=True, **self.options)
            self.assertEqual(json.loads(old_file.read()), {"old": True})
        self.assertEqual(json.loads(output.read_bytes()), {"new": True})
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_deadline_failure_preserves_existing_result(self):
        output = self.root / "safe.json"
        old = b'{"existing": true}\n'
        output.write_bytes(old)
        with self.assertRaisesRegex(guards.ProtocolError, "时间上限"):
            guards.publish_result(output, output, b"{}\n", formal=True, deadline=0, **self.options)
        self.assertEqual(output.read_bytes(), old)
        self.assertEqual(list(self.root.glob(".*.tmp")), [])


class ProductionAudits(unittest.TestCase):
    def test_lm_hard_crest_keeps_native_rejects_and_winner_mask(self):
        import torch
        from torch import nn

        from research_rl.tlc_rote_sparc.lm_experiment import _Adapter, _Arm, _LM

        axes = torch.eye(_LM.dim)
        latent = torch.stack((axes[0], -axes[0], axes[0] - axes[1], axes[0] - 0.99 * axes[1],
                              axes[4], torch.zeros_like(axes[0]))).unsqueeze(0)
        old_bank = axes[:4]
        head = nn.Linear(_LM.dim, _LM.vocab_size, bias=False).requires_grad_(False)
        config = {"method": "timescale", "T": 4, "lr": 0.24, "ema": 0.0}
        center = torch.zeros(_LM.dim)
        for period in (4, 1):
            with self.subTest(period=period), torch.no_grad():
                arm = _Arm(rote={**config, "T": period}, canonical_admission=True)
                hard = _Adapter(head, 431, old_bank, center, arm, "cpu").eval()
                slots = hard.crest.route(latent - hard.route_center)
                self.assertEqual(slots.tolist(), [[0, 1, -1, -1, -1, -1]])
                rejected = slots < 0
                logits, weights = hard(latent)
                fallback = weights[..., 0][rejected]
                self.assertTrue(torch.equal(fallback, torch.ones_like(fallback)))
                self.assertEqual(int(weights[..., 1:][rejected].count_nonzero()), 0)
                self.assertTrue(torch.equal(logits[rejected], head(latent)[rejected]))
                self.assertGreater(float(weights[0, 0, 1]), 0.0)
                self.assertGreater(float(weights[0, 1, 2]), 0.0)
                self.assertEqual(float(weights[0, 0, 2]), 0.0)
                self.assertEqual(float(weights[0, 1, 1]), 0.0)

        soft = _Adapter(head, 431, old_bank, center, _Arm(rote=config), "cpu").eval()
        with torch.no_grad():
            weights = soft.weights(latent)
        self.assertTrue((weights[0, 2:4, 1:] > 0).all().item())

    def test_rote_pressure_retains_negative_seeds_and_requires_strict_threshold(self):
        from research_rl.tlc_rote_sparc.rote_experiment import _pressure_coverage

        counts = ([10, 0, 0, 0], [6, 4, 0, 0], [5, 4, 1, 0], [11, 9, 0, 0])
        rows = [{"seed": seed, "route": {"joint": {"top1_counts": tally, "fallback_rate": 0.0}}}
                for seed, tally in enumerate(counts)]
        evidence = _pressure_coverage(rows)
        self.assertEqual(evidence["threshold"], 0.55)
        self.assertEqual(evidence["comparison"], ">")
        self.assertEqual(evidence["passing_seed_count"], 2)
        self.assertEqual(evidence["total_seed_count"], 4)
        self.assertEqual(evidence["failed_seeds"], [2, 3])
        self.assertEqual([row["max_top1_expert_share"] for row in evidence["by_seed"]], [1.0, 0.6, 0.5, 0.55])
        self.assertFalse(evidence["all_seed_pass"])

    def test_nonscheduled_router_step_detects_single_parameter_bit_flip(self):
        import torch

        from research_rl.forward_only.guards import AuditViolation
        from research_rl.tlc_rote_sparc.rote_router import RoteRouter, RouterStepState

        router = RoteRouter(5, seed=17)
        writer = RouterStepState(router, T=4)
        row = writer.step(1)
        self.assertFalse(row["commit"])
        self.assertEqual(row["before_sha256"], row["after_sha256"])
        with torch.no_grad():
            parameter = next(router.parameters()).view(torch.int32).reshape(-1)
            parameter[0].bitwise_xor_(1)
        with self.assertRaisesRegex(AuditViolation, "outside its scheduled writer"):
            writer.step(2)

    def test_partition_audit_rejects_tiny_old_feedback_activation_and_weight_grad(self):
        import torch

        from research_rl.tlc_rote_sparc.sparc_partition import audit_feedback, block_feedback

        channel_mask = torch.tensor([False, True])
        feedback = block_feedback(torch.tensor([[4.0, 2.0]]), torch.ones(2, 2), channel_mask, channel_mask)
        self.assertEqual(feedback.tolist(), [[0.0, 2.0]])
        activation_grad = torch.zeros_like(feedback)
        self.assertTrue(audit_feedback(feedback, activation_grad, [None], channel_mask)["pass"])
        leaked_feedback, leaked_activation = feedback.clone(), activation_grad.clone()
        leak = torch.tensor(1e-30, dtype=feedback.dtype)
        leaked_feedback[0, 0] = leak
        leaked_activation[0, 0] = leak
        for key, arguments in {
            "old_feedback_nonzero": (leaked_feedback, activation_grad, [None]),
            "old_activation_grad_nonzero": (feedback, leaked_activation, [None]),
            "old_weight_grad_nonzero": (feedback, activation_grad, [leak]),
        }.items():
            with self.subTest(leak=key):
                row = audit_feedback(*arguments, channel_mask)
                self.assertFalse(row["pass"])
                self.assertEqual(row[key], 1)

    def test_real_codecs_and_fake_fp32_bit1_negative(self):
        from research_rl.tlc_rote_sparc.latent_replay import replay_codec_audit

        audit = replay_codec_audit()
        for key in ("canonical_word_roundtrip", "fp16_bits_little_endian", "bit1_true_sign",
                    "int4_symmetric_scaled", "raw_payload_ratio_16x", "malformed_payload_rejected",
                    "fp32_fake_bit1_rejected", "exact_serialized_byte_accounting"):
            self.assertIs(audit[key], True, key)

    def test_evaluation_rejects_oracle_parameter_and_captured_read(self):
        import torch

        from research_rl.tlc_rote_sparc.oracle_guard import OracleAccessError
        from research_rl.tlc_rote_sparc.tlc_core import _predict_evaluation

        features = torch.tensor([[1.0, -1.0], [-2.0, 3.0]])
        expected = torch.tensor([0, 1])

        def allowed(x):
            return x.flip(dims=(-1,))

        def injected_argument(x, task_id=None):
            return x

        copied_truth = expected.clone()

        def injected_read(x):
            return x + copied_truth[:, None]

        self.assertTrue(torch.equal(_predict_evaluation(allowed, features, expected), allowed(features)))
        with self.assertRaisesRegex(ValueError, "single tensor argument"):
            _predict_evaluation(injected_argument, features, expected)
        with self.assertRaisesRegex(OracleAccessError, "oracle directly"):
            _predict_evaluation(injected_read, features, expected)

    def test_real_training_and_evaluation_negative_controls(self):
        from research_rl.tlc_rote_sparc.tlc_core import run_production_negatives

        result = run_production_negatives(device="cpu")
        self.assertTrue(result["pass"], result)
        self.assertTrue(all(result["oracle"].values()), result["oracle"])
        self.assertTrue(result["feedback"]["clean"]["pass"])
        for injected, count in (("feedback", "old_feedback_nonzero"),
                                ("activation_grad", "old_activation_grad_nonzero"),
                                ("weight_grad", "old_weight_grad_nonzero")):
            row = result["feedback"][injected]
            with self.subTest(injected=injected):
                self.assertFalse(row["pass"])
                self.assertGreater(row[count], 0)

    def test_lm_old_expert_rejects_real_gradient_and_weight_injections(self):
        from research_rl.tlc_rote_sparc.lm_experiment import old_expert_freeze_negative_controls

        result = old_expert_freeze_negative_controls(device="cpu")
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["clean_ordinary_old_activation_gradient"])
        self.assertTrue(result["tiny_old_weight_gradient"]["pass"])
        self.assertIn("after backward", result["tiny_old_weight_gradient"]["message"])
        self.assertTrue(result["old_weight_mutation"]["pass"])
        self.assertTrue(result["old_weight_mutation"]["actual_change"])
        self.assertIn("after optimizer", result["old_weight_mutation"]["message"])

    def test_development_isolation_rejects_copied_content_under_a_different_id(self):
        from research_rl.forward_only.guards import AuditViolation
        from research_rl.tlc_rote_sparc.rote_experiment import _data_isolation
        from research_rl.tlc_rote_sparc.tlc_core import make_classification_data

        proof = _data_isolation((0,), quick=True)
        for key in ("seed", "id", "content"):
            self.assertEqual(proof[key]["overlap"], 0)
            self.assertGreater(proof[key]["left_unique"], 0)
            self.assertGreater(proof[key]["right_unique"], 0)
        leaked = None

        def leaked_content(seed, *, split, **options):
            nonlocal leaked
            data = make_classification_data(seed, split=split, **options)
            features, _ = data["joint"]
            if split == "development":
                leaked = features[0].clone()
            else:
                features[0].copy_(leaked)
            return data

        with patch("research_rl.tlc_rote_sparc.tlc_core.make_classification_data", side_effect=leaked_content):
            with self.assertRaisesRegex(AuditViolation, "dev/formal contents overlap"):
                _data_isolation((0,), quick=True)


class CLITests(unittest.TestCase):
    def test_oracle_guard_is_part_of_source_fingerprint(self):
        relative = benchmark.ORACLE_GUARD
        self.assertEqual(benchmark._source_snapshot()[relative], guards.fingerprint(guards.ROOT / relative))

    def _check_classification_timing_pair(self, report):
        track = report["tracks"]["classification"]
        conclusions = report["conclusions"]["classification"]
        self.assertIn("G_fast_T1", conclusions["means"])
        self.assertTrue(report["gates"]["classification.G_and_fast_T1_actual_timescale_pairing"]["pass"])
        slow, fast = (track["trials"]["0"][name] for name in ("G", "G_fast_T1"))
        for key in ("initial_full_sha256", "data_sha256", "data_rows", "replay"):
            self.assertEqual(slow[key], fast[key], key)
        for key in ("live_batch_sha256", "train_batch_sha256"):
            self.assertEqual(slow["training_trace"][key], fast["training_trace"][key], key)
        slow_route, fast_route = slow["router_execution"], fast["router_execution"]
        self.assertEqual(slow_route["initial_sha256"], fast_route["initial_sha256"])
        self.assertEqual({**slow_route["config"], "T": 1}, fast_route["config"])
        self.assertEqual(fast_route["commit_steps"], list(range(1, fast["data_rows"]["gradient_steps"] + 1)))
        self.assertLess(len(slow_route["commit_steps"]), len(fast_route["commit_steps"]))
        selected = conclusions["development_selected_sparc"]
        self.assertNotIn("router_execution", track["trials"]["0"][selected])
        comparisons = conclusions["G_deltas_by_seed"]["0"]
        for name, method in (("G_minus_G_fast_T1", "G_fast_T1"), ("G_minus_development_selected_SPARC", selected)):
            for metric, delta in comparisons[name].items():
                self.assertAlmostEqual(delta, slow["metrics"][metric] - track["trials"]["0"][method]["metrics"][metric])

    def _check_lm_per_arm_freeze(self, report):
        lm = report["tracks"]["lm"]
        self.assertTrue(report["conclusions"]["lm"]["old_expert_freeze_all_adaptation_arms"])
        self.assertTrue(lm["old_expert_freeze_negative_controls"]["pass"])
        for name, row in lm["runs"][0]["variants"].items():
            with self.subTest(lm_arm=name):
                warm = row["expert_warm_sha256"][0]
                self.assertEqual(warm, row["expert_final_sha256"][0])
                freeze = row["old_expert_freeze"]
                self.assertEqual(freeze["boundary"]["sha256"], warm)
                self.assertEqual(len(freeze["steps"]), row["new_steps"])
                for step in freeze["steps"]:
                    for stage in ("before_backward", "after_backward", "after_optimizer"):
                        observed = step[stage]
                        self.assertEqual(observed["sha256"], warm)
                        self.assertEqual(observed["weight_grad_nonzero"], 0)
                        self.assertEqual(observed["optimizer_group_tensors"], 0)

    def _check_lm_g_policies(self, report):
        conclusions = report["conclusions"]["lm"]
        self.assertEqual(conclusions["primary_g_policy"], "hard_crest_margin")
        policies = conclusions["g_policy_comparisons"]
        hard, soft = (policies[name] for name in ("hard_crest_margin", "soft_similarity_candidates"))
        run = report["tracks"]["lm"]["runs"][0]
        self.assertEqual(hard["balanced_nll_deltas_by_seed"]["0"], run["primary_g_comparison_balanced_nll"])
        self.assertEqual(soft["balanced_nll_deltas_by_seed"]["0"], run["g_comparison_balanced_nll"])
        self.assertEqual((hard["arms"]["slow"], hard["arms"]["t1"]), ("G_hard", "G_hard_fast_T1"))
        self.assertEqual((soft["arms"]["slow"], soft["arms"]["t1"]), ("G", "G_fast_T1"))
        self.assertEqual(hard["arms"]["no_rote"], soft["arms"]["no_rote"])
        variants = run["variants"]
        slow, t1 = (variants[hard["arms"][name]] for name in ("slow", "t1"))
        for field in ("initial_sha256", "ordered_warm_batch_sha256", "ordered_new_batch_sha256",
                      "router_ordered_support_sha256", "adaptation_target_tokens"):
            self.assertEqual(slow[field], t1[field], field)
        self.assertEqual({**slow["rote"]["config"], "T": 1}, t1["rote"]["config"])
        self.assertLess(slow["rote"]["commits"], t1["rote"]["commits"])
        for name in ("G_hard", "G_hard_fast_T1"):
            with self.subTest(lm_arm=name):
                held_out = variants[name]["hard_admission"]["held_out_rows"]
                self.assertEqual(hard["held_out_native_admission_by_seed"]["0"][name], held_out)
                self.assertEqual(set(held_out), {"old", "new", "composition"})
                self.assertGreater(sum(row["canonical_rejected_tokens"] for row in held_out.values()), 0)
                self.assertGreater(sum(row["canonical_admitted_tokens"] for row in held_out.values()), 0)
                for row in held_out.values():
                    self.assertEqual(row["native_rejected_expert_nonzero_elements"], 0)
                    self.assertEqual(row["native_rejected_fallback_not_one"], 0)
                    self.assertEqual(row["outside_canonical_expert_nonzero_elements"], 0)
                    self.assertTrue(row["native_rejected_logits_match_frozen_base"])

    def test_strict_json_rejects_non_finite_values(self):
        for number in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(number=number), self.assertRaises(ValueError):
                benchmark._encode({"sample": number})

    def test_quick_end_to_end(self):
        run = subprocess.run([sys.executable, "-B", benchmark.ENTRY, "--quick"],
                             cwd=guards.ROOT, capture_output=True, timeout=45, check=False)
        self.assertEqual(run.returncode, 0, run.stderr.decode())

        def reject_nonfinite(token):
            raise AssertionError(f"JSON contained {token}")

        report = json.loads(run.stdout, parse_constant=reject_nonfinite)
        self.assertEqual(report["meta"]["profile"], "quick")
        self.assertEqual(report["meta"]["seeds"], [0])
        self.assertTrue(report["all_passed"])
        self.assertEqual(report["meta"]["source_sha256"][benchmark.ORACLE_GUARD],
                         guards.fingerprint(guards.ROOT / benchmark.ORACLE_GUARD))
        self.assertEqual(set(report["tracks"]), {"rote", "classification", "lm"})
        self.assertTrue(report["gates"]["historical_results"]["pass"])
        self.assertEqual(len(report["gates"]["historical_results"]["files"]), 12)
        selection = report["tracks"]["rote"]["development_selection"]
        self.assertEqual(report["gates"]["rote_development_selection_handoff"]["sha256"],
                         hashlib.sha256(benchmark._encode(selection)).hexdigest())
        self.assertNotIn("rote.pure_soft_monopoly_pressure_visible", report["gates"])
        self.assertEqual(report["conclusions"]["rote"]["science_diagnostics"],
                         report["tracks"]["rote"]["science_diagnostics"])
        classifier_oracle = report["tracks"]["classification"]["production_negatives"]["oracle"]
        self.assertTrue(classifier_oracle["nested_oracle_attribute_rejected"])
        self.assertTrue(classifier_oracle["caught_nested_oracle_error_rejected"])
        lm_oracle = report["tracks"]["lm"]["oracle_negative_controls"]
        self.assertTrue(lm_oracle["pass"])
        self.assertEqual(lm_oracle["cases"]["caught_attribute_violation"]["read_trace"], ["entered", "caught"])
        self._check_classification_timing_pair(report)
        self._check_lm_per_arm_freeze(report)
        self._check_lm_g_policies(report)


class OracleScopeTests(unittest.TestCase):
    def test_root_does_not_publish_after_scoring_catches_oracle_error(self):
        program = """
from functools import wraps
import sys
from unittest.mock import patch
import torch
from examples import tlc_rote_sparc_benchmark as root
from research_rl.tlc_rote_sparc import ablation_runner, lm_experiment
from research_rl.tlc_rote_sparc.lm_experiment import _Adapter
from research_rl.tlc_rote_sparc.oracle_guard import OracleAccessError
from research_rl.tlc_rote_sparc.tlc_core import IncrementalTLC

track, output = sys.argv[1:]
if track == "classification":
    runner_module, runner_name = ablation_runner, "run_sparc_classification"
    model, method = IncrementalTLC, "logits"
else:
    runner_module, runner_name = lm_experiment, "run_sparc_lm"
    model, method = _Adapter, "forward"
runner = getattr(runner_module, runner_name)
original = getattr(model, method)
field = "_".join(("test", "labels"))
events = []

@wraps(original)
def injected(owner, *args, **kwargs):
    caught = False
    try:
        getattr(owner, field)
    except OracleAccessError:
        events.append("caught")
        caught = True
    result = original(owner, *args, **kwargs)
    if caught:
        events.append("returned")
    return result

def run_with_injection(*args, **kwargs):
    with patch.object(model, field, torch.tensor([1]), create=True), patch.object(model, method, injected):
        return runner(*args, **kwargs)

with patch.object(runner_module, runner_name, run_with_injection):
    code = root.main(["--quick", "--out", output])
assert events == ["caught", "returned"], events
raise SystemExit(code)
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candidate.json"
            previous = b'{"previous": true}\n'
            output.write_bytes(previous)
            for name in ("classification", "lm"):
                with self.subTest(track=name):
                    result = subprocess.run([sys.executable, "-B", "-c", program, name, str(output)], cwd=guards.ROOT,
                                            capture_output=True, timeout=45, check=False)
                    self.assertEqual(result.returncode, 2, result.stderr.decode())
                    self.assertIn(f"{name} 评分拒绝评测标签读取", result.stderr.decode())
                    self.assertEqual(output.read_bytes(), previous)
                    self.assertEqual(list(Path(directory).iterdir()), [output])

    def _check_scoring_rejects_read(self, model, score, method_name, *, call_index=1):
        from research_rl.tlc_rote_sparc.oracle_guard import OracleAccessError

        method = getattr(type(model), method_name)
        protected_field = "_".join(("test", "labels"))
        expected = getattr(model, protected_field)
        score()
        for swallow in (False, True):
            with self.subTest(method=method_name, swallowed=swallow):
                calls, trapped, returned = [], [], []

                @wraps(method)
                def injected(owner, *args, **kwargs):
                    calls.append(None)
                    on_target = len(calls) == call_index
                    if on_target:
                        try:
                            getattr(owner, protected_field)
                        except BaseException as error:
                            trapped.append(error)
                            if not swallow:
                                raise
                    value = method(owner, *args, **kwargs)
                    if on_target:
                        returned.append(True)
                    return value

                with patch.object(type(model), method_name, injected):
                    with self.assertRaisesRegex(OracleAccessError, "test_labels|protected_field"):
                        score()
                self.assertEqual(len(trapped), 1, "评分必须触发实际的动态读取和拒绝")
                self.assertIsInstance(trapped[0], OracleAccessError)
                self.assertEqual(returned, [True] if swallow else [])
                self.assertIs(getattr(model, protected_field), expected)
        score()

    def test_classification_scoring_blocks_nested_logits_and_route_reads(self):
        from research_rl.tlc_rote_sparc.tlc_core import IncrementalTLC, _evaluate, make_classification_data

        seed = 431
        data = make_classification_data(seed, quick=True)
        model = IncrementalTLC(seed, device="cpu").eval()
        model.fit_crest([model.encode(x) for x, _ in data["train"]],
                        [model.encode(x) for x, _ in data["calibration"]])
        model.test_labels = data["joint"][1].clone()

        def score():
            _, _, invariance = _evaluate(model, data)
            self.assertTrue(invariance["pass"])

        self._check_scoring_rejects_read(model, score, "logits")
        self._check_scoring_rejects_read(model, score, "features_from_latent", call_index=2)

    def test_lm_held_out_and_composition_scoring_block_forward_reads(self):
        import math

        import torch
        from torch import nn

        from research_rl.tlc_rote_sparc.lm_experiment import _Adapter, _Arm, _LM, _evaluate_composition, _held_out

        old_bank = torch.eye(_LM.dim)[:4]
        adapter = _Adapter(nn.Linear(_LM.dim, _LM.vocab_size, bias=False), 431, old_bank,
                           torch.zeros(_LM.dim), _Arm(), "cpu").eval()
        latent = old_bank[:, None, :].expand(-1, _LM.seq_len, -1).contiguous()
        targets = torch.arange(latent.shape[0] * _LM.seq_len).reshape(latent.shape[:2]) % _LM.vocab_size
        adapter.test_labels = targets.clone()
        mask = torch.ones_like(targets, dtype=torch.bool)
        mask[:, _LM.seq_len // 2 - 1] = False
        domains = torch.zeros_like(targets)
        domains[:, _LM.seq_len // 2:] = 1

        def score_held_out():
            actual = _held_out(adapter, (latent, targets), (-latent, targets.roll(1, dims=-1)))
            self.assertTrue(math.isfinite(actual["old_nll"]) and math.isfinite(actual["new_nll"]))

        def score_composition():
            actual = _evaluate_composition(adapter, (latent, targets, mask, domains, "fixture"))
            self.assertTrue(math.isfinite(actual["mixed_nll"]))
            self.assertEqual(actual["positions_scored"], int(mask.sum()))

        for call_index in (1, 2):
            self._check_scoring_rejects_read(adapter, score_held_out, "forward", call_index=call_index)
        self._check_scoring_rejects_read(adapter, score_composition, "forward")


if __name__ == "__main__":
    unittest.main()
