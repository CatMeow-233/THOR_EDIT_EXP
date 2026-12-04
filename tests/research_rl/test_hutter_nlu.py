import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


from research_rl.hutter_nlu.guards import (
    ENVIRONMENT, HISTORICAL_SHA256, OTHER_OUTPUT, ROOT, BackwardForbidden, ProtocolError,
    exclusive_formal_lock, frozen_autograd_guard, history_snapshot, publish, validate_output,
)

os.environ.update(ENVIRONMENT)
import numpy as np
import torch
from safetensors.torch import save_file

from research_rl.hutter_nlu.nlu_suites import Item, assert_disjoint, build_split
from research_rl.hutter_nlu.online_audit import (
    CommittedScoreAudit, audit_control_storage, audit_full_vocabulary, audit_mixer_score, audit_observation, audit_prefix,
    run_negative_controls,
)
from research_rl.hutter_nlu.online_models import CausalFrame, OnlinePredictor
from research_rl.hutter_nlu.pretrained import GPT2, QWEN, _verify_weights, model_sha256
from research_rl.hutter_nlu.causal import Prepared
from research_rl.hutter_nlu.runner import _answer_result, _arm_trap_negative_controls, evaluate
from research_rl.hutter_nlu.sse_calibrator import SSECalibrator
from research_rl.hutter_nlu.ttt_baseline import OutputHeadTTT


class HutterProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_real_history_digests_and_fixed_order(self):
        self.assertEqual(history_snapshot(), HISTORICAL_SHA256)
        self.assertEqual(list(HISTORICAL_SHA256)[-5:], [
            "runs/stabilizer_ufr/results.json", "runs/forward_only/results.json",
            "runs/lottery_ternary/results.json", "runs/echo_replay/results.json",
            "runs/tlc_rote_sparc/results.json",
        ])
        for protected in HISTORICAL_SHA256:
            with self.subTest(protected=protected):
                with self.assertRaises(ProtocolError):
                    validate_output(protected, formal=False)
                with self.assertRaises(ProtocolError):
                    validate_output(ROOT / protected, formal=True)

    def test_parent_symlink_hardlink_and_active_parallel_output(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "project"
            sibling = root / OTHER_OUTPUT
            sibling.parent.mkdir(parents=True)
            sibling.write_bytes(b"separate worker result")
            history = root / "sealed/results.json"
            history.parent.mkdir()
            history.write_bytes(b"seal")
            expected = {"sealed/results.json": hashlib.sha256(b"seal").hexdigest()}
            self.assertEqual(history_snapshot(root=root, expected=expected), expected)
            for protected in (sibling, history):
                with self.subTest(protected=protected):
                    soft = base / "soft"
                    hard = base / "hard"
                    parent = base / "parent"
                    soft.symlink_to(protected)
                    hard.hardlink_to(protected)
                    parent.symlink_to(protected.parent, target_is_directory=True)
                    for alias in (protected, Path(os.path.relpath(protected)), soft, hard, parent / protected.name):
                        with self.assertRaises(ProtocolError):
                            validate_output(alias, formal=True, root=root, expected=expected)
                    for alias in (soft, hard, parent):
                        alias.unlink()
            sibling.unlink()
            alias = base / "missing-via-parent"
            alias.symlink_to(sibling.parent, target_is_directory=True)
            with self.assertRaises(ProtocolError):
                validate_output(alias / sibling.name, formal=True, root=root, expected=expected)

    def test_atomic_strict_json_preserves_previous_output_on_invalid_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.json"
            resolved = validate_output(output, formal=False)
            publish(output, resolved, {"ok": 42}, formal=False)
            with self.assertRaises(ValueError):
                publish(output, resolved, {"invalid": math.nan}, formal=False)
            self.assertEqual(json.loads(output.read_text()), {"ok": 42})
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_formal_lock_serializes_separate_processes_on_persistent_inode(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "formal.lock"
            command = (
                "from pathlib import Path; import sys; "
                "from research_rl.hutter_nlu.guards import exclusive_formal_lock; "
                "print('ready', flush=True); "
                "exec('with exclusive_formal_lock(Path(sys.argv[1])) as lock:\\n print(lock[\"inode\"], flush=True)')"
            )
            with exclusive_formal_lock(path) as held:
                process = subprocess.Popen([sys.executable, "-B", "-c", command, str(path)], cwd=ROOT,
                                           stdout=subprocess.PIPE, text=True)
                ready = process.stdout.readline().strip()
                blocked = process.poll() is None
            output, _ = process.communicate(timeout=5)
            self.assertEqual(ready, "ready")
            self.assertTrue(blocked)
            self.assertEqual(process.returncode, 0)
            self.assertEqual(int(output), held["inode"])
            self.assertEqual(path.stat().st_ino, held["inode"])

    def test_cached_weight_verifier_rejects_shape_correct_random_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            fixture = torch.nn.Linear(4, 3, bias=False)
            deterministic = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            save_file({"weight": deterministic}, path)
            with self.assertRaises(ProtocolError):
                _verify_weights(fixture, [path], GPT2)
            with torch.no_grad():
                fixture.weight.copy_(deterministic)
            self.assertEqual(_verify_weights(fixture, [path], GPT2)["matched_tensors"], 1)
            before = model_sha256(fixture)
            with torch.no_grad():
                fixture.weight.reshape(-1)[0] = -0.0
            self.assertNotEqual(before, model_sha256(fixture))

    def test_no_autograd_catches_early_bound_and_restores_exceptions(self):
        self.assertTrue(all(_arm_trap_negative_controls().values()))
        source = torch.tensor(2.0, requires_grad=True)
        target = source.square()
        previous = sys.getprofile()
        engine = torch.autograd.Variable._execution_engine.run_backward
        with self.assertRaises(BackwardForbidden), frozen_autograd_guard():
            engine((target,), (torch.ones_like(target),), False, False, (), True, True)
        self.assertIs(sys.getprofile(), previous)
        target.backward()
        self.assertEqual(float(source.grad), 4.0)

    def test_online_fault_controls_and_real_observation(self):
        self.assertTrue(all(run_negative_controls().values()))
        predictor = OnlinePredictor(19, "mixer_sse")
        sequence = [1, 2, 1, 2, 1]
        initial = predictor.control_snapshot()
        for position, token in enumerate(sequence):
            raw = np.linspace(-1.0, 1.0, 19)
            frame = CausalFrame(position, position - 1, raw)
            audit_full_vocabulary(frame, raw)
            prediction = audit_mixer_score(predictor, frame)
            self.assertAlmostEqual(float(np.exp(prediction.log_probs).sum()), 1.0)
            audit_observation(predictor, token, position=position)
        audit_prefix(predictor, sequence)
        storage = audit_control_storage(predictor)
        self.assertLessEqual(storage["control_bytes"], 2048)
        self.assertTrue(any(field["total_bytes"] > 0 for key, field in storage.items()
                            if "index" in key and isinstance(field, dict)))
        self.assertNotEqual(initial, predictor.control_snapshot())
        parent = predictor.fingerprint()
        fork = predictor.fork()
        fork.score(CausalFrame(len(sequence), len(sequence) - 1, raw))
        audit_observation(fork, 6, position=len(sequence), learn=False)
        self.assertEqual(predictor.fingerprint(), parent)
        self.assertEqual(fork.control_snapshot(), predictor.control_snapshot())
        self.assertNotEqual(fork.fingerprint(), parent)

    def test_disjoint_semantic_pairs_and_order_symmetric_answer_scoring(self):
        dev = {809: build_split("development", 809)}
        formal = {seed: build_split("formal", seed) for seed in (0, 1, 2)}
        fingerprints = assert_disjoint(dev, formal)
        self.assertEqual(len(fingerprints["formal"]), 33)
        for items in formal.values():
            semantic = [item for item in items if item.family == "B"]
            self.assertEqual(sum(item.options[item.gold] == " Yes" for item in semantic), 4)
            for pair in {item.pair for item in semantic}:
                matching = [item for item in semantic if item.pair == pair]
                self.assertEqual(len(matching), 2)
                self.assertEqual(matching[0].options, matching[1].options[::-1])
        a = Item("q", "A", "prompt", (" a b", " z"), 0)
        b = Item("q", "A", "prompt", a.options[::-1], 1)
        result = _answer_result(a, [-1.5, -1.0], ((1, 2), (3,)))
        reversed_result = _answer_result(b, [-1.0, -1.5], ((3,), (1, 2)))
        self.assertEqual(result["nll"], reversed_result["nll"])
        self.assertEqual(result["option_probabilities"], reversed_result["option_probabilities"][::-1])
        self.assertEqual(a.options[result["predicted_index"]], b.options[reversed_result["predicted_index"]])

    def test_ttt_backward_writes_only_adapter_and_resets(self):
        ttt = OutputHeadTTT(4, 9, seed=0, learning_rate=0.7, block_size=2)
        initial = ttt.state_sha256()
        logits = torch.arange(18, dtype=torch.float32).reshape(2, 9) / 9
        hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 4
        expected = logits.clone()
        prediction = ttt.predict(logits, hidden, retain_graph=True)
        torch.testing.assert_close(prediction, expected)
        ttt.learn_arrived(prediction, [3, 5])
        self.assertEqual(ttt.updates, 1)
        self.assertEqual(ttt.trained_tokens, 2)
        self.assertNotEqual(ttt.state_sha256(), initial)
        torch.testing.assert_close(logits, expected)
        ttt.reset()
        self.assertEqual(ttt.state_sha256(), initial)

    def test_production_evaluate_rejects_online_faults(self):
        class Source:
            vocab = 19
            width = 3

            def project(self, hidden):
                return torch.linspace(-0.5, 1.0, 19).repeat(len(hidden), 1)

        class ExtraState(OnlinePredictor):
            pass

        item = Prepared(Item("probe", "C", "toy"), (1, 8, 1, 5, 1), (), torch.zeros(5, 3), ())
        source = Source()
        settings = {"mixer_sse": {}}

        def finite_mask(position, visible, logits, hidden):
            replacement = logits.copy()
            replacement[-3:] = -70
            return CausalFrame(position, visible, replacement, hidden)

        result, _, _ = evaluate(source, item, settings)
        self.assertEqual(result["mixer_sse"]["n"], 5)
        with patch("research_rl.hutter_nlu.runner.CausalFrame", side_effect=finite_mask):
            with self.assertRaisesRegex(AssertionError, "complete raw"):
                evaluate(source, item, settings)
        with patch.object(SSECalibrator, "observe", return_value=None):
            with self.assertRaisesRegex(AssertionError, "SSE did not update"):
                evaluate(source, item, settings)
        faulty = ExtraState(19)
        faulty.hidden_dictionary = {index: index for index in range(1500)}
        with patch("research_rl.hutter_nlu.runner._predictor", return_value=faulty):
            with self.assertRaisesRegex(ProtocolError, "额外类型状态"):
                evaluate(source, item, settings)

    def test_production_prefix_and_sse_checks_cover_all_document_and_branch_positions(self):
        class Source:
            width = 4
            vocab = 23

            def project(self, hidden):
                pool = torch.arange(4 * 23).reshape(4, 23).float()
                return (hidden.float() @ pool) % 7

        document = (1, 3, 5, 3, 2, 1, 3, 5, 3, 2)
        hidden = torch.arange(44).reshape(11, 4).float() * 0.23
        options = ((22, 12, 10), (6, 5))
        stream = Prepared(Item("audit", "C", "fixture"), document, (), hidden[:-1], ())
        branches = Prepared(Item("qa", "A", "fixture", (" first", " second"), 0),
                            document, options, hidden, (hidden[:3], hidden[:2]))
        selected = {"mixer_sse": {"learning_rate": 0.15}}
        normal, counts, _ = evaluate(Source(), stream, selected)
        self.assertAlmostEqual(normal["mixer_sse"]["nll"], 3.4860454248033528)
        self.assertEqual(counts["storage"]["mixer_sse"]["score_audit"]["verified_tokens"], len(document))
        scored, counts, _ = evaluate(Source(), branches, selected)
        self.assertEqual(len(scored["mixer_sse"]["option_full_sequence_log_likelihood"]), 2)
        self.assertEqual([row["option_verified_tokens"] for row in counts["option_branch_score_audits"]["mixer_sse"]],
                         [3, 2])

        real_score = OnlinePredictor.score
        real_sse = SSECalibrator.score

        def bypass_sse(calibrator, logits, context):
            original = logits.copy()
            details = real_sse(calibrator, logits, context)
            logits[:] = original
            return details

        for case, target in ((stream, 1), (stream, 3), (stream, 9), (branches, 10), (branches, 12)):
            for fault, message in (("sse", "SSE probability transform"),
                                   ("transition", "statistical transition read")):
                with self.subTest(case=case.item.family, target=target, fault=fault):
                    entered = []

                    def inject(predictor, frame):
                        if frame.position != target:
                            return real_score(predictor, frame)
                        entered.append((predictor, predictor.fingerprint(), predictor.storage_report()))
                        if fault == "sse":
                            with patch.object(SSECalibrator, "score", bypass_sse):
                                return real_score(predictor, frame)
                        index = predictor._stats.transitions
                        context = predictor._stats.suffix[-1:]
                        original = index.get(context)
                        index[context] = {22: (1200, frame.position)}
                        try:
                            return real_score(predictor, frame)
                        finally:
                            if original is None:
                                index.pop(context)
                            else:
                                index[context] = original

                    with patch.object(OnlinePredictor, "score", inject):
                        with self.assertRaisesRegex(AssertionError, message):
                            evaluate(Source(), case, selected)
                    (predictor, fingerprint, storage), = entered
                    self.assertEqual(predictor.fingerprint(), fingerprint)
                    self.assertEqual(predictor.storage_report(), storage)
                    self.assertIsNone(predictor._pending)
                    self.assertIsNone(predictor._score_audit)

    def test_verified_observe_rolls_back_partial_exception_and_can_retry(self):
        predictor = OnlinePredictor(23)
        audit = CommittedScoreAudit()
        raw = np.linspace(-4, 5, 23)
        audit.step(predictor, CausalFrame(0, -1, raw), 7, metrics=True, learn=True)
        audit.step(predictor, CausalFrame(1, 0, raw), 7, metrics=True, learn=True)
        frame = CausalFrame(2, 1, raw)
        expected = predictor.fork()
        expected_audit = audit.fork()
        before = predictor.fingerprint()
        real_observe = OnlinePredictor.observe

        def write_then_raise(instance, token, **options):
            real_observe(instance, token, **options)
            raise RuntimeError("fault after all writes")

        with patch.object(OnlinePredictor, "observe", write_then_raise):
            with self.assertRaisesRegex(RuntimeError, "fault after all writes"):
                audit.step(predictor, frame, 3, metrics=True, learn=True)
        self.assertEqual(predictor.fingerprint(), before)
        self.assertEqual(audit.storage_report()["verified_tokens"], 2)
        retried = audit.step(predictor, frame, 3, metrics=True, learn=True)
        reference = expected_audit.step(expected, frame, 3, metrics=True, learn=True)
        self.assertEqual(retried[:2], reference[:2])
        self.assertEqual(predictor.fingerprint(), expected.fingerprint())

    def test_cli_rejects_protected_path_before_transformer_loading(self):
        completed = subprocess.run(
            [sys.executable, "-B", "examples/hutter_nlu_benchmark.py", "--quick", "--out", str(OTHER_OUTPUT)],
            cwd=ROOT, text=True, capture_output=True, check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("受保护", completed.stderr)
        self.assertNotIn("pid=", completed.stdout)

    def test_quick_cli_full_pretrained_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "quick.json"
            completed = subprocess.run(
                [sys.executable, "-B", "examples/hutter_nlu_benchmark.py", "--quick", "--out", str(output)],
                cwd=ROOT, text=True, capture_output=True, check=False, timeout=180,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            report = json.loads(output.read_text())
            qwen = report["models"][QWEN.repo]
            self.assertEqual(qwen["pretrained"]["status"], "offline_pretrained_verified")
            self.assertTrue(qwen["pretrained"]["random_replacement_rejected"])
            self.assertEqual(qwen["pretrained"]["model_sha256_before"], qwen["pretrained"]["model_sha256_after"])
            self.assertTrue(qwen["causal_audit"]["forged_metadata_with_true_future_row_rejected"])
            self.assertTrue(report["gates"]["historical_sha256"]["pass"])
            self.assertEqual(len(qwen["summary"]), 5)
            for arm in qwen["summary"].values():
                self.assertGreater(arm["C"]["n"], 10)
                self.assertTrue(math.isfinite(arm["C"]["perplexity"]))


if __name__ == "__main__":
    unittest.main()
