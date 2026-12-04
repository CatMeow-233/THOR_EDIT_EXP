"""Integration protocol and provenance tests. These tests never load a model."""

from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import unittest

from research_rl.blackbox_tlc_nsr.real_tasks import build_tasks
from research_rl.real_opt_watchdog import guards
from research_rl.real_opt_watchdog.runner import CHAMPION, LR_GRID, Protocol
from research_rl.real_opt_watchdog.training import Example, batch_info, batch_sequence, digest_json


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve()
        self.root = self.base / "workspace"
        self.coord = self.base / "coord"
        self.coord.mkdir()
        self.old = self.root / "runs/prior/results.json"
        self.old.parent.mkdir(parents=True)
        self.old.write_bytes(b"{\"prior\": 1}\n")
        self.blackbox = self.root / guards.BLACKBOX_OUTPUT
        self.blackbox.parent.mkdir(parents=True)
        self.blackbox.write_bytes(b"{\"independent\": true}\n")
        self.history = {str(self.old.relative_to(self.root)): guards.sha256(self.old)}
        self.previous_source = {"old.py": "a" * 64}
        self.seal = {"formal_exit_code": 0, "independent_seed0_verified": True,
                     "ties_verified": True, "results_sha256": guards.sha256(self.blackbox),
                     "source_sha256": self.previous_source}
        (self.coord / "predecessor-16.json").write_text(json.dumps(self.history))

    def accept(self):
        return guards.accepted_history(self.coord, root=self.root, expected_history=self.history,
                                       predecessor_sources=lambda _: self.previous_source)

    def test_preflight_missing_or_unverified_seal(self):
        with self.assertRaises(guards.ProtocolError):
            self.accept()
        record = self.coord / "blackbox-accepted.json"
        for changes in ({"formal_exit_code": False}, {"formal_exit_code": 2}, {"ties_verified": 1},
                        {"independent_seed0_verified": False}, {"source_sha256": {"old.py": "b" * 64}}):
            record.write_text(json.dumps(self.seal | changes))
            with self.subTest(changes=changes), self.assertRaises(guards.ProtocolError):
                self.accept()

    def test_preflight_sticks_to_independent_digest(self):
        (self.coord / "blackbox-accepted.json").write_text(json.dumps(self.seal))
        history, acceptance = self.accept()
        self.assertEqual(history[guards.BLACKBOX_OUTPUT], self.seal["results_sha256"])
        self.assertEqual(acceptance, self.seal)
        self.blackbox.write_bytes(b"replacement")
        with self.assertRaises(guards.ProtocolError):
            self.accept()
        self.blackbox.write_bytes(b"{\"independent\": true}\n")
        self.old.write_bytes(b"tampered prior")
        with self.assertRaises(guards.ProtocolError):
            self.accept()

    def test_direct_relative_symbolic_and_hard_aliases(self):
        history = self.history | {guards.BLACKBOX_OUTPUT: guards.sha256(self.blackbox)}
        symbolic = self.base / "symbolic.json"
        symbolic.symlink_to(self.blackbox)
        hard = self.base / "hard.json"
        os.link(self.blackbox, hard)
        path_alias = self.base / "same-project"
        path_alias.symlink_to(self.root, target_is_directory=True)
        for path in (self.old, self.blackbox, Path(os.path.relpath(self.blackbox)), symbolic, hard,
                     path_alias / guards.OFFICIAL_OUTPUT):
            with self.subTest(path=path), self.assertRaises(guards.ProtocolError):
                guards.validate_output(path, formal=True, history=history, root=self.root)
        formal = self.root / guards.OFFICIAL_OUTPUT
        self.assertEqual(guards.validate_output(formal, formal=True, history=history, root=self.root), formal.resolve())
        with self.assertRaises(guards.ProtocolError):
            guards.validate_output(formal, formal=False, history=history, root=self.root)

    def test_atomic_no_clobber_and_history_recheck(self):
        output = self.base / "report.json"
        options = {"history": self.history, "formal": False, "root": self.root}
        verify = lambda: guards.verify_history(self.history, root=self.root)
        dest = guards.validate_output(output, **options)
        with self.assertRaises(ValueError):
            guards.publish_result(output, dest, {"bad": float("nan")}, verify=verify, **options)
        self.assertFalse(output.exists())
        original_bytes = self.old.read_bytes()
        self.old.write_bytes(b"changed")
        with self.assertRaises(guards.ProtocolError):
            guards.publish_result(output, dest, {"good": True}, verify=verify, **options)
        self.assertFalse(output.exists())
        self.old.write_bytes(original_bytes)

        def interleave():
            output.write_text("racing writer")

        with self.assertRaises(guards.ProtocolError):
            guards.publish_result(output, dest, {"good": True}, verify=interleave, **options)
        self.assertEqual(output.read_text(), "racing writer")
        output.unlink()
        guards.publish_result(output, dest, {"good": True}, verify=verify, **options)
        self.assertEqual(json.loads(output.read_bytes()), {"good": True})
        self.assertEqual(self.old.read_bytes(), original_bytes)
        self.assertEqual(list(self.base.glob(".report.json.*.tmp")), [])


class ProtocolTests(unittest.TestCase):
    def test_formal_windows_and_budget(self):
        formal = Protocol.for_mode(False)
        quick = Protocol.for_mode(True)
        self.assertEqual((formal.attempts, formal.quarter), (84, 21))
        self.assertLess(quick.attempts, formal.attempts)
        clean, spike, steady = formal.pressures
        self.assertEqual(clean.at(43), 1.0)
        self.assertEqual([spike.at(n) for n in range(26, 30)], [1.0, -256.0, -256.0, 1.0])
        self.assertEqual(len([n for n in range(1, 85) if steady.at(n) != 1.0]), 42)
        self.assertEqual(set(map(len, LR_GRID.values())), {3})
        self.assertEqual(LR_GRID[CHAMPION], LR_GRID["tri_hybrid_opt_v2"])

    def test_batch_order_reuses_real_task_ids_and_is_seed_reproducible(self):
        tasks = build_tasks(quick=False)
        left = tuple(Example(task, (1, 2), (3, 4)) for task in tasks["train_a"])
        right = tuple(Example(task, (1, 2, 3), (4, 5)) for task in tasks["train_b"])
        one = batch_sequence(left, right, 4, 84)
        repeat = batch_sequence(left, right, 4, 84)
        different = batch_sequence(left, right, 5, 84)
        self.assertEqual(one, repeat)
        self.assertNotEqual(one, different)
        self.assertEqual(Counter(row.task.id for pair in one[:32] for row in pair),
                         {row.task.id: 1 for row in left + right})
        self.assertEqual(batch_info(one[0])["target_tokens"], 4)
        self.assertEqual(batch_info(one[0])["sha256"], digest_json([row.pair for row in one[0]]))


if __name__ == "__main__":
    unittest.main()
