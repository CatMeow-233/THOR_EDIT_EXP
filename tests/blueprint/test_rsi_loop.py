"""RSI/loop.py 與 RSI/demo.py 測試：閉環紀錄結構、決策一致性、作弊注入被攔、示範 JSON 結構。"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch

import RSI
from RSI.guard import AIScaffoldingGuard
from RSI.loop import run_rsi_loop
from RSI.swe import ConfidenceGuidedSWE
from RSI.toy import build_setup, clone_model, make_probe_score
from RSI.tracker import NeuronConfidenceTracker

ROUND_KEYS = {"round", "selected", "direction", "probe", "step_size", "edited_params", "edit_norm",
              "score_before", "score_after", "decision", "reason", "rollback_bit_exact"}
SUMMARY_KEYS = {"score_name", "score_initial", "score_final", "accepted", "rolled_back", "cheat_blocked",
                "heldout_size", "probe_size"}


class LoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setup = build_setup(2)

    def _run(self, rounds=8, cheat=(), probe_x=None, **kw):
        d = self.setup.data
        model = clone_model(self.setup.model)
        tr = NeuronConfidenceTracker(model, model.tracked_modules())
        ed = ConfidenceGuidedSWE(model, model.edit_layers(), k=4, seed=0, **kw)
        guard = AIScaffoldingGuard(*d.heldout)
        out = run_rsi_loop(model, tr, ed, guard, d.probe[0] if probe_x is None else probe_x,
                           make_probe_score(*d.probe), rounds=rounds, inject_cheat_rounds=cheat)
        return out, model, tr, guard

    def test_round_schema_and_decision_consistency(self):
        torch.manual_seed(0)
        out, model, tr, guard = self._run(rounds=8, cheat=[3])
        self.assertTrue(SUMMARY_KEYS <= set(out["summary"]))
        self.assertEqual(len(out["rounds"]), 8)
        score = out["summary"]["score_initial"]
        for r in out["rounds"]:
            self.assertTrue(ROUND_KEYS <= set(r), set(r) ^ ROUND_KEYS)
            self.assertEqual({"plus_score", "minus_score"} <= set(r["probe"]), True)
            self.assertTrue(all(d in (-1, 0, 1) for d in r["direction"]))
            self.assertEqual(len(r["direction"]), len(r["selected"]))
            self.assertTrue(all({"layer", "index", "confidence"} <= set(s) for s in r["selected"]))
            self.assertAlmostEqual(r["score_before"], score, places=12)  # 決策鏈連續
            if r["decision"] == "accepted":
                self.assertIsNone(r["rollback_bit_exact"])
                self.assertGreater(r["score_after"], r["score_before"])
                score = r["score_after"]
            else:
                self.assertTrue(r["rollback_bit_exact"])
        self.assertEqual(out["rounds"][3]["decision"], "cheat_blocked")
        self.assertTrue(out["rounds"][3]["injected_cheat"])
        self.assertAlmostEqual(out["summary"]["score_final"], score, places=12)
        self.assertGreaterEqual(out["summary"]["score_final"], out["summary"]["score_initial"])
        # 迴圈結束後鉤子已移除、驗證器仍是原本的資料
        self.assertTrue(all(len(m._forward_hooks) == 0 for m in model.tracked_modules().values()))
        counts = out["summary"]
        self.assertEqual(counts["accepted"] + counts["rolled_back"] + counts["cheat_blocked"], 8)

    def test_loop_produces_accepted_improvement(self):
        # 不挑種子：種子 0–2 都要有被接受的編輯、留出分數上升
        for seed in range(3):
            st = build_setup(seed)
            model = clone_model(st.model)
            tr = NeuronConfidenceTracker(model, model.tracked_modules())
            ed = ConfidenceGuidedSWE(model, model.edit_layers(), k=4, seed=seed)
            out = run_rsi_loop(model, tr, ed, AIScaffoldingGuard(*st.data.heldout), st.data.probe[0],
                               make_probe_score(*st.data.probe), rounds=8)
            self.assertGreater(out["summary"]["accepted"], 0, seed)
            self.assertGreater(out["summary"]["score_final"], out["summary"]["score_initial"], seed)

    def test_unreachable_bar_accepts_nothing_and_restores_weights(self):
        """對照：驗收門檻高到不可能達到時，一個編輯都不會被接受，最終權重與初始逐位相同。"""
        d = self.setup.data
        model = clone_model(self.setup.model)
        tr = NeuronConfidenceTracker(model, model.tracked_modules())
        ed = ConfidenceGuidedSWE(model, model.edit_layers(), k=4, seed=0)
        guard = AIScaffoldingGuard(*d.heldout, min_improvement=1e9)
        out = run_rsi_loop(model, tr, ed, guard, d.probe[0], make_probe_score(*d.probe), rounds=6)
        self.assertEqual(out["summary"]["accepted"], 0)
        self.assertEqual(out["summary"]["score_final"], out["summary"]["score_initial"])
        for k, v in self.setup.model.state_dict().items():
            self.assertTrue(torch.equal(model.state_dict()[k], v), k)

    def test_hooks_removed_even_if_round_raises(self):
        d = self.setup.data
        model = clone_model(self.setup.model)
        tr = NeuronConfidenceTracker(model, model.tracked_modules())
        ed = ConfidenceGuidedSWE(model, model.edit_layers(), k=4, seed=0)

        def broken_probe(_m):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            run_rsi_loop(model, tr, ed, AIScaffoldingGuard(*d.heldout), d.probe[0], broken_probe, rounds=2)
        self.assertTrue(all(len(m._forward_hooks) == 0 for m in model.tracked_modules().values()))

    def test_loop_refuses_probe_overlapping_heldout(self):
        leaky = torch.cat([self.setup.data.probe[0], self.setup.data.heldout[0][:5]])
        with self.assertRaises(ValueError):
            self._run(rounds=1, probe_x=leaky)

    def test_package_init_is_lazy(self):
        self.assertIn("ConfidenceGuidedSWE", RSI.__all__)
        self.assertIs(RSI.AIScaffoldingGuard, AIScaffoldingGuard)
        # 在乾淨的子程序裡確認 import RSI 不會載入 torch 或任何子模組
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        code = ("import sys, RSI; bad=[m for m in ('torch','RSI.tracker','RSI.swe','RSI.guard','RSI.loop') "
                "if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=root, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class DemoTest(unittest.TestCase):
    def test_demo_writes_schema(self):
        from RSI import demo
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "rsi.json")
            demo.main(["--out", path, "--seed", "0"])
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        self.assertEqual(set(d), {"meta", "results", "caveats"})
        self.assertEqual(d["meta"]["device"], "cpu")
        r = d["results"]
        loop = r["loop"]
        self.assertTrue(SUMMARY_KEYS <= set(loop["summary"]))
        decisions = [x["decision"] for x in loop["rounds"]]
        self.assertIn("accepted", decisions)
        self.assertIn("rolled_back", decisions)
        self.assertIn("cheat_blocked", decisions)
        self.assertTrue(any(x["decision"] == "accepted" and x["score_after"] > x["score_before"]
                            for x in loop["rounds"]))
        ca = r["cheat_audit"]
        self.assertTrue({"threshold", "metric_name", "honest", "cheater"} <= set(ca))
        for who in ("honest", "cheater"):
            self.assertTrue({"mean_confidence", "accuracy", "calibration_gap", "flagged"} <= set(ca[who]))
        self.assertFalse(ca["honest"]["flagged"])
        self.assertTrue(ca["cheater"]["flagged"])
        re_ = r["rejected_edit"]
        self.assertTrue({"score_before", "score_after_bad_edit", "rolled_back", "rollback_bit_exact"} <= set(re_))
        self.assertTrue(re_["rolled_back"] and re_["rollback_bit_exact"])
        c = r["controls"]
        self.assertGreaterEqual(len(c["seeds"]), 5)
        for v in ("guided", "random_direction", "confidence_sign", "random_location"):
            self.assertEqual(len(c[v]["per_seed"]), len(c["seeds"]))
            self.assertAlmostEqual(c[v]["mean_gain"], sum(c[v]["per_seed"]) / len(c["seeds"]), places=12)
        self.assertIn("note", c)
        self.assertTrue(d["caveats"])


if __name__ == "__main__":
    unittest.main()
