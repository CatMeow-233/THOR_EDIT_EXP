"""RSI/swe.py 測試：置信度只管定位與步長，方向由成對微擾決定；編輯可逐位還原。"""

import unittest

import torch

from RSI.swe import ConfidenceGuidedSWE
from RSI.toy import build_setup, clone_model, make_probe_score
from RSI.tracker import NeuronConfidenceTracker


def _conf(model, values=None):
    """構造固定的神經元置信度字典（全 0.9，指定位置覆寫）。"""
    out = {"act1": torch.full((model.fc1.out_features,), 0.9),
           "act2": torch.full((model.fc2.out_features,), 0.9)}
    for (layer, idx), v in (values or {}).items():
        out[layer][idx] = v
    return out


class SWETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setup = build_setup(1)

    def setUp(self):
        torch.manual_seed(0)
        self.model = clone_model(self.setup.model)
        self.probe_fn = make_probe_score(*self.setup.data.probe)

    def _editor(self, model=None, **kw):
        model = model or self.model
        return ConfidenceGuidedSWE(model, model.edit_layers(), **kw)

    def test_locate_picks_lowest_confidence(self):
        conf = _conf(self.model, {("act1", 5): 0.2, ("act2", 7): 0.1, ("act2", 1): 0.3})
        sel = self._editor(k=3).locate(conf)
        self.assertEqual([(s["layer"], s["index"]) for s in sel], [("act2", 7), ("act1", 5), ("act2", 1)])
        # 對照：隨機定位通常不會剛好選中這三個
        rnd = self._editor(k=3, location_mode="random", seed=3).locate(conf)
        self.assertNotEqual({(s["layer"], s["index"]) for s in rnd}, {("act2", 7), ("act1", 5), ("act2", 1)})

    def test_lower_confidence_gives_larger_step(self):
        conf = _conf(self.model, {("act1", 0): 0.2, ("act1", 1): 0.6})
        rec = self._editor(k=2, base_step=0.5).step(conf, self.probe_fn)
        steps = dict(zip([s["index"] for s in rec.selected], rec.step_sizes))
        self.assertAlmostEqual(steps[0], 0.5 * 0.8, places=6)
        self.assertAlmostEqual(steps[1], 0.5 * 0.4, places=6)
        self.assertGreater(steps[0], steps[1])

    def test_direction_independent_of_confidence(self):
        sel_a = [{"layer": "act1", "index": 3, "confidence": 0.10}, {"layer": "act2", "index": 4, "confidence": 0.20}]
        sel_b = [{"layer": "act1", "index": 3, "confidence": 0.70}, {"layer": "act2", "index": 4, "confidence": 0.95}]
        m_a, m_b = clone_model(self.model), clone_model(self.model)
        rec_a = self._editor(m_a, seed=5).propose_and_apply(sel_a, self.probe_fn)
        rec_b = self._editor(m_b, seed=5).propose_and_apply(sel_b, self.probe_fn)
        self.assertEqual(rec_a.direction, rec_b.direction)
        self.assertNotEqual(rec_a.step_sizes, rec_b.step_sizes)  # 置信度只改變步長

    def test_flipping_feedback_flips_direction(self):
        sel = [{"layer": "act1", "index": i, "confidence": 0.3} for i in range(4)]
        rec = self._editor(clone_model(self.model), seed=2).propose_and_apply(sel, self.probe_fn)
        neg = lambda m: -self.probe_fn(m)
        rec_neg = self._editor(clone_model(self.model), seed=2).propose_and_apply(sel, neg)
        self.assertTrue(all(d != 0 for d in rec.direction))
        self.assertEqual(rec_neg.direction, [-d for d in rec.direction])

    def test_confidence_sign_control_depends_only_on_confidence(self):
        sel_lo = [{"layer": "act1", "index": 3, "confidence": 0.1}]
        sel_hi = [{"layer": "act1", "index": 3, "confidence": 0.9}]
        ed = self._editor(clone_model(self.model), direction_mode="confidence")
        self.assertEqual(ed.propose_and_apply(sel_lo, self.probe_fn, mean_confidence=0.5).direction, [1])
        self.assertEqual(ed.propose_and_apply(sel_hi, self.probe_fn, mean_confidence=0.5).direction, [-1])

    def test_probe_direction_improves_probe_score_and_flip_control_does_not(self):
        # 置信度 0 → 步長 = base_step；令 base_step = probe_eps，則編輯後探針分數恰為 max(plus, minus)
        sel = [{"layer": "act2", "index": 6, "confidence": 0.0}]
        base = self.probe_fn(self.model)
        m1 = clone_model(self.model)
        rec = self._editor(m1, k=1, base_step=0.05, probe_eps=0.05, seed=4).propose_and_apply(sel, self.probe_fn)
        after = self.probe_fn(m1)
        self.assertAlmostEqual(after, max(rec.probe_plus[0], rec.probe_minus[0]), places=5)
        self.assertGreater(after, base)
        # 對照：同一個 δ、方向反轉 → 探針分數變差
        m2 = clone_model(self.model)
        self._editor(m2, k=1, base_step=0.05, probe_eps=0.05, seed=4).propose_and_apply(
            sel, self.probe_fn, flip_direction=True)
        self.assertLess(self.probe_fn(m2), base)

    def test_edit_record_and_revert_bit_exact(self):
        orig = {k: v.clone() for k, v in self.model.state_dict().items()}
        tr = NeuronConfidenceTracker(self.model, self.model.tracked_modules()).attach()
        tr.observe(self.setup.data.probe[0])
        nconf = tr.neuron_confidence()
        tr.remove()
        ed = self._editor(k=4)
        rec = ed.step(nconf, self.probe_fn)
        self.assertEqual(len(rec.selected), 4)
        self.assertEqual(len(rec.direction), 4)
        self.assertGreater(rec.edit_norm, 0)
        self.assertGreater(rec.edited_scalars, 0)
        self.assertTrue(any(not torch.equal(self.model.state_dict()[k], v) for k, v in orig.items()))
        ed.revert(rec)
        for k, v in orig.items():
            self.assertTrue(torch.equal(self.model.state_dict()[k], v), k)
        self.assertTrue(rec.reverted)
        self.assertIn("plus_score", rec.probe_summary())

    def test_probing_leaves_no_residual_when_direction_zero(self):
        # 探針函式恆回傳常數 → plus == minus → 方向 0，權重必須逐位不變
        orig = {k: v.clone() for k, v in self.model.state_dict().items()}
        sel = [{"layer": "act1", "index": 2, "confidence": 0.2}]
        rec = self._editor().propose_and_apply(sel, lambda m: 0.0)
        self.assertEqual(rec.direction, [0])
        for k, v in orig.items():
            self.assertTrue(torch.equal(self.model.state_dict()[k], v), k)


if __name__ == "__main__":
    unittest.main()
