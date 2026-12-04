"""RSI/tracker.py 測試：鉤子可移除乾淨、只在記錄窗口內累積、統計與手算一致。"""

import unittest

import torch

from RSI.guard import AIScaffoldingGuard
from RSI.toy import build_setup, clone_model
from RSI.tracker import NeuronConfidenceTracker


class TrackerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setup = build_setup(0)

    def setUp(self):
        torch.manual_seed(0)
        self.model = clone_model(self.setup.model)
        self.data = self.setup.data

    def test_hooks_removed_cleanly(self):
        mods = self.model.tracked_modules()
        before = {n: len(m._forward_hooks) for n, m in mods.items()}
        tr = NeuronConfidenceTracker(self.model, mods).attach()
        tr.attach()  # 重複 attach 不可重複註冊
        for n, m in mods.items():
            self.assertEqual(len(m._forward_hooks), before[n] + 1)
        tr.observe(self.data.probe[0])
        tr.remove()
        for n, m in mods.items():
            self.assertEqual(len(m._forward_hooks), before[n])
        self.assertFalse(tr.attached)
        # 移除後前向輸出與從未掛鉤的模型逐位相同
        ref = clone_model(self.setup.model)
        x = self.data.test[0][:50]
        self.assertTrue(torch.equal(self.model(x), ref(x)))

    def test_context_manager_removes_hooks(self):
        mods = self.model.tracked_modules()
        with NeuronConfidenceTracker(self.model, mods) as tr:
            tr.observe(self.data.probe[0][:20])
            self.assertTrue(all(len(m._forward_hooks) == 1 for m in mods.values()))
        self.assertTrue(all(len(m._forward_hooks) == 0 for m in mods.values()))

    def test_records_model_confidence_and_matches_manual(self):
        tr = NeuronConfidenceTracker(self.model, self.model.tracked_modules()).attach()
        x = self.data.probe[0]
        conf = tr.observe(x)
        tr.remove()
        _, ref_conf = self.model.report(x)
        self.assertTrue(torch.allclose(conf, ref_conf.detach(), atol=1e-6))
        # 手算第一層的激活加權置信度
        with torch.no_grad():
            a = torch.relu(self.model.fc1(x)).double()
        c = ref_conf.detach().double()
        manual = (a.abs() * c[:, None]).sum(0) / a.abs().sum(0).clamp_min(1e-12)
        got = tr.neuron_confidence()["act1"].double()
        alive = a.abs().sum(0) > 0
        self.assertTrue(torch.allclose(got[alive], manual[alive], atol=1e-5))
        self.assertAlmostEqual(tr.mean_confidence, float(c.mean()), places=5)
        stats = tr.layer_stats()
        self.assertEqual(len(stats["act2"]["active_rate"]), self.model.fc2.out_features)

    def test_heldout_scoring_does_not_leak_into_stats(self):
        tr = NeuronConfidenceTracker(self.model, self.model.tracked_modules()).attach()
        tr.observe(self.data.probe[0])
        before = {k: v.clone() for k, v in tr.state_dict().items()}
        guard = AIScaffoldingGuard(*self.data.heldout)
        guard.score(self.model)
        guard.audit_calibration(self.model)
        self.model(self.data.test[0])  # 窗口外的任意前向
        after = tr.state_dict()
        tr.remove()
        self.assertEqual(before.keys(), after.keys())
        for k in before:
            self.assertTrue(torch.equal(before[k], after[k]), k)
        # 對照：在窗口內觀察留出資料，統計確實會改變（證明上面的檢查不是空的）
        tr.attach()
        tr.observe(self.data.heldout[0])
        tr.remove()
        self.assertFalse(torch.equal(before["act1.abs_sum"], tr.state_dict()["act1.abs_sum"]))

    def test_state_dict_roundtrip(self):
        tr = NeuronConfidenceTracker(self.model, self.model.tracked_modules()).attach()
        tr.observe(self.data.probe[0])
        sd = tr.state_dict()
        tr.observe(self.data.test[0])
        tr.load_state_dict(sd)
        tr.remove()
        for k, v in tr.state_dict().items():
            self.assertTrue(torch.equal(v, sd[k]))

    def test_observe_requires_attach(self):
        tr = NeuronConfidenceTracker(self.model, self.model.tracked_modules())
        with self.assertRaises(RuntimeError):
            tr.observe(self.data.probe[0])


if __name__ == "__main__":
    unittest.main()
