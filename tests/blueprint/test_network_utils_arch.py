"""network.utils.arch_candidates 與 cnn_benchmark 的測試。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from network.utils.arch_candidates import (AttentionCandidate, CandidateOperator, CausalConvCandidate,  # noqa: E402
                                           MinimalLiquidCell, MinimalSelectiveSSM, NegativeLabelRule,
                                           default_candidates, label_negatives, profile_candidate)
from network.utils.cnn_benchmark import SmallCNN, make_synthetic_shapes, run_image_benchmark  # noqa: E402


class FakeTimer:
    """每呼叫一次前進 1 毫秒的假計時器（測試不斷言真實牆鐘時間）。"""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.001
        return self.t


class CandidateOperatorTest(unittest.TestCase):
    def test_unified_interface_shapes_and_minimal_flags(self):
        torch.manual_seed(0)
        x = torch.randn(2, 9, 16)
        for op in default_candidates(16):
            self.assertIsInstance(op, CandidateOperator)
            with torch.no_grad():
                y = op(x)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(torch.isfinite(y).all())
            self.assertGreater(op.num_params(), 0)
        self.assertTrue(MinimalSelectiveSSM.minimal)
        self.assertTrue(MinimalLiquidCell.minimal)
        self.assertFalse(AttentionCandidate.minimal)

    def test_parallel_forward_matches_streaming_steps(self):
        torch.manual_seed(1)
        x = torch.randn(2, 11, 16)
        for op in (AttentionCandidate(16), CausalConvCandidate(16)):
            with torch.no_grad():
                parallel = op(x)
                streamed = CandidateOperator.forward(op, x)
            self.assertTrue(torch.allclose(parallel, streamed, atol=1e-5), op.name)

    def test_state_bytes_scaling_from_real_tensors(self):
        torch.manual_seed(2)
        profiles = {op.name: profile_candidate(op, seq_lens=(8, 16, 32), timer=FakeTimer())
                    for op in default_candidates(16)}
        att = [r["state_bytes"] for r in profiles["attention"]["scaling"]]
        self.assertEqual(att, [2 * 8 * 16 * 4, 2 * 16 * 16 * 4, 2 * 32 * 16 * 4])  # KV 快取線性增長
        for name in ("ssm_minimal", "liquid_minimal", "conv"):
            sizes = {r["state_bytes"] for r in profiles[name]["scaling"]}
            self.assertEqual(len(sizes), 1, name)  # 狀態大小固定
        self.assertEqual(profiles["ssm_minimal"]["state_bytes"], 16 * 8 * 4)
        # 假計時器：每次量測恰好 1 毫秒，證明時間來自注入的計時器
        self.assertAlmostEqual(profiles["conv"]["scaling"][0]["time_ms"], 1.0, places=6)

    def test_negative_labels_for_state(self):
        torch.manual_seed(3)
        rule = NegativeLabelRule(max_state_bytes=3000, max_state_growth_exponent=0.5)
        labels = {op.name: label_negatives(profile_candidate(op, seq_lens=(8, 16, 32), timer=FakeTimer()), rule)
                  for op in default_candidates(16)}
        self.assertEqual(labels["attention"], ["state_too_large", "state_grows_with_length"])
        for name in ("ssm_minimal", "liquid_minimal", "conv"):
            self.assertEqual(labels[name], [], name)
        # 對照：門檻全部關掉時，注意力候選不會被貼標籤
        off = NegativeLabelRule(max_state_bytes=None, max_state_growth_exponent=None)
        att = profile_candidate(AttentionCandidate(16), seq_lens=(8, 16, 32), timer=FakeTimer())
        self.assertEqual(label_negatives(att, off), [])

    def test_negative_labels_for_time(self):
        quadratic = {"state_bytes": 10, "step_time_ms": 0.5,
                     "scaling": [{"seq_len": n, "time_ms": (n / 8) ** 2, "state_bytes": 10} for n in (8, 16, 32)]}
        linear = {"state_bytes": 10, "step_time_ms": 0.01,
                  "scaling": [{"seq_len": n, "time_ms": n / 8, "state_bytes": 10} for n in (8, 16, 32)]}
        rule = NegativeLabelRule(max_state_bytes=None, max_state_growth_exponent=None,
                                 max_step_time_ms=0.1, max_time_growth_exponent=1.5)
        self.assertEqual(label_negatives(quadratic, rule), ["time_too_long", "time_superlinear"])
        self.assertEqual(label_negatives(linear, rule), [])  # 對照


class CnnBenchmarkTest(unittest.TestCase):
    def test_synthetic_data_is_generated_and_split(self):
        x1, y1 = make_synthetic_shapes(64, torch.Generator().manual_seed(0))
        x2, y2 = make_synthetic_shapes(64, torch.Generator().manual_seed(0))
        x3, _ = make_synthetic_shapes(64, torch.Generator().manual_seed(1))
        self.assertEqual(x1.shape, (64, 1, 12, 12))
        self.assertTrue(torch.equal(x1, x2) and torch.equal(y1, y2))
        self.assertFalse(torch.equal(x1, x3))
        self.assertEqual(torch.bincount(y1).tolist(), [16, 16, 16, 16])

    def test_cnn_beats_chance_and_shuffled_label_control_does_not(self):
        res = run_image_benchmark({"cnn": lambda: SmallCNN(4, 8)}, seed=0, epochs=10)
        self.assertEqual(res["chance"], 0.25)
        acc = res["candidates"][0]["heldout_accuracy"]
        self.assertGreater(acc, res["chance"] + 0.2)
        # 對照：打亂訓練標籤後，留出準確率回到隨機猜測附近
        ctrl = run_image_benchmark({"cnn": lambda: SmallCNN(4, 8)}, seed=0, epochs=10, shuffle_labels=True)
        self.assertLess(ctrl["candidates"][0]["heldout_accuracy"], res["chance"] + 0.12)
        self.assertTrue(ctrl["shuffled_train_labels"])


if __name__ == "__main__":
    unittest.main()
