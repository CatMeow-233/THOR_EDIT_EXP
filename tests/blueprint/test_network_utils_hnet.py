"""network.utils.hnet：動態分塊骨架與 BPB 防碎詞評測的測試。"""

import math
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from network.utils.hnet import (DynamicHNetChunker, bits_per_byte_from_segments,  # noqa: E402
                                boundaries_from_segments, compute_bits_per_byte, segment_nll, text_to_bytes)

TEXT = "Bytes, not tokens. 位元組才是分母。"


class ChunkerForwardTest(unittest.TestCase):
    def test_every_raw_byte_is_scored(self):
        torch.manual_seed(0)
        model = DynamicHNetChunker(d_model=16, n_layers=1, n_heads=2)
        raw = text_to_bytes(TEXT)
        self.assertNotEqual(len(raw), len(TEXT))  # 含中文：位元組數 ≠ 字元數
        nll, out = model.byte_nll(raw)
        self.assertEqual(nll.shape, (len(TEXT.encode("utf-8")),))
        self.assertEqual(out["logits"].shape, (1, len(raw), 256))
        self.assertTrue(bool(out["boundaries"][0, 0]))
        self.assertEqual(int(out["n_chunks"][0]), int(out["boundaries"].sum()))

    def test_causal_no_future_leakage(self):
        torch.manual_seed(1)
        model = DynamicHNetChunker(d_model=16, n_layers=2, n_heads=2, boundary_threshold=0.3).eval()
        raw = text_to_bytes(TEXT)
        j = 10
        changed = raw.clone()
        changed[j] = (int(changed[j]) + 7) % 256
        with torch.no_grad():
            a = model(model.model_inputs(raw))["logits"]
            b = model(model.model_inputs(changed))["logits"]
        # 位置 t 的輸入是 raw[t-1]；改 raw[j] 不可影響位置 ≤ j 的預測
        self.assertTrue(torch.allclose(a[:, :j + 1], b[:, :j + 1], atol=1e-6))
        # 對照：之後的位置確實受影響（模型真的有在看輸入）
        self.assertFalse(torch.allclose(a[:, j + 1:], b[:, j + 1:], atol=1e-6))

    def test_external_boundaries_and_threshold(self):
        torch.manual_seed(2)
        model = DynamicHNetChunker(d_model=16, n_layers=1, n_heads=2)
        inputs = model.model_inputs(text_to_bytes(TEXT))
        bnd = torch.zeros_like(inputs, dtype=torch.bool)
        bnd[0, ::4] = True
        out = model(inputs, boundaries=bnd)
        self.assertEqual(int(out["n_chunks"][0]), int(bnd.sum()))
        # 門檻越低切得越碎
        model.boundary_threshold = 0.0
        all_bytes = int(model(inputs)["n_chunks"][0])
        model.boundary_threshold = 1.01
        one_chunk = int(model(inputs)["n_chunks"][0])
        self.assertEqual(all_bytes, inputs.shape[1])
        self.assertEqual(one_chunk, 1)

    def test_boundary_scorer_receives_gradient(self):
        torch.manual_seed(3)
        model = DynamicHNetChunker(d_model=16, n_layers=1, n_heads=2)
        nll, _ = model.byte_nll(text_to_bytes(TEXT))
        nll.mean().backward()
        self.assertGreater(float(model.q_proj.weight.grad.abs().sum()), 0.0)

    def test_training_lowers_bpb_vs_untrained_control(self):
        torch.manual_seed(4)
        model = DynamicHNetChunker(d_model=16, n_layers=1, n_heads=2)
        raw = text_to_bytes(TEXT * 2)
        with torch.no_grad():
            before = compute_bits_per_byte(model.byte_nll(raw)[0].sum(), len(raw))
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(40):
            loss = model.byte_nll(raw)[0].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            after = compute_bits_per_byte(model.byte_nll(raw)[0].sum(), len(raw))
        # 未訓練（對照）約為 log2(256)=8 位元；訓練文字上的 BPB 應明顯下降
        self.assertGreater(before, 6.0)
        self.assertLess(after, before - 2.0)


class BitsPerByteTest(unittest.TestCase):
    def test_finer_segmentation_lowers_per_token_loss_but_not_bpb(self):
        torch.manual_seed(5)
        model = DynamicHNetChunker(d_model=16, n_layers=1, n_heads=2)
        raw_bytes = TEXT.encode("utf-8")
        with torch.no_grad():
            nll, _ = model.byte_nll(text_to_bytes(TEXT))
        nll = nll.double()
        coarse = re.findall(rb"\s*\S+|\s+", raw_bytes)
        fine = [bytes([b]) for b in raw_bytes]
        c_tok = segment_nll(nll, boundaries_from_segments(coarse))
        f_tok = segment_nll(nll, boundaries_from_segments(fine))
        # 每詞元 loss：切得越碎越「好看」
        self.assertLess(float(f_tok.mean()), float(c_tok.mean()) / 3)
        # BPB：完全不變（分母是原始位元組數）
        c_bpb = bits_per_byte_from_segments(c_tok, coarse, TEXT)
        f_bpb = bits_per_byte_from_segments(f_tok, fine, TEXT)
        self.assertAlmostEqual(c_bpb, f_bpb, places=10)
        self.assertAlmostEqual(c_bpb, float(nll.sum()) / (len(raw_bytes) * math.log(2)), places=10)
        # 對照：若錯用「詞元數」當分母，細切會讓指標大幅變好看——這正是要防的作弊
        per_token_bits_coarse = float(c_tok.sum()) / (len(coarse) * math.log(2))
        per_token_bits_fine = float(f_tok.sum()) / (len(fine) * math.log(2))
        self.assertLess(per_token_bits_fine, per_token_bits_coarse / 3)

    def test_rejects_wrong_denominators(self):
        raw = TEXT.encode("utf-8")
        segs = [raw[:5], raw[5:]]
        with self.assertRaises(ValueError):
            bits_per_byte_from_segments([1.0, 1.0], [raw[:5], raw[6:]], TEXT)  # 漏掉一個位元組
        with self.assertRaises(ValueError):
            compute_bits_per_byte(1.0, 0)
        with self.assertRaises(ValueError):
            compute_bits_per_byte(1.0, 3.5)
        with self.assertRaises(ValueError):
            compute_bits_per_byte(float("nan"), 10)
        self.assertAlmostEqual(bits_per_byte_from_segments([math.log(2) * 3, 0.0], segs, TEXT),
                               3 / len(raw), places=12)


if __name__ == "__main__":
    unittest.main()
