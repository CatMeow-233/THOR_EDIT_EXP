"""network.utils.bridges 的測試（EfficientFFN、CREST-Margin、SPARC 讀出頭、AutoClip），以及 network.demo 冒煙測試。"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from network.utils import bridges  # noqa: E402


class BridgeTest(unittest.TestCase):
    def test_efficient_ffn_matches_unfused_swiglu(self):
        torch.manual_seed(0)
        gate, up, down = nn.Linear(6, 12, bias=False), nn.Linear(6, 12, bias=False), nn.Linear(12, 6, bias=False)
        fused = bridges.efficient_ffn_from_projections(gate, up, down)
        self.assertEqual(type(fused).__name__, "FusedSwiGLUMLP")
        x = torch.randn(4, 6)
        with torch.no_grad():
            self.assertTrue(torch.allclose(fused(x), down(F.silu(gate(x)) * up(x)), atol=1e-6))
            # 對照：拿掉 gate 的激活（錯誤的公式）就對不上
            self.assertFalse(torch.allclose(fused(x), down(gate(x) * up(x)), atol=1e-3))

    def test_crest_margin_routes_or_falls_back(self):
        torch.manual_seed(1)
        base = nn.Linear(4, 4)
        experts = [nn.Linear(4, 4), nn.Linear(4, 4)]
        protos = torch.zeros(2, 1, 4)
        protos[0, 0, 0] = 1.0
        protos[1, 0, 1] = 1.0
        router = bridges.crest_margin_router(base, experts, protos, min_similarity=0.5, margin=0.1)
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        with torch.no_grad():
            slots = router.route(x).tolist()
            out = router(x)
        self.assertEqual(slots, [0, 1, -1])
        with torch.no_grad():
            self.assertTrue(torch.allclose(out[0], experts[0](x[0])))
            self.assertTrue(torch.allclose(out[2], base(x[2])))  # 差距不足 margin：退回 base
        # 對照：base 與專家共用儲存體時，既有元件會拒絕
        with self.assertRaises(ValueError):
            bridges.crest_margin_router(base, [base, experts[0]], protos)

    def test_sparc_readout_forward_and_calibration(self):
        torch.manual_seed(2)
        readout = bridges.sparc_readout(5, [(0, 1), (2, 3, 4)])
        h = torch.randn(20, 5)
        with torch.no_grad():
            self.assertEqual(readout(h).shape, (20, 5))
        calib = readout.fit_calibration(h, torch.arange(20) % 5)
        self.assertEqual(calib["active_heads"], 2)
        # 對照：區塊沒有完整覆蓋類別編號時被拒絕
        with self.assertRaises(ValueError):
            bridges.sparc_readout(5, [(0, 1), (3,)])

    def test_bridge_report_all_available(self):
        rows = bridges.bridge_report(seed=0)
        self.assertEqual([r["request_term"] for r in rows][:3], ["EfficientFFN", "CREST-Margin", "SPARC 讀出頭"])
        for row in rows:
            self.assertTrue(row["available"], row)
            self.assertIn("research_rl.", row["symbol"])

    def test_missing_module_gives_clear_error(self):
        with self.assertRaises(bridges.BridgeUnavailable) as ctx:
            bridges._import("research_rl.no_such_module_xyz", "Nothing")
        self.assertIn("no_such_module_xyz", str(ctx.exception))


class NetworkDemoTest(unittest.TestCase):
    def test_demo_runs_and_has_dashboard_keys(self):
        from network import demo
        payload = demo.run(seed=0)
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        res = payload["results"]
        self.assertFalse(res["guard_norm"]["has_parameters"])
        self.assertFalse(res["guard_norm"]["has_buffers"])
        for case in res["guard_norm"]["cases"]:
            self.assertIn("input_norm", case)
            self.assertIn("output_norm", case)
        bpb = res["bpb"]
        self.assertAlmostEqual(bpb["coarse"]["bpb"], bpb["fine"]["bpb"], places=9)
        self.assertGreater(bpb["fine"]["tokens"], bpb["coarse"]["tokens"])
        self.assertLess(bpb["fine"]["loss_per_token"], bpb["coarse"]["loss_per_token"])
        names = {row["name"] for row in res["arch_candidates"]}
        self.assertEqual(names, {"attention", "ssm_minimal", "liquid_minimal", "conv"})
        for row in res["arch_candidates"]:
            for key in ("minimal", "params", "state_bytes", "step_time_ms", "scaling", "negative_labels", "note"):
                self.assertIn(key, row)
        cnn = res["cnn_benchmark"]
        for key in ("dataset", "n_train", "n_heldout", "n_classes", "chance", "candidates"):
            self.assertIn(key, cnn)
        for row in res["bridges"]:
            self.assertEqual(set(row) >= {"request_term", "symbol", "available", "note"}, True)


if __name__ == "__main__":
    unittest.main()
