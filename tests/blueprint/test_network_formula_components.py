"""network.formula 元件層級測試（藍圖第五章）。

涵蓋：激活彩票提取（植入已知神經元的網路、鉤子清乾淨）、符號公式稀疏擬合（已知公式＋雜訊、
錯誤基函數庫對照）、公式二進位編碼往返、回插手術逐位還原（含 −0.0）、位元組計算、路徑模仿器。
每個測試自己設定種子（本地 Generator），不更改全域預設值。
"""

import math
import os
import subprocess
import sys
import unittest

import torch

from network.formula.distiller import BasisLibrary, SymbolicFormula, SymbolicFormulaDistiller, nmse
from network.formula.imitator import PathImitator
from network.formula.surgery import PlugBackSurgery
from network.formula.ticket import ActivationTicketExtractor, count_hooks
from network.formula.toy import TinyMLP

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _planted_net():
    """8 個隱藏神經元：#1 只對 x1>0 激活、#4 只對 x2>0、#6 只對 x1<0，其餘全死（偏置 −5）。"""
    net = TinyMLP(2, 8, 1, seed=0)
    with torch.no_grad():
        net.fc1.weight.zero_()
        net.fc1.bias.fill_(-5.0)
        net.fc1.weight[1] = torch.tensor([3.0, 0.0]); net.fc1.bias[1] = 0.0
        net.fc1.weight[4] = torch.tensor([0.0, 2.0]); net.fc1.bias[4] = 0.0
        net.fc1.weight[6] = torch.tensor([-1.5, 0.0]); net.fc1.bias[6] = 0.0
        net.fc2.weight.fill_(0.5)
    return net.eval()


class TestActivationTicket(unittest.TestCase):
    def test_planted_neurons_are_selected_per_problem(self):
        net = _planted_net()
        g = torch.Generator().manual_seed(0)
        probe_a = torch.rand(256, 2, generator=g) + 0.1  # 問題 A：兩個輸入都為正
        probe_b = -(torch.rand(256, 2, generator=g) + 0.1)  # 問題 B：兩個輸入都為負
        ex = ActivationTicketExtractor(net, "act")
        ta = ex.extract(probe_a, mass=0.99)
        tb = ex.extract(probe_b, mass=0.99)
        self.assertEqual(ta.neuron_indices, [1, 4])
        self.assertEqual(tb.neuron_indices, [6])
        self.assertEqual(int(ta.mask.sum()), 2)
        self.assertEqual(ta.layer_width, 8)
        # 對照：固定 top_k 但問題錯了，選不到 #6
        self.assertNotIn(6, ex.extract(probe_a, top_k=3).neuron_indices[:2])

    def test_sufficiency_rule_gives_minimal_sufficient_set(self):
        net = _planted_net()
        x = torch.rand(256, 2, generator=torch.Generator().manual_seed(1)) + 0.1
        ex = ActivationTicketExtractor(net, "act")
        t = ex.extract(x, sufficiency=1e-6)
        self.assertEqual(t.neuron_indices, [1, 4])
        self.assertLessEqual(t.sufficiency_error, 1e-6)
        # 對照：少一個神經元就不足以重現輸出
        self.assertGreater(ex.keep_only_error(x, [1], 8), 0.05)

    def test_hooks_removed_after_use_and_on_error(self):
        net = _planted_net()
        sentinel = net.fc2.register_forward_hook(lambda m, i, o: None)  # 使用者自己的鉤子要保留
        before = count_hooks(net)
        ex = ActivationTicketExtractor(net, "act")
        x = torch.rand(64, 2, generator=torch.Generator().manual_seed(2))
        ex.extract(x, mass=0.9)
        ex.extract(x, sufficiency=1e-3)
        self.assertEqual(count_hooks(net), before)
        for m in net.modules():
            self.assertEqual(len(m._forward_pre_hooks), 0)

        # 前向途中拋錯，鉤子仍須移除
        def boom(_m, _i, _o):
            raise RuntimeError("boom")
        h = net.fc2.register_forward_hook(boom)
        with self.assertRaises(RuntimeError):
            ex.collect(x)
        h.remove()
        self.assertEqual(count_hooks(net), before)
        sentinel.remove()
        self.assertEqual(count_hooks(net), 0)

    def test_merge_copies_exact_weights_into_host_slots(self):
        donor = _planted_net()
        host = TinyMLP(2, 8, 1, seed=3)
        info = ActivationTicketExtractor.merge_into(donor, host, [1, 4], "fc1", "fc2", host_slots=[0, 7])
        self.assertTrue(torch.equal(host.fc1.weight[0], donor.fc1.weight[1]))
        self.assertTrue(torch.equal(host.fc1.weight[7], donor.fc1.weight[4]))
        self.assertEqual(float(host.fc2.weight[0, 7]), float(donor.fc2.weight[0, 4]))
        self.assertEqual(info["params_moved"], 2 * (2 + 1 + 1) + 1)
        with self.assertRaises(ValueError):
            ActivationTicketExtractor.merge_into(donor, TinyMLP(2, 9, 1), [1], "fc1", "fc2")


class TestSymbolicDistiller(unittest.TestCase):
    @staticmethod
    def _data(n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(n, 3, generator=g) * 2 - 1
        y = 1.5 * x[:, 0] - 0.8 * x[:, 1] * x[:, 2] + 0.5 * torch.sin(math.pi * x[:, 0])
        return x, y + 0.01 * torch.randn(n, generator=g)

    def test_recovers_known_formula_on_unseen_inputs(self):
        x, y = self._data(2000, 0)
        xh, yh = self._data(1000, 1)
        d = SymbolicFormulaDistiller(seed=0)
        f = d.fit(x, y)
        names = dict(zip(f.term_names(), f.coefs.tolist()))
        # 不斷言完整項集合：x1 與 sin(π·x1) 可被 x1/(1+x1²) 別名取代（5 個新種子中有 1 個如此）。
        # 只斷言不會被別名取代的乘積項、稀疏度與留出誤差。
        self.assertIn("x2·x3", names)
        self.assertAlmostEqual(names["x2·x3"], -0.8, delta=0.05)
        self.assertLessEqual(f.n_terms, 4)
        he = d.evaluate(xh, yh)
        self.assertLess(he, 0.002)
        self.assertGreater(d.report["library_size"], 50)
        # 對照：只用線性項的庫，在留出資料上明顯變差
        lin = SymbolicFormulaDistiller(families=("linear",), seed=0)
        lin.fit(x, y)
        self.assertGreater(lin.evaluate(xh, yh), 20 * he)

    def test_formula_operator_and_text(self):
        lib = BasisLibrary(2)
        ids = [t.term_id for t in lib.terms if t.name in ("x1", "x1·x2")]
        f = SymbolicFormula(lib, ids, [2.0, -1.0], 0.5)
        x = torch.tensor([[1.0, 2.0], [0.5, -1.0]])
        out = f(x)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.allclose(out, torch.tensor([0.5, 2.0])))
        self.assertIn("x1·x2", f.text())
        self.assertTrue(f.text().startswith("y = "))

    def test_binary_encoding_round_trip_is_exact(self):
        x, y = self._data(800, 2)
        f = SymbolicFormulaDistiller(seed=0).fit(x, y)
        blob = f.to_bytes()
        self.assertEqual(len(blob), 9 + 6 * f.n_terms)
        self.assertEqual(f.n_bytes(), len(blob))
        g = SymbolicFormula.from_bytes(blob)
        self.assertEqual(g.term_ids, f.term_ids)
        self.assertTrue(torch.equal(g(x), f(x)))
        self.assertEqual(g.to_bytes(), blob)
        with self.assertRaises(ValueError):
            SymbolicFormula.from_bytes(blob + b"\x00")

    def test_shuffled_control_is_worse(self):
        x, y = self._data(1500, 3)
        f = SymbolicFormulaDistiller(seed=0).fit(x, y)
        s = f.shuffled()
        self.assertEqual(s.term_ids, f.term_ids)
        self.assertLess(nmse(f(x), y), 0.01)
        self.assertGreater(nmse(s(x), y), 0.3)


class TestPlugBackSurgery(unittest.TestCase):
    def test_restore_is_bit_exact_including_negative_zero(self):
        net = TinyMLP(3, 10, 1, seed=4)
        with torch.no_grad():
            net.fc1.weight[2, 1] = -0.0  # −0.0 與 0.0 用 torch.equal 分不出來，要用位元組比對
            net.fc2.weight[0, 5] = -0.0
        before = PlugBackSurgery.state_bytes(net)
        x = torch.rand(32, 3, generator=torch.Generator().manual_seed(4))
        y0 = net(x).detach().clone()
        s = PlugBackSurgery(net, [2, 5, 7], "fc1", "fc2")
        lib = BasisLibrary(3)
        s.apply(SymbolicFormula(lib, [0], [1.0], 0.0))
        self.assertTrue(s.active)
        self.assertEqual(count_hooks(net), 1)
        self.assertNotEqual(PlugBackSurgery.state_bytes(net), before)
        self.assertTrue(torch.all(net.fc1.weight[[2, 5, 7]] == 0))
        self.assertTrue(torch.all(net.fc2.weight[:, [2, 5, 7]] == 0))
        s.restore()
        self.assertEqual(PlugBackSurgery.state_bytes(net), before)
        self.assertEqual(count_hooks(net), 0)
        self.assertTrue(torch.equal(net(x), y0))
        # −0.0 的符號位要還原
        self.assertEqual(math.copysign(1.0, float(net.fc1.weight[2, 1])), -1.0)

    def test_byte_accounting(self):
        net = TinyMLP(3, 10, 2, seed=5)
        s = PlugBackSurgery(net, [0, 1, 2, 3], "fc1", "fc2")
        self.assertEqual(s.replaced_params(), 4 * 3 + 4 + 4 * 2)
        self.assertEqual(s.replaced_bytes(), s.replaced_params() * 4)

    def test_context_manager_restores_on_error(self):
        net = TinyMLP(2, 6, 1, seed=6)
        before = PlugBackSurgery.state_bytes(net)
        with self.assertRaises(RuntimeError):
            with PlugBackSurgery(net, [1, 2], "fc1", "fc2").apply():
                raise RuntimeError("中途失敗")
        self.assertEqual(PlugBackSurgery.state_bytes(net), before)


class TestPathImitator(unittest.TestCase):
    def test_imitator_generalises_and_beats_constant(self):
        g = torch.Generator().manual_seed(7)
        x = torch.rand(1500, 2, generator=g) * 2 - 1
        xh = torch.rand(500, 2, generator=g) * 2 - 1
        f = lambda z: torch.tanh(2 * z[:, 0]) * z[:, 1] + 0.3 * z[:, 0]  # noqa: E731
        imit = PathImitator(2, hidden=8, seed=0)
        rep = imit.fit(x, f(x), steps=800)
        self.assertLess(rep["train_error"], 0.02)
        he = imit.evaluate(xh, f(xh))
        self.assertLess(he, 0.03)
        self.assertGreater(nmse(torch.full((500,), float(f(x).mean())), f(xh)), 0.9)
        self.assertLess(imit.n_params, 40)


class TestLightImport(unittest.TestCase):
    def test_package_import_is_lazy(self):
        code = ("import sys, network.formula as F; "
                "print(int(any(m.startswith('network.formula.') for m in sys.modules)))")
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "0")


if __name__ == "__main__":
    unittest.main()
