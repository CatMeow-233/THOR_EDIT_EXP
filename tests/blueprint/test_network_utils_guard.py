"""network.utils.guard_norm：無狀態硬規則穩定層的測試（含原版 AutoClip 對照）。"""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from network.utils.guard_norm import StatelessGuardNorm, stateless_clip_grad_  # noqa: E402


def batch(seed):
    return torch.randn(16, 8, generator=torch.Generator().manual_seed(seed))


class StatelessGuardNormTest(unittest.TestCase):
    def test_has_no_parameters_buffers_or_state(self):
        guard = StatelessGuardNorm()
        self.assertEqual(list(guard.parameters()), [])
        self.assertEqual(list(guard.buffers()), [])
        self.assertEqual(guard.state_dict(), {})
        # 對照：常見的可訓練正規化層有參數（會隨梯度漂移）
        self.assertGreater(len(list(nn.LayerNorm(8).parameters())), 0)

    def test_normal_input_passes_and_spike_row_is_capped(self):
        guard = StatelessGuardNorm(percentile=50.0, multiple=4.0)
        x = batch(0)
        self.assertTrue(torch.equal(guard(x), x))
        spiky = x.clone()
        spiky[3] *= 100.0
        y, rep = guard.forward_with_report(spiky)
        self.assertEqual(rep["rows_scaled"], 1)
        self.assertAlmostEqual(float(y[3].norm()), rep["row_limit"], places=3)
        others = torch.arange(16) != 3
        self.assertTrue(torch.equal(y[others], spiky[others]))
        # 對照：沒有穩定層時，暴增的那一列原封不動地傳下去
        self.assertGreater(float(spiky[3].norm()), 20 * rep["row_limit"] / 4)

    def test_nonfinite_inputs_become_finite(self):
        guard = StatelessGuardNorm(max_abs=100.0)
        x = batch(1)
        x[0, 0], x[1, 1], x[2, 2] = float("nan"), float("inf"), float("-inf")
        y, rep = guard.forward_with_report(x)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(rep["nonfinite_replaced"], 3)
        self.assertEqual(float(y[0, 0]), 0.0)

    def test_output_does_not_depend_on_history(self):
        guard = StatelessGuardNorm()
        x = batch(2)
        x[5] *= 50.0
        first = guard(x)
        for seed in range(5):
            guard(batch(10 + seed) * 1e3)  # 中間餵各種不同的資料
        self.assertTrue(torch.equal(first, guard(x)))

    def test_autoclip_control_depends_on_history(self):
        # 對照：原版 AutoClip（research_rl.wild_path_lab.tri_hybrid_opt）有歷史，
        # 參數與 Adafactor 狀態完全相同、只改歷史時，同一步的裁剪結果不同。
        from network.utils.bridges import autoclip_optimizer
        torch.manual_seed(0)
        model = nn.Linear(4, 2)
        opt = autoclip_optimizer(model, clip_window=8, clip_warmup=2)
        x = torch.randn(8, 4, generator=torch.Generator().manual_seed(1))
        for _ in range(4):
            opt.zero_grad()
            model(x).pow(2).mean().backward()
            opt.step()
        self.assertEqual(len(opt.state["candidate_norm_history"]), 4)
        factors, weights = [], []
        for scale in (1.0, 0.01):
            m2 = copy.deepcopy(model)
            o2 = autoclip_optimizer(m2, clip_window=8, clip_warmup=2)
            o2.load_state_dict(copy.deepcopy(opt.state_dict()))
            o2.state["candidate_norm_history"] = [v * scale for v in opt.state["candidate_norm_history"]]
            o2.zero_grad()
            m2(x).pow(2).mean().backward()
            o2.step()
            factors.append(o2.last_step_evidence["clip_factor"])
            weights.append(m2.weight.detach().clone())
        self.assertNotAlmostEqual(factors[0], factors[1], places=3)
        self.assertFalse(torch.equal(weights[0], weights[1]))

    def test_uniform_blowup_needs_absolute_cap(self):
        # 已知限制：整批一起變大時，相對規則不會觸發；只有絕對上限擋得住
        x = batch(3) * 100.0
        self.assertTrue(torch.equal(StatelessGuardNorm()(x), x))
        capped = StatelessGuardNorm(max_row_norm=20.0)(x)
        self.assertLessEqual(float(capped.norm(dim=-1).max()), 20.0 + 1e-4)


class StatelessClipGradTest(unittest.TestCase):
    def test_spiky_and_nonfinite_gradients(self):
        torch.manual_seed(0)
        layers = [nn.Linear(4, 4) for _ in range(4)]
        params = [p for layer in layers for p in layer.parameters()]
        for p in params:
            p.grad = torch.randn_like(p) * 0.1
        params[0].grad.mul_(1000.0)
        params[1].grad[0] = float("nan")  # params[1] 是偏置（4 個元素），只放 1 個 NaN
        grads_copy = [p.grad.clone() for p in params]
        rep = stateless_clip_grad_(params, percentile=50.0, multiple=4.0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in params))
        self.assertEqual(rep["nonfinite_replaced"], 1)
        self.assertLessEqual(float(params[0].grad.norm()), rep["limit"] * (1 + 1e-5))
        # 同樣的梯度再做一次，結果完全相同（沒有歷史）
        for p, g in zip(params, grads_copy):
            p.grad = g.clone()
        rep2 = stateless_clip_grad_(params, percentile=50.0, multiple=4.0)
        self.assertEqual(rep["limit"], rep2["limit"])

    def test_global_max_norm(self):
        torch.manual_seed(1)
        p = nn.Parameter(torch.zeros(10))
        p.grad = torch.full((10,), 10.0)
        stateless_clip_grad_([p], percentile=100.0, multiple=1.0, max_norm=1.0)
        self.assertAlmostEqual(float(p.grad.norm()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
