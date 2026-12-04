"""RL 套件：類 LoRA 低秩更新（合併一致、前向梯度估算）與五專家多標籤軟路由（含互斥單標籤對照）。"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from RL.low_rank import (LowRankLinear, LowRankUpdater, base_names, forward_gradient,  # noqa: E402
                         forward_gradient_variance, low_rank_names, make_low_rank_task, merge_low_rank,
                         merge_max_abs_diff, true_gradient, wrap_low_rank)
from RL.router import (EXPERTS, MultiLabelSoftRouter, SingleLabelRouter, combine_experts,  # noqa: E402
                       run_router_experiment)

mse = torch.nn.functional.mse_loss


class TestLowRank(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.base, (self.xt, self.yt), (self.xv, self.yv), (self.xs, self.ys) = make_low_rank_task(0)

    def test_merge_matches_and_naive_merge_does_not(self):
        model = wrap_low_rank(self.base, rank=4, alpha=8.0, init_b_std=0.05, seed=0)
        merged = merge_low_rank(model)
        self.assertLess(merge_max_abs_diff(model, merged, self.xv), 1e-5)
        self.assertIsInstance(merged[0], torch.nn.Linear)
        # 對照：忘了乘 alpha/rank 的錯誤合併，輸出明顯不同
        wrong = merge_low_rank(model)
        with torch.no_grad():
            for i in (0, 2):
                layer = model[i]
                wrong[i].weight.copy_(layer.base.weight + layer.lora_b @ layer.lora_a)
        self.assertGreater(merge_max_abs_diff(model, wrong, self.xv), 1e-3)

    def test_backprop_update_keeps_base_frozen_and_lowers_heldout_loss(self):
        model = wrap_low_rank(self.base, rank=4, init_b_std=0.02, seed=0)
        with torch.no_grad():
            test_before = float(mse(model(self.xs), self.ys))
        frozen = {k: p.clone() for k, p in model.named_parameters() if k in base_names(model)}
        lora0 = {k: p.clone() for k, p in model.named_parameters() if k in low_rank_names(model)}
        self.assertTrue(all(not p.requires_grad for k, p in model.named_parameters() if k in frozen))
        with torch.no_grad():
            before = float(mse(model(self.xv), self.yv))
        out = LowRankUpdater(model, lr=1e-2).fit(lambda f: mse(f(self.xt), self.yt),
                                                 lambda f: mse(f(self.xv), self.yv), max_steps=150)
        self.assertLess(out["val_loss_best"], before * 0.1)
        with torch.no_grad():  # 完全留出的 test 也下降
            self.assertLess(float(mse(model(self.xs), self.ys)), test_before * 0.1)
        for k, p in model.named_parameters():
            if k in frozen:
                self.assertTrue(torch.equal(p, frozen[k]), k)
        # 對照：低秩因子確實被改動（否則 loss 不可能下降）
        self.assertTrue(any(not torch.equal(p, lora0[k]) for k, p in model.named_parameters() if k in lora0))
        # 合併後仍一致
        self.assertLess(merge_max_abs_diff(model, merge_low_rank(model), self.xv), 1e-5)

    def test_forward_only_update_lowers_loss_without_backward(self):
        def run(sign):
            base, train, val, test = make_low_rank_task(0)
            model = wrap_low_rank(base, rank=4, init_b_std=0.02, seed=0)
            updater = LowRankUpdater(model, lr=1e-2, direction="forward", n_samples=4, seed=0, patience=1000)
            if sign < 0:  # 對照：把估算方向反號（等於做梯度上升）
                original = updater._set_grads

                def flipped(loss_fn):
                    original(loss_fn)
                    for p in updater.params:
                        p.grad.neg_()

                updater._set_grads = flipped
            with torch.no_grad():
                start = float(mse(model(test[0]), test[1]))
            out = updater.fit(lambda f: mse(f(train[0]), train[1]), lambda f: mse(f(val[0]), val[1]), max_steps=60)
            with torch.no_grad():  # fit 結束時已還原到驗證集最佳狀態；在完全留出的 test 上評分
                end = float(mse(model(test[0]), test[1]))
            return start, end, out

        start, end, out = run(+1)
        self.assertLess(end, start)
        self.assertEqual(out["backward_calls"], 0)
        self.assertEqual(out["forward_calls"], 60 * 4 * 2)
        # val_history[-1] 是最後一步（未經挑選）的驗證 loss；60 步純前向實測約降 18%，要求至少降 10%
        self.assertLess(out["val_history"][-1], 0.9 * out["val_loss_start"])
        _, _, flipped = run(-1)
        # 對照：反號方向讓驗證 loss 上升
        self.assertGreater(flipped["val_history"][-1], flipped["val_loss_start"])

    def test_bridged_lora_projection_matches_low_rank_linear(self):
        from RL._bridge import bridge

        projection_cls = bridge("research_rl.blackbox_tlc_nsr.qwen_experts", "_LoRAProjection")
        torch.manual_seed(0)
        dense = torch.nn.Linear(12, 6)
        ours = LowRankLinear(dense, rank=3, alpha=6.0, generator=torch.Generator().manual_seed(0))
        theirs = projection_cls(dense, 3, 6.0, torch.Generator().manual_seed(0))
        with torch.no_grad():
            ours.lora_b.normal_()
            theirs.a.copy_(ours.lora_a)
            theirs.b.copy_(ours.lora_b)
        x = torch.randn(5, 12)
        self.assertEqual(theirs.scale, ours.scale)
        self.assertTrue(torch.allclose(ours(x), theirs(x), atol=1e-6))
        # 對照：關掉原版的低秩分支後輸出就不同
        theirs.enabled = False
        self.assertFalse(torch.allclose(ours(x), theirs(x), atol=1e-3))

    def test_forward_estimators_are_unbiased_on_tiny_layer(self):
        torch.manual_seed(1)
        model = torch.nn.Sequential(LowRankLinear(torch.nn.Linear(8, 4), rank=2, init_b_std=0.3,
                                                  generator=torch.Generator().manual_seed(1)))
        x, y = torch.randn(32, 8), torch.randn(32, 4)
        names = low_rank_names(model)
        loss_fn = lambda f: mse(f(x), y)  # noqa: E731
        truth = torch.cat([g.reshape(-1) for g in true_gradient(model, names, loss_fn)])
        for mode in ("antithetic", "jvp"):
            many, _ = forward_gradient(model, names, loss_fn, n_samples=800, mode=mode,
                                       generator=torch.Generator().manual_seed(2))
            one, _ = forward_gradient(model, names, loss_fn, n_samples=1, mode=mode,
                                      generator=torch.Generator().manual_seed(2))
            cos_many = torch.nn.functional.cosine_similarity(torch.cat([g.reshape(-1) for g in many]), truth, dim=0)
            cos_one = torch.nn.functional.cosine_similarity(torch.cat([g.reshape(-1) for g in one]), truth, dim=0)
            self.assertGreater(float(cos_many), 0.95, mode)
            # 對照：只用一個方向時遠不準
            self.assertLess(float(cos_one), float(cos_many), mode)

    def test_low_rank_forward_gradient_variance_is_lower_than_full(self):
        model = wrap_low_rank(self.base, rank=4, init_b_std=0.02, seed=0)
        loss_fn = lambda f: mse(f(self.xt), self.yt)  # noqa: E731
        low = forward_gradient_variance(model, low_rank_names(model), loss_fn, trials=24, seed=0)
        full = forward_gradient_variance(model, base_names(model), loss_fn, trials=24, seed=0)
        self.assertLess(low["dimension"], full["dimension"])
        self.assertLess(low["normalized_mse"], full["normalized_mse"])
        # 理論上單方向高斯估算器的正規化 MSE 約為 d+1；實測應落在同一量級
        self.assertGreater(low["normalized_mse"], 0.3 * low["dimension"])
        self.assertLess(low["normalized_mse"], 3.0 * low["dimension"])


class TestFiveExpertRouter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_router_experiment(seed=0, steps=200)

    def test_experts_and_sample_shapes(self):
        self.assertEqual(self.result["experts"], ["寫作", "寫詩", "中文", "英文", "翻譯"])
        for s in self.result["samples"]:
            self.assertEqual(len(s["target"]), 5)
            self.assertEqual(len(s["soft"]), 5)
            self.assertEqual(len(s["single_label"]), 5)
            self.assertAlmostEqual(sum(s["single_label"]), 1.0, places=2)

    def test_chinese_poetry_activates_both_axes_only_with_soft_routing(self):
        sample = next(s for s in self.result["samples"] if s["label"] == "中文+寫詩")
        zh, poem = EXPERTS.index("中文"), EXPERTS.index("寫詩")
        self.assertGreaterEqual(sample["soft"][zh], 0.5)
        self.assertGreaterEqual(sample["soft"][poem], 0.5)
        self.assertGreater(sum(sample["soft"]), 1.5)  # 多標籤：強度不必加總為 1
        # 對照：互斥單標籤路由，語言軸專家拿不到
        self.assertLess(sample["single_label"][zh], 0.5)

    def test_control_single_label_starves_one_axis_on_crossed_heldout(self):
        control = self.result["control"]
        self.assertGreater(control["crossed_heldout_samples"], 50)
        self.assertGreaterEqual(control["soft"], 0.9)
        self.assertLessEqual(control["single_label"], 0.1)
        self.assertEqual(control["single_label_symbol"], "research_rl.tlc_rote_sparc.rote_router.RoteRouter")
        push = control["language_logit_push_at_init"]
        self.assertGreater(push["soft"], 0)  # 軟路由：語言專家被往上推
        self.assertLess(push["single_label"], 0)  # 單標籤：語言專家被往下壓

    def test_router_modules_and_combine(self):
        torch.manual_seed(0)
        x = torch.randn(3, 24)
        soft, single = MultiLabelSoftRouter(24), SingleLabelRouter(24)
        self.assertEqual(tuple(soft(x).shape), (3, 5))
        self.assertTrue(torch.allclose(single(x).sum(-1), torch.ones(3)))
        outs = torch.randn(5, 3, 7)
        strengths = torch.tensor([[1.0, 0, 1.0, 0, 0], [0.2, 0, 0, 0.3, 0], [0, 0, 0, 0, 0]])
        mixed = combine_experts(outs, strengths)
        self.assertTrue(torch.allclose(mixed[0], (outs[0, 0] + outs[2, 0]) / 2, atol=1e-6))
        self.assertTrue(torch.allclose(mixed[1], 0.2 * outs[0, 1] + 0.3 * outs[3, 1], atol=1e-6))
        self.assertTrue(torch.allclose(mixed[2], torch.zeros(7)))


if __name__ == "__main__":
    unittest.main()
