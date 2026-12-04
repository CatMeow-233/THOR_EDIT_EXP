"""traditional.fallback 與 traditional.closed_form 的測試，以及 traditional.demo 的冒煙測試。"""

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from traditional.closed_form import RidgeClosedForm, fit_linear_head_  # noqa: E402
from traditional.fallback import AnomalyRule, TraditionalFallbackCorrector  # noqa: E402


def linear_task(seed, n=128, d=8, pure_noise=False):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen)
    if pure_noise:
        return x, torch.randn(n, 1, generator=gen), gen
    w = torch.randn(d, 1, generator=gen)
    return x, x @ w + 0.05 * torch.randn(n, 1, generator=gen), gen


class AnomalyRuleTest(unittest.TestCase):
    def test_detects_three_triggers(self):
        rule = AnomalyRule(spike_factor=3.0, spike_window=5, plateau_patience=5, plateau_min_rel_improvement=1e-3)
        self.assertEqual(rule.detect([1.0, 0.9, float("nan")]), "nonfinite")
        self.assertEqual(rule.detect([1.0, 0.9, float("inf")]), "nonfinite")
        self.assertEqual(rule.detect([1.0, 0.9, 0.8, 0.7, 0.6, 5.0]), "spike")
        self.assertEqual(rule.detect([1.0, 0.5] + [0.5] * 6), "plateau")

    def test_healthy_history_is_not_flagged(self):
        # 對照：穩定下降的 loss 不觸發任何規則
        rule = AnomalyRule(spike_factor=3.0, spike_window=5, plateau_patience=5)
        history = [1.0 * 0.9 ** i for i in range(30)]
        self.assertIsNone(rule.detect(history))
        self.assertIsNone(rule.detect([]))
        # 規則可設定：關掉 NaN 檢查後就不回報
        self.assertIsNone(AnomalyRule(check_nonfinite=False).detect([1.0, float("nan")]))


class FallbackCorrectorTest(unittest.TestCase):
    def _corrupted(self, seed):
        torch.manual_seed(seed)
        x, y, gen = linear_task(seed)
        model = nn.Linear(8, 1)
        fit_linear_head_(model, x, y)
        with torch.no_grad():
            model.weight.add_(3.0 * torch.randn(model.weight.shape, generator=gen))
        return model, x, y

    def test_spike_is_recovered_by_sgd_corrections(self):
        model, x, y = self._corrupted(0)
        corr = TraditionalFallbackCorrector(n_corrections=5, lr=0.1, max_grad_norm=None)
        out = corr.correct(model, lambda: (model(x) - y).pow(2).mean(), trigger="spike")
        self.assertEqual(out["decision"], "recovered")
        self.assertEqual(len(out["corrections"]), 5)
        for row in out["corrections"]:
            self.assertLess(row["loss_after"], row["loss_before"])

    def test_wrong_setting_fails_to_recover(self):
        # 對照：同一個壞掉的模型，學習率小到沒有作用 → 沒有明顯改善 → 早停並還原
        model, x, y = self._corrupted(0)
        before = copy.deepcopy(model.state_dict())
        corr = TraditionalFallbackCorrector(n_corrections=5, lr=1e-7, max_grad_norm=None)
        out = corr.correct(model, lambda: (model(x) - y).pow(2).mean(), trigger="spike")
        self.assertEqual(out["decision"], "early_stop")
        self.assertTrue(out["rolled_back_after_early_stop"])
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))

    def test_pure_noise_plateau_early_stops(self):
        torch.manual_seed(1)
        x, y, _ = linear_task(1, pure_noise=True)
        model = nn.Linear(8, 1)
        fit_linear_head_(model, x, y, lam=0.0)  # 已在最小平方最佳解：真的沒有可改善的空間
        out = TraditionalFallbackCorrector(n_corrections=5, lr=0.05).correct(
            model, lambda: (model(x) - y).pow(2).mean(), trigger="plateau")
        self.assertEqual(out["decision"], "early_stop")
        self.assertGreaterEqual(out["final_loss"], out["reference_loss"] * 0.999)

    def test_nan_without_snapshot_early_stops_and_is_json_safe(self):
        torch.manual_seed(2)
        x, y, _ = linear_task(2)
        model = nn.Linear(8, 1)
        with torch.no_grad():
            model.weight[0, 0] = float("nan")
        out = TraditionalFallbackCorrector(n_corrections=3).correct(
            model, lambda: (model(x) - y).pow(2).mean(), trigger="nonfinite")
        self.assertEqual(out["decision"], "early_stop")
        self.assertIsNone(out["corrections"][0]["loss_before"])
        self.assertEqual(out["corrections"][0]["nonfinite"], "nan")
        json.dumps(out, allow_nan=False)  # 不可拋錯

    def test_nan_with_snapshot_recovers(self):
        torch.manual_seed(2)
        x, y, _ = linear_task(2)
        model = nn.Linear(8, 1)
        snapshot = copy.deepcopy(model.state_dict())
        with torch.no_grad():
            model.weight[0, 0] = float("nan")
        out = TraditionalFallbackCorrector(n_corrections=3, lr=0.1).correct(
            model, lambda: (model(x) - y).pow(2).mean(), trigger="nonfinite", last_good_state=snapshot)
        self.assertTrue(out["restored_last_good_state"])
        self.assertEqual(out["decision"], "recovered")
        self.assertTrue(torch.isfinite(model.weight).all())


    def test_failed_correction_after_snapshot_rolls_back_to_snapshot_not_nan(self):
        # 還原快照後修正失敗（學習率大到溢位）→ 早停時應退回快照，而不是退回 NaN 權重
        torch.manual_seed(2)
        x, y, _ = linear_task(2)
        model = nn.Linear(8, 1)
        snapshot = copy.deepcopy(model.state_dict())
        with torch.no_grad():
            model.weight[0, 0] = float("nan")
        out = TraditionalFallbackCorrector(n_corrections=3, lr=1e30, max_grad_norm=None).correct(
            model, lambda: (model(x) - y).pow(2).mean(), trigger="nonfinite", last_good_state=snapshot)
        self.assertEqual(out["decision"], "early_stop")
        self.assertTrue(torch.isfinite(model.weight).all())
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, snapshot[k]))
        json.dumps(out, allow_nan=False)

class RidgeClosedFormTest(unittest.TestCase):
    def test_recovers_linear_weights_and_matches_lstsq(self):
        gen = torch.Generator().manual_seed(3)
        x = torch.randn(64, 5, generator=gen)
        w = torch.randn(5, generator=gen)
        y = x @ w + 2.0
        solver = RidgeClosedForm(0.0).fit(x, y)
        self.assertTrue(torch.allclose(solver.weight.reshape(-1), w, atol=1e-4))
        self.assertAlmostEqual(float(solver.bias), 2.0, places=4)
        ref = torch.linalg.lstsq(torch.cat([x, torch.ones(64, 1)], 1).double(), y.double().unsqueeze(1)).solution
        self.assertTrue(torch.allclose(solver.weight.double().reshape(-1), ref[:5, 0], atol=1e-4))

    def test_heldout_error_near_noise_floor_and_huge_lambda_control(self):
        gen = torch.Generator().manual_seed(4)
        w = torch.randn(10, generator=gen)

        def make(n):
            x = torch.randn(n, 10, generator=gen)
            return x, x @ w + 0.2 * torch.randn(n, generator=gen)

        x_tr, y_tr = make(200)
        x_te, y_te = make(200)  # 留出資料不參與擬合
        good = RidgeClosedForm(1e-2).fit(x_tr, y_tr).mse(x_te, y_te)
        self.assertLess(good, 0.08)  # 雜訊下限 0.04
        # 對照：λ 過大把權重壓到接近 0，留出誤差明顯變差
        bad = RidgeClosedForm(1e5).fit(x_tr, y_tr).mse(x_te, y_te)
        self.assertGreater(bad, 10 * good)

    def test_fit_linear_head_sets_module_weights(self):
        gen = torch.Generator().manual_seed(5)
        x = torch.randn(50, 3, generator=gen)
        y = x @ torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]) + torch.tensor([0.5, -0.5])
        head = nn.Linear(3, 2)
        fit_linear_head_(head, x, y, lam=0.0)
        with torch.no_grad():
            self.assertTrue(torch.allclose(head(x), y, atol=1e-4))

    def test_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            RidgeClosedForm().fit(torch.tensor([[float("nan")]]), torch.tensor([1.0]))


class TraditionalDemoTest(unittest.TestCase):
    def test_demo_runs_and_has_dashboard_keys(self):
        from traditional import demo
        payload = demo.run(seed=0)
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        self.assertEqual(set(payload), {"meta", "results", "caveats"})
        lit = payload["results"]["litmus"]
        for key in ("budget_kind", "budget", "candidate", "baseline", "within_budget", "score_name", "refusal_example"):
            self.assertIn(key, lit)
        self.assertIn("message", lit["refusal_example"])
        self.assertIsNotNone(lit["refusal_example"]["requested"])
        ridge = payload["results"]["ridge"]
        for key in ("n_train", "n_heldout", "train_error", "heldout_error", "lambda", "note"):
            self.assertIn(key, ridge)
        decisions = {c["decision"] for c in payload["results"]["fallback"]["cases"]}
        self.assertEqual(decisions, {"recovered", "early_stop"})


if __name__ == "__main__":
    unittest.main()
