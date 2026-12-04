"""traditional.litmus：同預算照妖鏡的測試（每個成功案例旁都有對照）。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from traditional.litmus import (Budget, BudgetMismatchError, LitmusBaselineEvaluator,  # noqa: E402
                                LitmusContender)


class FakeClock:
    """假時鐘：只有測試呼叫 advance 時才前進。"""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, dt):
        self.now += dt


def greedy_forward_contender(name, value=1.0):
    """一直前向直到被評估器擋下的參賽方（測試評估器能否強制預算）。"""

    def train(meter):
        meter.artifact = value
        while True:
            meter.forward(lambda: torch.ones(1))

    return LitmusContender(name, train, lambda artifact: artifact)


class LitmusForwardBudgetTest(unittest.TestCase):
    def test_forward_budget_is_enforced_by_evaluator(self):
        ev = LitmusBaselineEvaluator(score_name="s", higher_is_better=True)
        res = ev.compare(greedy_forward_contender("a", 2.0), greedy_forward_contender("b", 1.0),
                         Budget("forward_passes", 7))
        # 參賽方想無限前向，但評估器在第 7 次之後拒絕
        self.assertEqual(res["candidate"]["forwards"], 7)
        self.assertEqual(res["baseline"]["forwards"], 7)
        self.assertTrue(res["candidate"]["stopped_by_budget"])
        self.assertTrue(res["within_budget"])
        self.assertEqual(res["winner"], "a")

    def test_unequal_budgets_are_refused_with_difference(self):
        # 對照：同一對參賽方，只要預算不相等就必須拒絕並說明差多少
        ev = LitmusBaselineEvaluator(score_name="s", higher_is_better=True)
        with self.assertRaises(BudgetMismatchError) as ctx:
            ev.compare(greedy_forward_contender("a"), greedy_forward_contender("b"),
                       Budget("forward_passes", 60), baseline_budget=Budget("forward_passes", 40))
        msg = str(ctx.exception)
        self.assertIn("+20", msg)
        self.assertIn("60", msg)
        self.assertIn("40", msg)
        self.assertEqual(ctx.exception.requested["baseline"]["amount"], 40)

    def test_different_budget_kinds_are_refused(self):
        ev = LitmusBaselineEvaluator(score_name="s", higher_is_better=True)
        with self.assertRaises(BudgetMismatchError):
            ev.compare(greedy_forward_contender("a"), greedy_forward_contender("b"),
                       Budget("forward_passes", 10), baseline_budget=Budget("wall_clock_sec", 10))

    def test_equal_explicit_budget_is_accepted(self):
        ev = LitmusBaselineEvaluator(score_name="s", higher_is_better=False)
        res = ev.compare(greedy_forward_contender("a", 2.0), greedy_forward_contender("b", 1.0),
                         Budget("forward_passes", 3), baseline_budget=Budget("forward_passes", 3))
        self.assertEqual(res["winner"], "b")  # 分數越低越好


class LitmusWallClockTest(unittest.TestCase):
    def _ticking(self, name, clock, step, value):
        def train(meter):
            meter.artifact = value
            while not meter.exhausted():
                meter.forward(clock.advance, step)
            return value
        return LitmusContender(name, train, lambda a: a)

    def test_wall_clock_with_injected_clock(self):
        clock = FakeClock()
        ev = LitmusBaselineEvaluator(score_name="acc", higher_is_better=True, clock=clock)
        res = ev.compare(self._ticking("a", clock, 0.5, 0.9), self._ticking("b", clock, 0.25, 0.8),
                         Budget("wall_clock_sec", 5.0))
        self.assertAlmostEqual(res["candidate"]["used"], 5.0)
        self.assertEqual(res["candidate"]["forwards"], 10)
        self.assertEqual(res["baseline"]["forwards"], 20)
        self.assertTrue(res["within_budget"])
        self.assertEqual(res["winner"], "a")

    def test_overrun_is_flagged_and_no_winner(self):
        # 對照：一次前向就吃掉 3 倍預算的參賽方，被標成超出預算，且不判勝負
        clock = FakeClock()
        ev = LitmusBaselineEvaluator(score_name="acc", higher_is_better=True, clock=clock)
        res = ev.compare(self._ticking("slow", clock, 15.0, 0.99), self._ticking("b", clock, 0.5, 0.5),
                         Budget("wall_clock_sec", 5.0))
        self.assertFalse(res["candidate"]["within_budget"])
        self.assertTrue(res["baseline"]["within_budget"])
        self.assertFalse(res["within_budget"])
        self.assertIsNone(res["winner"])


class LitmusStateBytesTest(unittest.TestCase):
    def _holder(self, name, n_floats, value):
        def train(meter):
            torch.manual_seed(0)
            w = torch.randn(n_floats)
            meter.hold_state(w, w[:10], w.view(-1, 1))  # 同一儲存體的視圖不可重複計算
            return value
        return LitmusContender(name, train, lambda a: a)

    def test_state_bytes_measured_from_tensors(self):
        ev = LitmusBaselineEvaluator(score_name="s", higher_is_better=True)
        res = ev.compare(self._holder("small", 1000, 0.7), self._holder("tiny", 100, 0.6), Budget("state_bytes", 4096))
        self.assertEqual(res["candidate"]["used"], 4000.0)  # 1000 個 float32，由評估器量測
        self.assertEqual(res["baseline"]["used"], 400.0)
        self.assertEqual(res["winner"], "small")

    def test_state_over_budget_gets_no_winner(self):
        # 對照：狀態超出預算者即使分數較高也不能贏
        ev = LitmusBaselineEvaluator(score_name="s", higher_is_better=True)
        res = ev.compare(self._holder("big", 2000, 0.99), self._holder("tiny", 100, 0.6), Budget("state_bytes", 4096))
        self.assertFalse(res["candidate"]["within_budget"])
        self.assertIsNone(res["winner"])

    def test_missing_state_declaration_is_not_within_budget(self):
        ev = LitmusBaselineEvaluator(score_name="s", higher_is_better=True)
        silent = LitmusContender("silent", lambda meter: 1.0, lambda a: a)
        res = ev.compare(silent, self._holder("tiny", 100, 0.6), Budget("state_bytes", 4096))
        self.assertIsNone(res["candidate"]["used"])
        self.assertFalse(res["candidate"]["within_budget"])

    def test_invalid_budget_rejected(self):
        with self.assertRaises(ValueError):
            Budget("tokens", 10)
        with self.assertRaises(ValueError):
            Budget("forward_passes", 0)


if __name__ == "__main__":
    unittest.main()
