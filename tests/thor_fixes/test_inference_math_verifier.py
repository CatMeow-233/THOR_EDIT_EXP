# -*- coding: utf-8 -*-
"""
inference/math_verifier.py 的 is_equiv 回歸測試
（R2-main-tools-1 假陽性、R3-dense-main-tools-1 假陰性）。與 verl 版使用同一組案例，
確認兩支檔案的修法一致。

- 假陽性：normalize 刪掉 $ 後，math_verify.parse 只從開頭抽出整數，
  2\\sqrt{3} 與 2\\sqrt{2}、10^{5} 與 10^{3} 被判相等。
- 假陰性：答案不以數字開頭時 parse 回傳 []，verify([], []) 為 False 直接回傳，
  strip_string 備援走不到；排版不同但正規化後相同的答案被判錯。

需要 math_verify；系統 Python 沒有時整組跳過（跳過不算通過）。
覆蓋 requirements 鎖定的 math-verify 0.7.0 和啟動包原先測試的 0.9.0。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

HAS_MV = _loader.has_module("math_verify")

from _verifier_cases import FALSE_NEGATIVES, FALSE_POSITIVES, UNCHANGED  # noqa: E402


@unittest.skipUnless(HAS_MV, "需要 math_verify")
class TestInferenceIsEquiv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _loader.load_inference_math_verifier()

    def test_false_positives_fixed(self):
        wrong = [(p, g) for p, g in FALSE_POSITIVES if self.m.is_equiv(p, g)]
        self.assertEqual(wrong, [], "這些不同的答案仍被判相等")

    def test_false_negatives_fixed(self):
        wrong = [(p, g) for p, g in FALSE_NEGATIVES if not self.m.is_equiv(p, g)]
        self.assertEqual(wrong, [], "這些相同的答案仍被判不等")

    def test_common_cases_unchanged(self):
        wrong = [(p, g, exp) for p, g, exp in UNCHANGED if bool(self.m.is_equiv(p, g)) != exp]
        self.assertEqual(wrong, [])

    def test_compute_score_boxed_false_positive(self):
        # 經過 compute_score 的完整路徑：\boxed{2\sqrt{3}} 對標準答案 2\sqrt{2} 不可得分
        resp = "Thus the answer is \\boxed{2\\sqrt{3}}."
        self.assertEqual(self.m.compute_score(resp, "2\\sqrt{2}"), 0.0)
        self.assertEqual(self.m.compute_score("so \\boxed{3\\pi}", "3"), 0.0)
        resp_ok = "Thus the answer is \\boxed{\\dfrac{\\sqrt{3}}{2}}."
        self.assertEqual(self.m.compute_score(resp_ok, "\\frac{\\sqrt{3}}{2}"), 1.0)

    def test_compute_score_integer_ground_truth(self):
        # 標準答案是整數 6：原版與甲因 AttributeError 被吞掉而給 0 分
        self.assertEqual(self.m.compute_score("so \\boxed{6}", 6), 1.0)

    def test_count_units_do_not_truncate_expressions(self):
        for verifier in (self.m, _loader.load_verl_math_verifier()):
            for pred, gt, expected in (
                ("3 apples", "3", True), ("1 apple", 1, True), ("17", "17 apples", True),
                ("4 apples", "3", False), ("3 apples + 1", "3", False), ("3 xy", "3", False),
                ("2ab", "2bc", False), ("2ab", "2", False), ("2ab", "2ba", True),
                ("2*sqrt(3)", "2*sqrt(2)", False), (r"2\sqrt{3}", r"2\sqrt{2}", False),
                (r"2\sqrt{3}\text{ apples}", r"2\sqrt{2}", False),
            ):
                with self.subTest(verifier=verifier.__name__, pred=pred, gt=gt):
                    self.assertEqual(verifier.is_equiv(pred, gt), expected)

    def test_same_verdicts_as_verl(self):
        # 兩支判定器的 is_equiv 必須逐組給出相同結果
        verl = _loader.load_verl_math_verifier()
        pairs = [(p, g) for p, g in FALSE_POSITIVES + FALSE_NEGATIVES] + [(p, g) for p, g, _ in UNCHANGED]
        diff = [(p, g) for p, g in pairs if bool(verl.is_equiv(p, g)) != bool(self.m.is_equiv(p, g))]
        self.assertEqual(diff, [])


if __name__ == "__main__":
    unittest.main()
