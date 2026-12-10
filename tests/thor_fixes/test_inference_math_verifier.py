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
本機實測用的是 math-verify 0.9.0（requirements 釘 0.7.0，0.7.0 未實測）。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

HAS_MV = _loader.has_module("math_verify")

# (pred, gt) 修改後必須判「不相等」：原本的假陽性
FALSE_POSITIVES = [
    ("2\\sqrt{3}", "2\\sqrt{2}"),
    ("2", "2\\sqrt{2}"),
    ("10^{5}", "10^{3}"),
    ("2^{10}", "2^{11}"),
    ("3\\pi", "3"),
    ("1.5\\times10^{3}", "1.5\\times10^{4}"),
]

# (pred, gt) 修改後必須判「相等」：原本的假陰性
FALSE_NEGATIVES = [
    ("\\dfrac{\\sqrt{3}}{2}", "\\frac{\\sqrt{3}}{2}"),
    ("\\sqrt3", "\\sqrt{3}"),
    ("\\sqrt{2}", "\\sqrt 2"),
    ("\\left(1,2\\right)", "(1,2)"),
    ("[-2,7]", "[-2, 7]"),
    ("\\{1,2\\}", "\\{1, 2\\}"),
    ("x^2+1", "x^2 + 1"),
    ("p-q", "p - q"),
    ("(-\\infty,3]", "(-\\infty, 3]"),
    ("\\frac{\\pi}{4}", "\\dfrac{\\pi}{4}"),
    ("(3,\\frac{\\pi}{2})", "\\left( 3, \\frac{\\pi}{2} \\right)"),
]

# 修改前後都必須維持的判定（防止修壞常見情形）
UNCHANGED = [
    ("\\frac{1}{2}", "\\dfrac12", True),
    ("\\frac{1}{2}", "0.5", True),
    ("3", "3.0", True),
    ("100000", "100,000", True),
    ("12", "13", False),
    ("\\frac{1}{2}", "\\frac{1}{3}", False),
    ("\\sqrt{3}", "\\sqrt{2}", False),
    ("3 apples", "3", True),
    ("\\text{east}", "\\text{seat}", False),
    ("abc", "cab", False),
    ("hours", "minutes", False),
    ("(1,2)", "(2,1)", False),
    ("(1,2]", "[1,2)", False),
]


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


if __name__ == "__main__":
    unittest.main()
