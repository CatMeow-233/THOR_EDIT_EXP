# -*- coding: utf-8 -*-
"""
判定器 is_equiv 的「控制流程」回歸測試（R2-main-verl-4-1、R3-vf-verl-1、
R2-main-tools-1、R3-dense-main-tools-1），不需要真的 math_verify，系統 Python 也會執行。

做法：載入兩支真檔案時，用一個假的 math_verify 取代，模擬真 parse 的關鍵行為：
- 字串被 $…$ 包住 → 回傳 [內容, 內容]（模擬 LaTeX 抽取成功，兩個元素）
- 沒有定界符 → 只抽出開頭整數；開頭不是數字就回傳 []（正是造成假陽性／假陰性的行為）
假 verify：兩邊都非空而且第一個元素相等才為 True（verify([], []) 為 False，與真的一致）。

因此測到的是 is_equiv 本身的邏輯：
- 有沒有把字串包回 $…$（假陽性），且沒有「含字母就退回不包 $」的分支（甲的漏洞）
- parse 為空時有沒有走 strip_string 備援（假陰性）
- 兩個字母以上的純字母答案不交給解析（乙的漏洞）、空字串防護、整數標準答案
另外檢查兩支檔案都硬匯入 math_verify：缺套件時載入必須丟 ImportError，不可靜默退回。
真實 math_verify 的語意比對由 test_verl_math_verifier.py / test_inference_math_verifier.py 負責。
"""
import os
import re
import sys
import types
import unittest
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402


def _fake_math_verify():
    fake = types.ModuleType("math_verify")

    @dataclass(frozen=True)
    class NormalizationConfig:
        units: bool = True

    @dataclass(frozen=True)
    class LatexExtractionConfig:
        normalization_config: NormalizationConfig = NormalizationConfig()

    def parse(s, extraction_config=None):
        if len(s) >= 2 and s.startswith("$") and s.endswith("$"):
            inner = s[1:-1]
            # 真的 parse 回傳 [sympy 物件, 字串]；這裡用字串代替 sympy 物件
            return [inner, inner] if inner else []
        m = re.match(r"-?\d+", s)
        return [int(m.group(0)), m.group(0)] if m else []

    def verify(a, b):
        return bool(a) and bool(b) and a[0] == b[0]

    fake.parse, fake.verify, fake.LatexExtractionConfig = parse, verify, LatexExtractionConfig
    return fake


def _load(loader):
    saved = sys.modules.get("math_verify")
    sys.modules["math_verify"] = _fake_math_verify()
    try:
        return loader()
    finally:
        if saved is None:
            sys.modules.pop("math_verify", None)
        else:
            sys.modules["math_verify"] = saved


CASES = [
    # (pred, gt, 期望)
    # 原本的開頭整數假陽性
    ("2\\sqrt{3}", "2\\sqrt{2}", False),
    ("10^{5}", "10^{3}", False),
    # 甲字母分支重新打開的假陽性（退回不包 $ 的 parse 只比開頭整數）
    ("2ab", "2ac", False),
    ("3xy", "3xz", False),
    ("2\\sqrt{3}\\text{ ft}", "2\\sqrt{2}", False),
    # 原本的假陰性（parse 為空時沒走備援）
    ("[-2,7]", "[-2, 7]", True),
    ("p-q", "p - q", True),
    ("\\dfrac{\\sqrt{3}}{2}", "\\frac{\\sqrt{3}}{2}", True),
    # 字母分支的假陰性
    ("ab+c", "ab + c", True),
    ("\\frac{ab}{2}", "\\frac{a b}{2}", True),
    # 純字母答案不交給解析（乙會判 east == seat）
    ("\\text{east}", "\\text{seat}", False),
    ("ABCD", "DCBA", False),
    # 空字串防護、整數標準答案
    ("hours", "minutes", False),
    ("\\$", "\\%", False),
    ("6", 6, True),
    ("12", "13", False),
]


class _Base:
    LOADER = None
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.m = _load(cls.LOADER)

    def test_is_equiv_control_flow(self):
        def judge(p, g):
            try:
                return bool(self.m.is_equiv(p, g))
            except Exception as e:  # 原版遇到整數標準答案會丟 AttributeError
                return "EXC:%s" % type(e).__name__
        got = [(p, g, judge(p, g)) for p, g, _ in CASES]
        self.assertEqual(got, CASES)


class TestVerlLogic(_Base, unittest.TestCase):
    LOADER = staticmethod(_loader.load_verl_math_verifier)


class TestInferenceLogic(_Base, unittest.TestCase):
    LOADER = staticmethod(_loader.load_inference_math_verifier)


class TestHardImport(unittest.TestCase):
    """math_verify 必須硬匯入：缺套件時直接 ImportError，不可像乙一樣靜默退回 SymPy。"""

    def _assert_import_error(self, loader):
        saved = sys.modules.get("math_verify", None)
        had = "math_verify" in sys.modules
        sys.modules["math_verify"] = None  # 讓 import math_verify 丟 ImportError
        try:
            with self.assertRaises(ImportError):
                loader()
        finally:
            if had:
                sys.modules["math_verify"] = saved
            else:
                sys.modules.pop("math_verify", None)

    def test_verl_hard_import(self):
        self._assert_import_error(_loader.load_verl_math_verifier)

    def test_inference_hard_import(self):
        self._assert_import_error(_loader.load_inference_math_verifier)


if __name__ == "__main__":
    unittest.main()
