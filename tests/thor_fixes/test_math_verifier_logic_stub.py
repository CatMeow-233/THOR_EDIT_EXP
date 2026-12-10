# -*- coding: utf-8 -*-
"""
判定器 is_equiv 的「控制流程」回歸測試（R2-main-verl-4-1、R3-vf-verl-1、
R2-main-tools-1、R3-dense-main-tools-1），不需要真的 math_verify，系統 Python 也會執行。

做法：載入兩支真檔案時，用一個假的 math_verify 取代，模擬真 parse 的關鍵行為：
- 字串被 $…$ 包住 → 回傳完整內容（模擬 LaTeX 抽取成功）
- 沒有定界符 → 只抽出開頭整數；開頭不是數字就回傳 []（正是造成假陽性／假陰性的行為）
假 verify：兩邊都非空而且相等才為 True（verify([], []) 為 False，與真的一致）。

因此測到的是 is_equiv 本身的邏輯：
- 有沒有把字串包回 $…$（假陽性）
- parse 為空時有沒有走 strip_string 備援（假陰性）
- 文字答案與空字串的防護
真實 math_verify 的語意比對由 test_verl_math_verifier.py / test_inference_math_verifier.py 負責。
"""
import os
import re
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402


def _fake_math_verify():
    fake = types.ModuleType("math_verify")

    def parse(s):
        if len(s) >= 2 and s.startswith("$") and s.endswith("$"):
            inner = s[1:-1]
            return [inner] if inner else []
        m = re.match(r"-?\d+", s)
        return [int(m.group(0))] if m else []

    def verify(a, b):
        return bool(a) and bool(b) and a == b

    fake.parse, fake.verify = parse, verify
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
    # (pred, gt, 期望) —— 前兩組是假陽性、接著是假陰性、最後是必須維持的防護
    ("2\\sqrt{3}", "2\\sqrt{2}", False),
    ("10^{5}", "10^{3}", False),
    ("[-2,7]", "[-2, 7]", True),
    ("p-q", "p - q", True),
    ("\\dfrac{\\sqrt{3}}{2}", "\\frac{\\sqrt{3}}{2}", True),
    ("\\text{east}", "\\text{seat}", False),
    ("hours", "minutes", False),
    ("12", "13", False),
]


class _Base:
    LOADER = None
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.m = _load(cls.LOADER)

    def test_is_equiv_control_flow(self):
        got = [(p, g, bool(self.m.is_equiv(p, g))) for p, g, _ in CASES]
        self.assertEqual(got, CASES)


class TestVerlLogic(_Base, unittest.TestCase):
    LOADER = staticmethod(_loader.load_verl_math_verifier)


class TestInferenceLogic(_Base, unittest.TestCase):
    LOADER = staticmethod(_loader.load_inference_math_verifier)


if __name__ == "__main__":
    unittest.main()
