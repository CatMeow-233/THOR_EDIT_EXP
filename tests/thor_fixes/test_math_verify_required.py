# -*- coding: utf-8 -*-
"""
math_verify 必須可匯入。

判定器的語意測試（test_verl_math_verifier.py、test_inference_math_verifier.py）在缺 math_verify
時會被 skipUnless 跳過；為了避免整組被悄悄跳過卻顯示綠燈，這支測試在缺套件時明確失敗。
兩支判定器都硬匯入 `from math_verify import parse, verify, LatexExtractionConfig`，
所以也檢查這三個名稱都存在（requirements 釘 math-verify==0.7.0）。
"""
import importlib
import unittest


class TestMathVerifyRequired(unittest.TestCase):
    def test_math_verify_importable(self):
        try:
            mv = importlib.import_module("math_verify")
        except ImportError as e:
            self.fail("math_verify 無法匯入（%r）：判定器的語意測試全部被跳過，請在裝有 "
                      "requirements 釘選版本 math-verify 的環境執行 tests/thor_fixes。" % e)
        for name in ("parse", "verify", "LatexExtractionConfig"):
            self.assertTrue(hasattr(mv, name), "math_verify 缺少 %s" % name)


if __name__ == "__main__":
    unittest.main()
