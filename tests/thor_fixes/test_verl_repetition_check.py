# -*- coding: utf-8 -*-
"""
F019 回歸測試：verl 判定器的重複偵測不可把沙盒輸出（```output ... ```）裡的
循環小數當成模型的退化重複。

使用檔案自帶 __main__ 範例裡的真實 response（5/13 的 228 位循環小數，答案 6）：
修改前 compute_score 在重複偵測就回傳 0.0；修改後應為 1.0。
對照組：輸出區塊「外」真的重複解碼，仍要判 0。

這條路徑的答案比對是 '6' 對 '6'，在 is_equiv 第一行就判定，不會呼叫 math_verify；
所以系統 Python 沒有 math_verify 時，用一個假的 math_verify 模組讓檔案能被載入。
"""
import ast
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

REL = os.path.join("verl", "utils", "reward_score", "math_verifier.py")


def _load_module():
    if _loader.has_module("math_verify"):
        return _loader.load_verl_math_verifier()
    fake = types.ModuleType("math_verify")

    def _unavailable(*a, **k):
        raise RuntimeError("假的 math_verify：本測試不應走到 parse/verify")

    fake.parse = fake.verify = _unavailable
    fake.LatexExtractionConfig = type("LatexExtractionConfig", (), {})  # 判定器硬匯入的名稱
    sys.modules["math_verify"] = fake
    try:
        return _loader.load_verl_math_verifier()
    finally:
        sys.modules.pop("math_verify", None)


def _main_example_response():
    """從真檔案的 if __name__ == '__main__' 區塊取出 response 字串。"""
    tree = ast.parse(_loader.read_source(REL))
    for node in tree.body:
        if isinstance(node, ast.If):
            for sub in node.body:
                if (isinstance(sub, ast.Assign) and isinstance(sub.targets[0], ast.Name)
                        and sub.targets[0].id == "response"):
                    return ast.literal_eval(sub.value)
    raise LookupError("找不到 __main__ 範例的 response")


class TestRepetitionIgnoresToolOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load_module()
        cls.resp = _main_example_response()

    def test_example_precondition(self):
        # 前提：這段回應整體確實會被 check_repetition 判為重複（來源是沙盒輸出）
        self.assertTrue(self.m.check_repetition(self.resp))
        self.assertEqual(self.m.correctness_score_default(self.resp, "6"), 1.0)

    def test_correct_answer_with_repeating_decimal_output_scores(self):
        self.assertEqual(self.m.compute_score(self.resp, "6", "default"), 1.0)
        self.assertEqual(self.m.compute_score(self.resp, "6", "v2.wformat"), 1.0)

    def test_real_degenerate_repetition_still_zero(self):
        # 模型自己在輸出區塊外重複解碼，仍要判 0
        degenerate = "I think the answer is clear. " * 40 + "\\boxed{6}"
        self.assertEqual(self.m.compute_score(degenerate, "6", "default"), 0.0)
        # 重複內容藏在輸出區塊外、但回應中也有正常的工具輸出
        mixed = "```output\n42\n```\n" + "abcdefghij" * 100 + "\\boxed{6}"
        self.assertEqual(self.m.compute_score(mixed, "6", "default"), 0.0)

    def test_non_decimal_repeated_tool_output_scores(self):
        # 工具輸出是大型陣列（不是小數）：只靠「移除 ```output 區塊」才能放行
        resp = ("Compute.\n```python\nprint([0]*200)\n```\n```output\n" + "[" + "0, " * 200 + "0]"
                + "\n```\nSo the answer is \\boxed{6}.")
        self.assertEqual(self.m.compute_score(resp, "6", "default"), 1.0)

    def test_model_written_decimal_loop_still_zero(self):
        # 模型自己在推理文字裡寫出長循環小數（不在 ```output 內）仍是退化重複，判 0；
        # 乙對全文壓縮長小數的做法會放過這一類（審查 rv-verl-verifier 新問題三）
        resp = "Wait 0." + "12" * 400 + " so \\boxed{6}"
        self.assertEqual(self.m.compute_score(resp, "6", "default"), 0.0)


if __name__ == "__main__":
    unittest.main()
