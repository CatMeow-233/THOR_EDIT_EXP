# -*- coding: utf-8 -*-
"""
F012 行為測試：缺少 my_metric 時，ray_trainer.py 的匯入不可讓模組載入失敗，
且後備的 compute_code_metrics 必須回傳空字典（只影響日誌）並印出明確警告。

做法：從真檔案用 ast 取出「從檔頭到 compute_code_metrics 定義為止」的那個頂層節點
（原本是 ImportFrom，修改後是 Try），在 my_metric 不存在的環境中 exec。
修改前這段會丟 ModuleNotFoundError，所以測試失敗。
"""
import ast
import contextlib
import importlib.util
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

REL = os.path.join("verl", "trainer", "ppo", "ray_trainer.py")


def _metric_import_node_source():
    """找出頂層中提到 my_metric 的節點（匯入或 try 區塊），回傳其原始碼。"""
    src = _loader.read_source(REL)
    tree = ast.parse(src)
    for node in tree.body:
        seg = ast.get_source_segment(src, node) or ""
        if "my_metric" in seg:
            return seg
    raise LookupError("ray_trainer.py 頂層找不到與 my_metric 相關的節點")


@unittest.skipIf(importlib.util.find_spec("my_metric") is not None,
                 "本機真的裝了 my_metric，後備路徑不會被走到")
class TestCodeMetricsFallback(unittest.TestCase):
    def test_import_does_not_crash_and_fallback_is_explicit(self):
        code = _metric_import_node_source()
        ns = {}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(code, ns)  # 修改前：ModuleNotFoundError: No module named 'my_metric'
            r1 = ns["compute_code_metrics"](batch=None, tokenizer=None)
            r2 = ns["compute_code_metrics"](batch=None, tokenizer=None,
                                            true_false_uid={"all_true": []})
        self.assertEqual(r1, {})
        self.assertEqual(r2, {})
        log = out.getvalue()
        # 匯入時與第一次呼叫時都要有明確警告（不能悄悄吞掉）
        self.assertIn("my_metric", log)
        self.assertGreaterEqual(log.count("WARNING"), 2)


if __name__ == "__main__":
    unittest.main()
