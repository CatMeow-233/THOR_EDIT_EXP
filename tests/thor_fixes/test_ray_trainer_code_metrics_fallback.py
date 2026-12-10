# -*- coding: utf-8 -*-
"""
F012 行為測試：ray_trainer.py 頂層 my_metric 匯入的後備行為。

- 缺少 my_metric（或 my_metric.metric_utils）時：模組照常載入，後備的 compute_code_metrics
  回傳空字典（只影響日誌），並以 warnings.warn(RuntimeWarning) 警告一次，訊息帶有原例外內容。
- my_metric 存在但內部依賴壞掉、或沒有 compute_code_metrics 這個名稱時：ImportError 照常往上拋，
  不可被後備吞掉。

做法：從真檔案用 ast 取出頂層與 my_metric 相關的節點（修改後是 Try），連同 `import warnings`
一起 exec。修改前那段是裸匯入，會丟 ModuleNotFoundError。
"""
import ast
import importlib
import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
import warnings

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


def _exec_block():
    ns = {}
    exec("import warnings\n" + _metric_import_node_source(), ns)
    return ns


class _FakeMyMetric:
    """在暫存目錄放一個假的 my_metric 套件，metric_utils 的內容由參數決定。"""

    def __init__(self, metric_utils_src):
        self.src = metric_utils_src

    def __enter__(self):
        self.dir = tempfile.mkdtemp()
        pkg = os.path.join(self.dir, "my_metric")
        os.makedirs(pkg)
        open(os.path.join(pkg, "__init__.py"), "w").close()
        with open(os.path.join(pkg, "metric_utils.py"), "w") as f:
            f.write(self.src)
        sys.path.insert(0, self.dir)
        importlib.invalidate_caches()
        return self

    def __exit__(self, *exc):
        sys.path.remove(self.dir)
        for k in [k for k in sys.modules if k == "my_metric" or k.startswith("my_metric.")]:
            del sys.modules[k]
        shutil.rmtree(self.dir, ignore_errors=True)


@unittest.skipIf(importlib.util.find_spec("my_metric") is not None,
                 "本機真的裝了 my_metric，後備路徑不會被走到")
class TestCodeMetricsFallback(unittest.TestCase):
    def test_missing_module_falls_back_with_one_warning(self):
        ns = _exec_block()  # 修改前：ModuleNotFoundError: No module named 'my_metric'
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r1 = ns["compute_code_metrics"](batch=None, tokenizer=None)
            r2 = ns["compute_code_metrics"](batch=None, tokenizer=None,
                                            true_false_uid={"all_true": []})
        self.assertEqual(r1, {})
        self.assertEqual(r2, {})
        runtime = [x for x in w if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(len(runtime), 1, "只能警告一次")
        msg = str(runtime[0].message)
        self.assertIn("my_metric", msg)
        self.assertIn("ModuleNotFoundError", msg)  # 例外內容放進訊息

    def test_broken_internal_dependency_is_raised(self):
        # my_metric 存在，但 metric_utils 內部匯入的依賴不存在 → 不可吞掉
        with _FakeMyMetric("import thor_fixes_missing_dep_xyz\ndef compute_code_metrics(**k):\n    return {}\n"):
            with self.assertRaises(ImportError) as cm:
                _exec_block()
            self.assertEqual(cm.exception.name, "thor_fixes_missing_dep_xyz")

    def test_missing_name_is_raised(self):
        # my_metric.metric_utils 存在，但沒有 compute_code_metrics → 不可吞掉
        with _FakeMyMetric("def other():\n    return {}\n"):
            with self.assertRaises(ImportError):
                _exec_block()

    def test_installed_module_is_used(self):
        with _FakeMyMetric("def compute_code_metrics(batch=None, tokenizer=None, true_false_uid=None):\n    return {'real': 1}\n"):
            ns = _exec_block()
            self.assertEqual(ns["compute_code_metrics"](batch=None, tokenizer=None), {"real": 1})


if __name__ == "__main__":
    unittest.main()
