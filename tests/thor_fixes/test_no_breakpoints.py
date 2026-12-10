# -*- coding: utf-8 -*-
"""
靜態防線（F003、F001、R2-main-verl-3-1）：

verl/ 底下（排除 third_party/）不得有「未註解」的 breakpoint() 呼叫。
這些殘留會讓 Ray worker 卡在遠端除錯器或因 BdbQuit 崩潰，訓練一步都跑不完。
"""
import ast
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

REPO = _loader.REPO_ROOT


def _iter_verl_py_files():
    """列出 verl/ 底下所有 .py 檔（跳過 third_party 與快取目錄）。"""
    root = os.path.join(REPO, "verl")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in ("third_party", "__pycache__")]
        for fn in filenames:
            if fn.endswith(".py"):
                yield os.path.join(dirpath, fn)


def _find_breakpoint_calls(path):
    """回傳檔案中實際會執行的 breakpoint() 呼叫行號（註解內的不算）。"""
    with open(path, encoding="utf-8") as f:
        src = f.read()
    try:
        # 上游檔案有不少無效跳脫字元，解析時會噴 SyntaxWarning，這裡把它關掉
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src)
    except SyntaxError:
        # 少數檔案若無法解析，就退回逐行比對：去掉行首空白後以 breakpoint( 開頭
        return [i + 1 for i, line in enumerate(src.splitlines())
                if line.lstrip().startswith("breakpoint(")]
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "breakpoint":
                hits.append(node.lineno)
            # 也攔下 pdb.set_trace() 這類同等用途的呼叫
            elif (isinstance(fn, ast.Attribute) and fn.attr == "set_trace"
                  and isinstance(fn.value, ast.Name) and fn.value.id in ("pdb", "ipdb")):
                hits.append(node.lineno)
    return hits


class TestNoBreakpoints(unittest.TestCase):
    def test_no_live_breakpoint_in_verl(self):
        offenders = []
        for path in _iter_verl_py_files():
            for ln in _find_breakpoint_calls(path):
                offenders.append("%s:%d" % (os.path.relpath(path, REPO), ln))
        self.assertEqual(offenders, [], "verl/ 底下仍有未註解的 breakpoint()/set_trace()：%s" % offenders)


if __name__ == "__main__":
    unittest.main()
