# -*- coding: utf-8 -*-
"""
靜態防線（F012）：

verl/trainer/ppo/ray_trainer.py 的每個頂層匯入（沒有被 try 保護的），
根套件必須是：標準庫、倉庫內真的存在的模組，或 requirements.txt／pyproject.toml
宣告過的套件。原本的 `from my_metric.metric_utils import ...` 不屬於任何一類，
所以修改前這條測試會失敗。
"""
import ast
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

REPO = _loader.REPO_ROOT


def _declared_packages():
    """從 requirements.txt 與 pyproject.toml 讀出宣告過的套件名稱（統一成小寫底線）。"""
    names = set()
    req = os.path.join(REPO, "requirements.txt")
    if os.path.exists(req):
        with open(req, encoding="utf-8") as f:
            req_lines = f.read().splitlines()
        for line in req_lines:
            line = line.split("#")[0].strip()
            m = re.match(r"^([A-Za-z0-9_.\-]+)", line)
            if m:
                names.add(m.group(1).lower().replace("-", "_"))
    pyp = os.path.join(REPO, "pyproject.toml")
    if os.path.exists(pyp):
        with open(pyp, encoding="utf-8") as f:
            pyp_text = f.read()
        for m in re.finditer(r'"([A-Za-z0-9_.\-]+)\s*[<>=!~\[;"]', pyp_text):
            names.add(m.group(1).lower().replace("-", "_"))
    return names


def _repo_module_path(dotted):
    """若 dotted 是倉庫內的模組或套件，回傳對應檔案路徑，否則回傳 None。"""
    base = os.path.join(REPO, *dotted.split("."))
    if os.path.isfile(base + ".py"):
        return base + ".py"
    if os.path.isfile(os.path.join(base, "__init__.py")):
        return os.path.join(base, "__init__.py")
    if os.path.isdir(base):  # 命名空間套件
        return base
    return None


class TestRayTrainerImports(unittest.TestCase):
    def test_top_level_imports_resolvable(self):
        rel = os.path.join("verl", "trainer", "ppo", "ray_trainer.py")
        tree = ast.parse(_loader.read_source(rel))
        declared = _declared_packages()
        stdlib = set(getattr(sys, "stdlib_module_names", ()))
        problems = []
        # 只看模組本體的直接子節點；被 try 包住的匯入是刻意做的可選依賴，不在此檢查
        for node in tree.body:
            if isinstance(node, ast.Import):
                mods = [(a.name, []) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # 相對匯入
                    continue
                mods = [(node.module, [a.name for a in node.names])]
            else:
                continue
            for mod, names in mods:
                root = mod.split(".")[0]
                if root in stdlib:
                    continue
                if _repo_module_path(root) is not None:
                    # 倉庫內模組：整條路徑都必須存在
                    path = _repo_module_path(mod)
                    if path is None:
                        problems.append("第 %d 行：倉庫內找不到模組 %s" % (node.lineno, mod))
                        continue
                    for nm in names:
                        if _repo_module_path(mod + "." + nm) is not None:
                            continue
                        if os.path.isfile(path):
                            with open(path, encoding="utf-8") as f:
                                text = f.read()
                            if re.search(r"\b%s\b" % re.escape(nm), text):
                                continue
                        problems.append("第 %d 行：%s 裡找不到 %s" % (node.lineno, mod, nm))
                    continue
                if root.lower().replace("-", "_") in declared:
                    continue
                problems.append("第 %d 行：%s 既不是標準庫、不在倉庫內，也沒有在 requirements/pyproject 宣告" % (node.lineno, mod))
        self.assertEqual(problems, [], "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
