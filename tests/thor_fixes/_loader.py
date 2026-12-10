# -*- coding: utf-8 -*-
"""
thor_fixes 回歸測試的共用載入工具。

設計原則（中文註解）：
1. 測試讀的是「工作樹裡的真檔案」，所以程式一被改回去，測試就會失敗。
2. 可以用環境變數 THOR_REPO_ROOT 指向另一份倉庫（例如 `git archive 6d4db45`
   解開的修改前版本），用同一支測試證明「修改前失敗、修改後通過」。
3. verl 模組會匯入 ray、vllm 等本機沒有的套件，所以這裡一律用 ast 從原始檔
   抽出要測的函式／類別方法，配上最小的假物件執行，不匯入整個模組。
4. 判定器（math_verifier）需要 math_verify；系統 Python 若沒有，
   相關測試會以 skipUnless 跳過（跳過不算通過，回報裡會說明）。
"""
import ast
import importlib.util
import textwrap
import os
import sys
import types

# 倉庫根目錄：預設為本檔往上兩層（tests/thor_fixes/ -> 倉庫根）
_DEFAULT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_ROOT = os.path.abspath(os.environ.get("THOR_REPO_ROOT", _DEFAULT_ROOT))


def repo_path(*parts):
    """回傳倉庫內檔案的絕對路徑。"""
    return os.path.join(REPO_ROOT, *parts)


def read_source(rel_path):
    """讀取倉庫內原始檔的文字內容。"""
    with open(repo_path(rel_path), encoding="utf-8") as f:
        return f.read()


def has_module(name):
    """檢查某個套件在目前直譯器中是否可用（不實際匯入重型模組）。"""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def extract_nodes(rel_path, names, class_name=None):
    """
    從原始檔用 ast 抽出指定名稱的頂層定義（函式、類別、指派），
    或指定類別內的方法；回傳可 exec 的原始碼字串。
    """
    src = read_source(rel_path)
    tree = ast.parse(src)
    body = tree.body
    if class_name is not None:
        cls = [n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name]
        if not cls:
            raise LookupError("找不到類別 %s" % class_name)
        body = cls[0].body
    wanted = set(names)
    pieces = {}
    for node in body:
        node_names = []
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            node_names = [node.name]
        elif isinstance(node, ast.Assign):
            node_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        for nm in node_names:
            if nm in wanted:
                seg = ast.get_source_segment(src, node)
                # 類別方法有縮排，用 dedent 前先補上 col_offset 的空白
                seg = " " * node.col_offset + seg
                pieces[nm] = textwrap.dedent(seg)
    missing = wanted - set(pieces)
    if missing:
        raise LookupError("在 %s 找不到：%s" % (rel_path, sorted(missing)))
    # 依照要求的順序拼接
    return "\n\n".join(pieces[n] for n in names)


def load_verl_math_verifier():
    """
    載入 verl/utils/reward_score/math_verifier.py 的真檔案。
    它匯入 verl.utils.reward_score.eval（而 eval.py 又匯入本機可能沒有的
    jsonlines），所以先用 ast 從真的 eval.py 抽出 normalize_final_answer，
    放進假的 verl.utils.reward_score.eval 模組，再執行 math_verifier.py 本體。
    """
    eval_src = extract_nodes(
        os.path.join("verl", "utils", "reward_score", "eval.py"),
        ["SUBSTITUTIONS", "REMOVED_EXPRESSIONS", "normalize_final_answer"],
    )
    fake_eval = types.ModuleType("verl.utils.reward_score.eval")
    exec("import re\n" + eval_src, fake_eval.__dict__)
    # 建立假的套件階層，只為了讓 `from verl.utils.reward_score.eval import ...` 成立
    saved = {}
    names = ["verl", "verl.utils", "verl.utils.reward_score", "verl.utils.reward_score.eval"]
    for nm in names:
        saved[nm] = sys.modules.get(nm)
    try:
        for nm in names[:-1]:
            pkg = types.ModuleType(nm)
            pkg.__path__ = []
            sys.modules[nm] = pkg
        sys.modules[names[-1]] = fake_eval
        path = repo_path("verl", "utils", "reward_score", "math_verifier.py")
        spec = importlib.util.spec_from_file_location("thor_fixes_verl_math_verifier", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        # 還原 sys.modules，避免污染其他測試
        for nm, old in saved.items():
            if old is None:
                sys.modules.pop(nm, None)
            else:
                sys.modules[nm] = old


def load_inference_math_verifier():
    """載入 inference/math_verifier.py 的真檔案（只依賴 math_verify）。"""
    path = repo_path("inference", "math_verifier.py")
    spec = importlib.util.spec_from_file_location("thor_fixes_inference_math_verifier", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
