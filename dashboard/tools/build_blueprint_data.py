#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""藍圖看板資料打包工具（只用 Python 標準庫；套件內省需要專案本身可匯入）。

用途
====
把四個套件的示範輸出、18 輪留存／淘汰資料、測試結果與零改動檢查，
打包成一支瀏覽器可以用 <script> 直接載入的 `dashboard/data/blueprint-data.js`。
用 <script> 而不是 fetch，是因為瀏覽器在 file:// 底下會擋掉 fetch 讀本機 JSON。

這支工具只會寫入 `dashboard/data/`，其餘位置（尤其是 `runs/`）一律唯讀。

常用指令（都在專案根目錄執行）
==============================
1. 重新跑五個示範並打包：
     python3 -B dashboard/tools/build_blueprint_data.py --run-demos
2. 連同單元測試一起跑並把結果寫進看板：
     python3 -B dashboard/tools/build_blueprint_data.py --run-demos --run-tests
3. 只重新打包現有的 JSON（不重跑任何東西）：
     python3 -B dashboard/tools/build_blueprint_data.py
4. 加上零改動檢查（雜湊清單與原始碼快照是動工前留下的基線檔）：
     python3 -B dashboard/tools/build_blueprint_data.py --manifest <清單> --snapshot <快照 JSON>

輸出的資料結構見本檔 `build_bundle()` 的說明。
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# 這支工具會在行程內匯入 research_rl 做唯讀檢查；不論有沒有加 -B，
# 都不可以在受保護的目錄裡留下 __pycache__。
sys.dont_write_bytecode = True

# 專案根目錄：本檔位於 <根>/dashboard/tools/
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dashboard" / "data"

# 示範模組 → 看板資料鍵 → 輸出檔名
DEMOS = [
    ("traditional", "traditional.demo", "traditional.json"),
    ("network", "network.demo", "network.json"),
    ("network_formula", "network.formula.demo", "network_formula.json"),
    ("RL", "RL.demo", "RL.json"),
    ("RSI", "RSI.demo", "RSI.json"),
]

# 框架樹要列出的套件（顯示順序即第七章的順序）
PACKAGES = [
    ("traditional", "traditional"),
    ("network", "network"),
    ("network.formula", "network/formula"),
    ("network.utils", "network/utils"),
    ("RL", "RL"),
    ("RSI", "RSI"),
]

TEST_CMD = ["-B", "-m", "unittest", "discover", "-s", "tests/blueprint", "-p", "test_*.py", "-v"]


def now_iso() -> str:
    """含時區的 ISO 8601 時間字串。"""
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    """讀 JSON；遇到 NaN／Infinity 直接視為格式錯誤（看板不接受這類值）。"""
    def _reject(token):
        raise ValueError(f"JSON 內含不允許的常數 {token}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject)


# --------------------------------------------------------------------------
# 一、示範輸出
# --------------------------------------------------------------------------

def run_demos(python: str, seed: int) -> list[dict]:
    """逐一執行示範模組，把 JSON 寫到 dashboard/data/。回傳每個示範的執行紀錄。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logs = []
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for key, module, filename in DEMOS:
        out = DATA_DIR / filename
        t0 = time.time()
        proc = subprocess.run(
            [python, "-B", "-m", module, "--out", str(out), "--seed", str(seed)],
            cwd=ROOT, env=env, capture_output=True, text=True,
        )
        logs.append({
            "key": key, "module": module, "returncode": proc.returncode,
            "seconds": round(time.time() - t0, 2),
            "stderr_tail": proc.stderr.strip().splitlines()[-5:] if proc.returncode else [],
        })
        status = "完成" if proc.returncode == 0 else f"失敗（結束碼 {proc.returncode}）"
        print(f"[示範] {module}: {status}，{logs[-1]['seconds']} 秒", file=sys.stderr)
    return logs


def load_datasets() -> tuple[dict, list[dict]]:
    """讀入五份示範 JSON。缺檔或格式錯誤時該資料集為 None，並在來源清單記下原因。"""
    datasets, sources = {}, []
    for key, module, filename in DEMOS:
        path = DATA_DIR / filename
        rel = path.relative_to(ROOT).as_posix()
        src = {"key": key, "module": module, "file": rel, "present": False, "error": None}
        data = None
        if path.is_file():
            try:
                data = read_json(path)
                if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
                    raise ValueError("最外層缺少 results 物件")
                meta = data.get("meta") or {}
                src.update(
                    present=True, sha256=sha256_file(path),
                    generated_at=meta.get("generated_at"), elapsed_sec=meta.get("elapsed_sec"),
                    seed=meta.get("seed"), device=meta.get("device"), torch=meta.get("torch"),
                    scale_note=meta.get("scale_note"), caveats=len(data.get("caveats") or []),
                )
            except Exception as exc:  # 讀不懂就當作沒有這份資料，原因留給看板顯示
                data = None
                src["error"] = f"{type(exc).__name__}: {exc}"
        else:
            src["error"] = "檔案不存在"
        datasets[key] = data
        sources.append(src)
    return datasets, sources


# --------------------------------------------------------------------------
# 二、18 輪留存／淘汰資料：逐筆核對證據
# --------------------------------------------------------------------------

# 路徑的三種片段：["含點號或斜線的鍵"]、[清單索引]、一般鍵名
_PATH_TOKEN = re.compile(r'\["((?:[^"\\]|\\.)*)"\]|\[(\d+)\]|([^.\[\]]+)')


def resolve_path(obj, path: str):
    """依路徑取值；取不到就丟 KeyError。

    語法：點號接鍵名（`a.b`）、`[i]` 取清單元素（`rows[3]`）、
    鍵名本身含點號或斜線時用雙引號方括號（`models["Qwen/Qwen3.5-0.8B"].summary`）。
    """
    cur = obj
    pos = 0
    for match in _PATH_TOKEN.finditer(path):
        if path[pos:match.start()].strip(".") != "":
            raise KeyError(f"路徑語法無法解析：{path!r}")
        pos = match.end()
        quoted, index, key = match.group(1), match.group(2), match.group(3)
        if index is not None:
            if not isinstance(cur, list) or int(index) >= len(cur):
                raise KeyError(f"[{index}] 不存在")
            cur = cur[int(index)]
        else:
            name = key if quoted is None else re.sub(r"\\(.)", r"\1", quoted)
            if not isinstance(cur, dict) or name not in cur:
                raise KeyError(f"鍵 {name!r} 不存在")
            cur = cur[name]
    if path[pos:].strip(".") != "":
        raise KeyError(f"路徑語法無法解析：{path!r}")
    return cur


def _same_value(expected, actual) -> bool:
    """比較證據值與 JSON 內的值：布林只和布林比；數字以數值相等為準。"""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return float(expected) == float(actual)
    return expected == actual


def verify_keep_cut() -> tuple[dict | None, dict]:
    """讀入 keep_cut.json，逐筆把證據拿回 runs/ 的封存 JSON 核對。

    每筆證據會被加上 `verified`（True／False）與核對不過時的 `verify_note`。
    回傳（資料, 核對摘要）。
    """
    path = DATA_DIR / "keep_cut.json"
    summary = {"present": False, "error": None, "rounds": 0, "evidence_total": 0,
               "evidence_verified": 0, "evidence_failed": [], "sha_mismatch": [], "counts": {}}
    if not path.is_file():
        summary["error"] = "檔案不存在"
        return None, summary
    try:
        data = read_json(path)
        rounds = data["rounds"]
        if not isinstance(rounds, list):
            raise ValueError("rounds 不是清單")
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        return None, summary

    summary["present"] = True
    summary["rounds"] = len(rounds)
    cache: dict[str, object] = {}
    for rnd in rounds:
        verdict = rnd.get("verdict")
        summary["counts"][verdict] = summary["counts"].get(verdict, 0) + 1
        # 來源檔雜湊
        for src in rnd.get("sources") or []:
            f = ROOT / str(src.get("file", ""))
            actual = sha256_file(f) if f.is_file() else None
            src["sha256_ok"] = actual is not None and actual == src.get("sha256")
            if not src["sha256_ok"]:
                summary["sha_mismatch"].append({"round": rnd.get("id"), "file": src.get("file")})
        # 逐筆證據
        for ev in rnd.get("evidence") or []:
            summary["evidence_total"] += 1
            note = None
            try:
                rel = str(ev["file"])
                if not rel.startswith("runs/"):
                    raise KeyError("證據來源必須在 runs/ 底下")
                if rel not in cache:
                    cache[rel] = read_json(ROOT / rel)
                actual = resolve_path(cache[rel], str(ev["path"]))
                if not _same_value(ev.get("value"), actual):
                    shown = json.dumps(actual, ensure_ascii=False)
                    note = f"封存檔內的值是 {shown[:80]}"
            except Exception as exc:
                note = f"{type(exc).__name__}: {exc}"
            ev["verified"] = note is None
            if note is None:
                summary["evidence_verified"] += 1
            else:
                ev["verify_note"] = note
                summary["evidence_failed"].append(
                    {"round": rnd.get("id"), "label": ev.get("label"), "note": note})
    return data, summary


# --------------------------------------------------------------------------
# 三、框架樹：直接從原始碼讀出公開類別與函式（不匯入、不執行）
# --------------------------------------------------------------------------

def _first_line(doc: str | None) -> str:
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


def inspect_packages() -> dict:
    """用 ast 解析各套件的 .py，列出公開類別與函式、說明首行、行數。

    用 ast 而不是 import，是為了不必載入 torch、也不會觸發任何計算。
    """
    packages = []
    for name, rel in PACKAGES:
        pkg_dir = ROOT / rel
        entry = {"name": name, "path": rel, "present": pkg_dir.is_dir(), "doc": "",
                 "files": [], "symbols": [], "lines": 0}
        if not pkg_dir.is_dir():
            packages.append(entry)
            continue
        for py in sorted(pkg_dir.glob("*.py")):
            text = py.read_text(encoding="utf-8")
            lines = text.count("\n") + (0 if text.endswith("\n") or not text else 1)
            file_rel = py.relative_to(ROOT).as_posix()
            entry["files"].append({"path": file_rel, "lines": lines})
            entry["lines"] += lines
            try:
                tree = ast.parse(text)
            except SyntaxError as exc:
                entry.setdefault("errors", []).append(f"{file_rel}: {exc.msg}（第 {exc.lineno} 行）")
                continue
            if py.name == "__init__.py":
                entry["doc"] = (ast.get_docstring(tree) or "").strip()
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_"):
                    if py.name == "demo.py" and node.name in ("main", "run"):
                        continue  # 示範入口不算套件介面
                    entry["symbols"].append({
                        "name": node.name,
                        "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                        "doc": _first_line(ast.get_docstring(node)),
                        "file": file_rel, "line": node.lineno,
                    })
        packages.append(entry)
    # 測試檔清單
    tests = []
    tdir = ROOT / "tests" / "blueprint"
    if tdir.is_dir():
        for py in sorted(tdir.glob("test_*.py")):
            text = py.read_text(encoding="utf-8")
            tests.append({"path": py.relative_to(ROOT).as_posix(),
                          "cases": len(re.findall(r"^\s+def test_", text, flags=re.M))})
    return {"packages": packages, "test_files": tests}


# --------------------------------------------------------------------------
# 四、單元測試
# --------------------------------------------------------------------------

def parse_unittest_output(text: str) -> dict:
    """從 unittest -v 的輸出抓出總數、耗時、是否全過，以及各前綴的測試數。

    測試本身可能會印出其他文字，所以不看「最後一行」，而是找獨立成行的
    `OK` 或 `FAILED (...)`；各測試的結果則以 `FAIL:`／`ERROR:` 標題行為準。
    """
    info = {"ran": None, "seconds": None, "ok": None, "failures": 0, "errors": 0, "skipped": 0,
            "by_prefix": {}, "failed_tests": []}
    m = re.search(r"^Ran (\d+) tests? in ([\d.]+)s", text, flags=re.M)
    if m:
        info["ran"], info["seconds"] = int(m.group(1)), float(m.group(2))
    verdict = re.search(r"^(OK|FAILED)(?: \(([^)]*)\))?\s*$", text, flags=re.M)
    info["ok"] = bool(verdict and verdict.group(1) == "OK") if m else None
    if verdict and verdict.group(2):
        for key in ("failures", "errors", "skipped"):
            mm = re.search(rf"{key}=(\d+)", verdict.group(2))
            if mm:
                info[key] = int(mm.group(1))
    prefixes = ("test_network_formula", "test_network_utils", "test_traditional", "test_rl", "test_rsi")

    def bucket_of(module: str) -> dict:
        prefix = next((p for p in prefixes if module.startswith(p)), "other")
        return info["by_prefix"].setdefault(prefix, {"total": 0, "ok": 0})

    # 失敗與錯誤：標題行長得像「FAIL: test_x (test_mod.Class.test_x)」
    failed = set()
    for mm in re.finditer(r"^(FAIL|ERROR): (\S+) \((test_[A-Za-z0-9_]+)\.[^)]*\)", text, flags=re.M):
        failed.add((mm.group(3), mm.group(2)))
        info["failed_tests"].append(f"{mm.group(3)}.{mm.group(2)}: {mm.group(1)}")
    # 每個測試開始時都會印出「test_x (test_mod.Class.test_x)」
    seen = set()
    for mm in re.finditer(r"^(test_\S+) \((test_[A-Za-z0-9_]+)\.[^)]*\)", text, flags=re.M):
        key = (mm.group(2), mm.group(1))
        if key in seen:
            continue
        seen.add(key)
        bucket = bucket_of(mm.group(2))
        bucket["total"] += 1
        bucket["ok"] += key not in failed
    return info


def run_tests(python: str) -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    t0 = time.time()
    proc = subprocess.run([python, *TEST_CMD], cwd=ROOT, env=env, capture_output=True, text=True)
    info = parse_unittest_output(proc.stderr + "\n" + proc.stdout)
    info.update(command="python3 " + " ".join(TEST_CMD[:-1]) + ' "test_*.py" -v',
                returncode=proc.returncode, wall_seconds=round(time.time() - t0, 2), ran_at=now_iso())
    print(f"[測試] 共 {info['ran']} 項，{'全數通過' if info['ok'] else '有失敗'}，{info['seconds']} 秒", file=sys.stderr)
    return info


# --------------------------------------------------------------------------
# 五、零改動檢查
# --------------------------------------------------------------------------

def check_integrity(manifest: Path | None, snapshot: Path | None) -> dict | None:
    """比對動工前的雜湊清單與 source_snapshot() 基線，並讀取 git 狀態。全部唯讀。"""
    if manifest is None and snapshot is None:
        return None
    out: dict = {"checked_at": now_iso()}
    if manifest is not None:
        total, bad = 0, []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            rel = rel.strip().lstrip("*")
            total += 1
            f = ROOT / rel
            if not f.is_file():
                bad.append({"file": rel, "problem": "檔案不見了"})
            elif sha256_file(f) != digest:
                bad.append({"file": rel, "problem": "內容被改動"})
        sealed = [l for l in manifest.read_text(encoding="utf-8").splitlines()
                  if re.search(r"\sruns/.*\.json$", l)]
        out["manifest"] = {"files": total, "mismatch": len(bad), "details": bad[:20],
                           "sealed_json": len(sealed)}
    if snapshot is not None:
        before = read_json(snapshot)
        try:
            sys.path.insert(0, str(ROOT))
            from research_rl.real_opt_watchdog import guards  # 既有元件，只讀取
            after = guards.source_snapshot()
            changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
            out["snapshot"] = {"files": len(after), "mismatch": len(changed), "details": changed[:20]}
        except Exception as exc:
            out["snapshot"] = {"files": None, "mismatch": None, "error": f"{type(exc).__name__}: {exc}"}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        lines = [l for l in status.stdout.splitlines() if l.strip()]
        # git status 會把整個新目錄算成一項，所以新檔另外逐檔列出來數
        others = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"],
                                cwd=ROOT, capture_output=True, text=True)
        out["git"] = {
            "head": head.stdout.strip() or None,
            "untracked": sum(1 for l in others.stdout.splitlines() if l.strip()),
            "modified_or_deleted": [l for l in lines if not l.startswith("??")][:20],
        }
    except OSError as exc:
        out["git"] = {"error": str(exc)}
    return out


# --------------------------------------------------------------------------
# 六、打包
# --------------------------------------------------------------------------

def build_bundle(args) -> dict:
    """組出看板讀的資料包。

    最外層的鍵：
      schema           資料格式版本
      built_at         打包時間
      sources          五份示範 JSON 各自的狀態（是否存在、雜湊、產生時間、錯誤原因）
      datasets         五份示範 JSON 的內容（缺的為 null）
      keep_cut         18 輪留存／淘汰資料（每筆證據已附上 verified）
      keep_cut_check   證據核對摘要
      framework        各套件的公開類別與函式（由原始碼解析）
      tests            單元測試結果（沒跑就是 null）
      integrity        零改動檢查結果（沒給基線檔就是 null）
      demo_runs        這次打包若有重跑示範，各示範的執行紀錄
    """
    demo_runs = run_demos(args.python, args.seed) if args.run_demos else None
    datasets, sources = load_datasets()
    keep_cut, keep_cut_check = verify_keep_cut()
    tests = None
    if args.run_tests:
        tests = run_tests(args.python)
    elif args.tests_log:
        tests = parse_unittest_output(Path(args.tests_log).read_text(encoding="utf-8"))
        tests.update(command="python3 " + " ".join(TEST_CMD[:-1]) + ' "test_*.py" -v', ran_at=None)
    return {
        "schema": 1,
        "built_at": now_iso(),
        "sources": sources,
        "datasets": datasets,
        "keep_cut": keep_cut,
        "keep_cut_check": keep_cut_check,
        "framework": inspect_packages(),
        "tests": tests,
        "integrity": check_integrity(
            Path(args.manifest) if args.manifest else None,
            Path(args.snapshot) if args.snapshot else None),
        "demo_runs": demo_runs,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="打包藍圖看板資料（只寫入 dashboard/data/）")
    parser.add_argument("--run-demos", action="store_true", help="先重新執行五個示範模組")
    parser.add_argument("--run-tests", action="store_true", help="執行 tests/blueprint 並把結果寫進資料包")
    parser.add_argument("--tests-log", help="改為讀取既有的 unittest 輸出檔")
    parser.add_argument("--manifest", help="動工前的 SHA-256 清單（shasum 格式）")
    parser.add_argument("--snapshot", help="動工前的 source_snapshot() JSON")
    parser.add_argument("--seed", type=int, default=0, help="示範的亂數種子（預設 0）")
    parser.add_argument("--python", default=sys.executable, help="執行示範與測試用的 Python")
    parser.add_argument("--out", default=str(DATA_DIR / "blueprint-data.js"), help="輸出的 .js 路徑")
    args = parser.parse_args(argv)

    out = Path(args.out).resolve()
    if DATA_DIR.resolve() not in out.parents:
        parser.error("輸出位置必須在 dashboard/data/ 底下")
    bundle = build_bundle(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False：資料裡若混進 NaN／Infinity 就直接報錯，不讓看板讀到壞值
    payload = json.dumps(bundle, ensure_ascii=False, allow_nan=False, indent=1)
    # 避免資料中的 </script> 或行分隔字元弄壞 <script> 載入
    payload = payload.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    out.write_text(
        "/* 由 dashboard/tools/build_blueprint_data.py 產生，請勿手動編輯 */\n"
        "window.BLUEPRINT_DATA = " + payload + ";\n", encoding="utf-8")
    # 同時留一份純 JSON，供看板的「匯入資料檔」功能或其他工具使用
    out.with_suffix(".json").write_text(
        json.dumps(bundle, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8")

    missing = [s["key"] for s in bundle["sources"] if not s["present"]]
    kc = bundle["keep_cut_check"]
    print(f"[打包] 已寫入 {out.relative_to(ROOT)}", file=sys.stderr)
    print(f"[打包] 示範資料：{5 - len(missing)}/5" + (f"（缺 {', '.join(missing)}）" if missing else ""), file=sys.stderr)
    if kc["present"]:
        print(f"[打包] 留存／淘汰證據核對：{kc['evidence_verified']}/{kc['evidence_total']} 筆吻合", file=sys.stderr)
    else:
        print(f"[打包] 留存／淘汰資料：{kc['error']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
