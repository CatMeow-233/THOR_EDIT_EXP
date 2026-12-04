"""第五章示範：python3 -B -m network.formula.demo --out <路徑> [--seed 0]

完整流程（每個案例各自獨立）：訓練小網路學會已知規律 → 抽出激活子路徑 → 模仿 → 擬合公式 →
回插手術 → 量測，並附錯誤公式對照組；另外跑一次「子路徑直接合併進主模組」的示範。

規模：4 個案例，各一個 TinyMLP(d→64→1)（d = 2 或 3，約 200～300 個參數），訓練 2048 筆、
留出 1024 筆，單一種子；合併示範用兩個 TinyMLP(3→64→2)。全部在 CPU 上。
這是機制示範，不是研究結論。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import time
from typing import Dict, List, Optional

import torch

from .pipeline import CASES, STATUS_RULE, run_case, run_merge

__all__ = ["run", "main"]


def run(seed: int = 0, fast: bool = False) -> Dict[str, object]:
    """執行第五章示範並回傳可序列化的字典。``fast=True`` 只給測試用（資料與步數減半）。"""
    t0 = time.perf_counter()
    n_train, n_held = (1024, 512) if fast else (2048, 1024)
    steps = 1500 if fast else None
    cases = [run_case(spec, seed=seed, n_train=n_train, n_held=n_held, steps=steps) for spec in CASES]
    merge = run_merge(seed=seed, n_train=n_train, n_held=n_held, steps=1500)
    elapsed = time.perf_counter() - t0

    caveats: List[str] = [
        "規模很小：每個案例一個單隱藏層 MLP（寬 64）、2048 筆訓練、1024 筆留出、單一種子；"
        "這是機制示範，不是研究結論。",
        "每個案例的網路只學一條規律（單任務）。「同一個共用網路裡，不同問題激活不同子路徑」並沒有在這裡示範："
        "開發時試過 4 個規律共用一個寬 96 的網路，各問題的彩票大量重疊（各約佔一半神經元），所以沒有採用。"
        "問題專屬的選取只在單元測試的植入網路與子路徑合併示範中出現。",
        "訓練時對隱藏層激活加了 L1 稀疏懲罰（係數 0.01）。實測同樣設定但 L1 = 0 時，同一選取規則下彩票大小為"
        "算術 52、XOR 57、門控 51、衰減 36（共 64）；有 L1 時為約 41、12、13、15。",
        "彩票選取規則是「依激活排序、取只保留這些神經元時輸出 NMSE ≤ 0.001 的最小集合」。因此三個數字幾乎是"
        "由構造決定的：切除彩票的輸出誤差 ≈ 1、切除非彩票的對照 ≈ 0、回插後的保留率 ≈ 公式本身的得分"
        "（回插後網路基本上就是「輸出偏置 + 公式」）。真正有資訊量的是公式本身的留出誤差、形式是否一致，以及錯誤公式對照。",
        "算術案例需要約 41/64 個神經元（ReLU 要用很多折線去拼 x1·x2），子集並不小；"
        "「隨機非彩票」對照因非彩票只剩 23 個，切除數量是 23 而不是 41。",
        "多項設定是在看過種子 0 的留出結果後才定下的：寬度 32→64、L1 強度、訓練步數、彩票門檻 ε 0.01→0.001、"
        "公式容忍度 abs_tol 2e-3→2e-4→5e-5，以及 status 的「形式一致」條件。觀察到的敏感度："
        "ε = 0.01 時算術公式不是真實形式（例如 3.59·x1·σ(x2) − 2.84·x2）；abs_tol = 2e-4 時合成測試會選到"
        "較簡單的別名 3.08·x1/(1+x1²) 取代 1.5·x1 + 0.5·sin(π·x1)。",
        "公式還原對種子敏感：完整設定下算術案例在種子 0、1、2 都還原出真實形式；"
        "測試用的 fast 設定（1024 筆、1500 步）在試過的 6 個種子中有 4 個還原（3、5、7、11），"
        "2 個（13、17）選到數值等價的別名（如 5.61·x1 − 3.62·x1·exp(−0.25·x2)）。"
        "合成資料（1.5·x1 − 0.8·x2·x3 + 0.5·sin(π·x1)）在 5 個新種子中有 1 個選到別名。基函數庫高度相關是根本限制。",
        "公式擬合的目標是子路徑的真實輸出（f_原始 − f_切除），沒有經過模仿器；"
        "模仿器是平行的「行為蒸餾」量測，用來對照黑箱小模型與顯式公式的誤差與大小。",
        "基函數庫的常數格點是固定的（衰減率 {0.25,0.5,1,2}、閘門斜率 {1,4}）。"
        "門控標量律的真實斜率 4 剛好在格點上，所以它的「還原」有一部分是格點選對了；"
        "狀態衰減律的 0.7 不在格點上，公式只能近似，狀態照實標為 imperfect。",
        "XOR 案例沒有唯一可比對的公式形式（網路輸出的是 logit），只用數值門檻判定。準確率保留率的參考點："
        "常數公式約得 0.5，但系統性錯誤的公式可以更低（fast 模式下係數錯位的對照曾低到 0.0 與 0.23）。",
        "XOR 案例切除彩票後的準確率不一定掉到 0.5（fast 模式種子 0 約 0.70）：剩餘神經元的輸出量級很小、"
        "但符號常常還是對的，而準確率只看符號；切除造成的輸出 NMSE 仍接近 1。",
        "status 的數值門檻（0.05／0.95／0.80／0.30）是事前寫定的；「形式一致」條件是第一次跑完、"
        "看到狀態衰減律數值很準但形式不對之後才加上的。",
        "公式位元組只算公式本身的二進位編碼（檔頭、常數項、每項的編號與 float32 係數）；"
        "基函數庫的程式碼視為共用程式碼，不計入，就像原網路的激活函數程式碼也不計入一樣。",
        "子路徑合併示範裡，主模組的落點選在它自己任務上最不活躍的神經元；"
        "被覆蓋的神經元原本連到其他輸出的權重會被歸零，主模組原任務分數見 host_task_b_score_before/after。",
        "完整設定下另外看過種子 1、2，fast 設定也看過種子 1、2：四個案例的狀態都與種子 0 相同"
        "（ok、ok、ok、imperfect）；示範只輸出單一種子的結果。",
    ]
    statuses = {c["id"]: c["status"] for c in cases}

    return {
        "meta": {
            "package": "network.formula",
            "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "device": "cpu",
            "torch": torch.__version__,
            "python": platform.python_version(),
            "seed": seed,
            "elapsed_sec": round(elapsed, 3),
            "scale_note": (
                f"4 個案例 × 1 個 TinyMLP(d→64→1，約 {min(c['network']['params'] for c in cases)}～"
                f"{max(c['network']['params'] for c in cases)} 參數)，訓練 {n_train} 筆、留出 {n_held} 筆，"
                f"單一種子 {seed}；合併示範 2 個 TinyMLP(3→64→2)。"
                + ("（fast 模式，僅測試用）" if fast else "")
            ),
        },
        "results": {
            "cases": cases,
            "merge": merge,
            "status_rule": STATUS_RULE,
            "status_summary": statuses,
            "pipeline": [
                "訓練小網路學會已知規律（含 L1 激活稀疏懲罰）",
                "ActivationTicketExtractor：前向鉤子統計問題輸入的激活，選出足以重現行為的最小高激活子集",
                "PathImitator：小 MLP 模仿子路徑輸出（f_原始 − f_切除）",
                "SymbolicFormulaDistiller：基函數庫稀疏擬合＋奧坎局部搜尋，輸出公式字串與算子",
                "PlugBackSurgery：子路徑權重實際歸零、公式接回前向圖，留出資料上量測後逐位還原",
                "對照：錯誤公式（只用線性項／係數錯位）",
            ],
        },
        "caveats": caveats,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="network.formula 第五章示範")
    ap.add_argument("--out", required=True, help="輸出 JSON 路徑")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = run(seed=args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, allow_nan=False, indent=1)
    s = res["results"]["status_summary"]
    print(f"已寫入 {args.out}（{res['meta']['elapsed_sec']} 秒）；案例狀態：{s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
