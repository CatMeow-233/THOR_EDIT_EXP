"""traditional：傳統機器學習獨立對照區（藍圖第二章「異常回退」、第七章「獨立對照區」）。

這個套件放的是「不靠神經網路自我演化」的傳統方法，提供三樣東西：

1. 同預算照妖鏡（``traditional.litmus.LitmusBaselineEvaluator``）：
   任何新方法都必須在相同牆鐘時間、相同狀態位元組或相同前向次數之下，
   和傳統基線並排比較；預算不相等時拒絕比較並說明差多少。
2. 異常回退（``traditional.fallback.TraditionalFallbackCorrector``）：
   訓練 loss 出現 NaN／Inf、突然暴增或長時間不降時，執行 ``n`` 次標準梯度修正，
   沒有明顯改善就回報早停。
3. 閉式修正器（``traditional.closed_form.RidgeClosedForm``）：
   線性／嶺回歸的閉式解（``torch.linalg.solve``），供基線與修正使用。

本套件全部是自己實作的小型傳統方法，沒有橋接 ``research_rl`` 的任何符號。

為了讓 ``import traditional`` 保持輕量，這裡不在匯入時載入子模組；
用 ``from traditional.litmus import LitmusBaselineEvaluator`` 這種寫法取用，
或透過下方的延遲屬性 ``traditional.LitmusBaselineEvaluator``（第一次取用時才匯入）。
"""

from __future__ import annotations

import importlib

# 公開名稱 → 所在子模組；第一次取用時才匯入（保持套件匯入輕量）
_LAZY = {
    "LitmusBaselineEvaluator": "traditional.litmus",
    "LitmusContender": "traditional.litmus",
    "Budget": "traditional.litmus",
    "BudgetMismatchError": "traditional.litmus",
    "RidgeClosedForm": "traditional.closed_form",
    "AnomalyRule": "traditional.fallback",
    "TraditionalFallbackCorrector": "traditional.fallback",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'traditional' has no attribute {name!r}")
