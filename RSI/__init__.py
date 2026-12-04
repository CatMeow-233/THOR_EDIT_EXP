"""RSI：遞歸自我改進（Recursive Self-Improvement）終極閉環套件。

對應藍圖第六章（前沿強化學習、SWE 自權重編輯與 RSI 閉環）第 2～4 點：

* ``NeuronConfidenceTracker``（``RSI.tracker``）：用可移除的前向鉤子即時追蹤各層神經元
  激活統計，並把每筆輸入的「模型自評置信度」與神經元激活配對。
* ``ConfidenceGuidedSWE``（``RSI.swe``）：置信度只負責「定位」最脆弱的 top-k 神經元
  （每個神經元的編輯是一個秩 1 的低秩通道）與「步長門控」；更新的正負號由成對正負微擾
  在編輯器自己的探針資料上決定。每次編輯都可還原並留下紀錄。
* ``AIScaffoldingGuard``（``RSI.guard``）：外部唯讀驗證器，自己持有留出資料與評分函式，
  做校準稽核（攔截自打滿分置信度的作弊）與編輯驗收（未進步即回滾快照並驗證逐位相同）。
* ``run_rsi_loop``（``RSI.loop``）：追蹤 → 定位 → 編輯 → 驗收／回滾 的閉環。
* ``RSI.toy``：示範與測試共用的小型合成任務（自帶置信度輸出的小 MLP）。
* ``RSI.demo``：``python3 -B -m RSI.demo --out <路徑>``。

橋接說明：本套件**沒有橋接** ``research_rl`` 的任何符號，也不依賴 ``traditional/``、
``network/``、``RL/``；所需小工具全部在套件內自行實作（最小版本）。

規模聲明：示範與測試都是 CPU 上的小型機制示範（965 個參數的 MLP、數百筆合成資料、
5 個種子），不是研究結論。

本檔刻意保持輕量：匯入套件時不載入子模組、不做任何計算，公開符號以延遲匯入提供。
"""

from __future__ import annotations

import importlib

__all__ = [
    "NeuronConfidenceTracker",
    "ConfidenceGuidedSWE",
    "EditRecord",
    "AIScaffoldingGuard",
    "run_rsi_loop",
]

# 公開符號 → 所在子模組（延遲匯入，避免匯入套件時就載入 torch 等重模組）
_LAZY = {
    "NeuronConfidenceTracker": "RSI.tracker",
    "ConfidenceGuidedSWE": "RSI.swe",
    "EditRecord": "RSI.swe",
    "AIScaffoldingGuard": "RSI.guard",
    "run_rsi_loop": "RSI.loop",
}


def __getattr__(name: str):
    """PEP 562 延遲匯入：第一次存取公開符號時才載入對應子模組。"""
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name])
        return getattr(module, name)
    raise AttributeError(f"module 'RSI' has no attribute {name!r}")
