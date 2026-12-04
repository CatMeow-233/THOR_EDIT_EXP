"""network.formula：彩票路徑提取與符號化公式蒸餾（藍圖第五章，主要故事）。

流程：訓練好的小網路 → :class:`ActivationTicketExtractor`（前向鉤子統計特定問題的激活、
選出子路徑、可直接合併進同結構主模組）→ :class:`PathImitator`（小模型模仿子路徑輸出）→
:class:`SymbolicFormulaDistiller`（顯式基函數庫稀疏擬合出人類可讀公式與可呼叫算子）→
:class:`PlugBackSurgery`（把子路徑權重實際歸零、把公式接回前向圖，量測保真度、得分保留率
與位元組壓縮比，可逐位還原）。

橋接說明：本子套件沒有橋接 ``research_rl`` 的任何符號（第五章在既有程式碼裡沒有對應實作），
四個類別都是這裡自己寫的最小版本；只依賴 torch。

為了讓 ``import network.formula`` 保持輕量，類別採延遲匯入（第一次取用時才載入子模組）。
示範：``python3 -B -m network.formula.demo --out <路徑>``。
"""

from importlib import import_module

__all__ = [
    "ActivationTicket",
    "ActivationTicketExtractor",
    "PathImitator",
    "BasisLibrary",
    "SymbolicFormula",
    "SymbolicFormulaDistiller",
    "PlugBackSurgery",
    "TinyMLP",
    "nmse",
]

_LAZY = {
    "ActivationTicket": ".ticket",
    "ActivationTicketExtractor": ".ticket",
    "PathImitator": ".imitator",
    "BasisLibrary": ".distiller",
    "SymbolicFormula": ".distiller",
    "SymbolicFormulaDistiller": ".distiller",
    "nmse": ".distiller",
    "PlugBackSurgery": ".surgery",
    "TinyMLP": ".toy",
}


def __getattr__(name):
    if name in _LAZY:
        mod = import_module(_LAZY[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + __all__)
