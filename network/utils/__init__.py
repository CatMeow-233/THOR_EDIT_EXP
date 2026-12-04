"""network.utils：神經網絡層的工具元件（藍圖第二、三、四章）。

子模組：
    * ``guard_norm``：``StatelessGuardNorm`` 與 ``stateless_clip_grad_``——無狀態硬規則穩定層（第二章）。
    * ``hnet``：``DynamicHNetChunker``、``compute_bits_per_byte`` 等——位元組動態分塊骨架與 BPB（第三章）。
    * ``arch_candidates``：注意力／狀態空間（最小版）／液態（最小版）／卷積候選算子的統一包裝、
      量測與負樣本標籤（第三章）。
    * ``cnn_benchmark``：程式產生的合成圖像辨識基準（第三章「從 CNN 切入」）。
    * ``bridges``：``research_rl`` 既有元件的薄橋接（第四章：EfficientFFN、CREST-Margin、SPARC 讀出頭；
      以及作為對照的 AutoClip）。

為了保持匯入輕量，這裡不在匯入時載入子模組；下方的延遲屬性在第一次取用時才匯入。
"""

from __future__ import annotations

import importlib

# 公開名稱 → 子模組（延遲匯入）
_LAZY = {
    "StatelessGuardNorm": "network.utils.guard_norm",
    "stateless_clip_grad_": "network.utils.guard_norm",
    "DynamicHNetChunker": "network.utils.hnet",
    "compute_bits_per_byte": "network.utils.hnet",
    "CandidateOperator": "network.utils.arch_candidates",
    "profile_candidate": "network.utils.arch_candidates",
    "NegativeLabelRule": "network.utils.arch_candidates",
    "run_image_benchmark": "network.utils.cnn_benchmark",
    "bridge_report": "network.utils.bridges",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'network.utils' has no attribute {name!r}")
