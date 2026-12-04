"""物理回插手術器（藍圖第五章第 2 點：Plug-back Surgery）。

做什麼
------
:class:`PlugBackSurgery` 對一個真實的 ``nn.Module``：

1. **切除**：把彩票神經元的進入權重列、偏置、輸出權重欄「實際歸零」
   （改的是 ``Parameter`` 本身，不是只在前向時乘遮罩）；
2. **回插**：在模型根模組註冊前向鉤子，把公式算子 ``F(x)`` 加到指定輸出欄上，
   也就是把公式「接回前向計算圖」：``f_plugged(x) = f_ablated(x) + F(x)``；
3. **還原**：把手術前保存的權重副本逐位寫回並移除鉤子；還原後可用
   :meth:`PlugBackSurgery.state_bytes` 做逐位元組比對。

子路徑輸出的統一定義（模仿器、公式擬合、回插共用）：
``subpath(x) = f_original(x) − f_ablated(x)``，在模型輸出端（端到端）量測。

:meth:`PlugBackSurgery.measure` 實測並回傳：
* 只切除、不接公式時的輸出誤差（證明這條路徑確實有用）；
* 接上公式後的輸出誤差；
* 端到端任務得分與保留率（呼叫端提供留出資料與得分函數）；
* 位元組壓縮比 = 被歸零參數的實際位元組 ÷ 公式二進位編碼長度。

沒有橋接既有元件；全部是本模組自己的最小實作。
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch import nn

from .distiller import nmse
from .ticket import get_submodule

__all__ = ["PlugBackSurgery"]


class PlugBackSurgery:
    """可還原的切除＋公式回插手術。

    參數
    ----
    model:        要動手術的模型。
    neuron_indices: 要切除的神經元（彩票）。
    in_layer / out_layer: 產生與讀取該層激活的 ``nn.Linear`` 名稱。
    out_index:    公式要加在哪一個輸出欄（模型輸出為 ``[N, K]``）；預設 0。
    """

    def __init__(self, model: nn.Module, neuron_indices: Sequence[int], in_layer: str,
                 out_layer: str, out_index: int = 0) -> None:
        self.model = model
        self.idx = sorted(int(i) for i in neuron_indices)
        self.in_layer = in_layer
        self.out_layer = out_layer
        self.out_index = int(out_index)
        self._saved: Optional[Dict[str, torch.Tensor]] = None
        self._handle = None
        self.active = False

    # ------------------------------------------------------------ 位元組計算
    def replaced_params(self) -> int:
        """會被歸零的參數個數：進入權重列 + 偏置 + 輸出權重欄。"""
        lin_in = get_submodule(self.model, self.in_layer)
        lin_out = get_submodule(self.model, self.out_layer)
        k = len(self.idx)
        n = k * lin_in.weight.shape[1] + k * lin_out.weight.shape[0]
        if lin_in.bias is not None:
            n += k
        return int(n)

    def replaced_bytes(self) -> int:
        """被取代參數實際佔用的位元組（依參數 dtype 的 element_size 計算）。"""
        lin_in = get_submodule(self.model, self.in_layer)
        return self.replaced_params() * lin_in.weight.element_size()

    @staticmethod
    def state_bytes(model: nn.Module) -> Dict[str, bytes]:
        """把整個 state_dict 轉成原始位元組（逐位比對用；能分辨 −0.0 與 0.0）。"""
        return {k: v.detach().cpu().contiguous().numpy().tobytes() for k, v in model.state_dict().items()}

    # ------------------------------------------------------------ 手術
    @torch.no_grad()
    def apply(self, formula: Optional[Callable[[torch.Tensor], torch.Tensor]] = None) -> "PlugBackSurgery":
        """切除彩票神經元；若給 ``formula`` 就同時把它接回前向圖。"""
        if self.active:
            raise RuntimeError("手術已在進行中，請先 restore()")
        lin_in = get_submodule(self.model, self.in_layer)
        lin_out = get_submodule(self.model, self.out_layer)
        # 保存原權重的完整副本（還原時逐位寫回）
        self._saved = {
            "in_w": lin_in.weight.detach().clone(),
            "out_w": lin_out.weight.detach().clone(),
        }
        if lin_in.bias is not None:
            self._saved["in_b"] = lin_in.bias.detach().clone()
        idx = torch.tensor(self.idx, dtype=torch.long)
        if len(self.idx):
            lin_in.weight[idx] = 0.0
            if lin_in.bias is not None:
                lin_in.bias[idx] = 0.0
            lin_out.weight[:, idx] = 0.0
        if formula is not None:
            col = self.out_index

            def hook(_mod, inputs, out):
                x = inputs[0]
                add = formula(x).reshape(-1).to(out.dtype)
                out = out.clone()
                out[:, col] = out[:, col] + add
                return out

            self._handle = self.model.register_forward_hook(hook)
        self.active = True
        return self

    @torch.no_grad()
    def restore(self) -> None:
        """移除公式鉤子並把權重逐位寫回。"""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        if self._saved is not None:
            lin_in = get_submodule(self.model, self.in_layer)
            lin_out = get_submodule(self.model, self.out_layer)
            lin_in.weight.copy_(self._saved["in_w"])
            lin_out.weight.copy_(self._saved["out_w"])
            if "in_b" in self._saved:
                lin_in.bias.copy_(self._saved["in_b"])
            self._saved = None
        self.active = False

    def __enter__(self) -> "PlugBackSurgery":
        return self

    def __exit__(self, *exc) -> None:
        self.restore()

    # ------------------------------------------------------------ 量測
    @torch.no_grad()
    def outputs(self, x: torch.Tensor, formula=None, ablate: bool = True) -> torch.Tensor:
        """回傳指定輸出欄：ablate=False → 原模型；ablate=True → 切除（＋可選公式）。"""
        if not ablate:
            return self.model(x)[:, self.out_index].detach()
        self.apply(formula)
        try:
            return self.model(x)[:, self.out_index].detach()
        finally:
            self.restore()

    @torch.no_grad()
    def subpath_output(self, x: torch.Tensor) -> torch.Tensor:
        """子路徑輸出 = f_original(x) − f_ablated(x)（模仿與擬合的共同目標）。"""
        return self.outputs(x, ablate=False) - self.outputs(x, ablate=True)

    @torch.no_grad()
    def measure(
        self,
        formula,
        x_eval: torch.Tensor,
        y_true: torch.Tensor,
        score_fn: Callable[[torch.Tensor, torch.Tensor], float],
        formula_bytes: Optional[int] = None,
    ) -> Dict[str, object]:
        """在（留出）資料上實測切除與回插的效果。

        ``score_fn(output_column, y_true) -> float``：端到端任務得分（越高越好）。
        輸出誤差皆為 NMSE（相對於原模型輸出的變異數）。
        """
        f0 = self.outputs(x_eval, ablate=False)
        fa = self.outputs(x_eval, ablate=True)
        fp = self.outputs(x_eval, formula=formula, ablate=True)
        s0 = float(score_fn(f0, y_true))
        sa = float(score_fn(fa, y_true))
        sp = float(score_fn(fp, y_true))
        rb = self.replaced_bytes()
        fb = int(formula_bytes) if formula_bytes is not None else (
            formula.n_bytes() if hasattr(formula, "n_bytes") else None)
        retention = sp / s0 if abs(s0) > 1e-9 else None
        ratio = rb / fb if fb else None
        return {
            "ablated_output_error": nmse(fa, f0),
            "plugged_output_error": nmse(fp, f0),
            "score_original": s0,
            "score_ablated": sa,
            "score_plugged": sp,
            "score_retention": _finite(retention),
            "replaced_params": self.replaced_params(),
            "replaced_bytes": rb,
            "formula_bytes": fb,
            "compression_ratio": _finite(ratio),
        }


def _finite(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None
