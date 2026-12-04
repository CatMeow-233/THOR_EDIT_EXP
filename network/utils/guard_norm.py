"""無狀態硬規則穩定層：``StatelessGuardNorm``（藍圖第二章「外掛穩定機制」）。

背景（實測校準）：
    可訓練的 <2KB 神經穩定器實測輸給無參數的 AutoClip；可訓練穩定器自己會隨壞梯度漂移。
    所以這裡的穩定層**沒有任何可訓練參數、沒有任何 buffer、也不保留任何歷史**：
    同一個輸入永遠得到同一個輸出，和之前看過什麼完全無關。

和既有 AutoClip 的差別（需求用語「AutoClip」→ 實際符號）：
    * ``research_rl.wild_path_lab.tri_hybrid_opt._CandidateOptimizer``（``_AdafactorAutoClip`` 的父類，
      經 ``make_optimizer("adafactor_autoclip", ...)`` 建立）：把**過去最多 ``clip_window`` 步**的
      更新範數存在 ``optimizer.state["candidate_norm_history"]``，取第 ``clip_percentile`` 百分位數
      當門檻——門檻是「時間軸上的百分位數」，因此有歷史、會隨訓練過程改變，也必須跟著 checkpoint 保存。
    * ``research_rl.next_experiments.neural_stabilizer`` 的 ``autoclip_ema`` 變體：保留梯度 RMS 的 EMA。
    * 本模組借用的是同一個想法——「用百分位數統計量決定裁剪門檻、只縮小不放大」——
      但把百分位數改成**當下這個張量內部（空間軸）**的統計量：各列範數的第 p 百分位數乘上倍數。
      再加上絕對上限與非有限值處理。代價是：若整批資料一起變大，相對規則不會觸發，
      只有絕對上限會擋（示範裡有一個案例照實呈現這點）。

本模組沒有匯入 ``research_rl``；AutoClip 的對照在 ``network.utils.bridges`` 與測試裡實際執行。

提供：
    * ``StatelessGuardNorm``：作用在激活（最後一維是特徵）上的穩定層。
    * ``stateless_clip_grad_``：作用在梯度上的無狀態裁剪（每個參數張量依當下各張量範數的百分位數裁剪）。
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import Tensor, nn


def _guard_rows(x: Tensor, *, max_abs: float, percentile: float, multiple: float,
                max_row_norm: float | None, min_rows: int) -> tuple[Tensor, dict]:
    """純函式：回傳（穩定後張量，統計報告）。不讀寫任何外部狀態。"""
    nonfinite = int((~torch.isfinite(x)).sum())
    # 1) 非有限值：NaN → 0，±Inf → ±max_abs（硬規則，不猜）
    y = torch.nan_to_num(x, nan=0.0, posinf=max_abs, neginf=-max_abs)
    # 2) 逐元素絕對上限
    clamped = int((y.abs() > max_abs).sum())
    y = y.clamp(-max_abs, max_abs)
    # 3) 逐列範數裁剪：門檻 = 當下各列範數的第 p 百分位數 × multiple（空間軸統計量，非歷史）
    rows = y.reshape(-1, y.shape[-1]) if y.ndim >= 1 and y.numel() else y.reshape(0, 1)
    norms = rows.norm(dim=-1)
    limit = None
    if rows.shape[0] >= min_rows and rows.shape[0] > 0:
        limit = float(torch.quantile(norms.float(), percentile / 100.0)) * multiple
    if max_row_norm is not None:
        limit = max_row_norm if limit is None else min(limit, max_row_norm)
    scaled_rows = 0
    if limit is not None and rows.shape[0] > 0:
        # 只縮小不放大：factor = min(1, limit / norm)
        factor = torch.where(norms > limit, limit / norms.clamp_min(1e-30), torch.ones_like(norms))
        scaled_rows = int((norms > limit).sum())
        rows = rows * factor.unsqueeze(-1)
        y = rows.reshape(y.shape)
    report = {"nonfinite_replaced": nonfinite, "elements_clamped": clamped,
              "row_limit": limit, "rows_scaled": scaled_rows}
    return y, report


class StatelessGuardNorm(nn.Module):
    """無狀態硬規則穩定層（沒有參數、沒有 buffer、沒有歷史）。

    參數：
        max_abs: 逐元素絕對上限；±Inf 會被換成 ±max_abs，NaN 換成 0。
        percentile: 列範數百分位數（0～100），只用當下這個張量計算。
        multiple: 列範數門檻 = 百分位數 × multiple。
        max_row_norm: 列範數的絕對上限（可選；用來擋「整批一起變大」的情況）。
        min_rows: 列數少於此值時不用相對規則（統計量不可靠），只用絕對規則。
    """

    def __init__(self, *, max_abs: float = 1e4, percentile: float = 50.0, multiple: float = 4.0,
                 max_row_norm: float | None = None, min_rows: int = 4) -> None:
        super().__init__()
        if not (max_abs > 0 and math.isfinite(max_abs)):
            raise ValueError("max_abs 必須是有限正數")
        if not (0.0 <= percentile <= 100.0) or not (multiple > 0):
            raise ValueError("percentile 必須在 [0, 100]，multiple 必須為正")
        # 這些都是普通 Python 數字（設定值），不是張量狀態，也不會被訓練或更新
        self.max_abs = float(max_abs)
        self.percentile = float(percentile)
        self.multiple = float(multiple)
        self.max_row_norm = None if max_row_norm is None else float(max_row_norm)
        self.min_rows = int(min_rows)

    def _kwargs(self) -> dict:
        return dict(max_abs=self.max_abs, percentile=self.percentile, multiple=self.multiple,
                    max_row_norm=self.max_row_norm, min_rows=self.min_rows)

    def forward(self, x: Tensor) -> Tensor:
        return _guard_rows(x, **self._kwargs())[0]

    def forward_with_report(self, x: Tensor) -> tuple[Tensor, dict]:
        """同 ``forward``，另外回傳這一次的統計（報告不會存在模組上）。"""
        return _guard_rows(x, **self._kwargs())

    def extra_repr(self) -> str:
        return (f"max_abs={self.max_abs:g}, percentile={self.percentile:g}, multiple={self.multiple:g}, "
                f"max_row_norm={self.max_row_norm}, min_rows={self.min_rows}")


@torch.no_grad()
def stateless_clip_grad_(parameters: Iterable[Tensor], *, percentile: float = 50.0, multiple: float = 4.0,
                         max_norm: float | None = None) -> dict:
    """無狀態梯度裁剪（就地修改 ``.grad``）。

    規則只看「這一步」的梯度：
        1. 非有限梯度元素換成 0；
        2. 每個參數張量的梯度範數，裁到「當下所有張量梯度範數第 p 百分位數 × multiple」以下；
        3. 若給 ``max_norm``，再把整體範數裁到 ``max_norm`` 以下。
    和 AutoClip 不同，這裡不保留任何歷史；同樣的梯度永遠得到同樣的裁剪結果。
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return {"tensors": 0, "nonfinite_replaced": 0, "tensors_scaled": 0, "limit": None, "global_factor": 1.0}
    nonfinite = 0
    for g in grads:
        bad = ~torch.isfinite(g)
        nonfinite += int(bad.sum())
        g.masked_fill_(bad, 0.0)
    norms = torch.stack([g.norm() for g in grads]).float()
    limit = float(torch.quantile(norms, percentile / 100.0)) * multiple
    scaled = 0
    for g, n in zip(grads, norms.tolist()):
        if n > limit > 0:
            g.mul_(limit / n)
            scaled += 1
    global_factor = 1.0
    if max_norm is not None:
        total = math.sqrt(sum(float(g.norm()) ** 2 for g in grads))
        if total > max_norm > 0:
            global_factor = max_norm / total
            for g in grads:
                g.mul_(global_factor)
    return {"tensors": len(grads), "nonfinite_replaced": nonfinite, "tensors_scaled": scaled,
            "limit": limit, "global_factor": global_factor}
