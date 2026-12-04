"""線性／嶺回歸閉式修正器（藍圖第二章異常回退、第七章獨立對照區）。

做什麼：
    用正規方程 ``(XᵀX + λI) w = Xᵀy`` 的閉式解擬合線性模型，
    以 ``torch.linalg.solve`` 在真實張量上求解（λ=0 就是普通最小平方，
    若矩陣奇異則退回 ``torch.linalg.lstsq``）。截距不受懲罰：先把 X、y 置中再解。

用途：
    * 同預算照妖鏡的傳統基線（一次閉式解只需要「一次前向」看完資料）。
    * 異常回退時，可把模型最後一層線性頭直接用閉式解重設（``fit_linear_head_``）。

橋接：無。這是自己實作的最小傳統方法，不依賴 ``research_rl``。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RidgeClosedForm:
    """嶺回歸閉式解。``lam=0`` 時等同普通線性回歸。

    參數：
        lam: L2 懲罰強度 λ（不懲罰截距）。
        fit_intercept: 是否擬合截距。
    """

    def __init__(self, lam: float = 1e-3, *, fit_intercept: bool = True) -> None:
        if not (lam >= 0.0):
            raise ValueError("lam 必須是非負數")
        self.lam = float(lam)
        self.fit_intercept = bool(fit_intercept)
        self.weight: Tensor | None = None  # 形狀 [特徵, 輸出]
        self.bias: Tensor | None = None  # 形狀 [輸出]

    def fit(self, x: Tensor, y: Tensor) -> "RidgeClosedForm":
        """在 (x, y) 上求閉式解；x 為 [n, d]，y 為 [n] 或 [n, k]。"""
        if x.ndim != 2:
            raise ValueError("x 必須是二維 [n, d]")
        y2 = y.reshape(y.shape[0], -1) if y.ndim > 1 else y.reshape(-1, 1)
        if y2.shape[0] != x.shape[0]:
            raise ValueError("x 與 y 的列數不一致")
        if not (torch.isfinite(x).all() and torch.isfinite(y2).all()):
            raise ValueError("閉式解拒絕非有限值的資料")
        x64, y64 = x.double(), y2.double()
        # 截距不受懲罰：置中後再解，截距由均值還原
        if self.fit_intercept:
            x_mean, y_mean = x64.mean(0, keepdim=True), y64.mean(0, keepdim=True)
        else:
            x_mean = torch.zeros(1, x64.shape[1], dtype=x64.dtype)
            y_mean = torch.zeros(1, y64.shape[1], dtype=y64.dtype)
        xc, yc = x64 - x_mean, y64 - y_mean
        # 正規方程：(XᵀX + λI) w = Xᵀy
        gram = xc.T @ xc + self.lam * torch.eye(xc.shape[1], dtype=x64.dtype)
        rhs = xc.T @ yc
        try:
            w = torch.linalg.solve(gram, rhs)
        except RuntimeError:
            # 奇異矩陣（例如 λ=0 且特徵共線）：退回最小範數最小平方解
            w = torch.linalg.lstsq(gram, rhs).solution
        b = (y_mean - x_mean @ w).reshape(-1)
        self.weight = w.to(x.dtype)
        self.bias = b.to(x.dtype)
        self._squeeze = y.ndim == 1
        return self

    def predict(self, x: Tensor) -> Tensor:
        if self.weight is None:
            raise RuntimeError("請先呼叫 fit")
        out = x @ self.weight + self.bias
        return out.reshape(-1) if self._squeeze else out

    def mse(self, x: Tensor, y: Tensor) -> float:
        """均方誤差（呼叫端要自己說清楚這是訓練或留出資料）。"""
        return float((self.predict(x) - y).pow(2).mean())

    def state_bytes(self) -> int:
        """閉式解保留的狀態位元組數（權重＋截距），給同字節預算用。"""
        if self.weight is None:
            return 0
        return int(self.weight.nbytes + self.bias.nbytes)


@torch.no_grad()
def fit_linear_head_(head: nn.Linear, features: Tensor, targets: Tensor, *, lam: float = 1e-3) -> RidgeClosedForm:
    """用閉式解直接重設一個 ``nn.Linear`` 頭的權重（就地修改），回傳求解器。

    features 是該頭的輸入（[n, in_features]），targets 是期望輸出。
    這是異常回退的「傳統修正」選項之一：不靠梯度，一次解完。
    """
    solver = RidgeClosedForm(lam, fit_intercept=head.bias is not None).fit(features, targets)
    w = solver.weight.T.reshape(head.weight.shape)
    head.weight.copy_(w)
    if head.bias is not None:
        head.bias.copy_(solver.bias.reshape(head.bias.shape))
    return solver
