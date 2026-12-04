"""路徑模仿器（藍圖第五章第 2 點：先模仿激活子路徑的行為）。

:class:`PathImitator` 訓練一個比原子路徑更小的 MLP 去模仿「子路徑輸出」
（``f_original(x) − f_ablated(x)``，定義見 :mod:`network.formula.surgery`），
並回報擬合資料與留出資料上的模仿誤差（NMSE）。

在示範流程中，模仿器是「行為蒸餾」這條通道的量測：它證明子路徑的行為可以被更小的
黑箱模型複製；公式擬合則直接以子路徑真實輸出為目標（不經過模仿器，避免把模仿誤差
疊加進公式）。這個選擇寫在示範的 caveats 裡。

自己實作的最小版本，不是橋接。全部使用本地 ``torch.Generator``。
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from .distiller import nmse

__all__ = ["PathImitator"]


class PathImitator(nn.Module):
    """小型模仿網路：``Linear(d, hidden) → Tanh → Linear(hidden, 1)``。"""

    def __init__(self, input_dim: int, hidden: int = 8, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        with torch.no_grad():
            for lin in (self.net[0], self.net[2]):
                bound = 1.0 / lin.in_features ** 0.5
                lin.weight.copy_((torch.rand(lin.weight.shape, generator=g) * 2 - 1) * bound)
                lin.bias.copy_((torch.rand(lin.bias.shape, generator=g) * 2 - 1) * bound)
        self._y_mean = 0.0
        self._y_std = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.net(x.to(torch.float32)).reshape(-1) * self._y_std + self._y_mean)

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def fit(self, x: torch.Tensor, y: torch.Tensor, steps: int = 1200, lr: float = 1e-2) -> Dict[str, float]:
        """以 MSE 全批次訓練；目標先標準化以穩定訓練。回傳擬合資料上的 NMSE。"""
        y = y.detach().reshape(-1).to(torch.float32)
        self._y_mean = float(y.mean())
        self._y_std = float(y.std()) if float(y.std()) > 1e-8 else 1.0
        yz = (y - self._y_mean) / self._y_std
        x = x.detach().to(torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((self.net(x).reshape(-1) - yz) ** 2)
            loss.backward()
            opt.step()
        return {"train_error": self.evaluate(x, y)}

    @torch.no_grad()
    def evaluate(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return nmse(self(x), y)
