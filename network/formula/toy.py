"""第五章示範與測試共用的小型網路與訓練工具（自己實作，不是橋接）。

* :class:`TinyMLP`：``fc1 → act → fc2`` 的單隱藏層網路，子模組有固定名稱
  （``fc1``、``act``、``fc2``），方便激活彩票提取器掛鉤子、手術器定位權重。
* :func:`train_tiny_mlp`：全批次 Adam 訓練；可選擇對隱藏層激活加 L1 稀疏懲罰。
  L1 懲罰會讓規律集中到少數神經元上，讓「激活彩票」成為真正的小子集——這是刻意的
  訓練選擇，示範輸出的 caveats 會照實寫明。

全部使用本地 ``torch.Generator``，不改動全域亂數狀態與全域預設 dtype。
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

__all__ = ["TinyMLP", "train_tiny_mlp", "count_params"]


class TinyMLP(nn.Module):
    """單隱藏層 MLP：``y = fc2(act(fc1(x)))``。"""

    def __init__(self, input_dim: int, hidden: int, out_dim: int = 1, act: str = "relu",
                 seed: int = 0, zero_out_rows: Optional[list] = None) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.fc1 = nn.Linear(input_dim, hidden)
        self.act = {"relu": nn.ReLU(), "tanh": nn.Tanh(), "silu": nn.SiLU()}[act]
        self.fc2 = nn.Linear(hidden, out_dim)
        # 用本地亂數產生器重設初始值（不依賴全域種子）
        with torch.no_grad():
            for lin in (self.fc1, self.fc2):
                bound = 1.0 / lin.in_features ** 0.5
                lin.weight.copy_((torch.rand(lin.weight.shape, generator=g) * 2 - 1) * bound)
                lin.bias.copy_((torch.rand(lin.bias.shape, generator=g) * 2 - 1) * bound)
            # 指定的輸出列歸零（合併示範用：主模組原本「沒有」這個能力）
            for r in zero_out_rows or []:
                self.fc2.weight[r].zero_()
                self.fc2.bias[r].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        return self.fc2(self.act(self.fc1(x)))

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.fc1(x))


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def train_tiny_mlp(
    model: TinyMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    loss: str = "mse",
    steps: int = 1500,
    lr: float = 1e-2,
    l1_act: float = 0.0,
    weight_decay: float = 0.0,
    out_rows: Optional[list] = None,
) -> float:
    """全批次 Adam 訓練，回傳最後的訓練損失。

    ``y`` 形狀為 ``[N]``（單輸出）或 ``[N, len(out_rows)]``。
    ``out_rows``：只在這些輸出列上算損失（其餘輸出列不受梯度影響）。
    ``l1_act``：隱藏層激活的 L1 稀疏懲罰係數。
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rows = out_rows if out_rows is not None else [0]
    tgt = y.reshape(y.shape[0], -1)
    last = float("nan")
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        h = model.hidden(x)
        out = model.fc2(h)[:, rows]
        if loss == "mse":
            l_main = torch.mean((out - tgt) ** 2)
        elif loss == "bce":
            l_main = nn.functional.binary_cross_entropy_with_logits(out, tgt)
        else:
            raise ValueError(loss)
        l_total = l_main + l1_act * h.abs().mean()
        l_total.backward()
        # 沒被訓練的輸出列：把梯度清掉（Adam 的權重衰減也不該碰它們）
        if out_rows is not None:
            other = [r for r in range(model.fc2.out_features) if r not in rows]
            if other:
                model.fc2.weight.grad[other] = 0.0
                model.fc2.bias.grad[other] = 0.0
        opt.step()
        last = float(l_main.detach())
    return last
