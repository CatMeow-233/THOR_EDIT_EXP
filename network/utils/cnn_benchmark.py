"""CNN 視覺切入基準（藍圖第三章「實驗落地策略優先從捲積圖像識別任務切入」）。

做什麼：
    * ``make_synthetic_shapes``：用程式產生小型合成圖像（不下載任何資料集）。
      4 類 12×12 灰階圖：水平線、垂直線、主對角線、反對角線；位置與長度隨機，加上高斯雜訊。
      訓練集與留出集用**不同的亂數產生器**產生，留出資料不參與擬合。
    * ``SmallCNN``、``MLPBaseline``、``RowSequenceClassifier``（把圖像每一列當成一步，
      接上 ``arch_candidates`` 的任一候選算子，讓跨架構候選也能在同一基準上比較）。
    * ``run_image_benchmark``：統一訓練與評估介面，回報參數量、訓練／留出準確率，
      以及隨機猜測的基準線 ``chance = 1 / 類別數``。
      ``shuffle_labels=True`` 是對照組：打亂訓練標籤後，留出準確率應該掉回隨機猜測附近。

全部自己實作，非橋接。規模極小（數百張圖、幾千個參數），只是機制示範。
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

CLASS_NAMES = ("horizontal", "vertical", "diagonal", "anti_diagonal")


def make_synthetic_shapes(n: int, generator: torch.Generator, *, size: int = 12,
                          noise: float = 0.35) -> tuple[Tensor, Tensor]:
    """產生 n 張合成圖像與標籤（類別平均分配後打亂）。"""
    labels = torch.arange(n) % len(CLASS_NAMES)
    labels = labels[torch.randperm(n, generator=generator)]
    images = torch.zeros(n, 1, size, size)
    for i, c in enumerate(labels.tolist()):
        length = int(torch.randint(5, size + 1, (1,), generator=generator))
        r = int(torch.randint(0, size, (1,), generator=generator))
        s = int(torch.randint(0, size - length + 1, (1,), generator=generator))
        idx = torch.arange(s, s + length)
        if c == 0:  # 水平線：固定列 r
            images[i, 0, r, idx] = 1.0
        elif c == 1:  # 垂直線：固定行 r
            images[i, 0, idx, r] = 1.0
        else:
            # 對角線：起點偏移 off，確保整條線都在圖內
            off = int(torch.randint(0, size - length + 1, (1,), generator=generator))
            cols = idx if c == 2 else (size - 1 - idx)
            images[i, 0, off + (idx - s), cols] = 1.0
    images = images + noise * torch.randn(images.shape, generator=generator)
    return images, labels


class SmallCNN(nn.Module):
    """兩層卷積 + 全域平均池化 + 線性分類頭。"""

    def __init__(self, n_classes: int = 4, width: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, n_classes))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class MLPBaseline(nn.Module):
    """攤平後的兩層 MLP（沒有平移不變性的對照）。"""

    def __init__(self, n_classes: int = 4, size: int = 12, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(size * size, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class RowSequenceClassifier(nn.Module):
    """把圖像的每一列當成序列的一步，接上任一候選算子，最後一步的輸出接分類頭。"""

    def __init__(self, op_factory: Callable[[int], nn.Module], n_classes: int = 4, size: int = 12,
                 d_model: int = 16) -> None:
        super().__init__()
        self.inp = nn.Linear(size, d_model)
        self.op = op_factory(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        seq = self.inp(x[:, 0])  # [B, 列數, d]
        return self.head(self.op(seq).mean(1))


def _accuracy(model: nn.Module, x: Tensor, y: Tensor) -> float:
    with torch.no_grad():
        return float((model(x).argmax(-1) == y).float().mean())


def run_image_benchmark(candidates: dict[str, Callable[[], nn.Module]], *, seed: int = 0, n_train: int = 256,
                        n_heldout: int = 256, epochs: int = 15, batch_size: int = 32, lr: float = 0.01,
                        shuffle_labels: bool = False) -> dict:
    """在合成圖像上訓練每個候選並回報準確率。``shuffle_labels`` 為對照組（打亂訓練標籤）。"""
    gen_train = torch.Generator().manual_seed(seed)
    gen_held = torch.Generator().manual_seed(seed + 10_000)  # 留出集使用獨立的產生器
    x_tr, y_tr = make_synthetic_shapes(n_train, gen_train)
    x_te, y_te = make_synthetic_shapes(n_heldout, gen_held)
    if shuffle_labels:
        y_tr = y_tr[torch.randperm(n_train, generator=torch.Generator().manual_seed(seed + 1))]
    rows = []
    for name, factory in candidates.items():
        torch.manual_seed(seed)
        model = factory()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        order_gen = torch.Generator().manual_seed(seed + 2)
        for _ in range(epochs):
            perm = torch.randperm(n_train, generator=order_gen)
            for i in range(0, n_train, batch_size):
                idx = perm[i:i + batch_size]
                loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        rows.append({
            "name": name,
            "params": int(sum(p.numel() for p in model.parameters())),
            "heldout_accuracy": _accuracy(model, x_te, y_te),
            "train_accuracy": _accuracy(model, x_tr, y_tr),
        })
    return {
        "dataset": "synthetic_lines_12x12（程式產生：水平／垂直／主對角／反對角線 + 高斯雜訊 σ=0.35）",
        "n_train": n_train,
        "n_heldout": n_heldout,
        "n_classes": len(CLASS_NAMES),
        "chance": 1.0 / len(CLASS_NAMES),
        "epochs": epochs,
        "shuffled_train_labels": shuffle_labels,
        "candidates": rows,
    }
