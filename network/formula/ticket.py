"""激活彩票提取器（藍圖第五章第 1 點：激活驅動的彩票路徑直接合併）。

做什麼
------
* :class:`ActivationTicketExtractor` 在真實的 ``nn.Module`` 某一層掛前向鉤子
  （``register_forward_hook``），對「指定問題」的探針輸入統計每個神經元的激活，
  依激活強度（平均絕對值）由高到低選神經元，停止規則三選一：固定 top-k、累積激活佔比達 ``mass``、
  或 ``sufficiency=ε``（只保留這些神經元時模型輸出 NMSE ≤ ε 的最小集合，示範用這個），
  得到一條「動態激活彩票路徑」與結構化稀疏遮罩（布林向量，長度 = 該層寬度）。
* 鉤子一律在 ``try/finally`` 裡移除，用完不留任何鉤子（測試會掃描每個子模組檢查）。
* :meth:`ActivationTicketExtractor.merge_into` 把這條子路徑的權重（進入權重列、偏置、
  輸出權重欄）直接搬進另一個同結構的主模組；主模組上的落點預設選「在主模組自己的任務上
  最不活躍的神經元」，利用神經元排列對稱性避免覆蓋主模組原有能力。

與藍圖的關係：這是「特定問題實際激活的神經元」，不是靜態隨機初值 θ0 的盲猜彩票。
沒有橋接任何既有元件；全部是本模組自己的最小實作。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

__all__ = ["ActivationTicket", "ActivationTicketExtractor", "get_submodule", "count_hooks"]


def get_submodule(model: nn.Module, name: str) -> nn.Module:
    """依點分路徑取子模組；空字串代表模型本身。"""
    return model if name in ("", None) else model.get_submodule(name)


def count_hooks(model: nn.Module) -> int:
    """數模型所有子模組上的前向鉤子與前向前置鉤子總數（測試用來確認鉤子已移除）。"""
    total = 0
    for m in model.modules():
        total += len(m._forward_hooks) + len(m._forward_pre_hooks)
    return total


@dataclass
class ActivationTicket:
    """一條激活彩票路徑。"""

    layer: str
    layer_width: int
    neuron_indices: List[int]
    mask: torch.Tensor  # bool [layer_width]，True = 屬於彩票
    scores: torch.Tensor  # float [layer_width]，每個神經元的激活統計量
    mass_covered: float  # 彩票神經元佔總激活量的比例
    n_probe: int
    stats: Dict[str, torch.Tensor] = field(default_factory=dict)
    sufficiency_error: Optional[float] = None  # 只保留彩票時的輸出 NMSE（用 sufficiency 規則時才有）

    @property
    def size(self) -> int:
        return len(self.neuron_indices)

    def complement(self, k: Optional[int] = None, generator: Optional[torch.Generator] = None) -> List[int]:
        """非彩票神經元；給 ``k`` 時隨機取 k 個（對照組用）。"""
        rest = [i for i in range(self.layer_width) if not bool(self.mask[i])]
        if k is None:
            return rest
        if k > len(rest):
            raise ValueError("非彩票神經元不足")
        perm = torch.randperm(len(rest), generator=generator)[:k]
        return sorted(rest[int(i)] for i in perm)


class ActivationTicketExtractor:
    """以前向鉤子統計激活並選出彩票子路徑。

    參數
    ----
    model:  任意 ``nn.Module``。
    layer:  要統計的子模組名稱（其輸出形狀須為 ``[N, H]`` 或 ``[N, ..., H]``）。
    """

    def __init__(self, model: nn.Module, layer: str) -> None:
        self.model = model
        self.layer = layer
        self._module = get_submodule(model, layer)

    @torch.no_grad()
    def collect(self, x: torch.Tensor, batch_size: int = 512) -> Dict[str, torch.Tensor]:
        """跑探針輸入並統計每個神經元：平均絕對激活、平均激活、非零頻率。"""
        acc: Dict[str, torch.Tensor] = {}
        count = [0]

        def hook(_mod, _inp, out):
            a = out.detach().reshape(-1, out.shape[-1]).to(torch.float64)
            if not acc:
                h = a.shape[1]
                acc["sum_abs"] = torch.zeros(h, dtype=torch.float64)
                acc["sum"] = torch.zeros(h, dtype=torch.float64)
                acc["nonzero"] = torch.zeros(h, dtype=torch.float64)
            acc["sum_abs"] += a.abs().sum(0)
            acc["sum"] += a.sum(0)
            acc["nonzero"] += (a.abs() > 1e-8).to(torch.float64).sum(0)
            count[0] += a.shape[0]

        handle = self._module.register_forward_hook(hook)
        was_training = self.model.training
        try:
            self.model.eval()
            for i in range(0, x.shape[0], batch_size):
                self.model(x[i : i + batch_size])
        finally:
            # 無論成功與否都移除鉤子、恢復訓練模式
            handle.remove()
            self.model.train(was_training)
        if not acc:
            raise RuntimeError(f"層 {self.layer!r} 在前向中沒有被呼叫")
        n = float(count[0])
        return {
            "mean_abs": acc["sum_abs"] / n,
            "mean": acc["sum"] / n,
            "fire_rate": acc["nonzero"] / n,
            "n": torch.tensor(n),
        }

    @torch.no_grad()
    def keep_only_error(self, x: torch.Tensor, keep: Sequence[int], width: int,
                        out_index: Optional[int] = None) -> float:
        """只保留 ``keep`` 神經元（其餘在該層輸出處遮成 0）時，模型輸出相對原輸出的 NMSE。

        用前向鉤子做遮罩，鉤子在 finally 中移除；不改動任何權重。
        """
        mask = torch.zeros(width)
        mask[list(keep)] = 1.0

        def hook(_mod, _inp, out):
            return out * mask.to(out.dtype)

        was_training = self.model.training
        self.model.eval()
        try:
            full = self.model(x)
            handle = self._module.register_forward_hook(hook)
            try:
                kept = self.model(x)
            finally:
                handle.remove()
        finally:
            self.model.train(was_training)
        if out_index is not None:
            full, kept = full[:, out_index], kept[:, out_index]
        full = full.reshape(-1).to(torch.float64)
        kept = kept.reshape(-1).to(torch.float64)
        var = float(full.var(unbiased=False))
        mse = float(torch.mean((kept - full) ** 2))
        return mse / var if var > 1e-12 else mse

    def extract(self, x_probe: torch.Tensor, mass: float = 0.9, top_k: Optional[int] = None,
                max_k: Optional[int] = None, sufficiency: Optional[float] = None,
                out_index: Optional[int] = None) -> ActivationTicket:
        """選出彩票，三種停止規則（擇一，優先順序 top_k > sufficiency > mass）：

        * ``top_k``：固定取激活最高的 k 個；
        * ``sufficiency=ε``：依激活由高到低逐一加入，取「只保留這些神經元時，模型輸出相對原輸出
          的 NMSE ≤ ε」的最小集合（在探針輸入上檢查；保證彩票本身足以重現該問題的行為）；
        * ``mass``：取累積平均絕對激活佔比達 ``mass`` 的最少神經元。
        """
        st = self.collect(x_probe)
        scores = st["mean_abs"]
        width = scores.shape[0]
        order = torch.argsort(scores, descending=True)
        total = float(scores.sum())
        suff_err = None
        if top_k is not None:
            k = int(top_k)
        elif sufficiency is not None:
            k = width
            for kk in range(1, width + 1):
                err = self.keep_only_error(x_probe, [int(i) for i in order[:kk]], width, out_index)
                if err <= sufficiency:
                    k, suff_err = kk, err
                    break
        else:
            if total <= 0:
                k = 0
            else:
                cum = torch.cumsum(scores[order], 0) / total
                k = int(torch.searchsorted(cum, torch.tensor(mass, dtype=cum.dtype)).item()) + 1
        if max_k is not None:
            k = min(k, int(max_k))
        k = max(0, min(k, width))
        idx = sorted(int(i) for i in order[:k])
        mask = torch.zeros(width, dtype=torch.bool)
        mask[idx] = True
        covered = float(scores[mask].sum() / total) if total > 0 else 0.0
        return ActivationTicket(self.layer, width, idx, mask, scores.to(torch.float32), covered,
                                int(x_probe.shape[0]), {k2: v for k2, v in st.items() if k2 != "n"},
                                suff_err)

    # ------------------------------------------------------------------ 合併
    @staticmethod
    @torch.no_grad()
    def merge_into(
        donor: nn.Module,
        host: nn.Module,
        neuron_indices: Sequence[int],
        in_layer: str,
        out_layer: str,
        out_rows: Optional[Sequence[int]] = None,
        host_slots: Optional[Sequence[int]] = None,
        copy_out_bias: bool = True,
    ) -> Dict[str, object]:
        """把 donor 的子路徑權重直接合併進同結構的 host。

        * ``in_layer``：產生該層前激活的 ``nn.Linear``（例如 ``fc1``），搬「列」與偏置。
        * ``out_layer``：讀取該層激活的 ``nn.Linear``（例如 ``fc2``），搬 ``out_rows`` 的「欄」。
        * ``host_slots``：host 上的落點（預設與 donor 同位置）；長度必須等於子路徑大小。
        * host 在落點上原本連到「其他輸出列」的權重會被歸零，避免移植過來的神經元干擾
          host 的其他能力。
        回傳搬動的參數數量與落點。
        """
        d_in = get_submodule(donor, in_layer)
        d_out = get_submodule(donor, out_layer)
        h_in = get_submodule(host, in_layer)
        h_out = get_submodule(host, out_layer)
        if d_in.weight.shape != h_in.weight.shape or d_out.weight.shape != h_out.weight.shape:
            raise ValueError("donor 與 host 結構不同，無法合併")
        src = [int(i) for i in neuron_indices]
        dst = [int(i) for i in (host_slots if host_slots is not None else src)]
        if len(src) != len(dst) or len(set(dst)) != len(dst):
            raise ValueError("host_slots 長度須與子路徑相同且不可重複")
        rows = list(out_rows) if out_rows is not None else list(range(d_out.weight.shape[0]))
        other_rows = [r for r in range(h_out.weight.shape[0]) if r not in rows]
        moved = 0
        for s, t in zip(src, dst):
            h_in.weight[t].copy_(d_in.weight[s])
            moved += d_in.weight.shape[1]
            if d_in.bias is not None:
                h_in.bias[t].copy_(d_in.bias[s])
                moved += 1
            for r in rows:
                h_out.weight[r, t] = d_out.weight[r, s]
                moved += 1
            for r in other_rows:
                h_out.weight[r, t] = 0.0
        if copy_out_bias and d_out.bias is not None:
            for r in rows:
                h_out.bias[r] = d_out.bias[r]
                moved += 1
        return {"src": src, "dst": dst, "params_moved": moved, "out_rows": rows}

    def free_slots(self, x_probe: torch.Tensor, k: int, exclude: Sequence[int] = ()) -> List[int]:
        """在本模型（通常是 host）上找 k 個最不活躍的神經元當合併落點。"""
        scores = self.collect(x_probe)["mean_abs"].clone()
        for e in exclude:
            scores[int(e)] = float("inf")
        return sorted(int(i) for i in torch.argsort(scores)[:k])
