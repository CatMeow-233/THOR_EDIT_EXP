"""``ConfidenceGuidedSWE``：置信度定位 ＋ 成對正負微擾定方向的自權重編輯（Self-Weight-Edit）。

對應藍圖第六章第 3 點。核心數學要點：自評置信度是**只有幅值的純量**，它不知道權重該往
哪個方向動。因此本模組把職責拆開：

* **定位（置信度負責）**：從 ``NeuronConfidenceTracker`` 取得每個神經元的激活加權置信度，
  選出最低的 top-k 個神經元。每個被選神經元 j 對應一個秩 1 的低秩通道：
  它的輸入列 ``W_in[j, :]``、偏置 ``b_in[j]`` 與輸出欄 ``W_out[:, j]``。
* **步長（置信度負責）**：``η_j = base_step × (1 − conf_j)``，越沒把握的通道步子越大。
* **方向（不是置信度！）**：對每個通道抽一個隨機方向 ``δ_j``（以該通道權重範數縮放），
  在編輯器**自己的探針資料**上評 ``score(θ + εδ_j)`` 與 ``score(θ − εδ_j)``，
  ``s_j = sign(plus − minus)``；兩者完全相等時 ``s_j = 0``（該位置不更新）。
* **套用**：``θ_j ← θ_j + s_j · η_j · δ_j``，並把被改的原始切片完整保存在 ``EditRecord``，
  ``revert(record)`` 可把權重逐位還原。

為了做對照實驗，``direction_mode`` 與 ``location_mode`` 可以換成：

* ``direction_mode="random"``：方向隨機 ±1（不看探針）。
* ``direction_mode="confidence"``：方向只由置信度決定——``conf_j`` 低於全體神經元平均則 +1，
  否則 −1。因為定位本來就選最低置信度的神經元，這條規則實際上幾乎等於「固定 +1」，
  正好示範「置信度沒有方向資訊」。
* ``location_mode="random"``：隨機挑 k 個神經元（方向仍用成對微擾）。

編輯器只拿得到探針評分函式（probe 切分），拿不到驗證器與它的留出資料。
本模組為自行實作的最小版本，沒有橋接既有元件。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import nn

DIRECTION_MODES = ("paired_probe", "random", "confidence")
LOCATION_MODES = ("confidence", "random")


@dataclass
class EditRecord:
    """一次自權重編輯的完整紀錄（足以逐位還原）。"""

    selected: List[Dict]                 # [{layer, index, confidence}]
    direction: List[int]                 # 每個位置 +1 / -1（平手為 0）
    step_sizes: List[float]              # 每個位置的 η_j
    probe_plus: List[Optional[float]]    # 每個位置的 score(θ+εδ)
    probe_minus: List[Optional[float]]   # 每個位置的 score(θ−εδ)
    edited_params: List[str]             # 人類可讀的被改位置
    edited_scalars: int                  # 被改的純量個數
    edit_norm: float                     # ||Δθ||₂
    direction_mode: str
    location_mode: str
    # (參數物件, 索引描述, 原始值) —— revert 用；不序列化
    _originals: List[Tuple[nn.Parameter, Tuple, torch.Tensor]] = field(default_factory=list, repr=False)
    reverted: bool = False

    @property
    def step_size(self) -> float:
        return float(sum(self.step_sizes) / len(self.step_sizes)) if self.step_sizes else 0.0

    def probe_summary(self) -> Dict[str, Optional[float]]:
        """純量探針摘要（各位置平均）；沒有用到探針時給 None。"""
        plus = [v for v in self.probe_plus if v is not None]
        minus = [v for v in self.probe_minus if v is not None]
        return {
            "plus_score": float(sum(plus) / len(plus)) if plus else None,
            "minus_score": float(sum(minus) / len(minus)) if minus else None,
        }

    def to_json(self) -> Dict:
        return {
            "selected": self.selected,
            "direction": self.direction,
            "step_sizes": self.step_sizes,
            "probe_plus": self.probe_plus,
            "probe_minus": self.probe_minus,
            "edited_params": self.edited_params,
            "edited_scalars": self.edited_scalars,
            "edit_norm": self.edit_norm,
            "direction_mode": self.direction_mode,
            "location_mode": self.location_mode,
        }


class ConfidenceGuidedSWE:
    """置信度定位 top-k 脆弱神經元並門控步長；成對正負微擾決定更新正負號。

    參數：
        model：要編輯的模型。
        layers：層名 → (產生該層神經元的 Linear, 讀取該層神經元的 Linear)。
        k：每輪編輯幾個神經元。
        base_step：最大相對步長（乘上 1 − conf_j）。
        probe_eps：成對微擾的相對幅度 ε。
        direction_mode / location_mode：見模組說明（對照實驗用）。
        seed：編輯器自己的亂數種子（區域 Generator，不碰全域亂數）。
    """

    def __init__(self, model: nn.Module, layers: Dict[str, Tuple[nn.Linear, nn.Linear]], k: int = 4,
                 base_step: float = 0.5, probe_eps: float = 0.05,
                 direction_mode: str = "paired_probe", location_mode: str = "confidence", seed: int = 0):
        if direction_mode not in DIRECTION_MODES:
            raise ValueError(f"direction_mode 必須是 {DIRECTION_MODES}")
        if location_mode not in LOCATION_MODES:
            raise ValueError(f"location_mode 必須是 {LOCATION_MODES}")
        self.model = model
        self.layers = dict(layers)
        self.k = int(k)
        self.base_step = float(base_step)
        self.probe_eps = float(probe_eps)
        self.direction_mode = direction_mode
        self.location_mode = location_mode
        # 三條獨立亂數流：δ 的抽樣、隨機方向、隨機定位。各對照組只差被消融的那一條。
        self._delta_gen = torch.Generator().manual_seed(1_000 + seed)
        self._sign_gen = torch.Generator().manual_seed(2_000 + seed)
        self._loc_gen = torch.Generator().manual_seed(3_000 + seed)
        self.history: List[EditRecord] = []

    # ------------------------------------------------------------------ 定位
    def locate(self, neuron_conf: Dict[str, torch.Tensor]) -> List[Dict]:
        """依置信度（或隨機）選出 k 個要編輯的神經元。"""
        flat: List[Tuple[float, str, int]] = []
        for name in self.layers:
            if name not in neuron_conf:
                raise KeyError(f"追蹤器沒有層 {name} 的統計")
            for j, c in enumerate(neuron_conf[name].tolist()):
                flat.append((float(c), name, j))
        k = min(self.k, len(flat))
        if self.location_mode == "confidence":
            # 關鍵步驟：置信度越低越脆弱，排前面（平手時依層名、索引穩定排序）
            chosen = sorted(flat, key=lambda t: (t[0], t[1], t[2]))[:k]
        else:
            perm = torch.randperm(len(flat), generator=self._loc_gen)[:k].tolist()
            chosen = [flat[i] for i in perm]
        return [{"layer": n, "index": j, "confidence": c} for c, n, j in chosen]

    # ------------------------------------------------------------------ 通道參數
    def _channel(self, layer: str, j: int) -> List[Tuple[nn.Parameter, Tuple, str]]:
        """神經元 j 的秩 1 低秩通道：輸入列、偏置、輸出欄。"""
        lin_in, lin_out = self.layers[layer]
        return [
            (lin_in.weight, (j, slice(None)), f"{layer}:in.weight[{j},:]"),
            (lin_in.bias, (j,), f"{layer}:in.bias[{j}]"),
            (lin_out.weight, (slice(None), j), f"{layer}:out.weight[:,{j}]"),
        ]

    def _draw_delta(self, chan) -> List[torch.Tensor]:
        """抽一個隨機方向，單位化後乘上通道權重範數（相對尺度）。"""
        raw = [torch.randn(p[idx].shape, generator=self._delta_gen, dtype=p.dtype) for p, idx, _ in chan]
        norm = torch.sqrt(sum((r * r).sum() for r in raw)).clamp_min(1e-12)
        wnorm = torch.sqrt(sum((p[idx].detach() ** 2).sum() for p, idx, _ in chan)).clamp_min(1e-3)
        return [r / norm * wnorm for r in raw]

    @staticmethod
    def _add(chan, delta, scale: float) -> None:
        with torch.no_grad():
            for (p, idx, _), d in zip(chan, delta):
                p[idx] += scale * d

    @staticmethod
    def _restore(chan, saved) -> None:
        with torch.no_grad():
            for (p, idx, _), s in zip(chan, saved):
                p[idx] = s

    # ------------------------------------------------------------------ 編輯
    def propose_and_apply(self, selected: List[Dict], probe_fn: Callable[[nn.Module], float],
                          mean_confidence: Optional[float] = None,
                          step_multiplier: float = 1.0, flip_direction: bool = False) -> EditRecord:
        """對選定位置決定方向並套用編輯，回傳可還原的 ``EditRecord``。

        ``flip_direction`` 與 ``step_multiplier`` 只給紅隊／示範用（刻意製造壞編輯）。
        """
        if mean_confidence is None:
            mean_confidence = float(sum(s["confidence"] for s in selected) / max(len(selected), 1))
        directions, steps, plus_l, minus_l = [], [], [], []
        plans = []
        for sel in selected:
            chan = self._channel(sel["layer"], sel["index"])
            delta = self._draw_delta(chan)  # 每個模式都抽，確保各對照組的 δ 序列相同
            plus = minus = None
            if self.direction_mode == "paired_probe":
                # 關鍵步驟：成對正負微擾，方向由探針回饋訊號決定，與置信度無關
                # 每次微擾後都用原始副本寫回（而不是加減回去），避免浮點殘差
                saved = [p[idx].detach().clone() for p, idx, _ in chan]
                self._add(chan, delta, +self.probe_eps)
                plus = float(probe_fn(self.model))
                self._restore(chan, saved)
                self._add(chan, delta, -self.probe_eps)
                minus = float(probe_fn(self.model))
                self._restore(chan, saved)
                s = 1 if plus > minus else (-1 if minus > plus else 0)
            elif self.direction_mode == "random":
                s = 1 if torch.rand((), generator=self._sign_gen).item() < 0.5 else -1
            else:  # "confidence"：只看置信度，低於平均 → +1，否則 −1
                s = 1 if sel["confidence"] < mean_confidence else -1
            if flip_direction:
                s = -s
            # 步長門控：置信度越低步子越大
            eta = self.base_step * step_multiplier * max(0.0, 1.0 - float(sel["confidence"]))
            directions.append(int(s))
            steps.append(float(eta))
            plus_l.append(plus)
            minus_l.append(minus)
            plans.append((chan, delta, s, eta))

        # 先保存所有原始切片（同一參數可能被多個通道共用，故先存再改）
        originals, names, n_scalars = [], [], 0
        seen = set()
        for chan, _, _, _ in plans:
            for p, idx, name in chan:
                key = (id(p), repr(idx))
                if key in seen:
                    continue
                seen.add(key)
                originals.append((p, idx, p[idx].detach().clone()))
                names.append(name)
                n_scalars += p[idx].numel()
        sq = 0.0
        for chan, delta, s, eta in plans:
            if s == 0 or eta == 0.0:
                continue
            self._add(chan, delta, s * eta)
            sq += float(sum(((s * eta * d) ** 2).sum() for d in delta))
        rec = EditRecord(
            selected=[dict(s) for s in selected], direction=directions, step_sizes=steps,
            probe_plus=plus_l, probe_minus=minus_l, edited_params=names, edited_scalars=int(n_scalars),
            edit_norm=float(sq ** 0.5), direction_mode=self.direction_mode,
            location_mode=self.location_mode, _originals=originals,
        )
        self.history.append(rec)
        return rec

    def revert(self, record: EditRecord) -> None:
        """把該次編輯改過的切片寫回原始值（逐位還原）。按反序寫回以處理重疊切片。"""
        with torch.no_grad():
            for p, idx, orig in reversed(record._originals):
                p[idx] = orig
        record.reverted = True

    def step(self, neuron_conf: Dict[str, torch.Tensor], probe_fn: Callable[[nn.Module], float],
             mean_confidence: Optional[float] = None) -> EditRecord:
        """定位 + 編輯 一步完成。"""
        selected = self.locate(neuron_conf)
        if mean_confidence is None:
            allc = torch.cat([neuron_conf[n] for n in self.layers])
            mean_confidence = float(allc.mean())
        return self.propose_and_apply(selected, probe_fn, mean_confidence=mean_confidence)
