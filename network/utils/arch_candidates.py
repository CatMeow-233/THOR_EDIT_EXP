"""跨架構候選算子的統一包裝、量測與負樣本標籤（藍圖第三章「跨架構演化搜索」）。

做什麼：
    把四種序列算子包成同一個介面 ``CandidateOperator``：
        * ``init_state(batch)`` → 狀態（張量字典）
        * ``step(x_t, state)`` → (y_t, 新狀態)：串流推論一步
        * ``forward(x)``：整段序列 [B, T, D] → [B, T, D]
    四種候選（全部自己實作，非橋接）：
        * ``AttentionCandidate``：單頭因果自注意力；串流狀態是 KV 快取，會隨序列長度線性增長。
        * ``MinimalSelectiveSSM``：**類 Mamba 的最小遞迴實作**（對角、輸入相關步長的選擇式狀態空間），
          沒有硬體感知的平行掃描、沒有卷積前置、沒有門控分支；狀態大小固定 [B, D, N]。
        * ``MinimalLiquidCell``：**類 LNN（液態時間常數）的最小實作**，以固定步長的 Euler 法
          展開 dh/dt = −h/τ + f(x, h)·(A − h)；狀態大小固定 [B, H]。
        * ``CausalConvCandidate``：深度可分離因果卷積；串流狀態是最近 k−1 個輸入，大小固定。

    ``profile_candidate`` 以真實張量量測：參數量、串流跑完 T 步後狀態張量的實際位元組、
    每步耗時，以及隨序列長度的變化（時間用可注入的計時器，測試用假計時器）。
    ``label_negatives`` 依可設定的門檻把「狀態過大、時間過長、時間超線性增長」記成負樣本標籤，
    供之後的架構演化搜索當負樣本用。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _state_nbytes(state: dict[str, Tensor]) -> int:
    """狀態的實際位元組（依底層儲存體去重）。"""
    seen = {}
    for t in state.values():
        s = t.untyped_storage()
        seen[s.data_ptr()] = s.nbytes()
    return int(sum(seen.values()))


class CandidateOperator(nn.Module):
    """候選算子的統一介面。子類別實作 ``init_state`` 與 ``step``；``forward`` 預設逐步展開。"""

    name: str = "candidate"
    minimal: bool = False
    note: str = ""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def init_state(self, batch: int) -> dict[str, Tensor]:
        raise NotImplementedError

    def step(self, x_t: Tensor, state: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        state = self.init_state(x.shape[0])
        outs = []
        for t in range(x.shape[1]):
            y, state = self.step(x[:, t], state)
            outs.append(y)
        return torch.stack(outs, dim=1)

    def num_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class AttentionCandidate(CandidateOperator):
    """單頭因果自注意力（類 Transformer）。KV 快取隨長度增長。"""

    name = "attention"
    minimal = False
    note = "單頭因果自注意力；串流狀態為 KV 快取，O(T) 狀態、每步 O(T) 計算。"

    def __init__(self, d_model: int) -> None:
        super().__init__(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def init_state(self, batch: int) -> dict[str, Tensor]:
        empty = torch.zeros(batch, 0, self.d_model)
        return {"k": empty, "v": empty.clone()}

    def step(self, x_t, state):
        q, k, v = self.qkv(x_t).chunk(3, dim=-1)
        keys = torch.cat([state["k"], k.unsqueeze(1)], dim=1)
        values = torch.cat([state["v"], v.unsqueeze(1)], dim=1)
        att = torch.softmax((keys @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.d_model), dim=-1)
        y = self.out((att.unsqueeze(-1) * values).sum(1))
        return y, {"k": keys, "v": values}

    def forward(self, x: Tensor) -> Tensor:
        # 平行版本（遮罩）；測試會驗證和逐步串流的結果一致
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        t = x.shape[1]
        scores = q @ k.transpose(1, 2) / math.sqrt(self.d_model)
        scores = scores.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))
        return self.out(torch.softmax(scores, dim=-1) @ v)


class MinimalSelectiveSSM(CandidateOperator):
    """類 Mamba 的**最小**選擇式狀態空間遞迴（對角 A、輸入相關的步長、B、C）。"""

    name = "ssm_minimal"
    minimal = True
    note = "類 Mamba 最小版：對角選擇式 SSM 的逐步遞迴，無平行掃描、無卷積前置、無門控分支；狀態固定 D×N。"

    def __init__(self, d_model: int, d_state: int = 8) -> None:
        super().__init__(d_model)
        self.d_state = d_state
        self.a_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1))
        self.dt_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_state, bias=False)
        self.c_proj = nn.Linear(d_model, d_state, bias=False)
        self.skip = nn.Parameter(torch.ones(d_model))
        self.out = nn.Linear(d_model, d_model)

    def init_state(self, batch: int) -> dict[str, Tensor]:
        return {"h": torch.zeros(batch, self.d_model, self.d_state)}

    def step(self, x_t, state):
        dt = F.softplus(self.dt_proj(x_t))  # [B, D] 輸入相關步長（選擇性）
        a_bar = torch.exp(-torch.exp(self.a_log) * dt.unsqueeze(-1))  # [B, D, N] 離散化
        b = self.b_proj(x_t).unsqueeze(1)  # [B, 1, N]
        c = self.c_proj(x_t).unsqueeze(1)
        h = a_bar * state["h"] + dt.unsqueeze(-1) * b * x_t.unsqueeze(-1)
        y = (h * c).sum(-1) + self.skip * x_t
        return self.out(y), {"h": h}


class MinimalLiquidCell(CandidateOperator):
    """類 LNN（液態時間常數）的**最小**實作：固定步長 Euler 展開。"""

    name = "liquid_minimal"
    minimal = True
    note = "類 LTC 液態網路最小版：dh/dt = −h/τ + f(x,h)(A−h)，固定步長 Euler 展開 2 次；狀態固定 H。"

    def __init__(self, d_model: int, hidden: int | None = None, unfolds: int = 2, dt: float = 0.5) -> None:
        super().__init__(d_model)
        self.hidden = hidden or d_model
        self.unfolds = unfolds
        self.dt = dt
        self.in_proj = nn.Linear(d_model, self.hidden)
        self.rec = nn.Linear(self.hidden, self.hidden, bias=False)
        self.log_tau = nn.Parameter(torch.zeros(self.hidden))
        self.a = nn.Parameter(torch.ones(self.hidden))
        self.out = nn.Linear(self.hidden, d_model)

    def init_state(self, batch: int) -> dict[str, Tensor]:
        return {"h": torch.zeros(batch, self.hidden)}

    def step(self, x_t, state):
        h = state["h"]
        inp = self.in_proj(x_t)
        tau = torch.exp(self.log_tau) + 0.1
        for _ in range(self.unfolds):
            f = torch.sigmoid(inp + self.rec(h))  # 非負的「傳導率」
            h = h + self.dt * (-h / tau + f * (self.a - h))
        return self.out(h), {"h": h}


class CausalConvCandidate(CandidateOperator):
    """深度可分離因果卷積；串流狀態是最近 k−1 個輸入。"""

    name = "conv"
    minimal = False
    note = "深度可分離因果卷積 + 逐點線性；感受野固定 k，狀態固定 D×(k−1)。"

    def __init__(self, d_model: int, kernel: int = 4) -> None:
        super().__init__(d_model)
        self.kernel = kernel
        self.weight = nn.Parameter(torch.randn(d_model, kernel) / math.sqrt(kernel))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.out = nn.Linear(d_model, d_model)

    def init_state(self, batch: int) -> dict[str, Tensor]:
        return {"buf": torch.zeros(batch, self.d_model, self.kernel - 1)}

    def step(self, x_t, state):
        window = torch.cat([state["buf"], x_t.unsqueeze(-1)], dim=-1)  # [B, D, k]
        y = (window * self.weight).sum(-1) + self.bias
        return self.out(F.gelu(y)), {"buf": window[:, :, 1:].clone()}  # clone：只保留 k−1 步，不留整個視窗的儲存體

    def forward(self, x: Tensor) -> Tensor:
        xt = F.pad(x.transpose(1, 2), (self.kernel - 1, 0))
        y = F.conv1d(xt, self.weight.unsqueeze(1), self.bias, groups=self.d_model).transpose(1, 2)
        return self.out(F.gelu(y))


def default_candidates(d_model: int = 16) -> list[CandidateOperator]:
    """四種候選的預設實例。"""
    return [AttentionCandidate(d_model), MinimalSelectiveSSM(d_model), MinimalLiquidCell(d_model),
            CausalConvCandidate(d_model)]


@torch.no_grad()
def profile_candidate(op: CandidateOperator, *, seq_lens: tuple[int, ...] = (16, 32, 64), batch: int = 1,
                      timer: Callable[[], float] = time.perf_counter, seed: int = 0) -> dict:
    """串流跑完各長度，量測狀態位元組（真實張量）與耗時（可注入計時器）。"""
    gen = torch.Generator().manual_seed(seed)
    scaling = []
    for t in seq_lens:
        x = torch.randn(batch, t, op.d_model, generator=gen)
        state = op.init_state(batch)
        start = timer()
        for i in range(t):
            _, state = op.step(x[:, i], state)
        elapsed_ms = (timer() - start) * 1000.0
        scaling.append({"seq_len": t, "time_ms": elapsed_ms, "state_bytes": _state_nbytes(state)})
    last = scaling[-1]
    return {
        "name": op.name,
        "minimal": op.minimal,
        "params": op.num_params(),
        "state_bytes": last["state_bytes"],
        "step_time_ms": last["time_ms"] / last["seq_len"],
        "scaling": scaling,
        "note": op.note,
    }


def _loglog_slope(xs: list[float], ys: list[float]) -> float | None:
    """log-log 最小平方斜率（增長指數）；有非正值時回傳 None。"""
    if len(xs) < 2 or min(xs) <= 0 or min(ys) <= 0:
        return None
    lx = [math.log(v) for v in xs]
    ly = [math.log(v) for v in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    den = sum((a - mx) ** 2 for a in lx)
    return None if den == 0 else sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / den


@dataclass
class NegativeLabelRule:
    """負樣本標籤門檻（全部可設定；None 表示不檢查該項）。"""

    max_state_bytes: int | None = 4096
    max_state_growth_exponent: float | None = 0.5
    max_step_time_ms: float | None = None
    max_time_growth_exponent: float | None = None


def label_negatives(profile: dict, rule: NegativeLabelRule) -> list[str]:
    """依門檻產生負樣本標籤：
    ``state_too_large``、``state_grows_with_length``、``time_too_long``、``time_superlinear``。"""
    labels = []
    scaling = profile["scaling"]
    if rule.max_state_bytes is not None and profile["state_bytes"] > rule.max_state_bytes:
        labels.append("state_too_large")
    if rule.max_state_growth_exponent is not None:
        slope = _loglog_slope([r["seq_len"] for r in scaling], [r["state_bytes"] for r in scaling])
        if slope is not None and slope > rule.max_state_growth_exponent:
            labels.append("state_grows_with_length")
    if rule.max_step_time_ms is not None and profile["step_time_ms"] > rule.max_step_time_ms:
        labels.append("time_too_long")
    if rule.max_time_growth_exponent is not None:
        slope = _loglog_slope([r["seq_len"] for r in scaling], [r["time_ms"] for r in scaling])
        if slope is not None and slope > rule.max_time_growth_exponent:
            labels.append("time_superlinear")
    return labels
