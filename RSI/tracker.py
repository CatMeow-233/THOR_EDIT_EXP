"""``NeuronConfidenceTracker``：神經元激活統計 ＋ 模型自評置信度的即時追蹤器。

對應藍圖第六章第 2、3 點「實時神經元追蹤」與「RL 階段令模型輸出置信度並記錄神經元狀態」。

做法（自行實作的最小版本，沒有橋接既有元件）：

1. 在指定模組（例如 ReLU）上註冊 PyTorch 前向鉤子，鉤子把輸出激活攤平成
   ``[batch, neurons]``。
2. 鉤子**只在 ``observe()`` 的記錄窗口內**累積統計；窗口外（例如驗證器在留出資料上評分時）
   鉤子什麼都不做，確保留出資料不會流進定位用的統計量。
3. ``observe(x)`` 會呼叫模型的 ``report(x)`` 取得自評置信度 ``c_i``，並與該批激活配對，
   累積每個神經元的：
   * 激活均值、平方均值（→ 變異數）、活躍率（激活 > 0 的比例）；
   * 「激活加權置信度」 ``conf_j = Σ_i |a_ij| c_i / Σ_i |a_ij|``：這個神經元主要在
     模型有把握還是沒把握的樣本上發揮作用。數值低 → 視為脆弱、高不確定的通道。
4. ``remove()`` 移除所有鉤子；測試會檢查模組的 ``_forward_hooks`` 回到空的。

注意：置信度是**純量、只有幅值**，追蹤器只提供定位與步長所需的資訊，不提供更新方向。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch
from torch import nn


class NeuronConfidenceTracker:
    """用前向鉤子追蹤各層神經元激活統計，並記錄模型自評置信度。

    參數：
        model：要追蹤的模型；預設用 ``model.report(x) -> (logits, confidence)`` 取得自評置信度。
        modules：層名 → 要掛鉤子的模組。
        confidence_fn：可選，自訂取得置信度的函式 ``fn(model, x) -> Tensor[batch]``。
    """

    def __init__(self, model: nn.Module, modules: Dict[str, nn.Module],
                 confidence_fn: Optional[Callable[[nn.Module, torch.Tensor], torch.Tensor]] = None):
        if not modules:
            raise ValueError("至少要指定一個要追蹤的模組")
        self.model = model
        self.modules = dict(modules)
        self.confidence_fn = confidence_fn
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._recording = False  # 只有在 observe() 窗口內才累積
        self._pending: Dict[str, torch.Tensor] = {}
        self.reset()

    # ------------------------------------------------------------------ 鉤子管理
    def attach(self) -> "NeuronConfidenceTracker":
        """註冊前向鉤子（重複呼叫不會重複註冊）。"""
        if self._handles:
            return self
        for name, mod in self.modules.items():
            self._handles.append(mod.register_forward_hook(self._make_hook(name)))
        return self

    def remove(self) -> None:
        """移除所有鉤子，模組回到未被追蹤的狀態。"""
        for h in self._handles:
            h.remove()
        self._handles = []
        self._pending = {}
        self._recording = False

    @property
    def attached(self) -> bool:
        return bool(self._handles)

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.remove()
        return False

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            # 記錄窗口外直接略過：驗證器評分、其他程式呼叫模型時都不會污染統計
            if not self._recording:
                return None
            act = output.detach()
            self._pending[name] = act.reshape(act.shape[0], -1).to(torch.float64)
            return None  # 不改動前向輸出
        return hook

    # ------------------------------------------------------------------ 統計
    def reset(self) -> None:
        """清空累積統計（不影響鉤子）。"""
        self.n_samples = 0
        self.conf_sum = 0.0
        self.conf_sq_sum = 0.0
        self._stats: Dict[str, Dict[str, torch.Tensor]] = {}

    def _confidence(self, x: torch.Tensor) -> torch.Tensor:
        if self.confidence_fn is not None:
            return self.confidence_fn(self.model, x)
        return self.model.report(x)[1]

    def observe(self, x: torch.Tensor) -> torch.Tensor:
        """在記錄窗口內跑一次前向：累積激活統計，並回傳這批樣本的自評置信度。"""
        if not self._handles:
            raise RuntimeError("追蹤器尚未 attach()，沒有鉤子可記錄")
        self._pending = {}
        self._recording = True
        try:
            with torch.no_grad():
                conf = self._confidence(x).detach().to(torch.float64).reshape(-1)
        finally:
            self._recording = False
        missing = [n for n in self.modules if n not in self._pending]
        if missing:
            raise RuntimeError(f"這些模組在前向中沒有被呼叫：{missing}")
        # 關鍵步驟：把每個神經元的激活和該樣本的自評置信度配對累積
        for name, act in self._pending.items():
            st = self._stats.get(name)
            if st is None:
                width = act.shape[1]
                st = {k: torch.zeros(width, dtype=torch.float64)
                      for k in ("act_sum", "act_sq_sum", "active_count", "abs_sum", "abs_conf_sum")}
                self._stats[name] = st
            absact = act.abs()
            st["act_sum"] += act.sum(0)
            st["act_sq_sum"] += (act * act).sum(0)
            st["active_count"] += (act > 0).to(torch.float64).sum(0)
            st["abs_sum"] += absact.sum(0)
            st["abs_conf_sum"] += (absact * conf[:, None]).sum(0)
        self.n_samples += int(conf.shape[0])
        self.conf_sum += float(conf.sum())
        self.conf_sq_sum += float((conf * conf).sum())
        self._pending = {}
        return conf.to(torch.float32)

    @property
    def mean_confidence(self) -> Optional[float]:
        return self.conf_sum / self.n_samples if self.n_samples else None

    def neuron_confidence(self) -> Dict[str, torch.Tensor]:
        """每個神經元的激活加權置信度；從未激活的神經元給整體平均置信度（中性值）。"""
        if not self.n_samples:
            raise RuntimeError("尚未觀察任何樣本")
        mean_c = self.mean_confidence
        out = {}
        for name, st in self._stats.items():
            denom = st["abs_sum"]
            conf = torch.where(denom > 0, st["abs_conf_sum"] / denom.clamp_min(1e-12),
                               torch.full_like(denom, mean_c))
            out[name] = conf.to(torch.float32)
        return out

    def layer_stats(self) -> Dict[str, Dict[str, List[float]]]:
        """可序列化的每層統計（均值、變異數、活躍率、激活加權置信度）。"""
        nconf = self.neuron_confidence()
        out = {}
        for name, st in self._stats.items():
            n = float(self.n_samples)
            mean = st["act_sum"] / n
            var = (st["act_sq_sum"] / n - mean * mean).clamp_min(0.0)
            out[name] = {
                "mean": [float(v) for v in mean],
                "var": [float(v) for v in var],
                "active_rate": [float(v) for v in st["active_count"] / n],
                "confidence": [float(v) for v in nconf[name]],
            }
        return out

    # ------------------------------------------------------------------ 快照（供驗證器回滾）
    def state_dict(self) -> Dict[str, torch.Tensor]:
        """追蹤器的狀態（全部轉成張量，方便驗證器做逐位比對與回滾）。"""
        sd = {
            "n_samples": torch.tensor(self.n_samples, dtype=torch.int64),
            "conf_sum": torch.tensor(self.conf_sum, dtype=torch.float64),
            "conf_sq_sum": torch.tensor(self.conf_sq_sum, dtype=torch.float64),
        }
        for name, st in self._stats.items():
            for k, v in st.items():
                sd[f"{name}.{k}"] = v.clone()
        return sd

    def load_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        self.n_samples = int(sd["n_samples"])
        self.conf_sum = float(sd["conf_sum"])
        self.conf_sq_sum = float(sd["conf_sq_sum"])
        self._stats = {}
        for key, v in sd.items():
            if key in ("n_samples", "conf_sum", "conf_sq_sum"):
                continue
            name, k = key.rsplit(".", 1)
            self._stats.setdefault(name, {})[k] = v.clone()
