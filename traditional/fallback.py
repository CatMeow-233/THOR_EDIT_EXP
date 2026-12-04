"""訓練異常回退：``TraditionalFallbackCorrector``（藍圖第二章方案 ①「異常回退機制」）。

做什麼：
    1. ``AnomalyRule.detect(loss 歷史)``：依可設定的規則判斷是否異常，三種觸發：
       * ``nonfinite``：最新 loss 是 NaN 或 Inf；
       * ``spike``：最新 loss 超過前 ``spike_window`` 步中位數的 ``spike_factor`` 倍；
       * ``plateau``：最近 ``plateau_patience`` 步的最佳 loss 沒有比之前的最佳改善至少
         ``plateau_min_rel_improvement``（相對比例）。
    2. ``TraditionalFallbackCorrector.correct``：觸發後執行 ``n`` 次標準梯度修正
       （普通 SGD，可選梯度範數裁剪），記錄每次修正前後的 loss；
       全部做完後，若最終 loss 沒有比觸發時的參考 loss 改善至少 ``min_rel_improvement``，
       決定為 ``early_stop``（並預設把權重還原到修正前），否則為 ``recovered``。

關於 NaN：
    權重本身變成 NaN 時，梯度也是 NaN，標準梯度步驟不可能修好。此時若呼叫端提供
    ``last_good_state``（最後一份有限值的 state_dict），會先還原再修正；沒有提供就只能
    如實回報 ``early_stop``。非有限的 loss 在輸出中記為 ``None``，並在 ``nonfinite``
    欄位寫出原始字串（``"nan"``/``"inf"``），確保可以用 ``allow_nan=False`` 寫成 JSON。

橋接：無，這是自己實作的傳統方法（標準 SGD）。
"""

from __future__ import annotations

import copy
import math
import statistics
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


@dataclass
class AnomalyRule:
    """loss 異常的偵測規則（全部可設定）。"""

    check_nonfinite: bool = True
    spike_factor: float = 3.0
    spike_window: int = 5
    plateau_patience: int = 20
    plateau_min_rel_improvement: float = 1e-3

    def detect(self, history: list[float]) -> str | None:
        """回傳 ``"nonfinite"``、``"spike"``、``"plateau"`` 或 ``None``（正常）。"""
        if not history:
            return None
        last = float(history[-1])
        if not math.isfinite(last):
            return "nonfinite" if self.check_nonfinite else None
        # 突然暴增：和前幾步的中位數比（中位數對單一雜訊不敏感）
        previous = [float(v) for v in history[-1 - self.spike_window:-1] if math.isfinite(v)]
        if self.spike_factor > 0 and len(previous) >= max(1, self.spike_window // 2):
            reference = statistics.median(previous)
            if reference > 0 and last > self.spike_factor * reference:
                return "spike"
        # 長時間不降：最近 patience 步的最佳值，和之前的最佳值比
        if self.plateau_patience > 0 and len(history) > self.plateau_patience:
            earlier = [float(v) for v in history[:-self.plateau_patience] if math.isfinite(v)]
            recent = [float(v) for v in history[-self.plateau_patience:] if math.isfinite(v)]
            if earlier and recent:
                best_before = min(earlier)
                if min(recent) > best_before - self.plateau_min_rel_improvement * abs(best_before):
                    return "plateau"
        return None


class TraditionalFallbackCorrector:
    """異常時執行 ``n`` 次標準梯度修正，沒有明顯改善就回報早停。

    參數：
        rule: 異常偵測規則。
        n_corrections: 修正次數 ``n``。
        lr: SGD 學習率。
        min_rel_improvement: 「明顯改善」的門檻（相對於觸發時的參考 loss）。
        max_grad_norm: 若給定，每次修正前做 ``clip_grad_norm_``（標準做法，非 AutoClip）。
        restore_on_early_stop: 早停時是否把權重還原到修正前（避免失敗的修正造成更多傷害）。
    """

    def __init__(self, rule: AnomalyRule | None = None, *, n_corrections: int = 5, lr: float = 0.05,
                 min_rel_improvement: float = 0.05, max_grad_norm: float | None = 1.0,
                 restore_on_early_stop: bool = True) -> None:
        if n_corrections < 1:
            raise ValueError("n_corrections 至少為 1")
        if not (lr > 0 and math.isfinite(lr)):
            raise ValueError("lr 必須是有限正數")
        self.rule = rule or AnomalyRule()
        self.n_corrections = int(n_corrections)
        self.lr = float(lr)
        self.min_rel_improvement = float(min_rel_improvement)
        self.max_grad_norm = max_grad_norm
        self.restore_on_early_stop = bool(restore_on_early_stop)

    def detect(self, history: list[float]) -> str | None:
        return self.rule.detect(history)

    def correct(self, model: nn.Module, loss_fn: Callable[[], Tensor], *, trigger: str,
                last_good_state: dict | None = None) -> dict:
        """執行修正。``loss_fn()`` 必須回傳帶計算圖的純量 loss（同一份修正用資料）。"""
        restored = False
        with torch.no_grad():
            # 參考 loss = 觸發當下的 loss（還原快照之前），改善與否都和它比
            reference = float(loss_fn())
        if trigger == "nonfinite" and last_good_state is not None:
            # NaN 權重無法靠梯度修好：先還原最後一份有限值快照
            model.load_state_dict(last_good_state)
            restored = True
        # 早停時還原到這裡：若有還原快照，就是快照（不會退回 NaN 權重）
        before_state = copy.deepcopy(model.state_dict())
        params = [p for p in model.parameters() if p.requires_grad]
        rows = []
        for i in range(1, self.n_corrections + 1):
            model.zero_grad(set_to_none=True)
            loss = loss_fn()
            loss_before = float(loss.detach())
            row = {"i": i, "loss_before": _finite_or_none(loss_before), "loss_after": None}
            if not math.isfinite(loss_before):
                # loss 非有限：梯度也非有限，標準梯度步驟無從修正，誠實停下
                row["nonfinite"] = repr(loss_before)
                row["skipped"] = "loss 非有限，無法計算有意義的梯度"
                rows.append(row)
                break
            loss.backward()
            with torch.no_grad():
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                for p in params:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-self.lr)  # 標準 SGD 更新
                loss_after = float(loss_fn())
            row["loss_after"] = _finite_or_none(loss_after)
            if not math.isfinite(loss_after):
                row["nonfinite"] = repr(loss_after)
            rows.append(row)
        model.zero_grad(set_to_none=True)

        final = rows[-1]["loss_after"] if rows else None
        if final is None:
            improved = False
        elif not math.isfinite(reference):
            improved = True  # 從非有限回到有限值，視為改善
        else:
            improved = final <= reference - self.min_rel_improvement * abs(reference)
        decision = "recovered" if improved else "early_stop"
        rolled_back = False
        if decision == "early_stop" and self.restore_on_early_stop:
            model.load_state_dict(before_state)
            rolled_back = True
        return {
            "trigger": trigger,
            "restored_last_good_state": restored,
            "reference_loss": _finite_or_none(reference),
            "reference_nonfinite": None if math.isfinite(reference) else repr(reference),
            "corrections": rows,
            "final_loss": final,
            "min_rel_improvement": self.min_rel_improvement,
            "decision": decision,
            "rolled_back_after_early_stop": rolled_back,
        }
