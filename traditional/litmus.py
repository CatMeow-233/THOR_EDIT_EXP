"""同預算照妖鏡：``LitmusBaselineEvaluator``（藍圖第七章「獨立對照區」、第二章同牆鐘對照）。

做什麼：
    把「候選方法」與「傳統基線」放在**同一種、同樣大小**的預算下比較，
    預算種類三選一：

    * ``wall_clock_sec``：牆鐘秒數（時鐘可注入，測試用假時鐘）。
    * ``state_bytes``：方法持有的狀態位元組（以真實張量 ``nbytes`` 量測，依儲存體去重）。
    * ``forward_passes``：前向次數（由評估器的計數包裝器計算）。

    預算由評估器量測，不由參賽方自報：前向要經過 ``BudgetMeter.forward``
    （評估器數次數、看時鐘，超過就拒絕再跑），狀態要透過 ``BudgetMeter.hold_state``
    交出張量（評估器自己算位元組）。
    限制：評估器只看得到經過 meter 的呼叫。參賽方若繞過 meter 直接呼叫 ``model(x)``，
    前向次數不會被計入（牆鐘預算仍由時鐘量到）；這是參賽方介面的約定，不是沙箱。

    雙方預算不相等時（種類不同或數量不同），``compare`` 直接拋出
    ``BudgetMismatchError`` 並說明差多少，絕不安靜地比下去。
    任何一方實際用量超出預算時，結果的 ``within_budget`` 為 False，``winner`` 為 None。

    評分（``score``）在預算之外執行，不計入預算；這點寫在結果的 ``note`` 裡。

橋接：無，這是自己實作的評估框架。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

from torch import Tensor

BUDGET_KINDS = ("wall_clock_sec", "state_bytes", "forward_passes")


@dataclass(frozen=True)
class Budget:
    """一份預算：種類與數量。"""

    kind: str
    amount: float

    def __post_init__(self) -> None:
        if self.kind not in BUDGET_KINDS:
            raise ValueError(f"未知的預算種類 {self.kind!r}，只接受 {BUDGET_KINDS}")
        if not (isinstance(self.amount, (int, float)) and math.isfinite(self.amount) and self.amount > 0):
            raise ValueError("預算數量必須是有限正數")

    def as_dict(self) -> dict:
        return {"kind": self.kind, "amount": self.amount}


class BudgetMismatchError(ValueError):
    """雙方預算不相等時拋出；``requested`` 記錄雙方要求，訊息說明差多少。"""

    def __init__(self, message: str, requested: dict) -> None:
        super().__init__(message)
        self.requested = requested


class BudgetExhausted(RuntimeError):
    """預算用完後參賽方仍試圖前向時拋出；評估器會把它當成正常停止。"""


class BudgetMeter:
    """評估器持有的預算計量器（每位參賽方一個）。

    * ``forward(fn, *args)``：唯一合法的前向入口；先檢查預算再執行並計數。
    * ``hold_state(*tensors)``：交出目前持有的狀態張量，評估器量測位元組並記錄峰值。
    """

    def __init__(self, budget: Budget, clock: Callable[[], float]) -> None:
        self.budget = budget
        self._clock = clock
        self._start = clock()
        self.forwards = 0
        self.peak_state_bytes: int | None = None
        self.stopped_by_budget = False

    # ---- 量測 ----
    def elapsed(self) -> float:
        return float(self._clock() - self._start)

    def used(self) -> float | None:
        kind = self.budget.kind
        if kind == "wall_clock_sec":
            return self.elapsed()
        if kind == "forward_passes":
            return float(self.forwards)
        return None if self.peak_state_bytes is None else float(self.peak_state_bytes)

    def exhausted(self) -> bool:
        """前向類與時間類預算是否已用完（狀態預算不會「用完」，只會「超出」）。"""
        kind = self.budget.kind
        if kind == "forward_passes":
            return self.forwards >= self.budget.amount
        if kind == "wall_clock_sec":
            return self.elapsed() >= self.budget.amount
        return False

    # ---- 參賽方使用的入口 ----
    def forward(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        # 關鍵：先檢查預算，用完就拒絕執行，參賽方無法偷跑額外的前向
        if self.exhausted():
            self.stopped_by_budget = True
            raise BudgetExhausted(f"{self.budget.kind} 預算 {self.budget.amount} 已用完")
        self.forwards += 1
        return fn(*args, **kwargs)

    def hold_state(self, *tensors: Tensor) -> int:
        """量測參賽方目前持有的狀態（依底層儲存體去重），回傳位元組數並記錄峰值。"""
        seen: dict[int, int] = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            seen[storage.data_ptr()] = storage.nbytes()
        total = int(sum(seen.values()))
        self.peak_state_bytes = total if self.peak_state_bytes is None else max(self.peak_state_bytes, total)
        return total


@dataclass
class LitmusContender:
    """一位參賽方。

    ``train(meter)`` 在預算內工作並回傳任意產物；``score(產物)`` 在預算外評分。
    """

    name: str
    train: Callable[[BudgetMeter], Any]
    score: Callable[[Any], float]


class LitmusBaselineEvaluator:
    """同預算照妖鏡評估器。

    參數：
        score_name: 分數名稱（例如 ``heldout_mse``），要寫明是哪份資料上算的。
        higher_is_better: 分數越高越好或越低越好。
        clock: 可注入的時鐘（預設 ``time.perf_counter``，測試用假時鐘）。
        wall_clock_slack: 牆鐘預算允許的超出比例（最後一次前向一定會稍微超過；預設 5%）。
    """

    def __init__(self, *, score_name: str, higher_is_better: bool,
                 clock: Callable[[], float] = time.perf_counter, wall_clock_slack: float = 0.05) -> None:
        if not (0.0 <= wall_clock_slack < 1.0):
            raise ValueError("wall_clock_slack 必須在 [0, 1)")
        self.score_name = score_name
        self.higher_is_better = bool(higher_is_better)
        self.clock = clock
        self.wall_clock_slack = float(wall_clock_slack)

    @staticmethod
    def check_equal_budgets(candidate_budget: Budget, baseline_budget: Budget) -> None:
        """雙方預算必須完全相等；不相等就拋 ``BudgetMismatchError`` 並說明差多少。"""
        requested = {"candidate": candidate_budget.as_dict(), "baseline": baseline_budget.as_dict()}
        if candidate_budget.kind != baseline_budget.kind:
            raise BudgetMismatchError(
                f"拒絕比較：預算種類不同（候選 {candidate_budget.kind}，基線 {baseline_budget.kind}），"
                "不同種類的預算無法換算成同一把尺。", requested)
        if candidate_budget.amount != baseline_budget.amount:
            diff = candidate_budget.amount - baseline_budget.amount
            ratio = candidate_budget.amount / baseline_budget.amount
            raise BudgetMismatchError(
                f"拒絕比較：{candidate_budget.kind} 預算不相等，候選 {candidate_budget.amount:g}、"
                f"基線 {baseline_budget.amount:g}，候選多出 {diff:+g}（{ratio:.3g} 倍）。"
                "請改成相同預算再比。", requested)

    def _within(self, budget: Budget, used: float | None) -> bool:
        if used is None:
            return False  # 狀態預算卻沒交出任何狀態：無法驗證，視為不合格
        limit = budget.amount * (1.0 + self.wall_clock_slack) if budget.kind == "wall_clock_sec" else budget.amount
        return used <= limit

    def _run_one(self, contender: LitmusContender, budget: Budget) -> dict:
        meter = BudgetMeter(budget, self.clock)
        try:
            artifact = contender.train(meter)
        except BudgetExhausted:
            # 參賽方自己沒停，評估器替它停下；它必須在 meter 上留下可評分的產物
            artifact = getattr(meter, "artifact", None)
            if artifact is None:
                raise RuntimeError(f"{contender.name} 在預算耗盡時沒有留下產物（請設定 meter.artifact）")
        used = meter.used()
        score = float(contender.score(artifact))
        return {
            "name": contender.name,
            "score": score if math.isfinite(score) else None,
            "used": used,
            "within_budget": self._within(budget, used),
            "stopped_by_budget": meter.stopped_by_budget,
            "forwards": meter.forwards,
            "peak_state_bytes": meter.peak_state_bytes,
        }

    def compare(self, candidate: LitmusContender, baseline: LitmusContender, budget: Budget, *,
                baseline_budget: Budget | None = None) -> dict:
        """在同一預算下跑雙方並回傳結構化結果；``baseline_budget`` 若給且不相等就拒絕。"""
        self.check_equal_budgets(budget, baseline_budget if baseline_budget is not None else budget)
        cand = self._run_one(candidate, budget)
        base = self._run_one(baseline, budget)
        within = cand["within_budget"] and base["within_budget"]
        winner = None
        if within and cand["score"] is not None and base["score"] is not None:
            if cand["score"] == base["score"]:
                winner = "tie"
            else:
                cand_better = (cand["score"] > base["score"]) == self.higher_is_better
                winner = cand["name"] if cand_better else base["name"]
        return {
            "budget_kind": budget.kind,
            "budget": budget.amount,
            "candidate": cand,
            "baseline": base,
            "within_budget": within,
            "score_name": self.score_name,
            "higher_is_better": self.higher_is_better,
            "winner": winner,
            "note": "評分在預算外執行、不計入預算；任一方超出預算時不判勝負（winner=None）。",
        }
