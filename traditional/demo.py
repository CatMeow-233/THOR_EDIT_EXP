"""``traditional`` 套件的示範（藍圖第二章異常回退、第七章獨立對照區）。

執行：``python3 -B -m traditional.demo --out <路徑> [--seed 0]``

產出三段結果（看板讀 ``results`` 裡的鍵）：
    * ``litmus``：小 MLP（候選）與嶺回歸閉式解（基線）在相同前向次數預算下比較，
      外加一個「預算不相等被拒絕」的實例。
    * ``ridge``：嶺回歸閉式解在訓練／留出資料上的誤差。
    * ``fallback``：四個異常修正案例（暴增後恢復、純雜訊停滯早停、NaN 無快照早停、NaN 有快照恢復）。

規模：全部是數百筆合成資料、幾百個參數、單一種子的 CPU 小實驗，只是機制示範，不是研究結論。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import platform
import time

import torch
from torch import nn

from traditional.closed_form import RidgeClosedForm, fit_linear_head_
from traditional.fallback import AnomalyRule, TraditionalFallbackCorrector
from traditional.litmus import Budget, BudgetMismatchError, LitmusBaselineEvaluator, LitmusContender


def _regression_data(gen: torch.Generator, n: int, d: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """非線性回歸資料：y = sin(2·x0) + 0.5·x1² + 0.3·x2 + 雜訊。"""
    x = torch.randn(n, d, generator=gen)
    y = torch.sin(2 * x[:, 0]) + 0.5 * x[:, 1] ** 2 + 0.3 * x[:, 2] + 0.1 * torch.randn(n, generator=gen)
    return x, y


def _litmus_section(seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    x_tr, y_tr = _regression_data(gen, 256)
    x_te, y_te = _regression_data(gen, 256)  # 留出資料，只用來評分
    budget = Budget("forward_passes", 60)

    # 候選：小 MLP，每一步訓練是一次（小批次）前向，經由 meter.forward 計數
    def train_mlp(meter):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 1))
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
        g = torch.Generator().manual_seed(seed + 1)
        meter.artifact = model
        while not meter.exhausted():
            idx = torch.randint(0, x_tr.shape[0], (64,), generator=g)
            pred = meter.forward(model, x_tr[idx]).squeeze(-1)
            loss = (pred - y_tr[idx]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        # 交出持有狀態：參數 + Adam 動量（評估器自己量位元組）
        state = [p.detach() for p in model.parameters()]
        state += [t for s in opt.state.values() for t in s.values() if torch.is_tensor(t)]
        meter.hold_state(*state)
        return model

    def score_mlp(model):
        with torch.no_grad():
            return float((model(x_te).squeeze(-1) - y_te).pow(2).mean())

    # 基線：嶺回歸閉式解，看一次資料 = 一次前向
    def train_ridge(meter):
        solver = meter.forward(lambda: RidgeClosedForm(1e-2).fit(x_tr, y_tr))
        meter.hold_state(solver.weight, solver.bias)
        return solver

    evaluator = LitmusBaselineEvaluator(score_name="heldout_mse", higher_is_better=False)
    cand = LitmusContender("mlp_8-32-1_adam", train_mlp, score_mlp)
    base = LitmusContender("ridge_closed_form", train_ridge, lambda s: s.mse(x_te, y_te))
    result = evaluator.compare(cand, base, budget)

    # 拒絕範例：候選多要了 20 次前向，必須被拒絕
    try:
        evaluator.compare(cand, base, budget, baseline_budget=Budget("forward_passes", 40))
        refusal = {"requested": None, "message": "未被拒絕（這是錯誤）"}
    except BudgetMismatchError as err:
        refusal = {"requested": err.requested, "message": str(err)}

    return {
        "budget_kind": result["budget_kind"],
        "budget": result["budget"],
        "candidate": {k: result["candidate"][k] for k in ("name", "score", "used", "within_budget",
                                                         "forwards", "peak_state_bytes")},
        "baseline": {k: result["baseline"][k] for k in ("name", "score", "used", "within_budget",
                                                       "forwards", "peak_state_bytes")},
        "within_budget": result["within_budget"],
        "score_name": result["score_name"],
        "higher_is_better": result["higher_is_better"],
        "winner": result["winner"],
        "refusal_example": refusal,
        "data": {"n_train": 256, "n_heldout": 256, "target": "sin(2x0)+0.5x1^2+0.3x2+0.1·noise"},
        "note": ("前向預算 60 次（小批次 64 筆）；嶺回歸只需 1 次前向就解完，未用完的預算不會轉給對方。"
                 "分數是留出資料上的 MSE。" + result["note"]),
    }


def _ridge_section(seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed + 10)
    d, n_train, n_held = 10, 200, 200
    w_true = torch.randn(d, generator=gen)
    noise = 0.2

    def make(n):
        x = torch.randn(n, d, generator=gen)
        return x, x @ w_true + 1.5 + noise * torch.randn(n, generator=gen)

    x_tr, y_tr = make(n_train)
    x_te, y_te = make(n_held)  # 留出資料不參與擬合
    lam = 1e-2
    solver = RidgeClosedForm(lam).fit(x_tr, y_tr)
    return {
        "n_train": n_train,
        "n_heldout": n_held,
        "train_error": solver.mse(x_tr, y_tr),
        "heldout_error": solver.mse(x_te, y_te),
        "lambda": lam,
        "error_name": "mse",
        "noise_floor_mse": noise ** 2,
        "note": f"線性真值 + 截距 + 高斯雜訊（σ={noise}，不可約誤差約 {noise**2:.3f}）；"
                "閉式解 torch.linalg.solve，截距不受懲罰；留出資料只用來評分。",
    }


def _linear_data(gen, n, d, *, pure_noise=False):
    x = torch.randn(n, d, generator=gen)
    if pure_noise:
        return x, torch.randn(n, 1, generator=gen)  # 目標和輸入無關：沒有可學的東西
    w = torch.randn(d, 1, generator=gen)
    return x, x @ w + 0.05 * torch.randn(n, 1, generator=gen)


def _train_history(model, x, y, steps, lr):
    hist = []
    for _ in range(steps):
        model.zero_grad()
        loss = (model(x) - y).pow(2).mean()
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(p.grad, alpha=-lr)
        hist.append(float(loss.detach()))
    return hist


def _fallback_section(seed: int) -> dict:
    cases = []
    rule = AnomalyRule(spike_factor=3.0, spike_window=5, plateau_patience=10, plateau_min_rel_improvement=1e-3)

    # 案例 1：訓練中權重被大雜訊打亂 → loss 暴增 → n 次 SGD 修正後恢復
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 20)
    x, y = _linear_data(gen, 128, 8)
    model = nn.Linear(8, 1)
    hist = _train_history(model, x, y, 40, 0.1)
    with torch.no_grad():
        pre_anomaly = float((model(x) - y).pow(2).mean())
        model.weight.add_(3.0 * torch.randn(model.weight.shape, generator=gen))
        hist.append(float((model(x) - y).pow(2).mean()))
    trigger = rule.detect(hist)
    corr = TraditionalFallbackCorrector(rule, n_corrections=5, lr=0.1, max_grad_norm=None)
    out = corr.correct(model, lambda: (model(x) - y).pow(2).mean(), trigger=trigger)
    cases.append({"name": "spike_after_weight_corruption", "trigger": trigger, **_case_fields(out),
                  "pre_anomaly_loss": pre_anomaly,
                  "note": "128 筆線性資料、9 個參數；權重加上 σ=3 雜訊造成暴增，5 次 SGD(lr=0.1) 修正。"})

    # 案例 2：目標是純雜訊，模型已在閉式最佳解 → 長時間不降 → 修正也無從改善 → 早停
    gen = torch.Generator().manual_seed(seed + 21)
    x, y = _linear_data(gen, 128, 8, pure_noise=True)
    model = nn.Linear(8, 1)
    fit_linear_head_(model, x, y, lam=0.0)  # 直接放在最小平方最佳解
    hist = _train_history(model, x, y, 25, 0.05)
    trigger = rule.detect(hist)
    out = TraditionalFallbackCorrector(rule, n_corrections=5, lr=0.05).correct(
        model, lambda: (model(x) - y).pow(2).mean(), trigger=trigger)
    cases.append({"name": "plateau_on_pure_noise", "trigger": trigger, **_case_fields(out),
                  "note": "目標與輸入無關，模型已在最小平方最佳解；任何梯度修正都無法明顯改善，這是真的修不好。"})

    # 案例 3：權重變成 NaN 且沒有快照 → 梯度也是 NaN → 早停
    gen = torch.Generator().manual_seed(seed + 22)
    x, y = _linear_data(gen, 128, 8)
    model = nn.Linear(8, 1)
    hist = _train_history(model, x, y, 10, 0.1)
    with torch.no_grad():
        model.weight[0, 0] = float("nan")
        hist.append(float((model(x) - y).pow(2).mean()))
    trigger = rule.detect(hist)
    out = TraditionalFallbackCorrector(rule, n_corrections=5, lr=0.1).correct(
        model, lambda: (model(x) - y).pow(2).mean(), trigger=trigger)
    cases.append({"name": "nan_weights_without_snapshot", "trigger": trigger, **_case_fields(out),
                  "note": "NaN 權重的梯度也是 NaN，標準梯度修正無從下手，誠實早停。"})

    # 案例 4：同上，但有最後一份有限值快照 → 還原後修正 → 恢復
    gen = torch.Generator().manual_seed(seed + 22)
    x, y = _linear_data(gen, 128, 8)
    model = nn.Linear(8, 1)
    hist = _train_history(model, x, y, 10, 0.1)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        model.weight[0, 0] = float("nan")
        hist.append(float((model(x) - y).pow(2).mean()))
    trigger = rule.detect(hist)
    out = TraditionalFallbackCorrector(rule, n_corrections=5, lr=0.1).correct(
        model, lambda: (model(x) - y).pow(2).mean(), trigger=trigger, last_good_state=snapshot)
    cases.append({"name": "nan_weights_with_snapshot", "trigger": trigger, **_case_fields(out),
                  "note": "先還原最後一份有限值快照再做 5 次 SGD；『恢復』是相對 NaN 的觸發點而言。"})
    return {"cases": cases, "rule": rule.__dict__}


def _case_fields(out: dict) -> dict:
    return {
        "corrections": out["corrections"],
        "decision": out["decision"],
        "reference_loss": out["reference_loss"],
        "reference_nonfinite": out["reference_nonfinite"],
        "final_loss": out["final_loss"],
        "restored_last_good_state": out["restored_last_good_state"],
        "rolled_back_after_early_stop": out["rolled_back_after_early_stop"],
    }


def run(seed: int = 0) -> dict:
    """實際執行三段示範，回傳可序列化成 JSON 的字典。"""
    start = time.perf_counter()
    results = {
        "litmus": _litmus_section(seed),
        "ridge": _ridge_section(seed),
        "fallback": _fallback_section(seed),
    }
    caveats = [
        "全部是合成小資料（128～256 筆）、單一種子的機制示範，不是研究結論。",
        "照妖鏡只示範了前向次數預算；牆鐘與狀態位元組預算由單元測試覆蓋（假時鐘），示範沒有另外比。",
        "前向次數把一次小批次前向與一次閉式解『看完全部資料』都算成 1 次，兩者的實際運算量並不相同。",
        "前向次數只計入經過 BudgetMeter.forward 的呼叫；繞過 meter 的前向不會被計入（介面約定，不是沙箱）。",
        "異常修正只用普通 SGD；『恢復』的判準是比觸發當下改善 5% 以上，不代表回到異常前的水準。",
    ]
    lit = results["litmus"]
    if lit["winner"] == lit["baseline"]["name"]:
        caveats.append("在這個預算下候選 MLP 沒有贏過嶺回歸基線。")
    for case in results["fallback"]["cases"]:
        expected = "recovered" if case["name"] in ("spike_after_weight_corruption", "nan_weights_with_snapshot") \
            else "early_stop"
        pre = case.get("pre_anomaly_loss")
        if pre is not None and case["final_loss"] is not None and case["final_loss"] > 2 * pre:
            caveats.append(f"案例 {case['name']}：{len(case['corrections'])} 次修正後 loss 為 "
                           f"{case['final_loss']:.3g}，仍遠高於異常前的 {pre:.3g}，只是比觸發點明顯下降。")
        if case["decision"] != expected:
            caveats.append(f"案例 {case['name']} 的決定是 {case['decision']}，和設計預期 {expected} 不同。")
    return {
        "meta": {
            "package": "traditional",
            "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "device": "cpu",
            "torch": torch.__version__,
            "python": platform.python_version(),
            "seed": seed,
            "elapsed_sec": round(time.perf_counter() - start, 3),
            "scale_note": "合成資料 128～256 筆、參數 9～321 個、單一種子；CPU 機制示範。",
        },
        "results": results,
        "caveats": caveats,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="traditional 套件示範")
    parser.add_argument("--out", required=True, help="輸出 JSON 路徑")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    payload = run(seed=args.seed)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, allow_nan=False, indent=1)


if __name__ == "__main__":
    main()
