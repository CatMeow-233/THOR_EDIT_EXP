"""RL 套件示範：``python3 -B -m RL.demo --out <路徑> [--seed 0]``（藍圖第二、四、六章）。

依序執行七個小規模機制示範，輸出看板直接讀取的 JSON（最外層 ``meta`` / ``results`` / ``caveats``）。
全部在 CPU 上、單一行程內完成；不寫入 ``runs/`` 或 ``outputs/``，只寫 ``--out`` 指定的檔案。
``caveats`` 由實際數字動態產生：哪裡沒效果、哪裡不穩定，照實列出。
"""

import argparse
import datetime
import json
import platform
import time

import torch

SCALE_NOTE = ("CPU 小規模機制示範：模型 128～6,792 個參數、每項 96～420 筆合成資料、"
              "超參數搜尋與 CW-NSR 各 3 個種子，其餘單一種子；不是研究結論。")


def _optimizers(seed):
    from .optimizers import compare_state_bytes

    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(128, 32, generator=gen)
    y = torch.randn(128, 8, generator=gen)

    def model_factory():
        return torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64),
                                   torch.nn.Tanh(), torch.nn.Linear(64, 8))

    return compare_state_bytes(model_factory, lambda m: torch.nn.functional.mse_loss(m(x), y), steps=5, seed=seed)


def _watchdog(seed):
    from .watchdog import run_fault_injection

    guarded = run_fault_injection(seed=seed)
    unguarded = run_fault_injection(seed=seed, use_watchdog=False)
    small = run_fault_injection(seed=seed, fault_scale=1.0)
    guarded["control_without_watchdog"] = {"final_loss": unguarded["final_loss"], "loss_curve": unguarded["loss_curve"]}
    guarded["small_fault_check"] = {"fault_scale": 1.0, "rollbacks": small["rollbacks"],
                                    "rollback_steps": small["rollback_steps"], "final_loss": small["final_loss"]}
    return guarded


def _low_rank(seed):
    from .low_rank import (MERGE_SYMBOL, LowRankUpdater, base_names, forward_gradient_variance, low_rank_names,
                           make_low_rank_task, merge_low_rank, merge_max_abs_diff, wrap_low_rank)

    mse = torch.nn.functional.mse_loss
    rank = 4
    base, (xt, yt), (xv, yv), (xs, ys) = make_low_rank_task(seed)
    model = wrap_low_rank(base, rank=rank, init_b_std=0.02, seed=seed)
    train_fn = lambda f: mse(f(xt), yt)  # noqa: E731
    val_fn = lambda f: mse(f(xv), yv)  # noqa: E731  只用於早停／挑最佳狀態
    test_fn = lambda f: mse(f(xs), ys)  # noqa: E731  完全留出，只用於評分
    n = 64
    var_low = forward_gradient_variance(model, low_rank_names(model), train_fn, trials=n, mode="antithetic", seed=seed)
    var_full = forward_gradient_variance(model, base_names(model), train_fn, trials=n, mode="antithetic", seed=seed)
    base_before = {k: v.clone() for k, v in model.named_parameters() if k in base_names(model)}
    with torch.no_grad():
        loss_before = float(test_fn(model))
    bp = LowRankUpdater(model, lr=1e-2, direction="backprop", seed=seed).fit(train_fn, val_fn, max_steps=300)
    with torch.no_grad():
        loss_after = float(test_fn(model))
    frozen_ok = all(torch.equal(p, base_before[k]) for k, p in model.named_parameters() if k in base_before)
    merged = merge_low_rank(model)
    diff = merge_max_abs_diff(model, merged, xs)

    base2, _, _, _ = make_low_rank_task(seed)
    model_fwd = wrap_low_rank(base2, rank=rank, init_b_std=0.02, seed=seed)
    fw = LowRankUpdater(model_fwd, lr=1e-2, direction="forward", n_samples=8, seed=seed).fit(
        train_fn, val_fn, max_steps=300)
    with torch.no_grad():
        loss_after_fwd = float(test_fn(model_fwd))
    base_params = sum(p.numel() for k, p in model.named_parameters() if k in base_before)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = var_full["normalized_mse"] / var_low["normalized_mse"]
    if loss_after_fwd > loss_after:
        fwd_text = (f"相同 300 步上限下，純前向訓練的留出 test loss（{loss_after_fwd:.4g}）高於反傳（{loss_after:.4g}），"
                    f"且用了 {fw['forward_calls']} 次前向、反傳只用 {bp['forward_calls']} 次前向加同數量的反傳。")
    else:
        fwd_text = (f"相同 300 步上限下，純前向訓練的留出 test loss（{loss_after_fwd:.4g}）不高於反傳（{loss_after:.4g}），"
                    f"但用了 {fw['forward_calls']} 次前向。")
    if ratio > 1:
        var_text = f"低秩子空間的前向估算正規化變異數是全參數的 1/{ratio:.1f}"
    else:
        var_text = f"低秩子空間的前向估算正規化變異數沒有比全參數小（比值 {ratio:.2f}）"
    return {
        "rank": rank,
        "base_params": int(base_params),
        "trainable_params": int(trainable),
        "merge_max_abs_diff": diff,
        "merge_symbol": MERGE_SYMBOL,
        "base_frozen_unchanged": frozen_ok,
        "loss_before": loss_before,
        "loss_after": loss_after,
        "loss_after_forward_only": loss_after_fwd,
        "loss_split": "test（128 筆，完全留出；早停用另一份 128 筆 val）",
        "val_loss_best_backprop": bp["val_loss_best"],
        "forward_only_forward_calls": fw["forward_calls"],
        "backprop_early_stopped_at": bp["early_stopped_at"],
        "forward_only_early_stopped_at": fw["early_stopped_at"],
        "forward_grad_variance": {
            "low_rank": var_low["normalized_mse"],
            "full": var_full["normalized_mse"],
            "n_samples": n,
            "low_rank_dim": var_low["dimension"],
            "full_dim": var_full["dimension"],
            "low_rank_mean_cosine": var_low["mean_cosine"],
            "full_mean_cosine": var_full["mean_cosine"],
            "estimator": "成對正負微擾（單一高斯方向），正規化均方誤差 E‖ĝ−g‖²/‖g‖²，g 為訓練資料上的反傳真值",
        },
        "note": (f"{var_text}（維度 {var_low['dimension']} vs {var_full['dimension']}；單方向高斯估算器理論值約 d+1，"
                 f"差異主要來自維度），它估的是投影到低秩子空間的梯度。{fwd_text}"),
    }


def run(seed: int = 0) -> dict:
    """執行全部示範，回傳可序列化成 JSON 的字典。"""
    from .blackbox import run_cw_nsr_seeds, run_sep_cma_merge
    from .hpo import compare_search
    from .router import run_router_experiment
    from .staged import run_staged

    started = time.perf_counter()
    results = {
        "optimizers": _optimizers(seed),
        "watchdog": _watchdog(seed),
        "low_rank": _low_rank(seed),
        "hpo": compare_search(trials=12, seeds=(seed, seed + 1, seed + 2)),
        "router": run_router_experiment(seed),
        "blackbox": {"sep_cma_es": run_sep_cma_merge(seed),
                     "cw_nsr": run_cw_nsr_seeds((seed, seed + 1, seed + 2))},
        "staged_schedule": run_staged(seed),
    }
    caveats = _caveats(results)
    meta = {
        "package": "RL",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": "cpu",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "scale_note": SCALE_NOTE,
    }
    return {"meta": meta, "results": results, "caveats": caveats}


def _caveats(r):
    out = []
    opt = {row["name"]: row for row in r["optimizers"]}
    out.append(f"最佳化器狀態位元組在一個 {opt['adamw']['params']} 參數的 MLP 上量測（Adafactor+AutoClip "
               f"{opt['adafactor_autoclip']['state_bytes']} B vs AdamW {opt['adamw']['state_bytes']} B）；"
               "只比較狀態大小，沒有比較收斂品質。")
    wd = r["watchdog"]
    out.append(f"看門狗：快照每 {wd['snapshot_interval']} 步一張，回滾會丟掉最近快照之後的進度"
               f"（本次回滾 {wd['rollbacks']} 次，發生在 attempt {wd['rollback_steps']}）。")
    br = wd["snapshot_breakdown"]
    out.append(f"快照位元組以 CPU 亂數狀態為主：單張快照中參數 {br['parameters']} B、最佳化器狀態 {br['optimizer']} B、"
               f"亂數狀態 {br['rng']} B（原版 CheckpointStore 為了可重現會一併保存亂數狀態；模型越大這個固定成本占比越低）。")
    ctrl = wd["control_without_watchdog"]["final_loss"]
    if wd["final_loss"] is not None and ctrl is not None and wd["final_loss"] >= ctrl:
        out.append(f"故障注入下有看門狗的最終 loss（{wd['final_loss']:.4f}）沒有低於無看門狗對照（{ctrl:.4f}）。")
    small = wd["small_fault_check"]
    if small["rollbacks"] < len(wd["fault_steps"]):
        out.append(f"看門狗靈敏度有限：故障幅度降為 1.0 時，{len(wd['fault_steps'])} 次注入只觸發 "
                   f"{small['rollbacks']} 次回滾（推測是滾動中位數＋MAD 的界線在 loss 快速下降期偏寬）。")
    lr = r["low_rank"]
    if lr["loss_after_forward_only"] > lr["loss_after"]:
        out.append(f"純前向梯度估算訓練低秩因子，留出 test loss {lr['loss_after_forward_only']:.4g} 高於反傳的 "
                   f"{lr['loss_after']:.4g}，並多花了 {lr['forward_only_forward_calls']} 次前向；"
                   "前向估算只在變異數上受益於低秩，沒有勝過反傳。")
    hpo = r["hpo"]
    if hpo["surrogate_best_mean"] >= hpo["random_best_mean"]:
        out.append(f"代理（高斯過程）搜尋沒有比隨機搜尋好：{len(hpo['seeds'])} 個種子平均最佳留出 loss "
                   f"{hpo['surrogate_best_mean']:.4f} vs {hpo['random_best_mean']:.4f}。")
    else:
        out.append(f"代理搜尋的平均最佳驗證 loss 較低（{hpo['surrogate_best_mean']:.4f} vs {hpo['random_best_mean']:.4f}），"
                   f"但只有 {len(hpo['seeds'])} 個種子、{hpo['trials']} 次試驗，勝 {hpo['surrogate_wins']} 次，不足以下結論。")
    if hpo["early_stopped_at"] is not None:
        gap = hpo["early_stop_best"] - hpo["early_stop_full_budget_best"]
        out.append(f"搜尋層早停（patience={hpo['early_stop_patience']}）在第 {hpo['early_stopped_at']} 次試驗就停了，"
                   f"其中前 3 次是隨機初始點；停下時的最佳驗證 loss {hpo['early_stop_best']:.4f}，"
                   f"跑滿 {hpo['trials']} 次為 {hpo['early_stop_full_budget_best']:.4f}（差 {gap:+.4f}）。")
    tos = hpo["test_of_selected"]
    out.append(f"超參數搜尋的 best/history 是驗證集分數（驗證集也用於挑選，偏樂觀）；選出設定在完全留出的 test 上："
               f"代理 {tos['surrogate_mean']:.4f}、隨機 {tos['random_mean']:.4f}。")
    out.append("開發過程中超參數搜尋的目標函數改過一次（種子 0–2）：第一版目標（sin(x·w) 未縮放）在部分種子上整個搜尋空間幾乎是平的，"
               "改成縮放後的版本；第一版下代理搜尋沒有贏過隨機搜尋（0.3569 vs 0.3500）。之後為了加入完全留出的 test 切分，"
               "資料重新抽樣，種子 0–2 的平均最佳驗證 loss 從幾乎平手（0.0335 vs 0.0336）變成目前的數字，"
               "顯示這個比較對資料抽樣很敏感。")
    out.append("五專家路由使用合成原型特徵（不是文字），資料容易分開；單標籤路由的失敗是 softmax 互斥的結構性結果，"
               "示範的是結構差異而不是真實語料上的效能。")
    sep = r["blackbox"]["sep_cma_es"]
    if sep["test_loss_final"] >= sep["test_loss_task_arithmetic"]:
        out.append(f"Sep-CMA-ES 合併在留出 test 上 {sep['test_loss_final']:.4f}，沒有勝過直接任務算術（係數全 1）的 "
                   f"{sep['test_loss_task_arithmetic']:.4f}；它比只用基礎模型與均勻平均好。")
    metrics = r["blackbox"]["cw_nsr"]["metrics"]
    acc, std = metrics["heldout_accuracy_mean"], metrics["heldout_accuracy_std"]
    best = max(acc, key=acc.get)
    gap = acc["w_reinforce_cw_nsr"] - acc["standard_grpo"]
    noise = max(std["w_reinforce_cw_nsr"], std["standard_grpo"])
    judged = "小於種子間標準差，不能視為有差" if abs(gap) < noise else "大於種子間標準差，但種子數太少"
    out.append(f"CW-NSR 在小線性賭局上平均留出準確率 {acc['w_reinforce_cw_nsr']:.3f}、標準 GRPO {acc['standard_grpo']:.3f}，"
               f"差 {gap:+.3f}，{judged}（標準差約 {noise:.3f}）；表現最好的 arm 是 {best}（{acc[best]:.3f}）。")
    st = r["staged_schedule"]
    final = st["stages"][-1]["heldout_loss_end"]
    better = [b for b in st["constant_baselines"] if b["heldout_loss_end"] < final]
    if better:
        b = better[0]
        out.append(f"分階段調度的最終留出 loss {final:.4f} 沒有勝過固定 lr={b['lr']} 的對照 "
                   f"{b['heldout_loss_end']:.4f}；在這個小任務上分階段沒有帶來更低的 loss。")
    else:
        out.append(f"分階段調度的最終留出 loss {final:.4f} 不高於所有固定設定對照，但只是單一種子、單一小任務。")
    out.append("CW-NSR 只橋接了優勢計算與 veRL PPO 截斷損失；原版的 Qwen rollout、LoRA 折回與 KL 守門未使用。"
               "Sep-CMA-ES 合併未使用原版的 FailureFeedback 負面排斥。")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="RL 套件小規模機制示範")
    parser.add_argument("--out", required=True, help="輸出 JSON 路徑")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = run(args.seed)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=1)
    print(f"已寫入 {args.out}（{result['meta']['elapsed_sec']} 秒）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
