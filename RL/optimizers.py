"""橋接「Adafactor + AutoClip」低狀態最佳化器，並與 AdamW 並列回報狀態位元組（藍圖第四章第 1 點）。

需求用語 → 實際符號（皆為橋接，不複製原始碼）：

- 「Adafactor + AutoClip」→ ``research_rl.real_opt_watchdog.optimizers.make_optimizer("adafactor_autoclip", ...)``，
  它再委派給 ``research_rl.wild_path_lab.tri_hybrid_opt.make_optimizer``，回傳的實際類別是
  ``research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip``。
  ``research_rl/real_opt_watchdog/runner.py`` 內 ``CHAMPION = "adafactor_autoclip"`` 標示它是該輪實測勝出者
  （本模組只引用此事實，不匯入也不呼叫 runner）。
- 「AdamW 對照」→ 同一個 ``make_optimizer("adamw_ref", ...)``（即 ``torch.optim.AdamW``）。
- 「狀態位元組」→ ``research_rl.real_opt_watchdog.optimizers.optimizer_state_ledger``（去重後的實際張量儲存），
  另外用本套件 ``RL._bridge.tensor_bytes`` 對 ``optimizer.state`` 獨立重算一次做交叉檢查。

注意：橋接的最佳化器要求參數為 FP32 稠密張量。
"""

import torch

from ._bridge import bridge, tensor_bytes

ADAFACTOR_SYMBOL = "research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip"
ADAMW_SYMBOL = "torch.optim.AdamW (via research_rl make_optimizer('adamw_ref'))"
_FACTORY = ("research_rl.real_opt_watchdog.optimizers", "make_optimizer")
_LEDGER = ("research_rl.real_opt_watchdog.optimizers", "optimizer_state_ledger")


def make_adafactor_autoclip(params, *, lr=1e-2, weight_decay=0.0, clip_percentile=90.0, clip_window=32,
                            clip_warmup=4):
    """建立橋接的 Adafactor + AutoClip 最佳化器（實際類別 ``_AdafactorAutoClip``）。

    ``lr`` 在 Adafactor 相對步長裡是步長上限：實際步長 = max(1e-3, 參數 RMS) × min(lr, step^-0.5)。
    """
    factory = bridge(*_FACTORY)
    return factory("adafactor_autoclip", params, lr=lr, weight_decay=weight_decay,
                   clip_percentile=clip_percentile, clip_window=clip_window, clip_warmup=clip_warmup)


def make_adamw(params, *, lr=1e-2, weight_decay=0.0):
    """建立 AdamW 對照組（透過同一個橋接工廠，確保設定一致）。"""
    factory = bridge(*_FACTORY)
    return factory("adamw_ref", params, lr=lr, weight_decay=weight_decay)


def optimizer_state_bytes(optimizer):
    """回報最佳化器「實際持有」的狀態位元組數。

    回傳字典：
    - ``state_bytes``：橋接 ledger 的 ``persistent_tensor_bytes``（所有狀態張量的去重儲存位元組）。
    - ``tensor_state_bytes`` / ``python_control_bytes``：ledger 的細項。
    - ``independent_tensor_bytes``：本模組獨立重算 ``optimizer.state`` 內張量的位元組（交叉檢查用）。
    """
    ledger = bridge(*_LEDGER)(optimizer, include_details=False)
    return {
        "state_bytes": int(ledger["persistent_tensor_bytes"]),
        "tensor_state_bytes": int(ledger["tensor_state_bytes"]),
        "python_control_bytes": int(ledger["python_control_bytes"]),
        "independent_tensor_bytes": int(tensor_bytes(dict(optimizer.state))),
        "parameter_bytes": int(ledger["parameter_bytes"]),
    }


def compare_state_bytes(model_factory, batch_fn, *, steps=5, lr=1e-2, seed=0):
    """用同一個模型結構、同一批資料，分別跑 Adafactor+AutoClip 與 AdamW 數步後回報狀態位元組。

    ``model_factory()`` 回傳新的 ``nn.Module``；``batch_fn(model)`` 回傳一個純量 loss（一次真實前向）。
    回傳看板用的列表 ``[{name, symbol, bridged, params, state_bytes, ...}]``。
    """
    rows = []
    for name, symbol, make in (
        ("adafactor_autoclip", ADAFACTOR_SYMBOL, make_adafactor_autoclip),
        ("adamw", ADAMW_SYMBOL, make_adamw),
    ):
        torch.manual_seed(seed)
        model = model_factory()
        optimizer = make(model.parameters(), lr=lr)
        losses = []
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_fn(model)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        info = optimizer_state_bytes(optimizer)
        rows.append({
            "name": name,
            "symbol": symbol,
            "actual_class": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
            "bridged": True,
            "params": int(sum(p.numel() for p in model.parameters())),
            "steps": steps,
            "loss_first": losses[0],
            "loss_last": losses[-1],
            **info,
        })
    return rows
