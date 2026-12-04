"""分階段調度「My RL」（藍圖第六章第 1 點：在單一超低狀態骨架上分階段調度）。

做什麼：
- 整段訓練只建立「一個」橋接的 Adafactor + AutoClip 最佳化器（``RL.optimizers.make_adafactor_autoclip``），
  依階段就地切換它的設定：步長上限 ``lr`` 與 AutoClip 的百分位 ``clip_percentile``
  （前期步長大、幾乎不截斷；後期步長小、截斷較嚴）。
- 不建立第二個最佳化器，也不把多個不同動量最佳化器的更新相加；``StagedTrainer`` 會檢查整段訓練中
  最佳化器物件始終是同一個（``single_optimizer``）。
- 每一步量測最佳化器狀態位元組（橋接 ledger），回報整段訓練的峰值。

橋接：最佳化器與位元組帳本見 ``RL.optimizers``（實際符號
``research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip``）。階段調度邏輯本身是自己實作。
注意：Adafactor 的實際步長 = max(1e-3, 參數 RMS) × min(lr, step^-0.5)，所以 ``lr`` 是「上限」，
當 step^-0.5 比 lr 小時，調低 lr 不會再有作用。
"""

from dataclasses import dataclass

import torch

from .optimizers import make_adafactor_autoclip, optimizer_state_bytes


@dataclass(frozen=True)
class Stage:
    """一個訓練階段。``clip_percentile=100`` 代表 AutoClip 不截斷。"""

    name: str
    steps: int
    lr: float
    clip_percentile: float = 90.0
    note: str = ""


def default_stages():
    """預設三階段：前期快速下降 → 穩定 → 保守收尾。"""
    return [
        Stage("fast_descent", 20, 0.05, 100.0, "前期：較大步長上限、不截斷，追求快速下降"),
        Stage("stabilize", 20, 0.01, 90.0, "中期：步長上限降到 0.01，AutoClip 90 百分位"),
        Stage("conservative", 20, 0.002, 75.0, "後期：步長上限 0.002，AutoClip 75 百分位，較保守"),
    ]


class StagedTrainer:
    """在單一最佳化器上依階段切換設定的訓練器。"""

    def __init__(self, model, stages=None):
        self.model = model
        self.stages = list(stages or default_stages())
        if not self.stages:
            raise ValueError("至少需要一個階段")
        first = self.stages[0]
        self.optimizer = make_adafactor_autoclip(model.parameters(), lr=first.lr,
                                                 clip_percentile=first.clip_percentile)
        self._optimizer_id = id(self.optimizer)

    def _apply_stage(self, stage):
        # 就地切換同一個最佳化器的設定；狀態（Adafactor 的行／列二階矩、AutoClip 歷史）全部保留
        for group in self.optimizer.param_groups:
            group["lr"] = stage.lr
        self.optimizer.clip_percentile = stage.clip_percentile

    def fit(self, loss_fn, eval_fn=None):
        """依序執行各階段；``loss_fn(model)`` 為訓練 loss，``eval_fn(model)`` 可選（留出 loss）。"""
        curve, stage_rows, peak = [], [], 0
        lr_seen = []
        for stage in self.stages:
            self._apply_stage(stage)
            start = len(curve)
            for _ in range(stage.steps):
                self.optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(self.model)
                loss.backward()
                self.optimizer.step()
                curve.append(float(loss.detach()))
                lr_seen.append(self.optimizer.param_groups[0]["lr"])
                peak = max(peak, optimizer_state_bytes(self.optimizer)["state_bytes"])
            row = {"name": stage.name, "steps": stage.steps, "lr": stage.lr,
                   "clip_percentile": stage.clip_percentile, "note": stage.note,
                   "loss_start": curve[start], "loss_end": curve[-1]}
            if eval_fn is not None:
                with torch.no_grad():
                    row["heldout_loss_end"] = float(eval_fn(self.model))
            stage_rows.append(row)
        return {
            "stages": stage_rows,
            "peak_state_bytes": int(peak),
            "loss_curve": curve,
            "lr_per_step": lr_seen,
            "single_optimizer": id(self.optimizer) == self._optimizer_id,
            "optimizer_class": f"{type(self.optimizer).__module__}.{type(self.optimizer).__qualname__}",
        }


def make_staged_task(seed=0, n_train=256, n_val=128):
    """合成回歸任務與模型（16→32→1 MLP，約 580 個參數）。"""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_train + n_val, 16, generator=gen)
    w = torch.randn(16, 1, generator=gen) / 4
    y = torch.tanh(x @ w) * 2 + 0.05 * torch.randn(n_train + n_val, 1, generator=gen)
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    train = (x[:n_train], y[:n_train])
    val = (x[n_train:], y[n_train:])
    return model, train, val


def run_staged(seed=0, stages=None):
    """執行預設三階段，並以同一個模型結構跑 AdamW 量測其狀態位元組作為對照。"""
    from .optimizers import make_adamw

    model, (xt, yt), (xv, yv) = make_staged_task(seed)
    trainer = StagedTrainer(model, stages)
    result = trainer.fit(lambda m: torch.nn.functional.mse_loss(m(xt), yt),
                         lambda m: torch.nn.functional.mse_loss(m(xv), yv))
    ref_model, _, _ = make_staged_task(seed)
    adamw = make_adamw(ref_model.parameters(), lr=0.01)
    adamw.zero_grad(set_to_none=True)
    torch.nn.functional.mse_loss(ref_model(xt), yt).backward()
    adamw.step()
    result["adamw_state_bytes_same_model"] = optimizer_state_bytes(adamw)["state_bytes"]
    # 對照：同樣總步數、只用單一固定設定（分別取前期與中期的設定），看分階段是否真的有差
    total = sum(s.steps for s in trainer.stages)
    baselines = []
    for lr, pct in ((0.05, 100.0), (0.01, 90.0)):
        base_model, _, _ = make_staged_task(seed)
        constant = StagedTrainer(base_model, [Stage("constant", total, lr, pct, "對照：固定設定")]).fit(
            lambda m: torch.nn.functional.mse_loss(m(xt), yt), lambda m: torch.nn.functional.mse_loss(m(xv), yv))
        baselines.append({"lr": lr, "clip_percentile": pct, "steps": total,
                          "train_loss_end": constant["loss_curve"][-1],
                          "heldout_loss_end": constant["stages"][-1]["heldout_loss_end"]})
    result["constant_baselines"] = baselines
    result["params"] = int(sum(p.numel() for p in model.parameters()))
    return result
