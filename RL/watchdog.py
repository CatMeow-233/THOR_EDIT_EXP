"""低頻快照、零額外前向探針的訓練看門狗（藍圖第二章第 1 點「異常回退」、第六章第 4 點「快照回滾」）。

做什麼：
- 每一步只用「本來就要算的」訓練 loss 與梯度範數做判斷，不額外跑任何前向探針
  （用前向 hook 實際計數，``extra_forward_probes`` 應為 0）。
- 每 ``snapshot_interval`` 個已更新步（預設 8）才拍一次快照（模型參數 + 最佳化器狀態 + 亂數狀態），
  而且只在該步被判為可信時才拍；loss 異常（被判 reject／stop）時回滾到「不晚於安全點的最近快照」。
- 回報快照佔用位元組、回滾次數、回滾發生的步、額外前向次數。

需求用語 → 實際符號（橋接）：
- 「看門狗判斷規則」→ ``research_rl.real_opt_watchdog.watchdog.ZeroProbeWatchdog`` 與 ``WatchdogConfig``
  （滾動中位數 + MAD 的 loss／梯度界線、reject／clip／stop 決策）。
- 「快照與回滾」→ ``research_rl.real_opt_watchdog.watchdog.CheckpointStore``（capture / restore / verify_restore，
  內含 SHA-256 摘要驗證回滾後狀態完全一致）。

本模組自己加的部分（不是橋接）：
- 原版每個 attempt 都可以回到任一已拍的檢查點；這裡改成「低頻」：只保留每 ``snapshot_interval`` 步一張
  （最多 ``max_snapshots`` 張），回滾目標取 ``id <= restore_to`` 的最近一張，所以會比原版多丟掉幾步進度，
  換來快照位元組的上限。
- 注意：``CheckpointStore.restore`` 會把 torch 的全域 CPU 亂數狀態一起還原（這是原版行為）。
"""

import math

import torch

from ._bridge import bridge, tensor_bytes

WATCHDOG_SYMBOL = "research_rl.real_opt_watchdog.watchdog.ZeroProbeWatchdog"
_MODULE = "research_rl.real_opt_watchdog.watchdog"


def make_watchdog_config(**overrides):
    """建立橋接的 ``WatchdogConfig``（凍結的 dataclass），可覆寫任何欄位。"""
    return bridge(_MODULE, "WatchdogConfig")(**overrides)


class SnapshotWatchdog:
    """包住一個模型與一個最佳化器的訓練步，執行低頻快照與異常回滾。

    使用方式：每一步呼叫 ``step(loss_fn)``，``loss_fn(model)`` 必須只做一次前向並回傳純量 loss。
    """

    def __init__(self, model, optimizer, *, snapshot_interval=8, max_snapshots=2, config=None):
        if type(snapshot_interval) is not int or snapshot_interval < 1:
            raise ValueError("snapshot_interval 必須是正整數")
        if type(max_snapshots) is not int or max_snapshots < 1:
            raise ValueError("max_snapshots 必須是正整數")
        zero_probe = bridge(_MODULE, "ZeroProbeWatchdog")
        store_cls = bridge(_MODULE, "CheckpointStore")
        self.model = model
        self.optimizer = optimizer
        self.snapshot_interval = snapshot_interval
        self.max_snapshots = max_snapshots
        self.config = config if config is not None else make_watchdog_config()
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        self.parameters = [p for _, p in named]
        self.store = store_cls(named, optimizer)
        self.judge = zero_probe(self.config, initial_checkpoint=0)
        # 計數器
        self.attempt = 0
        self.optimizer_steps = 0
        self.forward_calls = 0
        self.training_forwards = 0
        self.rollbacks = 0
        self.rollback_steps = []
        self.snapshot_steps = []
        self.peak_snapshot_bytes = 0
        self.stopped = False
        self.decisions = []
        # 用前向 hook 實際計數模型被呼叫幾次，證明看門狗沒有偷跑探針
        self._hook = model.register_forward_hook(self._count_forward)
        # 第 0 號快照：訓練前的初始狀態
        self.snapshots = {}
        self._capture(0)

    def _count_forward(self, _module, _inputs, _output):
        self.forward_calls += 1

    def close(self):
        """移除前向計數 hook。"""
        self._hook.remove()

    def _capture(self, checkpoint_id):
        snapshot = self.store.capture(checkpoint_id, step=self.optimizer_steps)
        self.snapshots[checkpoint_id] = snapshot
        self.snapshot_steps.append(self.optimizer_steps)
        # 只保留最近的 max_snapshots 張，舊的丟掉以限制位元組
        while len(self.snapshots) > self.max_snapshots:
            del self.snapshots[min(self.snapshots)]
        self.peak_snapshot_bytes = max(self.peak_snapshot_bytes, self.snapshot_bytes())

    def snapshot_bytes(self):
        """目前保留中的所有快照，其張量儲存位元組總和（參數 + 最佳化器狀態 + 亂數狀態）。"""
        # Checkpoint 的內容放在其 _state 欄位（原版設計），這裡只讀取來計數
        return int(sum(tensor_bytes(snap._state) for snap in self.snapshots.values()))

    def snapshot_breakdown(self):
        """最近一張快照的位元組細項：參數、最佳化器狀態、亂數狀態（CheckpointStore 會一併保存 CPU 亂數狀態）。"""
        latest = self.snapshots[max(self.snapshots)]
        params, optim_state, scheduler, rng, extra = latest._state
        return {"parameters": int(tensor_bytes(params)), "optimizer": int(tensor_bytes(optim_state)),
                "rng": int(tensor_bytes(rng)), "scheduler_and_extra": int(tensor_bytes([scheduler, extra])),
                "snapshots_held": len(self.snapshots)}

    def step(self, loss_fn):
        """執行一個訓練 attempt，回傳 ``{loss, grad_norm, action, rolled_back, optimizer_step}``。"""
        if self.stopped:
            return {"loss": None, "grad_norm": None, "action": "stopped", "rolled_back": False,
                    "optimizer_step": self.optimizer_steps}
        self.attempt += 1
        self.optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(self.model)
        self.training_forwards += 1
        loss.backward()
        grads = [p.grad for p in self.parameters if p.grad is not None]
        grad_norm = float(torch.nn.utils.get_total_norm(grads)) if grads else 0.0
        loss_value = float(loss.detach())
        # 橋接的判斷器只吃 Python 純量；這一步不做任何額外前向
        decision = self.judge.observe(loss_value, grad_norm, checkpoint_id=self.attempt)
        self.decisions.append(decision.action)
        rolled_back = False
        if decision.action in ("accept", "clip"):
            due = self.optimizer_steps - self.snapshot_steps[-1] >= self.snapshot_interval
            if decision.trusted and due:
                # 參數尚未更新，此刻就是「被判可信的更新前狀態」
                self._capture(self.attempt)
            if decision.action == "clip" and decision.grad_cap is not None:
                torch.nn.utils.clip_grad_norm_(self.parameters, decision.grad_cap)
            self.optimizer.step()
            self.optimizer_steps += 1
        else:
            # reject 或 stop：回滾到 id 不晚於安全點的最近快照
            limit = decision.restore_to if decision.restore_to is not None else 0
            eligible = [cid for cid in self.snapshots if cid <= limit]
            target_id = max(eligible) if eligible else min(self.snapshots)
            target = self.snapshots[target_id]
            self.store.restore(target)  # 內部會以 SHA-256 摘要驗證回滾結果
            self.optimizer_steps = target.step
            self.rollbacks += 1
            self.rollback_steps.append(self.attempt)
            rolled_back = True
            if decision.action == "stop":
                self.stopped = True
        return {"loss": loss_value if math.isfinite(loss_value) else None,
                "grad_norm": grad_norm if math.isfinite(grad_norm) else None,
                "action": decision.action, "rolled_back": rolled_back, "optimizer_step": self.optimizer_steps}

    @property
    def extra_forward_probes(self):
        """看門狗額外做的前向次數 = 實測前向總次數 − 訓練前向次數。"""
        return int(self.forward_calls - self.training_forwards)

    def report(self):
        """看板用的摘要。"""
        return {
            "snapshot_interval": self.snapshot_interval,
            "snapshot_bytes": self.peak_snapshot_bytes,
            "snapshot_bytes_note": "所有同時保留中快照的峰值總和（最多 max_snapshots 張）",
            "snapshot_breakdown": self.snapshot_breakdown(),
            "max_snapshots": self.max_snapshots,
            "snapshots_taken": len(self.snapshot_steps),
            "snapshot_steps": list(self.snapshot_steps),
            "rollbacks": self.rollbacks,
            "rollback_steps": list(self.rollback_steps),
            "extra_forward_probes": self.extra_forward_probes,
            "training_forwards": self.training_forwards,
            "optimizer_steps": self.optimizer_steps,
            "stopped": self.stopped,
            "bridged": True,
            "symbol": WATCHDOG_SYMBOL,
        }


def run_fault_injection(*, steps=60, fault_steps=(25, 45), snapshot_interval=8, use_watchdog=True, seed=0,
                        fault_scale=3.0, lr=1e-2):
    """小型回歸任務上的故障注入實驗。

    在 ``fault_steps`` 指定的 attempt 之前，把輸出層權重加上大幅雜訊（模擬一次壞更新把權重打壞），
    比較有／無看門狗時 loss 的走勢。資料：固定的 256 筆合成回歸資料（訓練用），模型約 600 個參數。
    最佳化器是橋接的 Adafactor + AutoClip。
    """
    from .optimizers import make_adafactor_autoclip

    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(256, 8, generator=gen)
    w_true = torch.randn(8, 1, generator=gen)
    y = torch.tanh(x @ w_true) + 0.05 * torch.randn(256, 1, generator=gen)
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.Tanh(), torch.nn.Linear(32, 8),
                                torch.nn.Tanh(), torch.nn.Linear(8, 1))
    optimizer = make_adafactor_autoclip(model.parameters(), lr=lr)
    noise_gen = torch.Generator().manual_seed(seed + 1000)
    guard = SnapshotWatchdog(model, optimizer, snapshot_interval=snapshot_interval) if use_watchdog else None

    def loss_fn(m):
        return torch.nn.functional.mse_loss(m(x), y)

    curve = []
    forwards = [0]
    hook = None if use_watchdog else model.register_forward_hook(lambda *_: forwards.__setitem__(0, forwards[0] + 1))
    for attempt in range(1, steps + 1):
        if attempt in fault_steps:
            with torch.no_grad():
                last_layer = model[-1].weight
                last_layer.add_(fault_scale * torch.randn(last_layer.shape, generator=noise_gen))
        if guard is not None:
            out = guard.step(loss_fn)
            curve.append(out["loss"])
        else:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model)
            loss.backward()
            optimizer.step()
            value = float(loss.detach())
            curve.append(value if math.isfinite(value) else None)  # JSON 不允許 NaN／Inf
    # 先結算報告、移除計數 hook，再做最後的評估前向（不算進探針次數）
    if guard is not None:
        report = guard.report()
        guard.close()
    else:
        hook.remove()
        report = {"snapshot_interval": None, "snapshot_bytes": 0, "rollbacks": 0, "rollback_steps": [],
                  "extra_forward_probes": forwards[0] - steps, "bridged": False, "symbol": None}
    with torch.no_grad():
        final = float(loss_fn(model))
    final = final if math.isfinite(final) else None
    report.update(loss_curve=curve, fault_steps=list(fault_steps), final_loss=final,
                  params=int(sum(p.numel() for p in model.parameters())))
    return report
