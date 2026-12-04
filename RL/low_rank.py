"""類 LoRA 低秩平緩更新器與純前向梯度估算（藍圖第二章第 2 點）。

做什麼：
- ``LowRankLinear``：包住一個 ``nn.Linear``，基礎權重凍結，只訓練低秩因子 A（rank×in）與 B（out×rank），
  有效權重 = W + (alpha / rank) · B @ A。秩可設，預設 4（藍圖建議 4～8）。
- ``merge_low_rank``：把低秩增量合併回基礎權重，回傳一般的 ``nn.Sequential`` / ``nn.Linear``，並可驗證
  合併前後輸出一致。
- 兩種更新方向來源：
  1. 一般反向傳播；
  2. 只用前向的梯度估算：成對正負微擾（antithetic SPSA 式，g ≈ [L(θ+εv) − L(θ−εv)] / (2ε) · v）
     或前向模式微分（``torch.func.jvp``，g ≈ (∇L·v) v）。
- ``forward_gradient_variance``：實測「只在低秩因子上做前向估算」與「在全部基礎參數上做前向估算」的
  估計變異數（以真實反傳梯度為基準的正規化均方誤差 E‖ĝ−g‖² / ‖g‖²）。
- 「平緩」：每步更新後把整體位移範數限制在 ``max_update_norm`` 以內，並以留出資料做早停。

需求用語 → 實際符號：
- 「低秩增量合併」→ 橋接 ``research_rl.blackbox_tlc_nsr.qwen_experts.materialize_delta`` 與 ``LoRAFactors``
  （ΔW = scale · B @ A，fp32 實體化）；``merge_low_rank`` 透過它們算出合併用的增量。
- ``research_rl.blackbox_tlc_nsr.qwen_experts._LoRAProjection`` 是原版的低秩投影模組（同樣的 scale = alpha/rank、
  B 初始化為 0）；測試裡用它和本模組 ``LowRankLinear`` 做前向等價比對。它的 dtype 轉換與 enabled 開關綁定
  Qwen 執行環境，所以訓練用的模組仍是本模組自己實作的 ``LowRankLinear``。
- 前向梯度估算（成對正負微擾、JVP）是自己實作：``research_rl/forward_only`` 裡的 SPSA（``_SPSARule``、
  ``weight_search._spsa``）是私有且綁定各自實驗預算稽核的函式，沒有可單獨橋接的公開元件。
- 匯入 ``qwen_experts`` 會連帶匯入 transformers（約 1 秒），只在呼叫 ``merge_low_rank`` 時才發生。

誠實說明：低秩子空間的前向估算變異數較小，主要是因為維度較少（高斯方向的理論值約為 d+1 倍 ‖g‖²），
它估的是「投影到低秩子空間的梯度」，不代表在全參數空間的下降方向更好。
"""

import math

import torch
from torch import nn
from torch.func import functional_call, grad as func_grad, jvp

from ._bridge import bridge

MERGE_SYMBOL = "research_rl.blackbox_tlc_nsr.qwen_experts.materialize_delta"


class LowRankLinear(nn.Module):
    """凍結基礎 ``nn.Linear``，只訓練低秩增量 B @ A。"""

    def __init__(self, base: nn.Linear, rank=4, alpha=None, *, init_b_std=0.0, generator=None):
        super().__init__()
        if type(rank) is not int or rank < 1:
            raise ValueError("rank 必須是正整數")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)  # 基礎權重凍結
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank)
        out_f, in_f = base.weight.shape
        a = torch.randn(rank, in_f, generator=generator) / math.sqrt(in_f)
        b = torch.randn(out_f, rank, generator=generator) * init_b_std
        self.lora_a = nn.Parameter(a)
        self.lora_b = nn.Parameter(b)  # 預設為 0：一開始輸出與基礎模型完全相同

    @property
    def scale(self):
        return self.alpha / self.rank

    def delta_weight(self):
        """低秩增量 ΔW = scale · B @ A。"""
        return self.scale * self.lora_b @ self.lora_a

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.lora_a.T) @ self.lora_b.T


def wrap_low_rank(model, rank=4, alpha=None, *, init_b_std=0.0, seed=0):
    """把模型裡所有 ``nn.Linear`` 換成 ``LowRankLinear``（就地），回傳模型本身。"""
    gen = torch.Generator().manual_seed(seed)
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            setattr(model, name, LowRankLinear(child, rank, alpha, init_b_std=init_b_std, generator=gen))
        else:
            wrap_low_rank(child, rank, alpha, init_b_std=init_b_std, seed=seed + 1)
    return model


@torch.no_grad()
def merge_low_rank(model):
    """回傳一份新模型：每個 ``LowRankLinear`` 都合併成 W + ΔW 的一般 ``nn.Linear``。原模型不變。

    ΔW 由橋接的 ``materialize_delta({名稱: LoRAFactors(a, b, scale)})`` 計算。
    """
    import copy

    factors_cls = bridge("research_rl.blackbox_tlc_nsr.qwen_experts", "LoRAFactors")
    materialize = bridge("research_rl.blackbox_tlc_nsr.qwen_experts", "materialize_delta")
    merged = copy.deepcopy(model)
    targets = [(n, m) for n, m in merged.named_modules() if isinstance(m, LowRankLinear)]
    deltas = materialize({n: factors_cls(m.lora_a.detach(), m.lora_b.detach(), m.scale) for n, m in targets})

    def _merge(module, prefix=""):
        for name, child in list(module.named_children()):
            full = f"{prefix}{name}"
            if isinstance(child, LowRankLinear):
                lin = nn.Linear(child.base.in_features, child.base.out_features, bias=child.base.bias is not None)
                lin.weight.copy_(child.base.weight + deltas[full])
                if child.base.bias is not None:
                    lin.bias.copy_(child.base.bias)
                setattr(module, name, lin)
            else:
                _merge(child, f"{full}.")

    _merge(merged)
    return merged


@torch.no_grad()
def merge_max_abs_diff(model, merged, x):
    """合併前後在同一批輸入上的最大絕對輸出差。"""
    return float((model(x) - merged(x)).abs().max())


def low_rank_names(model):
    """低秩因子（可訓練）參數名稱。"""
    return [n for n, _ in model.named_parameters() if n.endswith("lora_a") or n.endswith("lora_b")]


def base_names(model):
    """基礎（凍結）參數名稱。"""
    return [n for n, _ in model.named_parameters() if not (n.endswith("lora_a") or n.endswith("lora_b"))]


def _params_dict(model):
    return {n: p.detach() for n, p in model.named_parameters()}


def true_gradient(model, names, loss_fn):
    """對指定參數用反向傳播算出精確梯度（基準）。``loss_fn(call)``，``call(x)`` 是函數式前向。"""
    params = _params_dict(model)

    def loss_of(sub):
        merged = {**params, **sub}
        return loss_fn(lambda x: functional_call(model, merged, (x,)))

    grads = func_grad(loss_of)({n: params[n] for n in names})
    return [grads[n] for n in names]


def forward_gradient(model, names, loss_fn, *, n_samples=1, mode="antithetic", eps=1e-3, generator=None):
    """只用前向（不做反向傳播）估算 ``names`` 參數的梯度。

    - ``mode="antithetic"``：成對正負微擾，每個方向 2 次前向，g ≈ [L(θ+εv) − L(θ−εv)] / (2ε) · v。
    - ``mode="jvp"``：前向模式微分，每個方向 1 次 JVP 前向，g ≈ (∇L·v) v。
    回傳 ``(估計梯度列表, 實際前向次數)``。
    """
    if mode not in ("antithetic", "jvp"):
        raise ValueError("mode 必須是 'antithetic' 或 'jvp'")
    params = _params_dict(model)
    primals = [params[n] for n in names]
    estimate = [torch.zeros_like(p) for p in primals]
    forwards = 0

    def loss_at(values):
        merged = {**params, **dict(zip(names, values))}
        return loss_fn(lambda x: functional_call(model, merged, (x,)))

    with torch.no_grad():
        for _ in range(n_samples):
            directions = [torch.randn(p.shape, generator=generator) for p in primals]
            if mode == "antithetic":
                plus = loss_at([p + eps * v for p, v in zip(primals, directions)])
                minus = loss_at([p - eps * v for p, v in zip(primals, directions)])
                forwards += 2
                coef = (plus - minus) / (2 * eps)
            else:
                _, coef = jvp(lambda *vals: loss_at(list(vals)), tuple(primals), tuple(directions))
                forwards += 1
            for acc, v in zip(estimate, directions):
                acc.add_(coef * v)
    return [g / n_samples for g in estimate], forwards


def forward_gradient_variance(model, names, loss_fn, *, trials=64, mode="antithetic", eps=1e-3, seed=0):
    """實測單一方向前向估算器的正規化均方誤差 E‖ĝ − g‖² / ‖g‖²（g 為反傳真值）與平均餘弦相似度。"""
    truth = true_gradient(model, names, loss_fn)
    flat_truth = torch.cat([g.reshape(-1) for g in truth])
    gen = torch.Generator().manual_seed(seed)
    errors, cosines = [], []
    for _ in range(trials):
        est, _ = forward_gradient(model, names, loss_fn, n_samples=1, mode=mode, eps=eps, generator=gen)
        flat = torch.cat([g.reshape(-1) for g in est])
        errors.append(float((flat - flat_truth).pow(2).sum() / flat_truth.pow(2).sum().clamp_min(1e-30)))
        cosines.append(float(torch.nn.functional.cosine_similarity(flat, flat_truth, dim=0)))
    return {
        "normalized_mse": sum(errors) / trials,
        "mean_cosine": sum(cosines) / trials,
        "dimension": int(flat_truth.numel()),
        "grad_norm": float(flat_truth.norm()),
        "trials": trials,
    }


class LowRankUpdater:
    """以低秩因子為唯一可訓練參數的平緩更新器，附留出資料早停。

    ``direction="backprop"`` 用反傳；``direction="forward"`` 用 ``forward_gradient``（只用前向）。
    每步更新後若整體位移超過 ``max_update_norm`` 會等比例縮小（「平緩」）。
    """

    def __init__(self, model, *, lr=1e-2, direction="backprop", forward_mode="antithetic", n_samples=8,
                 eps=1e-3, max_update_norm=0.05, patience=10, optimizer_factory=None, seed=0):
        if direction not in ("backprop", "forward"):
            raise ValueError("direction 必須是 'backprop' 或 'forward'")
        self.model = model
        self.names = low_rank_names(model)
        if not self.names:
            raise ValueError("模型裡沒有 LowRankLinear，請先呼叫 wrap_low_rank")
        named = dict(model.named_parameters())
        self.params = [named[n] for n in self.names]
        self.direction = direction
        self.forward_mode = forward_mode
        self.n_samples = n_samples
        self.eps = eps
        self.max_update_norm = max_update_norm
        self.patience = patience
        self.generator = torch.Generator().manual_seed(seed)
        factory = optimizer_factory or (lambda ps: torch.optim.Adam(ps, lr=lr))
        self.optimizer = factory(self.params)
        self.forward_calls = 0
        self.backward_calls = 0

    def _set_grads(self, loss_fn):
        if self.direction == "backprop":
            self.optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(self.model)
            loss.backward()
            self.forward_calls += 1
            self.backward_calls += 1
        else:
            est, forwards = forward_gradient(
                self.model, self.names, lambda call: loss_fn(call), n_samples=self.n_samples,
                mode=self.forward_mode, eps=self.eps, generator=self.generator,
            )
            self.forward_calls += forwards
            for p, g in zip(self.params, est):
                p.grad = g.clone()

    def fit(self, train_loss_fn, val_loss_fn, *, max_steps=200):
        """訓練到 ``max_steps`` 或留出 loss 連續 ``patience`` 步沒有改善為止；最後還原到最佳狀態。

        ``train_loss_fn(f)`` 與 ``val_loss_fn(f)`` 的參數 f 可以是模型或函數式前向（兩者都可呼叫）。
        """
        with torch.no_grad():
            best = float(val_loss_fn(self.model))
        start = best
        best_state = [p.detach().clone() for p in self.params]
        since, history, stopped_at = 0, [], None
        for step in range(1, max_steps + 1):
            before = [p.detach().clone() for p in self.params]
            self._set_grads(train_loss_fn)
            self.optimizer.step()
            with torch.no_grad():
                # 平緩：限制單步位移範數
                delta = math.sqrt(sum(float((p - b).pow(2).sum()) for p, b in zip(self.params, before)))
                if delta > self.max_update_norm > 0:
                    factor = self.max_update_norm / delta
                    for p, b in zip(self.params, before):
                        p.copy_(b + (p - b) * factor)
                val = float(val_loss_fn(self.model))
            history.append(val)
            if val < best - 1e-7:
                best, since = val, 0
                best_state = [p.detach().clone() for p in self.params]
            else:
                since += 1
                if since >= self.patience:
                    stopped_at = step
                    break
        with torch.no_grad():
            for p, s in zip(self.params, best_state):
                p.copy_(s)
        return {"val_loss_start": start, "val_loss_best": best, "val_history": history,
                "early_stopped_at": stopped_at, "forward_calls": self.forward_calls,
                "backward_calls": self.backward_calls}


def make_low_rank_task(seed=0, *, d_in=32, hidden=64, d_out=16, true_rank=2, n_train=256, n_val=128, n_test=128):
    """合成任務：老師 = 學生的基礎權重 + 一個秩 ``true_rank`` 的增量。學生只能學低秩因子。

    回傳 ``(student_model, (x_train, y_train), (x_val, y_val), (x_test, y_test))``：
    train 用於梯度、val 只用於早停與挑選最佳狀態、test 是完全留出的評分資料。
    """
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    base = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, d_out))
    teacher = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, d_out))
    teacher.load_state_dict(base.state_dict())
    with torch.no_grad():
        for layer in (teacher[0], teacher[2]):
            out_f, in_f = layer.weight.shape
            u = torch.randn(out_f, true_rank, generator=gen)
            v = torch.randn(true_rank, in_f, generator=gen)
            layer.weight.add_(0.5 * (u @ v) / math.sqrt(in_f * true_rank))
    x_train = torch.randn(n_train, d_in, generator=gen)
    x_val = torch.randn(n_val, d_in, generator=gen)
    x_test = torch.randn(n_test, d_in, generator=gen)
    with torch.no_grad():
        y_train, y_val, y_test = teacher(x_train), teacher(x_val), teacher(x_test)
    return base, (x_train, y_train), (x_val, y_val), (x_test, y_test)
