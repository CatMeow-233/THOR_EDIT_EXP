"""五專家多標籤軟路由器（藍圖第四章第 2 點「多標籤軟激活，防單標籤搶奪」）。

做什麼：
- 專家固定為 ``寫作、寫詩、中文、英文、翻譯``，分成兩條軸：
  語言軸 = {中文, 英文}；任務軸 = {寫作, 寫詩, 翻譯}。
- ``MultiLabelSoftRouter``：每個專家各自一個 sigmoid 強度（互相獨立，多標籤），可以同時啟動
  「中文 + 寫詩」這種跨軸組合；以二元交叉熵訓練。
- ``SingleLabelRouter``（對照組）：互斥的 softmax 單標籤路由，以「任務優先」的單一標籤訓練
  （例：中文寫的詩只標「寫詩」）。在交叉樣本上，語言軸專家會被訓練成被壓低，拿不到訊號。
  它的網路本體橋接既有的 ``research_rl.tlc_rote_sparc.rote_router.RoteRouter``
  （``include_reject=False``：特徵正規化 → tanh 隱藏層 → softmax，機率總和為 1）。
- ``combine_experts``：用路由強度把多個專家輸出加權合成（強度總和小於 1 時不放大）。
- ``run_router_experiment``：合成資料上訓練兩種路由器，並在留出的交叉樣本上算對照指標。

資料是合成的：每個專家一個隨機原型向量，樣本特徵 = 該樣本所有啟動專家原型之和 + 高斯雜訊。
這不是文字資料，只是用來展示「多標籤 vs 互斥單標籤」在跨軸樣本上的結構差異。
需求用語 → 實際符號：
- 「互斥單標籤路由（對照）」→ 橋接 ``research_rl.tlc_rote_sparc.rote_router.RoteRouter``（既有的 softmax 軟路由，
  機率互斥加總為 1）。
- 「多標籤軟路由」→ 自己實作的 ``MultiLabelSoftRouter``。已查過 ``research_rl``：``RoteRouter`` 是 softmax（互斥），
  ``research_rl.models.efficient_ffn.CrestMarginExpertRouter`` 是每個 token 選一個專家（硬選擇），
  兩者都不能讓多個專家同時獨立啟動，所以多標籤版本不是橋接。
"""

import torch
from torch import nn

from ._bridge import bridge

SINGLE_LABEL_SYMBOL = "research_rl.tlc_rote_sparc.rote_router.RoteRouter"

EXPERTS = ["寫作", "寫詩", "中文", "英文", "翻譯"]
LANGUAGE_AXIS = (2, 3)
TASK_AXIS = (0, 1, 4)

# 樣本組合（多標籤）：跨軸組合 + 只有語言軸的樣本
COMBOS = [
    ("中文+寫作", (2, 0)),
    ("中文+寫詩", (2, 1)),
    ("英文+寫作", (3, 0)),
    ("英文+寫詩", (3, 1)),
    ("中文+英文+翻譯", (2, 3, 4)),
    ("中文", (2,)),
    ("英文", (3,)),
]


def single_label_of(active):
    """互斥單標籤的標法：任務軸優先（有任務就標任務，否則標語言）。"""
    for idx in TASK_AXIS:
        if idx in active:
            return idx
    return active[0]


class MultiLabelSoftRouter(nn.Module):
    """多標籤軟路由：輸出 5 個獨立的 sigmoid 強度。"""

    def __init__(self, d_in, hidden=32, n_experts=len(EXPERTS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, n_experts))

    def logits(self, x):
        return self.net(x)

    def forward(self, x):
        return torch.sigmoid(self.logits(x))

    def loss(self, x, target_multi_hot):
        return nn.functional.binary_cross_entropy_with_logits(self.logits(x), target_multi_hot)

    def active_experts(self, x, threshold=0.5):
        """回傳每個樣本被啟動（強度 ≥ threshold）的專家名稱列表。"""
        strengths = self(x)
        return [[EXPERTS[i] for i in range(len(EXPERTS)) if row[i] >= threshold] for row in strengths]


class SingleLabelRouter(nn.Module):
    """互斥單標籤路由（對照組）：本體是橋接的 ``RoteRouter``，softmax 機率總和為 1。"""

    def __init__(self, d_in, hidden=32, n_experts=len(EXPERTS), seed=0):
        super().__init__()
        rote_router = bridge("research_rl.tlc_rote_sparc.rote_router", "RoteRouter")
        self.net = rote_router(d_in, n_experts, hidden, seed=seed, include_reject=False)

    def logits(self, x):
        return self.net.logits(x)

    def forward(self, x):
        return self.net(x)

    def loss(self, x, label_index):
        return nn.functional.cross_entropy(self.logits(x), label_index)


def combine_experts(expert_outputs, strengths):
    """依路由強度加權合成專家輸出。

    ``expert_outputs``：形狀 (專家數, 批次, 維度)；``strengths``：形狀 (批次, 專家數)。
    以 max(1, 強度總和) 正規化，所以多個專家同時全開時不會把輸出放大。
    """
    weights = strengths / strengths.sum(-1, keepdim=True).clamp_min(1.0)
    return torch.einsum("be,ebd->bd", weights, expert_outputs)


def make_router_data(seed=0, *, d_in=24, n_per_combo=60, noise=0.6):
    """合成資料：回傳 (特徵, multi-hot 目標, 單標籤索引, 組合名稱列表)。"""
    gen = torch.Generator().manual_seed(seed)
    prototypes = torch.randn(len(EXPERTS), d_in, generator=gen)
    feats, targets, singles, names = [], [], [], []
    for name, active in COMBOS:
        for _ in range(n_per_combo):
            vec = prototypes[list(active)].sum(0) + noise * torch.randn(d_in, generator=gen)
            target = torch.zeros(len(EXPERTS))
            target[list(active)] = 1.0
            feats.append(vec)
            targets.append(target)
            singles.append(single_label_of(active))
            names.append(name)
    perm = torch.randperm(len(feats), generator=gen)
    x = torch.stack(feats)[perm]
    y = torch.stack(targets)[perm]
    s = torch.tensor(singles)[perm]
    n = [names[i] for i in perm.tolist()]
    return x, y, s, n


def _train(model, loss_fn, steps, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
    return float(loss.detach())


def axis_hit_rate(strengths, targets, crossed_mask, threshold=0.5):
    """交叉樣本上「每個目標專家強度都 ≥ threshold」的比例（兩軸都拿到訊號）。"""
    hit = ((strengths >= threshold) | (targets == 0)).all(-1)
    return float(hit[crossed_mask].float().mean())


def language_logit_push(soft, single, x, y, single_labels):
    """在訓練用的交叉樣本上，量測損失對「目標語言專家 logit」的負梯度平均值。

    正值 = 訓練訊號把該語言專家往上推（拿得到訊號）；負值 = 被往下壓（訊號被任務專家搶走）。
    """
    lang_on = y[:, list(LANGUAGE_AXIS)].sum(-1) > 0
    task_on = y[:, list(TASK_AXIS)].sum(-1) > 0
    crossed = lang_on & task_on
    mask = (y[:, list(LANGUAGE_AXIS)] > 0) & crossed[:, None]
    out = {}
    for name, logits, loss_fn in (
        ("soft", soft.logits(x), lambda z: nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum")),
        ("single_label", single.logits(x), lambda z: nn.functional.cross_entropy(z, single_labels, reduction="sum")),
    ):
        logits = logits.detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(loss_fn(logits), logits)
        out[name] = float((-grad[:, list(LANGUAGE_AXIS)])[mask].mean())
    return out


def run_router_experiment(seed=0, *, steps=300, lr=1e-2, train_frac=2 / 3):
    """訓練多標籤軟路由與互斥單標籤路由，在留出的交叉樣本上比較。"""
    x, y, s, names = make_router_data(seed)
    n_train = int(len(x) * train_frac)
    xt, yt, st = x[:n_train], y[:n_train], s[:n_train]
    xv, yv, nv = x[n_train:], y[n_train:], names[n_train:]
    torch.manual_seed(seed)
    soft = MultiLabelSoftRouter(x.shape[1])
    single = SingleLabelRouter(x.shape[1], seed=seed)
    push = language_logit_push(soft, single, xt, yt, st)  # 初始化時量一次訓練訊號方向
    soft_loss = _train(soft, lambda: soft.loss(xt, yt), steps, lr)
    single_loss = _train(single, lambda: single.loss(xt, st), steps, lr)
    with torch.no_grad():
        ps, pm = soft(xv), single(xv)
    lang_on = yv[:, list(LANGUAGE_AXIS)].sum(-1) > 0
    task_on = yv[:, list(TASK_AXIS)].sum(-1) > 0
    crossed = lang_on & task_on  # 同時有語言軸與任務軸標籤的留出樣本

    def lang_strength(p):
        # 交叉樣本上，被標為目標的語言軸專家的平均強度
        mask = yv[:, list(LANGUAGE_AXIS)] > 0
        vals = p[:, list(LANGUAGE_AXIS)][mask & crossed[:, None]]
        return float(vals.mean())

    samples = []
    seen = set()
    for i, name in enumerate(nv):
        if name in seen:
            continue
        seen.add(name)
        samples.append({
            "label": name,
            "target": [int(v) for v in yv[i].tolist()],
            "soft": [round(float(v), 4) for v in ps[i]],
            "single_label": [round(float(v), 4) for v in pm[i]],
        })
    soft_hit = axis_hit_rate(ps, yv, crossed)
    single_hit = axis_hit_rate(pm, yv, crossed)
    return {
        "experts": list(EXPERTS),
        "samples": samples,
        "control": {
            "metric_name": "留出交叉樣本中，所有目標專家強度皆 ≥ 0.5 的比例（兩軸都拿到訊號）",
            "soft": soft_hit,
            "single_label": single_hit,
            "language_axis_mean_strength": {"soft": lang_strength(ps), "single_label": lang_strength(pm)},
            "crossed_heldout_samples": int(crossed.sum()),
            "single_label_symbol": SINGLE_LABEL_SYMBOL,
            "language_logit_push_at_init": push,
            "note": ("互斥單標籤以任務優先標註，交叉樣本上語言軸專家被訓練成壓低；"
                     "softmax 機率總和為 1，兩個以上專家在結構上無法同時 ≥ 0.5。"
                     "這是結構性差異的示範，合成特徵、單一種子的數字不代表真實文字資料上的效果。"),
        },
        "train_loss": {"soft": soft_loss, "single_label": single_loss},
        "scale": {"train": n_train, "heldout": len(xv), "features": int(x.shape[1]),
                  "router_params": int(sum(p.numel() for p in soft.parameters()))},
    }
