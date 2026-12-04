"""代理模型序列式超參數搜尋與早停，對照隨機搜尋（藍圖第二章第 1 點後段「貝葉斯優化器 + 超參數搜索 + 早停」）。

做什麼：
- ``SurrogateSearch``：高斯過程代理（RBF 核，長度尺度以邊際似然在小網格上挑選），用期望改善量（EI）
  在隨機候選點中挑下一個試驗點；前 ``n_init`` 次是隨機點。
- ``RandomSearch``：同樣的搜尋空間、同樣的試驗次數，純隨機抽樣，作為對照。
- 兩種早停：
  1. 試驗內早停：每個試驗訓練小模型時，驗證集 loss 連續 ``train_patience`` 輪沒有改善就停；
  2. 搜尋層早停：最佳值連續 ``search_patience`` 次試驗沒有改善 ``min_delta`` 就停止整個搜尋。
- ``compare_search``：多個種子下，代理搜尋與隨機搜尋在相同試驗次數下的最佳值比較。

全部自己實作（numpy + scipy），不是橋接（已搜尋 research_rl，沒有高斯過程、期望改善量或貝葉斯最佳化的元件）。目標函數是在真實 PyTorch 小模型上訓練後的驗證集 loss（驗證集同時用於早停與挑選）；另有完全留出的 test 切分，只為最後選出的設定評分。
代理搜尋如果沒有比隨機搜尋好，``compare_search`` 會照實回報，不挑種子。
"""

import math

import numpy as np
import torch
from scipy.stats import norm


class SearchSpace:
    """連續搜尋空間：每一維是 ``(名稱, 下界, 上界)``，內部統一正規化到 [0, 1]。"""

    def __init__(self, dims):
        self.dims = list(dims)

    def __len__(self):
        return len(self.dims)

    def to_params(self, unit):
        return {name: lo + float(u) * (hi - lo) for (name, lo, hi), u in zip(self.dims, unit)}


def default_space():
    """預設空間：SGD 的 log10 學習率與動量。"""
    return SearchSpace([("log10_lr", -3.0, 0.5), ("momentum", 0.0, 0.99)])


def make_objective(seed=0, *, max_epochs=60, train_patience=5, n_train=192, n_val=96, n_test=96):
    """回傳目標函數 ``objective(params) -> (驗證集 loss, 資訊)``，以及 ``objective.test_score(params)``。

    任務：固定種子的合成非線性回歸（8 維輸入），模型是 8→16→1 的小 MLP（161 個參數），以全批次 SGD 訓練。
    資料切三份：train 給梯度；val 用於試驗內早停與搜尋挑選（所以 val 分數會偏樂觀）；
    test 完全不參與搜尋，只用 ``test_score`` 為最後選出的設定評分。
    """
    gen = torch.Generator().manual_seed(seed)
    total = n_train + n_val + n_test
    x = torch.randn(total, 8, generator=gen)
    w = torch.randn(8, 1, generator=gen)
    # 讓 x@w 的尺度落在 O(1)，避免目標高頻振盪到小 MLP 根本學不動（那樣整個搜尋空間都是平的）
    y = torch.sin(1.5 * (x @ w) / w.norm()) + 0.1 * torch.randn(total, 1, generator=gen)
    xt, yt = x[:n_train], y[:n_train]
    xv, yv = x[n_train:n_train + n_val], y[n_train:n_train + n_val]
    xs, ys = x[n_train + n_val:], y[n_train + n_val:]
    torch.manual_seed(seed)
    template = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    init_state = {k: v.clone() for k, v in template.state_dict().items()}

    def _train(params):
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
        model.load_state_dict(init_state)  # 每個試驗都從同一個初始化開始
        opt = torch.optim.SGD(model.parameters(), lr=10 ** params["log10_lr"], momentum=params["momentum"])
        best, best_state, since, epochs, stopped = math.inf, None, 0, 0, False
        for _ in range(max_epochs):
            epochs += 1
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xt), yt)
            loss.backward()
            opt.step()
            with torch.no_grad():
                val = float(torch.nn.functional.mse_loss(model(xv), yv))
            if not math.isfinite(val):
                stopped = True
                break
            if val < best - 1e-6:
                best, since = val, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                since += 1
                if since >= train_patience:
                    stopped = True
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        return model, best, {"epochs": epochs, "early_stopped": stopped}

    def objective(params):
        _, best, info = _train(params)
        # 發散的試驗給一個有限的懲罰值，避免 NaN 汙染代理模型
        value = best if math.isfinite(best) else 10.0
        return min(value, 10.0), info

    def test_score(params):
        model, best, _ = _train(params)
        if not math.isfinite(best):
            return 10.0
        with torch.no_grad():
            return min(float(torch.nn.functional.mse_loss(model(xs), ys)), 10.0)

    objective.test_score = test_score
    return objective


def _rbf(a, b, length):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return np.exp(-0.5 * d2 / length**2)


class _GaussianProcess:
    """零均值（對標準化後的 y）RBF 核高斯過程，長度尺度以對數邊際似然挑選。"""

    def __init__(self, noise=1e-4, lengths=(0.08, 0.15, 0.3, 0.6, 1.0)):
        self.noise = noise
        self.lengths = lengths

    def fit(self, x, y):
        self.x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu, self.sd = y.mean(), y.std() + 1e-12
        z = (y - self.mu) / self.sd
        best = None
        for length in self.lengths:
            k = _rbf(self.x, self.x, length) + self.noise * np.eye(len(z))
            try:
                chol = np.linalg.cholesky(k)
            except np.linalg.LinAlgError:
                continue
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, z))
            ll = -0.5 * z @ alpha - np.log(np.diag(chol)).sum()
            if best is None or ll > best[0]:
                best = (ll, length, chol, alpha)
        _, self.length, self.chol, self.alpha = best
        return self

    def predict(self, xs):
        ks = _rbf(np.asarray(xs, dtype=float), self.x, self.length)
        mean = ks @ self.alpha
        v = np.linalg.solve(self.chol, ks.T)
        var = np.clip(1.0 - (v**2).sum(0), 1e-12, None)
        return mean * self.sd + self.mu, np.sqrt(var) * self.sd


def _expected_improvement(mean, std, best, xi=0.01):
    # 最小化問題的 EI
    imp = best - mean - xi
    z = imp / std
    return imp * norm.cdf(z) + std * norm.pdf(z)


class _BaseSearch:
    def __init__(self, space, *, seed=0, search_patience=None, min_delta=1e-4):
        self.space = space
        self.rng = np.random.default_rng(seed)
        self.search_patience = search_patience
        self.min_delta = min_delta

    def _propose(self, xs, ys):
        raise NotImplementedError("子類別必須實作 _propose")

    def run(self, objective, trials):
        """執行最多 ``trials`` 次試驗，回傳歷程（每次試驗後的最佳值）與早停資訊。"""
        xs, ys, best_curve, infos = [], [], [], []
        best, since, stopped_at = math.inf, 0, None
        for t in range(trials):
            unit = self._propose(xs, ys)
            value, info = objective(self.space.to_params(unit))
            xs.append(unit)
            ys.append(value)
            infos.append(info)
            if value < best - self.min_delta:
                best, since = value, 0
            else:
                best = min(best, value)
                since += 1
            best_curve.append(best)
            if self.search_patience is not None and since >= self.search_patience:
                stopped_at = t + 1  # 第幾次試驗後停止（1 起算）
                break
        idx = int(np.argmin(ys))
        return {
            "best": float(best),
            "best_params": self.space.to_params(xs[idx]),
            "history": [float(v) for v in best_curve],
            "values": [float(v) for v in ys],
            "early_stopped_at": stopped_at,
            "trial_early_stops": int(sum(1 for i in infos if i.get("early_stopped"))),
            "trials_run": len(ys),
        }


class RandomSearch(_BaseSearch):
    """對照組：每次都從 [0,1]^d 均勻抽一個點。"""

    def _propose(self, xs, ys):
        return self.rng.random(len(self.space))


class SurrogateSearch(_BaseSearch):
    """高斯過程代理 + EI 的序列式搜尋。"""

    def __init__(self, space, *, seed=0, n_init=3, n_candidates=512, **kwargs):
        super().__init__(space, seed=seed, **kwargs)
        self.n_init = n_init
        self.n_candidates = n_candidates
        self.gp = _GaussianProcess()

    def _propose(self, xs, ys):
        if len(xs) < self.n_init:
            return self.rng.random(len(self.space))
        self.gp.fit(np.array(xs), np.array(ys))
        cands = self.rng.random((self.n_candidates, len(self.space)))
        mean, std = self.gp.predict(cands)
        ei = _expected_improvement(mean, std, min(ys))
        return cands[int(np.argmax(ei))]


def compare_search(*, trials=12, seeds=(0, 1, 2), space=None, search_patience=4):
    """多種子對照：代理搜尋 vs 隨機搜尋（相同試驗次數，不早停），另跑一次帶搜尋層早停的代理搜尋。

    每個種子使用同一個目標函數（同資料、同初始化）給兩種方法；兩者的亂數種子也相同，
    因此代理搜尋的前 ``n_init``=3 個隨機初始點與隨機搜尋的前 3 點完全相同。
    """
    space = space or default_space()
    sur, ran, sur_runs, ran_runs = [], [], [], []
    for s in seeds:
        objective = make_objective(seed=s)
        a = SurrogateSearch(space, seed=s).run(objective, trials)
        b = RandomSearch(space, seed=s).run(objective, trials)
        sur_runs.append(a)
        ran_runs.append(b)
        sur.append(a["history"])
        ran.append(b["history"])
    sur_test = [make_objective(seed=s).test_score(r["best_params"]) for s, r in zip(seeds, sur_runs)]
    ran_test = [make_objective(seed=s).test_score(r["best_params"]) for s, r in zip(seeds, ran_runs)]
    sur_mean = np.mean(sur, axis=0)
    ran_mean = np.mean(ran, axis=0)
    early = SurrogateSearch(space, seed=seeds[0], search_patience=search_patience).run(
        make_objective(seed=seeds[0]), trials)
    wins = sum(1 for a, b in zip(sur_runs, ran_runs) if a["best"] < b["best"])
    ties = sum(1 for a, b in zip(sur_runs, ran_runs) if a["best"] == b["best"])
    s_best, r_best = float(sur_mean[-1]), float(ran_mean[-1])
    if s_best < r_best:
        verdict = f"代理搜尋的平均最佳驗證 loss 較低（{s_best:.4f} vs {r_best:.4f}），{len(seeds)} 個種子中勝 {wins} 次"
    else:
        verdict = f"代理搜尋沒有比隨機搜尋好（{s_best:.4f} vs {r_best:.4f}），{len(seeds)} 個種子中勝 {wins} 次"
    return {
        "trials": trials,
        "seeds": list(seeds),
        "surrogate_best_mean": s_best,
        "random_best_mean": r_best,
        "surrogate_wins": wins,
        "ties": ties,
        "history": {"surrogate": [float(v) for v in sur_mean], "random": [float(v) for v in ran_mean]},
        "per_seed_best": {"surrogate": [r["best"] for r in sur_runs], "random": [r["best"] for r in ran_runs]},
        "test_of_selected": {"surrogate": sur_test, "random": ran_test,
                             "surrogate_mean": float(np.mean(sur_test)), "random_mean": float(np.mean(ran_test))},
        "score_split": "best 值與 history 是驗證集分數（也用於早停與挑選，偏樂觀）；test_of_selected 是完全留出的 test 分數",
        "shared_initial_points": 3,
        "early_stopped_at": early["early_stopped_at"],
        "early_stop_full_budget_best": sur_runs[0]["best"],
        "early_stop_patience": search_patience,
        "early_stop_best": early["best"],
        "trial_early_stops": {"surrogate": sum(r["trial_early_stops"] for r in sur_runs),
                              "random": sum(r["trial_early_stops"] for r in ran_runs)},
        "note": verdict + ("；指標是驗證集 MSE（同時用於挑選），選出設定在留出 test 上："
                          f"代理 {np.mean(sur_test):.4f} vs 隨機 {np.mean(ran_test):.4f}。"
                          "兩方法前 3 個試驗點相同（代理的隨機初始點與隨機搜尋共用亂數種子）。"
                          "目標函數為 8→16→1 小 MLP、SGD 訓練最多 60 輪。"),
    }
