"""橋接 Sep-CMA-ES 黑箱合併與 CW-NSR 負面結果強化學習（藍圖第四章第 3 點軌道 ②「物理折回單稠密模型」）。

需求用語 → 實際符號（橋接，只匯入元件，不呼叫 ``runner``、``run_arm``、``run_arms`` 或任何寫 ``runs/`` 的函式）：

- 「Sep-CMA-ES 黑箱合併」→ ``research_rl.blackbox_tlc_nsr.merge_search.SepCMAES``（對角共變異 CMA-ES：
  正權重重組、對角 rank-one / rank-mu 更新、CSA 步長控制）。
- 「CW-NSR / W-REINFORCE 負面結果 RL」→ ``research_rl.blackbox_tlc_nsr.negative_rl.signed_advantages``
  （arm ``"w_reinforce_cw_nsr"``：答對給 +0.1，答錯給 −(1 + 2·置信度)，格式錯再 ×2）與
  ``negative_rl.ARMS``；群組基準優勢用 ``research_rl.blackbox_tlc_nsr.rl_audit.group_advantages``；
  PPO 截斷目標用 ``rl_audit.production_kernels()`` 回傳的 veRL ``compute_policy_loss``
  （它以唯讀方式讀取本專案 ``verl/`` 的原始定義）。

本模組自己實作的部分（不是橋接）：
- 小型張量合併問題：兩個「專家」各自由基礎線性模型微調出權重增量，Sep-CMA-ES 搜尋分塊合併係數。
  原版的 ``FailureFeedback`` 負面排斥依賴 Qwen 任務的逐題失敗紀錄，這裡沒有使用。
- 小型策略問題：線性情境賭局（contextual bandit），每個提示抽 ``draws`` 個答案，驗證器判對錯；
  原版的 ``run_arm`` 綁定 Qwen 執行環境與 LoRA 折回，這裡改成在小線性策略上直接更新。
"""

import math

import numpy as np
import torch

from ._bridge import bridge

SEP_CMA_SYMBOL = "research_rl.blackbox_tlc_nsr.merge_search.SepCMAES"
CW_NSR_SYMBOL = "research_rl.blackbox_tlc_nsr.negative_rl.signed_advantages"


# ---------------------------------------------------------------------------
# Sep-CMA-ES 黑箱合併
# ---------------------------------------------------------------------------

def make_merge_problem(seed=0, *, d_in=16, d_out=8, blocks=4, n_dev=128, n_test=128, finetune_steps=40):
    """建立兩專家合併問題。

    - 基礎模型：隨機線性層 W0（d_out×d_in）。
    - 專家 A／B：各自在自己的任務資料上，從 W0 出發做 ``finetune_steps`` 步梯度下降得到 ΔA、ΔB。
      兩個任務的輸入分佈不同（不同子空間），目標映射也不同，所以單純平均會互相干擾。
    - 合併：W = W0 + Σ_k c_{A,k} ΔA[第 k 列塊] + c_{B,k} ΔB[第 k 列塊]，共 2×blocks 個係數。
    回傳 dict，含 ``loss(coefs, split)``，split ∈ {"dev", "test"}；dev 給搜尋用，test 是留出評分。
    """
    gen = torch.Generator().manual_seed(seed)
    w0 = torch.randn(d_out, d_in, generator=gen) / math.sqrt(d_in)
    tasks = {}
    for name in ("a", "b"):
        basis = torch.linalg.qr(torch.randn(d_in, d_in // 2, generator=gen))[0]  # 該任務的輸入子空間
        target = w0 + torch.randn(d_out, d_in, generator=gen) / math.sqrt(d_in)

        def sample(n, basis=basis):
            return torch.randn(n, d_in // 2, generator=gen) @ basis.T + 0.1 * torch.randn(n, d_in, generator=gen)

        x_train, x_dev, x_test = sample(256), sample(n_dev), sample(n_test)
        tasks[name] = {
            "target": target,
            "train": (x_train, x_train @ target.T),
            "dev": (x_dev, x_dev @ target.T),
            "test": (x_test, x_test @ target.T),
        }
    deltas = {}
    for name, task in tasks.items():
        w = w0.clone().requires_grad_(True)
        opt = torch.optim.SGD([w], lr=0.1)
        x, y = task["train"]
        for _ in range(finetune_steps):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(x @ w.T, y).backward()
            opt.step()
        deltas[name] = (w.detach() - w0)
    rows = torch.arange(d_out).chunk(blocks)

    def merged_weight(coefs):
        c = torch.as_tensor(np.asarray(coefs, dtype=np.float32))
        w = w0.clone()
        for k, idx in enumerate(rows):
            w[idx] += c[k] * deltas["a"][idx] + c[blocks + k] * deltas["b"][idx]
        return w

    def loss(coefs, split="dev"):
        w = merged_weight(coefs)
        total = 0.0
        for task in tasks.values():
            x, y = task[split]
            total += float(torch.nn.functional.mse_loss(x @ w.T, y))
        return total / len(tasks)

    return {"dim": 2 * blocks, "loss": loss, "merged_weight": merged_weight,
            "params": int(w0.numel()), "blocks": blocks}


def run_sep_cma_merge(seed=0, *, generations=30, population=12, sigma=0.5):
    """用橋接的 ``SepCMAES`` 在 dev 上搜尋合併係數，回報 dev 與留出 test 的 loss。"""
    sep_cma = bridge("research_rl.blackbox_tlc_nsr.merge_search", "SepCMAES")
    problem = make_merge_problem(seed)
    dim = problem["dim"]
    es = sep_cma(dim, population, sigma)  # 初始均值為 0 向量 = 只用基礎模型
    rng = np.random.default_rng(seed)
    shift = np.zeros(dim)
    initial = es.mean.copy()
    curve = []
    evaluations = 0
    for _ in range(generations):
        noise = rng.standard_normal((population, dim))
        pop = es.sample(noise, shift)
        fitness = np.array([problem["loss"](row, "dev") for row in pop])
        evaluations += population
        order = np.argsort(fitness)
        es.update(pop, order)
        curve.append(float(problem["loss"](es.mean, "dev")))
    final = es.mean.copy()
    ones = np.ones(dim)
    half = np.full(dim, 0.5)
    return {
        "symbol": SEP_CMA_SYMBOL,
        "bridged": True,
        "dim": dim,
        "generations": generations,
        "population": population,
        "evaluations": evaluations,
        "loss_initial": problem["loss"](initial, "dev"),
        "loss_final": problem["loss"](final, "dev"),
        "test_loss_initial": problem["loss"](initial, "test"),
        "test_loss_final": problem["loss"](final, "test"),
        "test_loss_task_arithmetic": problem["loss"](ones, "test"),
        "test_loss_uniform_average": problem["loss"](half, "test"),
        "dev_curve": curve,
        "final_coefficients": [float(v) for v in final],
        "final_sigma": float(es.sigma),
        "base_params": problem["params"],
    }


# ---------------------------------------------------------------------------
# CW-NSR 負面結果 RL
# ---------------------------------------------------------------------------

def _bandit(seed, *, d=12, k=6, n_train=96, n_test=96):
    """線性情境賭局：正確答案 = argmax(隱藏映射)；答案 k-1 是「格式錯誤」，永遠不是正解。"""
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(d, k - 1, generator=gen)
    x = torch.randn(n_train + n_test, d, generator=gen)
    answer = (x @ hidden).argmax(-1)
    return (x[:n_train], answer[:n_train]), (x[n_train:], answer[n_train:]), gen


def _accuracy(policy, x, y):
    with torch.no_grad():
        return float((policy(x).argmax(-1) == y).float().mean())


def run_cw_nsr(seed=0, *, steps=30, batch=16, draws=4, lr=0.05, sft_steps=8, clip_epsilon=0.2, arms=None):
    """在小線性策略上比較 negative_rl 的各個 arm（相同 rollout 數、相同更新次數）。

    流程：先用少量監督步做出一個「stage1」策略（準確率不高），再以每個 arm 的帶號優勢做 PPO 截斷更新。
    驗證器只在抽樣後判斷對錯；置信度 = 舊策略對所抽答案的機率（不回傳梯度）。
    指標是留出提示上的貪婪準確率與格式錯誤率。
    """
    arms_all = bridge("research_rl.blackbox_tlc_nsr.negative_rl", "ARMS")
    signed = bridge("research_rl.blackbox_tlc_nsr.negative_rl", "signed_advantages")
    group_adv = bridge("research_rl.blackbox_tlc_nsr.rl_audit", "group_advantages")
    kernels = bridge("research_rl.blackbox_tlc_nsr.rl_audit", "production_kernels")
    core, _ = kernels()
    arms = tuple(arms or arms_all)
    (xt, yt), (xv, yv), gen = _bandit(seed)
    k = 6
    torch.manual_seed(seed)
    stage1 = torch.nn.Linear(xt.shape[1], k)
    opt = torch.optim.SGD(stage1.parameters(), lr=0.1)
    for _ in range(sft_steps):  # 少量監督預訓練，刻意停在半生不熟
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(stage1(xt[:32]), yt[:32]).backward()
        opt.step()
    start_state = {n: v.clone() for n, v in stage1.state_dict().items()}
    results = {}
    for arm in arms:
        policy = torch.nn.Linear(xt.shape[1], k)
        policy.load_state_dict(start_state)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
        arm_gen = torch.Generator().manual_seed(seed * 7919 + 1)  # 各 arm 用同一串提示與抽樣亂數
        reward_curve = []
        for _ in range(steps if arm != "stage1_only" else 0):
            idx = torch.randint(0, len(xt), (batch,), generator=arm_gen)
            prompts = xt[idx].repeat_interleave(draws, 0)
            truth = yt[idx].repeat_interleave(draws, 0)
            with torch.no_grad():
                old_logp_all = torch.log_softmax(policy(prompts), -1)
                actions = torch.multinomial(old_logp_all.exp(), 1, generator=arm_gen)[:, 0]
            old_logp = old_logp_all.gather(1, actions[:, None])
            rewards = (actions == truth).float()  # 驗證器：只在生成後判對錯
            format_ok = actions != (k - 1)
            confidence = old_logp[:, 0].exp()
            grpo, _ = group_adv(rewards, draws)
            adv = signed(arm, rewards, grpo, confidence, format_ok).float()
            logp = torch.log_softmax(policy(prompts), -1).gather(1, actions[:, None])
            pg_loss, *_ = core.compute_policy_loss(
                old_logp, logp, adv[:, None], torch.ones_like(logp), clip_epsilon,
                clip_ratio_c=math.inf, loss_agg_mode="token-mean",
            )
            optimizer.zero_grad(set_to_none=True)
            pg_loss.backward()
            optimizer.step()
            reward_curve.append(float(rewards.mean()))
        with torch.no_grad():
            pred = policy(xv).argmax(-1)
        results[arm] = {
            "heldout_accuracy": float((pred == yv).float().mean()),
            "heldout_format_error_rate": float((pred == k - 1).float().mean()),
            "train_reward_mean_last5": float(np.mean(reward_curve[-5:])) if reward_curve else None,
        }
    return results


def run_cw_nsr_seeds(seeds=(0, 1, 2), **kwargs):
    """多種子執行並彙整（平均留出準確率），不挑種子。"""
    per_seed = [run_cw_nsr(s, **kwargs) for s in seeds]
    arms = list(per_seed[0])
    mean_acc = {arm: float(np.mean([r[arm]["heldout_accuracy"] for r in per_seed])) for arm in arms}
    std_acc = {arm: float(np.std([r[arm]["heldout_accuracy"] for r in per_seed])) for arm in arms}
    mean_fmt = {arm: float(np.mean([r[arm]["heldout_format_error_rate"] for r in per_seed])) for arm in arms}
    cw, grpo = mean_acc.get("w_reinforce_cw_nsr"), mean_acc.get("standard_grpo")
    if cw is not None and grpo is not None:
        rel = "高於" if cw > grpo else ("等於" if cw == grpo else "低於")
        verdict = f"CW-NSR 平均留出準確率 {cw:.3f}，{rel}標準 GRPO 的 {grpo:.3f}"
    else:
        verdict = "未同時執行 CW-NSR 與標準 GRPO"
    return {
        "symbol": CW_NSR_SYMBOL,
        "bridged": True,
        "seeds": list(seeds),
        "metrics": {"heldout_accuracy_mean": mean_acc, "heldout_accuracy_std": std_acc, "heldout_format_error_rate_mean": mean_fmt,
                    "per_seed": per_seed},
        "note": (verdict + f"（{len(seeds)} 個種子；線性策略 6 個答案、96 個訓練提示、96 個留出提示；"
                 "優勢與 PPO 截斷損失來自橋接元件，策略與任務是本模組的小型替身）"),
    }
