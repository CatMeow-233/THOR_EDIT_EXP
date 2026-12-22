# 2026 前沿方法：选了什么、为什么、怎么用、哪里不可信

本页记录 2026 年 12 月的一次文献调研，以及据此加入 ResearchRL 的内容。调研从 9 个方向各自检索，得到 41 张方法卡片，逐张对照原文核查；再由三个独立评审按「证据强度、对本仓库的用处、能否在 CPU 上验证」排序，选出 11 个工作包，外加一个修复包。

**先读这三条：**

1. **所有新功能默认关闭，但缺陷修复会改变一部分旧结果。** 不受修复影响的 14 组默认配置（GRPO、RLOO、SFT，各训练 4 步）与旧版逐位相同。会变的有：`MathVerifier` 的 `####` 规则（训练奖励和评测分数都会变）、`prefix_match_scorer`、`greedy_generate` 的停止位置；另外，一些以前静默通过的错误输入现在会报错。**旧版得到的分数不能与新版直接比较，请用同一版本重新评测**，详见「缺陷修复」。
2. **没有任何一项在 GPU 或真实模型上测过（NOT_TESTED）。** 测试只证明公式和接线正确，不证明模型质量提升。论文里的收益只是待验证的假设。
3. **先装测量层，再谈训练方法。** 三个评审的一致结论是：这个仓库目前最缺的不是新算法，而是能分辨「真提升」和「种子噪声」的工具。

## 一览

| 问题 | 工具 | 位置 | 主要论文 |
|---|---|---|---|
| 把「种子 × 题目」当独立样本 | `crossed_paired_test`、`PrimaryFamily`、`tost` | `research_rl.evaluation.inference` | [2506.20749](https://arxiv.org/abs/2506.20749)、[2610.23700](https://arxiv.org/abs/2610.23700) |
| 用逐点误差棒解读整条 pass@k 曲线 | `paired_passk_band` | `research_rl.evaluation.passk` | [2609.22547](https://arxiv.org/abs/2609.22547) |
| 标签可由编号、模板等线索猜出 | `audit_dataset`、`group_disjoint_split` | `research_rl.evaluation.leakage` | [2610.17747](https://arxiv.org/abs/2610.17747) |
| 「没测到退化」被当成「没有退化」 | `retention_gate`、`recipe_gate` | `research_rl.evaluation.retention_gate` | [2609.13714](https://arxiv.org/abs/2609.13714)、[2612.17256](https://arxiv.org/abs/2612.17256) |
| 选择集上的分数被当成结果 | `SelectionLedger` | `research_rl.evaluation.selection` | [2610.09239](https://arxiv.org/abs/2610.09239)、[2612.35155](https://arxiv.org/abs/2612.35155) |
| 按步数比较，藏起辅助生成的算力 | `track_compute`、`control_checklist` | `research_rl.frontier.compute_budget` | [2611.13560](https://arxiv.org/abs/2611.13560) |
| 不知道一条优势规则在优化什么 | `audit_rule`、`audit_trainer` | `research_rl.frontier.objective_audit` | [2612.14065](https://arxiv.org/abs/2612.14065) |
| 又短又错的回答拿到正优势 | `AnchorGate` | `research_rl.frontier.reward_transforms` | [2610.21404](https://arxiv.org/abs/2610.21404) |
| 奖励依赖整组时，组均值基线有偏 | `MaxAtKShaper`、`TeamCreditShaper` | `research_rl.frontier.set_credit` | [2606.06080](https://arxiv.org/abs/2606.06080)、[2611.02404](https://arxiv.org/abs/2611.02404) |
| bf16 autocast 舍掉小更新 | `ServedLagCallback`、`ServedDitherCallback` | `research_rl.frontier.served_policy` | [2610.41073](https://arxiv.org/abs/2610.41073)、[2611.39082](https://arxiv.org/abs/2611.39082) |
| 负权重教师被静默丢弃 | `TeacherEnsemble.delta` / `endpoint` / `extrapolated` | `research_rl.trainers.multi_teacher` | [2610.10460](https://arxiv.org/abs/2610.10460) |

训练侧的 5 个模块放在单独的 `research_rl/frontier/` 包里：封存实验的完整性守卫 `locked_77_sources` 要求 `core`、`optim`、`rewards`、`trainers` 等目录的源文件总数不变。这里没有改守卫。

## 一次完整的比较应该怎么做

`examples/frontier_comparison_tiny.py` 在 CPU 微型模型上演示完整流程，空闲机器上约 1 分钟：

```bash
python examples/frontier_comparison_tiny.py --output-dir /tmp/frontier_demo
```

顺序是：训练前查泄漏 → 算清每条优势规则的隐含目标 → 各实验臂用相同种子、相同生成 token 预算训练 → 加学习率对照并列出缺少的对照 → 只检验事先声明的那一个对比。

默认设置的一次运行里，`max_at_2` 比 `grpo` 低 2.8 个百分点。只看这几个检查点（`item_level`）时 p ≈ 8e-5，看上去非常「显著」；对训练方法的结论（`crossed`）是 p = 0.055，按事先定好的 0.05 水平不能下结论。两者的差别就是这套工具存在的理由。

同一次运行的等价检验（边界 5 个百分点）给出 `equivalent`。引用这类结论前，先看 `mean_score.untrained`：把 `--budget` 调小，两个臂几乎没有训练，也会得到 `equivalent`，但那没有意义。

## 对仓库已有结论的影响

这些已封存的结果没有改动，引用时请加上说明：

- **合并 p 值不能支持方法结论。** C1 把 3 个种子的题目拼在一起检验。影响最大的是 TLC-Assemble 对 BiC 的总准确率：合并检验 p ≈ 4e-7；按种子检验，逐种子差异 0 / 0.055 / 0.035，p ≈ 0.20，不能说 TLC-Assemble 优于 BiC。TLC-Assemble 和 TLC-Fold 的其余 9 个总准确率对比差异大得多，种子层面 p 为 0.0015–0.037（未做多重比较校正），但同样受下一条影响。
- **`datasets_400` 有编号泄漏。** 提示里印着编号，除 `train_B` 外，类别都按编号 `% 8` 轮换。用 `train_A` 拟合的编号查表在 `test_A` 上是 100%；用 `cal_B` 拟合的在 `test_B` 上也是 100%，用 `train_B` 拟合的只有 38%。`test_AB` 的前后两半各自也按编号轮换。所以领域 A 的捷径可以直接从训练数据学到，领域 B 只能经由校准集学到；相关分数不能区分「会推理」和「读编号」。需要新版数据集，让标签与编号无关。
- **修复前后的分数不可直接比较。** 用 `MathVerifier` 或 `prefix_match_scorer` 得到的旧分数，应先用新版重新评测。
- **`docs/research_rl/README.md` 说 HF 的 bf16 autocast「不受影响」，这不准确。** fp32 权重确实在更新，但采样和求梯度用的是舍入后的 bf16 权重，会滞后，见下文。那一页是封存实验的固定语料，所以没有直接修改。

## 建议的第一个 GPU 实验

先不测新方法：用普通 GRPO 跑两个学习率，每个至少 5 个种子，同一生成 token 预算；两张卡各跑独立的种子。它给出两个数：每个臂的种子间标准差，以及同种子配对差的标准差。

如果目标是证明两种方法**等价**，用它们估计需要的种子数：

```python
sd = pilot_sd_upper_bound(sd_of_paired_differences, df=n_seeds - 1)
tost_required_runs(sd=sd, margin=0.05).n_recommended   # design="paired" 是默认值，要填配对差的标准差
# 只有单臂标准差时，必须写 design="independent"
```

这不是**检出提升**所需的种子数，后者取决于种子噪声。在一组噪声较大的模拟里（logit 种子标准差约 0.4，并带题目与方法的交互，400 题），真实提升 10 个百分点时 3 / 5 / 8 个种子的检出率约为 14% / 44% / 73%；噪声减半时约为 22% / 59% / 89%。所以要先测噪声。

## 看过但没有做的

以下只列一部分。

| 方向 | 没做的原因 |
|---|---|
| 模式均衡的经验回放 | 本仓库的验证器大多只看最终答案，每题只有一种「模式」，用了也不起作用；另一项设置不同的工作发现，不加门控的回放在小模型上降低 pass@1 |
| Thompson 分箱课程 | 只有 2 个种子，提升约 1 个百分点，并随训练消退 |
| ConCal 逐轮归因 | 在论文自己的对照里，与简单收缩几乎没有差别 |
| TRIAL 中断恢复训练 | 只有一个种子；当前的玩具环境也无法体现 |
| 对比提示 shaper | 没有报告种子和区间，基线的 KL 系数不同 |
| 前缀留一控制变量 | 只有推导，没有语言模型实验 |
| 采样器锚定的离策略损失 | 默认设置下不起作用；独立结果称降低学习率效果相同 |
| 低通预算审计 | 只有一篇预印本、两个环境；更强的验证器若漏判，会变成主动惩罚 |

值得以后再看：James-Stein 留一基线、可预测的逐题基线、遗忘量的交叉拟合估计、特权上下文安慰剂对照、分域路由的多教师蒸馏、熵账本、难度标签可靠性、验证器与真值差距报告、Pass@(K,T)、检查点接力评测、回答内熵信用、工具调用信用。

---

## 测量工具

### 统计推断：种子 × 题目交叉检验、Holm、等价检验与所需运行数

模块：`research_rl/evaluation/inference.py`。新代码比较两个训练臂时，p 值、Holm 校正和 TOST 都应从这里导入。`c1_advisor_baselines`、`opd_rl_fusion` 里旧的合并 McNemar 函数还在，但不能用来支持方法层面的结论。

**问题**：S 个训练种子在同一批 I 道题上评测，得到的 S×I 个结果并不独立。把它们拼成一列做 McNemar、Wilson 或 bootstrap，会把种子噪声当成证据。测试中的模拟（真实差异为 0，3 个种子，400 题，logit 种子标准差 0.2）里，合并 McNemar 的误报率超过 35%（卡片复算约 50%），交叉检验不超过 6%。

**方法**
- 交叉检验：[arXiv 2506.20749v2](https://arxiv.org/abs/2506.20749) 的 `Vu = V1 + V2 - V12`，标准误取几个分量的最大值。自由度修正、双中心化的 `V12`、`V12` 下限，以及标准误为 0 时返回 `p=None`，都是我们的有限样本改动，不属于论文。
- 模板或题组大小不等：`V2` 用 [arXiv 2205.03285v1](https://arxiv.org/abs/2205.03285) 推荐的聚类 jackknife（CV3）。自由度按有效簇数 `C_eff = I² / Σ n_c²` 计算，交叉检验用 `min(S, C_eff) - 1`；这一步是我们的启发式做法，只经过模拟检查。`C_eff < 2`（例如一个模板占 71% 以上的题）时，交叉行和题目行返回 `not_estimable`。
- 结果总是给出三行，必须一起读：
  - `crossed`：对训练方法的结论，推广到新种子和新题；
  - `seed_level`：conditional on this test set；
  - `item_level`：conditional on these checkpoints。
- 只有 1 个种子时，只有 `item_level` 可估计，不会给出方法层面的 p 值。
- 等价检验与运行数：[arXiv 2610.23700v1](https://arxiv.org/abs/2610.23700) 的 Welch TOST、shifted-t 设计公式和精确功效积分。同种子配对的运行数公式、在交叉标准误上做 TOST，是我们的扩展。
- `PrimaryFamily`：训练前声明少量主要对比，事后不能增删。其余对比只算探索性结果，不标显著。

**用法**（已实际运行；`evaluate` 是占位模拟，请换成真实评测）

```python
import numpy as np
from research_rl.evaluation.inference import (
    ItemOutcomes, PrimaryFamily, crossed_paired_test,
    pilot_sd_upper_bound, tost, tost_power, tost_required_runs)

rng = np.random.default_rng(0)
item = rng.normal(0, 0.5, 400)

def evaluate(arm, shift):                          # 每个 (seed, item) 一条记录
    for seed in range(5):
        p = 1 / (1 + np.exp(-(item + shift + rng.normal(0, 0.2))))
        for i, ok in enumerate(rng.random(400) < p):
            yield {"arm": arm, "seed": seed, "item_id": f"q{i}",
                   "cluster_id": f"template{i // 4}", "score": float(ok)}

family = PrimaryFamily(("dr_grpo - grpo",))        # 训练前写入配置
a = ItemOutcomes.from_records(evaluate("dr_grpo", 0.1))
b = ItemOutcomes.from_records(evaluate("grpo", 0.0))
a.save_jsonl("a.jsonl")
r = crossed_paired_test(a, b)
for row in r.rows:
    print(row.scope, row.status, row.estimate, row.ci_low, row.ci_high, row.p_value)
print(r.n_clusters, r.n_clusters_effective)        # 100 100.0
family.decide({"dr_grpo - grpo": r.crossed.p_value})   # p = 0.732，不拒绝
tost(r.crossed, margin=0.05).verdict               # inconclusive
tost_power(3, sd=0.03, margin=0.05).statement      # 方法完全相同时，认证概率也只有 0.405
tost_required_runs(sd=pilot_sd_upper_bound(0.03, df=4), margin=0.05).n_recommended  # 10
```

**已核对的证据**
- 复现了 2610.23700 表 2 的全部运行数（公式与精确两列）、案例的 p = 0.334 与配对 p = 0.28，以及 n = 2 时的精确功效 0.054。
- C1 中 TLC-Assemble 对 BiC（总准确率）的逐种子差异 0 / 0.055 / 0.035 得到种子层面 p = 0.20；原来合并检验的 p 约为 4e-7。
- 簇大小不等的模拟（二值得分，真实差异为 0，10 个种子）：一个模板占一半题目时，交叉行 / 题目行的误报率为 1.4% / 1.7%，不做修正的公式会超过 13%；8 个大小为 5–40 的模板为 5.8% / 6.3%。

**反面证据与限制**
- 论文定理要求两个维度都趋于无穷，不覆盖 3 个种子。论文 2.5 节给出一个反例序列，渐近水平约为 11%。我们按该构造模拟，默认检验的误报率在 3×3 时约 4%，10×10 时约 8%，20×20 和 40×40 时约 9%–10%。所以默认方法只是比 `satterthwaite` 更保守，并不保证 5%。
- `df_method="satterthwaite"` 更宽松（同一构造中 5%–10%），行内标注为 approximate，不建议作为主要检验。
- 有一个大模板时，有效簇数很小，检验会偏保守，功效很低。增加小模板帮助有限，应让各模板题数接近。
- 簇大小若与效应相关，估计的是按题目加权的平均，本模块不处理这种情况。
- 3 个种子只有 2 个自由度，功效很低。在噪声较大的模拟中（logit 种子标准差约 0.4，400 题），真实提升 10 个百分点在 3 / 5 / 8 个种子时的检出率约为 14% / 44% / 73%。“不显著”不等于“一样好”，应报告 `inconclusive`。
- 2–3 个种子时，`heuristic` 功效可能是 0，而精确功效可达约 0.6（配对，n = 2）。请引用 `exact`。
- 等价边界 `margin` 必须在训练前确定。种子层面的 TOST 看不到方法与题目的交互作用。
- 偶发的训练崩溃会破坏正态假设，可能造成虚假等价，请先逐个检查种子。
- NOT_TESTED：真实 RL 微调的种子分布。

### 成对 pass@k 差值曲线：同时置信带、支配检验与交叉证书

**问题。** “方法 A 保住了覆盖率”“RL 在大 k 处落后于基座”都是关于整条曲线的断言。相邻的 k 复用同一批生成，几乎共线，所以逐点误差棒支撑不了这种断言。把种子或同一模板的变体当成独立题目，会让误差更严重。

**方法**（`research_rl/evaluation/passk.py`）。对同一批题目计算 `D(k) = pass@k(new) - pass@k(ref)`，逐题使用已有的无偏估计 `pass_at_k`。

- 论文部分：每道题一个 N(0,1) 乘子，**所有 k 共用**。由此得到同时置信带、“从不更差”的支配检验，以及首次落后预算的区间。
- 我们的扩展（论文没有）：以题目簇为抽样单位；多个检查点先在题内平均；`crossover_p`（对 alpha 反解置信带，可直接做 Holm）；所有判定都由带 `+1` 的 p 值给出；按有效单位数 `n_units_effective` 发出警告。

论文：[arXiv 2609.22547v3](https://arxiv.org/abs/2609.22547)（2026-11-03，定理 1 与命题 1）。

**三级证据，不可混用。**

1. `visible_crossover`：点估计先正后负，可能只是噪声。
2. `dominance_rejected`：在某个 k 上更差。处处更差的模型也会触发，所以它不等于交叉。
3. `crossover_certified`：先有显著增益，后有显著损失。

**以什么为条件。** 结论针对“题目总体、固定检查点、固定 token 上限”，对新的训练种子**不作任何说明**。要做方法级断言，请预先声明一个 k，再用 `outcomes_at(k)` 加 `crossed_paired_test`。

```python
import numpy as np
from research_rl.evaluation.inference import PrimaryFamily, crossed_paired_test
from research_rl.evaluation.passk import PromptCounts, paired_passk_band

rng = np.random.default_rng(0)
ids = tuple(f"p{i}" for i in range(400))
templates = tuple(f"t{i // 2}" for i in range(400))
base_p = np.repeat(rng.beta(0.5, 1.0, 200), 2)
rl_p = np.where(np.arange(400) % 16 < 2, 0.0, np.clip(1.5 * base_p, 0, 0.98))
n = np.full((3, 400), 16)  # 3 个检查点，每题 16 次生成

def arm(name, p):
    return PromptCounts(name, (0, 1, 2), ids, n, rng.binomial(n, p), cluster_ids=templates,
                        truncated=rng.binomial(n, 0.05), token_limit=512)

base, rl = arm("base", base_p), arm("rl", rl_p)
r = paired_passk_band(base, rl, k_max=16)
print(r.n_units, r.n_units_effective, r.first_loss, r.crossover_certified)  # 200 200.0 (2, 6) True
print(PrimaryFamily(("rl-base",)).decide({"rl-base": r.crossover_p}))       # p_raw = 0.0272
print(crossed_paired_test(rl.outcomes_at(8), base.outcomes_at(8)).crossed.p_value)  # 0.105
```

以上是合成数据。最后两行说明：对固定检查点成立的交叉，不等于方法级结论。

**证据。** 用论文作者公开的 DeepScaleR-32k 计数（1,060 题 × 128 次）复算，差值和标准误与作者代码的参考输出一致，首次落后区间为 [11, 61]（不同随机种子下上端为 60 至 62）。标称 95% 置信带的模拟联合覆盖率：

| 设置 | 有效单位数 | 联合覆盖率 |
|---|---|---|
| 400 题，同时置信带 | 400 | 约 95% |
| 400 题，逐点误差棒 | 400 | 86%–90% |
| 100 个 4 题簇，按簇计算 | 100 | 约 92% |
| 100 个 4 题簇，忽略分簇 | 100 | 66% |
| 200 个簇：10 个 10 题，190 个单题 | 70.7 | 约 88% |
| 200 个簇：5 个 40 题，195 个单题 | 19.0 | **约 62%** |

**反面证据。** [arXiv 2612.28138v1](https://arxiv.org/abs/2612.28138) 对同一份计数改用“固定题集”的有限样本置信带，只确认了早期增益，**没有**确认任何 k 上的损失。两者的估计目标不同，引用结论时必须写明是哪一个。

**限制。**

- **簇大小悬殊时覆盖率严重不足，本模块只警告、不修正。** 请看 `n_units_effective = m² / Σ n_g²`（m 为总题数，n_g 为各簇题数；各簇等大时等于簇数），不要只看 `n_units`。它也不是覆盖率的换算表：上表最后一行只有约 62%，而 19 道独立题约为 88%。
- 有效单位少于 200 时发出警告，覆盖率会偏低：临时模拟中 30 道独立题约 91%，10 道约 80%。少于 2 时直接报错。
- 功效通常很低，没有证书不等于没有交叉。
- 样本方差为零的 k 只给出 [-1, 1]，不参与任何判定。
- `k_max` 不能超过最小生成次数，不做外推；它与模型对都应在看结果前固定。
- 掩码数组（masked array）会报错：缺失的格子不能当作 0。
- 截断按错误计，两侧截断率不同可能制造或掩盖交叉。两侧截断率与 token 上限会一并报告，任何一侧未报告都会写入 `notes`，上限不同则报错。

### 标签泄漏审计(`research_rl.evaluation.leakage`)

**问题。** 现有的泄漏检查只比较 id 和归一化后的全文。生成式任务里随机数让每条提示都不同,这种检查几乎必然通过,但模板和标签排布仍可能重复。仓库里的实例:`c1_advisor_baselines/datasets_400.py` 在提示中印出编号,而类别按 `idx % 8` 轮换。只看“编号 % 8”查表,train_A→test_A 和 cal_B→test_B 的准确率都是 100%(恒定答案基线为 12.7%),同时 `audit_zero_overlap` 仍报告零重叠。

**方法。**
- 线索基线:每条线索在 train 上拟合一张“线索值→多数标签”查表,在 eval 上只评一次。默认 147 条:整条提示的前 4 个和后 2 个整数、id 的后 2 个整数、位置,各取 mod 2..16;另有长度、首尾字符/词、掩码模板等。最佳线索用 train 内的分组 K 折选出,不看 eval。
- 显著性:固定预测、置换 eval 标签,用所有线索中的最大准确率作零分布(max 统计量校正)。校正后 p ≤ 0.01 且比恒定基线高至少 0.05 才标记。
- 残差准确率:只在线索答错的题上评模型,并同时给出 G(只有模型对)和 L(只有线索对)。恒等式为 模型 − 线索 = G − L。
- 模板重叠:把数字(以及声明过的实体名,中文也可)掩码后比较模板。`skeleton_ids` 可直接作统计用的聚类 id,`group_disjoint_split` 保证同一模板不跨两侧。
- 每次调用 `audit_dataset` 都自检:额外植入的标签线索必须被抓到,20 次打乱标签最多 3 次误报(alpha=0.01 时),否则抛 `LeakSelfTestError`。自检只检查标签、样本量和检验本身,不能证明线索清单覆盖了你的泄漏。

**论文。** [2610.17747v1](https://arxiv.org/abs/2610.17747)(受限输入预测器、残差准确率、式 3);[2610.21229v1](https://arxiv.org/abs/2610.21229)(词面规则:全文匹配,或 13-gram ≥ 0.5,或 Jaccard ≥ 0.7)。线索清单、查表预测器、置换检验与 max 校正、标记规则、掩码模板和自检是我们的改写,两篇论文里都没有。论文的第一级还含近似匹配和 LaTeX 宏归一化,这里只做归一化后的全文相等。

**证据与反证。**
- 误报模拟(测试中可复现:干净随机数据,train/eval 各 120/80 条,199 次置换,种子 0–199):alpha=0.05 且不设差值门槛时,校正后误报 6/200,不校正为 167/200;alpha=0.01 且差值 ≥ 0.05 时,分别为 1/200 和 59/200。
- 13-gram 规则对本仓库的短模板几乎无感:train_A→test_A 只标记 0.7%,而 100% 的模板在 train 中出现过。因此它只供参考。
- 模板重叠本身不证明分数虚高,也不应据此删题。2610.21229 中余弦 ≥ 0.80 抽查的 59 条删除有 52 条是误删。
- 2610.17747 中,零样本评判模型基本不跟随线索,微调后的模型才依赖它。被标记只说明捷径存在,不说明模型用了它。

**最小用法(已实际运行)。**
```python
from research_rl.evaluation.leakage import (
    LeakItem, audit_dataset, group_disjoint_split, residual_accuracy, skeleton_ids,
)

# 答案按 i % 3 轮换,而提示里印着同一个编号 i
rows = [LeakItem(id=f"q-{i}", prompt=f"[Q #{i:04d}] {7 * i % 90 + 10} 与 {5 * i % 80 + 10} 的关系?\n答案:",
                 answer="ABC"[i % 3]) for i in range(300)]
report = audit_dataset(rows[:180], rows[180:])
print(report.cues.best_cue, report.cues[report.cues.best_cue].p_adjusted)  # prompt_int0%3 0.001
cue = report.cues["prompt_int0%3"]
print(residual_accuracy([True] * 100 + [False] * 20, cue.correct).statement)
# The cue is right on every item: this dataset cannot separate reasoning from the cue.

mixed = [f"求 {i}+{i}" if i % 4 else f"模板{'甲乙丙丁'[i % 16 // 4]}: {i}" for i in range(100)]
train_idx, eval_idx = group_disjoint_split(skeleton_ids(mixed), eval_fraction=0.2)  # 82 / 18 条,模板不相交
```

**限制。**
- 未标记只表示“所列线索都不能预测标签”,不等于没有泄漏;多条线索联合起来的泄漏测不到。编号前面多于 3 个整数、后面又多于 1 个整数时,默认线索读不到它,请用 `default_cues(prompt_ints=[...])` 加上它的序号。
- 若有 eval 提示逐字出现在 train 中，`report.statement` 会以 `CONTAMINATED` 指出比例（字段 `templates.exact_text_share`）；它不算「被标记的线索」，所以不能只看 `flagged`。
- `critical_accuracy` 是能被标记的最低准确率,很高说明检验力不足,超过 1 时报告写 “No verdict”。某个标签占比过高、恒定基线已无 0.05 的提升空间时直接抛 `ValueError`:请平衡 eval 标签或调低 `min_excess`。
- 标签须在 train 与 eval 间重复。自由形式答案请先归并(例如取末位数字),否则自检会报错。
- 有些线索是合法内容(如题面里的频道名、运算数的奇偶),须用 `legitimate={"skeleton": "理由"}` 由人声明;若它确能预测标签,结论语句会连同准确率和理由一并列出。
- 模型看不到 id 和位置;若标签按序轮换但编号未印出,这两类线索也会被标记,需人工判断。
- 紧挨着用逗号相连的数字合并为一个 `<num>`(`[1,2]` 与 `[1,2,3]` 视为同一模板);“三”“twelve”这类文字数字不掩码。中日韩等文字中的实体名按子串匹配。
- `lexical_overlap` 按空格切词,对无空格的中文只能判断全文相同,其余返回 `None`(未定义)。
- 一次审计多对数据时,把 `family_size` 设为对数。3000+3000 条约需 12 秒 CPU 时间。
- 未测试:对模型质量的任何影响、改写或语义层面的重复。

### 能力保留的三态判定（`research_rl.evaluation.retention_gate`）

**问题。** `CapabilityRetention.degraded` 只比较两个均值（`drop > drop_tolerance`）。探针题数少时，结果由运气决定。真实下降恰好等于容忍度时，模拟中点估计规则约有 50%–60% 的概率判为“未退化”。“没有检测到下降”不等于“能力得到保留”。

**方法。** 对每个探针取配对差 `X = after - base`，并事先固定容忍度 `eps > 0`：

- `certified`：以水平 alpha 拒绝“平均下降 ≥ eps”。
- `regressed`：以水平 alpha 拒绝“平均下降 ≤ eps”，并在各探针间做 Holm 校正。
- `inconclusive`：两者都不能拒绝。几十道题时通常如此。
- `no_tolerance_declared`：`eps = 0`，不给结论。

整个模型只有在所有探针都 `certified` 时才算通过，即 `max p <= alpha`，不需要按探针数校正。在同一批题上筛选 J 个 checkpoint 时，每个用 `alpha / J`，被丢弃的也要计入。

默认检验是 8 个固定下注比例的混合 e-process，对任意样本量有效，前提是题目独立同分布。

**论文。**

- [arXiv 2609.13714v1](https://arxiv.org/abs/2609.13714)：非劣效方向、max-p 规则、`alpha / J`、Hoeffding 检验。
- [arXiv 2612.17256v1](https://arxiv.org/abs/2612.17256)：下注 e-process 与 aGRAPA（可选 `test="agrapa"`）。
- 我们自己的部分：默认的混合下注（标准构造，不出自这两篇论文）、t 检验的启用条件、退化方向检验与 Holm 校正、地板效应检查、分组时的逐题均值检查、多种子版本 `recipe_gate`。

**支持证据（全部是模拟，`eps = 0.05`）。**

- 真实下降恰为 0.05 时，混合检验的误认证率为 1%–3.3%。
- 模型未变、翻转率 0.10 时，混合检验在 n = 300 / 600 / 1000 的功效为 0.53 / 0.87 / 0.99。aGRAPA 为 0.23 / 0.39 / 0.62，Hoeffding 接近 0。

**反面证据与限制。**

- 2609.13714 没有大模型实验，其真实数据上的候选全部因样本不足退回旧模型。2612.17256 是 workshop 论文，检验的是优越性，不是保留。
- `test="t"` 只是近似，只用于 0/1 分数。启用条件是：单位数 ≥ 300、翻转率 ≥ 0.10、每个单位的变化都是 -1、0 或 1。连续分数和组内部分翻转会自动改用混合检验，因为微小变化会掩盖罕见的大幅失败，那时 t 检验的误认证率可达 10%–20%。条件满足时，模拟误认证率最高约 6.5%。
- `recipe_gate` 假设种子效应大致正态，不能排除“少数训练种子崩溃”。若每次训练有 1/6 的概率丢 30 分（平均下降 5.8 分，容忍度 5 分），3 / 6 / 10 个种子的误认证率约为 58% / 34% / 16%。S 个种子全部漏掉发生率为 q 的失败，概率是 `(1 - q)^S`；每个有标准误的结果都附有这一说明。不要依赖少于 6 个种子的结论。
- 尚未在真实大模型探针和真实训练种子分布上测试（NOT_TESTED）。

**用法（以下代码已实际运行）。**

```python
from research_rl.evaluation.retention_gate import required_units, retention_gate, screen_checkpoints

required_units(tolerance=0.05, discordance=0.10)   # 513 题，约 80% 功效

before = {"math": [1.0] * 500 + [0.0] * 100}
after = {"math": [1.0] * 490 + [0.0] * 100 + [1.0] * 10}
v = retention_gate(before, after, tolerance=0.05)
v.state                                    # 'certified'
v.probes["math"].change_lower_bound        # -0.0099

screen_checkpoints(before, {"step100": after, "step200": {"math": [0.0] * 600}}, tolerance=0.05)
# step100: certified, step200: regressed
```

已有 `RetentionSuite.report(...)` 的结果时，直接调用 `gate_report(report, tolerance=0.05)`。如需事后审计，用 `report.to_dict(include_per_example=True)` 保存逐题分数。

**使用注意。**

- 分数必须在 `[0, 1]` 内。同模板的题要用 `ProbeTask(cluster_ids=...)` 分组，此时检验的是各组均值的平均，每组权重相同。逐题均值另见 `item_mean_change`；它的下降超过容忍度时不予认证（这一条是点估计，不是检验）。
- 容忍度、检验方法和 `order_seed` 必须在看结果之前定好。
- 单次训练只能对该 checkpoint 下结论。关于训练方法的结论要用 `recipe_gate` 和多个训练种子，并注意上面的限制。
- 基线得分不高于容忍度的探针不可能显示超限下降，因此不予认证。
- 与基线共享全部参数的模型会被 `gate_report` 拒绝。

**同时修复的三个缺陷。**

- `prefix_match_scorer`：`"Answer: B"` 不再匹配答案 `"A"`，`"B1a"` 不再匹配 `"B1"`，后接组合符号（如印地语元音符号）也算单词未结束。`"12km"` 仍匹配 `"12"`。中文、日文、韩文等不受词边界限制。
- `greedy_generate`：会在 `generation_config` 声明的所有 EOS 处停止。
- `greedy_generate` 和 `logit_kl`：恢复每个子模块原来的 train/eval 状态。

### 选择账本与审计集（`research_rl/evaluation/selection.py`）

**问题**：自我改进循环在一个小验证集上反复打分，"更好就保留"，然后把这些被接受的增益相加当作进步。带噪声的分数取最大值必然偏高，而且没有记录到底有多少候选看过哪些题。

**方法**

- 按组（模板 / 簇）把题目切成 `select`、`audit`、`test`。组相同或内容相同的题始终在同一侧。同一题目、组或内容不能换角色，跨运行、改名也不行。
- `SelectionLedger` 是只追加的 JSONL，带哈希链和文件锁，多次运行、多个进程共用一个文件。每次打分都记一条。
- 审计集的分数不能进入决策：`record()` 直接报错。`audit()` 每个循环只允许一次，只能比较起点和当前保留的模型。看过留出题之后，该循环不能再做选择。
- 被拒绝的调用如果带着留出题的分数，也会写入账本：该循环从此不能再做选择，之后的审计标签自动降级。这样就不能"先审计 e2、被拒绝、再改选 e2"。
- 报告同时给出：选择集增益（固定标注 `optimistic, not a result`）、审计增益及其按簇计算的标准误、高估量及区间、候选打分次数和代数。没有审计时，`report.result` 报错。
- 候选数按**打分次数**计，不按名字去重：续跑后重复使用的名字、以 `decision=None` 记录的落选者都算。只会多计，不会少计。
- 参考公式：单候选被接受后的高估 `e·φ(a)/(1−Φ(a))`；K 选 1 的高估 `(1−h²)σκ_K`；交叉拟合的赢家分数 `cross_fitted_winner`（只是估计量，不提供接受规则）。

**论文**：[2610.09239](https://arxiv.org/abs/2610.09239)（2026-10-07），[2612.35155](https://arxiv.org/abs/2612.35155)（2026-12-21）。账本、哈希链、按簇标准误、高估量区间和单候选通式是我们的改写。

**证据与反证**

- 2610.09239：贪心循环的最终选择集分数比留出准确率高 13–20 点（16 题）或 1–5 点（256 题）。64 题审计消除了平均偏差，但单次误差仍约 6 点。
- 2612.35155：贪心每步偏差约 +4 点，交叉拟合后在 [−0.54, +0.23] 点以内。
- 反证：2610.09239 测试的接受规则（包括"先选再确认"）在完整运行中没有胜过贪心。[2612.20287](https://arxiv.org/abs/2612.20287)（表格数据，每个循环 100 个提议）发现，200 行验证集上 88% 的总增益是真实的，2000 行时几乎全部真实；但约 70% 被保留的编辑没有达到其预设的真实改进门槛。所以高估并不总是很大。
- 因此本模块只让报告更诚实，**不声称提高模型质量**。

**用法**（下面的流程用随机分数实际运行过，所有"模型"的真实水平相同；`ids`、`prompts` 和各个分数字典 `{题目 id: 分数}` 由调用方提供）

```python
splits = make_splits(ids, groups=skeleton_ids(prompts), contents=prompts, audit_fraction=0.9)
ledger = SelectionLedger("runs_local/selection_ledger.jsonl")   # 同一批题始终用同一个文件
ledger.register(*splits.values())                               # 一次注册全部：要么都成功，要么都不写
ledger.open_loop("rsi/seed0", metric="acc", threshold=0.0)
ledger.record("rsi/seed0", "select", "base", scores, decision="incumbent", generation=0)
ledger.record("rsi/seed0", "select", "edit1", cand, decision="accept", generation=1)   # 或 "reject"
report = ledger.audit("rsi/seed0", "audit", start=("base", s0), final=("edit1", s1))
print(report.statement)
```

20 代无效编辑、40 道选择题、360 道审计题的实际输出：选择集 `+0.2500`，审计 `+0.0306 (SE 0.0380)`，高估 `+0.2194`。

**限制**

- 账本只知道传给它的内容。算了分却没记录，或者人看了审计数字再改设计，它都发现不了。`looks()` 全为 0 只表示"没有记录"，不等于题目是新的。
- 审计时写错模型名也会留下记录：改正后可以再审计，但标签不再是"无偏"。
- `threshold` 只是声明，不强制执行。低于它仍被接受的编辑照实记录，在报告中点名，并且不给参考区间。
- 哈希链能发现文件中间的修改和删除，但发现不了尾部被截断；请把 `ledger.head` 和结果存在一起。
- 标准误为 0（例如没有任何题目变化）或只有一个主导簇时，报告写 `SE not estimable`，不能当作精确结果。
- 单个循环的审计区间只针对这两个检查点；要谈"方法有效"，用多个种子的 `audit_across_loops(...).crossed`。
- 参考公式假设题目是新的，不适用于反复使用的选择集。K = 1 时交叉拟合不适用。
- 仅支持 POSIX（`flock`），某些网络文件系统上的锁不可靠。真实模型循环上的效果：NOT_TESTED。

### 等算力账本与预算停止(`research_rl.frontier.compute_budget`)

**问题。** 按相同的优化器步数比较训练方法,会把辅助生成(探针、续写、被丢弃的组)的成本藏起来。TRL 的 `num_tokens` 把 prompt 和生成 token 混在一起,也看不到训练器自身生成路径以外的 `generate`。

**论文。** [Are Dense Rewards Worth Their Tokens in GRPO?](https://arxiv.org/abs/2611.13560)(2611.13560v1,2026-11-10)。

**论文规定的做法**

- 预算 B 计入训练期间生成的每个 token,包括续写和被丢弃的组。只做 prefill 的工作不计入 B,只算时间。
- 指标取 B 处或之后的**第一次**评估(每 B/16 评估一次),不挑检查点。比较单位是 seed。
- 训练时间包含选题打分和权重同步,不含评估、日志和存检查点。

**我们的改动**

- 单独统计参与训练的 token。[2611.35156](https://arxiv.org/abs/2611.35156) 中的树采样生成量只有 1.03 倍,训练量却是 1.48 倍;那篇论文没有定义计数口径,这里的定义是我们自己的。
- 只在生成块边界停止,已计费的 rollout 会先做完全部更新。块内的评估会记录,但不会被选为 B 处的结果。
- 只要有 `eval_dataset`,停止时一定评估一次。续训时可以换更大的预算。
- 训练中有未计费的 HF `generate` 时默认报错。
- 缺少的对照记为 `missing`,不合格的记为 `invalid`,都不会当作通过。

**证据。** 论文做了 1,668 次训练,模型为 0.6–4B。Monte-Carlo 稠密奖励的 91% 生成 token 用在续写上:等步数时领先 1.5 分,等 token 时落后 14.3 分,等时间时落后 7.8 分。

**反面证据**

- 只有一个研究组,用自己重写的训练器,数据以 MATH 数值题为主。
- 辅助方法较便宜或按时间比较时,差距明显缩小。
- ProbePO(2610.24515)在一个模型上按等墙钟时间比较,得到相反方向的结果。
- 这些分歧不影响记账本身。本模块不声称能提升模型质量。

**用法**(摘自在 CPU 微型模型上实际运行过的脚本;`train`、`metric` 等定义从略)

```python
run = build_run(exp, model=model, processing_class=tok, reward_funcs=reward,
                train_dataset=data, eval_dataset=data)   # lr_scheduler_type="constant"
track_compute(run, budget=200, evals_per_budget=4)
record = run.train()                                     # record["compute_ledger"]

arms = {"grpo": [train("grpo", s, 1e-3) for s in (0, 1)],
        "lr2x": [train("lr2x", s, 2e-3) for s in (0, 1)],
        "mine": [train("mine", s, 1e-3) for s in (0, 1)]}
evaluations_at_budget(arms, 200, metric)                 # {arm: {seed: B 处或之后的第一次评估}}
control_checklist(arms, 200, metric, treatment="mine", baseline="grpo",
                  controls={"retuned_learning_rate": "lr2x"})
# retuned_learning_rate: present;uninformative_signal、verifier_identity: missing;complete=False
```

在 shaper 里额外采样时,放进 `with trainer.compute_ledger.auxiliary("probe"):`,并在其中调用 `trainer.compute_ledger.charge(新生成的 token 数)`。集成测试覆盖了这种写法。

**会统计**

- 策略生成的 token,数到第一个 EOS 为止;工具或环境返回的 token 不算。
- 按来源分开的辅助 token、评估 token(不计入 B)和 prompt token。
- 带梯度前向的非填充位置,含 prompt,每遍优化各计一次。
- 各阶段互不重叠的秒数,以及实际生效的更新次数。

**不统计**

- EOS 之后的空转解码和填充。
- `rollout_func` 或奖励函数生成后没有返回、也没有计费的 token;直接调用的 vLLM 或 HTTP 引擎(需要自己 `charge`)。
- 无梯度打分只计时间。在 sampler、collator 或 callback 里做的选题打分默认落在 `other`,要计入训练时间就放进 `auxiliary("prompt_selection")`。

**对照检查的范围**

- 学习率对照:实际生效的学习率必须不同;配置、数据集、初始权重、辅助来源,以及奖励函数和 shaper 的名称必须与基线相同。
- 无信息对照:数据集、初始权重和辅助来源必须与处理组相同,也不能是其他组的同一批运行。两组的辅助 token 占比会列出,但不作判断。
- 记录里没有哈希(数据超过 20 万行,或参数超过 5,000 万且没有 Hub commit)时只标 `declared`。
- 查不到:同名函数的代码和构造参数、callback、自定义优化器、评估集是否相同、奖励是否真的被打乱。

**限制**

- 只能发现“运行了 HF `generate` 却完全没有计费”,不能核对所计数字是否正确。
- 这里不做统计检验,也没有实现论文按 seed 插值的等时间比较。请用以 seed 为单位的方法分析差值,不要把 seed × 题目当作独立样本。
- 学习率调度不是 `constant` 时会给出警告,因为各组会停在不同的学习率上。
- GPU 计时、vLLM 及其权重同步、TRL 原生工具循环:NOT_TESTED。多进程会直接拒绝。CPU 秒数不能代表 GPU 成本。

## 训练方法与诊断

### 隐含目标审计：优势规则到底在优化什么（`research_rl/frontier/objective_audit.py`）

**问题。** 除以组内标准差、按正负类平衡、叠加自定义 `AdvantageShaper`，都会同时改变两件事：不同难度题目的相对权重，以及梯度的整体大小。如果不检查，这类变化很容易被误报为“信用分配更好”。本工具不需要训练，直接算出这两件事。

**方法。** 对二值奖励和大小为 `G` 的组，只要系数 `c_i` 只依赖本组奖励，就有

`E[Σ c_i ∇log π(τ_i)] = w(p)·∇p`，其中 `w(p) = E[Σ c_i (y_i − p)] / (p(1−p))`，`y_i = 1` 表示第 i 条回答成功。

工具枚举奖励向量，精确求出 `w(p)`、隐含目标 `W(p)=∫w`、静默组比例和梯度质量 `w(p)p(1−p)` 的难度分布。求和形式下的参考值：RLOO 为 `G`，只减组均值为 `G−1`。

**论文。**
- 恒等式：[2612.14065v2](https://arxiv.org/abs/2612.14065)（命题 1；定长组的结果归功于 [2510.13651](https://arxiv.org/abs/2510.13651)）
- 静默组与难度分布：[2607.00152v1](https://arxiv.org/abs/2607.00152)
- 本仓库的改动：相对 RLOO 的梯度尺度、运行真实 shaper 的替身 trainer、拒绝检查、`audit_trainer`

**用法**（以下代码已实际运行；`beta` 抽样的通过率只是示例数据）

```python
import numpy as np
from research_rl.frontier.objective_audit import ShaperRule, TRLRule, audit_rule
from research_rl.trainers.rl_common import AdvantageShaper, ShapedAdvantages

class SignBalance(AdvantageShaper):
    name = "sign_balance"
    def __call__(self, output, trainer):
        ctx = trainer.shaper_context
        r = ctx.rewards[ctx.local_slice].view(-1, ctx.num_generations)
        good = r.sum(1, keepdim=True)
        bad = ctx.num_generations - good
        a = r - (1 - r) * good / bad.clamp(min=1)
        return ShapedAdvantages((a * (good > 0) * (bad > 0)).view(-1).to(output["advantages"].dtype))

pass_rates = np.random.default_rng(0).binomial(64, np.random.default_rng(1).beta(0.6, 0.6, 500)) / 64
base = TRLRule(loss_type="dr_grpo")
for rule in (base, ShaperRule([SignBalance()], base)):
    print(audit_rule(rule, num_generations=8).summary(pass_rates))
```

输出要点：按组标准差归一化的 GRPO，梯度尺度是 RLOO 的 1.892 倍，`p=0.05` 与 `0.95` 的权重都是 `p=0.5` 的 1.333 倍。SignBalance 的梯度尺度是 2.385 倍，权重在 `p=0.05` 为 0.530、在 `p=0.95` 为 3.040，即明显偏向简单题。已有训练配置时，直接调用 `audit_trainer(run.trainer)`，它会读取奖励权重、裁剪范围和 shaper。

**证据。** 测试对照了论文的组大小表、小型 softmax 策略的精确梯度与蒙特卡洛梯度、TRL 真实 trainer 的优势值（逐位相等）以及 TRL 真实损失的期望梯度。

**反面证据。**
- 恒等式是确定的，但它对准确率的影响不确定，工具不预测准确率。
- `gradient_scale` 不等于更新幅度。只有 SGD 下它才相当于学习率倍数。AdamW 会基本抵消常数倍：本仓库在微型模型上测得，优势乘 4 时，单步 SGD 更新变为 4 倍，AdamW 更新几乎不变。对 Adam 类优化器，它只通过梯度裁剪、`eps`、训练中的尺度变化和其他损失项起作用。
- 2612.14065 附录 D.2 中，奖励项缩小而 KL 项不变时，采样准确率在验证集和测试集上下降 9.0 和 11.8 个百分点。用常数恢复两者比例后，差距为 0.0 和 1.4 个百分点（贪心解码为 −2.6 和 +2.8；单一种子，且学习率计划不同）。论文将其归因于奖励与 KL 的比例。`audit_trainer` 不接受带 KL 的配置，所以这些数字不能套用到它审计的训练。
- `G=2` 或 `3` 时，标准差归一化的权重是常数，报告不会显示差异；`G=4` 起才不同（`G=8` 时最大/最小为 1.333）。
- 权重不恒定只表示“目标不同”，不表示规则有错。权重恒为负则是真正的问题：规则在降低通过率，报告会写 `DESCENDS`，`descends_pass_rate` 为真。

**会拒绝的情况**（抛出 `NotAScalarObjectiveError`）
- 跨组耦合：`scale_rewards="batch"`、RLOO `normalize_advantages`、`normalize_then_sum`、混合多组的 shaper
- 依赖长度或 token 的 shaper、逐 token 优势、随机规则（包括 shaper 自带的 torch/numpy/`random` 生成器）
- shaper 查找了审计中不存在的批字段或 trainer 属性，包括用 `.get`、`in`、`getattr` 默认值的写法
- `loss_type` 为 `grpo` 或 `sapo`（每行除以自身长度）
- KL、熵奖励、MoE 辅助损失、多个奖励函数、reward transform、`mask_truncated_completions`、`top_entropy_quantile`、vLLM 重要性校正
- 同一批生成被多次更新使用：`num_iterations > 1`，或 `gradient_accumulation_steps` 不是 `steps_per_generation` 的整数倍
- `top_p/top_k/min_p`、重复惩罚、额外的 `generation_kwargs`，以及从 `model.generation_config` 继承来的同类设置。注意 `top_k=None` 会被 transformers 当作 50。

**限制。**
- 只描述第一次 on-policy 更新的期望方向，不含裁剪和优化器。
- TRL 默认的 `dapo` 损失除以随机 token 数，报告会标注 `approximate`。
- 耦合、长度与随机性检查只试有限个批次，不是证明。由步数等状态推出的伪随机数无法识别。
- 通过率按原值代入。每题不超过 10 次采样时，最难和最易两档只含恰好为 0 或 1 的通过率，质量恒为 0；建议每题 64 次。
- 超过两档的奖励一般没有标量目标，请用 `implied_level_weights` 得到每档权重。
- 自定义 `rollout_func` 或 vLLM 是否从当前策略采样，由使用者保证。
- 未测试：真实语言模型上的效果、多进程、vLLM。

### 奖励变换与锚点门控（`reward_transforms`、`AnchorGate`）

**问题。** 常见写法是 `reward_funcs=[正确性, 简短]`，再给「简短」一个很小的权重。如果一组回答全错，组内唯一的差异就是「简短」。TRL 按组标准差归一化后，又短又错的回答会拿到完整的正优势，权重再小也压不住。8 个回答中 2 个简短、0 个正确时，权重 1 / 0.1 / 0.01 / 0.001 对应的优势是 1.620 / 1.617 / 1.586 / 1.332。

**方法。** `AnchorGate("correct")` 在 TRL 归一化之前，把每个辅助列改成 `where(锚点 > 0, 锚点 × 辅助, 0)`，锚点列不变。答错的行因此在每一列都相同，优势也相同；答对的行总是高于答错的行。

- 论文部分：arXiv:2610.21404（2026-10-15）式 (6)，`f_TAG = R*(1 + Σλ_k R_k) / (1 + Σλ_k)`。
- 我们的改写：按列施加，权重对应 `λ_k = w_k / w*`。它在 GRPO `sum_then_normalize`（group / batch / none）和 RLOO 下等价于 f_TAG。在 `normalize_then_sum` 下**不等于** f_TAG，只保留「答错的行并列」这一性质。
- `threshold`、NaN 规则、对负辅助奖励的拒绝和日志指标也是我们加的。论文用探测训练自动选锚点，这一步没有实现，必须明确写出锚点名称。

**论文**：<https://arxiv.org/abs/2610.21404>。更早的同类做法：GDPO，<https://arxiv.org/abs/2601.05242>，式 (8)。

**支持证据**（论文数字，我们没有复现）
- Qwen3-4B 加简短奖励时，pass@4 为门控 0.581、直接相加 0.220、只用正确性 0.634。
- GDPO 论文表 4（DeepSeek-R1-7B）：长度奖励以答对为条件后，AIME 从 50.2 升到 53.3（GRPO）、从 53.1 升到 57.7（GDPO）。

**反面证据**
- 门控仍有代价：Qwen3-4B 的 pass@1 从 0.503 降到 0.438，Llama 上下降 11–14 个百分点。
- 不加门控也不一定变差：GDPO 论文表 3 中，DeepSeek-R1-7B 的 MATH 准确率没有下降（93.6 → 94.1 / 93.9），但 AIME 从 55.4 降到 50.2 / 53.1（GRPO / GDPO）。
- 加了条件也不是每项都升：同一论文表 4 中，GRPO 的 MATH 从 94.1 变为 93.2。
- 在 2610.21404 中没有查到语言模型实验的随机种子数，也没有找到独立复现。

**最小用法**（已在微型 CPU 模型上运行）

```python
from research_rl.frontier.reward_transforms import AnchorGate
from research_rl.trainers import build_run

run = build_run(exp, train_dataset=ds, model=model, processing_class=tok,
                reward_funcs=[correct, short],              # reward_weights=[1.0, 0.01]
                reward_transforms=[AnchorGate("correct")])
run.train()
```

全错的一组、`skip_zero_advantage_steps=True`、训练 2 步：不加门控时优势为 `[1.471, -0.49, -0.49, -0.49]`，2 步都更新了参数；加门控后优势全为 0，2 步都被跳过。

**限制**
- 全错的组完全没有梯度。验证器依赖的格式要求应写进验证器，不要放在门控后面。
- 负的辅助奖励：`normalize_then_sum` 或设了 `threshold` 时一律报错；其他模式下，只有惩罚抵消或压过锚点时才报错。建议改用非负的二值奖励，例如「不超过 L 个 token 得 1 分」。
- `anchor_gate/aux_only_group_frac` 是「只有辅助奖励能分出高低」的组所占比例，也包含全部答对的组（那里属于预期行为）。
- RLOO 的 KL 惩罚和 `reward_clip_range` 在门控之后才加入：答错的行只在 KL 项之外并列，裁剪还可能让对错两类同分。
- NOT_TESTED：对真实语言模型的效果，RLOO `beta != 0` 与门控同时使用。多进程只手动核对过一次（2 进程 gloo，GRPO 和 RLOO 结果正确），仓库里没有对应测试。

### 编写自己的变换与 shaper

- `RewardTransform` 改写汇总后的「样本 × 奖励函数」矩阵。TRL 的归一化、信号标记、跳步和日志看到的都是改写后的值。
- shaper 运行时可读 `trainer.shaper_context`，其中 `rewards` 与真正进入 TRL 优势计算的张量逐位相同（RLOO 含裁剪和 KL）。`normalize_then_sum` 下它是 z 分数之和，不是奖励水平。
- `loss_reduction` 说明损失的分母：`constant`（`dr_grpo`、`luspo`、RLOO）、`batch_tokens`（默认的 `dapo`，以及 `cispo`、`vespo`、`bnpo`）、`per_sequence`（`grpo`、`sapo`）。只有 `constant` 时，「优势无偏」才等于「梯度无偏」。
- `role = "baseline"` 的 shaper 会替换优势，最多一个，且必须排第一。
- **已修复**：以前 baseline 后面接一个返回 `trainer.trl_advantage_signal` 的 shaper，会让真实更新被悄悄跳过（3 步中 0 步生效）。现在该属性是随链条更新的信号，3 步都生效。只用一个 shaper 时行为不变。

### 续训时的规则

- **请再次传入相同的变换和 shaper**，它们不属于实验配置。名称会写进检查点；续训时名称不同会发出警告，`record.json` 的 `resume_history` 会同时记下前后两份名单。只比较名称，没有写进名称的参数改动查不出来。
- **带状态的对象**：如果续训会重新抽到同一批 prompt，检查点就恢复到该批生成之前的状态。判断依据是数据位置，所以连续多次续训也不会多计或漏计批次。只应在 `mode == "train"` 时更新状态。
- **旧检查点**：旧版本在使用带状态 shaper 时存下的检查点，需要 `train(..., allow_incomplete_checkpoint=True)` 才能续训。这个开关也会放宽其他完整性检查，而且只有落在生成边界上的旧检查点才能正确计数。
- **逐位相同的条件**：检查点落在生成边界上，并且在第一个 epoch 内。TRL 1.18 的采样器不保存随机状态，从之后的 epoch 续训会重放第一个 epoch 的 prompt 顺序，而且没有警告。

### 集合级目标的归因：max@K 与 Team-GRPO（`research_rl/frontier/set_credit.py`）

**问题。** GRPO/RLOO 用同组回答的平均奖励当基线。只有当组员的奖励与被评分的回答无关时，这个基线才无偏。多样性、去重、"K 次里最好的一次"这类奖励取决于整组，期望更新就不再是目标的梯度。K=2 时，对称的多样性项在 GRPO 里完全不起作用。另外，对二元奖励，把 pass@K 优势再除以本组标准差（TRL 默认 `scale_rewards="group"`），得到的仍是普通的 z-score GRPO。

**方法。** 两个 shaper 共用一个留一核心 `leave_one_out_credit`（"有我"减"没有我"），都是 `role="baseline"`，会替换 TRL 的优势：

- `MaxAtKShaper(k)`：优化"k 个样本的最大值"的期望。公式为 `A_i = u_i - v_i`，见 [2606.06080v1](https://arxiv.org/abs/2606.06080) 式 (8)。`k=1` 等于 RLOO。
- `TeamCreditShaper(alpha=1)`：`A_k = R(G) - K/(K-1)·R(G\y_k)`，见 [2611.02404v1](https://arxiv.org/abs/2611.02404) 式 (6)；`alpha=0` 只算回答自己的奖励（附录 A.7）。组相关的奖励必须写成 `PairwiseReward`，其余奖励函数得到 RLOO 优势。
- K=2 时，去掉一个回答后组员没有同伴，成对项没有定义。这里用组员自己的分数，加上同一进程内其他 prompt 的平均成对距离；没有其他 prompt 时距离取 0。`lam=0` 时严格等于 RLOO。论文的做法还要用前几步估计的相关系数来收缩质量，这里没有实现。
- `GroupDependenceGuard(reward)`：我们自己加的检测器。它只替换一个组员，看其他人的奖励是否改变；发现依赖就报错。优先检查组内奖励不全相等的组；如果被检查的组内奖励都相等（例如全错），就不下结论，下一批再查。"没发现"不等于证明独立。

**证据。**

- 数学部分：测试枚举 4 个答案的全部元组，两个 shaper 的期望更新都与有限差分梯度一致；组均值中心化和论文指出有偏的 L1O 基线通不过同一检验。
- 论文结果：Team-GRPO 在 9B 模型上把 GlobalOpinionQA 平方误差从 0.20 降到 0.08，GRPO 则升到 0.49。MaxPO 相对 PKPO 的平均 pass@256 为 65.0 对 63.5 和 74.3 对 70.6。

**反证与代价。**

- max@K 是取舍：论文中 pass@1 低于 GRPO（39.9 对 40.7，21.8 对 22.4），pass@k 曲线没有给出区间。运行前先定好主指标。
- Team-GRPO 没有找到独立复现；第一个样本的质量下降（8.51 对 9.04）；K=3 时方差是 RLOO 的 5.3 倍。对称核且 K>2 时，把系数乘以 `2(K-1)/(K-2)` 也能让 GRPO 走同一方向。
- 其他论文报告，多样性奖励可能降低数学准确率。估计量无偏，只表示更忠实地优化你写下的目标。

**用法**（已在 tiny 模型上实际运行；`run` 是自己写的辅助函数，用 `build_run` 组装 GRPO）：

```python
from research_rl.frontier.set_credit import (
    GroupDependenceGuard, MaxAtKShaper, PairwiseReward, TeamCreditShaper)

# args: loss_type="dr_grpo", scale_rewards="none", num_generations=n
def quality(completion_ids, **kwargs):          # 逐回答的分数，不看组员
    return [float(ids[0] % 3) / 2 for ids in completion_ids]

run([GroupDependenceGuard(quality)], MaxAtKShaper(k=2), n=4).trainer.train()

diverse = PairwiseReward(quality, lambda a, b: float(a != b), lam=1.0,
                         combine="multiply", name="diverse")
run([diverse], TeamCreditShaper(), n=2).trainer.train()
```

写成 `advantage_shapers=["max_at_k"]` 也可以，但要先导入本模块。

**限制。**

- 严格无偏需要常数归一化的损失：RLOO，或 GRPO 的 `dr_grpo`/`luspo`。默认的 `dapo` 只是近似，会警告一次；`grpo`、`sapo` 直接拒绝。
- 同样拒绝：`scale_rewards != "none"`、`normalize_then_sum`、RLOO 的 `beta != 0`、`reward_clip_range`、`normalize_advantages`。`TeamCreditShaper` 还拒绝 reward transform 和跨进程拆开的组。
- `MaxAtKShaper` 训练时要求 `k < num_generations`；评估时组太小则优势为 0。K 越大，|A| 越小，相当于降低学习率；请看 `max_at_k/weight_vs_rloo`，并在更新量相近时比较。
- 检测器每组最多多算 5 次奖励，每批最多查 2 组。如果组内奖励始终相等，每一批都会重查，奖励函数很贵时要留意。只在特定内容下才出现的依赖可能漏掉，例如"组里有第二个不同的正确答案才加分"，而被查的组只有一个正确答案。
- K=2 的成对距离只取自本进程的其他 prompt，所以优势值会随每个进程的 prompt 数变化，但仍然无偏。
- NOT_TESTED：真实语言模型上的效果、真实多进程运行（只用模拟的第二个进程检查过行索引）、多模态、`environment_factory`。

### bf16 autocast 的隐藏滞后:served policy 诊断、一次性抖动与可验证导出

**问题。** 参数存为 fp32、前向用 bf16 autocast(`bf16=True`)时,每次前向都会把矩阵乘法的权重就近舍入到 bf16。采样和求梯度用的策略是 `q_t = RN(m_t)`,不是优化器更新的 fp32 权重 `m_t`。已发布的权重正好在 bf16 网格上,单个权重的累计更新不到约 `|w|/256` 时,`q_t` 完全不变。trainer/sampler 比值看不到这种滞后,因为两边都在同一次舍入之后。旧文档说 autocast “不受影响”是错的:fp32 权重确实会累积更新,但被采样的策略仍会滞后。

**方法**(全部需要主动开启,默认训练行为不变)

- **诊断** `ServedLagCallback`:在固定的随机元素子集上记录
  - `served_change_frac`:一次优化步改变了多少 bf16 权重;
  - `realised_share = <q_t-q_0, m_t-m_0> / ||m_t-m_0||²`:约为 1 表示更新都传到了采样策略,远小于 1 表示滞后。这是我们自己的汇总量,不来自论文;
  - `nonfinite`:NaN/inf 元素个数,大于 0 时 share 无定义并给出警告;
  - `unclassified_frac`:未被探测、但可能被 autocast 舍入的可训练元素占比。
  - 另有函数 `hidden_ratio_stats`,用固定 probe batch 的 log-prob 计算隐藏比值和 ESS([2610.41073](https://arxiv.org/abs/2610.41073) 式 4-5)。
- **一次性抖动** `ServedDitherCallback`([2611.39082](https://arxiv.org/abs/2611.39082) 式 5):只在全新开始时给 `nn.Linear` 和 GPT-2 `Conv1D` 的每个 fp32 参数加一次格内均匀偏移,之后照常训练。
  - 对固定的更新量,autocast 自带的就近舍入此时等价于随机舍入,概率的绝对误差约 `2**-16`,期望上几乎不丢更新。
  - 起点在 bf16 网格上时,`q_0` 与原权重逐位相同。
  - 零、冻结参数、掩码冻结的元素、norm 和 embedding 不动;绑定权重只抖动一次。
  - 标记写入 `config.json` 和 `trainer_state.json`,续训不会重抽,再次抖动会报错。
- **导出** `export_served(..., rounding="nearest"|"stochastic")`:写出 bf16 权重,并记录权重文件内容的 SHA-256。请评测导出的目录,再用 `verify_export` 核对。

**最小用法**(已在 CPU 上用微型 Llama 实际运行)

```python
from research_rl.frontier.served_policy import (
    ServedDitherCallback, ServedLagCallback, export_served, verify_export)

lag = ServedLagCallback(every=10)
trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=data,
    args=SFTConfig(output_dir=out, bf16=True, use_cpu=True, learning_rate=1e-6, max_steps=20, report_to=[]),
    callbacks=[lag, ServedDitherCallback(seed=0)])
trainer.train()
print(lag.history[-1])
export_served(trainer.model, out + "/export", rounding="nearest")
verify_export(out + "/export")
```

该运行 20 步后 `realised_share` 为 0.98;去掉 `ServedDitherCallback` 则为 0.18。微型 GPT-2 跑 5 步分别为 1.02 和 0.08。这只说明机制成立,不代表模型质量提升。

**证据与反证**

- 支持:2610.41073 在 25 组配对种子中,无偏舍入 18 组领先(领先指超过 1 个百分点)、6 组持平、1 组落后。2611.39082 表 4(Qwen3-0.6B、bf16、3 个种子)中,训练期平均准确率为就近舍入 39.9、一次性抖动 57.4。
- 反证:同一张表里,**就近舍入加 2 倍学习率(无 warm-up)达到 61.1**,高于抖动;4 倍学习率则崩到 28.0。任何收益都必须与调过学习率的就近舍入比较。

**与 task vector / 先验的关系。** 抖动会把起点移动最多半个 bf16 格,可能比训练位移还大。先用未抖动的 base 计算 task vector,再调用 `P2PriorRule.materialize`,最后才抖动;顺序反了会抹掉抖动。位移一律相对抖动后的 `m_0` 计算。

**限制**

- autocast 按算子而不是按模块类舍入。MoE 的 router(以及部分实现的 experts)把裸参数传给 `F.linear`,这部分**不抖动也不探测**,会给出警告,并写入记录的 `unclassified` 和 `unclassified_frac`。
- `ServedLagCallback(scope="linear")` 需要 `bf16=True`,fp32 前向会报错。外部采样器持有完整 bf16 副本(如 vLLM)时用 `scope="all"`;norm 和 embedding 也会被舍入,但没有抖动。
- 参数本身存为 bf16 时不能用抖动,请用 `master_weights=True` 加 `write_rounding="stochastic"`。
- **每次续训都要传入 `ServedDitherCallback`**(只传 `ServedLagCallback` 也能恢复标记),否则之后检查点的 `config.json` 里没有标记。从本地检查点目录加载时,仍会从 `trainer_state.json` 查到并拒绝再次抖动。
- 训练结束或失败时,抖动记录写入 `record.json` 的 `precision.served_dither`;训练中请用 `dither_record(model)` 查看。
- 绑定的 embedding/lm_head 会让 embedding 查表看到偏移(记录在 `tied_outside_linear`)。
- 抖动后训练的模型应导出 `nearest`。对就近舍入训练的模型,最后做一次 `stochastic` 导出也可以,但得到的是训练中从未前向过的模型。
- 续训后,诊断基线是续训起点,见 `served/steps_since_baseline`。LoRA 等可训练元素很少时,`realised_share` 噪声很大。
- PEFT 适配器检查点不保存 base config,标记只保存在 `trainer_state.json`。
- 拒绝 FSDP / ZeRO-3 分片。NOT_TESTED:GPU、DDP、vLLM、真实规模模型。

### 带符号的对数线性教师（delta / endpoint / ExOPD 目标）

**问题。** 教师如果来自另一个底座，它的输出里既有后训练学到的东西，也有从底座继承的偏好。直接匹配教师终点会把两者一起传给学生。原来的 `product` 模式只能做加权几何平均，无法表达“减去底座”。此外，`aggregate_teacher_logprobs(..., normalize=False)` 会把负权重的教师静默丢掉，这个错误已修复。

**方法。** 目标分布是 `softmax(Σ_j w_j z_j)`，权重可正可负，按原值使用。不重新归一化，因为那会改变目标的温度。它对 logits 是线性的，所以沿用原有的“拼接 hidden 与 head”做法，不需要 V×V 矩阵。三个预设：

| 预设 | 目标 | 来源 |
|---|---|---|
| `TeacherEnsemble.delta(anchor, [(T, B), ...])` | `z_A + Σ(z_T − z_B)` | [arXiv:2610.10460v2](https://arxiv.org/abs/2610.10460) 式 1/3/4 |
| `TeacherEnsemble.endpoint(anchor, [T, ...])` | `z_A + Σ(z_T − z_A)` | 同一篇论文的对照组 |
| `TeacherEnsemble.extrapolated(T, ref, lam=1.25)` | `λ z_T + (1−λ) z_ref` | ExOPD 基线，[arXiv:2610.13521v2](https://arxiv.org/abs/2610.13521) 附录 B.4 |

`B` 必须是 `T` 后训练之前的那个检查点。`B` 就是 `anchor` 时，单教师的 delta 等同于普通蒸馏。任意符号的权重、每个 delta 的 `scales`、相同成员的合并以及零概率约定是我们加的，不是论文内容。

**证据与反证。**
- 三教师：delta 的 Math 宏平均比 endpoint 高 4.11 个百分点，但提升全部来自 AIME 2025 的 30 道题贪心解码（30.67 对 17.33）。AMC 持平，MATH-500 低 1.0 个百分点，Science/IF 低 1.29 个百分点。
- 两教师：宏平均基本持平（Math 29.10 对 28.96），但 delta 在 MATH-500 上更差，两次实验分别低 3.4 和 5.4 个百分点（28.64 对 34.04）。
- 路由：交错路由下五项平均只差 0.62 个百分点。分阶段路由下 delta 在两种顺序中都更高（+5.68 和 +1.60），但 10 个配对检验里只有 1 个 p<0.05（0.047），校正后不成立。
- ExOPD 的支持更广：在 2610.13521 的六个设置中都高于普通 MOPD（例如 45.53 对 42.71）。那里它是别人方法的基线。
- 本仓库只验证了数值正确性，**没有**做任何模型质量实验。

**用法**（在 CPU 微型模型上实际运行过）：

```python
anchor = copy.deepcopy(student)  # 冻结副本，不能直接传正在训练的模型
teacher = TeacherEnsemble.delta(anchor, [(t1, b1), (t2, anchor)])
print(teacher.names, teacher.weights.tolist())
# ['teacher0', 'base0', 'teacher1'] [1.0, -1.0, 1.0]   （anchor 恰好抵消，少一次前向）
print(teacher.check_target(ids, effective_vocab=len(tok)))  # 训练前手动检查一次
run = build_run(exp, train_dataset=data, model=student, processing_class=tok, teacher_model=teacher)
record = run.train()  # record["teacher_model"] 记录成员名、权重和模型标识
```

按 prompt 路由只有离线路径：`MultiTeacherBatch(..., weights=[K, B], normalize=False).aggregated("product")`。

**限制。**
- 成员会被原地冻结。把正在训练的学生当作成员，以前会静默地什么都不学；现在第一个训练步就报错。只共享参数张量、不共享模块的模型检测不到。
- 负权重只能用于 `product` 模式，`mixture` 会报错。NaN/inf 的权重和 `scales` 一律报错。
- 正权重教师禁止的 token 概率为 0。如果只有负权重教师禁止某个 token，比值无穷大，会报错。
- 论文先把所有模型限制在有效词表内再合成。TRL 的损失覆盖整个词表，只屏蔽教师会让反向 KL 变成无穷大，所以这里不屏蔽。请用 `check_target` 检查：目标出现 NaN，或任一位置的填充行概率超过 1e-3（我们定的默认值），都会报错。训练过程不会自动检查。
- 论文用采样 token 的奖励估计梯度；TRL `beta=1` 用全词表逐状态反向 KL。目标相同，估计量不同，不能算复现论文训练。
- 不同检查点的 logit 温度差异没有校准。
- 每个成员多一次前向和一份输出头，显存随教师数增长。带 `final_logit_softcapping` 的成员不能用于 TRL 路径。
- 不支持 `PeftModel` 成员，会报错。先用 `copy.deepcopy(peft_model).merge_and_unload()` 合并；直接合并会原地改掉底座。
- 带符号模式在 TRL 路径和 `check_target` 中用 fp32 计算；`forward()` 用的是成员自己的 logits，bf16 成员的 logits 已经舍入过。
- CPU 上 `bf16=True` 时，TRL 1.18 的损失在 autocast 之外以 fp32 计算（已测试）。如果损失在 bf16 autocast 内运行，`w·h` 和输出头会被舍入。
- 未测试：GPU/Triton、其他设备上的 autocast、分布式。

## 缺陷修复

### 审计缺陷修复(core / state / evaluation / rewards / rollout / optim)

**这些修复会改变旧配置的结果。** `MathVerifier` 的分数与奖励、`prefix_match_scorer`、`greedy_generate` 都可能不同，请用同一版本重新评测。编号是内部审计清单的序号，与 `tests/research_rl/test_audit_fixes.py` 里的注释对应。

**问题。** 这一节不涉及新论文,修的是程序审计中已重现的缺陷。共同点是「安静地给出错的东西」:旧结果被清空、检查点被跳过、正确答案判错、遮罩被广播。

**修了什么**

| 编号 | 以前 | 现在 |
|---|---|---|
| 010-2 / 011-1 | `ExperimentRecorder(cfg)` 直接清空旧的 `metrics.jsonl` / `record.json` | 留下 `*.prev`;另有 `ExperimentRecorder.reopen(cfg)` 可对既有记录补记评估,不改动其他字段 |
| 010-3 | 最新检查点的状态文件损坏时,安静退回较旧的 | 抛 `CheckpointError`,并指出可用的较旧检查点 |
| 010-4 | 续训后 `final_metrics` 回报发散前的旧值 | NaN / ±inf 会还原进历史 |
| 010-5 | `"abc\n"`、`../../x` 形式的 algorithm 可成为目录名 | `ConfigError` |
| 010-7 | `load_components(strict=True)` 缺整个文件时返回 `[]` | `CheckpointError` |
| 011-2 / 060-1 | `StateStore.step` 写回失败后永久锁死 | 自动释放,store 可继续使用 |
| 011-3 | bf16 的 fast 状态停滞时没有警告 | 每个速率对照自己的保存 dtype 检查 |
| 022-4 | bootstrap 内存随样本数线性增长 | 分批抽样,数值逐比特相同 |
| 045-1 | 同一参数有多个名称时,更新规则套用多次 | 构造时拒绝 |
| 045-2 | 加载失败后残留别次运行的 Adam 动量与步数 | 全部成功或全部还原(含 inner 优化器) |
| 051-1 | `#### Step 1` 这种标题盖过后面的 `Answer: 5` | 标题会被跳过(规则见下) |
| — | `#### 7 or 999` 对答案 7 判对 | 判为 `incorrect` |
| 052-1 / 052-2 | 没有 loss token 的样本被算成有信号 | 一律看 `completion_mask` |
| 060-2 | 不同批量的样本被并成同一个 | 缺省 id 改为 `call<k>/<i>` |
| 060-3 / 060-4 / 060-5 | 长度 1 的遮罩被广播;停止几率被当成 True;标量 tensor 成本报错 | 前两者报错;标量 tensor 比照 float |

**`####` 何时算标题**

- 文本开头且后面还有内容:`#### Step 1`、`#### Let's add`、`#### 解题步骤:`。
- 标号加标题:`#### 1. Add`、`#### (a) Add`、`#### 1st step`。这种只有在它**后面**另有答案或文本标题时才算标题。所以前文写过 `The answer is 17` 时,`#### 18. That is the total.` 仍以 18 计分。
- 全部都是标题时,采用 `\boxed` 或 `answer is` 等其他截取器的结果。但 `the answer is positive` 这类纯文本叙述不算数,此时保留 `#### Yes`。

**证据。** 测试在 `tests/research_rl/test_audit_fixes.py`,共 146 项。放到修改前的程序上有 90 项失败、56 项通过;通过的主要是「正常情况不变」的对照。参照值来自独立来源:一次抽完整个索引矩阵的 bootstrap、EMA 的闭式解、逐 token 枚举、SGD 位移的手算值、没有经历失败加载的对照优化器。

**反面证据。** 标题判断有代价。我用 16 种句子的所有 1 到 3 句组合,配 5 种标准答案,共 21840 例,与旧版比较:832 例由错变对,485 例由对变错。后者全属两类:文本答案之外别处另有数字答案,以及标号 `####` 后面另有数字答案。这是人造组合,不代表真实输出的比例。

**用法(已实际运行)**

```python
v = MathVerifier()
v.verify("#### Step 1: add\n2+3=5\n\n**Final Answer:** 5", "5").status  # correct
v.verify("The answer is 17.\nWait no.\n#### 18. That is the total.\nHope", "18").status  # correct
v.verify("#### 7 or 999", "7").status                                   # incorrect

# 对既有的 run 补记评估:其他字段与文件都不变,不需要 finalize()
later = ExperimentRecorder.reopen(cfg)
later.add_evaluation("math", {"accuracy": 0.5}, step=1)
```

**限制**

- `*.prev` 只保留一代。只有模型、数据集或 `set_extra` 字段而没有结果的记录,不会盖掉已存在的 `*.prev`。
- `resume_from` 是给续训用的:模型、数据集、步数与额外字段由续训的训练器重新写入,不会自动带过来。补记评估请用 `reopen`。
- 多候选检测只认得同一行上,紧接在 `or`、`and`、`vs` 或逗号后的纯数字(中间可夹 `else`、`even`、`possibly` 等字)。`7 dollars or 999 dollars`、`7 or x`、`7; 999`、`7 or` 换行 `999` 仍以第一个计分,训练时策略仍可能利用。
- `#### Yes` 后面还有内容、而别处另有数字答案时,会采用数字。`#### Step 1` 后面的 `The answer is Paris` 不会被采用,`Answer: Paris` 则会。
- 以符号、表情符号或无标点的单一字母、数字开头的标题(`#### ✅ Final Answer`、`#### A quick check`)不会被辨识。
- 加载失败时的还原靠重设属性。自定义规则或优化器若就地修改张量,或自带子优化器(如 `optim_lab` 的 Muon 混合),该部分不会还原。
- 这些修复没有测过对真实模型训练质量的影响,也没有测过 CUDA 与多进程(NOT_TESTED)。
