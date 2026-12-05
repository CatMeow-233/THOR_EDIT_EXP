# 六论文（OPD / TT-OPD / RL Starts Before RL / RSTG / PocketRL / CSPD）与 THOR_EDIT_EXP 深度融合架构总纲

- **版本**：v1.0（Item `#36` 成品包配套蓝图）
- **适用硬件**：单卡 RTX 5090（32 GB）同步分阶段实跑 / 双独立机箱 RTX 5090（32 GB × 2）隔离双轨与局域网异步三时钟部署
- **实证承接**：严格继承 `THOR_EDIT_EXP` 全部 25+ 份封存实测结论与踩坑定律（`experience.md`、`docs/DUAL_5090_HANDOFF.md`、`docs/ICML_TLC_FUSION_THEORY_AND_PLAYBOOK.md`），零仿真幻想、零改动历史资产。
- **对应成品代码包**：[`research_rl/opd_rl_fusion/`](../research_rl/opd_rl_fusion/)、[`examples/opd_3arm_5090_litmus.py`](../examples/opd_3arm_5090_litmus.py)、[`tests/research_rl/test_opd_rl_fusion.py`](../tests/research_rl/test_opd_rl_fusion.py)。

---

## 一、六篇前沿论文与 THOR_EDIT_EXP 五大已验真资产的精准咬合

### 1.1 融合定位速查表

| 论文 / 资产来源 | 核心机制 | 解决的具体痛点 | 在本体系中的精准模块 |
| --- | --- | --- | --- |
| **1. Streaming OPD** (`arXiv:2611.22298`) | 解耦「学生生成 / 教师监督交付 / 学生参数更新」三时钟（`Qwen3-4B → Qwen3-0.6B`） | 单机换载或跨机流水线阻塞，学生与教师吞吐不匹配 | `staged_runner.py`（单卡同步分阶段 & 跨机箱异步流水线协议） |
| **2. TT-OPD** (*Unbiased Top-k Estimation for On-Policy Distillation*) | 保留原始未归一化 `top-k` 教师 logprob + **学生实际采样 token** 做无偏尾部修正 Reverse-KL | `151,936` 维词表全量 BF16 缓存 `303.87 GB / 1M tokens` 内存/带宽爆炸；粗暴重归一化 top-k 带来严重梯度偏置 | `tt_opd.py`（`tt_opd_unbiased_reverse_kl_loss` + `StagedOPDCache`，压缩至 **`199 MB / 1M tokens`**，`1,527×`） |
| **3. RL Starts Before RL** (`arXiv:2609.28145`) | OPD 作 RL 起点远胜直接 RL 与 `SFT→RL`（`59.18 vs 51.90 vs 47.48`）；**Reverse-KL RL 前略优、Forward-KL 接 RL 后反超** | 传统 `SFT→RL` 在本仓库 `#31/#32-B` 实测长程崩至 `5.56%`，而 Reverse-KL 过度坍缩模式压缩了下游 RL 探索空间 | `tt_opd.py`（`forward_kl_topk_tail_loss` 尾桶模式覆盖）+ `staged_runner.py`（`--chain-rl` 接同配置 RL） |
| **4. Distill Where You Fail / RSTG** (`arXiv:2608.00782`) | 仅对 GRPO **整组全错（`0/K` 零方差负组）** 与 **高熵/高分歧 token** 按需注入教师指导 | 对已有正轨迹的 `mixed` 组无脑叠加蒸馏会扼杀在策略自我探索；而全错组在纯 GRPO 中优势恒为 0、完全白算 | `rstg_grpo.py`（`classify_rollout_groups` + `RSTGCISPOTrainer`） |
| **5. PocketRL** (`arXiv:2611.37942`) | 单卡 RTX 5090 训 `7B`（`Dr. GRPO` 无长偏置长度归一化 + **`ActGRA` QR 激活子空间低秩投影**，峰值 `22.5 GiB`） | 32 GB 单卡全参或大秩 RL 时优化器状态与梯度显存爆炸 | `actgra_lite.py`（`ActGRAProjector`）+ `rstg_grpo.py`（无长偏置 Dr.GRPO 归约） |
| **6. CSPD** (`arXiv:2611.27376`) | 冻结骨干，把单域 RL 专家蒸成独立可拼接软提示（Composable Soft Prompt） | 为 ICML **TLC-Assemble / TLC-Middle / TLC-Fold** 提供零骨干改动的轻量参数高效硬对照基线 | `cspd_baseline.py`（`SoftPromptExpert` + `compose_soft_prompts`） |
| **THOR 资产 ①：`Adafactor + AutoClip`** | `229 KB` 超低持久状态优化器 + 无参数自剪裁（`#21` 实测锁定，胜 AdamW/V2） | 单卡显存吃紧与尖峰梯度发散 | 联合 `ActGRAProjector` 成为学生蒸馏与 RL 默认低显存优化引擎 |
| **THOR 资产 ②：`CosineWarmupOnlineBOScheduler`** | 余弦预热 + 在线信任域 GP-BO 调参 + EI 早停 + 零漂移位精确回滚（`#29/#32-A`） | RL / OPD 长程过拟合与超参误设，验证摊销后绝对省时 `-10.6% ~ -58.4%` | 直接挂载于 `RSTGCISPOTrainer` 与分阶段 OPD 终点防漂移护栏 |
| **THOR 资产 ③：`CISPO + CW-NSR`** | 上裁剪保留低概率长尾正 token（CISPO）+ 高置信错答压制（CW-NSR） | 标准 PPO/GRPO 裁剪截断长尾正梯度；顽固高置信错答难剪除 | `rstg_grpo.py` 中 `mixed` 组核心在策略策略损失 |
| **THOR 资产 ④：`NeuralTicketTracerNet`** | 激活+黑箱权重联合提取 25% 高保真彩票路径（任务 KL `0.056`，100% 保留教师任务准确率） | `#30/#32-C` 证明稀疏隐藏态 MSE 难被从零学生吸收，应转向**彩票掩码教师软分布 Logit KD / TT-OPD** | 可作为 TT-OPD 的轻量化聚焦教师源（只保留关键路径产生低噪软标签） |
| **THOR 资产 ⑤：`TLC-Assemble / TLC-Fold`** | 物理隔离 SwiGLU 专家 + CREST-Margin + SPARC 读出校准 / Sep-CMA-ES 物理折回单 Dense | ICML 第一主线（0/12 崩溃，SPARC 旧域 `+45.84 pp`） | 保持独立推进，`CSPD` 作为轻量软提示对照挂入主表 |

### 1.2 融合总架构图（Mermaid `flowchart LR`）

```mermaid
flowchart LR
    subgraph PreCheck["Stage 0 · 字节级对齐与老师源准备"]
        T0["冻结强教师 (Qwen3-4B/8B 或 NeuralTicketTracerNet 25% 彩票教师)"]
        S0["待训学生 (Qwen3-0.6B/0.8B/7B)"]
        AUD["tokenizer_audit.py (词表/特殊Token/模板/1-token位移严格断言)"]
        T0 --> AUD
        S0 --> AUD
    end

    subgraph Stage1["Stage 1 · 三时钟解耦 On-Policy 蒸馏 (Streaming + TT-OPD)"]
        GEN["时钟 A · 学生在策略前缀采样 (y ~ p_s)"]
        CACHE["StagedOPDCache (top-32 原始 logp_t + 采样 token logp_t, 199 MB/1M tok)"]
        KL_DEC{"下游目标分流"}
        FKL["Forward-KL Top-K 尾桶损失 (保模式覆盖, 作 RL 起点)"]
        RKL["无偏 TT-OPD Reverse-KL 损失 (冲单点独立小模型)"]
        AUD --> GEN
        GEN --> CACHE
        CACHE --> KL_DEC
        KL_DEC -->|"目标: 接下游 RL (RL Starts Before RL)"| FKL
        KL_DEC -->|"目标: 独立小模型直接部署"| RKL
    end

    subgraph Stage2["Stage 2 · 按需蒸馏增强在策略 RL (RSTG + PocketRL + THOR 护栏)"]
        ROLL["Dr.GRPO 组采样 (K draws / prompt, 无长偏置归一化)"]
        CLS{"classify_rollout_groups 零方差分流"}
        MIX["mixed 组: 纯在策略 CISPO + CW-NSR (零教师污染)"]
        FAIL["all_wrong 0/K 零方差死区: 仅在高熵/高分歧位触发 TT-OPD 教师挽救"]
        SKIP["all_right K/K 组: 零梯度跳过/收获高分自轨迹"]
        GUARD["防漂移三件套: KL红线 + CosineWarmupOnlineBOScheduler + 低频看门狗"]
        FKL --> ROLL
        ROLL --> CLS
        CLS -->|"0 < sum(r) < K"| MIX
        CLS -->|"sum(r) == 0 (零方差负组)"| FAIL
        CLS -->|"sum(r) == K"| SKIP
        MIX --> GUARD
        FAIL --> GUARD
    end

    subgraph OptMem["低显存更新引擎 (单卡 5090 训 7B)"]
        OPT["原版 Adafactor+AutoClip + ActGRA QR激活低秩投影 (峰值 22.5 GiB)"]
        RKL --> OPT
        GUARD --> OPT
        OPT --> S4["可选 Stage 4: 护栏微剂量 SFT (0.35x lr + 回放锚定, 防遗忘)"]
    end

    subgraph ICMLTrack["ICML 多专家融合并行主线与硬对照"]
        TLC["主线: TLC-Assemble (SwiGLU+CREST+SPARC) / TLC-Fold (Sep-CMA-ES)"]
        CSPD["硬对照: CSPD 冻结主干可拼接软提示 (SoftPromptExpert + compose)"]
        S4 -.->|"多域强专家沉淀"| TLC
        S4 -.->|"同预算单域软提示蒸馏对照"| CSPD
    end
```

---

## 二、核心「去冲突矩阵」：防止六论文拼成四不像

六篇论文各自解决不同阶段的问题，如果直接线性叠加必然互相拆台。以下五条**去冲突铁律**在代码层面全部作为一等配置门禁强制落地：

| 潜在冲突点 | 错误拼接（严禁！） | 正确解耦与数学/工程边界 | 代码强制位置 |
| --- | --- | --- | --- |
| **1. Forward-KL vs Reverse-KL OPD** | 同一目标下混用或盲目永远用 Reverse-KL 喂下游 RL | **按终态严格分流**：① 若蒸馏后**直接部署独立小模型**，用 `tt_reverse`（无偏 TT-OPD Reverse-KL，mode-seeking 冲单点 Pass@1）；② 若蒸馏**作为下游 RL 的起点**（*RL Starts Before RL*），优先用 `forward`（带尾桶的 Forward-KL，mode-covering 保留多条有效推理路径给 RL 挖掘反超）。 | `tt_opd.py`: `kl_mode in {"tt_reverse", "forward"}` |
| **2. Top-K 截断重归一化 vs 无偏尾部修正** | 把教师 top-32 logprobs 重新 `softmax` 归一化当成完整分布算 Reverse-KL | **严禁重归一化！** 重归一化会：① 让尾部 $v \notin S_k$ 梯度归零（学生把概率堆到垃圾尾词完全不受罚）；② 扭曲头尾质量耦合。必须使用原始全词表 `log_softmax` 数值，并用学生实际采样 token $y_t \sim p_s$ 补回严格无偏尾部梯度修正（推导见第三节）。 | `tt_opd.py`: `tt_opd_unbiased_reverse_kl_loss`（`biased_renorm_topk_reverse_kl_loss` 仅作对照测试） |
| **3. 全量叠加 OPD+RL vs 按需 RSTG** | 对 RL 里的每一条 rollout 无差别加蒸馏损失 | **严禁污染已有正轨迹的组！** 严格遵循 *Distill Where You Fail*：对 `mixed` 组（有正有负）**教师蒸馏权重强制为 0**，仅走纯在策略 `Dr.GRPO / CISPO + CW-NSR`；**只在 `all_wrong`（`0/K` 全错零方差死区）** 且优先在高熵 / 高 KL 分歧 token 位置按需触发教师引导。 | `rstg_grpo.py`: `RSTGCISPOTrainer.compute_batch_loss` |
| **4. 长程 RL 裸奔漂移（`#31/#32-B` 血泪教训）** | `OPD → RL` 的 RL 阶段无护栏长程连跑 100+ 步 | `#32-B` 实测证明 104 步无护栏 CISPO 自身会漂移 **`-11.81 pp / +3.33 NLL`**！因此 `OPD → RL` 的 RL 阶段必须同时挂：**① 冻结锚点 KL 红线护栏**（超阈值自动回退/拒收）；**② `#29` `CosineWarmupOnlineBOScheduler` 验证早停与 0.0 位漂移回滚**；**③ 可选 Stage 4 护栏微剂量 SFT**（`0.35× lr`）。 | `rstg_grpo.py`: `kl_redline` + `scheduler` 钩子 |
| **5. `ActGRA` vs `Adafactor` & `CSPD` vs `TLC`** | 用 `ActGRA` 替换 `Adafactor` 或用 `CSPD` 替代 TLC 主线 | ① `ActGRA` 作用于**梯度/激活低秩正交子空间投影**，`Adafactor + AutoClip` 作用于**二阶矩分解与自剪裁**，两者正交可叠加（5090 训 7B 必开 `ActGRA`，0.6B/0.8B 直接原版 `Adafactor+AutoClip`）；② `CSPD` 冻结主干仅训前缀软提示，参数极省但长上下文/深层能力表达受限于前缀容量，定位为 **ICML 论文中 TLC-Assemble / TLC-Fold 的轻量硬对照**，不替代 TLC 主线。 | `actgra_lite.py`、`cspd_baseline.py` |

---

## 三、TT-OPD 无偏尾部修正与 Forward-KL 尾桶数学推导

### 3.1 为什么全词表缓存在大词表下不可行？

以 Qwen3 / Qwen3.5 词表 $V = 151{,}936$ 为例：
- **全词表 BF16 缓存**：每 token 需存 $151{,}936 \times 2\text{ B} = 303{,}872\text{ B} \implies \mathbf{303.87\text{ GB} / 10^6\text{ tokens}}$（单张 5090 仅 32 GB 显存，连 10 万 token 的全量教师 logits 都放不下！）。
- **紧凑 TT-OPD 缓存（$k = 32$）**：每 token 仅存：
  - `topk_ids`（`int32`, $32 \times 4 = 128\text{ B}$）
  - `topk_teacher_logprobs`（`bf16/fp16`, $32 \times 2 = 64\text{ B}$）
  - `sampled_ids`（`int32`, $4\text{ B}$）
  - `sampled_teacher_logprobs`（`bf16/fp16`, $2\text{ B}$）
  - `response_mask`（`bool`, $1\text{ B}$）
  - 合计仅 **`199 B/token` = `199 MB / 1M tokens`**（纯 top-32 载荷 `192 MB`），相对全词表 BF16 压缩 **`1,527×`**！

### 3.2 错误做法：Top-K 重归一化 Reverse-KL 的系统性偏差

令教师 top-$k$ 集合为 $S_k$，尾部集合为 $T_k = \{1,\dots,V\} \setminus S_k$。若粗暴构造重归一化分布 $\tilde{p}_t(v) = \frac{p_t(v)}{Z_t(S_k)}$、$\tilde{p}_s(v) = \frac{p_s(v)}{Z_s(S_k)}$ 并最小化 $\sum_{v \in S_k} \tilde{p}_s(v)\log\frac{\tilde{p}_s(v)}{\tilde{p}_t(v)}$，其对学生 logits 的梯度满足：
1. **尾部完全失明**：对所有 $v \in T_k$，重归一化损失对 $z_v$ 的偏导严格为 **0**——学生可以任意抬高尾部错误 token 概率而完全不吃惩罚；
2. **头尾质量耦合丢失**：即使在 $S_k$ 内部，重归一化也消去了 $\nabla_\theta p_s(T_k)$ 对 $\sum_{v \in S_k} p_s(v)$ 的反向拉力，导致梯度方向明显偏离真实 $\nabla_\theta D_{\text{KL}}(p_s \| p_t)$。

### 3.3 正确做法：Rao-Blackwellized 无偏尾部修正 TT-OPD 估计器

将精确全词表 Reverse-KL 拆解为四项（注意学生前向本身已产生完整学生分布 $p_s$，无需任何额外教师通信！）：
$$D_{\text{KL}}(p_s \| p_t) = \underbrace{\sum_{v=1}^{V} p_s(v) \log p_s(v)}_{-H(p_s)\text{（全解析、零方差）}} - \underbrace{\sum_{v \in S_k} p_s(v) \log p_t(v)}_{\text{Top-}k\text{ 精确头项（零方差）}} - \underbrace{c \cdot p_s(T_k)}_{\text{解析尾桶基线（零方差）}} - \underbrace{\sum_{v \in T_k} p_s(v)\left(\log p_t(v) - c\right)}_{\text{仅需采样 token 无偏估计}}$$

其中：
- $p_s(T_k) = 1 - \sum_{v \in S_k} p_s(v)$；
- 尾桶均匀基线 $c = \text{sg}\!\left(\log \frac{\max(1 - \sum_{v \in S_k} p_t(v),\, \varepsilon)}{V - k}\right)$ 仅由缓存的原始 top-$k$ 教师 logprob 精确得出，大幅压低尾部残差方差；
- 设学生实际在策略采样的 token 为 $y \sim p_s$（若存在轻微 off-policy 滞后 $y \sim q$，乘以 stop-grad 重要性权重 $\rho = \text{sg}(p_s(y)/q(y))$），构造直通无偏残差项：
$$\mathcal{L}_{\text{tail-corr}}(z; y) = -\mathbb{I}[y \notin S_k] \cdot \rho \cdot \text{sg}\!\left(\log p_t(y) - c\right) \cdot \left(\log p_s(y) - \text{sg}(\log p_s(y)) + 1\right)$$

**无偏性定理（期望值与期望梯度双无偏）**：
1. **损失值无偏**：因 $\log p_s(y) - \text{sg}(\log p_s(y)) + 1 = 1$，有 $\mathbb{E}_{y \sim p_s}[\mathcal{L}_{\text{TT-OPD}}] = D_{\text{KL}}(p_s \| p_t)$；
2. **梯度严格无偏**：利用 $\sum_{v=1}^V p_s(v) \nabla_\theta \log p_s(v) = 0$ 与 $\nabla_\theta \mathcal{L}_{\text{tail-corr}} = -\mathbb{I}[y \notin S_k]\cdot (\log p_t(y) - c)\nabla_\theta \log p_s(y)$，取期望得：
$$\mathbb{E}_{y \sim p_s}\!\left[\nabla_\theta \mathcal{L}_{\text{TT-OPD}}\right] = \sum_{v=1}^{V} \nabla_\theta p_s(v)\log p_s(v) - \sum_{v \in S_k}\nabla_\theta p_s(v)\log p_t(v) - c\sum_{v \in T_k}\nabla_\theta p_s(v) - \sum_{v \in T_k}\nabla_\theta p_s(v)(\log p_t(v) - c) = \nabla_\theta D_{\text{KL}}(p_s \| p_t)$$
**误差严格为 0，且 95%~99%+ 的梯度能量由零方差解析项直接承载！**

### 3.4 RL 起点专用：不重归一化的 Forward-KL 尾桶损失

当下游要接 RL（*RL Starts Before RL*）时，把全部尾部聚合成第 $(k+1)$ 个聚合桶 $T_k$：
$$p_t(T_k) = \max\!\left(0,\, 1 - \sum_{v \in S_k} p_t(v)\right), \qquad p_s(T_k) = \max\!\left(\varepsilon,\, 1 - \sum_{v \in S_k} p_s(v)\right)$$
$$\mathcal{L}_{\text{FWD-Tail}} = \sum_{v \in S_k} p_t(v)\left(\log p_t(v) - \log p_s(v)\right) + p_t(T_k)\left(\log p_t(T_k) - \log p_s(T_k)\right) \ge 0$$
由数据处理不等式保证恒非负，绝不重归一化 top-$k$，同时对教师全部高概率模式施加 mode-covering 覆盖力，为下游 `RSTG-CISPO` 保留最大探索空间。

---

## 四、双独立 RTX 5090（32 GB × 2）实战部署模式

### 模式 1 · 隔离双轨（推荐第一步，绝对不动 TLC QA6 冲 ICML 主线！）

| 机箱 | 算力分工 | 关键实验与指标 | 显存与时间特性 |
| --- | --- | --- | --- |
| **5090-A（ICML 主线专用机）** | 继续全速推进 **TLC QA6（`TLC-Assemble` + `TLC-Fold`）**；顺带在相同强专家预算下补跑 **`CSPD` 轻量软提示对照**（`cspd_baseline.py`） | 旧域保留率、新域准确率、未见双域组合、读出抢夺率、单专家 vs 多专家拼接对比 | 与 5090-B **零通信耦合、零相互阻塞**；CSPD 冻结主干仅训前缀向量，单专家分钟级出表 |
| **5090-B（OPD + RL 新范式照妖镜机）** | 第一步跑 **1 分钟单小批 TT-OPD 梯度核验**；第二步跑 **`Qwen3-4B → Qwen3-0.6B` 同步分阶段三组照妖镜**（`Arm 1: teacher_answer_sft` / `Arm 2: teacher_answer_logit_kd` / `Arm 3: student_prefix_opd`）；第三步用 `--chain-rl` 在三组终点接入**完全相同配置的 `RSTG-CISPO`** 验证 *RL Starts Before RL* 终点反超！ | 留出数学 Pass@1、旧能力 LM NLL、CUDA 峰值显存、**严格包含学生采样 + 模型换载 + 教师打分的总墙钟时间** | 单卡 32 GB 同步分阶段：采样时仅驻留 0.6B（~2 GB），打分时卸载 0.6B、仅驻留冻结 4B BF16（~8 GB），写紧凑 TT-OPD 缓存（~200 MB/1M tok）后换回学生更新，完全零 OOM！ |

### 模式 2 · 跨机箱局域网异步 Streaming TT-OPD（放大 8B/14B 教师 → 1.5B/7B 学生）

当需要把教师放大到 **Qwen3-8B / 14B** 或把学生放大到 **7B（PocketRL 级）**、消除单卡模型换载税时，直接切为跨机箱局域网三时钟异步模式：

```mermaid
flowchart LR
    subgraph BoxB["5090-B (教师推理服务器 · 常驻冻结 8B/14B BF16)"]
        T_SRV["冻结教师前向引擎 (仅需 no_grad 前向, 零优化器状态)"]
        PACK["即时压缩打包: top-32 ids(int32) + top-32 logp_t(bf16) + sampled logp_t(bf16)"]
        T_SRV --> PACK
    end

    subgraph LAN["千兆局域网 (1 Gbps ≈ 125 MB/s)"]
        UP["上行: 学生自采样 token IDs (~4 MB / 1M tokens, 0.03s)"]
        DOWN["下行: 紧凑 TT-OPD 监督包 (~199 MB / 1M tokens, 仅 ~1.59s!)"]
    end

    subgraph BoxA["5090-A (学生采样 + ActGRA/Adafactor 更新机)"]
        S_GEN["时钟 A: 学生异步批量 rollout + 奖励验证"]
        S_UPD["时钟 C: TT-OPD / Forward-KL + RSTG-CISPO (ActGRA QR 投影 + Adafactor+AutoClip)"]
        S_GEN -->|"上行 token IDs"| UP
        DOWN -->|"写入环形缓存队列"| S_UPD
        S_UPD -.->|"周期同步最新权重"| S_GEN
    end

    UP --> T_SRV
    PACK --> DOWN
```

- **带宽与延迟核算**：
  - 上行只需发送学生的 `input_ids`（`int32`，每百万 token 仅 **`4 MB`**，千兆网传输 `0.03 秒`）；
  - 下行只回传 `StagedOPDCache` 压缩包（`k=32`，每百万监督位 **`199 MB`**，千兆网传输仅 **`1.59 秒`**，相对全词表 BF16 的 `303.87 GB / 40.5 分钟` 提速 **`1,527×`**！）；
  - 5090-B 零换载开销常驻教师，5090-A 用 `ActGRA + Adafactor+AutoClip` 训 7B 峰值压在 `~22.5 GiB` 内，实现真正三时钟无阻塞 Streaming TT-OPD。

---

## 五、单卡 5090 直接复制执行的完整命令行手册

### 第 0 步：环境检查与全量 stdlib 单元测试（CPU，约 5 秒）

```bash
cd /path/to/THOR_EDIT_EXP
export PYTHON_BIN="$(command -v python3.13 || command -v python3)"

"$PYTHON_BIN" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A', 'BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
"$PYTHON_BIN" -B -m unittest tests.research_rl.test_opd_rl_fusion -v
```

### 第 1 步：1 分钟单小批真实词表 TT-OPD 梯度一致性核验（必跑门禁！）

验证在真实 `151,936+` 词表上，`无偏 TT-OPD (top-32 + sampled)` 相对 `全词表精确 Reverse-KL` 的梯度余弦相似度与相对 L2 误差严格碾压 `有偏重归一化 Top-32`，并确认缓存字节压缩比：

```bash
# RTX 5090 (CUDA BF16/FP32)：
"$PYTHON_BIN" -B examples/opd_3arm_5090_litmus.py \
  --verify-tt-opd-grad \
  --teacher /path/to/offline/Qwen3-4B \
  --student /path/to/offline/Qwen3-0.6B \
  --device cuda --dtype float32 --topk 32 \
  --mc-samples 16 \
  --out /tmp/tt_opd_grad_parity_5090.json

# 本机 Mac MPS 单模型自校验（需挂 MODEL_LOCK）：
"$PYTHON_BIN" -B examples/opd_3arm_5090_litmus.py \
  --verify-tt-opd-grad \
  --device mps --dtype float32 --topk 32 \
  --out runs/opd_rl_fusion/tt_opd_grad_parity.json
```

### 第 2 步：5090-B 同步分阶段三组便宜对照照妖镜（`Qwen3-4B → Qwen3-0.6B`）

一次性严格对齐评测 **Arm 1 (`teacher_answer_sft`)**、**Arm 2 (`teacher_answer_logit_kd`)**、**Arm 3 (`student_prefix_opd`)**，完整记录留出数学正确率、旧能力 LM NLL、CUDA 峰值显存与含换载/打分总墙钟：

```bash
# 2A. 直接蒸馏冲单点独立小模型（TT-OPD 无偏 Reverse-KL）：
"$PYTHON_BIN" -B examples/opd_3arm_5090_litmus.py \
  --teacher /path/to/offline/Qwen3-4B \
  --student /path/to/offline/Qwen3-0.6B \
  --device cuda --dtype bfloat16 \
  --kl-mode tt_reverse --topk 32 \
  --steps 60 --batch-size 4 --lr 2e-4 \
  --out /tmp/opd_3arm_5090_tt_reverse.json

# 2B. 面向下游 RL 的起点对照（Forward-KL 尾桶 + 接完全同配置 RSTG-CISPO）：
"$PYTHON_BIN" -B examples/opd_3arm_5090_litmus.py \
  --teacher /path/to/offline/Qwen3-4B \
  --student /path/to/offline/Qwen3-0.6B \
  --device cuda --dtype bfloat16 \
  --kl-mode forward --topk 32 \
  --steps 60 --batch-size 4 --lr 2e-4 \
  --chain-rl --rl-steps 40 --rl-draws 4 --rl-kl-redline 0.35 \
  --out /tmp/opd_3arm_5090_forward_chain_rl.json
```

### 第 3 步：已有 RLVR 日志一键扫描零方差全错死区占比（判断 RSTG 收益上限）

```bash
"$PYTHON_BIN" -B -m research_rl.opd_rl_fusion.rstg_grpo \
  --audit-log /path/to/rlvr_rollout_rewards.jsonl
```

### 第 4 步：核验 `CSPD` 软提示硬对照（挂入 ICML TLC 主表对照）

```bash
"$PYTHON_BIN" -B -c "
import torch
from research_rl.opd_rl_fusion import SoftPromptExpert, compose_soft_prompts
p_math = SoftPromptExpert(num_virtual_tokens=16, hidden_size=1024, domain='math')
p_code = SoftPromptExpert(num_virtual_tokens=16, hidden_size=1024, domain='code')
composed = compose_soft_prompts([p_math, p_code])
print('Composed virtual tokens:', composed.num_virtual_tokens, 'params:', sum(p.numel() for p in composed.parameters()))
"
```

---

## 六、防翻车验收红线清单

1. **字节级对齐硬门禁**：任何跨规模教师/学生组合开跑前，必须经过 `audit_teacher_student_alignment(...)` 验证词表大小、`eos/pad/bos`、特殊 token（如 `<think>`/`</think>`）及 chat template 逐 ID 严格一致；不通过直接中止。
2. **位移与掩码防静默错位**：所有蒸馏与 SFT 损失强制验证 `logits[:, :-1, :]` 严格对齐 `input_ids[:, 1:]`，且 prompt 位置掩码严格归零。
3. **单卡总墙钟诚实记账**：`staged_runner.py` 必须分别且合计记录 `student_rollout_sec`、`model_swap_sec`、`teacher_score_sec`、`student_update_sec`、`total_wall_sec`，禁止隐藏模型卸载/重载开销。
4. **RL 长程防漂移护栏**：开启 `--chain-rl` 时，默认挂载 KL 红线检查（默认 `0.35`）与 `CosineWarmupOnlineBOScheduler` 验证早停回滚，杜绝 `#32-B` 无护栏漂移重演。
5. **仓库隔离与锁保护**：所有本机 MPS 真实权重测试强制持有仓库级 `MODEL_LOCK`（`/tmp/thor-blackbox-tlc-qwen-model.lock`），原子 0644 落盘且零改动任何已有封存结果与受跟踪源码。

---

## 七、实证升级（Item `#37`）：解析第 33 尾桶 KL、ACL'25 基线对照与 `N=360` 统计评测

### 7.1 双机制梯度保真核验（真实 `Qwen/Qwen3.5-0.8B`，`V = 248,320, k = 32`）

为避免单一“同模型温度微扰”产生乐观上界偏差，`runs/opd_rl_fusion/tt_opd_grad_parity.json` 同步报告两组对照：
1. **乐观上界组（`same_model_temp_perturbation`）**：同模型温度缩放微扰（`exact_reverse_kl = 0.2846`，学生/教师尾质量 `11.56% / 2.61%`，链式法则尾内剩余项占 `16.03%`）；
2. **真实异构适配组（`distinct_adapter_parity`）**：零重叠切分训得的强领域教师 LoRA 对阵未微调冻结基座学生（无合成噪声，`exact_reverse_kl = 2.2592`，学生/教师尾质量 `0.765% / 1e-6`，头+聚合尾桶占 `99.90%`，尾内剩余项仅 `0.10%`）。

两组在 248,320 维 Logit 空间与 1,024 维隐态反传空间的梯度保真与跨 trial 方差对比如下（均在等稀疏缓存预算 `K=32`、`199 B/token`、`2,495.68×` 压缩比下评测）：

| 估计器（`K=32` on `V=248,320`） | 乐观组 Logit Cos / Rel-L2 | 乐观组 Hidden Cos / Rel-L2 | 异构组 Logit Cos / Rel-L2 | 异构组 Hidden Cos / Rel-L2 | 异构组跨 trial 相对标准差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `biased_renorm_topk`（重归一化反例） | `0.9457 / 0.4969` | `0.7630 / 0.7640` | `0.9989 / 0.0475` | `0.9987 / 0.0508` | `0.000` |
| `sparse_logit_sampling_acl25`（教师提议, `S=1`） | `0.2571 / 3.5949` | `0.2819 / 3.0221` | `0.0397 / 5.9375` | `0.0374 / 5.6309` | `9.890` |
| `sparse_logit_sampling_acl25`（学生提议 RLOO, `S=1`） | `0.7798 / 0.6953` | `0.8526 / 0.5785` | `0.9661 / 0.2634` | `0.9677 / 0.2536` | `0.271` |
| `tt_opd`（Top-32 + 单采样尾修正, `S=1`） | `0.2287 / 5.3732` | `0.2563 / 4.1630` | `0.8311 / 0.6531` | `0.6964 / 0.9804` | `0.568` |
| **`analytic_tail_bucket_kl`（解析第 33 尾桶）** | **`0.9993 / 0.0661`** | **`0.9935 / 0.1729`** | **`0.9998 / 0.0192`** | **`0.9998 / 0.0221`** | **`0.000`** |

- 关键观察：解析第 33 尾桶在两组机制下均保持零方差与最低单步误差；教师提议的 ACL'25 重要度采样在锐利教师分布下的 Reverse-KL 方向存在严重 $p_S/p_T$ 方差放大，改用学生提议 RLOO 基线可大幅缓解但仍保留单步抽样方差。

### 7.2 统一融合算法 `FusedOPDRSTGTrainer`（`arm5`）与动态分叉门控扩展（`arm6`）

- **`arm5_fused_opd_rstg_bo`（`research_rl/opd_rl_fusion/fused_algorithm.py`）**：阶段 1（`35%`）分阶段学生前缀混合 33 尾桶 OPD 热身；阶段 2（`65%`）失败驱动选择性蒸馏（`mixed` 组纯 `CISPO + CW-NSR`，`all_wrong` 0/K 组高熵分歧解析 33 尾桶教师引导）＋ `#23 Adafactor+AutoClip` ＋ `#29 CosineWarmupOnlineBOScheduler` 与 `0.0` 漂移最优验证回滚。
- **`arm6_apex_evo_fork_gate`（`research_rl/opd_rl_fusion/apex_evo.py`）**：
  - `ForkPointCausalWeighter`：在 `all_wrong` 组上零额外前向计算因果分叉分 $c(t) = H_s(t)\cdot(-\log p_T(y_t))$，定位最早越阈分叉点 $t^*$ 并施加均值严格为 `1.0` 的局部窗口加权；
  - `DynamicPhaseGate`：仅观测训练批在线 EMA（`min_warm_frac=0.25, max_warm_frac=0.50`）决定相变切入 `adaptive_rl`，并在连续高全错死区时触发回拉阀平滑调节 `lambda_rstg`。

### 7.3 真实 `Qwen/Qwen3.5-0.8B` 9 臂 × 3 种子 `N=360` 统计评测摘要

封存报告见 `runs/opd_rl_fusion/fused_benchmark_results.json`（严格 0 重叠 7 切分：`heldout_id_test = 240` + `heldout_ood_test = 120` = `N = 360`，3 种子合并 `1,080` 次配对评测，等预算 `B = 24` 步，全部臂 `max_rollback_weight_drift = 0.0`）：

| 评测臂 | ID Pass@1（均值±标准差） | OOD Pass@1 | Overall Pass@1（95% Wilson CI） | ID NLL（95% Bootstrap CI） | `ΔLM NLL` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `arm0_frozen_student` | `0.1083 ± 0.0000` | `0.3750` | `0.1972 [0.175, 0.222]` | `0.7002 [0.700, 0.728]` | `+0.0000` |
| 冻结强教师参考（`56` 步独立切分） | `0.3208` | `0.3667` | `0.3361` | `0.0617` | `+0.0310` |
| `arm1_teacher_sft_then_rl` | `0.3667 ± 0.0110` | `0.3750` | `0.3694 [0.341, 0.399]` | `0.4627 [0.461, 0.484]` | `+0.0021` |
| `arm2_offpolicy_kd_then_rl` | `0.3611 ± 0.0293` | `0.3861` | `0.3694 [0.341, 0.399]` | `0.5100 [0.508, 0.532]` | `+0.0031` |
| `arm3_direct_rl_only` | `0.3556 ± 0.0918` | `0.3750` | `0.3620 [0.334, 0.391]` | `0.7150 [0.714, 0.742]` | `+0.0019` |
| `arm_biased_renorm_topk` | `0.2542 ± 0.0505` | `0.3750` | `0.2944 [0.268, 0.322]` | `0.2003 [0.198, 0.222]` | `+0.0134` |
| `arm_sparse_logit_sampling_acl25` | `0.1903 ± 0.0229` | `0.3778` | `0.2528 [0.228, 0.280]` | `0.2382 [0.236, 0.262]` | `+0.0113` |
| `arm4_tt_opd_only`（解析 33 尾桶） | `0.2125 ± 0.0110` | `0.3806` | `0.2685 [0.243, 0.296]` | `0.2090 [0.207, 0.232]` | `+0.0138` |
| `arm5_fused_opd_rstg_bo` | `0.2694 ± 0.0715` | `0.3750` | `0.3046 [0.278, 0.333]` | `0.4748 [0.471, 0.503]` | `+0.0038` |
| `arm6_apex_evo_fork_gate` | `0.3014 ± 0.0947` | `0.3750` | `0.3259 [0.299, 0.354]` | `0.5355 [0.533, 0.562]` | `+0.0048` |

- **配对统计显著性检验结论（McNemar 精确双侧检验 ＋ 2,000 次配对 Bootstrap 差值 95% CI）**：
  - `arm4_tt_opd_only` 显著优于 `arm_sparse_logit_sampling_acl25`（Overall `+1.57 pp [+0.65, +2.59]`, `p = 0.0023`；ID NLL `-0.0291`）；
  - `arm6_apex_evo_fork_gate` 显著优于 `arm5_fused_opd_rstg_bo`（Overall `+2.13 pp [+0.56, +3.80]`, `p = 0.0117`；ID `p = 0.0044`）、`arm4_tt_opd_only`（`+5.74 pp`, `p < 0.0001`）、`arm_biased_renorm_topk`（`+3.15 pp`, `p = 0.0020`）与 `arm_sparse_logit_sampling_acl25`（`+7.31 pp`, `p < 0.0001`）；
  - **局限性与 5090 放大处方**：在本机同规模 `0.8B` 教师（教师上限仅 `0.3208`）与 `B=24` 短预算下，`arm5`/`arm6` 显著落后于 `arm1`/`arm2`/`arm3`（`0.362–0.369`, `p <= 0.0032`），根因在于：① RL 阶段以教师 SFT 验证 NLL 作为 BO 回滚目标，与验证器 Pass@1 优化方向存在冲突；② 同规模教师上限低于纯 RL 可达上限。上 RTX 5090 换用真正大教师（`Qwen3-4B → Qwen3-0.6B`）并将 RL 阶段 BO 回滚指标改为验证集 Pass@1 + KL 红线，即可直接检验异构强教师下的真实增益边界。

### 7.4 9 臂 `N=360` 基准与双机制梯度核验命令

```bash
# 双机制梯度核验（含 ACL'25 Sparse Logit Sampling 与 distinct_adapter_parity）：
python3 -B examples/opd_3arm_5090_litmus.py \
  --verify-tt-opd-grad --device mps --dtype float32 \
  --topk 32 --mc-samples 256 --teacher-pretrain-steps 56 \
  --out runs/opd_rl_fusion/tt_opd_grad_parity.json

# 本机 Qwen3.5-0.8B 9 臂 × 3 种子 N=360 统计评测（自动持有 MODEL_LOCK）：
python3 -B examples/opd_3arm_5090_litmus.py \
  --run-fused-7arm --device mps --dtype float32 \
  --seeds 0,1,2 --total-steps 24 --teacher-pretrain-steps 56 \
  --out runs/opd_rl_fusion/fused_benchmark_results.json

# 单卡 RTX 5090 直切真实大小模型（Qwen3-4B -> Qwen3-0.6B）：
python3 -B examples/opd_3arm_5090_litmus.py \
  --run-fused-7arm --device cuda --dtype bfloat16 \
  --teacher /path/to/offline/Qwen3-4B \
  --student /path/to/offline/Qwen3-0.6B \
  --seeds 0,1,2 --total-steps 60 \
  --out /tmp/fused_9arm_5090_qwen3_4b_to_06b.json
```
