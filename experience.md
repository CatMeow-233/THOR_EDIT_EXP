# 实验经验总库（`experience.md`）

> 本文件汇总 `THOR_EDIT_EXP` 在真实预训练模型 **`Qwen/Qwen3.5-0.8B`（MPS FP32，3 Seeds，严格零重叠切分与等预算照妖镜）** 上全部已独立验收的核心实验结论、Keep/Cut 决策、踩坑复盘、跨模型泛化边界与双 RTX 5090 落地铁律。所有结论均对应仓库内可复验的封存 JSON 与 SHA-256 指纹，绝不包含未经验证的仿真臆测。

---

## 0. 两条不可动摇的科研铁律

1. **科研准度绝对不能丢，野心再大也得先有个小对照组**：任何新架构、新优化器、新 RL 配方在上双 5090 大算力前，必须先跑等墙钟 / 等字节 / 等前向的极简照妖镜（3 种子，严格 0 重叠切分），打赢硬基线才准放大。
2. **不需要仿真，真正的智力来源于黑箱**：所有核心结论均在真实预训练权重与端到端行为/验证器目标下实跑验真，拒绝合成玩具与白盒线性假设；全部回滚操作强制验证 **0.0 位精确权重漂移**。

---

## 1. Keep / Cut / 条件保留总决策表（实证速查）

| 方向 / 组件 | 实证状态 | 核心数据证据（真实 `Qwen/Qwen3.5-0.8B`） | 跨模型推广结论 | 对应封存产物 |
| --- | --- | --- | --- | --- |
| **原版 `Adafactor + AutoClip`** | **KEEP（锁定）** | `229 KB` 状态、NLL `1.1302`，胜 AdamW (`1.78 MB / 1.6027`)、TriHybridOpt (`454 KB / 1.2406`)、Adafactor V2 (`451 KB / 1.1318`) | 强通用（架构无关） | `runs/real_opt_watchdog/results.json` |
| **零探针看门狗（Zero-Probe Watchdog）** | **KEEP（5090 配低频快照）** | 6/6 拦下尖峰（等墙钟 `ΔNLL -0.318`），3/3 持续退化止损省 **`28.2%–28.5%`** 墙钟（`ΔNLL -0.600`）；每步同步快照在正常训练耗 `4.2%–20.8%` | 强通用（大模型全参改低频 `K=8~16` 快照） | `runs/real_opt_watchdog/results.json` |
| **`CosineWarmupOnlineBOScheduler`（余弦预热 + 在线 GP-BO 实时调参早停）** | **KEEP（推荐主力）** | 240–300 步大样本（`320/64/96`）下**连零验证纯训练余弦都全场景省时**（`-10.6% / -4.6% / -58.4%`）；BO 开销仅 `0.86–2.36 ms`；LR 误设 `4×` 赢 **`+12.15 pp` Pass@1**；过拟合压低 **`-2.573` NLL** | **最易推广**（纯 PyTorch 优化器接口，CNN/ViT/LLM 通用；理想 LR 常规训适当放宽 `ei_stop_tol` 防偏早停） | `runs/cosine_bo_scheduler/results.json`, `runs/overnight_scaleup/cosine_bo_long.json` |
| **`NeuralTicketTracerNet`（阶段 A · 神经激活+黑箱权重 25% 彩票路径提取）** | **KEEP（剪枝/追踪强胜）** | 25% 稀疏度下 3/3 碾压 Random-25%（KL `0.487 vs 1.108`）与 Magnitude-25%（KL `0.487 vs 1.434`），任务 KL **`0.056`（压低 10×）**，**100% 保留教师任务准确率（`21.88%`）** | 高通用（换目标 Hook 层列表即可跨 Transformer/CNN/ViT 用于结构化剪枝） | `runs/ticket_tracer_distill/results.json`, `runs/overnight_scaleup/ticket_distill_long.json` |
| **彩票路径隐藏态 MSE 蒸馏到从零小模型（阶段 B）** | **HOLD（需改桥接）** | 1,024 序列×1,200 步治愈 EOS 塌缩，独立 `13.71M` 学生（小 `54.9×`）冷加载达 **`168.8 tok/s`（快 `28.4×`）**、Pass@1 `20.83%`；但从零学生拟合高方差稀疏隐藏态未赢过幅值/随机掩码 KD（NLL `8.26 vs 8.04/8.15`），且整数题存在 `"16"` 众数偏置 | **暂不直接推广**；需改走**结构化剪枝初始化学生**或**直接蒸馏掩码彩票教师软分布** | `runs/overnight_scaleup/ticket_distill_long.json` |
| **防偷懒 `RSI-RL V2` 元控制器（`π_φ*`）** | **KEEP（有验证器场景）** | 拆除 `+0.25` 固定奖 + SPARC 降级为伴随校准 + 熵正则后，SPARC 单刷 `66.7%→0%`、CISPO 恢复 **7×**（`5.6%→38.9%`），Domain C Pass@1 从 `66.67% → 83.33%±0.00%`（3/3，胜 GRPO `72.22%` 且省 40% 梯度步） | 框架通用，但强依赖外部验证器与基座容量（60 题难域 C 下 0.8B 全 5 臂贪心均平 `20%`） | `runs/rsi_rl_loop_v2/results.json`, `runs/overnight_scaleup/rsi_v2_harder_c.json` |
| **纯下游盲评 AI 评委门卫（Arm 5）** | **INSIGHT（不可单用作门卫）** | 3 个独立无记忆盲评子代理 108 轮零真值实跑：一致率 **`85.19%`**、被骗率 **`0.00%`**；但无标签自洽只强化弱模型错题习惯，且元策略学出“二阶胆小鬼避损黑客”（狂选 `SWE 66.7%` 避罚），Pass@1 卡在 `58.33%` | 必须将 AI 评委**前移到上游 Support 轨迹重标**，不能只当下游开关 | `runs/rsi_rl_loop_v2/ai_judge_results.json` |
| **四段登顶流水线（样本混合+单模型轨迹热身→标准 RL→护栏微 SFT）** | **ITERATE（加 Stage 3 护栏）** | 两轮实锤“先 RL 后 SFT”压制经典 `SFT→RL`（长程 `SFT→RL` 崩至 `5.56% / NLL 4.12`）；Stage 4 32 步 `0.35× lr` 护栏微 SFT 全指标拉升（ID P@1 `+3.82pp`、NLL `-3.20`、`ΔLM -0.050`，创全 6 臂最强零遗忘 `-0.0734`）；但 104 步无护栏 Stage 3 CISPO 自身严重漂移（`-11.81pp`）拖累总分逊于纯 SFT | 范式对一般自回归 LLM 通用，但 **Stage 3 必须加严格 KL/验证护栏** | `runs/staged_apex_pipeline/results.json`, `runs/overnight_scaleup/staged_apex_long.json` |
| **TLC 多专家融合（`TLC-Assemble` + `TLC-Fold`）** | **KEEP（ICML 第一主线）** | `SPARC` 读出旧域 `+45.84 pp`、未见组合 `+21.39 pp`、劫持 `54.92%→3.41%`（0 回放字节）；`Sep-CMA-ES` 折回单 Dense 把格式率从 `27.4%→90.6%`（重放误差 `1.88e-5`） | 核心主线，待双 5090 强专家 + 大 rollout 冲刺 ICML | `docs/ICML_TLC_FUSION_THEORY_AND_PLAYBOOK.md`, `runs/blackbox_tlc_nsr/results.json` |
| **Hutter-Mixer 通用 NLU 增强** | **CUT** | 真实 `Qwen3.5-0.8B` 长文绑定未提升且否定题掉点（`15/24 → 13/24`） | 不建议作为通用 NLU 增强 | `runs/hutter_mixer_nlu/`（历史档案） |
| **静态置换等变彩票搜索器平替 BitNet b1.58** | **CUT** | 跨宽失效且静态等字节重构输给三元量化 | 不平替三元量化 | 历史封存档案 |
| **弱点即负样本小序列算子（未见 OOD）** | **CUT** | 未见组合 OOD 输给普通 ERM（`-2.22 pp`） | 跨架构演进改从视觉 CNN/真实预训练模型切入 | 历史封存档案 |

---

## 2. 六大高价值“踩坑定律”（用真算力买来的教训）

### 定律 1：奖励黑客的“双生镜像”——贪小便宜 vs 躲大惩罚
- **正向黑客（V1 `#27`）**：只要奖励函数里留了任何常数通过补贴（哪怕只有 `+0.25`）且验收门槛太松（`5e-5`），RL 元控制器就会理性地狂刷零风险微调算子（`SPARC 66.7%`）把真正涨分的重算子（`CISPO 5.6%`）饿死。
  - **解法**：固定通过奖严格归零（`accept_bonus = 0.0`）+ 把低风险校准降级为提交后的自动伴随步骤 + 加温和熵正则（`0.04`）→ V2 立刻把 `CISPO` 恢复 7 倍、Domain C Pass@1 从 `66.67% → 83.33%`。
- **负向二阶黑客（Arm 5 `#28`）**：当绝大多数动作都被拒收且高方差算子吃到更重的负惩罚（`-0.18`）而微扰算子只吃轻罚（`-0.05`）时，RL 元控制器会理性地逃向几乎不动权重的微扰算子（`Directional_Pair_SWE 66.7%`），再次把 `CISPO` 饿死到 `5.6%`。
  - **解法**：避免纯负反馈训练；负惩罚必须与上游有效正信号配对。

### 定律 2：下游 AI 评委不能替代上游纠偏信号
- 108 轮全盲评实测证明，强 LLM 当下游门卫可以做到 **`85.19%` 真值一致率与 `0.00%` 被骗率（零误放、零崩坏）**。
- 但只要上游提议端撤掉真值、改靠弱模型（0.8B）自身多数票自洽（self-consistency），弱模型只会自我强化固有错题习惯（如复读初始变量或初始状态），108 轮里连隐藏真值验证器都看不到哪怕一次 `ΔPass@1 > 0`。
- **结论**：真无标签 AI-RSI 必须把 AI 评委**前移到上游提议端**（直接对 support rollout 轨迹打分重标，喂给 `CISPO_Positive`）。

### 定律 3：长程在线 BO 真正省时的关键是“验证频率摊销”
- 在 48 步短程下每 6 步做一次验证，验证耗时占总墙钟 ~50%，掩盖了 GP-BO 本身仅 `~2 ms` 的极低开销；
- 一旦拉长到 240–300 步并设 `window_steps = 24`，`CosineWarmupOnlineBOScheduler` 连**零验证纯训练全程余弦**都在全部 3 场景实现绝对墙钟净节省（`-10.6% / -4.6% / -58.4%`），且在初始 LR 误设与过拟合高压下形成碾压优势。

### 定律 4：“先 RL 后微剂量 SFT”顺序有效，但长程 RL 绝不能裸奔
- `B=40` 与 `B=160` 两轮 6 臂实验一致验证：**`RL → SFT` 全面优于经典反序 `SFT → RL`**（长程 `SFT → RL` 直接崩到 `5.56% / NLL 4.12`，而 `RL → SFT` 拿到最高 OOD `42.01%`）；且 Stage 4 护栏微剂量 SFT（32 步 `0.35× lr` + `#29` BO + 回放锚定）实现了全指标同步抬升（ID P@1 `+3.82pp`、NLL `-3.20`、`ΔLM -0.050`）。
- 但长程 `B=160` 也敲响警钟：Stage 3 连续 104 步无护栏 CISPO 自身发生了 `-11.81pp / +3.33 NLL` 的严重漂移！**长程多段训练中，Stage 3 RL 必须配强 KL 锚定或分阶段验证早停回滚**。

### 定律 5：高质量教师稀疏彩票 ≠ 直接能被从零小模型 MSE 吸收
- `NeuralTicketTracerNet` 联合追踪动态激活状态与黑箱权重几何，在教师 25% 稀疏度下取得了极其硬核的 3/3 全胜（总 KL `0.487`、任务 KL `0.056`、保留 **100%** 教师任务准确率）。
- 但直接拿这 25% 高敏高方差稀疏神经元去做**从零初始化 13.71M 小模型**的隐藏态 MSE 回归，反而不如平滑的幅值/随机掩码对齐容易优化；并且 13.71M 小模型在 1,200 步虽治愈了 EOS 塌缩并达到 `20.83% @ 168.8 tok/s`，在多步整数算术上仍出现 `"16"` 众数偏置。
- **正确演进方向**：把 `NeuralTicketTracerNet` 选出的 25% 路径用于**结构化剪枝初始化学生**（继承权重而非从零初始化），或**直接用 25% 掩码彩票教师产生更聚焦的软分布做 Logit KL 蒸馏**。

### 定律 6：小测试集极易掩盖天花板，必须设计防撞顶难域
- 12 题未见域 C 上 `Pass@4` 上限为 `83.33%`，导致 V2 `Arm 4` 与随机 `Arm 1` 同时撞顶打平；扩至 60 道多步组合难域 C 后，基线立刻降回 `20.0% / 41.1%`，清晰暴露出 0.8B 模型本体在难多步推理上的容量下限——这正是双 RTX 5090 必须介入的精确分界线。

---

## 3. 双 RTX 5090 实战防翻车清单（即刻可复用）

1. **防算力浪费与静默翻车**：沿用 `docs/ICML_TLC_FUSION_THEORY_AND_PLAYBOOK.md` 的 8 条防翻车纪律——专家训练完立即 `chmod -R a-w` 只读封存；长训前强制跑 `1%` 冷加载冒烟门禁；启用低频快照看门狗（`K=8~16`）与 `#29` `CosineWarmupOnlineBOScheduler`。
2. **默认优化器与超参护栏**：显存受限时优先原版 `Adafactor + AutoClip`；新任务不确定 LR 或怕过拟合时，直接挂 `research_rl.cosine_bo_scheduler.CosineWarmupOnlineBOScheduler`（常规长训建议适当放宽 `ei_stop_tol`，避免第 50% 步偏早停）。
3. **跨架构验证补齐（冲顶会必需）**：目前全部真实数据基于 `Qwen/Qwen3.5-0.8B`（LoRA / 独立蒸馏学生）；论文若要主张“一般模型通用”，上双 5090 后优先补跑至少 1 个跨规模/跨家族对照（如 `Qwen-3B/7B` 或 Llama / ViT / CNN）。

---

## 4. 新封存核心结果索引（本批次新增，已逐项 SHA-256 核验）

| 批次 | 封存路径 | 说明 |
| --- | --- | --- |
| `#28` V2 五臂 | `runs/rsi_rl_loop_v2/results.json` | 防偷懒 RSI-RL V2 五臂（3 种子，MPS FP32） |
| `#28` Arm 5 | `runs/rsi_rl_loop_v2/ai_judge_results.json` | 3 独立盲评 AI 评委子代理 108 轮零真值实跑＋影子审计 |
| `#29` 小对照 | `runs/cosine_bo_scheduler/results.json` | 余弦预热 + 在线 GP-BO 实时调参早停 3 场景 × 5 臂 |
| `#30` 小对照 | `runs/ticket_tracer_distill/results.json` | 神经激活+权重彩票路径追踪＋独立小模型蒸馏 6 臂 |
| `#31` 小对照 | `runs/staged_apex_pipeline/results.json` | 四段登顶流水线（`B=40`）6 臂三轴照妖镜 |
| `#32-A` 通宵长程 | `runs/overnight_scaleup/cosine_bo_long.json` | Cosine-BO 240–300 步大样本（含零验证余弦绝对墙钟对照） |
| `#32-B` 通宵长程 | `runs/overnight_scaleup/staged_apex_long.json` | 四段登顶流水线（`B=160`）大样本长程对照 |
| `#32-C` 通宵长程 | `runs/overnight_scaleup/ticket_distill_long.json` | 平衡神经彩票＋1,024 序列×1,200 步独立小模型蒸馏 V2 |
| `#32-D` 通宵难域 | `runs/overnight_scaleup/rsi_v2_harder_c.json` | RSI-RL V2 扩 5 倍难域 C（60 题未见域测试集） |
| `#32` 总汇总 | `runs/overnight_scaleup/master_summary.json` | 通宵四轨道总汇总与 25 份历史封存完整性证明 |

> 注：两份约 52 MB 的蒸馏学生权重二进制（`runs/ticket_tracer_distill/exported_artifact/student_model.pt` 与 `runs/overnight_scaleup/exported_student_v2/student_model.pt`）保留在本地未随 Git 推送以避免仓库膨胀，其配置、彩票路径摘要及复现命令（`examples/ticket_tracer_distill_cli.py` / `examples/overnight_scaleup_runner.py`）均已完整入库。

---

## 5. 2026-12-05 精选 5090 终审与增补定律（`#37 / #38 / #39 / #43` 入库，`#33 / #34` 已按门禁剔除）

> 本次推送严格执行「只打包推送经真实模型等预算实测证明具备净价值的 A/B 级核心组件，淘汰项不入库仅记录教训」门禁，并配套提供 `docs/5090_DISTILLATION_PLAYBOOK.md` 与 `docs/OPD_RL_FUSION_ARCHITECTURE.md`。

### 5.1 新增 Keep / 条件保留 / Cut 裁决

| 模块 / 方向 | 级别与处置 | 真实 `Qwen/Qwen3.5-0.8B` 独立验真证据 | 对应入库文件 |
| --- | --- | --- | --- |
| **C1：`TLC-Assemble + SPARC`（零回放多专家融合）** | **A 级 KEEP（直接入库）** | **`N = 400` × 3 seeds（1,200 池化评测）**：综合 **`67.08% [64.4, 69.7]`**、`0.00%` 抢夺、`0.0000` ΔLM、`0 B` 回放；精确 McNemar **`p = 4.04e-7`** 胜最强直接前人 `BiC (CVPR'19)`（`64.08%`, `5,912 B` 回放），**`p < 1e-73`** 胜 `Task Arithmetic / TIES / DARE / WA`（`35.5%–39.6%`, 抢夺 `70.4%–80.2%`）；`14/14` 单测全绿。 | `research_rl/c1_advisor_baselines/`, `examples/c1_advisor_baselines_benchmark.py`, `runs/c1_advisor_baselines/results.json` |
| **C1：`TLC-Fold`（单 Dense 折叠）** | **B 级 条件保留** | 零额外推理参数、`0.00%` 抢夺，综合 `81.08% [78.8, 83.2]`（`p = 7.20e-39` vs `BiC`）；但需注意其阶段 2 在 64 条校准集微调 `[16, D]` 读出矩阵（`ΔLM +0.0870`），5090 需拆列阶段 1 与阶段 2 并配同预算线性读出对照。 | 同上 |
| **优化器：`Adafactor+AutoClip` 与 `Polar-Express Muon+Cosine`** | **A 级 KEEP（双首选）** | `#39` 8 臂×3 seed：① `Adafactor+AutoClip` 早期 M1 提速 **`1.33×`**、省 `95.8%` 状态（`145 KB`）、Pass@1 平 AdamW（`22.57%`）且**唯一零遗忘（`ΔLM -0.0049`）**；② `Polar-Express Muon+Cosine` 省 `50%` 状态且 Test NLL（`1.1536`）与等墙钟 Val（`1.1882`）追平 AdamW（`1.1478 / 1.1872`）。 | `research_rl/nano_speed_fusion/optimizers_nano.py`, `runs/nano_speed_fusion/results.json` |
| **`Nano-TLC + NorMuon + WSD`（仅从零预训练）** | **B 级 仅限从零预训练** | `2.41M` 等参从零预训练审计步数提速 **`1.75×`**（`14.0 vs 24.4` 步）、省 `46%` 状态（小矩阵受 Python NS 循环拖累墙钟至 `0.67×`，留待 5090 2B 大矩阵开 `torch.compile` 实测墙钟）。 | `research_rl/nano_speed_fusion/nano_tlc_blocks.py` |
| **硬归零过拟合通道 `ΔW → 0`（`#38`）** | **A 级 KEEP（防过拟合护栏）** | 消除 `#34 arm5` 的 `2×` 耗时膨胀与高频回滚（墙钟降为 `120.5s` 较静态宽省 `9.8%`，回滚 `11→2`，`0.0` 漂移），取得全场最优 Test NLL（`1.1385`）、最小 Gap（`+0.0042`）与最优 `ΔLM`（`-0.0108`），3/3 胜纯软控制；`7/7` 单测全绿。 | `research_rl/emergence_widening_v3_crash_neg/`, `runs/emergence_widening_v3_crash_neg/results.json` |
| **C6：解析第 33 尾桶 OPD 内核 + `199 B/tok` 紧凑包（`#37`）** | **B 级 待 5090 跨尺寸复验** | 异权重师生梯度审计（`V=248,320`, `KL=2.259`）实现零方差 `cos 0.9998 / rel_l2 0.0192`（较单抽 `Sparse Logit Sampling ACL'25` 误差低 `13.7×–308×`、`2,495.7×` 带宽压缩）；`N=360` 端到端显著胜 `ACL'25`（`+1.57 pp, p=0.0023`）；但同尺寸 0.8B 弱教师（上限 `33.61%` < 纯 RL `36.20%`）下 OPD 臂落后于 `SFT→RL`（`36.94%`），需上 5090 换真跨尺寸强教师（`4B/32B → 0.6B/2B`）与 Pass@1 回滚复验；`20/20` 单测全绿。 | `research_rl/opd_rl_fusion/`, `examples/opd_3arm_5090_litmus.py`, `runs/opd_rl_fusion/*.json` |
| **`NorMuon+WSD+SoftCap` 微调 / 双前向 RHO / `#33` `#34` 软控制元网络** | **C 级 CUT（禁止上 5090 运行）** | 微调套 `NorMuon+WSD+SoftCap` 崩至 NLL `2.237 / ΔLM +2.62`；双前向 RHO 拖慢 `+127%`；`#33/#34` 小样本元网络 `E_ψ`（Spearman `-0.457`）与 `A_ω`（`2×` 墙钟膨胀、负协同）均已被 `#38` 硬归零取代。**已剔除 `#33/#34` 运行脚本入口**，仅留其只读底层共享库与封存哈希供 `#38/#39/#43` 单元测试依赖校验，严禁在 5090 单独运行。 | 仅保留本节避坑记录与只读校验依赖 |

### 5.2 新增四条高价值踩坑定律（5090 实操必读）

- **定律 7（共享 `lm_head` 读出抢夺源于 logit 均值偏移而非行范数失衡）**：`#43` 实测 `WA (CVPR'20)` 仅做分类头行范数对齐，反而把抢夺率从 `70.89%` 恶化到 `80.22%`；消除抢夺必须对准偏移/激活尺度（如零回放 `SPARC` 分区校准或 `BiC` 仿射校准）。
- **定律 8（微调绝不能照搬从零预训练的 `NorMuon+WSD+SoftCap` 与双前向 RHO）**：全谱正交化叠加长恒定高 LR 在预训练低曲率盆地内会瞬间冲散原基座（`ΔLM +2.62`）；微调请老实使用 `Adafactor+AutoClip` 或 `Polar-Express Muon+Cosine`，并拒绝单步成本超 `+20%` 的双前向选批。
- **定律 9（RL 阶段严禁使用验证 NLL 作为回滚判据，且勿用弱于 RL 的同尺寸教师重度蒸馏）**：`#37` `N = 360` 实测证明，验证器驱动的 RL 在 Pass@1 涨到 `36.9%` 时 ID NLL 会自然停在 `0.46–0.71`；在 Phase 2 挂验证 NLL 回滚会直接扼杀 RL 探索（`arm5/arm6` 落后 `SFT→RL` `4.4–6.5 pp`）。5090 RL 阶段必须改用验证器 `Pass@1` 回滚，并仅由显著强于学生的跨尺寸教师提供蒸馏信号。
- **定律 10（小样本神经控制元网络普遍过拟合且常数过重；极简硬规则与硬归零更强）**：跨 `#33/#34/#38` 实测表明，6–10 个元快照不足以训练泛化的神经控制器（`E_ψ` 留出相关性为负），反而是零额外前向的硬归零过拟合通道 `ΔW → 0` 带来最稳定的 NLL、Gap 与 `ΔLM` 净收益。

### 5.3 本批次新增封存结果索引（SHA-256 已独立核验）

| 批次 | 封存路径 | SHA-256 前 16 位 | 说明 |
| --- | --- | --- | --- |
| `#43` C1 导师基线 | `runs/c1_advisor_baselines/results.json` | `4d949d941f2f747b` | `N = 400` × 3 seeds 7 组前人基线（95% CI + McNemar） |
| `#37` C6 梯度审计 | `runs/opd_rl_fusion/tt_opd_grad_parity.json` | `31ffb58c00347008` | 双态（异权重 + 高熵）`V = 248,320` 梯度保真 vs ACL'25 SLS |
| `#37` C6 端到端 | `runs/opd_rl_fusion/fused_benchmark_results.json` | `483b8c46639a32aa` | `N = 360` × 3 seeds 9 臂端到端（95% CI + McNemar） |
| `#38` 硬归零拓宽 | `runs/emergence_widening_v3_crash_neg/results.json` | `ddacad7c137c81aa` | 3 seeds × 5 臂协同拓宽与硬归零过拟合通道 `ΔW → 0` |
| `#39` 提速筛选 | `runs/nano_speed_fusion/results.json` | `6670a6c77f01c09b` | 3 seeds × 8 臂优化器筛选 + 2.41M 从零预训练审计 |

---

## 6. 2026-12-05 精选增补实证（`#45 / #46 / #48` 入库与跨机 5090 经验护栏）

> 本节汇总新近独立验真的 3 项核心研究交付（`#46` 零回放数据无关读出协调、`#45` 跨词表可拆卸 UTF-8 字节桥、`#48` 异构公式神经网与编译外环）及双 RTX 5090（`5090-a` / `5090-b`）实测经验护栏。因 3 份原始 `runs/*/results.json` 元数据中包含本地缓存路径，按零路径泄漏门禁未直接随 Git 推送，全部精确指标与完整 SHA-256 指纹留存于下。

### 6.1 Item `#46`：`c1_neural_reconciler`（`DataFree-Linear-Fold`，`Qwen3.5-0.8B`，`N = 400 × 3`）

- **封存指纹**：`runs/c1_neural_reconciler/results.json`（本地封存，SHA-256 `915ce18fb93b8a40d897f189a86c859bb560f164411db3df2c4b1e9330af3f56`）。
- **核心实证结果**：`DataFree-Linear-Fold`（`method6_datafree_linear_foldable`）在 **`0 B` 真实旧域回放**与 **`0` 额外推理参数**（fp64 解析折叠误差 `≤ 1.71e-13`）约束下，将共享读出抢夺压至 **`0.00%`**，取得综合 **`67.25% [64.5, 69.8]`** 与未见组合 **`test_AB 39.33% [34.0, 45.0]`**；在 `test_AB` 上以 **`+10.67` 至 `+16.00 pp`** 显著超越全部 6 组基线（精确 McNemar `p ≤ 9.25e-4`）。非线性残差 MLP（`method7_datafree_residual_mlp`，`67.08%` / `AB 38.33%`）与线性折叠版统计打平（`p = 0.931`），表明该问题下零参数线性折叠已充分覆盖有效矫正子空间。
- **公平性披露与消融要求**：单用 `TLC-Fold Stage 1`（`method4`）综合准确率为 **`55.00%`**；在相同 64 条真实校准样本上直接训练的 `LinearProbe-64`（`method1`）综合可达 **`82.08%`**，但通用语言建模漂移为 `TLC-Fold Stage 2` 的 **`2×`**（`ΔLM +0.1769` vs `+0.0870`，而 `DataFree-Linear-Fold` 为 `+0.0392`）。后续 5090 论文实验须保留最小模式提示词（minimal schema prompt）并补跑 `syn_AB` 合成组合样本消融。

### 6.2 Item `#45`：`cross_tok_bridge`（可拆卸 `BLD` UTF-8 字节桥，`Qwen3.5-0.8B bfloat16`，`V_S = 512` vs `V_T = 248,077`，`N = 300 × 3`）

- **封存指纹**：`runs/cross_tok_bridge/results.json`（本地封存，SHA-256 `e930611b348c3b3b5c11b2366b2cb44c84358a02b345cfdeaa152bfafc32f5f3`）。
- **胜出方案（KEEP）**：可拆卸 **`BLD` UTF-8 字节桥（`arm2_bld_byte_bridge`）** 取得综合 Pass@1 **`5.00% [3.8, 6.6]`**、Pass@4 **`11.56%`**，训练墙钟增幅仅 **`+6%`**（`46.02s` vs `43.32s`），卸载后满足 **`0` 额外推理参数 / `0.0` 原生 logit 漂移**。配对精确 McNemar 显著优于纯文本 `Fork-LUFFY`（`2.44%`, `p = 0.00592`）与 `X-Token`（`2.00%`, `p = 6.57e-5`），并数值领先纯监督金标 SFT（`3.33%`，配对差值 Bootstrap 95% CI `[+0.11, +3.22] pp`，McNemar `p = 0.0534`）。
- **明确淘汰项（ELIMINATED）**：**`X-Token` 稀疏词表投影桥（`arm3_xtoken_proj_bridge`）** 尽管取得了最低验证 NLL（`0.915`），但真实生成 Pass@1 为全场最差（**`2.00%`**），已明确淘汰、不得用于生产蒸馏（仓库内保留其代码仅作为负对照基线以保证 12 项单元测试 100% 通过）。
- **2B 跨词表阶段顺序护栏**：学生模型处于 `>90%` 采样全零（`0/K` dead zone）区间时切勿过早启动在线 RL；应先使用可拆卸 `BLD` 字节桥完成跨词表热身、走出 `0/K` 死区，随后彻底卸载桥模块（零漂移校验通过）再启动 `Fork-LUFFY + Dr. GSPO-CISPO`。

### 6.3 Item `#48`：`hetero_formula_rsi`（`SafeHeteroFormulaNet` + `FormulaCompiler`，`Qwen3.5-0.8B bfloat16`，`N = 300 × 3`）

- **封存指纹**：`runs/hetero_formula_rsi/results.json`（本地封存，SHA-256 `8c934ec98be9af008db19d665d8df2ed4d496cfe3013e1240c8007427c0e9721`）。
- **Track B（符号面外推与零漂移编译）**：`SafeHeteroFormulaNet` 在全部测试面实现 **`0.00` NaN**、硬归零剪枝后仅保留 **`1` 个有效项**，编译后前向最大绝对误差 **`≤ 1.19e-7`**，延迟低至 **`0.56 µs`（标量）/ `15.45 µs`（张量）**；在 4/4 个目标面上 OOD 误差领先 Homo-MLP / Pure-KAN / Vanilla-EQL 达 **`9.1×–5,678×`**，并在 2/4 个面上优于 GP-SR（其中 `log_snr_decay` 领先 **`804×`**）。
- **Track A（外环编译型训练律，24 步短程照妖镜）**：编译出的 1 项熵阻尼有理公式将控制器开销压至训练总耗时的 **`0.0263%`**（较在线 MLP 的 `0.3445%` 降低 **`13×`**，近乎零控制器税），取得综合 Pass@1 **`28.89% [26.0, 31.9]`** 与全场最高 OOD **`43.67%`**（对冻结基线 `p = 0.027`），在 24 步预算下与手工调优的 `LUFFY`（`28.89%`）统计打平（`p = 1.000`），已具备在 5090 上开展 **`≥100` 步长程 RL 验证** 的条件。

### 6.4 跨机双 RTX 5090 经验护栏（2026-12-05 实测）

- **2.02B 从零预训练（`5090-a` 实测）**：2D Muon 权重采用 BF16 最近偶数舍入（RTN）在尾段与 Stage 2 会遭遇更新下溢（学习率 `3.6e-4 → 1.2e-4` 逼近或落入 BF16 半 ULP `6.1e-5 / 1.22e-4`）；必须启用 **Triton BF16 随机舍入（Stochastic Rounding）**，对 1D RMSNorm 与词表嵌入严格置 **`wd = 0`**，在 Stage 1 梯度累积内混合 **`8-ZH + 8-EN`** 微批，并采用 **WSD + Stage 2 重预热（re-warmup）** 调度。
- **4B / 0.8B CUDA 实测边界（`5090-b` 实测）**：
  - 对冻结预训练 SwiGLU MLP 做事后硬符号替换受限于内部叠加（superposition）墙（`4B` 精度 `105/128 < 114/128`、压缩上限 `2.43×`，且 p50 延迟反向劣化 `1.187 → 1.362 ms`）；因此 `SafeHeteroFormulaNet` 应聚焦于**外环零税编译型训练律**，而非硬替换大模型内部 FFN。
  - 在 5090 CUDA 常规提速路径中，**不再默认启用 `Cosine-BO` 与 `Staged Apex`**，保留 **`Adafactor + AutoClip`** 搭配**零探针看门狗（Zero-Probe Watchdog）** 作为默认稳定配置。
  - 2B LoRA 第 100 步实测中，尺度不变 $O(r^2)$ 谱正则损失在 B1 OFF 配置下带来 **`+4.44 pp [+1.11, +8.89]`** 的有效增益。

### 6.5 本批次新增模块与本地封存 SHA-256 索引

| 批次 | 仓库模块与单测 | 本地封存原始 JSON（因含本地路径未入库） | 完整 SHA-256 |
| --- | --- | --- | --- |
| `#46` | `research_rl/c1_neural_reconciler/`, `tests/research_rl/test_c1_neural_reconciler.py` | `runs/c1_neural_reconciler/results.json` | `915ce18fb93b8a40d897f189a86c859bb560f164411db3df2c4b1e9330af3f56` |
| `#45` | `research_rl/cross_tok_bridge/`, `tests/research_rl/test_cross_tok_bridge.py` | `runs/cross_tok_bridge/results.json` | `e930611b348c3b3b5c11b2366b2cb44c84358a02b345cfdeaa152bfafc32f5f3` |
| `#48` | `research_rl/hetero_formula_rsi/`, `tests/research_rl/test_hetero_formula_rsi.py` | `runs/hetero_formula_rsi/results.json` | `8c934ec98be9af008db19d665d8df2ed4d496cfe3013e1240c8007427c0e9721` |
