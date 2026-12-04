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
