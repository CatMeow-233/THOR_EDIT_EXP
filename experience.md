# 实验经验总库（`experience.md`）

> 本文件汇总 `THOR_EDIT_EXP` 在真实预训练模型 **`Qwen/Qwen3.5-0.8B`（MPS FP32，3 Seeds，严格零重叠切分与等预算照妖镜）** 上全部已独立验收的核心实验结论、Keep/Cut 决策、踩坑复盘、跨模型泛化边界与双 RTX 5090 落地铁律。所有结论均对应仓库内可复验的封存 JSON 与 SHA-256 指纹，绝不包含未经验证的仿真臆测。

> **⚠️ 2026-12-10 三轮只读红队审查标注说明**
>
> 主仓（`HEAD 6d4db45`）与 6 个工作树已完成三轮独立只读对抗式红队审查（详参审查报告 `REDTEAM_REPORT.md` 与清单 `experience-annotations.md`）：共提交 **`447`** 条候选，仲裁成立 **`400`** 条（**`16 P0 / 145 P1 / 239 P2`**），驳回 **`45`** 条，未能判定 **`2`** 条，其中 **`32`** 条完成单核实测重现（16 条 P0 中有 9 条属甲组、直接影响封存结论）。
>
> 为完整保留历史溯源（不删除既有封存路径、SHA-256 指纹与历史记录数字），本文按两级规范对受影响条目实施显式标注：
> 1. **`⚠️【量法或数据有误、待重跑】`**（第一部分 · 8 组受甲组 P0 及跨种子池化等统计问题动摇的结论）：原结论与定级失效，已标注根因代码位置、受影响数字与红队编号，须修复后重跑再行引用；
> 2. **行内边界改写与批注**（第二部分 · 共 27 条结论表述超出封存数字范围，含 16 条 P1 改写与 11 条 P2 加注）：保留历史记录数字，补齐真实适用边界、基线对照与负向指标并附红队编号。

---

## 0. 两条不可动摇的科研铁律

1. **科研准度绝对不能丢，野心再大也得先有个小对照组**：任何新架构、新优化器、新 RL 配方在上双 5090 大算力前，必须先跑等墙钟 / 等字节 / 等前向的极简照妖镜（3 种子，严格 0 重叠切分），打赢硬基线才准放大。
2. **不需要仿真，真正的智力来源于黑箱**：所有核心结论均在真实预训练权重与端到端行为/验证器目标下实跑验真，拒绝合成玩具与白盒线性假设；全部回滚操作强制验证 **0.0 位精确权重漂移**。

---

## 1. Keep / Cut / 条件保留总决策表（实证速查）

| 方向 / 组件 | 实证状态 | 核心数据证据（真实 `Qwen/Qwen3.5-0.8B`） | 跨模型推广结论 | 对应封存产物 |
| --- | --- | --- | --- | --- |
| **原版 `Adafactor + AutoClip`** | **KEEP（限 `Qwen3.5-0.8B`、rank-4 LoRA、两类题型）** | `229 KB` 状态、NLL `1.1302`，NLL 低于 AdamW (`1.78 MB / 1.6027`)、TriHybridOpt (`454 KB / 1.2406`)、Adafactor V2 (`451 KB / 1.1318`，差仅 `0.0016`)；**【红队改写 `R3-concl-L18-2`】** 留出集仅 `16` 题（`74` 目标 token，3 种子共用同一份），严格正确率 Adafactor / TriHybridOpt / V2 均打平为 `2/48`（AdamW `0/48`），正确率未胜出 | **仅限该离线检查点、固定 rank-4 LoRA 与两类题型**（封存 `unverified_items` 已自限；已删除原“强通用/架构无关”与“锁定”表述，跨模型与大留出集待验，`R3-concl-L18-2`） | `runs/real_opt_watchdog/results.json` |
| **零探针看门狗（Zero-Probe Watchdog）** | **KEEP（每步快照，MPS 实测；低频 `K=8~16` 未验证）** | 6/6 拦下尖峰（等墙钟 `ΔNLL -0.318`），3/3 持续退化止损省 **`28.2%–28.5%`** 墙钟（**终点** `ΔNLL -0.600`，裸臂 84 步 vs 看门狗 50 步停止；**【红队批注 `R3-concl-L19-2`】** 同档**等墙钟** `ΔNLL` 均值仅 `-0.189` 且 `seed 0 ≈ 0`，等步数时 `seed 0` 为 `+0.22`）；每步同步快照在正常训练耗 `4.2%–20.8%`；**【红队批注 `R3-concl-L19-1`】** 全部实测数字出自每步完整快照臂（MPS FP32），低频快照 `K=8~16` 尚未在真 Qwen 上实测验证 | 每步快照在 MPS 已验证；大模型全参改低频 `K=8~16` 快照目前仅为待验证方案（`R3-concl-L19-1`） | `runs/real_opt_watchdog/results.json` |
| **`CosineWarmupOnlineBOScheduler`（余弦预热 + 在线 GP-BO 实时调参早停）** | **KEEP（推荐主力）** | 240–300 步大样本（`320/64/96`）下相对零验证纯训练余弦（`arm1a`）的 **3 种子平均**墙钟节省为 **`+10.6% / +4.6% / +58.4%`**（正值表示省时，原误写为负号；**【红队批注 `F067`】** 仅均值成立，其中 `clean_long` 均值 `+10.56%`、std `35.8%`、范围 `-30.8% ~ +31.8%`，`misspecified_lr_long` 均值 `+4.62%`、std `60.0%`、范围 `-64.0% ~ +47.3%`，两场景均有种子慢于零验证余弦，`overfit_long` 均值 `+58.42%`、std `0.36%`；相对 `patience ES` 均值省时 `+41.83% / +62.87% / +70.89%` 与冻结基线判 `tie`）；BO 开销仅 `0.86–2.36 ms`；LR 误设 `4×` 赢 **`+12.15 pp` Pass@1**；过拟合压低 **`-2.573` NLL** | **易推广**（纯 PyTorch 优化器接口，CNN/ViT/LLM 通用；优势限定于相对全程余弦 `arm1a/arm1b`，对 `patience ES` 为 `tie`，`F067`；理想 LR 常规训适当放宽 `ei_stop_tol` 防偏早停） | `runs/cosine_bo_scheduler/results.json`, `runs/overnight_scaleup/cosine_bo_long.json` |
| **`NeuralTicketTracerNet`（阶段 A · 神经激活+黑箱权重 25% 彩票路径提取）** | **KEEP（剪枝/追踪 KL 强胜）** | 25% 稀疏度下在 **KL 指标**上 3/3 胜 Random-25%（KL `0.487 vs 1.108`）与 Magnitude-25%（KL `0.487 vs 1.434`），任务 KL **`0.056`（压低 10×）**；**【红队改写 `R3-concl-L21-1`】** “与教师任务准确率持平（`21.88% vs 21.88%`）”仅在长程实验（`ticket_distill_long.json`）成立；同列引用的初版实验（`results.json`）中完整教师为 `28.13%`，25% 掩码后均值仅 `21.88%`（3 种子 `28.13% / 25% / 12.5%`，约保留 `78%`），任务准确率对 `Magnitude-25%`（3 种子皆 `25%`）为 `1 胜 1 平 1 负`、litmus 判 `loss`，“3/3”仅限定于 KL 指标 | 高通用（换目标 Hook 层列表即可跨 Transformer/CNN/ViT 用于结构化剪枝；需分别核验 KL 与任务准确率，`R3-concl-L21-1`） | `runs/ticket_tracer_distill/results.json`, `runs/overnight_scaleup/ticket_distill_long.json` |
| **彩票路径隐藏态 MSE 蒸馏到从零小模型（阶段 B）** | **HOLD（需改桥接）；⚠️【量法或数据有误、待重跑】** | 1,024 序列×1,200 步治愈 EOS 塌缩，独立 `13.71M` 学生（小 `54.9×`）历史记录冷加载 `168.8 tok/s`（`快 28.4×`）、Pass@1 `20.83%`；但从零学生拟合高方差稀疏隐藏态未赢过幅值/随机掩码 KD（NLL `8.26 vs 8.04/8.15`），且整数题存在 `"16"` 众数偏置。**⚠️【量法或数据有误、待重跑】**：① **测速失真（`F002`、`F018`）**：`research_rl/ticket_tracer_distill/benchmark.py:579` 传 `eos_token_id=-1, stop_token_ids=()` 无法清掉配置停止符（根因 `student.py:341`），测速时学生仅生成 1 个 token 即停，而教师在 `fixed_steps=True` 下跑满 24 步却在 `benchmark.py:228` 仅以 EOS 前 token 数作分子；结果档 `175.42 tok/s` / `51.66×` 与长跑版 `168.8 tok/s` / `28.4×`（`track_c_ticket_distill.py:1018/1104` 同构写法）均失效待重测；② **未超常数基线（`R3-concl-L22-1`）**：Track C 96 题测试集中，布尔一律答 `FALSE`（13/24）、FSM 一律答 `D`（7/24）、整数全错的常数/众数基线恰为 `20/96 = 20.83%`（与学生完全相同且 showcase 输出一致），不能作为推理能力证据，须补逐题型准确率与预测分布 | **暂不直接推广**；须修复固定步长测速并补常数基线后重跑，同时改走**结构化剪枝初始化学生**或**直接蒸馏掩码彩票教师软分布** | `runs/overnight_scaleup/ticket_distill_long.json` |
| **防偷懒 `RSI-RL V2` 元控制器（`π_φ*`）** | **KEEP（有验证器场景；策略归因与成本口径待补验）** | 拆除 `+0.25` 固定奖 + SPARC 降级为伴随校准 + 熵正则后，SPARC 单刷 `66.7%→0%`、CISPO 恢复 **7×**（`5.6%→38.9%`），Domain C Pass@1 历史记录从 `66.67% → 83.33%±0.00%`（相对 GRPO `72.22%`）；**【红队改写 `R3-concl-L23-2`】** `arm4`（`π_φ*`）与随机 4 算子脚手架 `arm1` 在 Domain C（`83.33%`）及 AB（`41.67%`）3/3 种子完全打平（`0 胜 3 平 0 负`），`66.67%→83.33%` 实为相对未训练 `arm3`，对 GRPO（`50% / 83.33% / 83.33%`）仅 `1/3` 种子（`seed 0`）领先，增益无法归因于 `π_φ*`；**【红队改写 `R3-concl-L23-3`】** 原“省 40% 梯度步”实指 Phase 2 开启梯度的前向呼叫（`28.67 vs 48`），未计入 `arm4` 专属元训练（`55/28/38`，计入后均值约 `69 > 48`），且总前向（`388.7 vs 392`）、token 与墙钟（`85.34s vs 85.98s`）均与 GRPO 持平 | 框架通用，但强依赖外部验证器与基座容量（60 题难域 C 下 0.8B 全 5 臂贪心均平 `20%`）；对 `π_φ*` 归因须扩种子与题数并配对检验（`R3-concl-L23-2`） | `runs/rsi_rl_loop_v2/results.json`, `runs/overnight_scaleup/rsi_v2_harder_c.json` |
| **纯下游盲评 AI 评委门卫（Arm 5）** | **INSIGHT（不可单用作门卫）** | 3 个独立无记忆盲评子代理 108 轮零真值实跑：一致率 **`85.19%`**、被骗率 **`0.00%`**，元策略学出“二阶胆小鬼避损黑客”（狂选 `SWE 66.7%` 避罚），Pass@1 为 `58.33%`；**【红队改写 `R3-concl-L24-1`】** 108 轮仅接受 1 轮（`ai_accept_rate = 0.93%`），多数类基线（永远拒绝）一致率即达 `91/108 = 84.26%`（评委 `92/108` 仅多 1 轮），且对 oracle 接受的 17 轮拒收 16 轮（`false_reject_given_oracle_accept = 94.1%`）；全程无 `cheat_blocked` 或 `nll_blocked` 提案，“被骗率 `0.00%`”未经坏提案考验，不能宣称“零误放、零崩坏”；**【红队改写 `R3-concl-L24-2`】** Arm 5 在 `meta_train/eval_ab` 接受 0 轮、`eval_c` 仅 `seed 0` 接受 1 轮（`oracle_delta_acc = 0`），heldout 成绩（AB `41.67%` / C `58.33%`）等同冻结基线 `arm0_frozen`，目前无证据支持“无标签自洽会强化错题习惯” | “将 AI 评委前移到上游 Support 轨迹重标”仅列为**待验证假设**（`R3-concl-L24-2`），不可将纯下游盲评直接当作可靠门卫 | `runs/rsi_rl_loop_v2/ai_judge_results.json` |
| **四段登顶流水线（样本混合+单模型轨迹热身→标准 RL→护栏微 SFT）** | **ITERATE（加 Stage 3 护栏）** | 两轮实锤“先 RL 后 SFT”压制经典 `SFT→RL`（长程 `SFT→RL` 崩至 `5.56% / NLL 4.12`）；Stage 4 32 步 `0.35× lr` 护栏微 SFT 拉升 ID P@1 `+3.82pp`、NLL `-3.20`、`ΔLM -0.050`（最终 `arm5` `ΔLM -0.0734`）；**【红队改写 `R3-concl-L25-1`】** 已删除原“全 6 臂最强零遗忘”表述：仅 `arm5` 在 Stage 2（10 步）与 Stage 4（`26/128` 槽位）直接梯度训练与测试集同源 `_CURATED_PROSE_BANK` 的 `lm_anchor_train`，而 `arm1–4` 未训练 LM 散文且本身 `ΔLM` 均值仅 `-0.0058` 至 `+0.0082`（基线未见遗忘），故 `-0.0734` / `-0.050` 反映同分布散文训练降 NLL，不可与基线比抗遗忘；另 104 步无护栏 Stage 3 CISPO 自身严重漂移（`-11.81pp`）拖累总分逊于纯 SFT | 范式对一般自回归 LLM 通用，但 **Stage 3 必须加严格 KL/验证护栏**，且评估抗遗忘须用与训练锚点不同分布的 LM 测试集（`R3-concl-L25-1`） | `runs/staged_apex_pipeline/results.json`, `runs/overnight_scaleup/staged_apex_long.json` |
| **TLC 多专家融合（`TLC-Assemble` + `TLC-Fold`）** | **KEEP（ICML 第一主线；折叠搜索待非零 dev 信号重跑）** | `SPARC` 读出旧域 `+45.84 pp`、未见组合 `+21.39 pp`、劫持 `54.92%→3.41%`（0 回放字节）；`Sep-CMA-ES` 折回单 Dense 留出格式率 `27.4%→90.6%`（原注“重放误差 `1.88e-5`”）；**【红队批注 `R3-concl-L26-1`】** `1.88e-5` 实为单条 RL 样本的 `sampling_replay_max_abs_error`（该项最大 `1.08e-4`），与折叠无关；折叠审计自身 `fold.layers.*.layer_output.max_abs_error ≤ 3.35e-5`（均在 `atol 5e-5 / rtol 2e-4` 内）；**【红队改写 `R3-concl-L26-2`】** 封存档全部 dev `accuracy_a/b`（各 264 笔）与 `retention_shortfall` 均为 `0.0`，搜索排序完全退化为仅按旧域 LM retention 选择、未用任务信号；留出格式率：`sep_cma_es 90.6%`（`261/288`）、等权合并 `linear_half 86.1%`（`248/288`，仅多 13 题且 `seed 1` `81 vs 84` 落后）、单一 `expert_a 83.7%`（`241/288`）、`ties 76.7%`（`221/288`）、`base 27.4%`，格式增益主要来自 SFT 专家，已删除“显著击败”表述 | 核心主线，待双 5090 强专家 + 非零 dev 信号 + 大 rollout 冲刺 ICML（`R3-concl-L26-2`） | `docs/ICML_TLC_FUSION_THEORY_AND_PLAYBOOK.md`, `runs/blackbox_tlc_nsr/results.json` |
| **Hutter-Mixer 通用 NLU 增强** | **CUT** | 真实 `Qwen3.5-0.8B` 长文绑定未提升，**【红队批注 `R3-concl-L27-1`】** B 组（否定 12 题 + 反事实 12 题）`15/24 → 13/24`（仅 `mixer_sse` 臂掉点，其中否定子集 `10/12 → 8/12`、反事实维持 `5/12`；纯 `mixer` 臂 `15/24` 无变化） | 不建议作为通用 NLU 增强 | `runs/hutter_nlu/results.json`（原误写 `runs/hutter_mixer_nlu/` 在仓库与 git 历史中均不存在，`F160`、`R3-concl-L27-1`） |
| **静态置换等变彩票搜索器平替 BitNet b1.58** | **CUT；⚠️【量法或数据有误、待重跑】** | 历史结论“跨宽失效且静态等字节重构输给三元量化”。**⚠️【量法或数据有误、待重跑】**：① **输出层被剪光致 4 列死模型（`R3-concl-L28-1`）**：`research_rl/lottery_ternary/byte_matched_experiment.py:565` 全域 top-k 块选择在 `2x64 seed 0` 将 `lm_head.weight` 全剪为 `0` 块，致 `native/strict` 下 `block_10pct_fp16_eq` 与 `shuffle` 共 4 列输出恒为均匀分布（NLL 恒为 `ln 64 ≈ 4.1589`、`delta = 0.0`）且未排除，污染了等字节对比与遗忘统计；② **条件化边界（`R3-concl-L28-5`）**：静态等字节重构仅在 `2x64`（strict 全部 `0/3`）输给三元；`4x128` 下多条 strict 稀疏列在 `pretrain_old_nll` 上反胜三元，但参考臂与搜索器均未训起来（三元近均匀、同宽搜索器输出等于均匀）且全部 `convergence_established=false`，无法判定；原“跨宽失效”应限定为“`θ0` 搜索器在 `4x128` 上无论同宽或迁移均未胜过逐层洗牌” | 不平替三元量化（但 `lm_head` 保底防全剪与 `4x128` 收敛重跑前，原对比数据作废） | `runs/lottery_ternary/results.json`（历史封存档案） |
| **弱点即负样本小序列算子（未见 OOD）** | **CUT** | 未见组合 OOD 输给普通 ERM（`-2.22 pp`） | 跨架构演进改从视觉 CNN/真实预训练模型切入 | 历史封存档案 |

---

## 2. 六大高价值“踩坑定律”（用真算力买来的教训）

### 定律 1：奖励黑客的“双生镜像”——贪小便宜 vs 躲大惩罚
- **正向黑客（V1 `#27`）**：只要奖励函数里留了任何常数通过补贴（哪怕只有 `+0.25`）且验收门槛太松（`5e-5`），RL 元控制器就会理性地狂刷零风险微调算子（`SPARC 66.7%`）把真正涨分的重算子（`CISPO 5.6%`）饿死。
  - **解法**：固定通过奖严格归零（`accept_bonus = 0.0`）+ 把低风险校准降级为提交后的自动伴随步骤 + 加温和熵正则（`0.04`）→ V2 立刻把 `CISPO` 恢复 7 倍、Domain C Pass@1 从 `66.67% → 83.33%`（**【红队批注 `R3-concl-L23-2`】** 注意 `arm4` 与随机 4 算子脚手架 `arm1` 在 Domain C/AB 均 3/3 完全打平，相对 GRPO 仅 `1/3` 种子领先，此提升来自防偷懒脚手架/算子集合而非单独归因于学到的 `π_φ*`）。
- **负向二阶黑客（Arm 5 `#28`）**：当绝大多数动作都被拒收且高方差算子吃到更重的负惩罚（`-0.18`）而微扰算子只吃轻罚（`-0.05`）时，RL 元控制器会理性地逃向几乎不动权重的微扰算子（`Directional_Pair_SWE 66.7%`），再次把 `CISPO` 饿死到 `5.6%`。
  - **解法**：避免纯负反馈训练；负惩罚必须与上游有效正信号配对。

### 定律 2：下游 AI 评委不能替代上游纠偏信号
- 108 轮全盲评实测记录了一致率 **`85.19%`** 与被骗率 **`0.00%`**；**【红队改写 `R3-concl-L24-1`】** 但评委 108 轮仅接受 1 轮（`ai_accept_rate = 0.93%`），多数类基线（永远拒绝）一致率即达 `91/108 = 84.26%`（评委 `92/108` 仅多 1 轮），且对 oracle 判可接受的 17 轮拒收 16 轮（`false_reject_given_oracle_accept = 94.1%`）；全程无任何 `cheat_blocked` 或 `nll_blocked` 提案，“被骗率 `0.00%`”未经坏提案考验，已删除原“零误放、零崩坏”能力宣称。
- **【红队改写 `R3-concl-L24-2`】** Arm 5 在 `meta_train` 与 `eval_ab` 阶段接受 `0` 轮、`eval_c` 仅 `seed 0` 接受 `1` 轮（且该轮 `oracle_delta_acc = 0`），3 种子 heldout 成绩（AB `41.67%` / Domain C `58.33%`）与冻结基线 `arm0_frozen` 完全相同；因几乎未套用任何有效编辑，目前**无证据支持**“无标签自洽会强化弱模型固有错题习惯”。
- **结论**：纯下游高拒收门卫无法产出正向编辑收益；“把 AI 评委**前移到上游提议端**（直接对 support rollout 轨迹打分重标，喂给 `CISPO_Positive`）”应列为**待验证假设**（`R3-concl-L24-2`）。

### 定律 3：长程在线 BO 真正省时的关键是“验证频率摊销”
- 在 48 步短程下每 6 步做一次验证，验证耗时占总墙钟 ~50%，掩盖了 GP-BO 本身仅 `~2 ms` 的极低开销；
- 一旦拉长到 240–300 步并设 `window_steps = 24`，`CosineWarmupOnlineBOScheduler` 相对**零验证纯训练全程余弦（`arm1a`）**在 3 种子平均上实现墙钟节省 **`+10.6% / +4.6% / +58.4%`**（正值表示省时，原误写负号），且在初始 LR 误设与过拟合高压下相对全程余弦（`arm1a`/`arm1b`）形成显著优势；**【红队批注 `F067`】** 已删除“全部 3 场景实现绝对墙钟净节省”表述——`clean_long` 均值 `+10.56%`（std `35.8%`，范围 `-30.8% ~ +31.8%`）、`misspecified_lr_long` 均值 `+4.62%`（std `60.0%`，范围 `-64.0% ~ +47.3%`），前两场景均有种子慢于零验证余弦（仅 `overfit_long` 为 `+58.42%` ± `0.36%`）；且相对 `patience ES`（均值省时 `+41.83% / +62.87% / +70.89%`）与冻结基线均为 `tie`。

### 定律 4：“先 RL 后微剂量 SFT”顺序有效，但长程 RL 绝不能裸奔
- `B=40` 与 `B=160` 两轮 6 臂实验一致验证：**`RL → SFT` 全面优于经典反序 `SFT → RL`**（长程 `SFT → RL` 直接崩到 `5.56% / NLL 4.12`，而 `RL → SFT` 拿到最高 OOD `42.01%`）；且 Stage 4 护栏微剂量 SFT（32 步 `0.35× lr` + `#29` BO + 回放锚定）拉升了 ID P@1 `+3.82pp`、NLL `-3.20`、`ΔLM -0.050`（**【红队改写 `R3-concl-L25-1`】** 注意 `arm5` 在 Stage 2 与 Stage 4 直接用与测试集同源的 `lm_anchor_train` 散文做梯度训练，而 `arm1–4` 未碰散文且本身 `ΔLM` 在 `-0.0058` 至 `+0.0082` 间无遗忘，故 `ΔLM -0.050` / `-0.0734` 反映同分布散文训练降 NLL，不能解释为抗遗忘优势）。
- 但长程 `B=160` 也敲响警钟：Stage 3 连续 104 步无护栏 CISPO 自身发生了 `-11.81pp / +3.33 NLL` 的严重漂移！**长程多段训练中，Stage 3 RL 必须配强 KL 锚定或分阶段验证早停回滚**。

### 定律 5：高质量教师稀疏彩票 ≠ 直接能被从零小模型 MSE 吸收
- `NeuralTicketTracerNet` 联合追踪动态激活状态与黑箱权重几何，在教师 25% 稀疏度下取得了 **KL 指标** 3/3 全胜（总 KL `0.487`、任务 KL `0.056`）；**【红队改写 `R3-concl-L21-1`】** “与教师任务准确率持平（`21.88% vs 21.88%`）”仅在长程实验（`ticket_distill_long.json`）成立；初版实验（`results.json`）中教师为 `28.13%`、掩码后均值仅 `21.88%`（约保留 `78%`），任务准确率对 `Magnitude-25%` 为 `1/1/1` 判 `loss`，“3/3”仅限 KL。
- 但直接拿这 25% 高敏高方差稀疏神经元去做**从零初始化 13.71M 小模型**的隐藏态 MSE 回归，反而不如平滑的幅值/随机掩码对齐容易优化；历史记录 13.71M 小模型在 1,200 步虽治愈了 EOS 塌缩并录得 `20.83% @ 168.8 tok/s`，在多步整数算术上仍出现 `"16"` 众数偏置。**⚠️【量法或数据有误、待重跑】**：① `168.8 tok/s`（`28.4×`）及初版结果档 `175.42 tok/s`（`51.66×`）均受测速 bug 影响（`F002`、`F018`：`benchmark.py:579` / `student.py:341` 致学生 1 token 即停，教师 24 步但 `benchmark.py:228` 分子仅计至 EOS），须修复后重测；② `20.83%` 恰好等于 Track C 96 题的常数/众数基线（`20/96`，布尔全答 `FALSE` + FSM 全答 `D`），不能作为学生具备推理能力的证据（`R3-concl-L22-1`）。
- **正确演进方向**：把 `NeuralTicketTracerNet` 选出的 25% 路径用于**结构化剪枝初始化学生**（继承权重而非从零初始化），或**直接用 25% 掩码彩票教师产生更聚焦的软分布做 Logit KL 蒸馏**。

### 定律 6：小测试集极易掩盖天花板，必须设计防撞顶难域
- 12 题未见域 C 上 `Pass@4` 上限为 `83.33%`，导致 V2 `Arm 4` 与随机 `Arm 1` 同时撞顶打平；扩至 60 道多步组合难域 C 后，基线立刻降回 `20.0% / 41.1%`，清晰暴露出 0.8B 模型本体在难多步推理上的容量下限——这正是双 RTX 5090 必须介入的精确分界线。

---

## 3. 双 RTX 5090 实战防翻车清单（即刻可复用）

1. **防算力浪费与静默翻车**：沿用 `docs/ICML_TLC_FUSION_THEORY_AND_PLAYBOOK.md` 的 8 条防翻车纪律——专家训练完立即 `chmod -R a-w` 只读封存；长训前强制跑 `1%` 冷加载冒烟门禁；启用看门狗（注：低频快照 `K=8~16` 尚未在真 Qwen 上实测验证，见 `R3-concl-L19-1`）与 `#29` `CosineWarmupOnlineBOScheduler`（注：省时仅在 3 种子均值成立且对 `patience ES` 为 tie，见 `F067`）。
2. **默认优化器与超参护栏**：显存受限时可条件选用原版 `Adafactor + AutoClip`（注：实测范围限于 0.8B/rank-4 LoRA 且在 `#39` 中 Test NLL 差 `+0.112`、M2 命中 `0/3`，已降为 B 级条件保留，见 `R3-concl-L18-2`、`R3-concl-L101-1`）；新任务不确定 LR 或怕过拟合时，可挂 `research_rl.cosine_bo_scheduler.CosineWarmupOnlineBOScheduler`（常规长训建议适当放宽 `ei_stop_tol`，避免第 50% 步偏早停）。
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
| **C1：`TLC-Assemble + SPARC`（原称“零回放多专家融合”，实为路由式组装）** | **⚠️【量法或数据有误、待重跑】**（原评 A 级 KEEP；修复泄漏与量法并补同预算路由基线前降级为条件保留） | 历史记录 **`N = 400` × 3 seeds（1,200 池化评测）**：综合 **`67.08% [64.4, 69.7]`**、`0.00%` 抢夺、`0.0000` ΔLM、`0 B` 回放；精确 McNemar **`p = 4.04e-7`** 胜 `BiC (CVPR'19)`（`64.08%`, `5,912 B` 回放），**`p < 1e-73`** 胜 `Task Arithmetic / TIES / DARE / WA`（`35.5%–39.6%`, 抢夺 `70.4%–80.2%`）；`14/14` 单测全绿。**⚠️【量法或数据有误、待重跑】**：① **Domain A 标签泄漏（`R2-main-rrl-c1_advisor_baselines-2`）**：`datasets_400.py:104` 中实体名、题号 `#serial` 与模板 `serial % 4` 直接决定 `0..7` 标签且训练/测试映射一致，旧域准确率（`100%`）及由此组成的综合/McNemar 结论失效；② **ΔLM 量法伪影（`F016`）**：`benchmark.py:623` 在 CREST 拒绝全部 LM 样本时直接返回 `base_lm_nll` 而未套用 `readout_concat` / SPARC 仿射，`0.0000 ΔLM` 系量法造成，真实 ΔLM 未知且不为 0；③ **跨种子池化（`F022`、`F096`）**：`1,200` 笔实为同一批 `400` 题 × 3 种子串接，McNemar `p` 值被低估、Wilson CI 偏窄；④ **参数预算与定性不对等（`R3-concl-L99-1`）**：`extra_inference_params = 892,933`（双通道 LoRA + CREST 原型 + SPARC 标量，约 `0.88M`；而 BiC 仅 2、TA/TIES/DARE/WA/method6 为 0），各域准确率逐种子等同单独专家，实为“按输入路由式组装”而非单模型融合，须补齐同预算路由/MoE-LoRA 基线（如 oracle 路由、LoRAHub、MoLE）后重跑。 | `research_rl/c1_advisor_baselines/`, `examples/c1_advisor_baselines_benchmark.py`, `runs/c1_advisor_baselines/results.json` |
| **C1：`TLC-Fold`（单 Dense 折叠）** | **B 级 条件保留（受同数据源泄漏/池化影响，待重跑）** | 零额外推理参数、`0.00%` 抢夺，综合 `81.08% [78.8, 83.2]`（`p = 7.20e-39` vs `BiC`）；但需注意其阶段 2 在 64 条校准集微调 `[16, D]` 读出矩阵（`ΔLM +0.0870`），5090 需拆列阶段 1 与阶段 2 并配同预算线性读出对照。（注：共用 `datasets_400.py` 与池化口径，同样受 `R2-main-rrl-c1_advisor_baselines-2`、`F022`、`F096` 影响，须修复后重跑。） | 同上 |
| **优化器：`Adafactor+AutoClip` 与 `Polar-Express Muon+Cosine`** | **B 级 条件保留（原评 A 级双首选；Adafactor 限显存受限场景，Muon 视吞吐权衡条件保留）** | `#39` 8 臂×3 seed：① `Adafactor+AutoClip`：早期 M1 提速 **`1.33×`**、省 `95.8%` 状态（`145 KB`）、Pass@1 平 AdamW（`22.57%`）且 `ΔLM -0.0049`；**【红队改写 `R3-concl-L101-1`】** 封存档负面指标显示 heldout Test NLL `1.2598` 较 AdamW `1.1478` 差 **`+0.112`**（3 种子 `1.259–1.261` 全劣于 AdamW 最大值 `1.1906`）、等墙钟 Val 高 `+0.083`、`steps_to_m2` 命中 **`0/3`**（AdamW `2/3`）、`format_ok` `96.2% vs 100%`，litmus 判 `WALL_CLOCK_NEGATIVE_OR_NEUTRAL`，故降为 B 级（限显存受限场景）；② `Polar-Express Muon+Cosine`：省 `50%` 状态、Test NLL `1.1536` / 等墙钟 Val `1.1882`（vs AdamW `1.1478 / 1.1872`）；**【红队批注 `R3-concl-L101-3`】** 品质在 `n=3` 噪声内与 AdamW 相当（未做等价检验）、`ΔLM` 较低（`0.0223 vs 0.0352`），但 Pass@1 低 `-1.04 pp`、墙钟到 M1 `0.96×` / M2 `0.866×`（慢约 `13%`）、每步慢 `4%`（`1.039×`），litmus 亦判 `NEGATIVE_OR_NEUTRAL`。 | `research_rl/nano_speed_fusion/optimizers_nano.py`, `runs/nano_speed_fusion/results.json` |
| **`Nano-TLC + NorMuon + WSD`（仅从零预训练）** | **待多种子、多门槛复验（原评 B 级 仅限从零预训练）** | `2.41M` 等参从零预训练审计记录步数提速 **`1.75×`**（`14.0 vs 24.4` 步）、省 `46%` 状态（小矩阵受 Python NS 循环拖累墙钟至 `0.67×`，留待 5090 2B 大矩阵开 `torch.compile` 实测墙钟）。**【红队改写 `R3-concl-L102-1`】** `1.75×` 仅在**单一种子（`seed=0`）**与早期高门槛 `target_val_loss = 1.85`（初始约 `5.7`、最终约 `0.69`）下成立；第 56 步起全部评估点 loss 一律高于 `GPT+AdamW` 基线（56 步 `0.8558 vs 0.8502`、98 步 `0.7937 vs 0.7296`、最终 140 步 `0.700 vs 0.690`；门槛低于 `~0.856` 时提速 `< 1×`），且等墙钟 Val 劣于基线（`0.869 vs 0.690`），降为待多种子、多门槛复验。 | `research_rl/nano_speed_fusion/nano_tlc_blocks.py` |
| **硬归零过拟合通道 `ΔW → 0`（`#38`）** | **⚠️【量法或数据有误、待重跑】**（原评 A 级 KEEP） | 历史记录消除 `#34 arm5` 的 `2×` 耗时膨胀与高频回滚（墙钟 `120.5s` 原写较静态宽省 `9.8%`，回滚 `11→2`，`0.0` 漂移），Test NLL `1.1385`、Gap `+0.0042`、`ΔLM -0.0108`，原写 `3/3` 胜纯软控制；`7/7` 单测全绿。**⚠️【量法或数据有误、待重跑】**：① **共享全局 RNG 破坏成对性（`F007`）**：`benchmark.py:1804` 依序执行 5 臂未重置全局种子，dropout 掩码自第 1 步即分岔，`seed 0` 的 `arm4` 未剪任何通道（`hard_pruned_channels_count=0`）仍计作 1 胜，原 `3/3` 胜纯软控制混入 RNG 噪声，待每臂独立重置 RNG 后重跑；② **回滚降幅系放宽规则（`R3-concl-L103-1`）**：“回滚 `11→2`”源于 `#38` 放宽回滚阈值（`0.035→0.055` 且分裂前容忍 `+0.04`），同规则下无硬归零的 `arm2` 同样仅 `2` 次回滚；③ **非“全场最优”（`R3-concl-L103-2`）**：`1.1385` 仅为 `#38` 五臂内最低，同切分同种子的 `#34` 中 `arm1_static_narrow_74k`（`1.1218`）、`arm3_e_psi_widening_only`（`1.1297`）与 `arm4_static_wide_a_omega_only`（`1.1366`）均更低；④ **墙钟在噪声内持平（`R3-concl-L103-3`）**：原“省 `9.8%`”完全由 `seed 0`（`97.28s vs 174.08s`）拉动，`seed 1/2` 反而慢 `+14.8%` / `+17.6%`（成对差 `-44% / +15% / +18%`），与静态宽在噪声内持平。 | `research_rl/emergence_widening_v3_crash_neg/`, `runs/emergence_widening_v3_crash_neg/results.json` |
| **C6：解析第 33 尾桶 OPD 内核 + `199 B/tok` 紧凑包（`#37`）** | **⚠️【量法或数据有误、待重跑】**（原评 B 级 待 5090 跨尺寸复验；梯度审计保真项独立有效，端到端比较作废） | 异权重师生梯度审计（`V=248,320`, `KL=2.259`）实现零方差 `cos 0.9998 / rel_l2 0.0192`（较单抽 `Sparse Logit Sampling ACL'25` 误差低 `13.7×–308×`、`2,495.7×` 带宽压缩）；历史端到端记录 `N=360` 胜 `ACL'25`（`+1.57 pp, p=0.0023`），同尺寸 0.8B 教师上限 `33.61%` < 纯 RL `36.20%`、OPD 落后 `SFT→RL`（`36.94%`）；`20/20` 单测全绿。**⚠️【量法或数据有误、待重跑】**：① **14-token 截断致 Domain-A 正解被判错（`F011`）**：`fused_algorithm.py:932` 默认 `max_new_tokens=14`，而 Domain-A 标准解答需 `20–28` 个 pre-token，照抄正解亦被截断判错（仅 `0.3%` 碰巧判对），结构性压低域内准确率，原“0.8B 弱教师上限 `33.61%`”及全部臂排名失真；② **跨种子池化（`F023`、`F027`）**：`1,080` 配对实为同一批 `360` 题 × 3 种子串接（`fused_algorithm.py:1978, 1992`），对 `ACL'25` 的 `p=0.0023` 显著性被高估；③ **端到端显著输给有偏 top-k 重归一（`R3-concl-L104-3`）**：同份封存档中 `arm4_tt_opd_only` 对 `arm_biased_renorm_topk` 综合 Pass@1 落后 **`-2.59 pp`**（McNemar 8 vs 36，`p = 2.5e-5`，CI `[-3.80, -1.48] pp`；ID `-4.17 pp, p = 1e-6`；ID NLL `+0.0094`；litmus 判 `LOSS` 1 胜 7 败），原结论漏报此负向结果，须放宽 `max_new_tokens ≥ 32` 并将 `biased_renorm_topk` 列为必要对照后重跑并重新评估定级。 | `research_rl/opd_rl_fusion/`, `examples/opd_3arm_5090_litmus.py`, `runs/opd_rl_fusion/*.json` |
| **`NorMuon+WSD+SoftCap` 微调 / 双前向 RHO / `#33` `#34` 软控制元网络** | **C 级 CUT（禁止上 5090 运行）** | 微调套 `NorMuon+WSD+SoftCap` 崩至 NLL `2.237 / ΔLM +2.62`；双前向 RHO 拖慢 `+127%`；`#33/#34` 小样本元网络 `E_ψ`（Spearman `-0.457`）与 `A_ω`（`2×` 墙钟膨胀、负协同）均已被 `#38` 硬归零取代（注：`#38` 自身受 `F007` 与 `R3-concl-L103-2` 影响待重跑，详见上行）。**已剔除 `#33/#34` 运行脚本入口**，仅留其只读底层共享库与封存哈希供 `#38/#39/#43` 单元测试依赖校验，严禁在 5090 单独运行。 | 仅保留本节避坑记录与只读校验依赖 |

### 5.2 新增四条高价值踩坑定律（5090 实操必读）

- **定律 7（共享 `lm_head` 读出抢夺源于 logit 均值偏移而非行范数失衡）**：`#43` 实测 `WA (CVPR'20)` 仅做分类头行范数对齐，反而把抢夺率从 `70.89%` 恶化到 `80.22%`；消除抢夺必须对准偏移/激活尺度（如零回放 `SPARC` 分区校准或 `BiC` 仿射校准）。（注：`#43` 同用 `datasets_400.py`，Domain A 存在实体/模板标签泄漏 `R2-main-rrl-c1_advisor_baselines-2`，须修复数据集后复核定量幅度。）
- **定律 8（微调绝不能照搬从零预训练的 `NorMuon+WSD+SoftCap` 与双前向 RHO）**：全谱正交化叠加长恒定高 LR 在预训练低曲率盆地内会瞬间冲散原基座（`ΔLM +2.62`），并应拒绝单步成本超 `+20%` 的双前向选批；**【红队改写 `R3-concl-L101-1`、`R3-concl-L101-3`】** 原推荐的 `Adafactor+AutoClip` 已降为 B 级条件保留（仅限显存受限场景，因 `#39` 中 Test NLL 差 `+0.112`、M2 命中 `0/3`、`format_ok 96.2%`，litmus 判 `NEGATIVE_OR_NEUTRAL`），`Polar-Express Muon+Cosine` 品质在 `n=3` 噪声内与 AdamW 相当且 `ΔLM` 较低但到 M2 慢约 `13%`、每步慢 `4%`（litmus 亦判 `NEGATIVE_OR_NEUTRAL`），常规微调须与 `AdamW` 并行对照。
- **定律 9（RL 阶段严禁使用验证 NLL 作为回滚判据，且勿用弱于 RL 的同尺寸教师重度蒸馏）** — **⚠️【量法或数据有误、待重跑】**：`#37` `N = 360` 历史记录中，验证器驱动的 RL 在 Pass@1 涨到 `36.9%` 时 ID NLL 停在 `0.46–0.71`；Phase 2 挂验证 NLL 回滚导致 `arm5/arm6` 落后 `SFT→RL` `4.4–6.5 pp`。**红队审查指出该实验端到端依据失效**：`fused_algorithm.py:932` 的 `max_new_tokens=14` 上限截断了需 `20–28` 个 pre-token 的 Domain-A 正解（`F011`），越忠实写完整 CoT 的教师/蒸馏臂被罚得越重，故“0.8B 教师弱于 RL”与“NLL 停在 `0.46–0.71`”均混入截断伪影；此外 `1,080 = 360×3` 存在跨种子池化（`F023`、`F027`），且同份封存档中 `arm4_tt_opd_only` 端到端显著输给 `arm_biased_renorm_topk`（`-2.59 pp, p=2.5e-5`，`R3-concl-L104-3`）。须放宽 `max_new_tokens ≥ 32` 后重跑再复核本定律。
- **定律 10（小样本神经控制元网络普遍过拟合且常数过重；极简硬规则与硬归零更强）**：跨 `#33/#34/#38` 实测表明，6–10 个元快照不足以训练泛化的神经控制器（`E_ψ` 留出相关性为负）；**【红队批注 `F007`、`R3-concl-L103-2`】** 原以 `#38` 硬归零 `ΔW → 0` 为“最稳定 NLL 净收益”的论据受 `F007`（两臂共享全局 RNG 未成对）与 `R3-concl-L103-2`（`#34` 静态窄模型 `1.1218` 低于 `#38 arm4` `1.1385`）动摇，待修复 RNG 重跑并补静态窄对照后再定论。

### 5.3 本批次新增封存结果索引（SHA-256 已独立核验）

| 批次 | 封存路径 | SHA-256 前 16 位 | 说明 |
| --- | --- | --- | --- |
| `#43` C1 导师基线 | `runs/c1_advisor_baselines/results.json` | `4d949d941f2f747b` | `N = 400` × 3 seeds 7 组前人基线（95% CI + McNemar；⚠️ 受 `R2-main-rrl-c1_advisor_baselines-2` / `F016` / `F022` / `F096` / `R3-concl-L99-1` 影响待重跑） |
| `#37` C6 梯度审计 | `runs/opd_rl_fusion/tt_opd_grad_parity.json` | `31ffb58c00347008` | 双态（异权重 + 高熵）`V = 248,320` 梯度保真 vs ACL'25 SLS |
| `#37` C6 端到端 | `runs/opd_rl_fusion/fused_benchmark_results.json` | `483b8c46639a32aa` | `N = 360` × 3 seeds 9 臂端到端（95% CI + McNemar；⚠️ 受 `F011` / `F023` / `F027` / `R3-concl-L104-3` 影响待重跑） |
| `#38` 硬归零拓宽 | `runs/emergence_widening_v3_crash_neg/results.json` | `ddacad7c137c81aa` | 3 seeds × 5 臂协同拓宽与硬归零过拟合通道 `ΔW → 0`（⚠️ 受 `F007` / `R3-concl-L103-1..3` 影响待重跑） |
| `#39` 提速筛选 | `runs/nano_speed_fusion/results.json` | `6670a6c77f01c09b` | 3 seeds × 8 臂优化器筛选 + 2.41M 从零预训练审计（见 `R3-concl-L101-1` / `R3-concl-L101-3` / `R3-concl-L102-1` 边界改写） |

---

## 6. 2026-12-05 精选增补实证（`#45 / #46 / #48` 入库与跨机 5090 经验护栏）

> 本节汇总新近独立验真的 3 项核心研究交付（`#46` 零回放数据无关读出协调、`#45` 跨词表可拆卸 UTF-8 字节桥、`#48` 异构公式神经网与编译外环）及双 RTX 5090（`5090-a` / `5090-b`）实测经验护栏。3 份原始 `runs/*/results.json` 元数据中包含本地缓存路径而未随 Git 推送，全部精确指标与完整 SHA-256 指纹留存于下。**【红队批注 `F211`】** 原文“按零路径泄漏门禁”并不存在——主仓 `HEAD 6d4db45` 中已有 31 份已追踪的 `runs/*.json` 含 `/Users/` 绝对路径（如 `runs/c1_advisor_baselines/results.json` 1 处、`runs/real_opt_watchdog/results.json` 13 处），仓库与 CI（`.github/workflows/research_rl_ci.yml`）均无路径泄漏门禁实现；另 `§6.4` 的 `105/128`、`114/128`、`+4.44 pp` 等 5090 实测数字在主仓 `runs/` 与 `docs/` 中无对应封存产物，属**未封存记录**。

### 6.1 Item `#46`：`c1_neural_reconciler`（`DataFree-Linear-Fold`，`Qwen3.5-0.8B`，`N = 400 × 3`）

- **封存指纹**：`runs/c1_neural_reconciler/results.json`（本地封存，SHA-256 `915ce18fb93b8a40d897f189a86c859bb560f164411db3df2c4b1e9330af3f56`）。
- **核心实证结果 — ⚠️【量法或数据有误、待重跑】**：历史记录 `DataFree-Linear-Fold`（`method6_datafree_linear_foldable`）在 **`0 B` 真实旧域回放**与 **`0` 额外推理参数**（fp64 解析折叠误差 `≤ 1.71e-13`）约束下，将共享读出抢夺压至 **`0.00%`**，取得综合 **`67.25% [64.5, 69.8]`** 与未见组合 **`test_AB 39.33% [34.0, 45.0]`**，在 `test_AB` 上以 **`+10.67` 至 `+16.00 pp`** 超越 6 组基线（原池化 McNemar `p ≤ 9.25e-4`）；非线性残差 MLP（`method7_datafree_residual_mlp`，`67.08%` / `AB 38.33%`）与线性折叠版打平（`p = 0.931`）。**红队审查指出原结论失效，须修复后重跑**：① **合成提示模板泄漏（`R2-main-rrl-c1_neural_reconciler-1`）**：`research_rl/c1_neural_reconciler/datafree_synth.py:429` 生成的 `syn_AB` 中一半样本（32/64）逐字复制了仅见于保留测试集 `test_AB` 的结尾指令（`Return only the resulting SIGMA-CALC/LOGIC-TRACE protocol code.\nCode:`）与 `Part 1/Part 2` 排列，“零 `test_AB` 模板泄漏”不成立，`test_AB` 优势受污染；② **复用 Domain A 标签泄漏数据集（`R2-main-rrl-c1_advisor_baselines-2`）**：同用 `datasets_400.py`，旧域与综合准确率失效；③ **跨种子池化（`F013`、`F097`）**：`1,200` 笔（`test_AB 300` 笔）实为同一份 `400` 题（`100` 题）× 3 种子串接，`p ≤ 9.25e-4` 与 `[34.0, 45.0]` 显著性/区间被夸大（注：种子层级 t 检验对 `BiC/probe/twin/assemble` 为 `0.012–0.049`，对 `stage1/stage2` 为 `0.065/0.058`）。
- **公平性披露与消融要求**：单用 `TLC-Fold Stage 1`（`method4`）综合准确率为 **`55.00%`**；在相同 64 条真实校准样本上直接训练的 `LinearProbe-64`（`method1`）综合可达 **`82.08%`**，但通用语言建模漂移为 `TLC-Fold Stage 2` 的 **`2×`**（`ΔLM +0.1769` vs `+0.0870`，而 `DataFree-Linear-Fold` 为 `+0.0392`）。后续 5090 论文实验须去除 `test_AB` 模板泄漏、修复 `datasets_400.py`、保留最小模式提示词（minimal schema prompt）并补跑 `syn_AB` 合成组合样本消融。

### 6.2 Item `#45`：`cross_tok_bridge`（可拆卸 `BLD` UTF-8 字节桥，`Qwen3.5-0.8B bfloat16`，`V_S = 512` vs `V_T = 248,077`，`N = 300 × 3`）

- **封存指纹**：`runs/cross_tok_bridge/results.json`（本地封存，SHA-256 `e930611b348c3b3b5c11b2366b2cb44c84358a02b345cfdeaa152bfafc32f5f3`）。
- **胜出方案（原 KEEP）— ⚠️【量法或数据有误、待重跑】**：历史记录可拆卸 **`BLD` UTF-8 字节桥（`arm2_bld_byte_bridge`）** 取得综合 Pass@1 **`5.00% [3.8, 6.6]`**、Pass@4 **`11.56%`**，训练墙钟增幅仅 **`+6%`**（`46.02s` vs `43.32s`），卸载后满足 **`0` 额外推理参数 / `0.0` 原生 logit 漂移**；原池化 McNemar 报告优于纯文本 `Fork-LUFFY`（`2.44%`, `p = 0.00592`）与 `X-Token`（`2.00%`, `p = 6.57e-5`），数值领先金标 SFT（`3.33%`，Bootstrap 95% CI `[+0.11, +3.22] pp`，McNemar `p = 0.0534`）。**红队审查批注（`F026`）**：`research_rl/cross_tok_bridge/benchmark.py:1540` 将同一批 `300` 题 × 3 种子串接为 `900` 笔独立配对做 McNemar 判 WIN，`p` 值被低估约 `3.5×` 以上；仲裁员按题目群集修正后，`arm2 vs arm1` 的 `p` 升至 `0.021`、`arm2 vs arm3` 仍 `< 5e-5`（题目层级仍低于 0.05 门槛），但种子层级配对 t 检验分别为 `p = 0.119 / 0.156`（`seed 0` 单种子 McNemar `p = 0.549 / 1.0`），缺乏种子层级显著性支持，须按群集/种子层级口径重算或扩多种子复验。
- **明确淘汰项（ELIMINATED）**：**`X-Token` 稀疏词表投影桥（`arm3_xtoken_proj_bridge`）** 尽管取得了最低验证 NLL（`0.915`），但真实生成 Pass@1 为全场最差（**`2.00%`**），已明确淘汰、不得用于生产蒸馏（仓库内保留其代码仅作为负对照基线以保证 12 项单元测试 100% 通过）。
- **跨词表阶段顺序假设（原“2B 护栏”降为待验证假设，`R3-concl-L136-1`）**：同批封存实验中实际跑了 `arm4_bridge_plus_fork_luffy`（`0.8B` 教师 / 约 `1.49M` 学生，3 种子均先用 `BLD` 热身 34 步、卸载桥后再做 14 步 `Fork-LUFFY + Dr. GSPO-CISPO`），其综合 Pass@1 仅 **`2.22%`**，显著劣于单用 `BLD` 的 `5.00%`（McNemar `p = 0.00155`），数值上也低于金标 SFT（`3.33%`）与无桥 `Fork-LUFFY`（`2.44%`, `p = 0.874`），且 RL 阶段 `79/84` 组（**`94.0%`**）全错（高于无桥 `arm1` 的 `76/84 = 90.5%`）。已删除原“走出 `0/K` 死区”与向 `2B` 外推的规定性表述；改写为：**在 `0/K` 死区内上线 RL 无益；`BLD` 热身后接 RL 在 `0.8B / 48` 步设置下亦未见收益，须在 `2B` 上以更长 RL 预算重新验证**。

### 6.3 Item `#48`：`hetero_formula_rsi`（`SafeHeteroFormulaNet` + `FormulaCompiler`，`Qwen3.5-0.8B bfloat16`，`N = 300 × 3`）

- **封存指纹**：`runs/hetero_formula_rsi/results.json`（本地封存，SHA-256 `8c934ec98be9af008db19d665d8df2ed4d496cfe3013e1240c8007427c0e9721`）。
- **Track B（符号面外推与零漂移编译）**：`SafeHeteroFormulaNet` 在全部测试面实现 **`0.00` NaN**、硬归零剪枝后仅保留 **`1` 个有效项**，编译后前向最大绝对误差 **`≤ 1.19e-7`**，延迟低至 **`0.56 µs`（标量）/ `15.45 µs`（张量）**；**【红队改写 `R3-concl-L143-2`】** 在 4/4 个目标面上相对 Homo-MLP / Pure-KAN / Vanilla-EQL 的真实 OOD MSE 领先区间为 **`1.44×–2.93×10^6×`**（最弱为 `entropy_gated_adv` 对 Homo-MLP 仅 **`1.44×`** 且 `seed 0` 落后 `0.005126 vs 0.002962`；按面分列对 MLP / KAN / EQL：`qwen_lottery_response` `9.06× / 5.57× / 54.1×`，`luffy_rational` `9.59× / 18.5× / 370×`，`entropy_gated_adv` `1.44× / 29.9× / 28.8×`，`log_snr_decay` `5,678× / 1,258× / 2.93×10^6×`；原写 `9.1×–5,678×` 仅截取了 Homo-MLP 在两面上的倍数），并在 2/4 个面上优于 GP-SR（其中 `log_snr_decay` 领先 **`804×`**）。
- **Track A（外环编译型训练律，24 步短程照妖镜）— ⚠️【量法或数据有误、待重跑】**：编译出的 1 项熵阻尼有理公式将控制器开销压至训练总耗时的 **`0.0263%`**（较在线 MLP 的 `0.3445%` 降低 **`13×`**，近乎零控制器税），历史记录综合 Pass@1 **`28.89% [26.0, 31.9]`** 与 OOD **`43.67%`**，在 24 步预算下与手工调优的 `LUFFY`（`28.89%`）统计打平（`p = 1.000`）。**红队审查批注**：① **指标错挂（`F212`）**：OOD `43.67%` 相对冻结基线（`43.00%`）仅 `+0.67 pp`（CI `[-0.67, +2.0] pp`，`n10=3, n01=1`，精确 **`p = 0.625`**，不显著）；原挂在 OOD 后的 `p = 0.027` 实属综合 Pass@1（`n_pairs=900, n10=35, n01=18`）；② **冻结基线复制 3 份 + 跨种子池化（`F009`、`F017`）**：`research_rl/hetero_formula_rsi/track_a_rl_rsi.py:1084, 1162` 将仅评测一次的冻结基线缓存复制 3 份，并与 `300` 题 × 3 种子串成 `900` 笔独立配对计算 McNemar（`p = 0.027`）与 Wilson CI `[26.0, 31.9]`；`arm5 vs arm0` 逐种子差为 `+5.0 / +0.33 / +0.33 pp`（几乎全由 `seed 0` 驱动），种子层级 t 检验 `p = 0.349`、符号检验 `p = 0.25`，原显著性与 CI 失效，须改用题目群集或种子层级检验后重评并开展 **`≥100` 步长程 RL 验证**。

### 6.4 跨机双 RTX 5090 经验护栏（2026-12-05 实测；注：未封存记录，主仓 `runs/` 与 `docs/` 暂无对应产物路径，见 `F211`）

- **2.02B 从零预训练（`5090-a` 实测）**：2D Muon 权重采用 BF16 最近偶数舍入（RTN）在尾段与 Stage 2 会遭遇更新下溢（学习率 `3.6e-4 → 1.2e-4` 逼近或落入 BF16 半 ULP `6.1e-5 / 1.22e-4`）；必须启用 **Triton BF16 随机舍入（Stochastic Rounding）**，对 1D RMSNorm 与词表嵌入严格置 **`wd = 0`**，在 Stage 1 梯度累积内混合 **`8-ZH + 8-EN`** 微批，并采用 **WSD + Stage 2 重预热（re-warmup）** 调度。
- **4B / 0.8B CUDA 实测边界（`5090-b` 实测）**：
  - 对冻结预训练 SwiGLU MLP 做事后硬符号替换受限于内部叠加（superposition）墙（`4B` 精度 `105/128 < 114/128`、压缩上限 `2.43×`，且 p50 延迟反向劣化 `1.187 → 1.362 ms`；未封存，见 `F211`）；因此 `SafeHeteroFormulaNet` 应聚焦于**外环零税编译型训练律**，而非硬替换大模型内部 FFN。
  - 在 5090 CUDA 常规提速路径中，**不再默认启用 `Cosine-BO` 与 `Staged Apex`**，保留 **`Adafactor + AutoClip`**（注：显存受限时条件保留，见 `R3-concl-L101-1`）搭配**零探针看门狗（Zero-Probe Watchdog）**（注：低频快照未实测验证，见 `R3-concl-L19-1`）作为默认稳定配置。
  - 2B LoRA 第 100 步实测中，尺度不变 $O(r^2)$ 谱正则损失在 B1 OFF 配置下带来 **`+4.44 pp [+1.11, +8.89]`** 的有效增益（未封存，见 `F211`）。

### 6.5 本批次新增模块与本地封存 SHA-256 索引

| 批次 | 仓库模块与单测 | 本地封存原始 JSON（因含本地路径未入库） | 完整 SHA-256 |
| --- | --- | --- | --- |
| `#46` | `research_rl/c1_neural_reconciler/`, `tests/research_rl/test_c1_neural_reconciler.py` | `runs/c1_neural_reconciler/results.json` | `915ce18fb93b8a40d897f189a86c859bb560f164411db3df2c4b1e9330af3f56` |
| `#45` | `research_rl/cross_tok_bridge/`, `tests/research_rl/test_cross_tok_bridge.py` | `runs/cross_tok_bridge/results.json` | `e930611b348c3b3b5c11b2366b2cb44c84358a02b345cfdeaa152bfafc32f5f3` |
| `#48` | `research_rl/hetero_formula_rsi/`, `tests/research_rl/test_hetero_formula_rsi.py` | `runs/hetero_formula_rsi/results.json` | `8c934ec98be9af008db19d665d8df2ed4d496cfe3013e1240c8007427c0e9721` |
