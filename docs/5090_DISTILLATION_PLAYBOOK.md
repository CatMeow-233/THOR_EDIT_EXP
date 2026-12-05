# RTX 5090 后训练蒸馏与 RL 实战总纲

- **目标**：在仅有现成大模型教师权重的前提下，将 **2B–4B 小模型**的后训练能力上限推到接近极限。
- **适用硬件**：两台独立机箱单卡 **RTX 5090（`2 × 32 GB VRAM`，独立主机经局域网互联）**，亦兼容单台 5090 同步分阶段换载。
- **实证依据**：汇总截至 `2026-12-05` 在 `THOR_EDIT_EXP` 真 `Qwen/Qwen3.5-0.8B` 上完成的所有独立验真结果（`#21`、`#29`、`#31`、`#32`、`#37`、`#38`、`#39`、`#43`），明确区分**已实测验证结论**与**待 5090 跨尺寸/大矩阵验证项**。

---

## 一、先选对路线：词表是否一致决定蒸馏范式

| 场景 | 对应任务 | 核心蒸馏法 | 是否依赖同词表 | 5090 推荐教师形态 |
| --- | --- | --- | :---: | --- |
| **路线 A（核心主线）** | **单独自建 Tokenizer 的 2B 多专家拼合 Base** 冲极限上限 | **两阶段跨词表在策略蒸馏 + RL**：`Fork-Prefix LUFFY`（仅 `0/K` 全错死区救场）+ `Dr. GSPO-CISPO`（`mixed` 组纯在策略）+ 护栏微 SFT（后续接入经 `N≥300` 基线验证的可拆卸字节/稀疏投影转化桥） | **否（天然跨词表）** | 机 A 单卡 5090 跑 Unsloth 量化 `Qwen 32B-A3B` 或 Strata `Ultra` 档 `Qwen4-35B-A3B`（`28.08 GB` VRAM + `11.5 GB` Q4 PLE 放 RAM） |
| **路线 B（同词表白盒 / C6）** | **同词表小模型**（如 `Qwen3-4B / 32B-A3B → Qwen3-0.6B / 1.7B / 4B`） | **解析第 33 尾桶零方差 OPD（`199 B/tok` 紧凑包）** + 按终态选 KL 方向（直出用 Reverse-KL，接 RL 用 Forward/Hybrid-KL）+ 按需 RSTG RL（Pass@1 回滚） | **是（强制字节级对齐）** | 机 A 离线/异步吐出 `199 B/tok` 紧凑分片（千兆网每百万 token 仅传 `1.59s`），机 B 专跑学生更新 |

---

## 二、路线 A（核心主线）：跨词表 2B 冲极限蒸馏 + RL 方案

### 2.1 三阶段核心流程（`Fork-Prefix LUFFY + Dr. GSPO-CISPO`）
1. **`mixed` 组（有对有错，教师权重强制为 `0`）**：
   - `Dr. GRPO` 去标准差与句长偏置优势 $\hat{A}_i = r_i - \bar{r}$；
   - `GSPO` 序列级几何平均重要性采样比率（专治多专家/MoE 路由方差）；
   - `CISPO` 仅裁剪重要性权重（`stop-gradient`）+ `DAPO` 非对称 `Clip-Higher`（$\varepsilon_{\text{high}} \approx 0.28$），保留低概率关键转折 token 梯度；
   - 轻量 `CW-NSR`（权重 `0.10–0.15`）压制高置信错答；过滤过长截断样本。
2. **`all_wrong` 组（`0/K` 全错死区，打破纯 RL 冷启动卡死）**：
   - 切勿使用 DAPO Dynamic Sampling 直接丢弃 `0/K` 组；
   - 按学生局部预测熵峰值并对齐至 **UTF-8 字符 / 换行 / 步骤边界** 切出纯文本前缀，异步向机 A 大教师请求纯文本续写并过**硬验证器**；
   - 用学生自建 Tokenizer 重编码验证通过的教师续写，以 `LUFFY` 重塑重要性权重 $w(t) = \frac{\pi_\theta(y_t|y_{<t})}{\pi_\theta(y_t|y_{<t})+\gamma}$（$\gamma \approx 0.1$）混入更新，并在分叉点后前 15%–25% 窗口赋高权、尾部衰减。
3. **防漂移与防遗忘护栏（`#29/#31/#32/#38` 真模型教训）**：
   - 严禁长程无护栏 RL 裸奔（`#32-B` 实测 104 步无护栏 CISPO 漂移 `-11.81 pp / +3.33 NLL`）；
   - 挂载冻结初始策略 KL 红线 + 低频验证器 Pass@1 早停与 `0.0` 漂移最优权重回滚（**切忌在 RL 阶段用验证 NLL 回滚，会压制验证器探索！**）；
   - 收尾加极轻剂量护栏微 SFT（`0.25×–0.35× lr` + 通用语言锚点回放，`#32-B` 实测拉回 `+3.82 pp / -3.20 NLL / ΔLM -0.0734`）。

---

## 三、路线 B（同词表白盒 / C6）：解析第 33 尾桶零方差 OPD

- 成品包位置：[`research_rl/opd_rl_fusion/`](../research_rl/opd_rl_fusion/)，CLI：[`examples/opd_3arm_5090_litmus.py`](../examples/opd_3arm_5090_litmus.py)，单测：`20/20 PASS`。
- **双态梯度保真审计（真 `Qwen3.5-0.8B`，`V = 248,320`，`top-32`，`199 B/tok` = `2,495.7×` 压缩）**：
  - 在真实异权重师生（已训领域 LoRA 教师 vs 未微调基座，`KL = 2.259`）下，解析第 33 尾桶零方差取得 Logit 余弦 **`0.9998`** / 相对 $L_2$ **`0.0192`**；优于有偏重归一化 `top-32`（`0.0475`，高熵下恶化至 `0.4969`），误差较单抽 `Sparse Logit Sampling (ACL'25)`（RLOO `0.2634` / 原生 `5.938`）低 **`13.7×–308×`**。
- **本机 `N = 360` 同尺寸实测暴露的 5090 必改红线**：
  1. 本机 `0.8B → 0.8B` 教师自身上限仅 `33.61%`（低于纯 RL `36.20%`），导致全部纯 OPD/融合臂落后于 `SFT→RL`（`36.94%`）；**5090 必须换真跨尺寸强教师（`Qwen3-4B / 32B-A3B → 0.6B/2B`）**；
  2. 接下游 RL 前优先 `--kl-mode hybrid_tail` 或 `forward`，防止纯 Reverse-KL 在尖锐教师上压死 `Pass@4`；
  3. RL 阶段严禁使用基于验证 NLL 的回滚，改用验证器 `Pass@1` 回滚。

---

## 四、5090 即用验证命令（全部强制 `--dtype bfloat16`）

```bash
# 0. 全量精选单元测试（49/49 PASS）
python3 -m unittest \
  tests/research_rl/test_c1_advisor_baselines.py \
  tests/research_rl/test_opd_rl_fusion.py \
  tests/research_rl/test_emergence_widening_v3_crash_neg.py \
  tests/research_rl/test_nano_speed_fusion.py -v

# 1. C6 同词表跨尺寸真实教师-学生梯度保真审计（必跑第一步）
python3 examples/opd_3arm_5090_litmus.py \
  --teacher /path/to/Qwen3-4B \
  --student /path/to/Qwen3-0.6B \
  --device cuda --dtype bfloat16 \
  --verify-tt-opd-grad --topk 32 --mc-samples 256 \
  --out runs/opd_rl_fusion/5090_grad_parity.json

# 2. 单卡 5090 分阶段三组白盒 OPD 对照 + 同配置 RSTG-CISPO RL
python3 examples/opd_3arm_5090_litmus.py \
  --teacher /path/to/Qwen3-4B \
  --student /path/to/Qwen3-0.6B \
  --device cuda --dtype bfloat16 \
  --kl-mode hybrid_tail --topk 32 \
  --steps 40 --refresh-rounds 3 --batch-size 8 \
  --chain-rl --rl-steps 24 --rl-draws 8 --rl-kl-redline 0.35 \
  --out runs/opd_rl_fusion/5090_3arm_chain_rl.json

# 3. C1 多专家融合 7 组前人基线对照（N=400 × 3 seeds，含 95% CI 与 McNemar 检验）
python3 examples/c1_advisor_baselines_benchmark.py \
  --device cuda --dtype bfloat16 --seeds 0,1,2 \
  --out runs/c1_advisor_baselines/5090_results.json
```

---

## 五、5090 优化器与避坑铁律（源自 `#38 / #39` 实测）

- **微调 / 后训练优化器首选**：`Adafactor + AutoClip + Cosine`（省 `95.8%` 状态、早期 `1.33×` 提速、唯一零遗忘 `ΔLM -0.0049`）或 `Polar-Express Muon + Cosine`（省 `50%` 状态、精度追平 AdamW）。
- **严禁用于微调**：`NorMuon + WSD + SoftCap(30)`（直接崩至 `ΔLM +2.62`）与双前向 RHO 选批（拖慢 `+127%`）；`Nano-TLC + NorMuon + WSD`（从零预训练步数提速 `1.75×`）仅留给 **5090 2B Base 从零预训练** 开 `torch.compile` 测大矩阵净墙钟。
- **过拟合剪除**：优先硬归零过拟合通道 `ΔW → 0`（`#38` 实测较纯软控制 3/3 胜出且省时 `-9.8%`），拒绝堆叠高常数软控制元网络。
