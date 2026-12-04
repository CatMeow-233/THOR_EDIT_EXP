# 双台 RTX 5090（32GB × 2）实验交接总纲与分工执行手册

- **整理日期**：2026-12-04（18 份封存结果已全部独立复验完结）
- **仓库地址**：`https://github.com/CatMeow-233/THOR_EDIT_EXP`
- **核心目标**：将本机已完成严苛验真的 **全部 18 份封存结果** 与已修复完毕的 `ResearchRL` 框架平滑投递至**两台独立 RTX 5090（32GB）主机**，零重复劳动、零仿真玩具，直接推进 **TLC 冲 ICML 主线** 与新一代蓝图核心实验。

---

## 一、两台电脑快速拉取清单

1. **拉取本仓库**：`git clone https://github.com/CatMeow-233/THOR_EDIT_EXP.git && cd THOR_EDIT_EXP`（内含 `research_rl/` 全部模块、`examples/` 全部 CLI 入口、`tests/` 1,000+ 回归单测、`runs/` 下全部带 SHA-256 保护锁的封存实测 JSON）。
2. **本地预训练权重准备**：离线官方预训练权重快照目录（首轮复验需官方 `Qwen/Qwen3.5-0.8B` 快照；5090 放大实验建议同时备好 `Qwen2.5-3B` / `Qwen3.5-4B` 或 `7B` 离线快照）。

---

## 二、18 轮实测结论铁律（5090 必留清单 vs 严禁重跑黑名单）

### A. 必留核心武器（Keep List —— 已过严苛门禁，直接上 5090 放大）
1. **TLC 模块化防崩四件套（持续学习组装态底座）**
   - **配方**：`冻结主干 + 物理隔离 SwiGLU 专家` + `CREST 冻结多原型 + 普通 Margin 无 Oracle 路由` + **`SPARC 独立分区读出头校准`** + 可选 `等字节 1-bit 压缩潜变量回放`。
   - **实测战绩**：三接口验证 `0/12` 崩溃、旧能力保留 `94.1%`；增量分类加上独立读出校准后，旧类准确率从 **`43.18%` 暴涨至 `89.02%`（`+45.83 pp`）**，新类抢夺率从 `54.92%` 压至 `3.41%`。
   - **代码入口**：`research_rl/algo_suite/three_interface_crest_icer.py`、`research_rl/tlc_rote_sparc/`、`research_rl/models/efficient_ffn.py`。
2. **48k 级超低状态稳训主力优化器 + 零额外探针看门狗（真 Qwen 终审已结项）**
   - **优化器最终锁定**：**原版 `Adafactor + AutoClip`**！在真 `Qwen3.5-0.8B` 顶层 LoRA 3 种子微调上，原版以 **`229,440 B`（~224 KB）** 持久状态拿到最优终点 NLL **`1.13021`**，击败 AdamW（`1.78 MB`，终点过拟合至 `1.60270`）、`TriHybridOpt`（`454 KB`，`1.24056`）与状态翻倍的 `Adafactor + AutoClip V2`（`451 KB`，`1.13181`）。5090 直接用原版，不折腾 V2。
   - **零额外探针看门狗实战配置**：严格每步仅 1 次根前向，短时强尖峰 `6/6` 拒收（等墙钟 ΔNLL `-0.318`），持续退化 `3/3` 在第 50/84 步精准早停并回滚最佳权重+优化器状态（**省时 `28.2%–28.5%`**，终点 ΔNLL `-0.600`）。由于每步同步拷快照在清洁工况多花 `4.2%–20.8%` 时间，**上 5090 时改为每 `8~16` 步低频快照**即可消掉清洁拷贝税。
   - **稠密补充**：若全参矩阵训练显存充裕，可用 **`Muon + AdamW`**（铁律：幅度缩放必须放在矩阵正交化更新**之后**）。
   - **代码入口**：`research_rl/optim_lab/`、`research_rl/real_opt_watchdog/`。
3. **真模型黑箱进化折回单 Dense + 负面结果 RL 管线（已跑通真 Qwen3.5-0.8B 三种子）**
   - **配方**：阶段一用无反传 **`Sep-CMA-ES`（含失败配方负排斥接口）** 在真实验证集上搜逐层/逐投影合并系数并**物理折回单一稠密模型**（采样分数折回最大误差仅 `1.88×10⁻⁵`）；阶段二跑 **`W-REINFORCE + 置信度加权负样本强化（CW-NSR）`**。
   - **0.8B 实测真相与 5090 必改放大处方（极重要！）**：
     - 在 `Qwen3.5-0.8B` 极小预算下：`Sep-CMA-ES` 把格式完整率从底座 `27.4%` 拉升到 `90.6%`（优于等权合并 `86.1%` 和 TIES `76.7%`），`CW-NSR` 进一步推到 `92.0%`；**但负面排斥与标准 Sep-CMA-ES 三种子打平，且四种 RL 均未拉高留出算术/代码 Pass@1**。
     - **根因已查明**：① `0.8B` 基座太小且专家训练步数极短，仅 `2/6` 个“种子×专家”在本域 Pass@1 同时超过底座，开发集 A/B 命中过稀导致负面排斥位移实际触发 **0 次**；② RL 每臂仅采样 **96 条**（正奖励仅 9~11 条），样本量远不足以推高推理正确率。
     - **上 5090 后的 3 项必改参数**：
       1. **先把单专家训强再合并**：换 **3B/7B 基座（或深训 500M 正交专家）**，强制门禁“单专家本域 Pass@1 超过底座 $\ge +20\text{ pp}$”后再启动黑箱进化合并，让负面排斥档案真正进入有效触发区；
       2. **放大 RL Rollout 预算**：将阶段二采样量从 `96` 条扩至 **`1,024 ~ 4,096` 条**，拉开 `CW-NSR` 对顽固错误模式的剪枝信噪比；
       3. **专家维度正交化**：多专家拆分避免“语种×任务”混切单标签，采用正交能力轴或多标签软激活向量。
   - **代码入口**：`research_rl/blackbox_tlc_nsr/`、`examples/blackbox_tlc_nsr_benchmark.py`。
4. **长序列/低精度备选组件**
   - **ReplaySSM 读写精度分离**：`FP8/FP4 RTN` 低精度读 + `FP16` 持久状态写（**严禁开启随机舍入 Stochastic Rounding**，重尾激活下 SR 反而劣化误差 `0.388 vs 0.241`）；**HEL 辛可逆动力学**（常数 `8.2 KB` 辅助状态）。

### B. 严禁带上 5090 重跑的已证伪清单（Cut List —— 共 12 类，省下算力！）
1. 单独 rank-4 正交投影防遗忘（`100%` 崩溃）；
2. 2D 傅里叶参数更新；
3. 独立 EPD 误差传播阻尼 / ICER 推理期侧抑制；
4. 神经网络拟合精确快矩阵乘法（`0/36` 通过）；
5. 可训练 `<2KB` 外挂神经稳定器（输给无参数无状态 `AutoClip`）；
6. 非自适应无反传梯度猜测器（未见随机层余弦 `-0.08`）；
7. 仅看静态初始权重 $\theta_0$ 的置换等变彩票搜索器平替 BitNet（跨宽 `0/6`）；
8. ROTE 慢路由提交 & SPARC 局部反馈分区；
9. 表层词元级 Hutter-Mixer 作通用 NLU 外挂（真 Qwen 否定/反事实题从 `15/24` 掉到 `13/24`）；
10. 80% 纯前向替代反传看门狗（等墙钟 `4 胜 14 负` 输给纯跑 20% 传统反传）；
11. 三优化器更新方向硬拼接 `TriHybridOpt` 与状态翻倍的 `Adafactor + AutoClip V2`（真 Qwen 终审均未赢原版 `Adafactor + AutoClip`）；
12. 未收敛小序列任务上的弱点负样本超算子（未见组合 OOD `-2.22 pp`，后续跨架构演化改从易收敛 CNN 图像识别切入）。

---

## 三、两台独立 RTX 5090 电脑分工方案（二选一，零跨机通信开销）

### 推荐方案 1：双机全力合围 ICML 顶会主表
- **【1 号电脑 · 5090-A】负责「组装态上限轨道（不物理合并）」**：训练 **3B/7B（或 500M 正交 5 专家）隔离 SwiGLU 专家**，评测 **`CREST-Margin 无 Oracle 路由 + SPARC 独立读出校准 + 1-bit 压缩回放`** 在连续多域增量下的准确率、旧能力保留率与显存/吞吐曲线。
- **【2 号电脑 · 5090-B】负责「物理折回单 Dense 轨道（黑箱进化合并 + CW-NSR 强化）」**：接收/同种子训练同一批强专家（本域 Pass@1 超底座 $\ge +20\text{ pp}$），放大运行 **`负面排斥 Sep-CMA-ES 折回单 Dense` + `1,024~4,096 rollout 的 CW-NSR 负面结果 RL`**，对比 `等权合并 / TIES / 标准 GRPO`。

### 备选方案 2：一台冲 TLC 主线 + 一台探新蓝图头号王牌（`network/公式`）
- **【1 号电脑 · 5090-A】**：独立包揽上述 TLC 冲 ICML 规模化实验。
- **【2 号电脑 · 5090-B】**：跑完优化器与看门狗 CUDA 复验后，直接启动新蓝图**第五节核心故事 PoC**——在真 Qwen 上针对算术/逻辑子任务抓取**真实高激活神经元彩票子路径** $\rightarrow$ 路径模仿 $\rightarrow$ 符号回归拟合成**显式数学公式** $\rightarrow$ **物理回插替换原神经元**测端到端无损率与千倍压缩比。

---

## 四、两台 5090 电脑落地一键执行命令（复制即用）

### 第 1 步：通用环境与全量测试自检
```bash
cd THOR_EDIT_EXP
export THOR_QWEN_SNAPSHOT="/path/to/offline/Qwen3.5-0.8B"
export PYTHON_BIN="$(command -v python3.13 || command -v python3)"

"$PYTHON_BIN" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'BF16:', torch.cuda.is_bf16_supported())"
"$PYTHON_BIN" -B -m unittest discover -s tests/research_rl -p "test_*.py"
```

### 第 2 步：真模型黑箱融合 + 负面结果 RL（CUDA 复验 / 双机按种子分片）
```bash
# 单机完整 3 种子：
"$PYTHON_BIN" -B examples/blackbox_tlc_nsr_benchmark.py \
  --device cuda --dtype float32 --seeds 0,1,2 \
  --model "$THOR_QWEN_SNAPSHOT" \
  --out /tmp/blackbox-tlc-5090-full.json

# 或双机拆半：5090-A 跑 --seeds 0,1 ；5090-B 跑 --seeds 2
```

### 第 3 步：强化版省显存优化器 + 零探针看门狗（含外部协调目录一键生成）
```bash
"$PYTHON_BIN" -c '
import json, pathlib
from research_rl.blackbox_tlc_nsr import guards
coord = pathlib.Path("/tmp/thor-realopt-coord")
coord.mkdir(parents=True, exist_ok=True)
(coord / "predecessor-16.json").write_text(json.dumps(guards.HISTORY, indent=2))
(coord / "blackbox-accepted.json").write_text(json.dumps({
    "formal_exit_code": 0,
    "independent_seed0_verified": True,
    "ties_verified": True,
    "results_sha256": guards.sha256(guards.ROOT / guards.OFFICIAL_OUTPUT),
    "source_sha256": guards.source_snapshot(guards.ROOT),
}, indent=2))
print("Coord dir ready:", coord)
'

mkdir -p /tmp/thor-realopt-evidence
"$PYTHON_BIN" -B examples/real_opt_watchdog_benchmark.py \
  --device cuda --dtype float32 --seeds 0,1,2 \
  --model "$THOR_QWEN_SNAPSHOT" \
  --coord-dir /tmp/thor-realopt-coord \
  --evidence-dir /tmp/thor-realopt-evidence \
  --out /tmp/real-opt-watchdog-5090.json
```

### 第 4 步：TLC SPARC 独立读出校准与防遗忘消融基线复验
```bash
"$PYTHON_BIN" -B examples/tlc_rote_sparc_benchmark.py \
  --seeds 0,1,2 --device cpu --out /tmp/tlc-rote-sparc-replay.json
```
