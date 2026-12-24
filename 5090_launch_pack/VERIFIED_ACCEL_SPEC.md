# 5090 训练加速规格 · #140

适用对象为 GPT 的 Python / Triton 训练栈和 Claude 的 `surogate` C++ / CUDA 栈。以 `b2587fb` 为基线。**所有新增能力显式启用，原启动脚本、AdamW 基线、VERL 默认值保持不变。**

- **5090 实卡** 指已有机器记录。5090-b 的倍率沿用 #140 提供的实机回报，本次未重跑。
- **Mac MPS** 指历史 WikiText-103 训练或模拟。**Mac CPU** 指本次张量、梯度、编译和回归测试。历史报告按事项、目录名和实验臂定位，未随包复制权重。
- **条件推算·待上卡** 指容量预算、预期速度或待实现接口。比较收敛用达到同一 NLL 的训练秒数，比较吞吐用有效词元/秒。不同分母的倍率不可直接相乘。NLL 越低越好。

## 1. 5090 主线清单与启用条件

| 组件 | 已有证据 | 上线决策 |
| --- | --- | --- |
| WSL2 Linux + `torch.compile` + Triton 3.6 | **5090 实卡** · 5090-b 相对原生 Windows **2.51×–2.68×** | 用 Linux 环境做 Python 基线。分开报编译冷启与稳态，换模型后复测。 |
| NorMuon + SR | **Mac MPS** · 约 4M 参数、5 层。相对 AdamW，NorMuon 系列到达同种子目标的时间倍率 **2.75×–4.78×**。纯 BF16 权重、无 FP32 主权重的 SR 臂含梯度 **16.0 → 9.60 B/参（−40%）**，MPS 峰值采样下界 553.9 → 532.0 MB，篇章 55.99% → 64.84%，语法 60.55% → 66.41%。 | 首先对照 NS5。#133 `small_lm_train_stack` 中 101 的 NorMuon+SR 为 4.781×，102 的 2.751× 来自保留主权重的 NorMuon。这个区间不能作为纯 SR 双种子结论。101 的 SR 臂吞吐 91,225，AdamW 为 100,547 词元/秒。 |
| 可选 4 步 Remez Polar Express | **Mac MPS** · #138 Track 2 首轮，101，o2 对 o0。优化器单步 7.949 → 6.901 ms（−13.2%），等时 ΔNLL **−0.0028**，持久状态没有增长，采样均为 540.39 MB。 | 首轮整段训练仅快 0.086%。第 4 节的双种子复核未复现稳定收益，保持 `ns5` 默认。 |
| FP8 E4M3 + SR | **Mac MPS 仿真** · #132 `small_lm_gstack_nvfp4_132` q3 对 q1，101。反传 `dY` 和 BF16 权重写回随机舍入，前向 X/W 就近舍入。512 步测试 **4.5568 vs 4.5676（−0.0108）**，首次观测达标在 480/512 步。RTN q2 为 4.64115，比 q3 **+0.0844**，比 q1 +0.0736。 | **条件推算·待上卡** · 假设原生端到端 1.5×–1.8×，乘 512/480 得 **1.60×–1.92×**。仿真重建后仍以 BF16 做 GEMM，q3 语法 55.08% 低于 q1 的 66.41%。多种子、原生格式与实卡吞吐均待验。 |
| 分块 CE 重算 + VERL 三开关 | **Mac CPU** · [合并对照 §4.6](LAUNCH_5090.md#46-合并修复的-cpu-对照2026-12-23) 中反向保留 **521.03 → 9.03 MiB（约 58×）**，`torch.compile(backend="aot_eager", fullgraph=True)` 单图 **0 断图**。训练与验证共用马尔可夫转移表，独立采样、完整序列去重，消除分布错配。 | 先用 [speed_modules.py](speed_modules.py) 的 `ChunkedLinearCrossEntropy`。上述数字为 FP32、N=4096、d=64、V=32768、chunk=512，用保存张量的底层存储去重，含权重。整模峰值、完整 actor 编译和实卡吞吐另测。 |
| WSD + 异步 CPU EMA | **Mac CPU** · WSD 最后 20% 退火，CPU 维护 FP32 或 BF16 影子，**额外 GPU 常驻影子 0 B**。 | 按 5090-a 的经验，单独开关日程和 EMA。只读取更新后权重，EMA 只用于评估或导出，禁止反写训练参数、动量或二阶矩。零吞吐税是验收目标。D2H、主存带宽、线程等待和最终同步均计时。 |
| DoReMi / Exp3 | **Mac MPS** · #133 `small_lm_rsi_steer_133` A 组，双种子相对均匀余弦到标 **1.10×–1.14×**，等时四域 NLL 4.7842 → 4.7380、4.7813 → 4.7443。 | **仅在失衡多域语料开启**。复用已有训练损失，零额外搜索。干净域 B·101 手调臂仅 0.972×，采集遥测有成本。 |
| 双机 DiLoCo | **条件推算·待上卡** · 两台独立单卡 5090 通过局域网周期性交换权重差，架构预期 **约 1.9×**。 | 固定全局词元量，扫描本地更新间隔，计通信、慢机等待和外层更新。与单机比较达标秒数，未实跑。 |

VERL 三项沿用 [LAUNCH_5090.md §4.5](LAUNCH_5090.md)，均默认关闭。先开 `actor_rollout_ref.actor.fused_logprob.enable`，保留 `dw_accum_dtype=auto`。熵系数为零时再开 `actor_rollout_ref.actor.entropy_no_grad_if_coeff_zero`。判定器确定时可开 `trainer.reuse_first_reward`，避免重复评分。另有 `actor_rollout_ref.rollout.offload_actor_before_kv_cache`，需参数卸载及 vLLM 的分阶段唤醒支持，不属于下节的零卸载配置。

**条件推算·待上卡** · 7B，V=152064、d=3584、49152 词元、chunk=1024，完整 BF16 logits 加梯度约 29.9 GB，分块临时量 1.56 GB 加 FP32 dW 2.18 GB 约 **3.7 GB**。还要计最终 BF16 dW、保存的 hidden 和其余网络。不能把 29.9 → 3.7 GB 当作整步峰值测量。

## 2. 8 GB 消费卡的零卸载预算

以净可用上限 **7.0 GiB** 为例，1 GiB = 2³⁰ B，1 GB = 10⁹ B。下表均为**条件推算·待上卡**。容量乘法只覆盖注明的张量。

| 路径 | 张量预算 | 可行性判据 |
| --- | --- | --- |
| 常规全参，约 650M | 按历史 NorMuon + SR 的 9.60 B/参，约 5.81 GiB，余 1.19 GiB | 不卸载权重和状态。须以实际词表、序列长度和 micro-batch 验证峰值与满速吞吐。 |
| `low_vram_8g`，约 1.3B 全参 | BF16 + SR、按行每 128 元素 INT8 动量、反传内更新释放全局 2 B/参梯度、分块 CE（上述探针约 9 MiB）、激活重算。按 **约 4.5 B/参** 为 5.45 GiB，余 1.55 GiB。 | 若实为 5.5 B/参已占 6.66 GiB，只余 0.34 GiB。预算须容纳最大活跃梯度、FP32 临时矩阵、激活、CE 工作区和分配器开销。超额就缩小批量、序列或参数规模。 |
| LatentMoE，0.3B 活跃 / 2.8B 总参 | 共享骨干 NorMuon+SR，稀疏专家以 FP8 / NVFP4 存储，按命中块解量化做 BF16+SR SGD，无专家动量和主权重。目标 **5.5–6.5 GiB**。 | 需原生稀疏更新，禁止常驻整表 BF16 副本。举例将 0.3B 全按骨干 9.6 B/参、2.5B 按 1.0625 或 0.5625 B/参估算，分别约 5.16 或 3.99 GiB，另计路由、临时块、激活与通信。实际活跃专家占比必须重算。 |

**精确计量。** [normuon_sr.py](normuon_sr.py) 仅计参与更新的唯一参数，绑定头随嵌入走 AdamW。设总数 P、AdamW 参数数 A、矩阵形状为 r×c。权重 2P B，常规梯度 2P B，AdamW 两个 FP32 矩 8A B。矩阵各有 4r B 行二阶矩，另加 BF16 动量 2rc B，或 INT8 编码 rc B 加 FP32 标尺 4r⌈c/128⌉ B。原地模式扣去 2P 后另测即时梯度。历史 9.60 来自 FP32 矩阵动量和约 40% 嵌入占比，新代码默认 **BF16 矩阵动量**，不沿用历史常数或收敛结论。

**Mac CPU 实测** · 自带 `MiniSwiGLULM`，6 层、d=64、FFN=192、4 头、V=1280、绑定嵌入，共 402,240 参。常规 **7.276372 B/参**，INT8 反传消费后 **4.527924 B/参**，加最大同时存活的 `.grad` **4.935243 B/参**。两次反向在消费前逐参数检查，最多一个 `.grad`，163,840 B。该上界只覆盖参数、状态、叶梯度，不覆盖 autograd 内部部分和、算子临时量或进程峰值。词表大或模型浅时可能超过 5.5。

## 3. surogate 原生接口与 5090 开机 15 分钟探针

对接版本为 **surogate 仓库** `claude/cool-archimedes-prszi5 @ 7c26c245d8`。以下路径和 T 编号按 #140 对接说明，需在该仓库确认构建版本。预先备好二进制、固定输入和 BF16 参考，时间窗用于筛选。超时或未构建记待测，保留原路径。

| 分钟 | 全参预训练 / 蒸馏开关与操作 | 通过依据与回退 |
| --- | --- | --- |
| 0–2 | **T110/T112**，`sm_120` block-scaled FP8 稠密 / MoE 分组 GEMM。先跑 `bash fork/native/bench/fp8-rate/run.sh`。 | 同形状、相同累加精度并预热，比较 cuBLASLt 和原生路径的有效 TFLOP/s、输出误差。若前者仅约一半，停用该慢路径。稠密与分组单独判。 |
| 2–5 | **T97**，`bash fork/native/bench/fp4-streamk/run.sh`，NVFP4 CUTLASS Stream-K。 | 在 170 SM 整波及有尾波形状上比较同输入、误差和中位耗时。尾波收益抵不过归约开销时保留原调度。 |
| 5–11 | **T115/T116/T117**，运行 `test-fork-flash-intgrid`，32k 整数网格 dQ 反向、打包去空块。 | 同时测普通 K 和含离群值的 K，对照 BF16 的 loss 漂移、dQ 误差、掩码边界、非有限值与耗时。超出预先记录的参考波动范围或串序列就回退。缺 K 离群测试不得放行。 |
| 11–15 | **T107/T108** 消除 LM Head 复算，再开 **T100** 自动寻找最大 micro-batch。 | 先固定批量对照 loss、头梯度、峰值及 GEMM 次数，再固定有效全局批量调累积。选留有余量且有效词元/秒更高的配置，OOM 时退一档。 |

**三个待合入接口，均未在本次 Python 提交中实现原生内核。**

1. **原生 NorMuon + SR**。传入矩阵 / AdamW 分组、形状、学习率、动量、行二阶矩、舍入随机流和步号。以 BF16 写回替代 16 B/参主权重 AdamW，引入 NS5 / 4 步 Polar Express、INT8 行块动量与梯度就绪即消费。对照 Python 的确定性更新、SR 均值、行方差和断点恢复。
2. **LatentMoE**。路由前将 $d \to \ell$ 投影到潜空间，输出 top-k、专家偏移、有效行数和逆排列。T112 执行块缩放 FP8 Grouped GEMM，再聚合并投回 d。测试空专家、偏斜负载、跨块尾行、路由梯度和未命中专家零更新。
3. **MS-EDEN 与分层 FP8 + NVFP4**。共用 RHT-16 符号，E2M1 确定性 RTN，微块标尺在相邻可表示 E4M3 间无偏随机舍入。监控饱和、极小值和零块。只对域内标尺声称无偏，#138 Track 1 的 `(1, 0.01, 0, …)` 反例排除了整向量普遍无偏。先保护首尾层，再试中段 FFN，按层输出格式与误差统计。普通 NVFP4+SR q5 比 BF16 q1 高 0.05406 NLL，需以 q1、q3 双基线复验。

## 4. #138 / #139 回传后再决定的选项

| 挂起项 | 缺失证据与决策 |
| --- | --- |
| NVFP4 MS-EDEN、分层混精度、FFN 2:4 | **保持关闭**。Track 1 首轮完整盲测 0/4。新到 `SUMMARY_TRACK1_V2_CN.md` 报告 512 步双种子平均 ΔNLL 依次为 p3 +0.041960、p4 +0.009218、p5 BF16 +0.039077、p6 FP8 +0.044985。相对同种子 q1，无一臂两次都在 +0.015 内。p4 单次改善未复现，不能报等质量提速。仅给实际满足 2:4 布局的乘法计加速。 |
| Hyperball、Polar Express 4 步 | **保留 NS5**。`SUMMARY_TRACK2_V2_CN.md` 中只锁块内矩阵的 Hyperball 相对基线等时 +0.150774 NLL，101 未过线，按规则未跑 102。四步 Polar Express 等时 ΔNLL 为 −0.003798 和 +0.012866，平均 +0.004534，等词元平均 +0.006799。101 对照期间供电条件有变化。 |
| `modded-nanogpt` | Track 3 首轮为 6 层短程，128 步同量 −0.0799、等时 +0.0945 NLL。等 5 层全量盲测与分算子剖析，按热点决定融合核。 |

以正式报告更新挂起项，未签收的中间训练日志不能填成完成结果。#139 的推理指标另列，不能顶替预训练盲测。

## 5. 禁区清单（Do-Not-Implement Blacklist）

GPT 和 Claude 均不要重做下列已失败的配置。结论限于列出的规模、预算与实现，改变前提应另立对照。

| 序号 | 停止项 | 实验证据与失败原因 |
| --- | --- | --- |
| 1 | ARLoop / Loop-Behind 深度循环 | #131 `small_lm_loop_ladder` 等估算 FLOPs 4/4 败，等时 3/4 败。#132 `small_lm_engram_synergy` 联合臂比大表 +0.52593 NLL，交互 −0.09279。 |
| 2 | 11. EPD | #133 训练栈臂 3 对 2，等词元 +0.0897 NLL，比 SR 慢 2.58%，多 2 B/参残差，仍做稠密写回。 |
| 3 | 10. 谱控制 | #133 臂 5 对 4，奇异值方差控制使 NorMuon 用时 +4.3%，等时 +0.0346 NLL。 |
| 4 | RHO-1 选择性丢样本 | #133 臂 6 对单独 MTP，5.092 → 5.728，免去参考模型开销仍退步。 |
| 5 | G_stack 4→8 渐进堆叠 | #132 g4 对 g0，双种子**均值**等时 +0.001003、等 FLOPs +0.000749。101 微胜，102 失败，复制冲击未稳妥解决。 |
| 6 | FormulaNet 两项闭式左轮舵机 | #133 RSI A 组，编译保留率 78.3% < 98%，双种子等时比手写 DoReMi / Exp3 高 0.0762、0.1056 NLL。 |
| 7 | 词频偏置解耦、词表白化、极分解词嵌入 | #134 `orig_c_vocab_spectral` c1–c4 总体改善 0/4。c3 低频好转，整体 NLL 升至 7.134。 |
| 8 | 自然语言复杂度课程 | #135 `orig_matched_outcome_135`，WikiText 三方案 × 两种子 × 两口径 0/12。仅显式可拆解的合成多原语任务支持收益。 |
| 9 | 无衰减 4D Givens TM-SSM 代理 | #135 `orig_tm_ssm_135` m3/m4 无遗忘门，测试约 6.57–6.79，融合提速也未追平注意力。仅覆盖该代理。 |
| 10 | 小宽度 Monarch / 粗块跳过 | #136 d=256，x1/x4 比同隐藏 FLOPs 窄稠密 x5 高 0.1196/0.1657 NLL 且更慢。仅在 d=1024、2048、4096 的预填充上三方案均有可靠正交叉，大模型质量未测。 |
| 11 | NorMuon + Cautious 掩码及谨慎 WD | #138 Track 2 o3 对 o0，等时 +0.0322 NLL，优化器 7.95 → 8.95 ms，采样 540 → 651 MB，持久状态相同。 |
| 12 | 未融合 PyTorch Canon / mHC / Block AttnRes | #138 Track 3 a2–a4 短程吞吐仅基线 33%–57%，采样内存 +26%–86%。缺少专用融合核时停止，未完成长程质量排名。 |

## 6. Python 接入与复验

以下是显式选择的单卡配方。将 `5090_launch_pack` 放入 Python 导入路径。模型应先移动到目标设备，输入为已对齐的词元与下一词元标签。示例用自带 `MiniSwiGLULM`，只启用需要的组件。

```python
from contextlib import nullcontext
from itertools import islice
from torch.utils.checkpoint import checkpoint
from normuon_sr import NorMuonSR, attach_inplace_grad_step, estimate_persistent_bytes_per_param
from speed_modules import ChunkedLinearCrossEntropy
from wsd_ema_doremi import AsyncCPUEMA, WSDSchedule

def train(model, batches, steps, low_vram_8g=False, use_ema=False):
    model.bfloat16().train()
    mode = "int8_block" if low_vram_8g else "bf16"
    opt = NorMuonSR(model, momentum_dtype=mode, polar_method="ns5")
    print(estimate_persistent_bytes_per_param(model, momentum_dtype=mode, inplace=low_vram_8g))
    base = [g["lr"] for g in opt.param_groups]
    schedule = WSDSchedule(steps, warmup_steps=steps // 16, min_lr_ratio=0.01)
    ce = ChunkedLinearCrossEntropy(chunk_size=512)
    hooks = attach_inplace_grad_step(opt) if low_vram_8g else nullcontext()
    with hooks, (AsyncCPUEMA(model) if use_ema else nullcontext()) as ema:
        for t, (x, y) in enumerate(islice(batches, steps), start=1):
            for group, lr in zip(opt.param_groups, base):
                group["lr"] = lr * schedule(t)
            opt.zero_grad(set_to_none=True)
            h = model.emb(x)
            for block in model.blocks:
                h = checkpoint(block, h, use_reentrant=False) if low_vram_8g else block(h)
            ce(model.norm_f(h), model.lm_head.weight, y).backward()
            if not low_vram_8g:
                opt.step()
            if ema is not None:
                ema.update(model)
        return ema.state_dict() if ema is not None else None
```

- **更新边界** · 原地模式下每次 backward 就是一次完整更新。禁用跨微批累积、全局裁剪、GradScaler、分布式归约、重入检查点及保留计算图。出现异常应从上一个完整检查点恢复。需要这些功能时用常规 `step()`。绑定嵌入可自动识别，传裸参数迭代器时用 `adamw_params` 显式指定嵌入。AdamW 对大词表分行更新，限制 FP32 临时张量大小。
- **数据与日程** · `WSDSchedule` 支持 `linear`、`cosine`、`1-sqrt`。#133 的 WSD 历史臂为 75/25，本包 80/20 的收敛收益待测。仅在失衡多域训练时创建 `DoReMiExp3Mixer(n, eta=0.035, floor_weight=0.05)`，按 `weights` 抽一个域，再执行 `update(domain, loss)`。各域概率下限之和须小于 1。
- **EMA** · 单份 CPU 暂存加一份 CPU 影子。CUDA 在同一权重更新流上复制到页锁定内存并记录事件，主机线程等待后做平均。下次更新前等待上一份完成，避免覆盖快照。CPU 测试只检查存储位置、快照次序和数学结果，CUDA 传输与吞吐待验。
- **CPU 验收** · Python 3.12、PyTorch 2.15.0、math-verify 0.9.0、pytest 9.2.0。四线程，先导入 `torch._dynamo` 再加载旧测试的 pandas 替身，各套件分别启动。启动包 31、`thor_fast_eval` 15、`thor_fixes` 38、`thor_perf` 54，共 **138/138**。新增 [test_verified_accel_pack.py](tests/test_verified_accel_pack.py) **19/19**，合计 **157 项通过，0 失败**，另有本机未安装 vLLM 的唤醒签名检查跳过。
- **编译边界** · `aot_eager` 全图覆盖 SR、行块编解码、两种极因子，以及预热后关闭 SR 的两种动量 `step()`。BF16 权重逐位一致，FP32 状态按绝对误差 1e−8、相对误差 1e−6 检查。反传钩子与常规更新在关闭 SR 时逐位一致，打开后因抽样顺序不同按 BF16 容差比较。尚未验证 Python 钩子、线程和调度器合并编译或 CUDA 内核性能。
