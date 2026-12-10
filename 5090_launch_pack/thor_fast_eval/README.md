# THOR Fast Eval — 零依赖高并发评测引擎

`experiments/thor_fast_eval/` 是专为 `THOR_EDIT_EXP-main` 打造的 **纯 Python 标准库（零第三方依赖）** 高并发评测套件，直接替代低速串行 `model.generate()`，在 RTX 5090 与 Apple Silicon 上稳定打满 **2,000–5,300+ tok/s** 批处理推理吞吐。

## 核心特性

- **多后端预设**：内置 `surogate`、`sglang`（含 `/flush_cache` 与 `/update_weights_from_disk` RLVR 热更新助手）、`vllm`、`mlx`、`openai`。
- **双端点模式**：原生支持 **`/v1/completions`（TLC 折叠 base 权重评测必备）** 与 `/v1/chat/completions`（chat/instruct 模型），支持 `--mode auto|completions|chat` 与 `/v1/models` 模型名自动发现。
- **持久 HTTP/1.1 Keep-Alive 连接池 + 自动退避重试**：每工作线程复用长连接，自动对 `429/500/502/503/504` 以及断连（`RemoteDisconnected` / `ConnectionResetError`）执行指数退避 + 抖动重试。
- **断点续评与流式落盘**：每完成一条 `(item_id, sample_idx)` 原子写入 JSONL；中断后加 `--resume` 自动跳过已完成样本且零重复。
- **可审计验证器与精确统计**：内置 `boxed_math`、`exact_numeric`、`multiple_choice`、`exact_str` 及 `auto` 推断；纯标准库计算无偏 `Pass@K`、Wilson 95% 置信区间、分域明细与精确双侧配对 McNemar 检验。

---

## 快速开始（2 步上手）

### 1) RTX 5090 + `surogate serve`（推荐用于 TLC 折叠后的 Base 权重）

**第 1 步：启动 `surogate serve`（加载原版或 TLC 折叠 checkpoint 目录）**

```bash
surogate serve <MODEL_OR_TLC_BASE_DIR> \
  --served-model-name surogate \
  --port 8080 \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --kv-capacity auto
```

**第 2 步：一键并发评测（默认直连 `http://127.0.0.1:8080/v1`，走 `/v1/completions`）**

```bash
python3 -m experiments.thor_fast_eval eval \
  --backend surogate \
  --mode completions \
  --dataset path/to/thor_eval.jsonl \
  --output runs/eval_tlc_folded.jsonl \
  --concurrency 64 \
  --k 1 \
  --verifier auto \
  --resume
```

---

### 2) RTX 5090 + `SGLang`（高并发 RadixAttention / RLVR 热更新）

**第 1 步：启动 SGLang 服务**

```bash
python3 -m sglang.launch_server \
  --model-path <MODEL_OR_TLC_BASE_DIR> \
  --host 127.0.0.1 \
  --port 30000 \
  --mem-fraction-static 0.88
```

**第 2 步：运行评测或 10 秒吞吐压测（默认端口 `30000`，自动识别模型名）**

```bash
# 评测（base 模型用 --mode completions，instruct 模型用 --mode chat）
python3 -m experiments.thor_fast_eval eval \
  --backend sglang \
  --model auto \
  --mode completions \
  --dataset path/to/thor_eval.jsonl \
  --output runs/eval_sglang.jsonl \
  --concurrency 64 \
  --resume

# 10 秒实时吞吐扫描（输出 req/s、output tok/s、p50/p95/p99）
python3 -m experiments.thor_fast_eval bench \
  --backend sglang \
  --concurrencies 1,8,32,64
```

> **RLVR 热更新辅助函数**：在训练循环中可直接调用 `sglang_update_weights_from_disk(ckpt_dir)` 与 `sglang_flush_cache()`（位于 `experiments.thor_fast_eval.backends`）。

---

### 3) Apple Silicon Mac + `mlx_lm.server`

**第 1 步：启动 MLX 本地服务**

```bash
mlx_lm.server --model <MLX_MODEL_DIR_OR_HF_ID> --host 127.0.0.1 --port 8080
```

**第 2 步：运行并发评测**

```bash
python3 -m experiments.thor_fast_eval eval \
  --backend mlx \
  --model auto \
  --mode chat \
  --dataset path/to/thor_eval.jsonl \
  --output runs/eval_mlx.jsonl \
  --concurrency 16 \
  --resume
```

---

## 配对显著性对比（Baseline vs TLC 折叠权重）

对同一数据集生成的两份 JSONL 结果文件做精确双侧配对 McNemar 检验：

```bash
python3 -m experiments.thor_fast_eval compare \
  runs/eval_baseline.jsonl \
  runs/eval_tlc_folded.jsonl
```

输出包含 `n_paired`、`delta_pp`、不一致计数 `n10` / `n01`、各自 Wilson 95% 置信区间、精确双侧 `p_value` 及分域对比表。

## 数据集字段兼容

支持 JSONL 或 JSON 数组格式，开箱兼容 THOR 现有 schema 与常见基准格式：

- 题目 ID：`item_id` / `id` / `task_id` / `qid` / `idx`
- 输入内容：`prompt` / `question` / `input` / `problem` / `messages`
- 标准答案：`gold` / `final_answer` / `answer` / `target` / `label`
- 分域与选项：`domain` / `category` / `subject`、`choices`、`answer_style` / `answer_type`

## 运行内置压力与单元测试

```bash
python3 -m unittest -v experiments/thor_fast_eval/test_thor_fast_eval.py
```
