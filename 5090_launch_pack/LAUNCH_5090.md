# RTX 5090 (`sm_120`, 32GB GDDR7) Zero-Blocker Launch Runbook

- **Branch**: `CatMeow-233/rtx5090-launch-ready` (isolated local branch, NOT pushed to any remote)
- **Parent Merged Base Commit**: `b06d44913eaa9fad7f022513d6b5d615a1016620` (`b06d449`, locked from `CatMeow-233/thor-5090-mustfix`, branched from `6d4db45`)
- **Hard Invariant**: `git diff --name-only b06d449..HEAD` touches **ONLY** files under `5090_launch_pack/` (zero modifications to the 6 merged files or `tests/thor_fixes/`).
- **Audit Seal**: `5090_launch_pack/audit_report.json`
- **Quarantined Claims**: `5090_launch_pack/QUARANTINED_CLAIMS.md` (**Read before designing new 5090 experiments!**)

---

## 1. Summary of Merged Base (`b06d449`) + Hardened Launch Pack Fixes

### 1.1 Locked Merged Base (`b06d449` — 6 Repo Files + `tests/thor_fixes/` 37/37 PASS)

| Red-Team ID(s) | Scope | Merged Fix at `b06d449` | Verification |
|---|---|---|---|
| **`F003` + `F001` + `R2-main-verl-3-1` + `F012`** | `verl/workers/actor/dp_actor.py`, `verl/trainer/main_ppo.py`, `verl/trainer/ppo/ray_trainer.py` | Removed all active `breakpoint()` calls across `verl/`; wrapped `my_metric.metric_utils` import so only missing-module `ModuleNotFoundError` falls back to `{}` with one-time `warnings.warn` (real internal errors still propagate). | AST scan across all 212 `verl/` `.py` files = `0` active breakpoints; `tests/thor_fixes` verifies all 6 fallback scenarios. |
| **`F005`** | `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py` | Multi-turn tool-call loss mask tracks cumulative `base_offset` and masks the exact environment-injected observation span (`assistant=1.0`, `sandbox=0.0`). | Verified across single/multi-turn trajectories with both char tokenizer and Qwen2.5 BPE. |
| **`F020` + Single-Failure Crash (`b06d449`)** | `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py` | Return dtype remains `torch.long` (any failure -> `0`); ONLY the `pass_rate_optimization=True` branch maps no-execution samples to `0` while the main sampling path stays `1` (upstream bit-for-bit parity); `torch.nonzero(...).view(-1).tolist()` fixes `TypeError` when exactly 1 sample fails. | Verified in `tests/thor_fixes` and `test_5090_pack.py` (`pass_rate_optimization=True` and `False`). |
| **`R2-main-verl-4-1` + `R2-main-tools-1` + `R3-dense-main-tools-1` + `R3-vf-verl-1`** | `verl/utils/reward_score/math_verifier.py`, `inference/math_verifier.py` | Hard `from math_verify import parse, verify, LatexExtractionConfig` import (no silent SymPy fallback); `$...$` wrapping with `[LatexExtractionConfig()]`; 2+ letter pure-alpha string guard (`east` != `seat`); both parsed lists must have `>= 2` items before `verify(...)`; non-empty string fallback. | 37/37 `tests/thor_fixes` + 50 adversarial pairs × 2 verifiers = **100/100 PASS** on `math-verify 0.9.0`. |
| **`F019` (P1)** | `verl/utils/reward_score/math_verifier.py` | `check_repetition` itself is unchanged (catches both looping text and model-written digit loops); `compute_score` strips ```` ```output.*?``` ```` sandbox blocks before calling `check_repetition`. | Verified legitimate repeating decimals inside ```` ```output``` ```` score `1.0` while model-written digit loops and degenerate text outside sandbox score `0.0`. |

### 1.2 Hardened Launch Pack (`5090_launch_pack/` — All 7 Audited P1 & P2 Issues Fixed)

| Priority | Location | Audited Issue Fixed | Regression Test |
|---|---|---|---|
| **P1** | `5090_launch_pack/thor_fast_eval/verifiers.py` | Structured answer markers (`Answer:`, `Final Answer:`, `Final answer is ...`) now take precedence over informal trailing prose (`the answer is ...`), and prose non-answer spans never overwrite `Answer: 42`. | `test_p1_trailing_the_answer_is_does_not_overwrite_explicit_answer` |
| **P1** | `5090_launch_pack/thor_fast_eval/backends.py` | `mlx` `--model auto` now refuses EVEN a 1-item `/v1/models` list (since `mlx_lm.server` lists HF cache entries that may be unrelated) and requires an explicit `--model` (or `--model default_model`). | `test_p1_mlx_auto_refuses_single_item_and_multi_item_lists` |
| **P2** | `5090_launch_pack/thor_fast_eval/verifiers.py` | MCQ extractor now accepts and uppercases lowercase option letters (`The answer is b.`, `The answer is a.`, `(a)`, `Final answer: d`, `Option d.`) while still rejecting the bare English article `"a"` in prose (`"The answer is a bit subtle..."`). | `test_p2_mcq_lowercase_option_letters_and_article_guard` |
| **P2** | `5090_launch_pack/thor_fast_eval/engine.py` | `--resume` now validates that all existing JSONL records match the target `model` before mutating or appending, raising `ValueError` on mismatch instead of silently mixing two models. | `test_p2_resume_rejects_model_mismatch` |
| **P2** | `5090_launch_pack/bench_5090_roofline.py` | Primary MoE benchmark now uses `dispatch_mode="realistic_routed"` with exact per-expert top-k dispatch and Zipf router skew (`router_skew_alpha=1.0`), reporting both honest `realistic_routed` throughput/imbalance and `balanced_ref` side-by-side. | `test_p2_moe_realistic_routed_dispatch_exact_and_skewed` |
| **P2** | `5090_launch_pack/bench_5090_roofline.py` | Stage 4 varlen packing (and Stage 5 compile) now pass `cu_seqlens` into `SparseMoEBlock` for true per-document causal block-diagonal SDPA (`varlen_causal_sdpa`), eliminating cross-document attention leakage (`0.0`). | `test_p2_varlen_cu_seqlens_zero_cross_document_leakage` |
| **P2** | `5090_launch_pack/run_5090_llm_speed_converged.py` | Added explicit per-arm throwaway warmup iterations (`--warmup-steps`) before timing AND alternating arm execution order across seeds so cold CUDA init is never charged solely to baseline. | `test_p2_converged_benchmark_warmup_and_alternating_arm_order` |

---

## 2. 5090 上机必查前提（本机未验证项）

在正式启动任何 5090 训练或大规模评测前，必须在真实 5090 训练環境下确认以下两项本机尚未执行验证的前提：

1. **`math-verify` 版本差异（本机 `0.9.0` vs `requirements.txt` 锁定 `0.7.0`）**：
   - 本机全部验证均运行在 `math-verify 0.9.0`（`latex2sympy2_extended 1.11.0`）；仓库 `requirements.txt` 锁定 `math-verify==0.7.0`（`latex2sympy2_extended==1.10.1`），仅做过源码级兼容检查（确认 `0.7.0` 顶层导出 `LatexExtractionConfig`、`parse`、`verify` 签名及返回格式一致），**未在本机实际执行 `0.7.0`**。
   - **必做动作**：5090 上机第一步必须在真实训练环境中执行 `python3 -B -m unittest discover -s tests/thor_fixes -v`，确认 37/37 全绿（若缺 `math_verify` 或版本不兼容，该测试会明确失败，不会静默跳过）。
2. **`math_verify` 的 `SIGALRM` 超时在 Ray 多线程 / Worker 进程中的行为**：
   - `math_verify` 的解析超时依赖 `SIGALRM`，仅在进程主线程生效；若在非主线程调用，`0.7.0` 的 `parse()` 会吞掉异常并每次返回 `[]`，导致判定器静默退化为纯字符串比对。
   - **必做动作**：目前尚未在 5090 的真实 Ray worker 进程中端到端实测；在 `run_code_grpo.sh` smoke run 启动后，务必抽查包含根号或分数（如 `\frac{1}{2}` 对 `0.5`、`2\sqrt{3}` 对 `\sqrt{12}`）的正确答案是否正常获得 `1.0` 奖励。

### 已知边界（按 Owner 决策延后至发射后轮次）

以下来自 `MERGE_RECOMMENDATION.md` 第五节的既有/相邻边界在本轮有意不改动 6 个核心文件，延后至发射后专项处理：
- `verl/utils/reward_score/eval.py`：`normalize_final_answer` 去掉逗号导致 `1,2,3` 与 `123` 判相等，以及 n 次根 `\sqrt[3]{8}` 对 `2` 判不等（原版即存在，不在本轮 6 档范围内）。
- `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py:607`：极短长度上限（约 10–12 token）下若全分片无执行失败且所有含代码样本的沙盒输出均被截断，`code_index` 为空会触发 `random.sample` `ValueError`。
- `verl/utils/reward_score/math_verifier.py:145`：模型自行输出闭合的 ```` ```output ... ``` ```` 块时可绕过 `compute_score` 的重复检测（沙盒输出本身含 ```` ``` ```` 时循环小数字串也可能被误判）。

---

## 3. Tomorrow-Morning Step-by-Step 5090 Launch Commands

### Step 1: Sync Branch & Run Mandatory Pre-Flight Verification (< 15 seconds)

```bash
git checkout CatMeow-233/rtx5090-launch-ready
nvidia-smi  # confirm RTX 5090 (sm_120, 32GB GDDR7)

# 1a. MANDATORY FIRST CHECK (fails loudly if math_verify is missing or incompatible with 0.7.0/0.9.0!)
python3 -B -m unittest discover -s tests/thor_fixes -v

# 1b. Launch pack & thor_fast_eval full regression suite (verifies all 7 P1/P2 hardening fixes + FP64 parity)
OMP_NUM_THREADS=1 python3 -B -m unittest \
  5090_launch_pack/test_5090_pack.py \
  5090_launch_pack/thor_fast_eval/test_thor_fast_eval.py -v
```

### Step 2: One-Click `sm_120` Roofline & 2B/5B Sparse MoE Probe (< 5 minutes)

Benchmarks **2.02B/1.15B-act (`V=32,768`)** and **5.0B/1.0B-act (`V=65,536`)** Sparse MoE blocks with honest `realistic_routed` Zipf-skewed top-k dispatch (`balanced_ref` reported side-by-side) and true per-document `cu_seqlens` varlen packing across all 6 stages:

```bash
python3 5090_launch_pack/bench_5090_roofline.py \
  --out outputs/roofline_5090_results.json
```

> If Stage 6 reports FP8 skipped on an older PyTorch build, install PyTorch CUDA 12.8+:
> `pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128`
> (or `pip install transformer-engine[pytorch]`).

### Step 3: 3-Seed `>= 1,500`-Step Converged Lossless Speed Re-Qualification

Re-qualifies the verified lossless stack (`fold_rmsnorm_pair` + `ChunkedLinearCrossEntropy` + `torch.compile(mode="reduce-overhead")`) on `sm_120` BF16/TF32 with explicit per-arm warmup (`--warmup-steps 3`) and alternating arm execution order across seeds:

```bash
python3 5090_launch_pack/run_5090_llm_speed_converged.py \
  --seeds 0 1 2 \
  --steps 1500 \
  --warmup-steps 3 \
  --batch-size 32 \
  --seq-len 256 \
  --vocab-size 32768 \
  --chunk-size 1024 \
  --out outputs/speed_5090_converged_results.json
```

### Step 4: Launch `verl` TIR-GRPO Training

```bash
export PYTHONBREAKPOINT=0  # belt-and-suspenders (all active breakpoints are removed)
bash run_code_grpo.sh
```

### Step 5: Fast High-Concurrency Evaluation (`5090_launch_pack/thor_fast_eval/`)

Always pass `--model <exact_model_id>` explicitly (required on `mlx` even for 1-item lists, and refused on any multi-model server under `--model auto`), and write outputs **outside `runs/`** (e.g., `outputs/eval_5090.jsonl` or `/tmp/eval_5090.jsonl`):

```bash
PYTHONPATH=5090_launch_pack python3 -m thor_fast_eval eval \
  --backend vllm \
  --base-url http://127.0.0.1:8000/v1 \
  --model <EXACT_SERVED_MODEL_ID> \
  --dataset <PATH_TO_EVAL.jsonl> \
  --output outputs/eval_5090.jsonl \
  --concurrency 64
```

> When using `--resume`, the engine verifies that existing JSONL records match `--model` and raises a `ValueError` on mismatch rather than mixing runs from two models.

---

## 4. Verified Pre-Boarding Audit Results (Mac Pre-Flight, 2026-12-10)

### 4.1 Regression Test Runs
- **`math-verify 0.9.0` venv (`Python 3.12.13`, `torch 2.15.0`)**:
  - `tests/thor_fixes`: **37/37 PASS** (`python3 -B -m unittest discover -s tests/thor_fixes -v`)
  - `5090_launch_pack/test_5090_pack.py` + `5090_launch_pack/thor_fast_eval/test_thor_fast_eval.py`: **37/37 PASS** (22 in `test_5090_pack.py` + 15 in `test_thor_fast_eval.py`)
- **System `python3` (`Python 3.13.2`, `torch 2.13.0`, no `math_verify`)**:
  - `tests/thor_fixes`: fails loudly on `test_math_verify_importable` (1 intentional FAIL, 11 skipped, 25 ok — confirming hard import guard works as designed).
  - `5090_launch_pack/thor_fast_eval/test_thor_fast_eval.py`: **15/15 PASS** (pure stdlib).
- **`bench_5090_roofline.py --dry-run`**: `exit_code=0` (`realistic_routed` + `balanced_ref` + `cu_seqlens` Stage 4 verified).
- **`run_5090_llm_speed_converged.py --dry-run`**: `exit_code=0` (explicit per-arm warmup + alternating arm order verified).

### 4.2 Lossless Speed FP64 Parity Verification (All `< 1e-12`)
- `fold_rmsnorm_pair`: `max_abs_err = 1.78e-15`, `rel_l2_err = 2.00e-16`
- `SparseMoEBlock.fold_rmsnorms_lossless`: `max_abs_err = 8.88e-16`
- `ChunkedLinearCrossEntropy`: `loss_abs_err = 1.78e-15`, `grad_hidden_max_abs_err = 0.0`, `grad_weight_max_abs_err = 2.43e-17`
- Stage 4 `varlen_causal_sdpa` cross-document leakage: **`0.0`** (exact bit-for-bit isolation)

### 4.3 File SHA-256 Manifest

#### Merged Base Files at `b06d449` (LOCKED — ZERO Edits)

| SHA-256 (full 64-char) | File |
|---|---|
| `4159d54dc6fe93f095390d5efec3838eb937a583f9d1150212e49cb5f18c4a7c` | `verl/workers/actor/dp_actor.py` |
| `25bf26efe199d365567d99f405c09ad06c6b1bacb04af31d5b34fd05d98d1755` | `verl/trainer/main_ppo.py` |
| `913f82640c30eaae12a2c9e17a7bbe4e9c7723be8bfa6bce8551409c017da310` | `verl/trainer/ppo/ray_trainer.py` |
| `9d0ccfd45cc81b26727fc9aca8922a0bfbe4f76fb9f89c097343afe8eba19b32` | `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py` |
| `96dd6ef770ecf732c4cf7481fc45ab595ea17cf5f9c808be0b6f6fc54c989640` | `verl/utils/reward_score/math_verifier.py` |
| `2211c4d50067c1e2de0f5137120b3f80496f2cf792b6f8e379ffe5af6dcccaa7` | `inference/math_verifier.py` |

#### Launch Pack Files (`5090_launch_pack/`)

| SHA-256 (prefix 16) | File |
|---|---|
| `3b1082402c53cec2` | `5090_launch_pack/speed_modules.py` |
| `ac471ee35f9deff1` | `5090_launch_pack/run_5090_llm_speed_converged.py` |
| `5dfc3fb0de8dd6a2` | `5090_launch_pack/bench_5090_roofline.py` |
| `1af7dfe280b62d73` | `5090_launch_pack/test_5090_pack.py` |
| `e12a3d9fe9eef998` | `5090_launch_pack/QUARANTINED_CLAIMS.md` |
| `77a5c84323548834` | `5090_launch_pack/thor_fast_eval/backends.py` |
| `913467d849d1a5c2` | `5090_launch_pack/thor_fast_eval/engine.py` |
| `85812a5ccd38ce21` | `5090_launch_pack/thor_fast_eval/verifiers.py` |
| `3e94b19ca33f8abe` | `5090_launch_pack/thor_fast_eval/cli.py` |
| `23b9b55bb140d5de` | `5090_launch_pack/thor_fast_eval/test_thor_fast_eval.py` |

*(Full 64-char SHA-256 digests are sealed in `5090_launch_pack/audit_report.json`.)*

### 4.4 Change After the Mac Pre-Flight: `ChunkedLinearCrossEntropy` Backward Memory

Sections 4.1 and 4.2 are the Mac results of 2026-12-10 and predate this change.

- **Defect**: when gradients are needed, autograd kept the `[chunk, V]` log-softmax of every chunk until `backward()`, so the training arm of `run_5090_llm_speed_converged.py` held the full `[N, V]` anyway. The logit memory reduction only existed under `torch.no_grad()` (which is what `bench_5090_roofline.py` Stage 3 measures).
- **Fix**: each chunk runs under `torch.utils.checkpoint` when gradients are needed. Cost: one extra forward pass of the LM head during backward. `checkpoint_chunks=False` restores the old trade-off.
- **Measured on a Linux CPU host** (`torch 2.16.0+cpu`, fp32, `N=4096, d=64, V=32768, chunk=512`), bytes kept by autograd for backward: plain `F.cross_entropy` 521.0 MiB, before the fix 521.0 MiB, after the fix 9.0 MiB. Loss and gradient parity in FP64 stay `< 1e-12`.
- **Regression test**: `test_chunked_linear_ce_backward_memory_and_grad_parity`.
- **Not measured on the RTX 5090**: speed and peak VRAM of the training arm must be taken from a new run; earlier timings of this arm do not include the recomputation.
