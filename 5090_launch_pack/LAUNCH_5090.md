# RTX 5090 (`sm_120`, 32GB GDDR7) Zero-Blocker Launch Runbook

- **Branch**: `CatMeow-233/rtx5090-launch-ready` (isolated local branch, NOT pushed to any remote)
- **Parent Merged Base Commit**: `b06d44913eaa9fad7f022513d6b5d615a1016620` (`b06d449`, locked from `CatMeow-233/thor-5090-mustfix`, branched from `6d4db45`)
- **Hard Invariant**: `git diff --name-only b06d449..HEAD` touches **ONLY** files under `5090_launch_pack/` (zero modifications to the 6 merged files or `tests/thor_fixes/`).
  - **No longer true after section 4.5**: the actor/rollout switches change `verl/workers/actor/dp_actor.py`, `verl/trainer/ppo/ray_trainer.py` and `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py` (three of the six sealed files) plus unsealed verl files. Every new behaviour is off by default; `tests/thor_fixes/` is unchanged.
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

### 4.5 Change After the Mac Pre-Flight: Actor and Rollout Switches (V1-V4)

Sections 4.1-4.4 predate this change. Nothing below was run on a GPU. Every memory or speed figure is either measured on a Linux CPU host (`torch 2.16.0+cpu`, command given) or a calculation (formula given). None is an RTX 5090 result.

What this does not change: a 7B full fine-tune still does not fit on one 32 GB card. The actor update alone needs about 16 B/param (FP32 params, FP32 grads, two FP32 Adam moments): 7.62e9 x 16 B = 122 GB (calculation). The switches below remove the `[tokens, vocab]` logits from the actor and lower some peaks. They do not touch the optimizer state, the FP32 master weights or the activations of the transformer.

The hash table in 4.3 keeps the sealed `b06d449` digests; the current digests of the changed files are in `audit_report.json` (`file_sha256`, `post_seal_changes`).

#### 4.5.1 Switches, defaults and result class

All keys live in `verl/trainer/config/ppo_trainer.yaml` (no `+` prefix needed on the command line). Defaults reproduce the previous behaviour.

| Key (default) | What it does | Result class |
|---|---|---|
| `actor_rollout_ref.actor.fused_logprob.enable` (`False`), `.chunk_size` (`1024`), `.dw_accum_dtype` (`auto`) | `verl/utils/chunked_logprob.py`: the LM head is patched for one forward. It computes log-prob (and entropy if asked) only at the shifted response positions, in chunks, FP32 log-sum-exp, logits recomputed in backward, one preallocated `[V, d]` dW buffer (`addmm_`). Used by `update_policy` and `compute_log_prob` (and the ref policy only if `ref.fused_logprob` is set). Plain `nn.Linear` heads (tied or untied, trainable or frozen) use the custom autograd function. Any other head module (for example a LoRA-wrapped head) runs chunk by chunk under `torch.utils.checkpoint`. Works with remove-padding, Ulysses, FSDP and the padded layout; micro-batch split and per-token weights are unchanged. `dw_accum_dtype: auto` (default): the dW buffer is FP32 for a BF16/FP16 head; each chunk's `dz` is rounded to BF16 (as the stock backward sees it) and accumulated in FP32 (FP32 GEMM), and the sum is rounded to BF16 once. `weight`: a BF16 buffer, half the memory, but rounded once per chunk, so its error grows with `tokens / chunk_size` (see 4.5.2). Only model types whose forward returns the head output unchanged are accepted (`PASSTHROUGH_MODEL_TYPES`: llama, mistral, qwen2, qwen2_vl, qwen2_5_vl, qwen3); any other type raises, because a logit scale or softcap after the head would be applied to the (log-prob, entropy) pair. With `entropy_coeff = 0` (THOR) turn on `entropy_no_grad_if_coeff_zero=True` as well: with `fused_logprob` alone the backward still runs the entropy-gradient branch on all-zero gradients (same result, an extra exp and row dot per chunk and about `chunk x V x 4 B` more live, by calculation). | Within tolerance |
| `actor_rollout_ref.actor.entropy_no_grad_if_coeff_zero` (`False`) | With `entropy_coeff == 0`, the entropy is computed without gradient (the `actor/entropy_loss` metric stays) and the loss is `pg_loss` instead of `pg_loss - entropy * 0`. | Identical for finite entropy (bitwise, tested). A non-finite entropy no longer turns the loss into NaN. |
| (always on) | `compute_log_prob` no longer computes the entropy it discarded; `logits.div_(T)` is skipped when `T == 1.0` (`x / 1.0 == x` in IEEE arithmetic). | Identical (bitwise, tested) |
| `trainer.reuse_first_reward` (`False`) | `verl/trainer/ppo/reward_reuse.py`: the second `reward_fn` pass on the kept rows is skipped; the `token_level_scores` of the first pass, carried with each row through the filters, concat and `_balance_batch`, are used. | Identical when the verifier is deterministic. Differs only where a wall-clock verifier timeout fires in one pass and not the other; then the reused score is the one the group filter used. |
| `actor_rollout_ref.rollout.enforce_eager` (`True`, unchanged) | The `enforce_eager`/`free_cache_engine` assert now applies only to the vLLM versions where `free_cache_engine` is read (0.3.1-0.6.3). With sleep-mode vLLM (0.8.5) `enforce_eager=False` is accepted. | Default identical. `enforce_eager=False`: within tolerance (CUDA-graph kernels; sampled sequences differ, same distribution). |
| `actor_rollout_ref.rollout.sandbox_max_workers` (`8`), `sandbox_request_timeout` (`20`), `sandbox_run_timeout` (`30`) | Previously hard-coded in `code_interpreter_batch_call` / `send_request`. Result order is unchanged. | Default identical. More workers: identical only if the sandbox stays deterministic and inside its timeouts. Other timeouts: different training results (reward labels and the code filter change). |
| `actor_rollout_ref.rollout.offload_actor_before_kv_cache` (`False`) | `verl/workers/sharding_manager/colocate_order.py`: `wake_up(tags=['weights'])` -> `update_params` -> drop the state_dict -> offload the actor -> `wake_up(tags=['kv_cache'])`. Needs `param_offload=True` to free anything, and an `LLM.wake_up` that takes `tags` (vLLM 0.8.5 does: `vllm/entrypoints/llm.py`, `LLM.wake_up(self, tags=None)`, passed down through `LLMEngine`, the executor and `Worker.wake_up` to `CuMemAllocator.wake_up(tags)`; read from the v0.8.5 source, not run). Without tag support the stock order is used. Sleep stays at level 1, so the level-1 CPU backup of the vLLM weights is still restored and overwritten. | Identical (same weights, same KV pool) |
| `run_code_grpo.sh`: `rollout_max_num_batched_tokens` (`= ppo_max_token_len_per_gpu`) | The vLLM prefill budget is its own variable, so lowering the actor token cap no longer changes it. | Identical by default |

#### 4.5.2 Measured on the CPU host

- `OMP_NUM_THREADS=1 python3 -B -m unittest discover -s tests/thor_perf -v`: 52 tests, 51 pass, 1 skipped (the installed-vLLM `wake_up(tags)` check is skipped here; it runs where vLLM is installed, in a separate interpreter). Run this directory in its own process: it puts stand-ins for `tensordict`, `transformers` and `flash_attn` in `sys.modules`. The first 42 tests were written with the change; against the tree before this change (`THOR_REPO_ROOT=<export of the parent commit>`), 34 of the 42 fail or error (18 of them because the new modules do not exist). The 8 that pass there are parity or identity checks that hold trivially when the switch does not exist (FSDP and Ulysses parity, temperature 1.0, non-zero entropy coefficient, the legacy-vLLM assert, sandbox defaults).
- FP64 parity of the fused path against the stock path through the real `_forward_micro_batch`: log-prob, entropy and every parameter gradient below `1e-12` for remove-padding, padded, tied, untied, head bias, LoRA-style head, `T` in `{1.0, 0.7}`, simulated Ulysses SP 2 and 3, the actor's `torch.compile`d entropy (inductor) and the whole fused forward under `torch.compile(backend="aot_eager")`. FSDP1 on CPU with gloo (`use_orig_params=False`): world size 1 (NO_SHARD) and 2 (FULL_SHARD), head in the root unit or in its own unit, tied head: largest difference over two optimizer steps `4.7e-13` (tied), `1.3e-15` otherwise.
- Bytes kept for backward (`saved_tensors_hooks`, distinct storages, parameters excluded) in `_forward_micro_batch`, tiny LM, `V=32768, d=64`, FP32, 914 tokens: stock 229.4 MiB (2.01 x `[tokens, V]` FP32) with eager or inductor-compiled entropy; stock with the entropy switch 115.2 MiB (1.01 x); fused, `chunk_size=256`, 0.86 MiB (0.008 x). Largest single op output: stock 114.3 MiB, fused 32.0 MiB (= `chunk x V x 4 B`). On this CPU path the in-graph entropy kept one extra `[tokens, V]` copy even when compiled; on CUDA with autocast and the flash-attn cross entropy this was not measured.
- Backward allocations of `[V, d]` size in the fused function: exactly 1 (`aten.zeros`); the control (autograd over per-chunk `F.linear`) allocates one per chunk.
- BF16 on CPU (`n=256, d=64, V=4000`, `test_bf16_against_stock_bf16_logits`), fused (default `auto`) against stock (BF16 logits, FP32 log-softmax): log-prob max |diff| `9.5e-7`; hidden gradient identical; head gradient relative max |diff| `1.3e-5` (`6.6e-3` with the BF16 buffer that was the default before the fix below).
- dW error against an FP64 oracle on the same BF16 inputs, relative Frobenius norm. `test_chunked_logprob.TestDwBufferPrecision` (`n=4096, d=16, V=500`, chunk 64, so 64 chunks): stock `1.87e-3`, `auto` `1.87e-3`, `fp32` `1.87e-3`, `weight` (BF16 buffer) `8.88e-3`. With a one-off script at THOR's cap (`n=49152, d=16, V=1000`, chunk 1024, 48 chunks): stock `1.69e-3` (max-abs/max-ref `1.82e-3`), `auto` `1.69e-3` (`1.82e-3`), `weight` `6.94e-3` (`1.25e-2`). At 2 chunks (`n=2048`) `weight` is close to stock (`2.2e-3` against `1.9e-3`), which is why the earlier 2-chunk figure hid the growth. The BF16 buffer rounds the running sum once per chunk; the stock GEMM rounds once. Speed of the FP32 dW GEMM on the card: not measured.

#### 4.5.3 Calculations (not measured)

Qwen2.5-Math-7B: `V = 152064`, `d = 3584`, 7.62e9 params; Qwen2.5-1.5B: `V = 151936`, `d = 1536`, 28 layers, MLP width 8960, 1.54e9 params (public configs, not read from a file here). GB = 1e9 B; the card has 32 GiB = 34.4 GB nominal.

- Stock head path at `ppo_max_token_len_per_gpu = 49152`: BF16 logits `49152 x 152064 x 2 B = 14.9 GB`, plus a BF16 logits gradient of the same size in backward: 29.9 GB.
- Fused head path: per chunk about `chunk x V x 10 B` live (BF16 logits, FP32 copy, FP32 log-sum-exp temporary): 1.56 GB at `chunk_size=1024`; plus the `[V, d]` dW buffer, FP32 by default: `V x d x 4 B` = 2.18 GB at 7B, 0.93 GB at 1.5B (`weight`: half that), and the BF16 dW it is rounded to at the end (`V x d x 2 B`: 1.09 GB at 7B, 0.47 GB at 1.5B; the stock linear backward also produces a dW of this size); kept for backward `n_resp x d x 2 B + n_resp x 12 B`: 0.35 GB at 7B, 0.15 GB at 1.5B for 49152 response tokens. The kept term grows with the cap; the per-chunk and dW terms do not.
- FLOPs: the fused backward recomputes the head GEMM, `2 V d = 1.09 GFLOP` per kept token, against about `8 P = 61 GFLOP` per token for a gradient-checkpointed step: +1.8%. Prompt positions skip all three head GEMMs (`6 V d = 3.3 GFLOP` per prompt token); THOR prompts are up to 800 of 4000 positions, the actual share was not measured.
- What it buys: V3 removes about `2 x tokens x V x 2 B` (29.9 GB at 49152 tokens) from the head path. That is necessary but not sufficient for a 1.5B full fine-tune at the 49152-token cap on one card. Calculation for 1.5B at 49152 tokens (`fsdp_workers.py` keeps the actor in FP32 with `MixedPrecision(param_dtype=bf16)` and loads params and optimizer to the GPU for `update_actor`): params + grads + Adam `P x 16 B` = 24.6 GB (up to `P x 18 B` = 27.7 GB with the BF16 compute copy of the flat params); checkpointed layer inputs `tokens x d x 2 B x layers` = 49152 x 1536 x 2 x 28 = 4.2 GB; fused head 1.56 GB + 0.93 GB FP32 dW buffer; one recomputed layer's MLP activations about `tokens x 8960 x 2 B x 3` = 2.6 GB. Sum 33.9 GB (37.0 GB at 18 B/param) before the CUDA context, allocator fragmentation and what vLLM keeps resident. That is at or above the 34.4 GB of the card, so the cap would still have to come down (which changes the per-token weights, `dp_actor.py`, `loss * len(data) / ppo_mini_batch_size`) or the optimizer state be offloaded. Whether any cap keeps today's per-token weights is not known until a run on the card shows it.
- V4: during the hand-over the actor's FP32 params (6.2 GB at 1.5B) are no longer resident while the KV pool is mapped.

#### 4.5.4 Checks on the training machine

1. `OMP_NUM_THREADS=1 python3 -B -m unittest discover -s tests/thor_perf -v` in the training environment. Confirms: all pass and `test_installed_vllm_wake_up_takes_tags` runs (not skipped). That test imports vLLM in a separate interpreter (this process has a `transformers` stand-in). Read its message: `NO TAGS` means `LLM.wake_up` takes no `tags`, so `offload_actor_before_kv_cache` falls back to the stock order and buys nothing; `IMPORT FAILED` means vLLM could not be imported at all and says nothing about tags (check the traceback). The same check by hand: `python3 -c "import inspect, vllm; print('tags' in inspect.signature(vllm.LLM.wake_up).parameters)"`.
2. V3/V1 head path, one GPU, a model that fits in BF16 (e.g. Qwen2.5-Math-1.5B):
   `python3 5090_launch_pack/check_fused_logprob.py --model <hf_dir> --tokens 8192 16384 49152 --chunk-size 1024 --out outputs/fused_logprob_check.json`
   (CPU self-test of the script: `--tiny-cpu`.) Arms: `stock`, `stock_ent_nograd`, `fused` (default `auto` dW buffer), `fused_ent_nograd` (the pairing for `entropy_coeff = 0`), `fused_bf16acc` (`dw_accum_dtype: weight`). Read per arm `peak_mib`, `median_s`, and for the non-stock arms `logprob_max_abs_diff`, `logprob_mean_abs_diff`, `head_grad_rel_max_diff` (masked to response positions). Confirms: `fused` peak below `stock` by about the logits plus logits-gradient size (`tokens x V x 4 B`), (expected by the calculation in 4.5.3, not measured) `stock` out of memory at 49152 tokens while `fused` runs, `fused_ent_nograd` peak at or below `fused`, `fused` `head_grad_rel_max_diff` smaller than `fused_bf16acc` at 49152 tokens, `stock_ent_nograd` differences exactly 0, `fused` log-prob mean |diff| at or below 1e-3 and max |diff| within one or two BF16 ulps of the largest logit. Refutes: peaks equal, larger log-prob differences, or a slower `fused` arm by more than a few percent (calculated +1.8% FLOPs).
3. One training step with `actor_rollout_ref.actor.fused_logprob.enable=True` against one without, same seed and data: compare `actor/pg_loss`, `actor/ppo_kl` (should be about 0 in the first mini-batch in both runs, since old and new log-probs use the same path), `actor/grad_norm`, `timing_s/update_actor`, `timing_s/old_log_prob`, and `torch.cuda.max_memory_allocated` (`VERL_PPO_LOGGING_LEVEL=DEBUG` prints the worker's memory lines).
4. V2: one step with `actor_rollout_ref.rollout.enforce_eager=False` against `True`: read `timing_s/gen` and `timing_per_token_ms/gen`; confirm that the second rollout after `sleep(level=1)`/`wake_up` still works (graphs survive). Sandbox: raise `sandbox_max_workers` to the sandbox's worker count and compare `timing_s/gen` and the code-failure share; if failures rise, the sandbox is overloaded and the change alters rewards.
5. V4: run `nvidia-smi --query-gpu=memory.used --format=csv,noheader -lms 100` during the first rollout entry with `offload_actor_before_kv_cache` True and False. Confirms: lower peak with True. What "identical" claims is that vLLM serves the same weights from the same KV pool, so check that directly: after the first `__enter__`, log a checksum of the vLLM weights (FP64 sum over the parameters of the model the vLLM worker holds; in vLLM 0.8.5 with the V0 engine it should be reachable as `inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner.model`, an attribute path read from the source and not run here) and the number of KV blocks (`inference_engine.llm_engine.cache_config.num_gpu_blocks`) in both runs; equal values confirm, different values refute. Do not compare the generated samples alone: the rollout is multi-turn with sandbox calls whose timeouts depend on wall-clock time, so two runs with the same config can already differ. If samples are compared, first run the False arm twice and count only differences beyond the False-vs-False difference (or use `use_remote_code` off and a fixed prompt set).
6. `trainer.reuse_first_reward=True`: compare `timing_s/reward` and the reward metrics with a run without it.

Pre-existing, not changed here: `run_code_grpo.sh` passes `+trainer.samples_save_path`, but `trainer.samples_save_path` already exists in `ppo_trainer.yaml`. Hydra refuses `+` for an existing key, so the script as written is expected to stop there (not run here: Hydra is not installed on this host).

- **Regression tests**: `tests/thor_perf/` (`test_chunked_logprob.py`, `test_dp_actor_fused.py`, `test_fsdp_cpu.py`, `test_v1_entropy_reward.py`, `test_reward_reuse_rows.py`, `test_defaults.py`, `test_v2_rollout_config.py`, `test_v4_colocate_order.py`).
- **Review fixes in the same change** (all re-run on the CPU host): FP32 dW buffer by default for BF16/FP16 heads (`TestDwBufferPrecision`); model-type allow-list for the patched head (`TestPassthroughModelTypes`); the installed-vLLM tag check moved to a separate interpreter; the reward-reuse test now runs the real `DataProto`, `_balance_batch`, `NaiveRewardManager` and math verifier (`test_reward_reuse_rows.py`; the earlier test compared two tensors it built itself and did not call the repository code); yaml defaults, the trainer kwarg and the worker offload hook are tested by value (`test_defaults.py`); `div_` at `T = 1.0` is counted (`test_no_logits_division_at_temperature_one`). Each of these tests fails on a planted mutant of the code it covers (yaml defaults flipped, `or True` in the trainer kwarg, a no-op offload hook, reuse never taken, `div_` always applied, BF16 default buffer, allow-list check removed).
