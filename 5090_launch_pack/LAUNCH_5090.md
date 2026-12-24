# RTX 5090 (`sm_120`, 32GB GDDR7) Zero-Blocker Launch Runbook

- **Commit**: deploy the commit that carries this file (`git rev-parse HEAD`). The branch `CatMeow-233/rtx5090-launch-ready` (043b41b, also on `origin`) predates section 4.5 and lacks `tests/thor_perf/`, `check_fused_logprob.py`, the 4.5 yaml keys and the single-GPU files below; do not check it out for this runbook.
- 第 4.6 节记录 `gpt/fix-prszi5-merged` 与启动包两版的差异及合并后的 CPU 验证结果；本文件所在的提交已经包含那条分支（10f7625）。原始启动包分支为 `CatMeow-233/rtx5090-launch-ready`。
- **Parent Merged Base Commit**: `b06d44913eaa9fad7f022513d6b5d615a1016620` (`b06d449`, locked from `CatMeow-233/thor-5090-mustfix`, branched from `6d4db45`)
- 原始启动包只改动了 `5090_launch_pack/`。这一限制在第 4.5 节引入 VERL 开关后已失效。
  - 第 4.5 节的开关已涉及启动包之外的 VERL 代码。第 4.6 节还更新了两个判定器和回归测试。当前文件摘要见 `audit_report.json` 中的 `file_sha256`。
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

### 2.1 Training environment for `sm_120` (read first)

`requirements.txt` (and `README.md`'s `pip install -r requirements.txt`) does **not** run on the RTX 5090. It pins `torch==2.6.0` with the CUDA 12.4 `nvidia-*-cu12` libraries, `vllm==0.8.5` (which requires exactly `torch==2.6.0`, PyPI metadata), `xformers==0.0.29.post2`, and `flash_attn`/`flashinfer` wheels built for `torch2.6`/`cu124`. CUDA 12.4 cannot target `sm_120`, PyTorch publishes `cu128` builds only from 2.7.0 on (https://download.pytorch.org/whl/cu128/torch/), and the torch 2.6.0 wheel carries no `sm_120` code (a reviewer ran `cuobjdump` on its `libtorch_cuda_linalg.so`: sm_50 to sm_90 only, no PTX). The first CUDA kernel fails with `no kernel image is available`. Upgrading torch alone inside that environment breaks `vllm==0.8.5`'s exact pin and its compiled extensions; do not do it.

Use `5090_launch_pack/requirements_5090.txt` instead. It is `requirements.txt` with only these pins changed (the file header lists them; `test_5090_launch_script.py` checks that nothing else differs, and that `math-verify==0.7.0` / `latex2sympy2_extended==1.10.1` are unchanged):

| Package | Pin | Source and what was checked here (no install, no GPU) |
|---|---|---|
| `torch` / `torchvision` / `torchaudio` | `2.7.0+cu128` / `0.22.0+cu128` / `2.7.0+cu128` | https://download.pytorch.org/whl/cu128/ lists them for cp310. The PyPI `torch 2.7.0` wheel is the CUDA 12.6 build (`nvidia-cuda-runtime-cu12==12.6.77` in https://pypi.org/pypi/torch/2.7.0/json), so the `cu128` index is required. `cuobjdump --list-elf` on `libtorch_cuda_linalg.so` from the `2.7.0+cu128` cp310 wheel: SASS for sm_50, 60, 70, 80, 86, 90, 100 and **120**. `libc10_cuda.so` exports `__cxx11` symbols (CXX11 ABI). |
| `vllm` | `0.9.2` | https://pypi.org/pypi/vllm/0.9.2/json: `torch==2.7.0`, `xformers==0.0.30`, `compressed-tensors==0.10.2`, `xgrammar==0.1.19`. Release notes of v0.9.0 (https://github.com/vllm-project/vllm/releases/tag/v0.9.0): "vLLM has upgraded to PyTorch 2.7", "The default wheel has been upgraded from CUDA 12.4 to CUDA 12.8", initial Blackwell kernels. `cuobjdump` on `vllm/_C.abi3.so` from the PyPI wheel: SASS for sm_120 and sm_120a among others. Its FA2 (`vllm_flash_attn/_vllm_fa2_C.abi3.so`) has sm_80 SASS and sm_80 PTX only, so the driver JIT-compiles it for sm_120. 0.9.2 is the newest release pinning `torch==2.7.0` (0.10.0 pins 2.7.1, PyPI metadata) and it still has the V0 engine this code needs (see below); later releases were not checked. |
| `xformers` | `0.0.30` | pinned by vLLM 0.9.2. `cuobjdump` on its `_C.so`: SASS sm_60 to sm_90a, PTX sm_60 and sm_80 (JIT on sm_120). |
| `flash_attn` | `2.8.3+cu12torch2.7cxx11abiTRUE` cp310 | release wheel https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3 (the actor uses `attn_implementation='flash_attention_2'` and `flash_attn.bert_padding`). `cuobjdump` on `flash_attn_2_cuda`: SASS for sm_80, 90, 100 and **120**, built with CUDA 12.9. |
| `nvidia-*-cu12`, `triton`, `sympy` | the CUDA 12.8 set, `3.3.0`, `1.13.3` | what `torch 2.7.0+cu128` declares in its wheel metadata (`sympy>=1.13.3`). |
| `flashinfer-python`, `verl==0.4.0` | removed | vLLM 0.9.2 does not require flashinfer; the training code is this repository's `verl/` (`PYTHONPATH=<repo root>`; a PyPI `verl` must not shadow it, the launch script checks). `pybase64==1.5.4` added (new vLLM 0.9.2 dependency). |

Install (Python 3.10, fresh environment, an NVIDIA driver that supports CUDA 12.8 or newer; the `CUDA Version` in the `nvidia-smi` header shows it):

```bash
conda create -n thor5090 python=3.10 -y && conda activate thor5090
pip install --no-deps -r 5090_launch_pack/requirements_5090.txt
pip check   # expected: only the conflicts requirements.txt already has (below)
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list(), torch.cuda.get_device_capability())"
# expected: 2.7.0+cu128 12.8 [..., 'sm_120'] (12, 0)
```

`--no-deps` because `requirements.txt` is a frozen environment that no resolver accepts as a whole: `grpcio-status==1.71.0` needs `protobuf>=5.26.1` against the pinned `protobuf==4.25.8`, and `opentelemetry-exporter-otlp-proto-{grpc,http}==1.26.0` need `opentelemetry-sdk~=1.26.0` against `1.34.1` (checked by reading every pinned package's declared dependencies from PyPI; the same three conflicts in both files, none added by the 5090 file; `vllm==0.8.5` additionally conflicts with the opentelemetry pins in the original). Every dependency that the changed packages declare is pinned in the file.

Engine: vLLM 0.9.2 starts the V1 engine by default, but `verl/workers/sharding_manager/fsdp_vllm.py` reads `llm_engine.model_executor.driver_worker.worker.model_runner`, which exists only in V0. Set `VLLM_USE_V1=0` (the single-GPU script does). In 0.9.2 `VLLM_ATTENTION_BACKEND=XFORMERS` alone also falls back to V0 with a warning (`vllm/engine/arg_utils.py`, "No XFormers so far"), which is why the cluster script worked on 0.8.5; with `VLLM_USE_V1=1` it raises instead. The V0 path in 0.9.2 still passes `LLM.wake_up(tags)` down to `CuMemAllocator.wake_up(tags)` (`entrypoints/llm.py`, `engine/llm_engine.py`, `executor/executor_base.py`, `worker/worker.py`, read from the 0.9.2 source), and the `LLM(...)` arguments of `vllm_rollout_spmd.py` all exist in its `EngineArgs`.

**Nobody has installed or run this stack on an RTX 5090.** Not tried on the card: the install itself, the PTX JIT of vLLM's FA2 and of xformers on sm_120, vLLM 0.9.2's V0 engine with `external_launcher` and sleep mode, the FSDP actor on torch 2.7, `flash_attn 2.8.3` with `transformers 4.52.4`, and everything in 4.5.4. The 4.5 analysis was written against vLLM 0.8.5; the parts that depend on it (`wake_up` tags, the V0 attribute paths, the `enforce_eager` reasoning) were re-read in the 0.9.2 source as stated above, not run.

### 2.2 math-verify

在正式训练或大规模评测前，请在真实 5090 训练环境中再次核对以下两项。

1. **核对数学判定依赖**
   - 第 4.6 节已分别验证仓库锁定的 `math-verify 0.7.0` 和早期启动包使用的 `0.9.0`。
   - 5090 训练环境仍需执行 `python3 -B -m unittest discover -s tests/thor_fixes -v`，确认 38 项全部通过且无跳过。
2. **`math_verify` 的 `SIGALRM` 超时在 Ray 多线程 / Worker 进程中的行为**：
   - `math_verify` 的解析超时依赖 `SIGALRM`，仅在进程主线程生效；若在非主线程调用，`0.7.0` 的 `parse()` 会吞掉异常并每次返回 `[]`，导致判定器静默退化为纯字符串比对。
   - **必做动作**：目前尚未在 5090 的真实 Ray worker 进程中端到端实测；在 `run_code_grpo_5090.sh` smoke run（Step 4）启动后，务必抽查包含根号或分数（如 `\frac{1}{2}` 对 `0.5`、`2\sqrt{3}` 对 `\sqrt{12}`）的正确答案是否正常获得 `1.0` 奖励。

### 已知边界（按 Owner 决策延后至发射后轮次）

以下来自 `MERGE_RECOMMENDATION.md` 第五节的既有/相邻边界在本轮有意不改动 6 个核心文件，延后至发射后专项处理：
- `verl/utils/reward_score/eval.py`：`normalize_final_answer` 去掉逗号导致 `1,2,3` 与 `123` 判相等，以及 n 次根 `\sqrt[3]{8}` 对 `2` 判不等（原版即存在，不在本轮 6 档范围内）。
- `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py:607`：极短长度上限（约 10–12 token）下若全分片无执行失败且所有含代码样本的沙盒输出均被截断，`code_index` 为空会触发 `random.sample` `ValueError`。
- `verl/utils/reward_score/math_verifier.py:145`：模型自行输出闭合的 ```` ```output ... ``` ```` 块时可绕过 `compute_score` 的重复检测（沙盒输出本身含 ```` ``` ```` 时循环小数字串也可能被误判）。

---

## 3. Tomorrow-Morning Step-by-Step 5090 Launch Commands

### Step 1: Sync Branch & Run Mandatory Pre-Flight Verification (< 15 seconds)

```bash
git rev-parse HEAD   # must be the commit that carries this file (see the header), not CatMeow-233/rtx5090-launch-ready
nvidia-smi  # confirm RTX 5090 (sm_120, 32GB GDDR7) and a driver for CUDA 12.8+
conda activate thor5090   # the environment of section 2.1

# 1a. 确认 math_verify 已安装，38 项全部通过且无跳过
python3 -B -m unittest discover -s tests/thor_fixes -v

# 1b. Launch pack & thor_fast_eval full regression suite (verifies all 7 P1/P2 hardening fixes + FP64 parity)
OMP_NUM_THREADS=1 python3 -B -m unittest \
  5090_launch_pack/test_5090_pack.py \
  5090_launch_pack/thor_fast_eval/test_thor_fast_eval.py \
  5090_launch_pack/test_5090_launch_script.py -v
```

`test_n500_concurrency64_client_overhead_ceiling` prints its measured req/s and tok/s but only asserts the wall-clock floor (500 req/s, 25,000 tok/s) with `THOR_FAST_EVAL_THROUGHPUT_FLOOR=1`; on a loaded host the floor fails without a code defect (measured on a shared host at load average about 384: 278-421 req/s). `test_5090_launch_script.py` composes the single-GPU override list with Hydra when `hydra-core` is installed (it is in the training environment).

### Step 2: One-Click `sm_120` Roofline & 2B/5B Sparse MoE Probe (< 5 minutes)

Benchmarks **2.02B/1.15B-act (`V=32,768`)** and **5.0B/1.0B-act (`V=65,536`)** Sparse MoE blocks with honest `realistic_routed` Zipf-skewed top-k dispatch (`balanced_ref` reported side-by-side) and true per-document `cu_seqlens` varlen packing across all 6 stages:

```bash
python3 5090_launch_pack/bench_5090_roofline.py \
  --out outputs/roofline_5090_results.json
```

> If Stage 6 reports FP8 skipped on an older PyTorch build, you are not in the section 2.1 environment (it has `torch 2.7.0+cu128`). Do not run `pip install --upgrade torch` inside a `requirements.txt` environment: it breaks `vllm==0.8.5`'s exact `torch==2.6.0` pin. A separate benchmark-only environment can take any `cu128` torch.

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

### Step 4: Launch `verl` TIR-GRPO Training (one GPU)

`run_code_grpo.sh` is the 4-node x 8-GPU cluster script (`/dmx-csy-mix01` conda env and paths, InfiniBand NCCL settings, `n_gpus_per_node=8`, `nnodes=4`, project and experiment from `$1 $2`, no `set -e`); it cannot start on one card and is left unchanged. On the 5090 use `5090_launch_pack/run_code_grpo_5090.sh`:

```bash
export PYTHONBREAKPOINT=0  # belt-and-suspenders (all active breakpoints are removed)
# SandboxFusion must be listening on SANDBOX_URL (default http://127.0.0.1:8080/run_code)
MODEL_PATH=/path/to/Qwen2.5-Math-1.5B-sized-checkpoint \
TRAIN_FILES=/path/to/code_rl_train.parquet \
VAL_FILES=/path/to/aime24_25_amc.parquet \
OUT_ROOT=/path/to/outputs \
UPDATE_STEPS_PER_ROUND=1 GROUP_NUM=4 \
bash 5090_launch_pack/run_code_grpo_5090.sh thor5090 smoke1 \
    trainer.total_training_steps=1 trainer.test_freq=-1
```

This is a smoke run: one training step of 128 prompts x 4 samples (512 multi-turn rollouts of up to 3200 response tokens each). With `filter_groups` on, groups whose 4 samples all get the same reward are dropped and the trainer keeps generating further 128-prompt batches until 128 prompts survive, so the step can need more than one generation batch. `trainer.total_training_steps=1` stops after one step (`ray_trainer.py` checks `global_steps >= total_training_steps` after each step, `global_steps` starting at 1); `trainer.test_freq=-1` skips the per-step validation, but the trainer still runs one validation pass over `VAL_FILES` at the end and saves one checkpoint. `trainer.resume_mode=auto` resumes from an existing checkpoint, so give every smoke run a new experiment name. Relative `MODEL_PATH`, `TRAIN_FILES`, `VAL_FILES` and `OUT_ROOT` are taken from the directory you call the script from (`test_relative_paths_resolved_from_caller`).

Without the two variables and the two overrides, one step is the cluster round: `UPDATE_STEPS_PER_ROUND=40` gives `train_batch_size = gen_batch_size = 128 x 40 = 5120` prompts, x `GROUP_NUM=16` = 81,920 rollouts per step, with a validation pass after every step and `len(dataset) / 5120` steps per epoch. How long either takes on the card: to be measured on the RTX 5090.

What it changes against the cluster script (all else, including the GRPO hyper-parameters and the batch sizes, is the same; `UPDATE_STEPS_PER_ROUND` and `GROUP_NUM` can lower the round size for a smoke run):

- `trainer.n_gpus_per_node=1`, `trainer.nnodes=1`, no cluster NCCL variables, `set -euo pipefail`, required names and paths, extra Hydra overrides appended last.
- A preflight that stops unless `verl` is imported from this repository and `torch.cuda.get_arch_list()` contains `sm_120`; it prints the torch, CUDA, device and vLLM versions.
- `VLLM_USE_V1=0`, `VLLM_ATTENTION_BACKEND=FLASH_ATTN` (override with the variable; `XFORMERS` is the other V0 choice). See 2.1.
- `ppo_max_token_len_per_gpu` and `rollout.max_num_batched_tokens` 16384 instead of 49152 (4.5.3: 49152 does not fit for a 1.5B full fine-tune). The cap must stay at or above one sample (800 + 3200 = 4000 tokens). **Lowering it changes the per-token loss weights** (`dp_actor.py` scales each micro-batch loss by its row share), so this run is not comparable with a cluster run at 49152.
- `rollout.gpu_memory_utilization` 0.6 instead of 0.8 (calculation: 0.6 x 34.4 GB = 20.6 GB for vLLM weights and KV, plus 6.2 GB of FP32 actor parameters that are on the GPU during the hand-over unless `OFFLOAD_ACTOR_BEFORE_KV_CACHE=True`, plus the CUDA context; not measured).
- `actor.fused_logprob.enable=True` and `actor.entropy_no_grad_if_coeff_zero=True` (the cluster script's `entropy_coeff` is 0). `FUSED_LOGPROB=False` gives the stock head path.
- A 7B model does not fit (4.5, "What this does not change").

Composed with Hydra 1.3.2 against `ppo_trainer.yaml` on the CPU host (`test_overrides_compose_with_hydra`). **Not run on an RTX 5090**; the first run should be the smoke run above (`UPDATE_STEPS_PER_ROUND=1 GROUP_NUM=4`, `trainer.total_training_steps=1 trainer.test_freq=-1`; `test_smoke_round_size`) and the 4.5.4 checks.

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

### 4.3 原始启动包的历史 SHA-256 清单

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

当前合并版的完整 SHA-256 摘要以 `5090_launch_pack/audit_report.json` 的 `file_sha256` 为准。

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

All keys live in `verl/trainer/config/ppo_trainer.yaml` (no `+` prefix needed on the command line; `actor_rollout_ref.ref.fused_logprob.*` included, composed with Hydra 1.3.2 in `test_5090_launch_script.py`). Defaults reproduce the previous behaviour.

| Key (default) | What it does | Result class |
|---|---|---|
| `actor_rollout_ref.actor.fused_logprob.enable` (`False`), `.chunk_size` (`1024`), `.dw_accum_dtype` (`auto`) | `verl/utils/chunked_logprob.py`: the LM head is patched for one forward. It computes log-prob (and entropy if asked) only at the shifted response positions, in chunks, FP32 log-sum-exp, logits recomputed in backward, one preallocated `[V, d]` dW buffer (`addmm_`). Used by `update_policy` and `compute_log_prob`, and by the ref policy if `actor_rollout_ref.ref.fused_logprob.enable=True` (same sub-keys, also in the yaml, default off). Plain `nn.Linear` heads (tied or untied, trainable or frozen) use the custom autograd function. Any other head module (for example a LoRA-wrapped head) runs chunk by chunk under `torch.utils.checkpoint`. Works with remove-padding, Ulysses, FSDP and the padded layout; micro-batch split and per-token weights are unchanged. `dw_accum_dtype: auto` (default): the dW buffer is FP32 for a BF16/FP16 head; each chunk's `dz` is rounded to BF16 (as the stock backward sees it) and accumulated in FP32, and the sum is rounded to BF16 once. On CUDA this FP32 GEMM runs with `allow_tf32` switched on around the `addmm_` only and restored afterwards: both operands hold BF16/FP16 values, which TF32 (8 exponent, 10 mantissa bits) represents exactly, so the products are unchanged and only the summation order can differ; without it cuBLAS runs a SIMT SGEMM (PyTorch's default is `allow_tf32=False`). `weight`: a BF16 buffer, half the memory, but rounded once per chunk, so its error grows with `tokens / chunk_size` (see 4.5.2). Only model types whose forward returns the head output unchanged are accepted (`PASSTHROUGH_MODEL_TYPES`: llama, mistral, qwen2, qwen2_vl, qwen2_5_vl, qwen3); any other type raises, because a logit scale or softcap after the head would be applied to the (log-prob, entropy) pair. With `entropy_coeff = 0` (THOR) turn on `entropy_no_grad_if_coeff_zero=True` as well: with `fused_logprob` alone the backward still runs the entropy-gradient branch on all-zero gradients (same result, an extra exp and row dot per chunk and about `chunk x V x 4 B` more live, by calculation). | Within tolerance |
| `actor_rollout_ref.actor.entropy_no_grad_if_coeff_zero` (`False`) | With `entropy_coeff == 0`, the entropy is computed without gradient (the `actor/entropy_loss` metric stays) and the loss is `pg_loss` instead of `pg_loss - entropy * 0`. | Identical for finite entropy (bitwise, tested). A non-finite entropy no longer turns the loss into NaN. |
| (always on) | `compute_log_prob` no longer computes the entropy it discarded; `logits.div_(T)` is skipped when `T == 1.0` (`x / 1.0 == x` in IEEE arithmetic). | Identical (bitwise, tested) |
| `trainer.reuse_first_reward` (`False`) | `verl/trainer/ppo/reward_reuse.py`: the second `reward_fn` pass on the kept rows is skipped; the `token_level_scores` of the first pass, carried with each row through the filters, concat and `_balance_batch`, are used. | Identical when the verifier is deterministic. Differs only where a wall-clock verifier timeout fires in one pass and not the other; then the reused score is the one the group filter used. |
| `actor_rollout_ref.rollout.enforce_eager` (`True`, unchanged) | The `enforce_eager`/`free_cache_engine` assert now applies only to the vLLM versions where `free_cache_engine` is read (0.3.1-0.6.3). With sleep-mode vLLM (0.8.5, and 0.9.2 on V0) `enforce_eager=False` is accepted. | Default identical. `enforce_eager=False`: within tolerance (CUDA-graph kernels; sampled sequences differ, same distribution). |
| `actor_rollout_ref.rollout.sandbox_max_workers` (`8`), `sandbox_request_timeout` (`20`), `sandbox_run_timeout` (`30`) | Previously hard-coded in `code_interpreter_batch_call` / `send_request`. Result order is unchanged. | Default identical. More workers: identical only if the sandbox stays deterministic and inside its timeouts. Other timeouts: different training results (reward labels and the code filter change). |
| `actor_rollout_ref.rollout.offload_actor_before_kv_cache` (`False`) | `verl/workers/sharding_manager/colocate_order.py`: `wake_up(tags=['weights'])` -> `update_params` -> drop the state_dict -> offload the actor -> `wake_up(tags=['kv_cache'])`. Needs `param_offload=True` to free anything, and an `LLM.wake_up` that takes `tags` (vLLM 0.8.5 and 0.9.2 do: `vllm/entrypoints/llm.py`, `LLM.wake_up(self, tags=None)`, passed down through the V0 `LLMEngine`, the executor and `Worker.wake_up` to `CuMemAllocator.wake_up(tags)`; read from the v0.8.5 and v0.9.2 sources, not run). Without tag support the stock order is used. Sleep stays at level 1, so the level-1 CPU backup of the vLLM weights is still restored and overwritten. | Identical (same weights, same KV pool) |
| `run_code_grpo.sh`: `rollout_max_num_batched_tokens` (`= ppo_max_token_len_per_gpu`) | The vLLM prefill budget is its own variable, so lowering the actor token cap no longer changes it. | Identical by default |

#### 4.5.2 Measured on the CPU host

- `OMP_NUM_THREADS=1 python3 -B -m unittest discover -s tests/thor_perf -v`: 52 tests, 51 pass, 1 skipped (the installed-vLLM `wake_up(tags)` check is skipped here; it runs where vLLM is installed, in a separate interpreter). After the review fixes of 2026-12-24 (ref key, empty-slice module head, TF32 dW GEMM, SP gradients) the eight files were run one at a time (`python3 -B -m unittest <file>` in `tests/thor_perf`, `torch 2.11.0+cpu`): 57 tests, 56 pass, 1 skipped (the same vLLM check). Run this directory in its own process: it puts stand-ins for `tensordict`, `transformers` and `flash_attn` in `sys.modules`. The first 42 tests were written with the change; against the tree before this change (`THOR_REPO_ROOT=<export of the parent commit>`), 34 of the 42 fail or error (18 of them because the new modules do not exist). The 8 that pass there are parity or identity checks that hold trivially when the switch does not exist (FSDP and Ulysses parity, temperature 1.0, non-zero entropy coefficient, the legacy-vLLM assert, sandbox defaults).
- FP64 parity of the fused path against the stock path through the real `_forward_micro_batch`: log-prob, entropy and every parameter gradient below `1e-12` for remove-padding, padded, tied, untied, head bias, LoRA-style head, `T` in `{1.0, 0.7}`, simulated Ulysses SP 2 and 3 (`test_sp_2_and_3` forward; `test_sp_2_and_3_gradients` backward rank by rank, with a gather stand-in whose backward hands each rank its local slice, parameter gradients summed over ranks against one unsharded stock pass, Linear and LoRA-style head, including a micro-batch where one rank's slice holds prompt tokens only and keeps zero rows), the actor's `torch.compile`d entropy (inductor) and the whole fused forward under `torch.compile(backend="aot_eager")`. FSDP1 on CPU with gloo (`use_orig_params=False`): world size 1 (NO_SHARD) and 2 (FULL_SHARD), head in the root unit or in its own unit, tied head: largest difference over two optimizer steps `4.7e-13` (tied), `1.3e-15` otherwise.
- Bytes kept for backward (`saved_tensors_hooks`, distinct storages, parameters excluded) in `_forward_micro_batch`, tiny LM, `V=32768, d=64`, FP32, 914 tokens: stock 229.4 MiB (2.01 x `[tokens, V]` FP32) with eager or inductor-compiled entropy; stock with the entropy switch 115.2 MiB (1.01 x); fused, `chunk_size=256`, 0.86 MiB (0.008 x). Largest single op output: stock 114.3 MiB, fused 32.0 MiB (= `chunk x V x 4 B`). On this CPU path the in-graph entropy kept one extra `[tokens, V]` copy even when compiled; on CUDA with autocast and the flash-attn cross entropy this was not measured.
- Backward allocations of `[V, d]` size in the fused function: exactly 1 (`aten.zeros`); the control (autograd over per-chunk `F.linear`) allocates one per chunk.
- BF16 on CPU (`n=256, d=64, V=4000`, `test_bf16_against_stock_bf16_logits`), fused (default `auto`) against stock (BF16 logits, FP32 log-softmax): log-prob max |diff| `9.5e-7`; hidden gradient identical; head gradient relative max |diff| `1.3e-5` (`6.6e-3` with the BF16 buffer that was the default before the fix below).
- dW error against an FP64 oracle on the same BF16 inputs, relative Frobenius norm. `test_chunked_logprob.TestDwBufferPrecision` (`n=4096, d=16, V=500`, chunk 64, so 64 chunks): stock `1.87e-3`, `auto` `1.87e-3`, `fp32` `1.87e-3`, `weight` (BF16 buffer) `8.88e-3`. With a one-off script at THOR's cap (`n=49152, d=16, V=1000`, chunk 1024, 48 chunks): stock `1.69e-3` (max-abs/max-ref `1.82e-3`), `auto` `1.69e-3` (`1.82e-3`), `weight` `6.94e-3` (`1.25e-2`). At 2 chunks (`n=2048`) `weight` is close to stock (`2.2e-3` against `1.9e-3`), which is why the earlier 2-chunk figure hid the growth. The BF16 buffer rounds the running sum once per chunk; the stock GEMM rounds once. Speed of the FP32-accumulated dW GEMM (TF32 on CUDA) on the card: not measured.

#### 4.5.3 Calculations (not measured)

Qwen2.5-Math-7B: `V = 152064`, `d = 3584`, 7.62e9 params; Qwen2.5-1.5B: `V = 151936`, `d = 1536`, 28 layers, MLP width 8960, 1.54e9 params (public configs, not read from a file here). GB = 1e9 B; the card has 32 GiB = 34.4 GB nominal.

- Stock head path at `ppo_max_token_len_per_gpu = 49152`: BF16 logits `49152 x 152064 x 2 B = 14.9 GB`, plus a BF16 logits gradient of the same size in backward: 29.9 GB.
- Fused head path: per chunk about `chunk x V x 10 B` live (BF16 logits, FP32 copy, FP32 log-sum-exp temporary): 1.56 GB at `chunk_size=1024`; plus the `[V, d]` dW buffer, FP32 by default: `V x d x 4 B` = 2.18 GB at 7B, 0.93 GB at 1.5B (`weight`: half that), and the BF16 dW it is rounded to at the end (`V x d x 2 B`: 1.09 GB at 7B, 0.47 GB at 1.5B; the stock linear backward also produces a dW of this size); kept for backward `n_resp x d x 2 B + n_resp x 12 B`: 0.35 GB at 7B, 0.15 GB at 1.5B for 49152 response tokens. The kept term grows with the cap; the per-chunk and dW terms do not.
- FLOPs: the fused backward recomputes the head GEMM, `2 V d` per kept token, against about `8 P` per token for a gradient-checkpointed step: 7B `1.09 / 61 GFLOP` = +1.8%; 1.5B (the 4.5.4 check model) `0.467 / 12.3 GFLOP` = +3.8%. That counts every GEMM at the same rate. In the default `auto` mode the dW GEMM (`2 V d` per kept token) accumulates in FP32 and runs as a TF32 tensor-core GEMM on CUDA, not at the BF16 rate of the stock dW GEMM; the TF32/BF16 rate ratio of the 5090 was not measured, so the time cost of that GEMM is not known. `dw_accum_dtype: weight` keeps it a BF16 GEMM. Prompt positions skip all three head GEMMs (`6 V d = 3.3 GFLOP` per prompt token); THOR prompts are up to 800 of 4000 positions, the actual share was not measured.
- What it buys: V3 removes about `2 x tokens x V x 2 B` (29.9 GB at 49152 tokens) from the head path. That is necessary but not sufficient for a 1.5B full fine-tune at the 49152-token cap on one card. Calculation for 1.5B at 49152 tokens (`fsdp_workers.py` keeps the actor in FP32 with `MixedPrecision(param_dtype=bf16)` and loads params and optimizer to the GPU for `update_actor`): params + grads + Adam `P x 16 B` = 24.6 GB (up to `P x 18 B` = 27.7 GB with the BF16 compute copy of the flat params); checkpointed layer inputs `tokens x d x 2 B x layers` = 49152 x 1536 x 2 x 28 = 4.2 GB; fused head 1.56 GB + 0.93 GB FP32 dW buffer; one recomputed layer's MLP activations about `tokens x 8960 x 2 B x 3` = 2.6 GB. Sum 33.9 GB (37.0 GB at 18 B/param) before the CUDA context, allocator fragmentation and what vLLM keeps resident. That is at or above the 34.4 GB of the card, so the cap would still have to come down (which changes the per-token weights, `dp_actor.py`, `loss * len(data) / ppo_mini_batch_size`) or the optimizer state be offloaded. Whether any cap keeps today's per-token weights is not known until a run on the card shows it.
- V4: during the hand-over the actor's FP32 params (6.2 GB at 1.5B) are no longer resident while the KV pool is mapped.

#### 4.5.4 Checks on the training machine

1. `OMP_NUM_THREADS=1 python3 -B -m unittest discover -s tests/thor_perf -v` in the training environment. Confirms: all pass and `test_installed_vllm_wake_up_takes_tags` runs (not skipped). That test imports vLLM in a separate interpreter (this process has a `transformers` stand-in). Read its message: `NO TAGS` means `LLM.wake_up` takes no `tags`, so `offload_actor_before_kv_cache` falls back to the stock order and buys nothing; `IMPORT FAILED` means vLLM could not be imported at all and says nothing about tags (check the traceback). The same check by hand: `python3 -c "import inspect, vllm; print('tags' in inspect.signature(vllm.LLM.wake_up).parameters)"`.
2. V3/V1 head path, one GPU, a model that fits in BF16 (e.g. Qwen2.5-Math-1.5B):
   `python3 5090_launch_pack/check_fused_logprob.py --model <hf_dir> --tokens 8192 16384 49152 --chunk-size 1024 --out outputs/fused_logprob_check.json`
   (CPU self-test of the script: `--tiny-cpu`.) Arms: `stock`, `stock_ent_nograd`, `fused` (default `auto` dW buffer), `fused_ent_nograd` (the pairing for `entropy_coeff = 0`), `fused_bf16acc` (`dw_accum_dtype: weight`). Read per arm `peak_mib`, `median_s`, and for the non-stock arms `logprob_max_abs_diff`, `logprob_mean_abs_diff`, `head_grad_rel_max_diff` (masked to response positions). Confirms: `fused` peak below `stock` by about the logits plus logits-gradient size (`tokens x V x 4 B`), (expected by the calculation in 4.5.3, not measured) `stock` out of memory at 49152 tokens while `fused` runs, `fused_ent_nograd` peak at or below `fused`, `fused` `head_grad_rel_max_diff` smaller than `fused_bf16acc` at 49152 tokens, `stock_ent_nograd` differences exactly 0, `fused` log-prob mean |diff| at or below 1e-3 and max |diff| within one or two BF16 ulps of the largest logit. Refutes: peaks equal, larger log-prob differences, or `fused_bf16acc` (BF16 dW GEMM, so only the recomputation differs from stock) slower than `stock` by clearly more than the calculated +3.8% at 1.5B. The `fused` minus `fused_bf16acc` time is the cost of the FP32-accumulated (TF32) dW GEMM; record it, it is not a refutation by itself.
3. One training step with `actor_rollout_ref.actor.fused_logprob.enable=True` against one without, same seed and data: compare `actor/pg_loss`, `actor/ppo_kl` (should be about 0 in the first mini-batch in both runs, since old and new log-probs use the same path), `actor/grad_norm`, `timing_s/update_actor`, `timing_s/old_log_prob`, and `torch.cuda.max_memory_allocated` (`VERL_PPO_LOGGING_LEVEL=DEBUG` prints the worker's memory lines).
4. V2: one step with `actor_rollout_ref.rollout.enforce_eager=False` against `True`: read `timing_s/gen` and `timing_per_token_ms/gen`; confirm that the second rollout after `sleep(level=1)`/`wake_up` still works (graphs survive). Sandbox: raise `sandbox_max_workers` to the sandbox's worker count and compare `timing_s/gen` and the code-failure share; if failures rise, the sandbox is overloaded and the change alters rewards.
5. V4: run `nvidia-smi --query-gpu=memory.used --format=csv,noheader -lms 100` during the first rollout entry with `offload_actor_before_kv_cache` True and False. Confirms: lower peak with True. What "identical" claims is that vLLM serves the same weights from the same KV pool, so check that directly: after the first `__enter__`, log a checksum of the vLLM weights (FP64 sum over the parameters of the model the vLLM worker holds; with the V0 engine (vLLM 0.9.2 with `VLLM_USE_V1=0`, as in 2.1) it should be reachable as `inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner.model`, the path `fsdp_vllm.py` itself uses; read from the source and not run here) and the number of KV blocks (`inference_engine.llm_engine.cache_config.num_gpu_blocks`) in both runs; equal values confirm, different values refute. Do not compare the generated samples alone: the rollout is multi-turn with sandbox calls whose timeouts depend on wall-clock time, so two runs with the same config can already differ. If samples are compared, first run the False arm twice and count only differences beyond the False-vs-False difference (or use `use_remote_code` off and a fixed prompt set).
6. `trainer.reuse_first_reward=True`: compare `timing_s/reward` and the reward metrics with a run without it.

`run_code_grpo.sh` passes `+trainer.samples_save_path`. The key exists in `ppo_trainer.yaml` with the value `null`, and Hydra 1.3 accepts `+` on a key whose value is null, so this composes and sets the path (composed with Hydra 1.3.2, `test_overrides_compose_with_hydra`). It would start failing only if the yaml gave the key a non-null default. 另一次核对用 Hydra 1.3.2 与 OmegaConf 2.3.0：使用示例项目名和实验名，脚本中的 62 项覆盖可组合成功；只核对配置，未启动 Ray。

- **Regression tests**: `tests/thor_perf/` (`test_chunked_logprob.py`, `test_dp_actor_fused.py`, `test_fsdp_cpu.py`, `test_v1_entropy_reward.py`, `test_reward_reuse_rows.py`, `test_defaults.py`, `test_v2_rollout_config.py`, `test_v4_colocate_order.py`) and `5090_launch_pack/test_5090_launch_script.py` (single-GPU script, Hydra composition, `requirements_5090.txt`).
- **Review fixes in the same change** (all re-run on the CPU host): FP32 dW buffer by default for BF16/FP16 heads (`TestDwBufferPrecision`); model-type allow-list for the patched head (`TestPassthroughModelTypes`); the installed-vLLM tag check moved to a separate interpreter; the reward-reuse test now runs the real `DataProto`, `_balance_batch`, `NaiveRewardManager` and math verifier (`test_reward_reuse_rows.py`; the earlier test compared two tensors it built itself and did not call the repository code); yaml defaults, the trainer kwarg and the worker offload hook are tested by value (`test_defaults.py`); `div_` at `T = 1.0` is counted (`test_no_logits_division_at_temperature_one`). Each of these tests fails on a planted mutant of the code it covers (yaml defaults flipped, `or True` in the trainer kwarg, a no-op offload hook, reuse never taken, `div_` always applied, BF16 default buffer, allow-list check removed).

### 4.6 合并修复的 CPU 对照（2026-12-23）

共同基点为 `f1c4582`。以 `37ef826` 为底，移植只读工作树 `fix-launch-pack-bugs` 中的共享转移表与无同步归一化。下表用同一台 Mac、PyTorch 2.13.0、单线程 CPU 运行三个版本。

| 检查 | 原修复版 `d992db5` | `37ef826` | 合并版 |
|---|---|---|---|
| 分块交叉熵反向保留量 | 521.03 MiB | 9.03 MiB | 9.03 MiB |
| 交叉熵图数 / 断图数 | 1 / 0 | 2 / 1 | 1 / 0 |
| 全忽略标签且仅训练输出头 | 零梯度 | 反向报错 | 零梯度 |
| 多一个标签 | 静默接受 | 静默接受 | 抛出 `ValueError` |
| 训练与验证的马尔可夫转移表 | 共用 | 独立生成 | 共用，去重失败报错 |
| 分块训练第 300 步损失 / 验证 NLL | 1.708839 / 1.777323 | 1.573510 / 8.643951 | 1.708839 / 1.777323 |
| VERL 融合对数概率、零系数熵免梯度、首轮奖励复用 | 无 | 默认关闭 | 保留，仍默认关闭 |

**复测口径**

- 反向保留量按 `saved_tensors_hooks` 对底层存储去重统计，含权重。FP32 尺寸为 `N=4096, d=64, V=32768, chunk=512`。合并版关闭检查点时为 521.03 MiB。相对密集交叉熵，原尺寸 FP32 损失绝对差为 `1.91e-6`，检查点开关两侧损失相同。原尺寸和含偏置、尾块、部分忽略的 53 行探针中，FP32 梯度最大绝对差为 `1.49e-8`，53 行 FP64 为 `4.17e-17` 以内。
- PyTorch 2.6.0 与 2.13.0 均通过 `torch.compile(backend="aot_eager", fullgraph=True)` 交叉熵前向和反向。隐藏层冻结或训练、部分或全部忽略的四种组合均为单图零断图。完整 actor 的测试替身在去填充时仍有 `int(seqlens.max())` 断图。
- 使用 `TestStage1Bugfixes.test_bugfix_converged_val_nll_decreases_with_train_loss` 的参数，种子 0，批量 8，序列长度 32，词表 64。共享转移表后，训练与验证分开采样、完整序列不重合。不同版本的验证集分布有变化，表中差异不能用于推断模型能力提升。
- 只有原生、未替换 `forward` 的 `nn.Linear` 走直接权重计算。自定义子类和实例覆盖由原始前向分块执行。融合配置的可选项先判断键是否存在，避免 PyTorch 2.6 追踪字典子类的 `.get()` 时抛出 `KeyError`。

**数学判定**

`math-verify 0.7.0` 搭配 `latex2sympy2_extended 1.10.1` 会将归一化后的 `3apples` 当成乘积，`0.9.0` 搭配 `1.11.0` 会去掉单位。两处判定器在去空格前只为完整的整数加空格加 `apple` 或 `apples` 与相同裸整数提供兼容处理，依赖锁定不变。对紧跟整数的 `ab` 和 `bc` 关闭第三方单位剥离，防止两个不同单项式都退化成同一数字。两套测试均检查不同根式、幂次、变量乘积和带尾随算式的误判。

**验收边界**

第 3 节和第 4.5.4 节的测试各自启动独立进程。在 PyTorch 2.6.0 和 2.13.0 上分别运行四套 CPU 测试，每版 138 项通过、0 项失败、1 项跳过。启动包 31 项、快速评测 15 项、数学与训练修复 38 项全部通过，性能套件 55 项中 54 项通过，缺少 vLLM 跳过 1 项。用 `math-verify 0.9.0` 复测的 38 项另计。5090 上仍需实测显存、吞吐与 `wake_up(tags)`。以脚本输出的有效 token 数为准，若同档基线显存不足，便无法计算该档相对基线的误差。
