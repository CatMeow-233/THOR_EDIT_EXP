#!/bin/bash
# TIR-GRPO on ONE RTX 5090 (one node, one GPU). Single-card variant of ../run_code_grpo.sh,
# which stays the 4-node x 8-GPU cluster script.
#
# NOT RUN ON AN RTX 5090. Every memory figure below is a calculation (LAUNCH_5090.md 4.5.3),
# not a measurement.
#
# Usage (from anywhere; relative paths are taken from the calling directory, then the script
# changes to the repository root):
#   MODEL_PATH=/path/to/hf_model TRAIN_FILES=/path/train.parquet VAL_FILES=/path/val.parquet \
#   OUT_ROOT=/path/to/outputs bash 5090_launch_pack/run_code_grpo_5090.sh <project_name> <experiment_name> \
#       [extra Hydra overrides, appended last]
#
# Environment: the one in 5090_launch_pack/requirements_5090.txt (torch 2.7.0+cu128,
# vLLM 0.9.2, flash-attn 2.8.3), activated before calling this script. The stack of
# ../requirements.txt (torch 2.6.0 / CUDA 12.4 / vLLM 0.8.5) has no sm_120 code and stops at
# the first CUDA kernel; the preflight below refuses it.
#
# Changed against ../run_code_grpo.sh, all else is the same:
#   - trainer.n_gpus_per_node=1, trainer.nnodes=1; no InfiniBand / eno1 NCCL settings.
#   - no hard-coded /dmx-csy-mix01 paths or conda env; project and experiment names required.
#   - VLLM_USE_V1=0: verl/workers/sharding_manager/fsdp_vllm.py reads the V0 attribute
#     llm_engine.model_executor.driver_worker; vLLM 0.9.2 defaults to V1 otherwise.
#   - VLLM_ATTENTION_BACKEND=FLASH_ATTN by default (vLLM's FA2 build; XFORMERS also works on V0).
#     Both ship sm_80 code plus sm_80 PTX only, so the driver JIT-compiles them for sm_120 on
#     first use (read from the wheels with cuobjdump, not run).
#   - ppo_max_token_len_per_gpu 49152 -> 16384 (4.5.3: 49152 does not fit on one card for a
#     1.5B full fine-tune). This CHANGES the per-token loss weights (dp_actor.py scales each
#     micro-batch loss by its row share), so results are not comparable with the cluster run.
#   - rollout gpu_memory_utilization 0.8 -> 0.6.
#   - fused_logprob and entropy_no_grad_if_coeff_zero on (entropy_coeff is 0; both are within
#     tolerance of the stock path on the CPU host, LAUNCH_5090.md 4.5.2). Set FUSED_LOGPROB=False
#     to get the stock head path.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $0 <project_name> <experiment_name> [extra Hydra overrides...]  (see the header for MODEL_PATH, TRAIN_FILES, VAL_FILES, OUT_ROOT)" >&2
    exit 2
fi
project_name=$1
experiment_name=$2
shift 2
: "${MODEL_PATH:?set MODEL_PATH to a HuggingFace model directory (7B does not fit on one card, LAUNCH_5090.md 4.5)}"
: "${TRAIN_FILES:?set TRAIN_FILES to the training parquet}"
: "${VAL_FILES:?set VAL_FILES to the validation parquet}"
: "${OUT_ROOT:?set OUT_ROOT to a directory for checkpoints and rollouts}"

# The script changes to the repository root below, so relative paths are resolved against the
# caller's directory first (a relative OUT_ROOT would otherwise land inside the checkout).
# Left unchanged: absolute paths, Hydra lists ("[a,b]") and URLs ("hdfs://..."). A relative
# MODEL_PATH that does not exist here is left unchanged too (taken as a HuggingFace hub id).
abs_path() {
    case "$1" in
        /* | \[* | *://*) printf '%s' "$1" ;;
        *) printf '%s/%s' "$PWD" "${1#./}" ;;
    esac
}
OUT_ROOT=$(abs_path "$OUT_ROOT")
TRAIN_FILES=$(abs_path "$TRAIN_FILES")
VAL_FILES=$(abs_path "$VAL_FILES")
if [ -e "$MODEL_PATH" ]; then MODEL_PATH=$(abs_path "$MODEL_PATH"); fi

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ---- preflight: refuse an environment that cannot run on sm_120 -------------------------
python3 - "$REPO_ROOT" <<'EOF'
import os, sys
root = os.path.realpath(sys.argv[1])
import verl
if not os.path.realpath(verl.__file__).startswith(root + os.sep):
    sys.exit(f"preflight: verl is imported from {verl.__file__}, not from {root}; uninstall the PyPI verl")
import torch
archs = torch.cuda.get_arch_list()
if 'sm_120' not in archs:
    sys.exit(f"preflight: torch {torch.__version__} has no sm_120 code (arch list {archs}); "
             f"install 5090_launch_pack/requirements_5090.txt")
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    sys.exit("preflight: no CUDA device visible")
cap = torch.cuda.get_device_capability(0)
print(f"preflight: torch {torch.__version__} CUDA {torch.version.cuda} device {torch.cuda.get_device_name(0)} "
      f"capability {cap} archs {archs}")
import vllm
print(f"preflight: vllm {vllm.__version__}")
EOF

export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export HYDRA_FULL_ERROR=1
export SWANLAB_MODE=${SWANLAB_MODE:-local}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

EXP_DIR=${OUT_ROOT}/${project_name}/${experiment_name}/checkpoints
rollout_dir=${OUT_ROOT}/${project_name}/${experiment_name}/rollout
mkdir -p "$EXP_DIR" "$rollout_dir"

# ---- same values as ../run_code_grpo.sh unless noted -----------------------------------
val_before_train=False
update_steps_per_round=${UPDATE_STEPS_PER_ROUND:-40}
filter_groups=True
filter_code=True
filter_abnormal_length=True
filter_abnormal_boxed_string=True
pass_rate_optimization=True
del_last_token_num=100
use_remote_code=True
train_batch_size=$((128 * update_steps_per_round))
gen_prompt_bsz=${train_batch_size}
group_num=${GROUP_NUM:-16}
pass_rate_group_num=${group_num}
episode=20
temperature=1.0
ppo_mini_batch_size=16
lr=1e-6
kl_loss_coef=0.0
kl_coef=0.0
entropy_coeff=0
grpo_select_alpha=0.01
max_gen_length=3200
max_prompt_length=800
ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}   # cluster script: 49152 (see header)
rollout_max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}
gpu_memory_utilization=${GPU_MEMORY_UTILIZATION:-0.6}           # cluster script: 0.8
fused_logprob=${FUSED_LOGPROB:-True}
offload_actor_before_kv_cache=${OFFLOAD_ACTOR_BEFORE_KV_CACHE:-False}
max_interaction_round=5
sandbox_url=${SANDBOX_URL:-http://127.0.0.1:8080/run_code}      # SandboxFusion must be running
template_type=tir_base_0309

set -x
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.train_batch_size=${train_batch_size} \
    +data.gen_batch_size=${gen_prompt_bsz} \
    +algorithm.filter_groups.enable=${filter_groups} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_gen_length} \
    data.template_type=${template_type} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    +actor_rollout_ref.actor.update_steps_per_round=${update_steps_per_round} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=${entropy_coeff} \
    actor_rollout_ref.actor.fused_logprob.enable=${fused_logprob} \
    actor_rollout_ref.actor.entropy_no_grad_if_coeff_zero=True \
    +actor_rollout_ref.actor.grpo_select_alpha=${grpo_select_alpha} \
    +actor_rollout_ref.actor.clip_ratio_high=0.28 \
    +actor_rollout_ref.actor.clip_ratio_low=0.2 \
    +actor_rollout_ref.actor.clip_ratio_c=3.0 \
    +actor_rollout_ref.actor.loss_agg_mode="token-mean" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.offload_actor_before_kv_cache=${offload_actor_before_kv_cache} \
    +actor_rollout_ref.rollout.filter_code=${filter_code} \
    +actor_rollout_ref.rollout.pass_rate_optimization=${pass_rate_optimization} \
    +actor_rollout_ref.rollout.del_last_token_num=${del_last_token_num} \
    +actor_rollout_ref.rollout.pass_rate_n=${pass_rate_group_num} \
    +actor_rollout_ref.rollout.filter_abnormal_length=${filter_abnormal_length} \
    +actor_rollout_ref.rollout.filter_abnormal_boxed_string=${filter_abnormal_boxed_string} \
    +actor_rollout_ref.rollout.max_interaction_round=${max_interaction_round} \
    +actor_rollout_ref.rollout.sandbox_url=${sandbox_url} \
    +actor_rollout_ref.rollout.use_remote_code=${use_remote_code} \
    actor_rollout_ref.rollout.num_llm_calls_available=${max_interaction_round} \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${rollout_max_num_batched_tokens} \
    actor_rollout_ref.rollout.n=${group_num} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${experiment_name}" \
    +trainer.val_before_train=${val_before_train} \
    +trainer.pass_rate_optimization=${pass_rate_optimization} \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=1 \
    trainer.test_freq=1 \
    trainer.default_local_dir="${EXP_DIR}" \
    trainer.resume_mode=auto \
    +trainer.samples_save_path="${rollout_dir}" \
    trainer.total_epochs=${episode} \
    "$@"
