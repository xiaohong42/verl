#!/usr/bin/env bash
# GRPO | Qwen3-30B-A3B (MoE) | DAPO-Math-17k | Megatron Lite training | zero-mismatch log-probs (vLLM batch invariant)
#
# The rollout runs vLLM batch invariant (VLLM_BATCH_INVARIANT=1, Triton attention). With ENGINE_IMPL=vllm the actor and
# the reference model run Megatron Lite's vLLM-aligned qwen3_moe implementation, whose forward calls the kernels the
# rollout runs, so the old, reference and update log-probs equal the rollout's bit for bit and
# training/rollout_logprobs_mismatch_count is 0 at every step. ENGINE_IMPL=lite runs the same job on Megatron Lite's
# native implementation, as the baseline. Data parallel only: the actor at tensor / pipeline / expert / context
# parallel size 1, the rollout at tensor parallel size 1. See docs/advance/megatron_lite_zero_mismatch.md.
#
# Megatron Lite and its verl engine backend (verl_mlite) come from the Megatron-LM checkout at MEGATRON_ROOT:
# NVIDIA/Megatron-LM dev with the commits docs/advance/megatron_lite_zero_mismatch.md lists. MEGATRON_ROOT, MODEL_PATH
# and TRAIN_FILE are all there is to set.
#
# SCALE=production (default): 64 prompts x 8 responses of up to 8192 tokens per step, 4 steps, 4 GPUs. SCALE=smoke:
# 16 prompts x 4 responses of up to 4096 tokens, 3 steps, 2 GPUs. Both take one PPO mini-batch per step, so the
# update's forward is compared with the old log-probs too.

set -xeuo pipefail

########################### user-adjustable ###########################
# vllm: Megatron Lite's vLLM-aligned implementation; lite: its native implementation (baseline)
ENGINE_IMPL=${ENGINE_IMPL:-vllm}
# dist_opt: Megatron-Core distributed optimizer; fsdp2: Megatron Lite's FSDP2 wrapper
OPTIMIZER=${OPTIMIZER:-dist_opt}
SCALE=${SCALE:-production}

MEGATRON_ROOT=${MEGATRON_ROOT:?set MEGATRON_ROOT to the Megatron-LM checkout}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-30B-A3B}
TRAIN_FILE=${TRAIN_FILE:-$HOME/data/dapo-math-17k/train.parquet}
# only read when TEST_FREQ > 0
VAL_FILE=${VAL_FILE:-$TRAIN_FILE}
NNODES=${NNODES:-1}

case "${SCALE}" in
    production)
        NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
        train_batch_size=${TRAIN_BATCH_SIZE:-64}
        rollout_n=${ROLLOUT_N:-8}
        max_response_length=${MAX_RESPONSE_LENGTH:-8192}
        total_training_steps=${TOTAL_TRAINING_STEPS:-4}
        ;;
    smoke)
        NGPUS_PER_NODE=${NGPUS_PER_NODE:-2}
        train_batch_size=${TRAIN_BATCH_SIZE:-16}
        rollout_n=${ROLLOUT_N:-4}
        max_response_length=${MAX_RESPONSE_LENGTH:-4096}
        total_training_steps=${TOTAL_TRAINING_STEPS:-3}
        ;;
    *)
        echo "SCALE must be production or smoke, got ${SCALE}" >&2
        exit 1
        ;;
esac
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-${train_batch_size}}
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU:-20480}

actor_lr=${ACTOR_LR:-1e-6}
kl_loss_coef=${KL_LOSS_COEF:-0.001}

# offload parameters and optimizer state while the rollout runs; the optimizer state stays on the CPU
offload=${OFFLOAD:-True}

rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.4}
rollout_max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-256}

save_freq=${SAVE_FREQ:--1}
test_freq=${TEST_FREQ:--1}
seed=${SEED:-1}

project_name=${PROJECT_NAME:-verl_grpo_dapo_zero_mismatch}
experiment_name=${EXPERIMENT_NAME:-qwen3_30b_a3b_megatron_lite_${ENGINE_IMPL}_${OPTIMIZER}}
########################### end user-adjustable ###########################

for file in "megatron/lite/model/qwen3_moe/${ENGINE_IMPL}/protocol.py" examples/verl/verl_mlite/engine/mlite_engine.py; do
    if [ ! -f "${MEGATRON_ROOT}/experimental/lite/${file}" ]; then
        echo "${MEGATRON_ROOT}/experimental/lite/${file} not found: MEGATRON_ROOT must be a Megatron-LM checkout with" \
            "the commits docs/advance/megatron_lite_zero_mismatch.md lists" >&2
        exit 1
    fi
done
# for the record; safe.directory: the checkout may belong to another user than a container's root
echo "Megatron-LM: $(git -c safe.directory='*' -C "${MEGATRON_ROOT}" log -1 --format='%H %s' 2>/dev/null || echo unknown)"
export PYTHONPATH="${MEGATRON_ROOT}/experimental/lite/examples/verl:${MEGATRON_ROOT}/experimental/lite:${MEGATRON_ROOT}:${PYTHONPATH:-}"
# verl_mlite's sitecustomize otherwise patches verl, vLLM and Transformers in every process; this recipe uses none of
# those patches.
export VERL_MLITE_SKIP_RUNTIME_PATCHES=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# vLLM reads VLLM_BATCH_INVARIANT once, at import, in every process: the rollout and the trainer, whose forward calls
# vLLM's batch-invariant kernels.
export VLLM_BATCH_INVARIANT=1
if [ "$(python3 -c 'import torch; print(int(torch.version.hip is not None))')" = 1 ]; then
    # vLLM's fused_topk takes AITER's top-k for up to 4096 tokens, which is not batch invariant; keep the router on
    # vLLM's own top-k softmax, in the rollout and in the trainer. Values already exported take precedence.
    export VLLM_ROCM_USE_AITER=${VLLM_ROCM_USE_AITER:-1} VLLM_ROCM_USE_AITER_MOE=${VLLM_ROCM_USE_AITER_MOE:-0}
else
    # verl's batch-invariant process environment for SM90/SM100: cuBLAS reads its workspace settings at initialization.
    export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_USE_AOT_COMPILE=0
fi

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$TRAIN_FILE"
    data.val_files="$VAL_FILE"
    data.train_batch_size=${train_batch_size}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.seed=${seed}
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.use_fused_kernels=False
)

ACTOR=(
    actor@actor_rollout_ref.actor=mlite_actor
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_token_len_per_gpu}
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.engine.impl=${ENGINE_IMPL}
    +actor_rollout_ref.actor.engine.impl_cfg.optimizer=${OPTIMIZER}
    actor_rollout_ref.actor.engine.param_offload=${offload}
    actor_rollout_ref.actor.engine.optimizer_offload=${offload}
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=${offload}
)

# the reference model runs the actor's implementation, forward only
REF=(
    ref@actor_rollout_ref.ref=mlite_ref
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}
    actor_rollout_ref.rollout.max_num_seqs=${rollout_max_num_seqs}
    actor_rollout_ref.rollout.n=${rollout_n}
    actor_rollout_ref.rollout.calculate_log_probs=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu}
)

TRAINER=(
    critic.enable=False
    trainer.logger='["console"]'
    trainer.project_name=${project_name}
    trainer.experiment_name=${experiment_name}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${save_freq}
    trainer.test_freq=${test_freq}
    trainer.val_before_train=False
    trainer.total_epochs=1
    trainer.total_training_steps=${total_training_steps}
)

EXTRA=(
    hydra.searchpath=[pkg://verl_mlite.config]
)

########################### launch ###########################
python3 -m verl.trainer.main_ppo \
    "${EXTRA[@]}" \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "$@"
