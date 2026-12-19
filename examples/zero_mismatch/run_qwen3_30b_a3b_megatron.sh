#!/usr/bin/env bash
# GRPO | Qwen3-30B-A3B (MoE) | DAPO-Math-17k | Megatron training | zero-mismatch log-probs (vLLM batch invariant)
#
# The rollout runs vLLM batch invariant (VLLM_BATCH_INVARIANT=1, Triton attention). With ZERO_MISMATCH=1 the actor
# computes its log-probs (old, reference and the update's forward) with the same kernels through
# verl.workers.engine.megatron.zero_mismatch, so they equal the rollout's bit for bit and
# training/rollout_logprobs_mismatch_count is 0 at every step; ZERO_MISMATCH=0 runs the same job on Megatron's own
# forward, as the baseline. Data parallel only: the actor at tensor / pipeline / expert parallel size 1, the rollout at
# tensor parallel size 1. See docs/advance/megatron_zero_mismatch.md.

set -xeuo pipefail
export CUDA_DEVICE_MAX_CONNECTIONS=1

########################### user-adjustable ###########################
ZERO_MISMATCH=${ZERO_MISMATCH:-1}

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-30B-A3B}
TRAIN_FILE=${TRAIN_FILE:-$HOME/data/dapo-math-17k/train.parquet}
# only read when TEST_FREQ > 0
VAL_FILE=${VAL_FILE:-$TRAIN_FILE}
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

train_batch_size=${TRAIN_BATCH_SIZE:-64}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-32}
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-8192}
max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU:-20480}

actor_lr=${ACTOR_LR:-1e-6}
kl_loss_coef=${KL_LOSS_COEF:-0.001}

# offload parameters and optimizer state while the rollout runs
offload=${OFFLOAD:-True}
# keep the whole optimizer on the CPU: Adam's FP32 state for 30B does not fit next to training on one GPU's share
optimizer_cpu_offload=${OPTIMIZER_CPU_OFFLOAD:-True}

rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.4}
rollout_max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-256}
rollout_n=${ROLLOUT_N:-8}

total_epochs=${TOTAL_EPOCHS:-1}
total_training_steps=${TOTAL_TRAINING_STEPS:-null}
save_freq=${SAVE_FREQ:--1}
test_freq=${TEST_FREQ:--1}
seed=${SEED:-1}

project_name=${PROJECT_NAME:-verl_grpo_dapo_zero_mismatch}
experiment_name=${EXPERIMENT_NAME:-qwen3_30b_a3b_megatron_zero_mismatch_${ZERO_MISMATCH}}
########################### end user-adjustable ###########################

# vLLM reads VLLM_BATCH_INVARIANT once, at import, in every process (rollout and trainer). On ROCm, vLLM pads the
# experts' weights at load, a layout the direct weight reload of verl's sync does not restore, so the Triton MoE that
# batch invariance selects would read misplaced weights after the first sync: keep the padding off. Values already
# exported take precedence.
export VLLM_BATCH_INVARIANT=1
ROCM_ARGS=()
if [ "$(python3 -c 'import torch; print(int(torch.version.hip is not None))')" = 1 ]; then
    export VLLM_ROCM_USE_AITER=${VLLM_ROCM_USE_AITER:-1} VLLM_ROCM_USE_AITER_MOE=${VLLM_ROCM_USE_AITER_MOE:-1}
    export VLLM_ROCM_MOE_PADDING=${VLLM_ROCM_MOE_PADDING:-0}
    # the uv extras in uv.lock are CUDA builds
    VERL_USE_UV=${VERL_USE_UV:-0}
    # Megatron asserts that attention_backend agrees with NVTE_FLASH_ATTN / NVTE_FUSED_ATTN (0 / 1 in ROCm images)
    ROCM_ARGS=(++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=fused)
fi

ZERO_MISMATCH_ARGS=()
if [ "${ZERO_MISMATCH}" = 1 ]; then
    ZERO_MISMATCH_ARGS=(actor_rollout_ref.model.external_lib=verl.workers.engine.megatron.zero_mismatch.enable)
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
)

TF=actor_rollout_ref.actor.megatron.override_transformer_config
OPTIM=+actor_rollout_ref.actor.optim.override_optimizer_config
ACTOR=(
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_token_len_per_gpu}
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=1
    actor_rollout_ref.actor.megatron.param_offload=${offload}
    actor_rollout_ref.actor.megatron.optimizer_offload=${offload}
    ${OPTIM}.optimizer_cpu_offload=${optimizer_cpu_offload}
    ${OPTIM}.overlap_cpu_optimizer_d2h_h2d=${optimizer_cpu_offload}
    ${OPTIM}.use_precision_aware_optimizer=${optimizer_cpu_offload}
    ${OPTIM}.optimizer_offload_fraction=1.0
    ++${TF}.recompute_granularity=full
    ++${TF}.recompute_method=uniform
    ++${TF}.recompute_num_layers=1
    ++${TF}.moe_grouped_gemm=True
    ++${TF}.moe_token_dispatcher_type=alltoall
    ++${TF}.moe_router_dtype=fp32
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}
    actor_rollout_ref.rollout.max_num_seqs=${rollout_max_num_seqs}
    actor_rollout_ref.rollout.n=${rollout_n}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu}
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu}
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=1
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=1
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=1
    actor_rollout_ref.ref.megatron.param_offload=${offload}
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger='["console","wandb"]'
    trainer.project_name=${project_name}
    trainer.experiment_name=${experiment_name}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${save_freq}
    trainer.test_freq=${test_freq}
    trainer.val_before_train=False
    trainer.total_epochs=${total_epochs}
    trainer.total_training_steps=${total_training_steps}
)

EXTRA=(
    model_engine=megatron
)

########################### launch ###########################
# uv (set VERL_USE_UV=0 for system python): GPU vllm × megatron run the driver and every Ray worker
# (runtime_env.py_executable) through `uv run` on the matching extras of the committed uv.lock. Run from the verl repo
# root.
LAUNCH=(python3)
RAY=(ray_kwargs.ray_init.runtime_env.py_executable=null)
if [ "${VERL_USE_UV:-1}" != 0 ] && [ "${DEVICE:-gpu}" = gpu ]; then
    LAUNCH=(uv run --frozen --all-packages --extra vllm --extra megatron python3)
    RAY=(ray_kwargs.ray_init.runtime_env.py_executable="uv -v run --frozen --all-packages --extra vllm --extra megatron")
fi
"${LAUNCH[@]}" -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${ROCM_ARGS[@]}" \
    "${ZERO_MISMATCH_ARGS[@]}" \
    "${EXTRA[@]}" \
    "${RAY[@]}" \
    "$@"
