# Zero-mismatch RL in the Megatron engine with vLLM's batch-invariant kernels

Last updated: 12/20/2026.

Under `VLLM_BATCH_INVARIANT=1`, vLLM computes every token with kernels whose results do not depend on the rest of
the batch. `verl.workers.engine.megatron.zero_mismatch` makes verl's Megatron engine compute its log-probs with the
same kernels, in the same order, on the Megatron-Core model's own parameters. The old and reference log-probs and the
actor update's forward are then bit-identical to the rollout's: `training/rollout_logprobs_mismatch_count` is 0 at
every step, and the first PPO micro-step's ratio is exactly 1.

The package has three layers:

- `ops.py`: one `torch.autograd.Function` per operator (linear, RMSNorm, fused add + RMSNorm, RoPE, attention, router
  top-k, fused MoE, lm_head + log-softmax). The forward is the kernel vLLM runs for that step; the backward is the
  gradient of a PyTorch reference of the same math. Zero mismatch constrains the forward only, so the backward is
  neither batch invariant nor bitwise equal to anything else.
- `qwen3_moe.py`: the Qwen3-MoE forward in vLLM's order over Megatron-Core's parameters (the QKV re-layout and the
  per-expert weights stay in the autograd graph, so gradients reach the parameters as with Megatron's forward;
  Megatron-Core's load-balancing loss is added the same way).
- `forward.py`, `enable.py`: importing `enable` replaces the engine's fused forward, which serves the forward-only
  passes and the update alike.

On ROCm the backward uses AITER's varlen flash attention and, when installed, Primus-Turbo's grouped GEMM and fused
SwiGLU for the experts; elsewhere `torch._grouped_mm`.

## Supported

- Qwen3-MoE (`Qwen3MoeForCausalLM`) with default RoPE; the Transformer Engine layer spec verl builds.
- Data parallel only: tensor, pipeline, context and expert parallel size 1 (the rollout at tensor parallel size 1).
- BF16. MXFP4 routed experts with weight QAT and BF16 expert inputs (`actor.megatron.qat.mode=mxfp4_w4a16` with
  `rollout.quantization.moe=MXFP4`, `moe_activation=bf16`): the experts then run on verl's MXFP4 fake quantization of
  their weights, which equals the rollout's dequantization of the exported MXFP4 weights bit for bit, with a
  straight-through gradient. The reference model stays BF16.
- Temperature 1; no entropy gradient (`entropy_coeff=0`), no distillation top-k, `overlap_param_gather` off.

Anything else raises `NotImplementedError` at the first forward instead of falling back to Megatron's forward.

## Turning it on

```bash
export VLLM_BATCH_INVARIANT=1   # every process: vLLM reads it once, at import
python3 -m verl.trainer.main_ppo ... \
    model_engine=megatron \
    actor_rollout_ref.model.external_lib=verl.workers.engine.megatron.zero_mismatch.enable \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
```

`examples/zero_mismatch/run_qwen3_30b_a3b_megatron.sh` sets these (`PRECISION=bf16` or `mxfp4_w4a16_qat`).

| Setting | Why |
| --- | --- |
| `VLLM_BATCH_INVARIANT=1` | The rollout's kernels give each token the same result in any batch; the trainer checks it is set. |
| `model.external_lib=...zero_mismatch.enable` | Every worker imports it, which installs the zero-mismatch forward. |
| `attention_backend=TRITON_ATTN` | The attention kernel the trainer calls. |
| Parallel sizes 1 | The forward reads whole parameters and runs no collectives. |

On ROCm, also:

- `VLLM_ROCM_MOE_PADDING=0`: vLLM pads the experts' weights at load, a layout its direct weight reload (verl's weight
  sync) does not restore, so the Triton MoE that batch invariance selects reads misplaced weights after the first sync.
- A vLLM whose router does not take AITER's `topk_gating` under `VLLM_BATCH_INVARIANT=1`: that kernel is not batch
  invariant, and vLLM uses it for batches of up to 4096 tokens.

## Checking it

`training/rollout_logprobs_mismatch_count` counts the response tokens whose rollout and trainer log-probs differ: it
is 0 at every step. With one mini-batch per step, `actor/ppo_kl` and `actor/old_logprobs_mismatch_count` are 0 too:
the update's forward equals the old log-prob forward. A nonzero rollout count at step 1 points to a kernel or
configuration difference (attention backend, MoE padding, router); one that starts later points to the weight sync.
