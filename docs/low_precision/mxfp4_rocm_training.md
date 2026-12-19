# W4A4 MXFP4 MoE Training and Rollout on AMD gfx950

Last updated: 12/19/2026

This recipe runs the routed experts of an MoE model in real MXFP4 on both sides: the trainer's expert GEMMs take
MXFP4 weights and MXFP4 activations (W4A4), and the vLLM rollout serves the same experts on AITER's a4w4 fused MoE.
Parameters stay BF16; attention, routers, norms, embeddings and the LM head run in BF16.

For MXFP4 rollout with BF16 training (optionally with QAT), see [MXFP4 MoE QAT](mxfp4_qat.md); for NVFP4 training
on Blackwell, see [NVFP4 RL on Blackwell](nvfp4.md).

## Requirements

- AMD Instinct MI350 / MI355 (gfx950) GPUs
- Primus-Turbo with its MXFP4 grouped GEMMs (as in `rocm/primus:v26.10`), verl's MXFP4 TileLang kernels, and the
  vLLM / AITER versions of `docker/rocm/Dockerfile.rocm103-mxfp4`
- Megatron backend with grouped-GEMM experts (`moe_grouped_gemm=True`), SwiGLU experts without biases, expert
  tensor parallelism 1, dtype BF16, no ModelOpt QAT; vLLM rollout with `VLLM_ROCM_USE_AITER=1
  VLLM_ROCM_USE_AITER_MOE=1`

## Configuration

```yaml
actor_rollout_ref:
  actor:
    megatron:
      override_transformer_config:
        fp4: e2m1
        fp4_recipe: mxfp4
        fp4_backward: dequantized   # or mxfp4
  rollout:
    quantization:
      moe: MXFP4
      moe_activation: mxfp4         # MXFP4 expert inputs (W4A4)
```

- `fp4`, `fp4_recipe` and `fp4_backward` select verl's implementation and are not passed to Megatron-Core. Every
  routed expert of the model is converted; the trainer rejects a rollout that does not serve all of them in W4A4.
- `fp4_backward: dequantized` (the default) runs the backward GEMMs in BF16 on the dequantized forward operands.
  `fp4_backward: mxfp4` runs them in MXFP4: dgrad on the output gradient and the weight quantized along the output
  features, wgrad on the output gradient and the input quantized along each expert's tokens, both after a
  deterministic 16-point Hadamard transform that cancels in the contraction. Stochastic rounding is off.
- The experts keep their MXFP4 operands for the backward rather than the BF16 activation, so the `moe_act`
  selective recompute does not apply to them; `core_attn` and full recompute work as usual.

## Numerics

The trainer computes what AITER's a4w4 fused MoE computes, so the rollout and the forward passes in training agree:

- weights and activations are quantized in 1x32 blocks with E8M0 scale `ceil_pow2(amax / 6)` and elements rounded
  to nearest even, by verl's `fp4_quant`, the kernel that exports the rollout weights;
- the gate/up GEMM accumulates in FP32 and `silu(gate) * up` is taken on the FP32 result before it is rounded to
  BF16 and quantized; the down GEMM accumulates in FP32 and the router probability scales its FP32 result.

With one expert per token the trainer's MoE output is bit-identical to AITER's; with several, the two differ only by
the rounding of AITER's top-k sum (`tests/utils/real_mxfp4/test_mxfp4_grouped_mlp_on_gpu.py`).

## Example

[`examples/real_mxfp4/run_qwen3_30b_a3b_megatron.sh`](https://github.com/verl-project/verl/blob/main/examples/real_mxfp4/run_qwen3_30b_a3b_megatron.sh)
runs GRPO on Qwen3-30B-A3B with DAPO-Math-17k on one 4-GPU node, with the defaults of the ROCm MXFP4 example;
`PRECISION=bf16` is the BF16 baseline and `FP4_BACKWARD` picks the backward. The reference model runs the same
W4A4 forward as the actor.

```bash
MODEL_PATH=/models/Qwen3-30B-A3B TRAIN_FILE=/data/dapo-math-17k.parquet \
PRECISION=real_mxfp4 FP4_BACKWARD=dequantized \
  bash examples/real_mxfp4/run_qwen3_30b_a3b_megatron.sh
```
