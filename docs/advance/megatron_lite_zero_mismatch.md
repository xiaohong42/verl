# Zero-mismatch RL with Megatron Lite's vLLM-aligned Qwen3-MoE

Last updated: 12/29/2026.

Under `VLLM_BATCH_INVARIANT=1`, vLLM computes every token with kernels whose results do not depend on the rest of the
batch. Megatron Lite (see [Megatron Agent Compose preview](megatron_lite_backend.rst)) has a second implementation of
`qwen3_moe`, `impl="vllm"`, whose forward calls those kernels, in the same order, on Megatron Lite's own parameters.
The old and reference log-probs and the actor update's forward are then bit-identical to the rollout's:
`training/rollout_logprobs_mismatch_count` is 0 at every step, and the first PPO micro-step's ratio is exactly 1.

verl needs no change. The model lives in Megatron-LM's `experimental/lite`, and verl reaches it through the `mlite`
engine backend that Megatron-LM ships in `experimental/lite/examples/verl` (`verl_mlite`):

- Each operator's forward is the kernel vLLM runs for that step: batch-invariant linear and RMSNorm, fused add +
  RMSNorm, NeoX rotary embedding, Triton unified attention over a paged KV cache built per micro-batch, `fused_topk`,
  Triton `fused_experts`, and the lm_head with vLLM's token log-prob kernel. The backward is a closed form or the
  gradient of a PyTorch reference of the same math; zero mismatch constrains the forward only.
- `impl="vllm"` keeps `impl="lite"`'s parameter names and shapes, so checkpoints, the weight export to the rollout and
  both optimizer paths are shared with the native implementation.
- verl's vLLM rollout never samples a token id at or past `len(tokenizer)`. The engine passes that size to the
  implementation as `impl_cfg.rollout_vocab_size`, and the trainer masks the same logits.

## What is supported

- Qwen3-MoE (`Qwen3MoeForCausalLM`) with default RoPE, BF16, text only.
- Data parallel only: tensor, pipeline, expert and context parallel size 1; the rollout at tensor parallel size 1.
- Megatron-Core's distributed optimizer (`dist_opt`) or Megatron Lite's FSDP2 wrapper (`fsdp2`).
- Rollout temperature 1, `top_k=-1`, `top_p=1`; no entropy gradient (`entropy_coeff=0`); no LoRA or QAT.

Anything else raises `NotImplementedError` when the model is built or at its first forward, instead of falling back to
another forward.

## Pinned stack

| Component | Version |
| --- | --- |
| verl | main `4323e8ec7a9c02b8bdf7a0d9e52aa475219272f6` with this example |
| Megatron-LM (Megatron Lite and `verl_mlite`) | NVIDIA/Megatron-LM `dev` `db4b0a081a39822d5b6749fd8dfe5b3e6205652a` with the 12 commits below |
| vLLM | `0ee82a2db97fe8dfd4cdf0c2d087757f8d7d94d9` (vllm-project/vllm#72541; v0.36.0rc0 + 63 commits) |
| AITER | `20732cb6ae0772cf3619d73458c77fc79b10b363` with ROCm/aiter#9335, #9336 and #9334 |
| Base image | `rocm/primus:v26.10` (ROCm 10.3) |

The versions are for AMD gfx950 GPUs. On NVIDIA GPUs the script exports verl's batch-invariant cuBLAS settings instead
of the ROCm ones; that path has not been validated.

## Preparing Megatron-LM and the data

`qwen3_moe` `impl="vllm"` and `verl_mlite` on verl main are 12 commits on top of Megatron-LM `dev`, not merged there yet:

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git && cd Megatron-LM
git checkout db4b0a081a39822d5b6749fd8dfe5b3e6205652a
git fetch https://github.com/xiaohong42/Megatron-LM.git zd1229-qwen3-mlite
git cherry-pick db4b0a081a39822d5b6749fd8dfe5b3e6205652a..FETCH_HEAD
```

Nothing has to be installed: the script puts the checkout on `PYTHONPATH`.

The official [DAPO-Math-17k](../data/dapo_math_variants.md) file repeats every prompt 100 times. It runs as it is, but
filtering its 1.8 million rows takes minutes at every start; keep the first row of each prompt:

```python
import pyarrow as pa
import pyarrow.parquet as pq

table = pq.read_table("dapo-math-17k.parquet")
seen, rows = set(), []
for i, prompt in enumerate(table.column("prompt").to_pylist()):
    key = tuple(message["content"] for message in prompt)
    if key not in seen:
        seen.add(key)
        rows.append(i)
pq.write_table(table.take(pa.array(rows)), "dapo-math-17k-dedup.parquet")  # 17,398 rows
```

## Running the example

```bash
MEGATRON_ROOT=/path/to/Megatron-LM MODEL_PATH=/path/to/Qwen3-30B-A3B \
TRAIN_FILE=/path/to/dapo-math-17k-dedup.parquet \
  bash examples/grpo_trainer/run_qwen3_30b_a3b_zero_mismatch_megatron_lite.sh
```

The script runs 4 steps of 64 prompts x 8 responses (up to 8192 tokens) on 4 GPUs; `SCALE=smoke` runs 3 steps of
16 prompts x 4 responses (up to 4096 tokens) on 2 GPUs, and `NGPUS_PER_NODE` sets another number of GPUs.
Parameters and optimizer states wait in host memory while the rollout runs: the 4-GPU run takes about 2.3 TB at its peak,
some 525 GB per GPU.
Parameters and optimizer states wait in host memory while the rollout runs: the 4-GPU run takes about 2.3 TB at its peak,
some 525 GB per GPU.
`ENGINE_IMPL=lite` runs the same job on the native implementation, and `OPTIMIZER=fsdp2` switches the optimizer path.
The Megatron Lite part is these settings:

| Setting | Why |
| --- | --- |
| `VLLM_BATCH_INVARIANT=1` in every process | The rollout's kernels give each token the same result in any batch. vLLM reads it once, at import, so the trainer, which calls the same kernels, needs it too; the model checks it is set. |
| `hydra.searchpath=[pkg://verl_mlite.config]`, `actor@actor_rollout_ref.actor=mlite_actor`, `ref@actor_rollout_ref.ref=mlite_ref` | The `mlite` engine backend for the actor and the reference model; the reference model follows the actor's `impl`. |
| `actor.engine.impl=vllm` | Megatron Lite's vLLM-aligned implementation. |
| `+actor.engine.impl_cfg.optimizer=dist_opt` or `fsdp2` | The optimizer path. |
| `+rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN` | The attention kernel the trainer calls. |
| Parallel sizes 1 | The forward reads whole parameters and runs no collectives. |
| `VERL_MLITE_SKIP_RUNTIME_PATCHES=1` | `verl_mlite`'s `sitecustomize` would otherwise patch verl, vLLM and Transformers at startup; this recipe needs none of those patches. |

On ROCm the script also sets `VLLM_ROCM_USE_AITER_MOE=0`: vLLM's `fused_topk` takes AITER's top-k, which is not batch
invariant, for batches of up to 4096 tokens. With the variable set, the rollout and the trainer both route with vLLM's
own top-k softmax.

## Checking the mismatch counts

Every step prints its metrics on one console line that starts with `step:`.
`training/rollout_logprobs_mismatch_count` counts the response tokens whose rollout and trainer FP32 log-probs differ;
with this setup it must be 0 at every step. The script takes one PPO mini-batch per step, so `actor/ppo_kl` and
`actor/old_logprobs_mismatch_count` must be 0 too: the update's forward equals the old log-prob forward. With more
mini-batches per step they are nonzero from the second one on, after the first parameter update.

A nonzero rollout count at step 1 points to a kernel or configuration difference (attention backend, router top-k,
vLLM's compilation config); one that starts later points to the weight sync.
