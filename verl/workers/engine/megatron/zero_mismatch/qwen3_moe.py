# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen3-MoE forward over a Megatron-Core ``GPTModel``'s own parameters, built from the zero mismatch operators.

The steps are those of vLLM's ``Qwen3MoeForCausalLM`` (layer structure, order of the fused residual adds, BF16
logits, float32 log-softmax), each through the operator in :mod:`.ops` that calls vLLM's kernel, so the log-probs are
bitwise equal to the rollout's. The weights are the MCore parameters themselves, read at every call: the QKV weight is
re-laid out from MCore's interleaved query groups to vLLM's [q | k | v] inside the autograd graph, and every expert gets
its own gradient, so the backward reaches the parameters (and MCore's DDP gradient hooks) as MCore's forward would.

Supported: tensor, pipeline, context and expert parallel size 1; the Transformer Engine layer spec verl builds (input
norm fused into ``linear_qkv``, grouped or sequential experts); the router of Qwen3-MoE (softmax top-k renormalized
over the top k, no shared experts). MCore's micro-batch load-balancing loss is reproduced, from the BF16 router logits,
so that training gets the same auxiliary gradient as with MCore's forward.

Quantization-aware training of the routed experts' weights in MXFP4 with BF16 inputs (``qat.mode=mxfp4_w4a16``, the
W4A16 rollout): the experts run on the weights fake-quantized as verl exports them to the rollout, whose MXFP4 experts
under ``VLLM_BATCH_INVARIANT=1`` dequantize them and run the same BF16 kernel, so the log-probs stay bitwise equal.
"""

import functools
import sys
import weakref

import torch
import torch.nn.functional as F

from . import ops

# verl's ModelOpt backend for MXFP4 weights (verl.workers.qat.modelopt), which quantizes as the rollout export does
_MXFP4_QAT_BACKEND = "verl_mxfp4"
_expert_stacks: "weakref.WeakKeyDictionary[torch.nn.Module, object]" = weakref.WeakKeyDictionary()


def _quantizers(module) -> dict:
    """ModelOpt's tensor quantizers (quantization-aware training) in ``module``, by name."""
    # QAT imports ModelOpt to insert them, so without the import there are none
    modelopt_nn = sys.modules.get("modelopt.torch.quantization.nn")
    if modelopt_nn is None:
        return {}
    return {name: m for name, m in module.named_modules() if isinstance(m, modelopt_nn.TensorQuantizer)}


def _quantizers_supported(model) -> bool:
    """Whether every enabled quantizer fake-quantizes a routed expert's weight with verl's MXFP4 backend."""
    return all(
        ".mlp.experts." in name
        and "weight_quantizer" in name
        and getattr(q, "backend", None) == _MXFP4_QAT_BACKEND
        and q.fake_quant
        for name, q in _quantizers(model).items()
        if q.is_enabled
    )


def expert_weight_stack(experts):
    """How a layer's experts stack their weights for :func:`ops.fused_moe`: ``torch.stack``, or, when
    quantization-aware training fake-quantizes them, verl's MXFP4 fake quantization
    (:func:`verl.workers.qat.kernel.fp4.fp4_grouped_fake_quant`: the QAT backend's, and the rollout export's
    quantization)."""
    stack = _expert_stacks.get(experts)
    if stack is None:
        enabled = [q.is_enabled for name, q in _quantizers(experts).items() if "weight_quantizer" in name]
        if not any(enabled):
            stack = torch.stack
        elif all(enabled):
            from verl.workers.qat.kernel.fp4 import fp4_grouped_fake_quant

            stack = fp4_grouped_fake_quant
        else:
            raise NotImplementedError(
                "zero mismatch forward needs all or none of a layer's expert weights fake-quantized"
            )
        _expert_stacks[experts] = stack
    return stack


def _unsupported(model) -> list[str]:
    from megatron.core import parallel_state as mpu

    c = model.config
    checks = {
        "tensor, pipeline, context and expert parallel size 1": (
            mpu.get_tensor_model_parallel_world_size(),
            mpu.get_pipeline_model_parallel_world_size(),
            mpu.get_context_parallel_world_size(),
            mpu.get_expert_model_parallel_world_size(),
        )
        == (1, 1, 1, 1),
        "an MoE MLP in every layer": all(hasattr(layer.mlp, "router") for layer in model.decoder.layers),
        "no shared experts": getattr(c, "moe_shared_expert_intermediate_size", None) is None,
        "softmax routing renormalized over the top k": c.moe_router_score_function == "softmax"
        and not c.moe_router_pre_softmax
        and c.moe_router_topk_scaling_factor is None
        and c.moe_router_num_groups is None,
        "no router z-loss, expert bias, capacity factor or input jitter": not c.moe_z_loss_coeff
        and not c.moe_router_enable_expert_bias
        and c.moe_expert_capacity_factor is None
        and c.moe_input_jitter_eps is None,
        "no load-balancing loss other than 'aux_loss'": all(
            model.decoder.layers[0].mlp.router.get_aux_loss_coeff(kind) == 0
            for kind in ("seq_aux_loss", "global_aux_loss")
        ),
        "no dropout": c.hidden_dropout == 0 and c.attention_dropout == 0,
        "separate embedding and output weights": not model.share_embeddings_and_output_weights,
        "per-micro-batch loss scaling (calculate_per_token_loss off)": not c.calculate_per_token_loss,
        "QK layernorm": c.qk_layernorm,
        "quantization-aware training only of the routed experts' weights in MXFP4 with BF16 inputs "
        "(qat.mode=mxfp4_w4a16)": _quantizers_supported(model),
    }
    return [name for name, ok in checks.items() if not ok]


def check_supported(model) -> None:
    """Raise ``NotImplementedError`` listing what ``model`` (an unwrapped ``GPTModel``) needs that is not supported."""
    missing = _unsupported(model)
    if missing:
        raise NotImplementedError(f"zero mismatch Qwen3-MoE forward requires: {'; '.join(missing)}")


@functools.cache
def _cos_sin_cache(device: torch.device, head_dim: int, max_position: int, base: float) -> torch.Tensor:
    """vLLM's default RoPE table (``RotaryEmbeddingBase._compute_cos_sin_cache``, then cast to BF16), computed on
    ``device`` as the rollout computes it on the device it builds the model on: host and device round a few entries
    differently."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float, device=device) / head_dim))
    freqs = torch.einsum("i,j -> ij", torch.arange(max_position, dtype=torch.float, device=device), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16)


def cos_sin_cache(hf_config, head_dim: int, device: torch.device) -> torch.Tensor:
    """The rollout's RoPE table for ``hf_config`` (default RoPE only)."""
    rope = getattr(hf_config, "rope_parameters", None) or {"rope_theta": hf_config.rope_theta}
    if rope.get("rope_type", "default") != "default" or rope.get("partial_rotary_factor", 1.0) != 1.0:
        raise NotImplementedError(f"zero mismatch forward supports the default full RoPE, not {rope}")
    return _cos_sin_cache(device, head_dim, hf_config.max_position_embeddings, float(rope["rope_theta"]))


def qkv_weight(weight: torch.Tensor, num_heads: int, num_kv_heads: int, head_dim: int) -> torch.Tensor:
    """MCore's fused QKV weight, whose rows go query group by query group (the group's query heads, its key head, its
    value head), in vLLM's order: all query heads, all key heads, all value heads. Rows are only moved."""
    per_group = num_heads // num_kv_heads
    w = weight.view(num_kv_heads, per_group + 2, head_dim, -1)
    return torch.cat(
        [
            w[:, :per_group].reshape(num_heads * head_dim, -1),
            w[:, per_group].reshape(num_kv_heads * head_dim, -1),
            w[:, per_group + 1].reshape(num_kv_heads * head_dim, -1),
        ]
    )


def expert_weights(experts, num_experts: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per-expert fc1 ([2 I, H], gate rows then up rows, as vLLM's w13) and fc2 ([H, I]) parameters of MCore's grouped
    (``weight<e>`` of Transformer Engine's GroupedLinear) or sequential experts."""
    if hasattr(experts, "linear_fc1"):
        return (
            [getattr(experts.linear_fc1, f"weight{e}") for e in range(num_experts)],
            [getattr(experts.linear_fc2, f"weight{e}") for e in range(num_experts)],
        )
    return [m.linear_fc1.weight for m in experts.local_experts], [m.linear_fc2.weight for m in experts.local_experts]


def _attach_load_balancing_loss(router, router_logits, topk_weights, topk_ids):
    """MCore's 'aux_loss' (Switch load balancing over the micro-batch), attached to the routing weights the way MCore's
    router attaches it to its probabilities: its gradient, scaled like the main loss's, joins in the backward."""
    coeff = router.get_aux_loss_coeff("aux_loss")
    if coeff == 0:
        return topk_weights
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler, switch_load_balancing_loss_func

    num_experts = router_logits.shape[1]
    aux_loss = switch_load_balancing_loss_func(
        probs=torch.softmax(router_logits, dim=-1, dtype=torch.float32),
        tokens_per_expert=torch.bincount(topk_ids.reshape(-1).long(), minlength=num_experts),
        total_num_tokens=router_logits.shape[0],
        topk=topk_ids.shape[1],
        num_experts=num_experts,
        moe_aux_loss_coeff=coeff,
        fused=router.config.moe_router_fusion,
    )
    return MoEAuxLossAutoScaler.apply(topk_weights, aux_loss)


def _decoder_layer(layer, h, residual, positions, cu_seqlens, seq_lens, cos_sin, with_aux_loss):
    c = layer.config
    attn, mlp = layer.self_attention, layer.mlp
    nq, nkv, hd, eps = c.num_attention_heads, c.num_query_groups, c.kv_channels, c.layernorm_epsilon
    T = h.shape[0]
    if residual is None:
        x, residual = ops.rms_norm(h, attn.linear_qkv.layer_norm_weight, eps), h
    else:
        x, residual = ops.add_rms_norm(h, residual, attn.linear_qkv.layer_norm_weight, eps)
    qkv = ops.linear(x, qkv_weight(attn.linear_qkv.weight, nq, nkv, hd))
    q, k, v = qkv.split([nq * hd, nkv * hd, nkv * hd], dim=-1)
    q = ops.rms_norm(q.reshape(T, nq, hd), attn.q_layernorm.weight, eps).reshape(T, nq * hd)
    k = ops.rms_norm(k.reshape(T, nkv, hd), attn.k_layernorm.weight, eps).reshape(T, nkv * hd)
    q, k = ops.rotary_embedding(q, k, positions, cos_sin, hd)
    o = ops.attention(
        q.view(T, nq, hd), k.view(T, nkv, hd), v.reshape(T, nkv, hd).contiguous(), cu_seqlens, seq_lens, hd**-0.5
    )
    x = ops.linear(o.view(T, nq * hd), attn.linear_proj.weight)
    x, residual = ops.add_rms_norm(x, residual, layer.pre_mlp_layernorm.weight, eps)
    router_logits = ops.linear(x, mlp.router.weight)
    topk_weights, topk_ids = ops.topk_softmax(router_logits, c.moe_router_topk)
    if with_aux_loss:
        topk_weights = _attach_load_balancing_loss(mlp.router, router_logits, topk_weights, topk_ids)
    fc1, fc2 = expert_weights(mlp.experts, c.num_moe_experts)
    return ops.fused_moe(x, topk_weights, topk_ids, fc1, fc2, expert_weight_stack(mlp.experts)), residual


def forward(
    model,
    hf_config,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: list[int],
    targets: torch.Tensor,
    vocab_size: int,
    calculate_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Log-probs (float32 [T]) of ``targets`` at every position of the packed sequences ``input_ids`` [T] (positions
    [T], ``cu_seqlens`` int32 offsets, ``seq_lens`` their differences), and the entropies if asked (no gradient).

    ``model`` is the unwrapped ``GPTModel``. Logits from column ``vocab_size`` on are masked as the rollout masks the
    tokenizer's out-of-vocabulary tail. With grad enabled in train mode, the backward accumulates into the parameters'
    gradients and MCore's load-balancing loss joins it."""
    c = model.config
    cos_sin = cos_sin_cache(hf_config, c.kv_channels, input_ids.device)
    with_aux_loss = model.training and torch.is_grad_enabled()
    h = F.embedding(input_ids, model.embedding.word_embeddings.weight)
    residual = None
    for layer in model.decoder.layers:
        h, residual = _decoder_layer(layer, h, residual, positions, cu_seqlens, seq_lens, cos_sin, with_aux_loss)
    h, _ = ops.add_rms_norm(h, residual, model.decoder.final_layernorm.weight, c.layernorm_epsilon)
    return ops.token_logprobs(h, model.output_layer.weight, targets, vocab_size, calculate_entropy)
