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
"""Training operators whose forward is the vLLM rollout's batch-invariant kernel.

Each operator's forward calls, as a plain function, the kernel vLLM runs for the same step under
``VLLM_BATCH_INVARIANT=1``, so its output is bitwise equal to the rollout's whatever the batch composition. The
backward differentiates a PyTorch reference of the same math (the ``*_reference`` functions) with autograd, or is the
reference's gradient in closed form (linear, rotary embedding, MoE, log-probs). Zero mismatch constrains forward
log-probs only: the backward is neither batch invariant nor bitwise equal to any other implementation.

Operators keep their inputs for the backward, not their outputs, except where noted. vLLM's fused add + RMSNorm and
rotary embedding write in place, so they run on copies: autograd may still hold the originals.

vLLM reads ``VLLM_BATCH_INVARIANT`` once, at import, and its MoE and attention kernels only take their
batch-invariant configurations under it, so it must be set before vLLM is first imported in the process.
"""

import functools
from types import SimpleNamespace

import torch
import torch.nn.functional as F

# Block size of the paged KV cache built for the attention kernel, which walks the keys in tiles of its own size: the
# result does not depend on this value.
KV_BLOCK_SIZE = 64


def _upcast(x: torch.Tensor) -> torch.Tensor:
    """float32 for 16-bit tensors; float32 and float64 (the gradient tests' oracle) are kept."""
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


# ----------------------------------------------------------------------------------------------------------------------
# vLLM kernels (imported on first use)


def _vllm_linear(x, weight):
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, weight)


def _vllm_rms_norm(x, weight, eps):
    from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

    return rms_norm_batch_invariant(x, weight, eps)


def _vllm_add_rms_norm_(x, residual, weight, eps):
    """In place: residual <- x + residual, then x <- RMSNorm(residual) * weight."""
    from vllm import _custom_ops

    _custom_ops.fused_add_rms_norm(x, residual, weight, eps)


def _vllm_rotary_embedding_(positions, q, k, head_size, cos_sin_cache):
    """In place, NeoX style."""
    from vllm import _custom_ops

    _custom_ops.rotary_embedding(positions, q, k, head_size, cos_sin_cache, True)


def _vllm_attention(q, k, v, cu_seqlens, seq_lens, softmax_scale):
    """Causal attention of packed sequences through vLLM's Triton unified attention, whose keys and values come from a
    paged cache: the cache is built here for the whole micro-batch, one sequence after another."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    bs = KV_BLOCK_SIZE
    device = q.device
    num_kv_heads, head_size = k.shape[1], k.shape[2]
    lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    num_blocks = (lens + bs - 1) // bs
    first_block = torch.cumsum(num_blocks, 0) - num_blocks
    seq_of_token = torch.repeat_interleave(torch.arange(len(seq_lens), device=device), lens.long())
    slot = first_block[seq_of_token] * bs + torch.arange(q.shape[0], device=device) - cu_seqlens[seq_of_token]
    total_blocks = int(num_blocks.sum())
    k_cache = k.new_zeros(total_blocks, bs, num_kv_heads, head_size)
    v_cache = torch.zeros_like(k_cache)
    k_cache.view(-1, num_kv_heads, head_size).index_copy_(0, slot.long(), k)
    v_cache.view(-1, num_kv_heads, head_size).index_copy_(0, slot.long(), v)
    columns = torch.arange(int(num_blocks.max()), dtype=torch.int32, device=device)
    block_table = torch.where(columns < num_blocks[:, None], first_block[:, None] + columns, 0).to(torch.int32)
    out = torch.empty_like(q)
    descale = torch.ones((), dtype=torch.float32, device=device).expand(len(seq_lens), num_kv_heads)
    max_seqlen = max(seq_lens)
    unified_attention(
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        cu_seqlens_q=cu_seqlens,
        max_seqlen_q=max_seqlen,
        seqused_k=lens,
        max_seqlen_k=max_seqlen,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0,
        q_descale=None,
        k_descale=descale,
        v_descale=descale,
    )
    return out


def _vllm_topk_softmax(router_logits, top_k):
    """Top-k experts and their softmax weights renormalized over the top k (float32)."""
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

    weights, ids, _ = fused_topk(router_logits, router_logits, top_k, renormalize=True)
    return weights, ids


def _vllm_fused_experts(x, w1, w2, topk_weights, topk_ids):
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    return fused_experts(x, w1, w2, topk_weights, topk_ids)


def _vllm_token_logprobs(logits, targets):
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    return compute_token_logprobs(logits, targets[:, None])[:, 0]


# ----------------------------------------------------------------------------------------------------------------------
# PyTorch references: the backward differentiates these; the gradient tests evaluate them in float64.


def rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dimension, computed in float32 (or float64), returned in ``x.dtype``."""
    xf = _upcast(x)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.to(xf.dtype)
    return y.to(x.dtype)


def rotary_embedding_reference(
    x: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, head_size: int, inverse: bool = False
) -> torch.Tensor:
    """NeoX-style rotary embedding of ``x`` [T, heads * head_size] with vLLM's table [max_position, head_size] (cos
    then sin). ``inverse`` rotates the other way, which is the transpose: the backward of the forward rotation."""
    xf = _upcast(x).reshape(x.shape[0], -1, head_size)
    cos, sin = cos_sin_cache[positions].to(xf.dtype).unsqueeze(1).chunk(2, dim=-1)
    if inverse:
        sin = -sin
    x1, x2 = xf.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).reshape(x.shape).to(x.dtype)


@functools.cache
def _flash_attn_varlen_func():
    """AITER's varlen flash attention on ROCm (its gfx950 kernels are the ones Megatron's fused attention runs, while
    flash-attn's backward is many times slower there), else flash-attn's, else None."""
    if torch.version.hip:
        try:
            from aiter import flash_attn_varlen_func

            # AITER keeps the log-sum-exp for its backward only when asked to return it
            return functools.partial(flash_attn_varlen_func, return_lse=True)
        except ImportError:
            pass
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError:
        return None
    return flash_attn_varlen_func


def attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int, softmax_scale: float
) -> torch.Tensor:
    """Causal grouped-query attention of packed sequences: q [T, Hq, D], k and v [T, Hkv, D], ``cu_seqlens`` the
    sequence offsets. 16-bit tensors on an accelerator go through a varlen flash attention kernel when one is installed,
    everything else through ``scaled_dot_product_attention`` one sequence at a time."""
    flash = _flash_attn_varlen_func() if q.device.type != "cpu" and q.dtype in (torch.float16, torch.bfloat16) else None
    if flash is not None:
        out = flash(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=0.0,
            softmax_scale=softmax_scale,
            causal=True,
        )
        return out[0] if isinstance(out, tuple) else out
    groups = q.shape[1] // k.shape[1]
    offsets = cu_seqlens.tolist()
    out = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        qs = q[start:end].transpose(0, 1)
        ks = k[start:end].transpose(0, 1).repeat_interleave(groups, dim=0)
        vs = v[start:end].transpose(0, 1).repeat_interleave(groups, dim=0)
        out.append(F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=softmax_scale).transpose(0, 1))
    return torch.cat(out)


def topk_softmax_reference(router_logits: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """Routing weights of the chosen experts: the softmax over all experts renormalized over the chosen ones, which is
    the softmax over the chosen logits."""
    return torch.softmax(_upcast(router_logits).gather(1, topk_ids.long()), dim=-1)


def fused_moe_reference(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: list[torch.Tensor] | tuple[torch.Tensor, ...],
    w2: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Routed experts: ``out[t] = sum_k topk_weights[t, k] * w2[e] @ silu_and_mul(w1[e] @ x[t])`` with
    ``e = topk_ids[t, k]``. ``w1[e]`` [2 I, H] holds the gate rows, then the up rows; ``w2[e]`` is [H, I]. The expert
    matmuls run in the input dtype (16-bit inputs accumulate in float32), the activation and the weighted sum in
    float32. :func:`fused_moe_backward` is its gradient."""
    num_tokens, top_k = topk_ids.shape
    acc = _upcast(x).dtype
    flat = topk_ids.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    token = order // top_k
    counts = torch.bincount(flat, minlength=len(w1))
    outputs = []
    for e, xe in enumerate(x[token].split(counts.tolist())):
        gate, up = (xe @ w1[e].t()).chunk(2, dim=-1)
        act = (F.silu(_upcast(gate)) * _upcast(up)).to(x.dtype)
        outputs.append(act @ w2[e].t())
    weighted = _upcast(torch.cat(outputs)) * topk_weights.reshape(-1)[order].to(acc).unsqueeze(1)
    return x.new_zeros(num_tokens, x.shape[1], dtype=acc).index_add(0, token, weighted).to(x.dtype)


@functools.cache
def _primus_turbo() -> SimpleNamespace | None:
    """Primus-Turbo's BF16 grouped GEMMs (Triton backend) and fused SwiGLU-with-probabilities kernels, which ROCm
    training images ship, or None."""
    if not torch.version.hip:
        return None
    try:
        from primus_turbo.pytorch.core.backend import BackendType
        from primus_turbo.pytorch.kernels.activation.swiglu_impl import swiglu_bwd_with_probs, swiglu_fwd_with_probs
        from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
            grouped_gemm_impl,
            grouped_gemm_variable_k_impl,
        )
    except ImportError:
        return None
    backend = BackendType.TRITON.value
    return SimpleNamespace(
        matmul=lambda a, w, lens, offsets, transpose_w: grouped_gemm_impl(
            a, w, lens, offsets, False, transpose_w, None, backend
        ),
        weight_grad=lambda a, b, lens, offsets: grouped_gemm_variable_k_impl(
            a, b, lens, offsets, True, False, False, None, backend
        ),
        swiglu=swiglu_fwd_with_probs,
        swiglu_backward=swiglu_bwd_with_probs,
    )


def expert_matmul_backend(x: torch.Tensor) -> str:
    """How the MoE backward runs the experts over the rows of ``x``'s dtype and device: ``"primus_turbo"`` (BF16 on
    ROCm, when installed: on gfx950 its grouped GEMM takes half the time of ``torch._grouped_mm``, which ROCm runs one
    group at a time, and it fuses the SwiGLU), ``"torch"`` (``torch._grouped_mm``, BF16 on other accelerators) or
    ``"loop"`` (one matmul per expert: float32 and float64, CPU)."""
    if x.device.type == "cpu" or x.dtype != torch.bfloat16:
        return "loop"
    if _primus_turbo() is not None:
        return "primus_turbo"
    return "torch" if hasattr(torch, "_grouped_mm") else "loop"


class ExpertGroups:
    """Rows sorted by expert, ``counts[e]`` of them for expert ``e``, and the experts' computations over them."""

    def __init__(self, counts: torch.Tensor, backend: str):
        self.backend = backend
        if backend == "primus_turbo":
            self.lens = counts.to(torch.int64)
            self.offsets = F.pad(torch.cumsum(self.lens, 0), (1, 0))
        elif backend == "torch":
            self.ends = torch.cumsum(counts, 0, dtype=torch.int32)
        else:
            self.sizes = counts.tolist()

    def matmul(self, a: torch.Tensor, w: torch.Tensor, transpose_w: bool) -> torch.Tensor:
        """``out[rows of e] = a[rows of e] @ (w[e].T if transpose_w else w[e])``; ``w`` stacks the experts' weights."""
        if self.backend == "primus_turbo":
            return _primus_turbo().matmul(a, w, self.lens, self.offsets, transpose_w)
        if self.backend == "torch":
            return torch._grouped_mm(a, w.transpose(1, 2) if transpose_w else w, offs=self.ends)
        return torch.cat([ae @ (w[e].t() if transpose_w else w[e]) for e, ae in enumerate(a.split(self.sizes))])

    def weight_grad(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``out[e] = a[rows of e].T @ b[rows of e]``, zero for an expert without rows."""
        if self.backend == "primus_turbo":
            return _primus_turbo().weight_grad(a, b, self.lens, self.offsets)
        if self.backend == "torch":
            return torch._grouped_mm(a.t(), b, offs=self.ends)
        return torch.stack([ae.t() @ be for ae, be in zip(a.split(self.sizes), b.split(self.sizes), strict=True)])

    def weighted_swiglu(self, h: torch.Tensor, row_weight: torch.Tensor) -> torch.Tensor:
        """``silu(gate) * up * row_weight`` of every row of ``h`` (gate columns, then up), in ``h``'s dtype."""
        if self.backend == "primus_turbo":
            return _primus_turbo().swiglu(h, row_weight)
        gate, up = _upcast(h).chunk(2, dim=-1)
        return (F.silu(gate) * up * row_weight.unsqueeze(1)).to(h.dtype)

    def weighted_swiglu_backward(
        self, grad: torch.Tensor, h: torch.Tensor, row_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gradients of :meth:`weighted_swiglu` for ``grad``: ``h``'s (in its dtype) and ``row_weight``'s."""
        if self.backend == "primus_turbo":
            return _primus_turbo().swiglu_backward(grad, h, row_weight)
        gate, up = _upcast(h).chunk(2, dim=-1)
        sig = torch.sigmoid(gate)
        silu = gate * sig
        g = _upcast(grad)
        grad_row_weight = (g * silu * up).sum(-1)
        g = g * row_weight.unsqueeze(1)
        dh = torch.cat([g * up * sig * (1 + gate * (1 - sig)), g * silu], dim=-1)
        return dh.to(h.dtype), grad_row_weight


def fused_moe_backward(
    grad: torch.Tensor,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: list[torch.Tensor] | tuple[torch.Tensor, ...],
    w2: list[torch.Tensor] | tuple[torch.Tensor, ...],
    need_weight_grads: bool = True,
    stack=torch.stack,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Gradients of :func:`fused_moe_reference` for the upstream gradient ``grad``, in closed form: x, topk_weights,
    then the stacked w1 and w2 gradients (zero for an expert without tokens; None unless ``need_weight_grads``).
    ``stack`` gives the stacked weights the forward ran on (see :func:`fused_moe`); the weight gradients are those of
    the stacked weights, passed straight through to the per-expert ones.

    The routing weight scales each row before the down projection, so the gate/up projection is recomputed and the
    down projection is not. The activation and the sums over a token's experts run in float32 for 16-bit inputs; the
    matmuls and the activation on :func:`expert_matmul_backend`."""
    num_tokens, top_k = topk_ids.shape
    acc = _upcast(x).dtype
    flat = topk_ids.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    groups = ExpertGroups(torch.bincount(flat, minlength=len(w1)), expert_matmul_backend(x))
    w1s, w2s = stack(tuple(w1)), stack(tuple(w2))
    xs = x[order // top_k]
    h = groups.matmul(xs, w1s, transpose_w=True)
    row_weight = topk_weights.reshape(-1)[order].to(acc)
    g = grad[order // top_k].to(x.dtype)
    dw2 = groups.weight_grad(g, groups.weighted_swiglu(h, row_weight)) if need_weight_grads else None
    dh, grad_rows = groups.weighted_swiglu_backward(groups.matmul(g, w2s, transpose_w=False), h, row_weight)
    dw1 = groups.weight_grad(dh, xs) if need_weight_grads else None
    # every token has top_k rows: sum them in the token's order rather than scatter-adding
    unsort = torch.empty_like(order)
    unsort[order] = torch.arange(len(order), device=order.device)
    dx = groups.matmul(dh, w1s, transpose_w=False)[unsort].view(num_tokens, top_k, -1).sum(1, dtype=acc)
    return dx.to(x.dtype), grad_rows[unsort].view(num_tokens, top_k).to(topk_weights.dtype), dw1, dw2


def token_logprobs_reference(
    hidden: torch.Tensor, lm_head: torch.Tensor, targets: torch.Tensor, vocab_size: int | None = None
) -> torch.Tensor:
    """log_softmax(hidden @ lm_head.T)[targets] with the logits from column ``vocab_size`` on masked to -inf."""
    logits = _upcast(hidden) @ lm_head.to(_upcast(hidden).dtype).t()
    if vocab_size is not None and vocab_size < logits.shape[1]:
        keep = torch.arange(logits.shape[1], device=logits.device) < vocab_size
        logits = logits.masked_fill(~keep, float("-inf"))
    return torch.log_softmax(logits, dim=-1).gather(1, targets.long()[:, None]).squeeze(1)


def _reference_vjp(reference, inputs, needs_input_grad, grad_outputs):
    """Gradients, for the inputs that need one, of ``reference(*inputs)`` recomputed under autograd."""
    with torch.enable_grad():
        leaves = [x.detach().requires_grad_() if need else x for x, need in zip(inputs, needs_input_grad, strict=True)]
        outputs = reference(*leaves)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    pairs = [(o, g) for o, g in zip(outputs, grad_outputs, strict=True) if g is not None and o.requires_grad]
    wrt = [x for x, need in zip(leaves, needs_input_grad, strict=True) if need]
    if not pairs or not wrt:
        return tuple(None for _ in inputs)
    grads = iter(torch.autograd.grad([o for o, _ in pairs], wrt, [g for _, g in pairs], allow_unused=True))
    return tuple(next(grads) if need else None for need in needs_input_grad)


# ----------------------------------------------------------------------------------------------------------------------
# Operators


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return _vllm_linear(x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.reshape(-1, grad.shape[-1])
        dx = (grad @ weight).view(x.shape) if ctx.needs_input_grad[0] else None
        dw = grad.t() @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
        return dx, dw


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        ctx.eps = eps
        ctx.save_for_backward(x, weight)
        return _vllm_rms_norm(x, weight, eps)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx, dw = _reference_vjp(
            lambda x, w: rms_norm_reference(x, w, ctx.eps), (x, weight), ctx.needs_input_grad[:2], (grad,)
        )
        return dx, dw, None


class _AddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        out, residual_out = x.clone(), residual.clone()
        _vllm_add_rms_norm_(out, residual_out, weight, eps)
        ctx.eps = eps
        # the backward needs the sum only, which is the second output
        ctx.save_for_backward(residual_out, weight)
        return out, residual_out

    @staticmethod
    def backward(ctx, grad_out, grad_residual):
        residual_out, weight = ctx.saved_tensors
        need_sum = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        dsum, dw = _reference_vjp(
            lambda r, w: rms_norm_reference(r, w, ctx.eps),
            (residual_out, weight),
            (need_sum, ctx.needs_input_grad[2]),
            (grad_out,),
        )
        if grad_residual is not None and need_sum:
            dsum = grad_residual if dsum is None else dsum + grad_residual
        return dsum, dsum, dw, None


class _RotaryEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, positions, cos_sin_cache, head_size):
        q_out = q.clone(memory_format=torch.contiguous_format)
        k_out = k.clone(memory_format=torch.contiguous_format)
        _vllm_rotary_embedding_(positions, q_out, k_out, head_size, cos_sin_cache)
        ctx.head_size = head_size
        ctx.save_for_backward(positions, cos_sin_cache)
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        positions, cos_sin_cache = ctx.saved_tensors

        def rotate_back(grad, need):
            if grad is None or not need:
                return None
            return rotary_embedding_reference(grad, positions, cos_sin_cache, ctx.head_size, inverse=True)

        return (
            rotate_back(grad_q, ctx.needs_input_grad[0]),
            rotate_back(grad_k, ctx.needs_input_grad[1]),
            None,
            None,
            None,
        )


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, seq_lens, softmax_scale):
        ctx.max_seqlen = max(seq_lens)
        ctx.softmax_scale = softmax_scale
        ctx.save_for_backward(q, k, v, cu_seqlens)
        return _vllm_attention(q, k, v, cu_seqlens, seq_lens, softmax_scale)

    @staticmethod
    def backward(ctx, grad):
        q, k, v, cu_seqlens = ctx.saved_tensors
        dq, dk, dv = _reference_vjp(
            lambda q, k, v: attention_reference(q, k, v, cu_seqlens, ctx.max_seqlen, ctx.softmax_scale),
            (q, k, v),
            ctx.needs_input_grad[:3],
            (grad,),
        )
        return dq, dk, dv, None, None, None


class _TopKSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, router_logits, top_k):
        weights, ids = _vllm_topk_softmax(router_logits, top_k)
        ctx.mark_non_differentiable(ids)
        ctx.save_for_backward(router_logits, ids)
        return weights, ids

    @staticmethod
    def backward(ctx, grad_weights, grad_ids):
        router_logits, ids = ctx.saved_tensors
        (dlogits,) = _reference_vjp(
            lambda logits: topk_softmax_reference(logits, ids),
            (router_logits,),
            ctx.needs_input_grad[:1],
            (grad_weights,),
        )
        return dlogits, None


class _FusedMoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, topk_weights, topk_ids, stack, *expert_weights):
        num_experts = len(expert_weights) // 2
        # the stacked weights only live for the kernel; the backward stacks the per-expert weights again
        w1 = stack(expert_weights[:num_experts])
        w2 = stack(expert_weights[num_experts:])
        out = _vllm_fused_experts(x, w1, w2, topk_weights, topk_ids)
        ctx.num_experts, ctx.stack = num_experts, stack
        ctx.save_for_backward(x, topk_weights, topk_ids, *expert_weights)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, topk_weights, topk_ids, *expert_weights = ctx.saved_tensors
        n = ctx.num_experts
        needs = ctx.needs_input_grad
        dx, dweights, dw1, dw2 = fused_moe_backward(
            grad, x, topk_weights, topk_ids, expert_weights[:n], expert_weights[n:], any(needs[4:]), ctx.stack
        )
        expert_grads = (None,) * (2 * n) if dw1 is None else (*dw1.unbind(), *dw2.unbind())
        return (
            dx if needs[0] else None,
            dweights if needs[1] else None,
            None,
            None,
            *(g if need else None for g, need in zip(expert_grads, needs[4:], strict=True)),
        )


class _TokenLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, lm_head, targets, vocab_size, calculate_entropy, chunk_rows):
        num_rows, vocab = hidden.shape[0], lm_head.shape[0]
        logprobs = hidden.new_empty(num_rows, dtype=torch.float32)
        entropy = hidden.new_empty(num_rows, dtype=torch.float32) if calculate_entropy else None
        for start in range(0, num_rows, chunk_rows):
            end = min(start + chunk_rows, num_rows)
            logits = _vllm_linear(hidden[start:end], lm_head)
            if vocab_size < vocab:
                logits[:, vocab_size:] = float("-inf")
            logprobs[start:end] = _vllm_token_logprobs(logits, targets[start:end])
            if entropy is not None:
                kept = logits[:, :vocab_size].float()
                entropy[start:end] = -(torch.softmax(kept, -1) * torch.log_softmax(kept, -1)).sum(-1)
        ctx.vocab_size, ctx.chunk_rows = vocab_size, chunk_rows
        ctx.save_for_backward(hidden, lm_head, targets)
        if entropy is None:
            return logprobs, None
        ctx.mark_non_differentiable(entropy)
        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs, grad_entropy):
        hidden, lm_head, targets = ctx.saved_tensors
        need_h, need_w = ctx.needs_input_grad[:2]
        if grad_logprobs is None or not (need_h or need_w):
            return None, None, None, None, None, None
        dh = torch.empty_like(hidden) if need_h else None
        dw = torch.zeros(lm_head.shape, dtype=torch.float32, device=lm_head.device) if need_w else None
        rows = torch.arange(min(ctx.chunk_rows, hidden.shape[0]), device=hidden.device)
        for start in range(0, hidden.shape[0], ctx.chunk_rows):
            end = min(start + ctx.chunk_rows, hidden.shape[0])
            h = hidden[start:end]
            g = grad_logprobs[start:end].float()
            logits = (h @ lm_head.t()).float()
            logits[:, ctx.vocab_size :] = float("-inf")
            # d log_softmax(z)[y] / dz = onehot(y) - softmax(z)
            dlogits = torch.softmax(logits, dim=-1).mul_(-g[:, None])
            dlogits[rows[: end - start], targets[start:end]] += g
            dlogits = dlogits.to(hidden.dtype)
            if need_h:
                dh[start:end] = dlogits @ lm_head
            if need_w:
                dw += (dlogits.t() @ h).float()
        return dh, None if dw is None else dw.to(lm_head.dtype), None, None, None, None


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` with vLLM's batch-invariant persistent matmul."""
    return _Linear.apply(x, weight)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dimension with vLLM's batch-invariant Triton kernel."""
    return _RMSNorm.apply(x, weight, eps)


def add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(RMSNorm(x + residual) * weight, x + residual)`` with vLLM's fused add + RMSNorm."""
    return _AddRMSNorm.apply(x, residual, weight, eps)


def rotary_embedding(
    q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor, head_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """NeoX-style rotary embedding of q [T, Hq * D] and k [T, Hkv * D] with vLLM's kernel and table."""
    return _RotaryEmbedding.apply(q, k, positions, cos_sin_cache, head_size)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: list[int],
    softmax_scale: float,
) -> torch.Tensor:
    """Causal attention of packed sequences (q [T, Hq, D], k and v [T, Hkv, D] contiguous, ``cu_seqlens`` int32
    offsets) with vLLM's Triton unified attention; the result does not depend on how the sequences are packed."""
    return _Attention.apply(q, k, v, cu_seqlens, seq_lens, softmax_scale)


def topk_softmax(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``top_k`` experts per token and their renormalized softmax weights (float32), through vLLM's router top-k
    (which takes AITER's ``topk_softmax`` when vLLM's AITER MoE is enabled, as in the rollout)."""
    return _TopKSoftmax.apply(router_logits, top_k)


def fused_moe(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: list[torch.Tensor],
    w2: list[torch.Tensor],
    stack=torch.stack,
) -> torch.Tensor:
    """Routed experts (see :func:`fused_moe_reference`) with vLLM's Triton fused MoE. ``w1``, ``w2`` are the
    per-expert weights; each gets its own gradient. ``stack`` maps a projection's per-expert weights to the stacked
    weights the experts run on: ``torch.stack``, or a fake quantization (quantize-dequantize) of them, whose gradient is
    then passed straight through."""
    return _FusedMoE.apply(x, topk_weights, topk_ids, stack, *w1, *w2)


def token_logprobs(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    calculate_entropy: bool = False,
    chunk_rows: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Log-probs (float32) of ``targets`` under the lm_head logits of ``hidden``, as vLLM's sampler computes them:
    BF16 logits from vLLM's batch-invariant matmul, columns from ``vocab_size`` on set to -inf, then vLLM's float32
    log-softmax. Rows are processed ``chunk_rows`` at a time in both directions, so the full logits never exist; the
    entropy (no gradient) is that of the same masked logits."""
    return _TokenLogprobs.apply(hidden, lm_head, targets, vocab_size, calculate_entropy, chunk_rows)
