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

"""W4A4 MXFP4 routed-expert MLP on gfx950, numerically matched to AITER's fused MoE.

The forward computes what AITER's a4w4 ``fused_moe`` computes at inference, so
the rollout and the trainer see the same expert outputs:

1. the input and the gate/up weights are quantized to MXFP4 (1x32 groups, E8M0
   scale ``ceil_pow2(amax / 6)``, elements rounded to nearest even) by verl's
   ``fp4_quant``, which also exports the weights to the rollout;
2. the gate/up GEMM accumulates in FP32 and ``silu(gate) * up`` is taken on the
   FP32 result, then rounded to BF16;
3. that activation and the down weights are quantized the same way, the down
   GEMM accumulates in FP32 and the router probability scales its FP32 result.

The GEMMs are Primus-Turbo's MXFP4 grouped GEMMs. The backward is selected per
run:

* ``dequantized``: BF16 grouped GEMMs on the dequantized forward operands.
* ``mxfp4``: MXFP4 grouped GEMMs. dgrad takes the output gradient and the weight
  quantized along the output features; wgrad takes the output gradient and the
  input quantized along each expert's tokens, both after Primus-Turbo's
  deterministic 16-point Hadamard transform, which cancels in the contraction.
  Stochastic rounding is off.
"""

import functools
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from verl.workers.qat.kernel.fp4 import fp4_quant

BACKWARD_MODES = ("dequantized", "mxfp4")

__all__ = ["BACKWARD_MODES", "mxfp4_grouped_mlp"]


@functools.cache
def _primus_turbo() -> SimpleNamespace:
    import primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_fp4_impl as fp4_gemm
    import primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl as bf16_gemm
    import primus_turbo.pytorch.ops.quantization as quantization
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity, ScalingRecipe, float4_e2m1fn_x2
    from primus_turbo.triton.grouped_gemm.grouped_gemm_fp4_kernel import grouped_gemm_mxfp4_triton_kernel

    return SimpleNamespace(
        fp4_gemm=fp4_gemm,
        fp4_gemm_any_out=grouped_gemm_mxfp4_triton_kernel,
        bf16_gemm=bf16_gemm,
        quantization=quantization,
        flydsl=BackendType.FLYDSL.value,
        triton=BackendType.TRITON.value,
        mx=ScalingGranularity.MX_BLOCKWISE,
        recipe=ScalingRecipe,
        fp4=float4_e2m1fn_x2,
    )


def _gemm_fp32(a, a_scale, b, b_scale, group_offs):
    """``out[rows of g] = a[rows of g] @ b[g]^T`` in FP32, operands MXFP4 along the contraction."""
    # Primus-Turbo's dispatcher only offers 16-bit outputs; its Triton kernel stores the FP32 accumulator as is.
    pt = _primus_turbo()
    return pt.fp4_gemm_any_out(
        a, a_scale, b, b_scale, group_offs, b.shape[-2], b.shape[-1] * 2, out_dtype=torch.float32
    )


def _gemm_bf16(a, a_scale, b, b_scale, group_lens, group_offs_in, group_offs_out, rows):
    pt = _primus_turbo()
    out = pt.fp4_gemm.grouped_gemm_fp4_impl(
        a,
        b,
        a_scale,
        b_scale,
        group_lens,
        group_offs_in,
        trans_a=False,
        trans_b=True,
        out_dtype=torch.bfloat16,
        granularity=pt.mx.value,
        num_cu=None,
        default_backend=pt.flydsl,
        group_offs_out=group_offs_out,
    )
    return out[:rows]


def _dequantize(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    pt = _primus_turbo()
    return pt.quantization.dequantize_fp4(
        data, torch.bfloat16, pt.mx, block_size=32, axis=data.ndim - 1, scale_inv=scale
    )


def _bucketed_rows(rows: int) -> int:
    """``rows`` rounded up to one of eight steps per power of two (at least multiples of 256)."""
    step = max(256, 1 << max(rows.bit_length() - 4, 0))
    return -(-rows // step) * step


def _quantize_with_token_hadamard(x, group_lens, group_offs):
    """MXFP4 along the features and, after the 16-point Hadamard transform, along each group's (padded) tokens.

    Returns the quantizer's outputs and the group lengths and offsets they were computed with.
    """
    # Primus-Turbo compiles this quantizer for every row count it sees. Zero rows appended to the last group
    # bound the number of row counts and leave every result for the real rows unchanged: the quantizer pads each
    # group's tokens with zeros itself, and zero rows add nothing to the weight gradient.
    pad = _bucketed_rows(x.shape[0]) - x.shape[0]
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        group_lens = group_lens.clone()
        group_lens[-1] += pad
        group_offs = group_offs.clone()
        group_offs[-1] += pad
    pt = _primus_turbo()
    quantized = pt.quantization.grouped_quantize_fp4_with_trans(
        x,
        pt.fp4,
        pt.mx,
        group_lens,
        group_offs,
        block_size=32,
        scaling_recipe=pt.recipe(),
        scaling_recipe_for_trans=pt.recipe(use_rht=True),
    )
    return quantized, group_lens, group_offs


class _Operands:
    """The MXFP4 operands of one grouped linear layer that the backward needs."""

    def __init__(self, x, weight, group_lens, group_offs, backward, needs_backward):
        self.x, self.x_scale = fp4_quant(x)
        self.w, self.w_scale = fp4_quant(weight)
        self.backward = backward
        if needs_backward and backward == "mxfp4":
            pt = _primus_turbo()
            quantized, _, _ = _quantize_with_token_hadamard(x, group_lens, group_offs)
            *_, self.x_col, self.x_col_scale, _, _, self.col_lens, self.col_offs = quantized
            self.w_col, self.w_col_scale = pt.quantization.quantize_fp4(
                weight, pt.fp4, pt.mx, block_size=32, axis=1, scaling_recipe=pt.recipe()
            )

    def tensors(self):
        if self.backward == "dequantized":
            return [self.x, self.x_scale, self.w, self.w_scale]
        return [self.x, self.x_scale, self.w, self.w_scale, self.x_col, self.x_col_scale, self.col_lens,
                self.col_offs, self.w_col, self.w_col_scale]  # fmt: skip

    @classmethod
    def from_saved(cls, saved, backward):
        ops = cls.__new__(cls)
        ops.backward = backward
        ops.x, ops.x_scale, ops.w, ops.w_scale = saved[:4]
        if backward == "mxfp4":
            ops.x_col, ops.x_col_scale, ops.col_lens, ops.col_offs, ops.w_col, ops.w_col_scale = saved[4:10]
        return ops

    def forward(self, group_offs):
        return _gemm_fp32(self.x, self.x_scale, self.w, self.w_scale, group_offs)

    def backward_grads(self, grad_out, group_lens, group_offs, rows):
        """(grad_input, grad_weight [G, N, K]) for ``out = input @ weight^T`` given ``grad_out`` (BF16)."""
        pt = _primus_turbo()
        if self.backward == "dequantized":
            x = _dequantize(self.x, self.x_scale)
            weight = _dequantize(self.w, self.w_scale)
            grad_x = pt.bf16_gemm.grouped_gemm_impl(
                grad_out, weight, group_lens, group_offs, trans_a=False, trans_b=False, num_cu=None,
                default_backend=pt.triton,
            )  # fmt: skip
            grad_w = pt.bf16_gemm.grouped_gemm_variable_k_impl(
                x, grad_out, group_lens, group_offs, trans_a=True, trans_b=False, trans_c=True, num_cu=None,
                default_backend=pt.triton,
            )  # fmt: skip
            return grad_x, grad_w
        quantized, lens, offs = _quantize_with_token_hadamard(grad_out, group_lens, group_offs)
        g_row, g_row_scale, g_col, g_col_scale, _, g_row_offs, _, _ = quantized
        grad_x = _gemm_bf16(g_row, g_row_scale, self.w_col, self.w_col_scale, lens, g_row_offs, offs, rows)
        grad_w = pt.fp4_gemm.grouped_gemm_fp4_variable_k_impl(
            g_col,
            self.x_col,
            g_col_scale,
            self.x_col_scale,
            self.col_lens,
            self.col_offs,
            trans_a=False,
            trans_b=True,
            trans_c=False,
            out_dtype=torch.bfloat16,
            granularity=pt.mx.value,
            num_cu=None,
            default_backend=pt.flydsl,
        )
        return grad_x, grad_w


def _swiglu_grad(h: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    gate, up = h.float().chunk(2, dim=-1)
    sigmoid = torch.sigmoid(gate)
    grad = grad.float()
    grad_gate = grad * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    grad_up = grad * gate * sigmoid
    return torch.cat([grad_gate, grad_up], dim=-1).to(torch.bfloat16)


class _MXFP4GroupedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, group_lens, group_offs, backward, needs_backward, num_fc1, *weights):
        fc1_weight = torch.stack(weights[:num_fc1])
        fc2_weight = torch.stack(weights[num_fc1:])
        rows = x.shape[0]
        ctx.backward_mode = backward
        ctx.rows = rows
        ctx.shapes = (fc1_weight.shape, fc2_weight.shape)
        ctx.weight_dtype = fc1_weight.dtype
        if rows == 0:
            ctx.save_for_backward(probs)
            return x.new_zeros(0, fc2_weight.shape[1])

        fc1 = _Operands(x, fc1_weight, group_lens, group_offs, backward, needs_backward)
        h = fc1.forward(group_offs)
        gate, up = h.chunk(2, dim=-1)
        act = (F.silu(gate) * up).to(torch.bfloat16)
        fc2 = _Operands(act, fc2_weight, group_lens, group_offs, backward, needs_backward)
        out = (fc2.forward(group_offs) * probs.unsqueeze(-1)).to(x.dtype)
        if not needs_backward:
            return out

        h = h.to(torch.bfloat16)
        ctx.num_saved_fc1 = len(fc1.tensors())
        ctx.save_for_backward(probs, group_lens, group_offs, h, *fc1.tensors(), *fc2.tensors())
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (fc1_shape, fc2_shape), rows = ctx.shapes, ctx.rows
        if rows == 0:
            (probs,) = ctx.saved_tensors
            grads = [grad_out.new_zeros(fc1_shape), grad_out.new_zeros(fc2_shape)]
            grad_x = grad_out.new_zeros(0, fc1_shape[-1])
            grad_probs = torch.zeros_like(probs)
        else:
            probs, group_lens, group_offs, h, *saved = ctx.saved_tensors
            fc1 = _Operands.from_saved(saved[: ctx.num_saved_fc1], ctx.backward_mode)
            fc2 = _Operands.from_saved(saved[ctx.num_saved_fc1 :], ctx.backward_mode)
            grad_out = grad_out.float()
            # d out / d probs is the down projection's output; recomputing it costs one MXFP4 GEMM and spares
            # keeping a [tokens, hidden] tensor until the backward
            grad_probs = (grad_out * fc2.forward(group_offs)).sum(dim=-1).to(probs.dtype)
            grad_down = (grad_out * probs.unsqueeze(-1)).to(torch.bfloat16)
            grad_act, grad_fc2 = fc2.backward_grads(grad_down, group_lens, group_offs, rows)
            grad_h = _swiglu_grad(h, grad_act)
            grad_x, grad_fc1 = fc1.backward_grads(grad_h, group_lens, group_offs, rows)
            grads = [grad_fc1, grad_fc2]
        grad_weights = [g.to(ctx.weight_dtype) for grad in grads for g in grad.unbind(0)]
        return (grad_x, grad_probs, None, None, None, None, None, *grad_weights)


def mxfp4_grouped_mlp(
    x: torch.Tensor,
    probs: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    fc1_weights: list[torch.Tensor],
    fc2_weights: list[torch.Tensor],
    backward: str,
) -> torch.Tensor:
    """``probs * (MXFP4(silu(gate) * up) @ fc2^T)`` with ``gate, up = MXFP4(x) @ MXFP4(fc1)^T``, per expert.

    ``x`` is ``[tokens, hidden]`` (BF16) with the tokens grouped by expert and ``probs`` their router
    probabilities; ``group_lens`` (int64, on the GPU) holds the tokens of each expert and ``group_offs``
    (``[0, *cumsum]``) their offsets. ``fc1_weights`` are the experts' ``[2 * ffn, hidden]`` gate/up projections
    (gate rows first), ``fc2_weights`` their ``[hidden, ffn]`` down projections; ``hidden`` and ``ffn`` must be
    multiples of 128.
    """
    if backward not in BACKWARD_MODES:
        raise ValueError(f"MXFP4 backward must be one of {BACKWARD_MODES}, got {backward!r}")
    # The forward only keeps what the backward needs when there is one, e.g. not for log-probs under no_grad.
    needs_backward = torch.is_grad_enabled() and any(t.requires_grad for t in (x, probs, *fc1_weights, *fc2_weights))
    return _MXFP4GroupedMLP.apply(
        x.contiguous(), probs.contiguous(), group_lens, group_offs, backward, needs_backward, len(fc1_weights),
        *fc1_weights, *fc2_weights,
    )  # fmt: skip
