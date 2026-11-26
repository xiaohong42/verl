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

"""MXFP4 quantization on ROCm through AITER's MXFP4 quantizer.

TileLang 0.1.10 cannot run ``fp4.py``'s kernels on HIP: the QAT fake quant fails to compile
(``float8_e8m0fnu`` has no HIP type), the packed export fails to lower, and the grouped fake quant gets
about 0.6% of its values wrong. AITER's quantizer in its "ceil" scaling mode is the same recipe as
``fp4.py``: one E8M0 scale per 32 values, ``2^ceil(log2(max(amax, 6 * 2^-126) / 6))``, and E2M1 values
rounded to nearest even. Quantization and the QAT fake quant share AITER's quantizer, so the exported
weights and the QAT forward agree bit for bit.
``fp4_dequant`` decodes exported weights exactly, for rollouts that run MXFP4 experts in BF16.
"""

import torch
import triton
import triton.language as tl

# AITER's dynamic_mxfp4_quant wrapper ignores its scaling_mode (AITER 0.1.29 and earlier), so the
# kernels below call the Triton op it wraps.
from aiter.ops.triton.quant import _mxfp4_quant_op

MXFP4_GROUP_SIZE = 32
_BLOCK_M = 32
_BLOCK_N = 256


@triton.jit
def _e2m1_to_fp32(code):
    sign = (code >> 3) & 1
    exponent = ((code >> 1) & 3).to(tl.int32)
    mantissa = (code & 1).to(tl.float32)
    magnitude = tl.where(
        exponent == 0,
        mantissa * 0.5,
        (1.0 + mantissa * 0.5) * tl.exp2((exponent - 1).to(tl.float32)),
    )
    return tl.where(sign == 1, -magnitude, magnitude)


@triton.jit
def _mxfp4_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    stride_x,
    stride_q,
    stride_s,
    stride_y,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT: tl.constexpr,
    DEQUANT: tl.constexpr,
    GROUPED: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if GROUPED:
        # x_ptr is a table of data pointers to the groups' [M, N] inputs, which have y's dtype; y holds the
        # groups' outputs one after another.
        pid_g = tl.program_id(2)
        x_ptr = tl.load(x_ptr + pid_g).to(y_ptr.dtype)
        y_ptr += pid_g.to(tl.int64) * M * stride_y
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows[:, None] < M
    rows64 = rows[:, None].to(tl.int64)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = row_mask & (cols[None, :] < N)
    x = tl.load(x_ptr + rows64 * stride_x + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    packed, scale = _mxfp4_quant_op(x, BLOCK_N, BLOCK_M, 32, SCALING_MODE=1)

    if QUANT:
        packed_cols = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(
            q_ptr + rows64 * stride_q + packed_cols[None, :],
            packed,
            mask=row_mask & (packed_cols[None, :] < N // 2),
        )
        scale_cols = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
        tl.store(
            s_ptr + rows64 * stride_s + scale_cols[None, :],
            scale,
            mask=row_mask & (scale_cols[None, :] < N // 32),
        )
    if DEQUANT:
        values = tl.interleave(_e2m1_to_fp32(packed & 0xF), _e2m1_to_fp32(packed >> 4))
        # E8M0 -> 2^(e - 127); the ceil scaling never produces e = 0
        scale_fp32 = (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        y = tl.reshape(values, (BLOCK_M, BLOCK_N // 32, 32)) * scale_fp32[:, :, None]
        y = tl.reshape(y, (BLOCK_M, BLOCK_N))
        tl.store(y_ptr + rows64 * stride_y + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)


def _launch(x2d: torch.Tensor, quant: bool, dequant: bool):
    rows, cols = x2d.shape
    packed = scales = output = None
    if quant:
        packed = torch.empty((rows, cols // 2), dtype=torch.uint8, device=x2d.device)
        scales = torch.empty((rows, cols // MXFP4_GROUP_SIZE), dtype=torch.uint8, device=x2d.device)
    if dequant:
        output = torch.empty_like(x2d)
    if rows:
        grid = (triton.cdiv(rows, _BLOCK_M), triton.cdiv(cols, _BLOCK_N))
        _mxfp4_kernel[grid](
            x2d,
            packed,
            scales,
            output,
            rows,
            cols,
            x2d.stride(0),
            packed.stride(0) if quant else 0,
            scales.stride(0) if quant else 0,
            output.stride(0) if dequant else 0,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            QUANT=quant,
            DEQUANT=dequant,
            GROUPED=False,
            num_warps=4,
        )
    return packed, scales, output


def fp4_quant(x: torch.Tensor, *, dequant: bool = False):
    """``verl.utils.qat.fp4.fp4_quant`` on ROCm: same arguments, outputs and numerics."""
    cols = x.shape[-1]
    x2d = x.contiguous().view(-1, cols)
    packed, scales, output = _launch(x2d, quant=not dequant, dequant=dequant)
    if dequant:
        return output.view(x.shape)
    return (
        packed.view(torch.float4_e2m1fn_x2).view(*x.shape[:-1], cols // 2),
        scales.view(torch.float8_e8m0fnu).view(*x.shape[:-1], cols // MXFP4_GROUP_SIZE),
    )


def fp4_grouped_fake_quant(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """``verl.utils.qat.fp4.fp4_grouped_fake_quant`` on ROCm: QDQ of equally shaped, contiguous expert
    matrices, read through a pointer table without stacking them first."""
    first = tensors[0]
    rows, cols = first.shape
    output = torch.empty((len(tensors), rows, cols), dtype=first.dtype, device=first.device)
    if rows:
        pointer_table = torch.tensor([tensor.data_ptr() for tensor in tensors], dtype=torch.int64, device=first.device)
        grid = (triton.cdiv(rows, _BLOCK_M), triton.cdiv(cols, _BLOCK_N), len(tensors))
        _mxfp4_kernel[grid](
            pointer_table,
            None,
            None,
            output,
            rows,
            cols,
            first.stride(0),
            0,
            0,
            output.stride(1),
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            QUANT=False,
            DEQUANT=True,
            GROUPED=True,
            num_warps=4,
        )
    return output


@triton.jit
def _mxfp4_dequant_kernel(
    q_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    stride_q,
    stride_s,
    stride_y,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows[:, None] < M
    rows64 = rows[:, None].to(tl.int64)
    packed_cols = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
    packed = tl.load(
        q_ptr + rows64 * stride_q + packed_cols[None, :], mask=row_mask & (packed_cols[None, :] < N // 2), other=0
    )
    scale_cols = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
    scale = tl.load(
        s_ptr + rows64 * stride_s + scale_cols[None, :], mask=row_mask & (scale_cols[None, :] < N // 32), other=127
    )
    values = tl.interleave(_e2m1_to_fp32(packed & 0xF), _e2m1_to_fp32(packed >> 4))
    # E8M0 -> 2^(e - 127); e = 0 is the subnormal 2^-127
    scale_fp32 = tl.where(scale == 0, 2.0**-127, (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True))
    y = tl.reshape(tl.reshape(values, (BLOCK_M, BLOCK_N // 32, 32)) * scale_fp32[:, :, None], (BLOCK_M, BLOCK_N))
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(
        y_ptr + rows64 * stride_y + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=row_mask & (cols[None, :] < N)
    )


def fp4_dequant(
    packed: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed E2M1 (two per byte, low nibble first) with E8M0 group scales -> ``dtype``; exact for BF16.

    ``out`` (contiguous, ``[..., 2 * packed.shape[-1]]``) receives the result in place.
    """
    packed2d = packed.view(torch.uint8).reshape(-1, packed.shape[-1])
    scales2d = scales.view(torch.uint8).reshape(-1, scales.shape[-1])
    rows, cols = packed2d.shape[0], 2 * packed2d.shape[1]
    if out is None:
        out = torch.empty((*packed.shape[:-1], cols), dtype=dtype, device=packed.device)
    if not out.is_contiguous() or out.shape[-1] != cols or out.numel() != rows * cols:
        raise ValueError(
            f"out must be contiguous with {rows * cols} elements of last dim {cols}, got {tuple(out.shape)}"
        )
    if rows:
        out2d = out.view(rows, cols)
        grid = (triton.cdiv(rows, _BLOCK_M), triton.cdiv(cols, _BLOCK_N))
        _mxfp4_dequant_kernel[grid](
            packed2d,
            scales2d,
            out2d,
            rows,
            cols,
            packed2d.stride(0),
            scales2d.stride(0),
            out2d.stride(0),
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            num_warps=4,
        )
    return out
