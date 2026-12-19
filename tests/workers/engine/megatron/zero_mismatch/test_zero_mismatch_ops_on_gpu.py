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
"""Per-operator checks of the zero mismatch operators against float64, at Qwen3-30B-A3B's shapes.

For every operator: its forward (vLLM's kernel, BF16) against the float64 reference of the math, and its gradients
(what training uses) against float64 autograd of the reference, for a random upstream gradient. The tolerances are
fixed here, not tuned per run; scaling a gradient by 1.05 or 1.25 must fail them, so a wrong scale cannot pass.
Packed batches include a one-token sequence; the MoE batch includes an expert that gets no token.
"""

import os

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from verl.utils.distributed.device import get_device_name, is_device_available  # noqa: E402

pytest.importorskip("vllm.model_executor.determinism.batch_invariant")
if not is_device_available():
    pytest.skip("needs an accelerator", allow_module_level=True)

from verl.workers.engine.megatron.zero_mismatch import ops  # noqa: E402
from verl.workers.engine.megatron.zero_mismatch.qwen3_moe import _cos_sin_cache  # noqa: E402

# Forward outputs (BF16 kernels) and gradients (BF16 with float32 accumulation) against float64.
FORWARD_REL_TOL = 1e-2
GRAD_REL_TOL = 2e-2
GRAD_COS_TOL = 0.9998

H, NQ, NKV, HD, E, INTER, TOP_K, EPS = 2048, 32, 4, 128, 128, 768, 8, 1e-6
SEQ_LENS = [1, 37, 300, 662]
DEVICE = get_device_name()


@pytest.fixture(autouse=True, scope="module")
def _batch_invariant_vllm():
    from vllm.v1.attention.ops import triton_unified_attention

    if not triton_unified_attention.is_batch_invariant:
        pytest.skip("vLLM was imported without VLLM_BATCH_INVARIANT=1")


def _rel_cos(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    got, ref = got.double().flatten(), ref.double().flatten()
    rel = ((got - ref).norm() / ref.norm()).item()
    cos = F.cosine_similarity(got, ref, dim=0).item()
    return rel, cos


def _passes(got, ref) -> bool:
    rel, cos = _rel_cos(got, ref)
    return rel <= GRAD_REL_TOL and cos >= GRAD_COS_TOL


def check_forward(name: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    rel, _ = _rel_cos(got, ref)
    print(f"[zero-mismatch-ops] {name} forward rel={rel:.3e}")
    assert rel <= FORWARD_REL_TOL, f"{name} forward: relative error {rel:.3e} > {FORWARD_REL_TOL}"


def check_grad(name: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    rel, cos = _rel_cos(got, ref)
    print(f"[zero-mismatch-ops] {name} grad rel={rel:.3e} cos={cos:.7f}")
    assert rel <= GRAD_REL_TOL and cos >= GRAD_COS_TOL, f"{name}: rel {rel:.3e}, cos {cos:.7f}"
    for scale in (1.05, 1.25):
        assert not _passes(got * scale, ref), f"{name}: the tolerance does not reject a gradient scaled by {scale}"


def _float64_grads(reference, inputs, grad_outputs):
    leaves = [x.detach().double().requires_grad_() if x.is_floating_point() else x for x in inputs]
    outputs = reference(*leaves)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    pairs = [(o, g.double()) for o, g in zip(outputs, grad_outputs, strict=True) if g is not None]
    wrt = [x for x in leaves if x.requires_grad]
    grads = torch.autograd.grad([o for o, _ in pairs], wrt, [g for _, g in pairs], allow_unused=True)
    return outputs, grads


def _packed():
    lens = torch.tensor(SEQ_LENS, device=DEVICE)
    cu = torch.zeros(len(SEQ_LENS) + 1, dtype=torch.int32, device=DEVICE)
    cu[1:] = torch.cumsum(lens, 0)
    positions = torch.cat([torch.arange(n, device=DEVICE) for n in SEQ_LENS])
    return cu, positions, int(lens.sum())


def _randn(*shape, scale=1.0, requires_grad=True):
    return (torch.randn(*shape, device=DEVICE) * scale).bfloat16().requires_grad_(requires_grad)


def test_linear():
    torch.manual_seed(0)
    T = sum(SEQ_LENS)
    x, w = _randn(T, H), _randn((NQ + 2 * NKV) * HD, H, scale=0.02)
    out = ops.linear(x, w)
    g = torch.randn_like(out)
    out.backward(g)
    (ref,), (dx, dw) = _float64_grads(lambda x, w: x @ w.t(), (x, w), (g,))
    check_forward("linear", out, ref)
    check_grad("linear.x", x.grad, dx)
    check_grad("linear.weight", w.grad, dw)


@pytest.mark.parametrize("heads", [None, NQ])
def test_rms_norm(heads):
    torch.manual_seed(1)
    T = sum(SEQ_LENS)
    shape, dim = ((T, H), H) if heads is None else ((T, heads, HD), HD)
    x = _randn(*shape)
    w = (1 + 0.1 * torch.randn(dim, device=DEVICE)).bfloat16().requires_grad_()
    out = ops.rms_norm(x, w, EPS)
    g = torch.randn_like(out)
    out.backward(g)
    (ref,), (dx, dw) = _float64_grads(lambda x, w: ops.rms_norm_reference(x, w, EPS), (x, w), (g,))
    name = "rms_norm" if heads is None else "qk_norm"
    check_forward(name, out, ref)
    check_grad(f"{name}.x", x.grad, dx)
    check_grad(f"{name}.weight", w.grad, dw)


def test_add_rms_norm():
    torch.manual_seed(2)
    T = sum(SEQ_LENS)
    x, residual = _randn(T, H), _randn(T, H)
    w = (1 + 0.1 * torch.randn(H, device=DEVICE)).bfloat16().requires_grad_()
    x_before, residual_before = x.detach().clone(), residual.detach().clone()
    out, residual_out = ops.add_rms_norm(x, residual, w, EPS)
    assert torch.equal(x, x_before) and torch.equal(residual, residual_before), "the op wrote into its inputs"
    g, g_res = torch.randn_like(out), torch.randn_like(residual_out)
    torch.autograd.backward((out, residual_out), (g, g_res))

    def reference(x, residual, w):
        s = x + residual
        return ops.rms_norm_reference(s, w, EPS), s

    (ref, ref_res), (dx, dres, dw) = _float64_grads(reference, (x, residual, w), (g, g_res))
    check_forward("add_rms_norm.out", out, ref)
    check_forward("add_rms_norm.residual", residual_out, ref_res)
    check_grad("add_rms_norm.x", x.grad, dx)
    check_grad("add_rms_norm.residual", residual.grad, dres)
    check_grad("add_rms_norm.weight", w.grad, dw)


def test_rope_table_is_vllms():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import get_rope

    device = torch.empty(0, device=DEVICE).device
    with set_current_vllm_config(VllmConfig()), torch.device(device):
        rope = get_rope(HD, max_position=40960, rope_parameters={"rope_theta": 1e6}, dtype=torch.bfloat16)
    assert torch.equal(_cos_sin_cache(device, HD, 40960, 1e6), rope.cos_sin_cache)


def test_rotary_embedding():
    torch.manual_seed(3)
    _, positions, T = _packed()
    cache = _cos_sin_cache(torch.empty(0, device=DEVICE).device, HD, 40960, 1e6)
    q, k = _randn(T, NQ * HD), _randn(T, NKV * HD)
    q_out, k_out = ops.rotary_embedding(q, k, positions, cache, HD)
    gq, gk = torch.randn_like(q_out), torch.randn_like(k_out)
    torch.autograd.backward((q_out, k_out), (gq, gk))

    def reference(q, k):
        return (
            ops.rotary_embedding_reference(q, positions, cache, HD),
            ops.rotary_embedding_reference(k, positions, cache, HD),
        )

    (ref_q, ref_k), (dq, dk) = _float64_grads(reference, (q, k), (gq, gk))
    check_forward("rotary_embedding.q", q_out, ref_q)
    check_forward("rotary_embedding.k", k_out, ref_k)
    check_grad("rotary_embedding.q", q.grad, dq)
    check_grad("rotary_embedding.k", k.grad, dk)


def test_attention():
    torch.manual_seed(4)
    cu, _, T = _packed()
    q, k, v = _randn(T, NQ, HD), _randn(T, NKV, HD), _randn(T, NKV, HD)
    out = ops.attention(q, k, v, cu, SEQ_LENS, HD**-0.5)
    g = torch.randn_like(out)
    out.backward(g)
    (ref,), (dq, dk, dv) = _float64_grads(
        lambda q, k, v: ops.attention_reference(q, k, v, cu, max(SEQ_LENS), HD**-0.5), (q, k, v), (g,)
    )
    check_forward("attention", out, ref)
    check_grad("attention.q", q.grad, dq)
    check_grad("attention.k", k.grad, dk)
    check_grad("attention.v", v.grad, dv)


def test_topk_softmax():
    torch.manual_seed(5)
    T = sum(SEQ_LENS)
    logits = _randn(T, E)
    weights, ids = ops.topk_softmax(logits, TOP_K)
    chosen = logits.detach().gather(1, ids.long())
    others = logits.detach().scatter(1, ids.long(), float("-inf"))
    assert (chosen.min(1).values >= others.max(1).values).all(), "the chosen experts are not the top k"
    g = torch.randn_like(weights)
    weights.backward(g)
    (ref,), (dlogits,) = _float64_grads(lambda z: ops.topk_softmax_reference(z, ids), (logits,), (g,))
    check_forward("topk_softmax", weights, ref)
    check_grad("topk_softmax.logits", logits.grad, dlogits)


@pytest.mark.parametrize("backend", ["default", "primus_turbo", "torch", "loop"])
def test_fused_moe(backend, monkeypatch):
    if backend == "primus_turbo" and ops._primus_turbo() is None:
        pytest.skip("Primus-Turbo is not installed")
    if backend == "torch" and not hasattr(torch, "_grouped_mm"):
        pytest.skip("needs torch._grouped_mm")
    if backend != "default":
        monkeypatch.setattr(ops, "expert_matmul_backend", lambda x: backend)
    torch.manual_seed(6)
    T = sum(SEQ_LENS)
    x = _randn(T, H)
    logits = torch.randn(T, E, device=DEVICE)
    logits[:, 0] = float("-inf")  # expert 0 gets no token
    topk_weights, topk_ids = torch.softmax(logits, -1).topk(TOP_K, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).requires_grad_()
    topk_ids = topk_ids.to(torch.int32)
    w1 = [_randn(2 * INTER, H, scale=0.02) for _ in range(E)]
    w2 = [_randn(H, INTER, scale=0.02) for _ in range(E)]
    out = ops.fused_moe(x, topk_weights, topk_ids, w1, w2)
    g = torch.randn_like(out)
    out.backward(g)

    def reference(x, topk_weights, *weights):
        return ops.fused_moe_reference(x, topk_weights, topk_ids, weights[:E], weights[E:])

    (ref,), grads = _float64_grads(reference, (x, topk_weights, *w1, *w2), (g,))
    print(f"[zero-mismatch-ops] fused_moe backward on {ops.expert_matmul_backend(x)}")
    check_forward("fused_moe", out, ref)
    check_grad("fused_moe.x", x.grad, grads[0])
    check_grad("fused_moe.topk_weights", topk_weights.grad, grads[1])
    for w, ref_grad in ((w1[0], grads[2]), (w2[0], grads[E + 2])):
        assert w.grad is None or not w.grad.any(), "the expert with no token got a gradient"
        assert ref_grad is None or not ref_grad.any()
    check_grad("fused_moe.w1", torch.stack([w.grad for w in w1[1:]]), torch.stack(grads[3 : E + 2]))
    check_grad("fused_moe.w2", torch.stack([w.grad for w in w2[1:]]), torch.stack(grads[E + 3 :]))


def test_mxfp4_fake_quant_is_the_rollouts_dequantized_experts():
    """Under MXFP4 weight QAT the experts run on verl's fake quantization of their weights; the MXFP4 rollout runs on
    vLLM's dequantization (quark's, and its routed-expert kernel) of verl's MXFP4 export of the same weights. Both must
    be the same BF16 values, bit for bit."""
    pytest.importorskip("tilelang")
    pytest.importorskip("quark")
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_routed_dequant import dequant_routed_mxfp4
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

    from verl.workers.qat.kernel.fp4 import fp4_grouped_fake_quant, fp4_quant

    torch.manual_seed(8)
    for rows, cols in ((2 * INTER, H), (H, INTER)):
        weights = [(torch.randn(rows, cols, device=DEVICE) * 0.02).bfloat16() for _ in range(E)]
        weights[1][0].zero_()
        weights[2][0, :32] *= 1e3
        weights[3][0, :32] *= 1e-30
        fake = fp4_grouped_fake_quant(tuple(weights))
        exported = [fp4_quant(w) for w in weights]
        packed = torch.stack([q.view(torch.uint8) for q, _ in exported])
        scales = torch.stack([s.view(torch.uint8) for _, s in exported])
        used = torch.arange(E, dtype=torch.int32, device=DEVICE)
        for name, dequantized in (
            ("dequant_mxfp4", dequant_mxfp4(packed, scales, torch.bfloat16)),
            ("dequant_routed_mxfp4", dequant_routed_mxfp4(packed, scales, used)),
        ):
            differ = (fake.view(torch.int16) != dequantized.view(torch.int16)).sum().item()
            print(f"[zero-mismatch-ops] mxfp4 [{rows}, {cols}] fake quant vs {name}: {differ} differ")
            assert differ == 0


def test_token_logprobs():
    torch.manual_seed(7)
    T, vocab, kept = 1000, 151936, 151669
    hidden, lm_head = _randn(T, H), _randn(vocab, H, scale=0.02)
    targets = torch.randint(0, kept, (T,), device=DEVICE)
    lp, entropy = ops.token_logprobs(hidden, lm_head, targets, kept, calculate_entropy=True, chunk_rows=256)
    g = torch.randn_like(lp)
    lp.backward(g)
    (ref,), (dh, dw) = _float64_grads(
        lambda h, w: ops.token_logprobs_reference(h, w, targets, kept), (hidden, lm_head), (g,)
    )
    logits = hidden.detach().double() @ lm_head.detach().double().t()
    ref_entropy = -(torch.softmax(logits[:, :kept], -1) * torch.log_softmax(logits[:, :kept], -1)).sum(-1)
    check_forward("token_logprobs", lp, ref)
    check_forward("token_logprobs.entropy", entropy, ref_entropy)
    check_grad("token_logprobs.hidden", hidden.grad, dh)
    check_grad("token_logprobs.lm_head", lm_head.grad, dw)
