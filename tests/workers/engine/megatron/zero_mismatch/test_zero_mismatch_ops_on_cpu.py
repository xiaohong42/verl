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
"""The zero mismatch operators' autograd wiring on CPU, with the vLLM kernels replaced by the float references.

In float32 every operator's gradient must then match float64 autograd of its reference closely: this checks the
backward formulas, what is saved, the in-place kernels running on copies and the per-expert gradients, independently
of the kernels (the GPU test covers those). Also the QKV re-layout and the engine glue.
"""

import pytest
import torch

from verl.workers.engine.megatron.zero_mismatch import forward as zm_forward
from verl.workers.engine.megatron.zero_mismatch import ops
from verl.workers.engine.megatron.zero_mismatch.qwen3_moe import qkv_weight

TOL = 1e-5


def _kernel_topk_softmax(logits, top_k):
    weights, ids = torch.softmax(logits.float(), -1).topk(top_k, dim=-1)
    return weights / weights.sum(-1, keepdim=True), ids.to(torch.int32)


def _kernel_add_rms_norm_(x, residual, weight, eps):
    residual.add_(x)
    x.copy_(ops.rms_norm_reference(residual, weight, eps))


def _kernel_rotary_embedding_(positions, q, k, head_size, cache):
    q.copy_(ops.rotary_embedding_reference(q, positions, cache, head_size))
    k.copy_(ops.rotary_embedding_reference(k, positions, cache, head_size))


def _kernel_fused_experts(x, w1, w2, topk_weights, topk_ids):
    return ops.fused_moe_reference(x, topk_weights, topk_ids, list(w1), list(w2))


@pytest.fixture(autouse=True)
def reference_kernels(monkeypatch):
    monkeypatch.setattr(ops, "_vllm_linear", lambda x, w: x @ w.t())
    monkeypatch.setattr(ops, "_vllm_rms_norm", ops.rms_norm_reference)
    monkeypatch.setattr(ops, "_vllm_add_rms_norm_", _kernel_add_rms_norm_)
    monkeypatch.setattr(ops, "_vllm_rotary_embedding_", _kernel_rotary_embedding_)
    monkeypatch.setattr(
        ops,
        "_vllm_attention",
        lambda q, k, v, cu, lens, scale: ops.attention_reference(q, k, v, cu, max(lens), scale),
    )
    monkeypatch.setattr(ops, "_vllm_topk_softmax", _kernel_topk_softmax)
    monkeypatch.setattr(ops, "_vllm_fused_experts", _kernel_fused_experts)
    monkeypatch.setattr(
        ops, "_vllm_token_logprobs", lambda logits, t: torch.log_softmax(logits.float(), -1).gather(1, t[:, None])[:, 0]
    )


def _leaf(*shape, scale=1.0):
    return (torch.randn(*shape, dtype=torch.float32) * scale).requires_grad_()


def _check(op_out, op_inputs, reference, ref_inputs=None, grads=None):
    """Backward of the operator against float64 autograd of the reference, for a random upstream gradient."""
    outs = op_out if isinstance(op_out, tuple) else (op_out,)
    grads = grads or [torch.randn_like(o) if o is not None and o.requires_grad else None for o in outs]
    torch.autograd.backward(
        [o for o, g in zip(outs, grads, strict=True) if g is not None], [g for g in grads if g is not None]
    )
    leaves = [x.detach().double().requires_grad_() for x in (ref_inputs or op_inputs)]
    ref_outs = reference(*leaves)
    ref_outs = ref_outs if isinstance(ref_outs, tuple) else (ref_outs,)
    pairs = [(r, g.double()) for r, g in zip(ref_outs, grads, strict=True) if g is not None]
    ref_grads = torch.autograd.grad([r for r, _ in pairs], leaves, [g for _, g in pairs], allow_unused=True)
    for o, r in zip(outs, ref_outs, strict=True):
        if o is not None:
            torch.testing.assert_close(o.double(), r.detach(), atol=TOL, rtol=TOL)
    for x, rg in zip(op_inputs, ref_grads, strict=True):
        if rg is None:
            assert x.grad is None or not x.grad.any()
        else:
            torch.testing.assert_close(x.grad.double(), rg, atol=TOL, rtol=TOL)


def test_linear():
    x, w = _leaf(7, 16), _leaf(12, 16)
    _check(ops.linear(x, w), [x, w], lambda x, w: x @ w.t())


def test_rms_norm():
    x, w = _leaf(5, 3, 8), _leaf(8)
    _check(ops.rms_norm(x, w, 1e-6), [x, w], lambda x, w: ops.rms_norm_reference(x, w, 1e-6))


def test_add_rms_norm_keeps_inputs():
    x, r, w = _leaf(6, 16), _leaf(6, 16), _leaf(16)
    before = (x.detach().clone(), r.detach().clone())
    out = ops.add_rms_norm(x, r, w, 1e-6)
    assert torch.equal(x, before[0]) and torch.equal(r, before[1])

    def reference(x, r, w):
        return ops.rms_norm_reference(x + r, w, 1e-6), x + r

    _check(out, [x, r, w], reference)


def test_rotary_embedding_backward_is_inverse_rotation():
    head = 8
    positions = torch.tensor([0, 1, 2, 0, 1])
    cache = torch.randn(16, head)
    q, k = _leaf(5, 4 * head), _leaf(5, 2 * head)
    out = ops.rotary_embedding(q, k, positions, cache, head)

    def reference(q, k):
        return (
            ops.rotary_embedding_reference(q, positions, cache, head),
            ops.rotary_embedding_reference(k, positions, cache, head),
        )

    _check(out, [q, k], reference)


def test_attention_packed():
    lens = [1, 4, 6]
    cu = torch.tensor([0, 1, 5, 11], dtype=torch.int32)
    q, k, v = _leaf(11, 4, 8), _leaf(11, 2, 8), _leaf(11, 2, 8)
    _check(
        ops.attention(q, k, v, cu, lens, 8**-0.5),
        [q, k, v],
        lambda q, k, v: ops.attention_reference(q, k, v, cu, 6, 8**-0.5),
    )


def test_topk_softmax():
    logits = _leaf(9, 16)
    weights, ids = ops.topk_softmax(logits, 4)
    _check(
        (weights, None),
        [logits],
        lambda z: (ops.topk_softmax_reference(z, ids), None),
        grads=[torch.randn_like(weights), None],
    )


def test_fused_moe_per_expert_grads():
    torch.manual_seed(0)
    T, Hd, inter, E, K = 10, 16, 6, 5, 2
    x = _leaf(T, Hd)
    logits = torch.randn(T, E)
    logits[:, 3] = float("-inf")
    w, ids = _kernel_topk_softmax(logits, K)
    w = w.requires_grad_()
    w1 = [_leaf(2 * inter, Hd) for _ in range(E)]
    w2 = [_leaf(Hd, inter) for _ in range(E)]
    out = ops.fused_moe(x, w, ids, w1, w2)

    def reference(x, w, *weights):
        return ops.fused_moe_reference(x, w, ids, weights[:E], weights[E:])

    _check(out, [x, w, *w1, *w2], reference)
    assert not w1[3].grad.any() and not w2[3].grad.any()


def test_fused_moe_stack_fake_quant_passes_gradients_through():
    torch.manual_seed(4)
    T, Hd, inter, E, K = 10, 16, 6, 5, 2
    x = _leaf(T, Hd)
    w, ids = _kernel_topk_softmax(torch.randn(T, E), K)
    w = w.requires_grad_()
    w1 = [_leaf(2 * inter, Hd) for _ in range(E)]
    w2 = [_leaf(Hd, inter) for _ in range(E)]

    def grid(weights):
        return torch.stack(weights).mul(4).round().div(4)

    out = ops.fused_moe(x, w, ids, w1, w2, grid)
    g = torch.randn_like(out)
    out.backward(g)
    # the experts ran on the quantized weights, whose gradients the per-expert weights get as they are
    q1 = [t.double().requires_grad_() for t in grid(tuple(t.detach() for t in w1)).unbind()]
    q2 = [t.double().requires_grad_() for t in grid(tuple(t.detach() for t in w2)).unbind()]
    xr, wr = x.detach().double().requires_grad_(), w.detach().double().requires_grad_()
    ref = ops.fused_moe_reference(xr, wr, ids, q1, q2)
    ref.backward(g.double())
    torch.testing.assert_close(out.double(), ref.detach(), atol=TOL, rtol=TOL)
    for got, want in zip([x, w, *w1, *w2], [xr, wr, *q1, *q2], strict=True):
        torch.testing.assert_close(got.grad.double(), want.grad, atol=TOL, rtol=TOL)


def test_expert_weight_stack_follows_qat(monkeypatch):
    import sys
    from types import SimpleNamespace

    from verl.workers.engine.megatron.zero_mismatch import qwen3_moe

    def quantizer(enabled, backend="verl_mxfp4"):
        return SimpleNamespace(is_enabled=enabled, backend=backend, fake_quant=True)

    def fp4_grouped_fake_quant(weights):
        raise AssertionError("not called here")

    monkeypatch.setitem(
        sys.modules, "verl.workers.qat.kernel.fp4", SimpleNamespace(fp4_grouped_fake_quant=fp4_grouped_fake_quant)
    )
    layout = {}
    monkeypatch.setattr(qwen3_moe, "_quantizers", lambda module: layout[module])
    bf16, mxfp4, partial, w4a8 = (torch.nn.Module() for _ in range(4))
    layout[bf16] = {"linear_fc1.weight_quantizer.0": quantizer(False), "linear_fc1.input_quantizer": quantizer(False)}
    layout[mxfp4] = {f"linear_fc{i}.weight_quantizer.{e}": quantizer(True) for i in (1, 2) for e in range(3)}
    layout[partial] = {
        "linear_fc1.weight_quantizer.0": quantizer(True),
        "linear_fc1.weight_quantizer.1": quantizer(False),
    }
    assert qwen3_moe.expert_weight_stack(bf16) is torch.stack
    assert qwen3_moe.expert_weight_stack(mxfp4) is fp4_grouped_fake_quant
    with pytest.raises(NotImplementedError, match="all or none"):
        qwen3_moe.expert_weight_stack(partial)
    model = torch.nn.Module()
    layout[model] = {f"decoder.layers.0.mlp.experts.{n}": q for n, q in layout[mxfp4].items()}
    assert qwen3_moe._quantizers_supported(model)
    layout[w4a8] = layout[model] | {"decoder.layers.0.mlp.experts.linear_fc1.input_quantizer": quantizer(True, "mxfp8")}
    assert not qwen3_moe._quantizers_supported(w4a8)
    layout[model]["decoder.layers.0.self_attention.linear_qkv.weight_quantizer"] = quantizer(True)
    assert not qwen3_moe._quantizers_supported(model)


def test_fused_moe_reference_matches_dense():
    torch.manual_seed(1)
    T, Hd, inter, E, K = 8, 12, 5, 4, 2
    x = torch.randn(T, Hd, dtype=torch.float64)
    w, ids = _kernel_topk_softmax(torch.randn(T, E), K)
    w1 = [torch.randn(2 * inter, Hd, dtype=torch.float64) for _ in range(E)]
    w2 = [torch.randn(Hd, inter, dtype=torch.float64) for _ in range(E)]
    dense = torch.zeros(T, Hd, dtype=torch.float64)
    for t in range(T):
        for j in range(K):
            e = int(ids[t, j])
            gate, up = (w1[e] @ x[t]).chunk(2)
            dense[t] += w[t, j].double() * (w2[e] @ (torch.nn.functional.silu(gate) * up))
    torch.testing.assert_close(ops.fused_moe_reference(x, w, ids, w1, w2), dense)


def test_token_logprobs_chunked():
    torch.manual_seed(2)
    h, lm_head = _leaf(13, 8), _leaf(20, 8)
    targets = torch.randint(0, 17, (13,))
    lp, entropy = ops.token_logprobs(h, lm_head, targets, 17, calculate_entropy=True, chunk_rows=4)
    assert not entropy.requires_grad
    _check(lp, [h, lm_head], lambda h, w: ops.token_logprobs_reference(h, w, targets, 17))


def test_qkv_weight_order_and_grad():
    nq, nkv, hd, hidden = 8, 2, 3, 4
    per_group = nq // nkv
    # row label: group * 100 + slot * 10 + dim, slots 0..per_group-1 are query heads, then key, then value
    labels = torch.tensor(
        [g * 100 + s * 10 + d for g in range(nkv) for s in range(per_group + 2) for d in range(hd)], dtype=torch.float32
    )
    weight = labels[:, None].repeat(1, hidden).requires_grad_()
    out = qkv_weight(weight, nq, nkv, hd)[:, 0]
    expected_q = [g * 100 + s * 10 + d for g in range(nkv) for s in range(per_group) for d in range(hd)]
    expected_k = [g * 100 + per_group * 10 + d for g in range(nkv) for d in range(hd)]
    expected_v = [g * 100 + (per_group + 1) * 10 + d for g in range(nkv) for d in range(hd)]
    assert out.tolist() == expected_q + expected_k + expected_v
    row_grad = torch.arange(out.shape[0], dtype=torch.float32)
    out.backward(row_grad)
    # each MCore row receives the gradient of the vLLM row it moved to
    moved_to = {label: i for i, label in enumerate(out.tolist())}
    assert weight.grad[:, 0].tolist() == [float(moved_to[int(label)]) for label in labels.tolist()]


def test_engine_glue(monkeypatch):
    pytest.importorskip("megatron.core")
    from verl.workers.engine.megatron.utils import megatron_utils

    seen = {}

    def fake_forward(model, hf_config, tokens, positions, cu, seq_lens, targets, vocab_size, calculate_entropy):
        seen.update(tokens=tokens, positions=positions, cu=cu, seq_lens=seq_lens, targets=targets, vocab=vocab_size)
        return tokens.float() * 0.5, tokens.float() if calculate_entropy else None

    from verl.workers.engine.megatron.zero_mismatch import qwen3_moe

    monkeypatch.setattr(qwen3_moe, "forward", fake_forward)
    monkeypatch.setattr(megatron_utils, "unwrap_model", lambda m: m)
    monkeypatch.setattr(zm_forward, "_check_model", lambda model, unwrapped: None)
    monkeypatch.setattr(zm_forward, "_rollout_vocab_size", lambda path: 11)
    hf_config = type("C", (), {"architectures": ["Qwen3MoeForCausalLM"], "name_or_path": "unused"})()
    ids = torch.nested.nested_tensor(
        [torch.tensor([5, 6, 7]), torch.tensor([8]), torch.tensor([1, 2])], layout=torch.jagged
    )
    with torch.no_grad():  # as the engine's infer_batch
        out = zm_forward.get_forward_fn(hf_config)(
            model=object(),
            input_ids=ids,
            labels=ids.clone(),
            multi_modal_inputs={},
            temperature=1.0,
            calculate_entropy=True,
            pad_token_id=0,
        )
    assert seen["seq_lens"] == [3, 1, 2]
    assert seen["cu"].tolist() == [0, 3, 4, 6]
    assert seen["positions"].tolist() == [0, 1, 2, 0, 0, 1]
    assert seen["targets"].tolist() == [6, 7, 5, 8, 2, 1]
    assert seen["vocab"] == 11
    assert [t.tolist() for t in out["log_probs"].unbind()] == [[2.5, 3.0, 3.5], [4.0], [0.5, 1.0]]
    assert [t.tolist() for t in out["entropy"].unbind()] == [[5.0, 6.0, 7.0], [8.0], [1.0, 2.0]]
    with pytest.raises(NotImplementedError, match="temperature"):
        zm_forward._forward(None, ids, ids, {}, 0.7, False, 0, hf_config=hf_config)


def test_install_replaces_fused_forward(monkeypatch):
    import verl.workers.engine.megatron.models as models

    # restored on teardown, so the other tests keep the engine's own fused forward
    monkeypatch.setattr(models, "get_mcore_forward_fused_model_engine_fn", None, raising=False)
    zm_forward.install()
    assert models.get_mcore_forward_fused_model_engine_fn is zm_forward.get_forward_fn


@pytest.mark.skipif(not hasattr(torch, "_grouped_mm"), reason="needs torch._grouped_mm")
def test_fused_moe_backward_grouped_matches_loop(monkeypatch):
    torch.manual_seed(3)
    T, Hd, inter, E, K = 12, 16, 8, 6, 2
    logits = torch.randn(T, E)
    logits[:, 2] = float("-inf")
    w, ids = _kernel_topk_softmax(logits, K)
    x = torch.randn(T, Hd).bfloat16()
    w1 = [(torch.randn(2 * inter, Hd) * 0.3).bfloat16() for _ in range(E)]
    w2 = [(torch.randn(Hd, inter) * 0.3).bfloat16() for _ in range(E)]
    grad = torch.randn(T, Hd).bfloat16()

    def run(backend):
        monkeypatch.setattr(ops, "expert_matmul_backend", lambda t: backend)
        return ops.fused_moe_backward(grad, x, w, ids, w1, w2)

    grads_loop, grads_grouped = run("loop"), run("torch")
    for a, b in zip(grads_grouped, grads_loop, strict=True):
        torch.testing.assert_close(a, b)
    assert not grads_grouped[2][2].any() and not grads_grouped[3][2].any()
