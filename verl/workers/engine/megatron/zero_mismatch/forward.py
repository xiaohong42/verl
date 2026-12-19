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
"""The Megatron engine's fused forward replaced by the zero mismatch forward, for log-prob scoring and for training.

:func:`install` replaces ``verl.workers.engine.megatron.models.get_mcore_forward_fused_model_engine_fn``, which the
engine looks up on every forward step when ``use_fused_kernels`` is on. The replacement serves every call through it:
the forward-only ones (old and reference log-probs) and the actor update's forward, so both compute the same log-probs
with the same kernels, bit for bit equal to the rollout's.
"""

import functools
import weakref

import torch

_SUPPORTED_ARCHITECTURES = ("Qwen3MoeForCausalLM",)
_checked_models: "weakref.WeakSet[torch.nn.Module]" = weakref.WeakSet()


@functools.cache
def _rollout_vocab_size(name_or_path: str) -> int:
    """Columns the rollout samples from: verl's vLLM rollout masks the logits from ``len(tokenizer)`` on."""
    from verl.utils import hf_tokenizer

    return len(hf_tokenizer(name_or_path))


@functools.cache
def _check_vllm_batch_invariant() -> None:
    import vllm.envs
    from vllm.v1.attention.ops import triton_unified_attention

    if not (vllm.envs.VLLM_BATCH_INVARIANT and triton_unified_attention.is_batch_invariant):
        raise RuntimeError(
            "the zero mismatch forward needs VLLM_BATCH_INVARIANT=1 in the training processes before vLLM is imported "
            "(the rollout must run with it too)"
        )


def _check_model(model, unwrapped) -> None:
    if unwrapped in _checked_models:
        return
    from .qwen3_moe import check_supported

    if getattr(model, "use_forward_hook", False):
        raise NotImplementedError(
            "the zero mismatch forward reads parameters outside MCore's module forward, so it cannot wait on the "
            "parameter all-gather that overlap_param_gather defers to forward pre-hooks; disable overlap_param_gather"
        )
    check_supported(unwrapped)
    _check_vllm_batch_invariant()
    _checked_models.add(unwrapped)


def _forward(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    multi_modal_inputs: dict,
    temperature: float,
    calculate_entropy: bool,
    pad_token_id: int,
    *,
    hf_config,
    cp_layout: str = "zigzag",
    local_cp_size: int | None = None,
    router_padding_mask: torch.Tensor | None = None,
    pad_to_length_bucket: int | None = None,
    position_ids: torch.Tensor | None = None,
    topk_labels: torch.Tensor | None = None,
    auxiliary_logits_processor=None,
    distillation_only: bool = False,
):
    from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model

    from .qwen3_moe import forward

    unsupported = {
        "multi-modal inputs": bool(multi_modal_inputs),
        "temperature other than 1": float(temperature) != 1.0,
        "top-k labels (distillation, score centering)": topk_labels is not None or distillation_only,
        "dynamic context parallel": local_cp_size not in (None, 1) or router_padding_mask is not None,
        "padding to length buckets": pad_to_length_bucket is not None,
        "entropy gradient": calculate_entropy and torch.is_grad_enabled(),
    }
    found = [name for name, bad in unsupported.items() if bad]
    if found:
        raise NotImplementedError(f"zero mismatch forward does not support: {', '.join(found)}")
    unwrapped = unwrap_model(model)
    _check_model(model, unwrapped)

    offsets = input_ids.offsets()
    seq_lens = offsets.diff().tolist()
    tokens = input_ids.values()
    device = tokens.device
    # each sequence's next-token labels: the labels shifted left within the sequence (the last one wraps around and is
    # not a response position)
    label_values = labels.values()
    targets = torch.roll(label_values, -1)
    targets[offsets[1:] - 1] = label_values[offsets[:-1]]
    starts = torch.repeat_interleave(offsets[:-1], torch.as_tensor(seq_lens, device=device))
    positions = torch.arange(tokens.shape[0], device=device) - starts
    log_probs, entropy = forward(
        unwrapped,
        hf_config,
        tokens,
        positions,
        offsets.to(torch.int32),
        seq_lens,
        targets,
        _rollout_vocab_size(hf_config.name_or_path),
        calculate_entropy,
    )
    output = {"log_probs": torch.nested.nested_tensor_from_jagged(log_probs, offsets=offsets)}
    if calculate_entropy:
        output["entropy"] = torch.nested.nested_tensor_from_jagged(entropy, offsets=offsets)
    return output


def get_forward_fn(hf_config):
    """Drop-in for ``get_mcore_forward_fused_model_engine_fn``."""
    if not any(a in _SUPPORTED_ARCHITECTURES for a in hf_config.architectures):
        raise NotImplementedError(
            f"zero mismatch forward supports {_SUPPORTED_ARCHITECTURES}, not {hf_config.architectures}"
        )
    return functools.partial(_forward, hf_config=hf_config)


def install() -> None:
    """Make the Megatron engine's fused forward the zero mismatch forward in this process (idempotent)."""
    import verl.workers.engine.megatron.models as models

    models.get_mcore_forward_fused_model_engine_fn = get_forward_fn
