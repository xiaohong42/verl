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
"""Zero mismatch: the Megatron engine computes log-probs bitwise equal to the vLLM rollout's.

Under ``VLLM_BATCH_INVARIANT=1`` vLLM's kernels give every token the same result whatever else is in the batch, so a
training forward that calls the same kernels in the same order reproduces the rollout's log-probs exactly, in the
forward-only scoring (old and reference log-probs) and in the actor update's forward alike. The package is layered:

- :mod:`.ops`: operators whose forward is vLLM's kernel and whose backward differentiates a PyTorch reference;
- :mod:`.qwen3_moe`: the Qwen3-MoE forward assembled from them over a Megatron-Core model's parameters;
- :mod:`.forward`: the replacement of the engine's fused forward; importing :mod:`.enable` installs it, e.g. with
  ``actor_rollout_ref.model.external_lib=verl.workers.engine.megatron.zero_mismatch.enable``.

The rollout must run vLLM batch invariant with the Triton attention backend; the engine needs
``use_fused_kernels=True`` (the replaced entry point) and tensor, pipeline, context and expert parallel size 1.
"""
