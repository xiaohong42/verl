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

"""Routed-expert W4A4 MXFP4 training: the switch, its Megatron overrides and the matching rollout export."""

from types import SimpleNamespace

import pytest

from verl.workers.engine.megatron.utils.real_mxfp4.config import pop_real_mxfp4_overrides, real_mxfp4_backward
from verl.workers.qat.low_precision import fp4_training_recipe, real_mxfp4_enabled, real_nvfp4_enabled

_MXFP4 = {"fp4": "e2m1", "fp4_recipe": "mxfp4"}


def test_fp4_recipe_selects_nvfp4_or_mxfp4():
    assert fp4_training_recipe({}) is None
    assert fp4_training_recipe({"fp4": "e2m1"}) == "nvfp4"
    assert fp4_training_recipe(_MXFP4) == "mxfp4"
    assert real_mxfp4_enabled(_MXFP4) and not real_nvfp4_enabled(_MXFP4)
    assert not real_mxfp4_enabled({"fp4": "e2m1"})
    with pytest.raises(ValueError, match="fp4_recipe in"):
        fp4_training_recipe({"fp4": "e2m1", "fp4_recipe": "custom"})


def test_recipe_keys_stay_out_of_megatron():
    overrides = {**_MXFP4, "fp4_backward": "mxfp4", "moe_router_dtype": "fp32"}
    assert pop_real_mxfp4_overrides(overrides) == "mxfp4"
    assert overrides == {"moe_router_dtype": "fp32"}
    assert pop_real_mxfp4_overrides(dict(_MXFP4)) == "dequantized"


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"fp4_backward": "high_precision"}, "fp4_backward must be one of"),
        ({"fp8": "e4m3"}, "cannot be combined with fp8"),
        ({"first_last_layers_bf16": True}, "covers every routed expert"),
        ({"fp4_param": True}, "keeps BF16 parameters"),
    ],
)
def test_unsupported_overrides_are_rejected(extra, message):
    with pytest.raises(ValueError, match=message):
        pop_real_mxfp4_overrides({**_MXFP4, **extra})
    with pytest.raises(ValueError, match="fp4_recipe=mxfp4"):
        pop_real_mxfp4_overrides({"fp4": "e2m1"})


def test_backward_defaults_to_dequantized():
    assert real_mxfp4_backward(_MXFP4) == "dequantized"
    assert real_mxfp4_backward({**_MXFP4, "fp4_backward": "mxfp4"}) == "mxfp4"


def test_w4a4_rollout_config_quantizes_expert_inputs_to_mxfp4():
    pytest.importorskip("compressed_tensors")
    from verl.workers.qat.quant_config import _group_schemes, _preset_of, build_compressed_tensors_config

    config = build_compressed_tensors_config(
        linear=None, moe="MXFP4", moe_activation="mxfp4", ignore=[], config_file=None
    )
    group = config["config_groups"]["group_moe"]
    assert group["weights"]["num_bits"] == 4 and group["weights"]["group_size"] == 32
    inputs = group["input_activations"]
    assert (inputs["num_bits"], inputs["type"], inputs["group_size"], inputs["dynamic"]) == (4, "float", 32, True)
    assert [_preset_of(scheme) for scheme in _group_schemes(config)] == [("MXFP4", "mxfp4")]
    # moe=MXFP4 alone still means MXFP8 expert inputs (W4A8)
    w4a8 = build_compressed_tensors_config(linear=None, moe="MXFP4", ignore=[], config_file=None)
    assert w4a8["config_groups"]["group_moe"]["input_activations"]["num_bits"] == 8


def _dispatch(moe_activation, ignore=()):
    from verl.workers.qat.compressed_tensors import dispatch_rollout_weight_quantizer

    quantization = SimpleNamespace(
        linear=None, moe="MXFP4", moe_activation=moe_activation, ignore=list(ignore), config_file=None
    )
    return dispatch_rollout_weight_quantizer(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"), local_path=None),
        rollout_config=SimpleNamespace(name="vllm", quantization=quantization),
        real_mxfp4=True,
    )


def test_mxfp4_training_needs_the_w4a4_rollout():
    pytest.importorskip("compressed_tensors")
    from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer

    assert isinstance(_dispatch("mxfp4"), CompressedTensorsWeightQuantizer)
    for activation in (None, "bf16"):
        with pytest.raises(ValueError, match="moe_activation=mxfp4"):
            _dispatch(activation)
    with pytest.raises(ValueError, match="no extra ignore patterns"):
        _dispatch("mxfp4", ignore=[r"re:.*layers\.0\.mlp\.experts\..*"])
