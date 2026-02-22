# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# coding=utf-8
# Copyright 2023-present the HuggingFace Inc. team.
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

# ============================================================================
# JITTOR VERSION - Converted from PyTorch
# ============================================================================

import importlib
import math
import re
import warnings
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Optional, Union

import jittor as jt
from jittor import nn, Module

from ..utils import PeftConfig, PeftType, transpose


class Fp16SafeDropout(Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def execute(self, x):
        if not self.is_train or self.p == 0.0:
            return x
        keep_prob = 1.0 - self.p
        mask = (jt.rand(x.shape) >= self.p).cast(x.dtype).stop_fuse()
        scale = jt.array([1.0 / keep_prob]).cast(x.dtype).stop_grad()
        return x * mask * scale


# Import LinearNoInit from jittor_llama for isinstance checks
try:
    from jittor_llama import LinearNoInit
except ImportError:
    LinearNoInit = None  # Fallback if not available


def is_linear_layer(module):
    """Check if module is a linear layer (nn.Linear or LinearNoInit)"""
    if isinstance(module, nn.Linear):
        return True
    if LinearNoInit is not None and isinstance(module, LinearNoInit):
        return True
    # Also check by attributes for duck typing
    return hasattr(module, 'in_features') and hasattr(module, 'out_features') and hasattr(module, 'weight')


def is_bnb_available():
    # bitsandbytes not supported in Jittor
    return False


@dataclass
class DoraConfig(PeftConfig):
    """
    This is the configuration class to store the configuration of a [`~peft.Lora`].

    Args:
        r (`int`): Lora attention dimension
        target_modules (`Union[List[str],str]`): The names of the modules to apply Lora to.
        lora_alpha (`float`): The alpha parameter for Lora scaling.
        lora_dropout (`float`): The dropout probability for Lora layers.
        merge_weights (`bool`):
            Whether to merge the weights of the Lora layers with the base transformer model in `eval` mode.
        fan_in_fan_out (`bool`): Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        enable_lora ( `List[bool]`): Used with `lora.MergedLinear`.
        bias (`str`): Bias type for Lora. Can be 'none', 'all' or 'lora_only'
        modules_to_save (`List[str]`):List of modules apart from LoRA layers to be set as trainable
            and saved in the final checkpoint.
    """

    r: int = field(default=8, metadata={"help": "Lora attention dimension"})
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or regex expression of the module names to replace with Lora."
            "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$' "
        },
    )
    lora_alpha: int = field(default=None, metadata={"help": "Lora alpha"})
    lora_dropout: float = field(default=None, metadata={"help": "Lora dropout"})
    dora_simple: bool = field(
        default=True, metadata={"help": "Whether to apply simple dora ver to save up GPU memory"}
    )
    Wdecompose_target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or regex expression of the module names to only tune the magnitude part"
            "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$' "
        },
    )
    merge_weights: bool = field(
        default=False, metadata={"help": "Merge weights of the original model and the Lora model"}
    )
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    enable_lora: Optional[List[bool]] = field(default=None, metadata={"help": "Used with `lora.MergedLinear`."})
    bias: str = field(default="none", metadata={"help": "Bias type for Lora. Can be 'none', 'all' or 'lora_only'"})
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from LoRA layers to be set as trainable and saved in the final checkpoint. "
            "For example, in Sequence Classification or Token Classification tasks, "
            "the final layer `classifier/score` are randomly initialized and as such need to be trainable and saved."
        },
    )

    def __post_init__(self):
        self.peft_type = PeftType.DORA


class DoraModel(Module):
    """
    Creates Low Rank Adapter (Lora) model from a pretrained transformers model.

    Args:
        model ([`transformers.PreTrainedModel`]): The model to be adapted.
        config ([`LoraConfig`]): The configuration of the Lora model.

    Returns:
        `jt.Module`: The Lora model.

    Example::

        >>> from transformers import AutoModelForSeq2SeqLM, LoraConfig >>> from peft import LoraModel, LoraConfig >>>
        config = LoraConfig(
            peft_type="LORA", task_type="SEQ_2_SEQ_LM", r=8, lora_alpha=32, target_modules=["q", "v"],
            lora_dropout=0.01, )
        >>> model = AutoModelForSeq2SeqLM.from_pretrained("t5-base") >>> lora_model = LoraModel(config, model)

    **Attributes**:
        - **model** ([`transformers.PreTrainedModel`]) -- The model to be adapted.
        - **peft_config** ([`LoraConfig`]): The configuration of the Lora model.
    """

    def __init__(self, config, model):
        super().__init__()
        self.peft_config = config
        self.model = model
        self._find_and_replace()
        mark_only_lora_as_trainable(self.model, self.peft_config.bias)
        self.execute = self.model.execute

    def _find_and_replace(self):
        is_target_modules_in_base_model = False
        kwargs = {
            "r": self.peft_config.r,
            "lora_alpha": self.peft_config.lora_alpha,
            "lora_dropout": self.peft_config.lora_dropout,
            "fan_in_fan_out": self.peft_config.fan_in_fan_out,
            "merge_weights": self.peft_config.merge_weights or self.peft_config.inference_mode,
            "dora_simple": self.peft_config.dora_simple
        }
        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if isinstance(self.peft_config.target_modules, str):
                target_module_found = re.fullmatch(self.peft_config.target_modules, key)
            else:
                target_module_found = any(key.endswith(target_key) for target_key in self.peft_config.target_modules)

            if isinstance(self.peft_config.Wdecompose_target_modules, str):
                wdecompose_target_module_found = re.fullmatch(self.peft_config.Wdecompose_target_modules, key)
            elif self.peft_config.Wdecompose_target_modules == None:
                wdecompose_target_module_found = False
            else:
                wdecompose_target_module_found = any(key.endswith(target_key) for target_key in self.peft_config.Wdecompose_target_modules)


            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = self._get_submodules(key)
                bias = target.bias is not None

                if is_linear_layer(target) and self.peft_config.enable_lora is None:
                    new_module = Linear(target.in_features, target.out_features, bias=bias, **kwargs)
                elif self.peft_config.enable_lora is not None:
                    raise NotImplementedError

                self._replace_module(parent, target_name, new_module, target)

            elif wdecompose_target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = self._get_submodules(key)
                bias = target.bias is not None

                if is_linear_layer(target) and self.peft_config.enable_lora is None:
                    new_module = Linear(target.in_features, target.out_features, bias=bias, Wdecompose=True, **kwargs)
                elif self.peft_config.enable_lora is not None:
                    raise NotImplementedError
                self._replace_module(parent, target_name, new_module, target)


        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {self.peft_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _get_submodules(self, key):
        parent = self.model
        target_name = key.split(".")[-1]

        # Navigate to parent module
        for part in key.split(".")[:-1]:
            parent = getattr(parent, part)

        target = getattr(parent, target_name)
        return parent, target, target_name

    def _replace_module(self, parent_module, child_name, new_module, old_module):
        setattr(parent_module, child_name, new_module)

        # Copy weight data (stop_grad: base weight is frozen, not part of backward graph)
        new_module.weight = old_module.weight.stop_grad()

        # Initialize magnitude from weight norm (cast to fp16 to match LoRA params)
        with jt.no_grad():
            weight_norm = jt.norm(new_module.weight.detach(), p=2, dim=1, keepdim=True)
            new_module.weight_m_wdecomp.weight = weight_norm.cast("float16")
        # Vars created under jt.no_grad() lose gradient tracking;
        # explicitly re-enable so m_weight is trainable during DoRA training.
        new_module.weight_m_wdecomp.weight.start_grad()

        if old_module.bias is not None:
            new_module.bias = old_module.bias.stop_grad()

    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to Module's logic
        except AttributeError:
            return getattr(self.model, name)

    @property
    def modules_to_save(self):
        return None

    def get_peft_config_as_dict(self, inference: bool = False):
        config = {k: v.value if isinstance(v, Enum) else v for k, v in asdict(self.peft_config).items()}
        if inference:
            config["inference_mode"] = True
        return config

    def _set_adapter_layers(self, enabled=True):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.disable_adapters = False if enabled else True

    def enable_adapter_layers(self):
        self._set_adapter_layers(enabled=True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(enabled=False)


# Below code is based on https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# and modified to work with Jittor


#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------


# had to adapt it for `lora_only` to work
def mark_only_lora_as_trainable(model: Module, bias: str = "none") -> None:
    for n, p in model.named_parameters():
        if "lora_" not in n and "weight_m_wdecomp" not in n:
            p.requires_grad = False
    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoraLayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise NotImplementedError


class LoraLayer:
    def __init__(
        self,
        r: int,
        lora_alpha: int,
        lora_dropout: float,
        merge_weights: bool,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout — use Fp16SafeDropout to avoid fp32 promotion
        if lora_dropout > 0.0:
            self.lora_dropout = Fp16SafeDropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights = merge_weights
        self.disable_adapters = False


class Linear(nn.Linear, LoraLayer):
    # Lora implemented in a dense layer
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = True,
        Wdecompose: bool = False,
        dora_simple: bool = True,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=merge_weights)

        self.weight_m_wdecomp = nn.Linear(1, out_features, bias=False)  # shape: out_features, 1

        self.fan_in_fan_out = fan_in_fan_out
        self.Wdecompose = Wdecompose  # whether to tune only the magnitude component of Wdecompose or not
        self.dora_simple = dora_simple  # whether to use dora simple to save up GPU memory
        if self.Wdecompose == False:
            if r > 0:
                self.lora_A = nn.Linear(in_features, r, bias=False)
                self.lora_B = nn.Linear(r, out_features, bias=False)
                self.scaling = self.lora_alpha / self.r
                # Freezing the pre-trained weight matrix

        self.weight.requires_grad = False
        self.reset_parameters()
        if fan_in_fan_out:
            # Jittor: use direct assignment instead of .data =
            self.weight = self.weight.transpose()

    def reset_parameters(self):
        if hasattr(self, "lora_A"):
            fan_in = self.lora_A.weight.shape[1]
            bound = 1.0 / math.sqrt(fan_in)
            with jt.no_grad():
                self.lora_A.weight = jt.init.uniform(self.lora_A.weight.shape, "float32", -bound, bound).cast("float16")
                self.lora_B.weight = jt.zeros(self.lora_B.weight.shape).cast("float16")
            self.lora_A.weight.start_grad()
            self.lora_B.weight.start_grad()

    def train(self, mode: bool = True):
        self.is_train = mode
        if self.Wdecompose == False:
            self.lora_A.is_train = mode
            self.lora_B.is_train = mode
        self.weight_m_wdecomp.is_train = mode
        if hasattr(self.lora_dropout, 'is_train'):
            self.lora_dropout.is_train = mode

        if not mode and self.merge_weights and not self.merged:
            if self.Wdecompose:
                w_fp32 = self.weight.float32()
                weight_norm = jt.norm(w_fp32, p=2, dim=1, keepdim=True)
                norm_scale = self.weight_m_wdecomp.weight.float32() / weight_norm
                weight = (norm_scale * w_fp32).cast(self.weight.dtype)
                self.weight = weight.detach().stop_grad()
            else:
                if self.r > 0:
                    lora_delta = transpose(
                        self.lora_B.weight.float32() @ self.lora_A.weight.float32(),
                        fan_in_fan_out=self.fan_in_fan_out
                    ) * self.scaling
                    new_weight_v = self.weight.float32() + lora_delta
                    weight_norm = jt.norm(new_weight_v, p=2, dim=1, keepdim=True)
                    weight = (self.weight_m_wdecomp.weight.float32() / weight_norm) * new_weight_v
                    self.weight = weight.cast(self.weight.dtype).detach().stop_grad()
            self.merged = True
        elif self.merge_weights and self.merged:
            raise NotImplementedError

    def eval(self):
        # Call train(False) to trigger weight merging
        self.train(mode=False)


    def execute(self, x: jt.Var):
        # Fast path: merged weights - skip all DoRA overhead, just do matmul
        if self.merged:
            if x.dtype != self.weight.dtype:
                x = x.cast(self.weight.dtype)
            if self.fan_in_fan_out:
                return jt.nn.linear(x, self.weight.transpose(0, 1), self.bias)
            return jt.nn.linear(x, self.weight, self.bias)

        previous_dtype = self.weight.dtype  # float16

        # Ensure input matches weight dtype
        if x.dtype != previous_dtype:
            x = x.cast(previous_dtype)

        if self.disable_adapters:
            raise NotImplementedError

        elif self.Wdecompose and not self.merged:
            # Only magnitude tuning (no LoRA).
            # Compute weight norm fully outside the gradient graph so that no
            # fp32 intermediate shares tensors with the fp16 backward graph.
            # This prevents Jittor's operator fusion from mixing fp32 norm nodes
            # with fp16 matmul backward nodes (cublas dtype mismatch).
            with jt.no_grad():
                _wn = jt.norm(self.weight.float32(), p=2, dim=1).cast(previous_dtype)
            _wn.stop_grad()
            eps = jt.array([1e-6]).cast(previous_dtype).stop_grad()
            _wn = jt.maximum(_wn, eps)

            # cast to fp16: after optimizer.step() magnitude may be fp32;
            # differentiable cast lets gradients flow back to fp32 param.
            m_fp16 = self.weight_m_wdecomp.weight.cast(previous_dtype).view(-1)
            norm_scale = (m_fp16 / _wn)

            org_result = jt.nn.linear(x, transpose(self.weight, self.fan_in_fan_out))

            dropout_x = self.lora_dropout(x)
            if dropout_x.dtype != previous_dtype:
                dropout_x = dropout_x.cast(previous_dtype)
            linear_result = jt.nn.linear(dropout_x, transpose(self.weight, self.fan_in_fan_out))

            # Algebraic rewrite: (norm_scale - 1) * linear = norm_scale * linear - linear
            # Avoids creating a Python-float constant node in the computation graph
            # whose .cast() backward could inject fp32 into Jittor's fused operators.
            result = org_result - linear_result + norm_scale * linear_result

            if self.bias is not None:
                result = result + self.bias.cast(previous_dtype).view(1, -1).expand_as(result)

        elif self.r > 0 and not self.merged:
            # DoRA: magnitude + direction (LoRA).
            # KEY DESIGN: keep the norm computation (which needs fp32 internally)
            # fully OUTSIDE the gradient graph (jt.no_grad) for dora_simple mode.
            # This prevents Jittor's operator fusion from mixing fp32 norm nodes
            # with fp16 matmul backward nodes, which causes cublas dtype errors.
            if self.dora_simple:
                with jt.no_grad():
                    # Keep denominator consistent with actual fp16 forward path.
                    # If LoRA params are optimizer-held in fp32, computing norm on
                    # pure-fp32 weights can drift from fp16 matmul behavior and
                    # amplify norm_scale jitter.
                    scaling_fp16 = jt.array([self.scaling]).cast(previous_dtype).stop_grad()
                    _new_wv = self.weight.cast(previous_dtype) + (
                        self.lora_B.weight.cast(previous_dtype) @
                        self.lora_A.weight.cast(previous_dtype)
                    ) * scaling_fp16
                    _nv = jt.norm(_new_wv.float32(), p=2, dim=1).cast(previous_dtype)
                _nv.stop_grad()
            else:
                scaling_fp16 = jt.array([self.scaling]).cast(previous_dtype).stop_grad()
                _new_wv = self.weight + (self.lora_B.weight.cast(previous_dtype) @ self.lora_A.weight.cast(previous_dtype)) * scaling_fp16
                _nv = jt.norm(_new_wv.float32(), p=2, dim=1).cast(previous_dtype)
            eps = jt.array([1e-6]).cast(previous_dtype).stop_grad()
            _nv = jt.maximum(_nv, eps)

            # cast to fp16: after optimizer.step() magnitude may be fp32
            m_fp16 = self.weight_m_wdecomp.weight.cast(previous_dtype).view(-1)
            norm_scale = (m_fp16 / _nv)

            # Base weight matmuls (fp16 @ fp16, frozen weight, no trainable params)
            org_result = jt.nn.linear(x, transpose(self.weight, self.fan_in_fan_out))

            dropout_x = self.lora_dropout(x)
            if dropout_x.dtype != previous_dtype:
                dropout_x = dropout_x.cast(previous_dtype)
            linear_result = jt.nn.linear(dropout_x, transpose(self.weight, self.fan_in_fan_out))

            lora_out = jt.nn.linear(
                jt.nn.linear(dropout_x.float32(), self.lora_A.weight),
                self.lora_B.weight
            ).cast(previous_dtype).stop_fuse()

            scaling_fp16 = jt.array([self.scaling]).cast(previous_dtype).stop_grad()
            result = org_result - linear_result + norm_scale * linear_result
            result = result + norm_scale * lora_out * scaling_fp16

            if self.bias is not None:
                result = result + self.bias.cast(previous_dtype).view(1, -1).expand_as(result)

        else:
            result = jt.nn.linear(x, transpose(self.weight, self.fan_in_fan_out), self.bias)

        return result.stop_fuse()


class MergedLinear(nn.Linear, LoraLayer):
    # Lora implemented in a dense layer
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        enable_lora: List[bool] = [False],
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        **kwargs,
    ):
        raise NotImplementedError("MergedLinear not implemented for Jittor")
