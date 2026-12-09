# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 hardware-isolated entry point. Import-light: classes load on first
access from the current platform's folder, so routing can read the platform
folders' `SPECIALIZED` lists."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .common.vl_model import DeepseekV4ForConditionalGeneration
    from .nvidia.dspark import DSparkDeepseekV4ForCausalLM
    from .nvidia.model import DeepseekV4ForCausalLM
    from .nvidia.mtp import DeepSeekV4MTP
    from .quant_config import DeepseekV4FP8Config

__all__ = [
    "DSparkDeepseekV4ForCausalLM",
    "DeepSeekV4MTP",
    "DeepseekV4FP8Config",
    "DeepseekV4ForCausalLM",
    "DeepseekV4ForConditionalGeneration",
]

# name -> module (relative to this package) per platform.
_MODULES = {
    "rocm": {
        "DSparkDeepseekV4ForCausalLM": ".amd.dspark",
        "DeepseekV4ForCausalLM": ".amd.model",
        "DeepSeekV4MTP": ".amd.mtp",
        "DeepseekV4ForConditionalGeneration": ".common.vl_model",
    },
    "xpu": {
        "DSparkDeepseekV4ForCausalLM": ".xpu.dspark",
        "DeepseekV4ForCausalLM": ".xpu.model",
        "DeepSeekV4MTP": ".xpu.mtp",
        "DeepseekV4ForConditionalGeneration": ".vl_stub",
    },
    "cpu": {
        "DSparkDeepseekV4ForCausalLM": ".cpu.dspark",
        "DeepseekV4ForCausalLM": ".cpu.model",
        "DeepSeekV4MTP": ".cpu.mtp",
        "DeepseekV4ForConditionalGeneration": ".vl_stub",
    },
    "cuda": {
        "DSparkDeepseekV4ForCausalLM": ".nvidia.dspark",
        "DeepseekV4ForCausalLM": ".nvidia.model",
        "DeepSeekV4MTP": ".nvidia.mtp",
        "DeepseekV4ForConditionalGeneration": ".common.vl_model",
    },
}


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    if name == "DeepseekV4FP8Config":
        from .quant_config import DeepseekV4FP8Config

        return DeepseekV4FP8Config
    from vllm.platforms import current_platform

    platform = next(
        (p for p in ("rocm", "xpu", "cpu") if getattr(current_platform, f"is_{p}")()),
        "cuda",
    )
    return getattr(importlib.import_module(_MODULES[platform][name], __name__), name)
