# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 hardware-isolated model entry point. Import-light: classes load
on first access, so routing can read the platform folders' `SPECIALIZED` lists."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .nvidia.dspark import DSparkDeepseekV4ForCausalLM
    from .nvidia.vl_model import DeepseekV41ForCausalLM
    from .quant_config import DeepseekV4FP8Config

__all__ = [
    "DSparkDeepseekV4ForCausalLM",
    "DeepseekV4FP8Config",
    "DeepseekV41ForCausalLM",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    if name == "DeepseekV4FP8Config":
        from .quant_config import DeepseekV4FP8Config

        return DeepseekV4FP8Config
    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        from .amd import dspark, vl_model
    else:
        from .nvidia import dspark, vl_model
    if name == "DSparkDeepseekV4ForCausalLM":
        return dspark.DSparkDeepseekV4ForCausalLM
    return vl_model.DeepseekV41ForCausalLM
