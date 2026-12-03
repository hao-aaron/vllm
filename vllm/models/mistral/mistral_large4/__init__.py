# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 platform entry point.

The implementation lives under `nvidia/` and `amd/`; this module picks the one
for the current platform on first access, so routing can read the platform
folders' `MODEL_INFO` declarations without importing model code.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .nvidia.dspark import MistralLarge4DSparkForCausalLM
    from .nvidia.model import MistralLarge4ForCausalLM

__all__ = ["MistralLarge4DSparkForCausalLM", "MistralLarge4ForCausalLM"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    from vllm.platforms import current_platform

    if current_platform.is_cuda():
        from .nvidia import dspark, model
    elif current_platform.is_rocm():
        from .amd import dspark, model
    else:
        raise NotImplementedError(
            "Mistral Large 4 is only supported on NVIDIA and AMD GPUs."
        )
    return getattr(dspark if "DSpark" in name else model, name)
