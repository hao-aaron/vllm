# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 platform entry point.

The implementation lives under `nvidia/` and `amd/`; this module picks the one
for the current platform on first access, so routing can read the platform
folders' `SPECIALIZED` lists without importing model code.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .nvidia.dspark import MistralLarge4DSparkForCausalLM
    from .nvidia.model import MistralLarge4ForCausalLM

__all__ = ["MistralLarge4DSparkForCausalLM", "MistralLarge4ForCausalLM"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms import current_platform

    if current_platform.is_cuda():
        from .nvidia.dspark import MistralLarge4DSparkForCausalLM
        from .nvidia.model import MistralLarge4ForCausalLM
    elif current_platform.is_rocm():
        from .amd.dspark import MistralLarge4DSparkForCausalLM
        from .amd.model import MistralLarge4ForCausalLM
    else:
        raise NotImplementedError(
            "Mistral Large 4 is only supported on NVIDIA and AMD GPUs."
        )
    return {
        "MistralLarge4DSparkForCausalLM": MistralLarge4DSparkForCausalLM,
        "MistralLarge4ForCausalLM": MistralLarge4ForCausalLM,
    }[name]
