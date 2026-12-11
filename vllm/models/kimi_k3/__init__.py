# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 model — hardware-isolated entry point.

The implementation lives under `nvidia/`, `amd/`, and `xpu/`; the public classes
used by the model registry load from the current platform's folder on first
access, so routing can read the platform folders without importing the model.

On XPU, Kimi-Linear, K3 and MTP use independent reference implementations,
reusing the portable NVIDIA KDA kernels.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .nvidia.model import KimiK3ForConditionalGeneration, KimiLinearForCausalLM
    from .nvidia.mtp import KimiK3MTP

__all__ = [
    "KimiK3ForConditionalGeneration",
    "KimiK3MTP",
    "KimiLinearForCausalLM",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms import current_platform

    if current_platform.device_type == "tpu":
        raise AttributeError(f"{name} is not available on TPU")
    if current_platform.is_rocm():
        from .amd.linear import KimiLinearForCausalLM
        from .amd.model import KimiK3ForConditionalGeneration
        from .amd.mtp import KimiK3MTP
    elif current_platform.is_xpu():
        from .xpu.linear import KimiLinearForCausalLM
        from .xpu.model import KimiK3ForConditionalGeneration
        from .xpu.mtp import KimiK3MTP
    else:
        from .nvidia.model import KimiK3ForConditionalGeneration, KimiLinearForCausalLM
        from .nvidia.mtp import KimiK3MTP
    return {
        "KimiK3ForConditionalGeneration": KimiK3ForConditionalGeneration,
        "KimiK3MTP": KimiK3MTP,
        "KimiLinearForCausalLM": KimiLinearForCausalLM,
    }[name]
