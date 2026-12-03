# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 model — hardware-isolated entry point.

The implementation lives under `nvidia/` and `amd/`; this module picks the
right one for the current platform on first access, so routing can read the
platform folders' `MODEL_INFO` declarations without importing model code.
(Mirrors `vllm.models.minimax_m3`.)

On XPU, Kimi-Linear uses the reference KDA/MLA path in `amd/linear.py`
instead of the NVIDIA-specific fused attention kernels. TPU plugins import the
shared ``common`` modules through this package but register their own classes.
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
        raise AttributeError(name)
    from vllm.platforms import current_platform

    if current_platform.device_type == "tpu":
        raise AttributeError(name)
    rocm, xpu = current_platform.is_rocm(), current_platform.is_xpu()
    if name == "KimiLinearForCausalLM" and (rocm or xpu):
        from .amd.linear import KimiLinearForCausalLM

        return KimiLinearForCausalLM
    if name == "KimiK3MTP":
        if rocm:
            from .amd.mtp import KimiK3MTP
        else:
            from .nvidia.mtp import KimiK3MTP
        return KimiK3MTP
    if rocm:
        from .amd import model
    else:
        from .nvidia import model
    return getattr(model, name)
