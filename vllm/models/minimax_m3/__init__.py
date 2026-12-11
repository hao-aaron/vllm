# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 model — hardware-isolated entry point.

The implementation lives under `nvidia/` and `amd/`; the model classes load on
first access from the current platform's folder, so routing can read the
platform folders without importing a model.
"""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nvidia.model import (
        MiniMaxM3SparseForCausalLM,
        MiniMaxM3SparseForConditionalGeneration,
    )
    from .nvidia.mtp import MiniMaxM3MTP

__all__ = [
    "MiniMaxM3MTP",
    "MiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
]

_MODULES = {
    "MiniMaxM3MTP": "mtp",
    "MiniMaxM3SparseForCausalLM": "model",
    "MiniMaxM3SparseForConditionalGeneration": "model",
}


def __getattr__(name: str):
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms import current_platform

    platform = "amd" if current_platform.is_rocm() else "nvidia"
    return getattr(importlib.import_module(f".{platform}.{module}", __name__), name)
