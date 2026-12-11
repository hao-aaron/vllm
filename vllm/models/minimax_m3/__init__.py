# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 model — hardware-isolated entry point.

The implementation lives under `nvidia/` and `amd/`; the public classes used by
the model registry load on first access from the current platform's folder, so
routing reads the platform folders' `SPECIALIZED` lists without them.
"""

from typing import TYPE_CHECKING, Any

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


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        from .amd.model import (
            MiniMaxM3SparseForCausalLM,
            MiniMaxM3SparseForConditionalGeneration,
        )
        from .amd.mtp import MiniMaxM3MTP
    else:
        from .nvidia.model import (
            MiniMaxM3SparseForCausalLM,
            MiniMaxM3SparseForConditionalGeneration,
        )
        from .nvidia.mtp import MiniMaxM3MTP
    return {
        "MiniMaxM3MTP": MiniMaxM3MTP,
        "MiniMaxM3SparseForCausalLM": MiniMaxM3SparseForCausalLM,
        "MiniMaxM3SparseForConditionalGeneration": (
            MiniMaxM3SparseForConditionalGeneration
        ),
    }[name]
