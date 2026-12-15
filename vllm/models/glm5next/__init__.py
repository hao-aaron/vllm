# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash. Import-light: model classes load on first access, so routing
reads the platform folders' `SPECIALIZED` lists without them."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .common.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
    from .common.mtp import Glm5NextMTP

__all__ = [
    "Glm5NextForCausalLM",
    "Glm5NextForConditionalGeneration",
    "Glm5NextMTP",
]


def __getattr__(name: str) -> Any:
    if name == "Glm5NextMTP":
        from .common.mtp import Glm5NextMTP

        return Glm5NextMTP
    if name in __all__:
        from .common import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
