# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core's automatic wrapper dispatching to a `vllm.models.model.Model`'s hooks."""

import functools
from typing import Any

from vllm.models.model import FACTS, HOOKS, LIFECYCLE, Model, overridden
from vllm.v1.worker.gpu.model_states.interface import ModelState


def _forward(owner: str, name: str):
    def hook(self, *args: Any, **kwargs: Any) -> Any:
        return getattr(getattr(self, owner), name)(*args, **kwargs)

    hook.__name__ = hook.__qualname__ = name
    return hook


def _fact(base: type, owner: str, name: str) -> property:
    """Reads the model's value once bound; the kind's own value is kept for the
    model's super()."""
    key = f"_kind_{name}"

    def get(self) -> Any:
        model = getattr(self, owner)
        if model is None:
            return self.__dict__.get(key, getattr(base, name))
        return getattr(model, name)

    def set(self, value: Any) -> None:
        self.__dict__[key] = value

    return property(get, set)


@functools.cache
def dispatching(
    base: type[ModelState],
    outer_cls: type[Model] | None,
    inner_cls: type[Model] | None = None,
) -> type[ModelState]:
    """`base` with each hook and fact routed to the outer model if it overrides
    it, else to its language model (`inner_cls`) if that overrides it."""
    attrs: dict[str, Any] = {}
    for n in HOOKS + LIFECYCLE + FACTS:
        if outer_cls is not None and overridden(outer_cls, n):
            owner = "outer_model"
        elif inner_cls is not None and overridden(inner_cls, n):
            owner = "inner_model"
        else:
            continue
        attrs[n] = _fact(base, owner, n) if n in FACTS else _forward(owner, n)
    # Models not yet bound read the kind's facts until bind().
    attrs["outer_model"] = attrs["inner_model"] = None

    def bind(self, outer: Model | None, inner: Model | None, kind: type) -> None:
        self.outer_model, self.inner_model = outer, inner
        # Each model's super() calls reach the kind's own implementation.
        for m in (outer, inner):
            if m is not None:
                m.__dict__["_core"] = (self, kind)

    attrs["bind"] = bind
    name = (outer_cls or inner_cls).__name__  # type: ignore[union-attr]
    return type(f"{name}State", (base,), attrs)
