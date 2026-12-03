# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`Model`, the interface core calls on every model, and `options()`."""

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from vllm.config import VllmConfig

T = TypeVar("T")

# Per-step hooks, with `ModelState`'s names and signatures. Each default runs
# core's state for the model's kind (default, hybrid, encoder-decoder,
# encoder-only); an override replaces it and reaches the default via super().
HOOKS = (
    "initialize_kv_cache",
    "add_request",
    "remove_request",
    "apply_staged_writes",
    "capture_inner_cudagraphs",
    "postprocess_state",
    "prepare_inputs",
    "prepare_dummy_inputs",
    "prepare_attn",
    "custom_sampler",
)
# Called once by core: `warmup()` before memory profiling (the speculator's
# after it), `warmup_kernels(run)` before graph capture.
LIFECYCLE = ("warmup", "warmup_kernels")
# Runner facts read off the model; the default is the kind's value.
FACTS = (
    "supports_prompt_embeds",
    "num_new_sampled_tokens_per_step",
    "positions_depend_on_encoder",
)


class Model(nn.Module):
    """An `nn.Module` that owns its run-time state and hooks.

    A general model with specialized directories inherits it; a directory
    subclasses its general model. Core adapts plain modules by their kind.
    """

    def _bound(self) -> tuple[Any, type]:
        core = self.__dict__.get("_core")
        if core is None:
            raise RuntimeError(f"{type(self).__name__}: core has not bound it yet")
        return core

    def _kind_fact(self, name: str) -> Any:
        core = self.__dict__.get("_core")
        if core is None:
            from vllm.v1.worker.gpu.model_states.interface import ModelState

            return getattr(ModelState, name)
        state, kind = core
        return state.__dict__.get(f"_kind_{name}", getattr(kind, name))

    # Runner values, read-only, derived as core's state derives them.
    @property
    def max_num_reqs(self) -> int:
        return self._bound()[0].vllm_config.scheduler_config.max_num_seqs

    @property
    def max_num_tokens(self) -> int:
        return self._bound()[0].vllm_config.scheduler_config.max_num_batched_tokens

    @property
    def device(self) -> torch.device:
        return self._bound()[0].device

    # Runner facts; a subclass may override with an attribute or property.
    @property
    def supports_prompt_embeds(self) -> bool:
        return self._kind_fact("supports_prompt_embeds")

    @property
    def num_new_sampled_tokens_per_step(self) -> int:
        return self._kind_fact("num_new_sampled_tokens_per_step")

    @property
    def positions_depend_on_encoder(self) -> bool:
        return self._kind_fact("positions_depend_on_encoder")

    def process_weights_after_loading(self) -> None:
        """Derived weights, after quantization processing, on load and on every
        reload. An override calls super() first."""
        fn = getattr(super(), "process_weights_after_loading", None)
        if fn is not None:
            fn()

    def warmup(self) -> None:
        """Once, before memory profiling: per-batch buffers, JIT, autotune.
        Overrides call super() first; not rerun on reload."""
        self._call_default("warmup")

    def warmup_kernels(self, run: Callable[..., bool]) -> None:
        """After the KV cache is bound, before capture, inside FlashInfer's
        autotune context; again on re-warm. `run(num_tokens, num_reqs,
        num_decode_tokens_per_req=1)` executes one dummy engine step."""
        self._call_default("warmup_kernels", run)

    def _call_default(self, name: str, *args: Any, **kwargs: Any) -> Any:
        state, kind = self._bound()
        return getattr(kind, name)(state, *args, **kwargs)

    # Accessors core reads instead of attributes. Defaults read the general
    # class's own accessor when it has one, else the conventional attributes.
    def get_language_model(self) -> nn.Module:
        fn = getattr(super(), "get_language_model", None)
        return fn() if fn is not None else self

    def get_lm_head(self) -> nn.Module | None:
        fn = getattr(super(), "get_lm_head", None)
        if fn is not None:
            return fn()
        return getattr(self.get_language_model(), "lm_head", None)

    def get_embedding_layer(self) -> nn.Module | None:
        fn = getattr(super(), "get_embedding_layer", None)
        if fn is not None:
            return fn()
        lm = self.get_language_model()
        inner = getattr(lm, "model", lm)
        return getattr(inner, "embed_tokens", None) or getattr(inner, "embedding", None)


def _default_hook(name: str):
    def hook(self: Model, *args: Any, **kwargs: Any) -> Any:
        return self._call_default(name, *args, **kwargs)

    hook.__name__ = hook.__qualname__ = name
    hook.__doc__ = f"`ModelState.{name}`; defaults to core's for this model's kind."
    return hook


for _name in HOOKS:
    setattr(Model, _name, _default_hook(_name))


def overridden(cls: type, name: str) -> bool:
    """Whether `cls` replaces `Model`'s default for hook or fact `name`."""
    return getattr(cls, name, None) is not Model.__dict__.get(name)


def options(vllm_config: "VllmConfig", cls: type[T]) -> T:
    """An instance of the options dataclass `cls`, filled from the
    --model-options keys it declares; startup already rejected unknown keys."""
    given = vllm_config.model_config.model_options or {}
    names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    return cls(**{k: v for k, v in given.items() if k in names})
