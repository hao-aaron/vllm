# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import ModelState


def init_model_state(
    vllm_config: VllmConfig,
    model: nn.Module,
    encoder_cache: EncoderCache | None,
    device: torch.device,
) -> ModelState:
    """The `Model` interface the runner talks to: core's automatic wrapper for
    the model's kind, dispatching to a `vllm.models.model.Model`'s own hooks."""
    from vllm.models.model import Model

    outer = model if isinstance(model, Model) else None
    # A wrapper's language model may be a Model of its own.
    language_model = getattr(model, "get_language_model", lambda: None)()
    inner = (
        language_model
        if isinstance(language_model, Model) and language_model is not model
        else None
    )
    cls = resolve_model_state_cls(vllm_config, model)
    if outer is not None or inner is not None:
        from vllm.v1.worker.gpu.model_states.specialized import dispatching

        cls = dispatching(
            cls,
            None if outer is None else type(outer),
            None if inner is None else type(inner),
        )

    state = cls(vllm_config, model, encoder_cache, device)
    if outer is not None or inner is not None:
        state.bind(outer, inner, cls.__mro__[1])
    # Reject enable_prompt_embeds for states that would silently ignore it.
    if (
        vllm_config.model_config.enable_prompt_embeds
        and not state.supports_prompt_embeds
    ):
        raise ValueError(f"--enable-prompt-embeds not supported with {cls.__name__}.")
    return state


def resolve_model_state_cls(
    vllm_config: VllmConfig, model: nn.Module
) -> type[ModelState]:
    """Core's state class for the model's kind, derived from its declared
    `kind` and `attn_type`."""
    mc = vllm_config.model_config
    if mc.is_encoder_decoder:
        from vllm.v1.worker.gpu.model_states.encoder_decoder import (
            EncoderDecoderModelState,
        )

        return EncoderDecoderModelState
    if mc.is_hybrid or mc.is_attention_free:
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        return MambaHybridModelState
    if mc.attn_type == "encoder_only":
        from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

        return EncoderOnlyModelState

    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    return DefaultModelState
