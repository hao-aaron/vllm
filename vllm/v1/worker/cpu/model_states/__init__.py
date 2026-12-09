# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.cpu.encoder_cache import EncoderCache
from vllm.v1.worker.cpu.model_states.interface import ModelState

# Model hooks the CPU runner may skip: GPU warmup only. Any other override
# would change results, so it is refused.
_CPU_SKIPPED_HOOKS = ("warmup", "warmup_kernels", "initialize_kv_cache")


def init_model_state(
    vllm_config: VllmConfig,
    model: nn.Module,
    encoder_cache: EncoderCache | None,
    device: torch.device,
) -> ModelState:
    cls = resolve_model_state_cls(vllm_config, model)
    return cls(vllm_config, model, encoder_cache, device)


def resolve_model_state_cls(
    vllm_config: VllmConfig, model: nn.Module
) -> type[ModelState]:
    # The CPU runner calls no Model hooks.
    from vllm.models.model import HOOKS, LIFECYCLE, Model, overridden

    language_model = getattr(model, "get_language_model", lambda: model)()
    for m in (model, language_model):
        if not isinstance(m, Model):
            continue
        hooks = [
            n
            for n in HOOKS + LIFECYCLE
            if n not in _CPU_SKIPPED_HOOKS and overridden(type(m), n)
        ]
        if hooks:
            raise ValueError(
                f"Model hooks {hooks} of {type(m).__name__} are not supported "
                "by CPU Model Runner V2 without Triton."
            )

    # The kind, from the declared `kind` and `attn_type`, as on GPU.
    mc = vllm_config.model_config
    if mc.is_encoder_decoder:
        from vllm.v1.worker.cpu.model_states.encoder_decoder import (
            EncoderDecoderModelState,
        )

        return EncoderDecoderModelState
    if mc.is_hybrid or mc.is_attention_free:
        from vllm.v1.worker.cpu.model_states.mamba_hybrid import MambaHybridModelState

        return MambaHybridModelState
    if mc.attn_type == "encoder_only":
        from vllm.v1.worker.cpu.model_states.encoder_only import EncoderOnlyModelState

        return EncoderOnlyModelState

    from vllm.v1.worker.cpu.model_states.default import DefaultModelState

    return DefaultModelState
