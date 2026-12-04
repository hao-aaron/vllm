# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Begin and complete a checkpoint-format weight update (direct reload)."""

import torch

from vllm.config import ModelConfig
from vllm.logger import init_logger

from .direct import begin_direct_reload, finish_direct_reload

logger = init_logger(__name__)

__all__ = [
    "finalize_layerwise_reload",
    "finish_reload",
    "initialize_layerwise_reload",
    "start_reload",
    "weight_update_active",
]


_weight_update_active = False


def weight_update_active() -> bool:
    """Whether a weight update is running, when one `load_weights` call may hold
    only part of the checkpoint. Process-wide, so a module nested in the model
    passed to `start_reload` sees it too."""
    return _weight_update_active


def start_reload(model: torch.nn.Module) -> None:
    """Begin a weight update; raises, leaving the model untouched, if refused."""
    global _weight_update_active
    begin_direct_reload(model)
    _weight_update_active = True


def finish_reload(
    model: torch.nn.Module, model_config: ModelConfig, device: torch.device
) -> None:
    """Complete the weight update `start_reload` began."""
    global _weight_update_active
    _weight_update_active = False
    finish_direct_reload(model, model_config, device)


def _warn_deprecated(name: str, replacement: str) -> None:
    logger.warning_once(
        "%s is deprecated and will be removed in the next release: weight "
        "updates reload directly. Use %s instead.",
        name,
        replacement,
    )


def initialize_layerwise_reload(
    model: torch.nn.Module, *, defer_processing: bool = False
) -> None:
    """Deprecated alias of `start_reload`; processing always runs at finish."""
    _warn_deprecated("initialize_layerwise_reload", "start_reload")
    start_reload(model)


def finalize_layerwise_reload(
    model: torch.nn.Module, model_config: ModelConfig
) -> None:
    """Deprecated alias of `finish_reload`, on the model's device."""
    _warn_deprecated("finalize_layerwise_reload", "finish_reload")
    param = next(model.parameters(), None)
    device = param.device if param is not None else torch.device("cpu")
    finish_reload(model, model_config, device)
