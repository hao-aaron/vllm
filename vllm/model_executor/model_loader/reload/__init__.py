# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-place weight updates (direct reload) and the layerwise loading that
online quantization's cold start uses."""

__all__ = [
    "record_metadata_for_reloading",
    "initialize_layerwise_reload",
    "finalize_layerwise_processing",
    "finalize_layerwise_reload",
    "finish_reload",
    "LoadPlan",
    "check_plannable",
    "load_planned",
    "plan_loads",
    "start_reload",
    "weight_update_active",
]

from .layerwise import finalize_layerwise_processing, record_metadata_for_reloading
from .lifecycle import (
    finalize_layerwise_reload,
    finish_reload,
    initialize_layerwise_reload,
    start_reload,
    weight_update_active,
)
from .plan import LoadPlan, check_plannable, load_planned, plan_loads
