# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm general model's declaration; import-light, read by routing."""

from vllm.models.model_info import ModelInfo

MODEL_INFO = ModelInfo(specialized=["specialized.mono", "specialized.ffn_launch"])
