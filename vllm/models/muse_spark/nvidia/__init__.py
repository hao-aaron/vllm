# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CUDA general model's declaration; import-light, read by routing."""

from vllm.models.model_info import ModelInfo

MODEL_INFO = ModelInfo(specialized=["specialized.low_latency"])
