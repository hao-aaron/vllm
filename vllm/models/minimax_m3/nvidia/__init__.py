# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CUDA general model's declaration; import-light, read by routing."""

from dataclasses import dataclass
from typing import Literal

from vllm.models.model_info import ModelInfo

MSADecodeBackend = Literal["triton", "cutlass"]


@dataclass(frozen=True)
class MiniMaxM3Options:
    # Sparse decode kernel of the MSA backend. "cutlass" falls back to Triton
    # where the CUTLASS kernel doesn't support the platform, KV dtype or heads.
    msa_decode_backend: MSADecodeBackend = "cutlass"


MODEL_INFO = ModelInfo(
    specialized=["specialized.low_latency"], options=MiniMaxM3Options
)
