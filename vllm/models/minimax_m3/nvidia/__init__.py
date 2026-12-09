# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CUDA general model's specialized list; import-light, read by routing."""

from dataclasses import dataclass
from typing import Literal

MSADecodeBackend = Literal["triton", "cutlass"]


@dataclass(frozen=True)
class MiniMaxM3Options:
    # Sparse decode kernel of the MSA backend. "cutlass" falls back to Triton
    # where the CUTLASS kernel doesn't support the platform, KV dtype or heads.
    msa_decode_backend: MSADecodeBackend = "cutlass"


# Specialized directories, most preferred first; the first that fits wins.
SPECIALIZED = ["specialized.low_latency"]
OPTIONS = MiniMaxM3Options
