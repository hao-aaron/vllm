# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode executor's settings, read from the routed deployment."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    tp: int
    # Tokens per request in a verify step (1 + draft tokens).
    q: int
    max_context: int
    capture_sizes: tuple[int, ...]


def decode_config(vllm_config) -> DecodeConfig:
    """The executor's settings for a deployment routing already accepted."""
    return DecodeConfig(
        tp=vllm_config.parallel_config.tensor_parallel_size,
        q=1 + vllm_config.speculative_config.num_speculative_tokens,
        max_context=vllm_config.model_config.max_model_len,
        capture_sizes=tuple(
            vllm_config.compilation_config.cudagraph_capture_sizes or ()
        ),
    )
