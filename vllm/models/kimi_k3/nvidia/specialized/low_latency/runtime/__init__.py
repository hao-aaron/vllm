# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The executor's settings, read once when the low-latency model is built."""

from dataclasses import dataclass

from .. import FI_CACHE_DTYPES


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    max_context: int
    dcp: int
    # Tokens per request in a verify step (1 + draft tokens; 1 without speculation).
    q: int
    capture_sizes: tuple[int, ...]
    # The FlashInfer sparse MLA kernels the DSA layers pick from per batch.
    fi_kernels: tuple[str, ...] = ()
    # The row capacities of the prims_ts plans (a batch runs on the smallest that
    # holds it: the plan fixes the split-KV schedule and its BF16 partial roundings).
    prims_ts_rows: tuple[int, ...] = ()
    # Kimi K3.1 (DSA layers next to the MLA ones).
    dsa: bool = False


def decode_config(vllm_config) -> DecodeConfig:
    """The deployment's executor settings; routing already checked it."""
    spec = vllm_config.speculative_config
    return DecodeConfig(
        max_context=vllm_config.model_config.max_model_len,
        dcp=vllm_config.parallel_config.decode_context_parallel_size,
        q=1 + spec.num_speculative_tokens if spec is not None else 1,
        capture_sizes=tuple(
            vllm_config.compilation_config.cudagraph_capture_sizes or ()
        ),
        fi_kernels=dsa_fi_kernels(vllm_config),
        prims_ts_rows=prims_ts_rows(vllm_config),
        dsa=getattr(vllm_config.model_config.hf_text_config, "dsa_config", None)
        is not None,
    )


def dsa_fi_kernels(vllm_config) -> tuple[str, ...]:
    """The FlashInfer sparse MLA kernels of the DSA layers on a per-tensor FP8 or
    nvfp4_ds_mla cache (none for other models and caches)."""
    text = vllm_config.model_config.hf_text_config
    dtype = vllm_config.cache_config.cache_dtype
    if getattr(text, "dsa_config", None) is None or dtype not in FI_CACHE_DTYPES:
        return ()
    from ..cutedsl.dsa.attn_fi import fi_kernels

    return fi_kernels(dtype)


def prims_ts_rows(vllm_config) -> tuple[int, ...]:
    """The prims_ts plans' row capacities: the deployment's CUDA graph sizes and the
    powers of two up to its widest call (FLASHINFER_MLA_SPARSE's buckets)."""
    if not dsa_fi_kernels(vllm_config):
        return ()
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        _prims_ts_row_buckets,
    )

    return _prims_ts_row_buckets(vllm_config)
