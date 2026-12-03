# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sizes and settings of the DeepSeek-V4.1 decode executors."""

import importlib.metadata
from dataclasses import dataclass
from functools import cache

from packaging.version import Version

from vllm.config import VllmConfig
from vllm.logger import init_logger

logger = init_logger(__name__)

# Rows of the executor's fused all-reduce + mHC mailbox: the largest FULL
# decode graph at 64 requests x 6 DSpark tokens.
FUSED_MHC_MAX_ROWS = 384
# Rows of the low-batch GEMMs: one DSpark verification step of up to 8 rows
# (6 at one request).
LOW_BATCH_MAX_ROWS = 8
# Rows up to which the attention projections above LOW_BATCH_MAX_ROWS keep the
# low-latency MXFP8 GEMM, with a 16-, 32- or 48-row activation tile.
WIDE_LOW_LATENCY_MAX_ROWS = 48
# The oldest FlashInfer whose internals the publishing wo_b GEMM and the MXFP8
# layer input were checked against. Newer releases run them too: test_numerics.py
# compares both with FlashInfer's own GEMM and quantize bitwise on the release
# requirements/cuda.txt pins.
MIN_FLASHINFER_VERSION = "0.7.2"


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    # Tune the executor's FlashInfer GEMMs at build
    # (kernel_config.enable_flashinfer_autotune is not False).
    autotune: bool
    # Compile the mHC pre-norm kernels of the executor's row counts.
    jit_warmup: bool


@cache
def uses_checked_flashinfer(feature: str) -> bool:
    """Whether the installed FlashInfer is at least the version whose internals
    `feature` was checked against; logs once per feature when it is not."""
    try:
        version = importlib.metadata.version("flashinfer-python")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version is not None and Version(version) >= Version(MIN_FLASHINFER_VERSION):
        return True
    logger.warning(
        "DeepSeek-V4.1 specialized decode: %s needs flashinfer-python >= %s "
        "(found %s); using the stock path instead.",
        feature,
        MIN_FLASHINFER_VERSION,
        version,
    )
    return False


def decode_config(vllm_config: VllmConfig) -> DecodeConfig:
    """The executors' settings for this deployment."""
    logger.info_once(
        "DeepSeek-V4.1 specialized decode on, for FULL-graph decode steps of up "
        "to %d rows.",
        FUSED_MHC_MAX_ROWS,
    )
    kernel = vllm_config.kernel_config
    return DecodeConfig(
        autotune=kernel.enable_flashinfer_autotune is not False,
        jit_warmup=bool(kernel.enable_jit_warmup),
    )
