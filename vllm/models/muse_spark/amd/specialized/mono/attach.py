# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Builds the target's monokernel after loading; routing already checked the
deployment, this checks the loaded layers."""

import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from .decoder import (
    FIRST_LAYER,
    LAST_LAYER,
    MonoDims,
    MonoKernels,
    MuseSparkMono,
    built_buckets,
    fused_attention_layers,
    layer_refusals,
)

logger = init_logger(__name__)


def _ensure_writable_flydsl_cache() -> None:
    """AITER points FlyDSL at its bundled, read-only cache; new kernels need a
    writable one."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def _load_kernels() -> tuple[MonoKernels | None, str | None]:
    _ensure_writable_flydsl_cache()
    try:
        from .kernels import attn_frag, k3, k5, k5m
    except ImportError as e:
        return None, f"needs FlyDSL and AITER's FlyDSL helpers ({e})"
    return MonoKernels(k3=k3, k5=k5, k5m=k5m, attn_frag=attn_frag), None


def build_mono(model: nn.Module, vllm_config: Any) -> MuseSparkMono:
    """The monokernel over `model` (MuseSparkModel), whose weights are final.

    Collective over the TP group: a loaded layer any rank cannot run raises on
    every rank, with every reason of this rank.
    """
    group = get_tp_group()
    rank, world_size = group.rank_in_group, group.world_size
    text_config = vllm_config.model_config.hf_text_config
    dims = MonoDims.from_config(text_config, world_size)
    reasons = layer_refusals(model, dims)
    kernels = None
    if not reasons:
        kernels, missing = _load_kernels()
        if missing is not None:
            reasons.append(missing)
    verdict = torch.tensor([0 if reasons else 1], dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if int(verdict.item()) == 0:
        raise ValueError(
            "Muse Spark mono cannot run the loaded model: "
            + ("; ".join(reasons) or "a peer rank refused the deployment")
        )
    assert kernels is not None
    buckets = built_buckets(vllm_config.scheduler_config.max_num_seqs)
    max_model_len = vllm_config.model_config.max_model_len
    fused = fused_attention_layers(
        model.layers, max_model_len, kernels.attn_frag.VLLM_MAX_KEYS
    )
    if not fused:
        logger.info(
            "Muse Spark monokernel: verify attention unfused (max_model_len %d, "
            "fused builds cover %d)",
            max_model_len,
            kernels.attn_frag.VLLM_MAX_KEYS,
        )
    mono = MuseSparkMono(
        model,
        kernels,
        rank=rank,
        group=group.cpu_group,
        device=torch.device("cuda", torch.accelerator.current_device_index()),
        dims=dims,
        buckets=buckets,
        fused_attention=fused,
    )
    logger.info(
        "Muse Spark monokernel attached: layers %d-%d of verify steps with "
        "up to %d rows run as FlyDSL launches (builds S=%s; MoE activations "
        "in bf16)",
        FIRST_LAYER,
        LAST_LAYER,
        buckets[-1],
        ",".join(map(str, buckets)),
    )
    return mono
