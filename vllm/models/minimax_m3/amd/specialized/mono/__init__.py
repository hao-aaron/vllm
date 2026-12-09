# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 mono decode on MI355X: pure-decode steps of up to `MAX_TOKENS`
tokens run every layer as FlyDSL launches, and DSpark draft steps run on the
drafter kernels. Other steps run the general layers.
"""

from dataclasses import dataclass

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

from .config import MAX_CONTEXT, SPARSE_BLOCK, TP


@dataclass(frozen=True)
class MonoOptions:
    # Run every sparse layer on the kernels and the general layer, and log the
    # differences (debug; meant for --enforce-eager).
    mono_check: bool = False


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"gfx950"},
        tp={TP},
        pp={1},
        dp={1},
        ep={1},
        block_size={SPARSE_BLOCK},
        max_model_len=range(1, MAX_CONTEXT + 1),
        # PIECEWISE graphs replay mixed steps by token count alone.
        graph_mode={None, "NONE", "FULL", "FULL_DECODE_ONLY"},
        kv_cache_dtype={"fp8"},
        indexer_kv_dtype={"fp8"},
    )
    hf = cfg.hf_config
    if getattr(hf, "use_index_cache", False) and (
        int(getattr(hf, "index_topk_freq", 1) or 1) > 1
    ):
        out.append("cross-layer index reuse (use_index_cache)")
    return out


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"MiniMaxM3SparseForCausalLM": "model:MonoMiniMaxM3"},
    supports=supports,
    # Multimodal prefill runs the general layers; the kernels take input embeds.
    features={"multimodal", "prompt_embeds"},
    # Not yet validated for `auto`: runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:MonoDSpark"},
    options=MonoOptions,
    preset={
        "kv_cache_dtype": "fp8",
        "block_size": SPARSE_BLOCK,
        "attention_config": {"indexer_kv_dtype": "fp8"},
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
    },
)
