# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 mono kernels on MI355X at TP4: pure-decode steps of up to
`MAX_TOKENS` tokens run every layer as one fused launch, and DSpark draft steps
run on the drafter kernels. Other steps run the general layers."""

from dataclasses import dataclass

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

from .config import BLOCKS, MAX_CONTEXT, SPARSE_BLOCK, TP
from .drafter.layout import QPR

DECODE = "decode"  # the whole-layer decode kernels
DRAFTER = "drafter"  # the DSpark drafter kernels
KERNELS = (DECODE, DRAFTER)


@dataclass(frozen=True)
class Options:
    """--model-options for this directory."""

    # The kernels to run, e.g. ["drafter"] for the drafter kernels alone.
    kernels: tuple[str, ...] = KERNELS


def _kernels(cfg: DeploymentConfig) -> set[str]:
    given = cfg.settings.model_config.model_options or {}
    names = given.get("kernels", KERNELS)
    return {names} if isinstance(names, str) else set(names)


def _connector_reasons(cfg: DeploymentConfig) -> list[str]:
    transfer = cfg.settings.kv_transfer_config
    if transfer is None or transfer.kv_connector is None:
        return []
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    connector_cls = KVConnectorFactory.get_connector_class(transfer)
    if connector_cls.only_restores_canonical_kv(transfer):
        return []
    return [f"KV connector {transfer.kv_connector} restores noncanonical KV"]


def _decode_reasons(cfg: DeploymentConfig) -> list[str]:
    import vllm.envs as envs

    out = mismatches(
        cfg,
        arch={"gfx950"},
        libraries={"flydsl": "0"},
        # One CTA per CU, all co-resident.
        compute_units={BLOCKS},
        tp={TP},
        pp={1},
        dp={1},
        ep={1},
        block_size={SPARSE_BLOCK},
        max_model_len=range(1, MAX_CONTEXT + 1),
        # PIECEWISE graphs replay mixed steps by token count alone.
        graph_mode={None, "NONE", "FULL", "FULL_DECODE_ONLY"},
    )
    kv, index = cfg.kv_cache_dtype, cfg.indexer_kv_dtype
    if kv == "nvfp4":
        if index != "nvfp4":
            out.append(f"indexer_kv_dtype is {index!r}, needs 'nvfp4' with nvfp4 KV")
    elif not (kv.startswith("fp8") and index == "fp8"):
        out.append(f"KV / index cache {kv} / {index}, needs both fp8 or both nvfp4")
    elif not (envs.VLLM_ROCM_USE_AITER and envs.VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT):
        out.append(
            "fp8 caches need VLLM_ROCM_USE_AITER=1 and "
            "VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1 (AITER sparse PA)"
        )
    hf = cfg.hf_config
    if getattr(hf, "use_index_cache", False) and (
        int(getattr(hf, "index_topk_freq", 1) or 1) > 1
    ):
        out.append("cross-layer index reuse (use_index_cache)")
    return out + _connector_reasons(cfg)


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    kernels = _kernels(cfg)
    if not kernels or not kernels <= set(KERNELS):
        return [f"--model-options kernels must name some of {list(KERNELS)}"]
    if DECODE in kernels:
        return _decode_reasons(cfg)
    # The drafter kernels alone, under the general layers.
    return mismatches(
        cfg,
        arch={"gfx950"},
        libraries={"flydsl": "0"},
        tp={TP},
        pp={1},
        dp={1},
        speculation={"dspark"},
        num_speculative_tokens={QPR},
    )


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"MiniMaxM3SparseForCausalLM": "model:MonoMiniMaxM3"},
    supports=supports,
    # Multimodal prefill runs the general layers; the kernels take input embeds.
    features={"multimodal", "prompt_embeds", "kv_transfer"},
    # Was behind --monokernel: runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:MonoDSpark"},
    options=Options,
    preset={
        "kv_cache_dtype": "fp8",
        "block_size": SPARSE_BLOCK,
        "attention_config": {"indexer_kv_dtype": "fp8"},
        # Mixed and prefill steps run eager; the decode runs in FULL graphs.
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
    },
)
