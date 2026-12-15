# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 FFN launch on MI355X at TP4: on plain decode steps of up to 16
rows each sparse layer runs vLLM's norm and attention, then one persistent
FlyDSL launch for the rest of the layer. Other steps run the general layers."""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

TP = 4
BLOCK_SIZE = 128
# The kernels serve sparse layers FIRST_SPARSE_LAYER through the last.
FIRST_SPARSE_LAYER = 3
# As in `common/sparse_attention.py`.
SPARSE_LAYER_TYPES = ("minimax_m3_sparse", "indexed_attention")


def _sparse_layout_ok(hf) -> bool:
    layers = getattr(hf, "num_hidden_layers", 0)
    types = list(getattr(hf, "layer_types", ()))[:layers]
    sparse = [i for i, t in enumerate(types) if t in SPARSE_LAYER_TYPES]
    return layers > FIRST_SPARSE_LAYER and sparse == list(
        range(FIRST_SPARSE_LAYER, layers)
    )


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"gfx950"},
        libraries={"flydsl": "0"},
        compute_units={256},
        kv_cache_dtype={"fp8"},
        indexer_kv_dtype={"fp8"},
        moe_backend={"aiter"},
        block_size={BLOCK_SIZE},
        tp={TP},
        pp={1},
        dp={1},
        ep={1},
        dcp={1},
        pcp={1},
        micro_batching=False,
        compile=False,
        speculation={None, "eagle3"},
    )
    hf = cfg.hf_config
    if getattr(hf, "use_index_cache", False):
        out.append("cross-layer index reuse (use_index_cache)")
    if getattr(hf, "index_topk_freq", 1) != 1:
        out.append("index_topk_freq other than 1")
    if not _sparse_layout_ok(hf):
        out.append(
            f"needs sparse attention on layers {FIRST_SPARSE_LAYER} through the last"
        )
    transfer = cfg.settings.kv_transfer_config
    if transfer is not None and transfer.kv_connector is not None:
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        connector_cls = KVConnectorFactory.get_connector_class(transfer)
        if not connector_cls.only_restores_canonical_kv(transfer):
            out.append(f"KV connector {transfer.kv_connector} restores noncanonical KV")
    return out


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"MiniMaxM3SparseForCausalLM": "model:FfnLaunchMiniMaxM3"},
    supports=supports,
    # The launch starts after attention: multimodal prefill and input embeds run
    # as in the general model.
    features={"multimodal", "prompt_embeds", "kv_transfer"},
    # Was behind --monokernel: runs only when named.
    default_on=False,
    preset={
        "kv_cache_dtype": "fp8",
        "block_size": BLOCK_SIZE,
        "moe_backend": "aiter",
        "attention_config": {"indexer_kv_dtype": "fp8"},
    },
)
