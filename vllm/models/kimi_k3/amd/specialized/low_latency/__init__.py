# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 low-latency decode on MI355X (gfx950) at TP8: FlyDSL kernels per MoE
decoder layer on pure uniform decode or spec-verify steps of up to 16 rows,
inside the general layer loop. Other steps run the general layers."""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

from .limits import COMPUTE_UNITS, DCP_SIZES, MAX_ROWS, TP


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"gfx950"},
        tp={TP},
        pp={1},
        dp={1},
        ep={1},
        dcp=set(DCP_SIZES),
        pcp={1},
        # The kernels read one batch's attention metadata per step.
        micro_batching=False,
        # plan() and the kernels run in forward; a compiled forward would trace them.
        compile=False,
        num_speculative_tokens=set(range(MAX_ROWS)),
        # Every CTA of a launch must be resident: a partitioned GPU deadlocks.
        compute_units={COMPUTE_UNITS},
        # Consumers that finish loads before execution, without per-layer hooks.
        kv_connector={None, "MoRIIOConnector", "MooncakeConnector"},
    )
    from .runtime import unsupported

    return out + unsupported(cfg.settings, on_arch=cfg.arch == "gfx950")


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"KimiLinearForCausalLM": "model:LowLatencyKimiK3"},
    supports=supports,
    # Multimodal prefill and prompt embeddings run the general layers; KV transfer
    # only as a MoRIIO / Mooncake consumer (checked in supports).
    features={"multimodal", "prompt_embeds", "kv_transfer"},
    default_on=False,
    # M1 writes an fp8 (E4M3) KV cache; without it the MLA layers run vLLM's ops.
    preset={"kv_cache_dtype": "fp8"},
)
