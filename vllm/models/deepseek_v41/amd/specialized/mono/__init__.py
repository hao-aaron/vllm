# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash mono decode on MI355X (gfx950) and MI300X/MI325X (gfx942):
each decoder layer of a decode step as two persistent FlyDSL launches, TP
all-reduces in-kernel, for the target and its DSpark draft (README.md).
"""

import os

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

# CTAs per launch, one per CU (vllm.models.common.amd.flydsl.plan.BLOCKS).
BLOCKS = 256


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    import vllm.envs as envs

    # The gfx942 kernels are built for TP4 and TP8 only.
    tp = {4, 8} if cfg.arch == "gfx942" else {2, 4, 8}
    # The kernels read every routed expert TP-sharded: no expert or data parallel.
    out = mismatches(
        cfg,
        arch={"gfx942", "gfx950"},
        tp=tp,
        ep={1},
        dp={1},
        pcp={1},
        # Every CTA stays resident: a partitioned GPU deadlocks the persistent grid.
        compute_units=range(BLOCKS, 1025),
        # AITER's FlyDSL helpers (amd-aiter) are not probed.
        libraries={"flydsl": "0"},
    )
    if envs.VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4:
        out.append("needs AITER's A8W4 MoE (unset VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4)")
    # FlyDSL compiles for its own ARCH env var when set, while the weight copies
    # follow the GPU.
    target = os.environ.get("ARCH", "").lower().split(":")[0]
    if target and target != cfg.arch:
        out.append(
            f"ARCH makes FlyDSL compile for {target}, not the GPU's {cfg.arch} "
            "(unset ARCH)"
        )
    return out


MODEL_INFO = ModelInfo(
    # The general VL wrapper's subclass builds the mono text model.
    replaces={"DeepseekV41ForCausalLM": "model:MonoDeepseekV41"},
    supports=supports,
    # Prefill and multimodal steps run the general layers; reload writes the
    # gfx942 weight copies in place; disaggregated decode reads standard KV.
    features={"multimodal", "prompt_embeds", "weight_reload", "kv_transfer"},
    # Opt-in: runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:MonoDSpark"},
)
