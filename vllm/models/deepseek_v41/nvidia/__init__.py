# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CUDA general model's specialized directories and the deployments it
refuses; import-light, read by routing."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.models.model_info import DeploymentConfig

# Most preferred first: the first that fits wins.
SPECIALIZED = ["specialized.low_latency"]


def _supports(cfg: "DeploymentConfig") -> list[str]:
    """Refuses what the sm80 and default sm90 attention classes can't run:
    on sm80 LoRA, a backend choice and context parallelism, and pipeline cuts
    that need the cross-stage cache relay."""
    why = []
    if cfg.arch == "sm80":
        if "lora" in cfg.features:
            why.append(
                "LoRA on sm80: the SM80 attention ignores the LoRA layer on wo_a"
            )
        # No FlashMLA or DeepGEMM build runs on sm80; its own kernels do.
        if cfg.attention_backend is not None:
            why.append(
                f"--attention-backend {cfg.attention_backend} on sm80: DeepSeek-V4.1 "
                "runs its own sparse-MLA kernels there"
            )
        if cfg.pcp > 1 or cfg.dcp > 1:
            why.append("context parallelism on sm80: its indexer supports none")
    # Without a backend or PCP, sm90 builds the Hopper attention class.
    hopper = cfg.arch == "sm90" and cfg.attention_backend is None and cfg.pcp == 1
    if (cfg.arch == "sm80" or hopper) and cfg.pp > 1:
        from .pipeline import default_boundaries

        if any(b.needs_relay for b in default_boundaries(cfg.hf_config, cfg.pp)):
            fix = "set --attention-backend FLASHMLA_SPARSE_DSV41 or " if hopper else ""
            why.append(
                f"--pipeline-parallel-size {cfg.pp} cuts need the cross-stage "
                f"cache relay, which the {cfg.arch} attention lacks ({fix}"
                "choose cuts with VLLM_PP_LAYER_PARTITION that need none)"
            )
    return why


SUPPORTS = _supports
