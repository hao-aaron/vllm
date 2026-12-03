# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 specialized decode on MI355X (layer mode): the config checks routing
runs (`unsupported`, from the directory's `supports`) and the executor's
`DecodeConfig`. Checks that need the loaded weights run when the executor is
built (`decode.SpecializedDecode`), those that need the KV cache in `prepare_kv`."""

from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized.low_latency.limits import MAX_ROWS

logger = init_logger(__name__)

# the kernels' rows: the MoE route table's token bitmaps (scratch and peer memory
# are sized for it)
MAX_TOKENS = 64
# the served max_num_seqs: a full step of each is one of the widths (MAX_ROWS)
MAX_SEQS = (1, 2, 4, 8)
# M1c's speculative qlens: speculative DCP1 runs only them
M1C_QLENS = (4, 8)
# the KV cache dtypes M1 serves: M1a writes E4M3, M1c / AITER's decode read it
FP8_KV = ("fp8", "fp8_e4m3")
WHOLE, FFN = "whole", "ffn"
# Kimi-K3's text shapes the kernels are written for (hidden size, routed experts,
# KDA heads, KDA head dim, KDA short-conv width)
K3_SHAPES = (7168, 896, 96, 128, 4)


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    # rows per request: 1 for regular decode, or num_speculative_tokens + 1
    q: int
    # the MLA layers run M1 (else vLLM's attention ops, then K2; ``m1_reasons``)
    m1: bool = True
    # the DCP KV cache interleave (AITER's decode path, M1a's query pad)
    interleave: int = 1
    # the most requests a step has (spec verify: ``step_reasons`` caps its rows;
    # regular decode: unbounded, steps past MAX_ROWS run vLLM's decode)
    max_num_seqs: int = 1

    @property
    def widths(self) -> tuple[int, ...]:
        """The rows a launch serves: whole requests, up to MAX_ROWS rows and
        max_num_seqs requests. Every uniform spec-verify step is one of them
        (vLLM captures no uniform decode graph wider than max_num_seqs x q), so an
        eager step never pads; a FULL replay pads whole requests the way vLLM's
        stock decode does. A regular-decode step wider than
        min(max_num_seqs, MAX_ROWS) is none of them and runs vLLM's decode."""
        rows = min(MAX_ROWS, self.max_num_seqs * self.q)
        return tuple(range(self.q, rows + 1, self.q))


def decode_config(vllm_config) -> DecodeConfig:
    """The executor's settings for a deployment routing accepted."""
    if piecewise_graphs_only(vllm_config):
        logger.warning(
            "Kimi-K3 specialized decode: PIECEWISE-only CUDA graphs capture every "
            "decode step as stock; use FULL decode graphs"
        )
    m1 = m1_reasons(vllm_config)
    if m1:
        logger.info(
            "Kimi-K3 specialized decode: the MLA layers run vLLM's attention ops, "
            "then K2 (M1 needs %s)",
            "; ".join(m1),
        )
    spec = vllm_config.speculative_config
    return DecodeConfig(
        q=spec.num_speculative_tokens + 1 if spec is not None else 1,
        m1=not m1,
        interleave=vllm_config.parallel_config.cp_kv_cache_interleave_size,
        max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
    )


def m1_reasons(vllm_config) -> list[str]:
    """Why the MLA layers cannot run M1 (empty: they can). Not a refusal for
    ordinary decode or at DCP8: those layers run vLLM's attention ops, then K2.
    Speculative DCP1 requires M1 (`step_reasons`)."""
    import vllm.envs as envs
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    cc = vllm_config.cache_config
    backend = vllm_config.attention_config.backend
    checks = (
        # M1 reads AITER MLA's decode metadata (max_qo_len, paged_kv_*,
        # asm_decode_num_heads); the loaded layers' backend is checked too
        # (``guards.mla_weight_reasons``)
        (
            not (envs.VLLM_ROCM_USE_AITER and envs.VLLM_ROCM_USE_AITER_MLA)
            or backend not in (None, AttentionBackendEnum.ROCM_AITER_MLA),
            "the ROCM_AITER_MLA attention backend",
        ),
        # M1a writes the MLA layers' fp8 (E4M3) KV and hands AITER an fp8 query
        (cc.cache_dtype not in FP8_KV, "an fp8 (E4M3) KV cache"),
        # M1 runs W_UK / W_UV as AITER's MXFP4 bmms
        (
            not (envs.VLLM_ROCM_USE_AITER and envs.VLLM_ROCM_USE_AITER_FP4BMM),
            "AITER's MXFP4 bmms (VLLM_ROCM_USE_AITER_FP4BMM=1)",
        ),
    )
    return [why for bad, why in checks if bad]


def unsupported(vllm_config, on_arch: bool = True) -> list[str]:
    """Reasons beyond the directory's `mismatches()` and core's feature check
    (parallel sizes, DBO, compile, LoRA, EPLB, sleep mode, weight updates) that
    this deployment cannot run the specialized decode; `on_arch`: the GPU is a
    gfx950. Config only: the loaded weights are checked when the executor is built.
    What only M1 needs is not refused at DCP8 (`m1_reasons`)."""
    import vllm.envs as envs
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator,
    )

    mc, cc = vllm_config.model_config, vllm_config.cache_config
    spec = vllm_config.speculative_config
    kv = vllm_config.kv_transfer_config
    checks = (
        # K2 runs the MoE vLLM loads for AITER's SiTU MXFP4 MoE
        # (``guards.weight_reasons``), M1 AITER's MLA metadata and bmms
        (
            not (envs.VLLM_ROCM_USE_AITER and envs.VLLM_ROCM_USE_AITER_MOE),
            "AITER off (set VLLM_ROCM_USE_AITER=1, VLLM_ROCM_USE_AITER_MOE=1)",
        ),
        # MoRIIO and Mooncake consumers (the connector is checked in supports).
        (
            kv is not None
            and (
                kv.kv_connector_module_path is not None or kv.kv_role != "kv_consumer"
            ),
            "KV transfer other than a MoRIIO or Mooncake consumer",
        ),
        # the kernels serve pure, uniform regular-decode or spec-verify steps
        (
            spec is not None and spec.enable_adaptive_verification,
            "adaptive verification",
        ),
        # K1 keeps a BF16 conv state and an FP32 recurrent state in place; it
        # maintains no ReplaySSM / RecoverSSM records
        (
            MambaStateDtypeCalculator.kda_state_dtype(mc.dtype, cc.mamba_cache_dtype)
            != (torch.bfloat16, torch.float32),
            (
                "KDA cache dtypes other than a BF16 conv state and an FP32 recurrent "
                "state (mamba cache dtype)"
            ),
        ),
        (cc.use_replayssm or cc.use_kda_recoverssm, "ReplaySSM / RecoverSSM"),
    )
    reasons = [why for bad, why in checks if bad]
    shapes = text_shapes(mc.hf_text_config)
    if shapes != K3_SHAPES:
        reasons.append(
            f"model shapes {shapes} (hidden, experts, KDA heads, KDA head dim, conv "
            f"width; Kimi-K3 is {K3_SHAPES})"
        )
    if getattr(mc.hf_text_config, "attn_res_block_size", None) is None:
        reasons.append("models without AttnRes")
    if spec is not None and spec.num_speculative_tokens + 1 <= MAX_ROWS:
        reasons += step_reasons(vllm_config, check_m1c=on_arch)
    return reasons


def m1c_serves(q: int, seqs: int) -> bool:
    """M1c runs every step of 1 .. `seqs` requests at qlen `q`: its KV splits
    share out evenly over the requests (`layers.m1c_at`)."""
    if q not in M1C_QLENS:
        return False
    from vllm.models.kimi_k3.amd.specialized.low_latency.mono.attention import (
        mla_attn_geom,
    )

    return all(mla_attn_geom.splits(q) % n == 0 for n in range(1, seqs + 1))


def step_reasons(vllm_config, check_m1c: bool = True) -> list[str]:
    """The speculative step configurations served: a full step fits one launch,
    and at DCP1 every step runs M1c (`check_m1c`: M1c's geometry needs the
    kernels' modules, so only on a supported platform)."""
    spec = vllm_config.speculative_config
    assert spec is not None
    q = spec.num_speculative_tokens + 1
    seqs = vllm_config.scheduler_config.max_num_seqs
    if seqs not in MAX_SEQS or seqs * q > MAX_ROWS:
        k = q - 1
        return [
            (
                f"max_num_seqs {seqs} at {k} speculative tokens (max_num_seqs 1, 2, 4 "
                f"or 8 with max_num_seqs x (k + 1) <= {MAX_ROWS})"
            )
        ]
    if vllm_config.parallel_config.decode_context_parallel_size != 1:
        return []
    m1 = m1_reasons(vllm_config)
    if m1:
        return ["DCP1 without M1 (" + "; ".join(m1) + ")"]
    if check_m1c and not m1c_serves(q, seqs):
        k = q - 1
        return [
            (
                f"DCP1 at {k} speculative tokens, max_num_seqs {seqs} (DCP1 runs M1c "
                "only: 3 or 7 speculative tokens, max_num_seqs 1 or 2; use DCP8)"
            )
        ]
    return []


def text_shapes(text) -> tuple:
    kda = getattr(text, "linear_attn_config", None) or {}
    return (
        getattr(text, "hidden_size", None),
        getattr(text, "num_experts", None),
        kda.get("num_heads"),
        kda.get("head_dim"),
        kda.get("short_conv_kernel_size"),
    )


def piecewise_graphs_only(vllm_config) -> bool:
    """Decode steps captured as PIECEWISE graphs only: plan() runs them stock."""
    from vllm.config import CUDAGraphMode

    mode = vllm_config.compilation_config.cudagraph_mode
    if mode is None or mode == CUDAGraphMode.NONE:
        return False
    return mode.decode_mode() != CUDAGraphMode.FULL


def layer_kinds(config) -> dict[int, str]:
    """Decoder layer -> kind, for every layer a kernel serves: the MoE layers with
    AttnRes and at least one block before them, minus the MLA block-write layers
    (none in Kimi-K3)."""
    block = config.attn_res_block_size
    if block is None or config.num_experts is None:
        return {}
    out = {}
    for i in range(1, config.num_hidden_layers):
        if i < config.first_k_dense_replace or i % config.moe_layer_freq:
            continue
        if config.is_kda_layer(i):
            out[i] = WHOLE
        elif i % block:
            out[i] = FFN
    return out
