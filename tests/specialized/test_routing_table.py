# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rule 2: who runs what. Each family's declarations are evaluated over a grid
of deployments and compared to the stored table below, so a change in routing
shows up in review; where two directories accept a row, the general model's
`specialized` order decides. Tuning knobs (max_num_seqs) must not change the result."""

import dataclasses
import importlib
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.model_info import DeploymentConfig

GLM = "vllm.models.glm5next"
MM = "vllm.models.minimax_m3"
DS = "vllm.models.deepseek_v41"
KIMI = "vllm.models.kimi_k3"
MUSE = "vllm.models.muse_spark"
# AMD rows: "<family>:amd" routes the family's ROCm general model.
AMD = ":amd"


def _settings(quant: dict, **over):
    s = NS(
        model_config=NS(
            hf_config=NS(quantization_config=quant),
            hf_text_config=NS(),
            dtype="bfloat16",
            head_dtype="bfloat16",
            use_fp64_gumbel=False,
        ),
        attention_config=NS(
            backend_per_kind={},
            hisparse_config=None,
            indexer_kv_dtype="fp8",
            indexer_sparse_logits=False,
            indexer_decode_cp=False,
            minimax_m3_indexer_cp=False,
            use_trtllm_attention=None,
        ),
        parallel_config=NS(
            use_sequence_parallel_moe=False,
            enable_expert_parallel=False,
            enable_batch_sharded_sampling=None,
        ),
        compilation_config=NS(mode=0),
        watermark_config=None,
        cache_config=NS(
            kv_cache_dtype_skip_layers=[],
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            use_replayssm=False,
            use_kda_recoverssm=False,
        ),
        scheduler_config=NS(async_scheduling=True, max_num_seqs=256),
        speculative_config=None,
        kv_transfer_config=None,
    )
    for path, value in over.items():
        obj = s
        *parts, last = path.split(".")
        for p in parts:
            obj = getattr(obj, p)
        setattr(obj, last, value)
    return s


def _declared(
    family: str, name: str, directory: str = "nvidia.specialized.low_latency"
):
    return getattr(importlib.import_module(f"{family}.{directory}"), name)


# Per family: DeploymentConfig fields and settings that differ from the GLM/MiniMax
# base.
_DSPARK = NS(enable_adaptive_verification=False, draft_sample_method="probabilistic")
FAMILY_BASE = {
    DS: (
        dict(
            arch="sm103",
            libraries={"deep_gemm": "2.8.1"},
            hf_config=NS(hidden_size=5120, hc_mult=4),
            indexer_kv_dtype="mxfp4",
            attention_backend="FLASHINFER_MLA_SPARSE_DSV41",
            speculation="dspark",
            num_speculative_tokens=5,
        ),
        {
            "attention_config.indexer_kv_dtype": "mxfp4",
            "attention_config.indexer_sparse_logits": True,
            "speculative_config": _DSPARK,
        },
    ),
    KIMI: (
        dict(tp=8, dcp=8, speculation="dspark", num_speculative_tokens=5),
        {"speculative_config": _DSPARK},
    ),
    MUSE: (
        dict(
            ep=4,
            speculation="dspark",
            num_speculative_tokens=7,
            graph_mode="FULL_DECODE_ONLY",
            block_size=16,
            kv_cache_dtype="bfloat16",
        ),
        {
            "speculative_config": NS(
                enable_adaptive_verification=False,
                draft_sample_method="probabilistic",
                draft_model_config=NS(hf_config=NS(vocab_size=8, draft_vocab_size=8)),
            ),
        },
    ),
}


def _base(family: str) -> DeploymentConfig:
    experts = None
    hf, ckpt, quant = NS(), "fp8", {}
    if family == GLM:
        hf = NS(**_declared(GLM, "GEOMETRY"))
        quant = {"weight_block_size": [128, 128]}
    elif family == MM:
        ckpt, experts = "modelopt_mxfp8", "nvfp4"
    elif family == KIMI:
        hf = NS(**_declared(KIMI, "MOE_SHAPE"))
    elif family == MUSE:
        hf = NS(**_declared(MUSE, "MUSE_SPARK_CONFIG"))
    base = DeploymentConfig(
        arch="sm100",
        libraries={"nvidia-cutlass-dsl": "4.3.0"},
        compute_units=148,
        nvlink_multicast=True,
        dtype="bfloat16",
        max_model_len=8192,
        checkpoint=ckpt,
        expert_quantization=experts,
        hf_config=hf,
        kv_cache_dtype="fp8",
        indexer_kv_dtype="fp8",
        kv_connector=None,
        attention_backend=None,
        moe_backend="auto",
        tp=4,
        pp=1,
        dp=1,
        ep=1,
        dcp=1,
        pcp=1,
        micro_batching=False,
        speculation=None,
        num_speculative_tokens=0,
        graph_mode="FULL_AND_PIECEWISE",
        compile=False,
        role="colocated",
        features=frozenset(),
        block_size=128,
        settings=_settings(quant),
    )
    if family.endswith(AMD):
        # An MI355X rank: every CU free; FlyDSL installed.
        base = dataclasses.replace(
            base, compute_units=256, libraries={"flydsl": "0.1.0"}
        )
    over, settings = FAMILY_BASE.get(family, ({}, {}))
    return dataclasses.replace(base, settings=_settings(quant, **settings), **over)


def _route(family: str, cfg: DeploymentConfig, pinned: bool) -> tuple[str, list[str]]:
    """The first directory the engine keeps and `supports()` accepts, or the
    general model; and every reason the directories considered gave."""
    from vllm.models._routing import candidates, dropped, reasons

    family, _, folder = family.partition(":")
    why: list[str] = []
    for name in candidates(family, folder or "nvidia"):
        if gone := dropped(name, cfg.features, "pinned" if pinned else "auto"):
            why.append(gone)
        elif not (found := reasons(name, cfg)):
            return name.rsplit(".", 1)[-1], why
        else:
            why += found
    return "general", why


# (family, label, DeploymentConfig overrides, settings overrides, pinned) -> choice;
# "general: <text>" also requires a decline reason containing <text>.
TABLE = [
    (GLM, "base", {}, {}, False, "low_latency"),
    (GLM, "gb300", {"arch": "sm103"}, {}, False, "low_latency"),
    (GLM, "hopper", {"arch": "sm90"}, {}, False, "general"),
    (GLM, "tp8", {"tp": 8}, {}, False, "general"),
    (GLM, "bf16 kv", {"kv_cache_dtype": "bfloat16"}, {}, False, "general"),
    (
        GLM,
        "mtp3",
        {"speculation": "mtp", "num_speculative_tokens": 3},
        {},
        False,
        "low_latency",
    ),
    (
        GLM,
        "eagle3",
        {"speculation": "eagle3", "num_speculative_tokens": 3},
        {},
        False,
        "general",
    ),
    (GLM, "eager", {"graph_mode": "NONE"}, {}, False, "general"),
    (GLM, "lora", {"features": frozenset({"lora"})}, {}, False, "general"),
    (GLM, "elastic ep", {"features": frozenset({"elastic_ep"})}, {}, False, "general"),
    (
        GLM,
        "weight reload",
        {"features": frozenset({"weight_reload"})},
        {},
        False,
        "general",
    ),
    (
        GLM,
        "multimodal",
        {"features": frozenset({"multimodal"})},
        {},
        False,
        "low_latency",
    ),
    (GLM, "other geometry", {"hf_config": NS(hidden_size=6144)}, {}, False, "general"),
    (GLM, "replayssm", {}, {"cache_config.use_replayssm": True}, False, "general"),
    (
        GLM,
        "old cutedsl",
        {"libraries": {"nvidia-cutlass-dsl": "3.9"}},
        {},
        False,
        "general",
    ),
    (MM, "base auto", {}, {}, False, "general"),
    (MM, "base pinned", {}, {}, True, "low_latency"),
    (
        MM,
        "dspark7",
        {"speculation": "dspark", "num_speculative_tokens": 7},
        {},
        True,
        "low_latency",
    ),
    (
        MM,
        "dspark8",
        {"speculation": "dspark", "num_speculative_tokens": 8},
        {},
        True,
        "general",
    ),
    (MM, "block 64", {"block_size": 64}, {}, True, "general"),
    (MM, "bf16 experts", {"expert_quantization": None}, {}, True, "general"),
    (MM, "nvfp4 kv", {"kv_cache_dtype": "nvfp4"}, {}, True, "general"),
    (
        MM,
        "bf16 indexer",
        {"indexer_kv_dtype": "auto"},
        {"attention_config.indexer_kv_dtype": "auto"},
        True,
        "general",
    ),
    (
        MM,
        "cpu offload",
        {
            "features": frozenset({"kv_transfer"}),
            "kv_connector": "SimpleCPUOffloadConnector",
        },
        {"kv_transfer_config": NS(kv_connector="SimpleCPUOffloadConnector")},
        True,
        "low_latency",
    ),
    (
        MM,
        "nixl",
        {"features": frozenset({"kv_transfer"}), "kv_connector": "NixlConnector"},
        {"kv_transfer_config": NS(kv_connector="NixlConnector")},
        True,
        "general",
    ),
    (MM, "sleep mode", {"features": frozenset({"sleep_mode"})}, {}, True, "general"),
    (MM, "megamoe", {"moe_backend": "deep_gemm_mega_moe"}, {}, True, "general"),
    (DS, "base auto", {}, {}, False, "general"),
    (DS, "base pinned", {}, {}, True, "low_latency"),
    (DS, "gb200", {"arch": "sm100"}, {}, True, "general"),
    (
        DS,
        "no speculation",
        {"speculation": None, "num_speculative_tokens": 0},
        {},
        True,
        "general",
    ),
    (DS, "full mixed graphs", {"graph_mode": "FULL"}, {}, True, "general"),
    (
        DS,
        "fp8 indexer",
        {"indexer_kv_dtype": "fp8"},
        {"attention_config.indexer_kv_dtype": "fp8"},
        True,
        "general",
    ),
    (DS, "lora", {"features": frozenset({"lora"})}, {}, True, "general"),
    (KIMI, "base auto", {}, {}, False, "general"),
    (KIMI, "base pinned", {}, {}, True, "low_latency"),
    (KIMI, "gb300", {"arch": "sm103"}, {}, True, "low_latency"),
    (KIMI, "hopper", {"arch": "sm90"}, {}, True, "general"),
    (KIMI, "tp4 no ep", {"tp": 4, "dcp": 1}, {}, True, "general"),
    (KIMI, "bf16 kv", {"kv_cache_dtype": "bfloat16"}, {}, True, "general"),
    (KIMI, "eager", {"graph_mode": "NONE"}, {}, True, "general"),
    (KIMI, "dspark8", {"num_speculative_tokens": 8}, {}, True, "general"),
    (KIMI, "lora", {"features": frozenset({"lora"})}, {}, True, "general"),
    (
        KIMI,
        "kv transfer",
        {"features": frozenset({"kv_transfer"})},
        {},
        True,
        "low_latency",
    ),
    (MUSE, "base auto", {}, {}, False, "general"),
    (MUSE, "base pinned", {}, {}, True, "low_latency"),
    (MUSE, "gb300", {"arch": "sm103"}, {}, True, "low_latency"),
    (MUSE, "no ep", {"ep": 1}, {}, True, "general"),
    (MUSE, "dspark3", {"num_speculative_tokens": 3}, {}, True, "general"),
    (MUSE, "compiled", {}, {"compilation_config.mode": 3}, True, "general"),
]


# AMD (ROCm) directories.
_K3_AMD_TEXT = NS(
    hidden_size=7168,
    num_experts=896,
    attn_res_block_size=12,
    linear_attn_config={"num_heads": 96, "head_dim": 128, "short_conv_kernel_size": 4},
)
_AMD_SPEC = NS(
    num_speculative_tokens=7,
    enable_adaptive_verification=True,
    uses_dynamic_speculative_decoding=lambda: False,
)
FAMILY_BASE[KIMI + AMD] = (
    dict(arch="gfx950", tp=8, dcp=8, hf_config=_K3_AMD_TEXT),
    {
        "model_config.dtype": torch.bfloat16,
        "model_config.hf_text_config": _K3_AMD_TEXT,
        "attention_config.backend": None,
        "cache_config.cache_dtype": "fp8",
        "parallel_config.decode_context_parallel_size": 8,
        "offload_config": NS(
            uva=NS(cpu_offload_gb=0), prefetch=NS(offload_group_size=0)
        ),
        "aux_output_config": NS(enable_return_routed_experts=False),
    },
)
TABLE += [
    (KIMI + AMD, "base auto", {}, {}, False, "general"),
    (KIMI + AMD, "base pinned", {}, {}, True, "low_latency"),
    (KIMI + AMD, "dcp1", {"dcp": 1}, {}, True, "low_latency"),
    (KIMI + AMD, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch is 'gfx942'"),
    (KIMI + AMD, "tp4", {"tp": 4, "dcp": 4}, {}, True, "general: tp is 4"),
    (KIMI + AMD, "dcp2", {"dcp": 2}, {}, True, "general: dcp is 2"),
    (KIMI + AMD, "ep", {"ep": 8}, {}, True, "general: ep is 8"),
    (
        KIMI + AMD,
        "compiled",
        {"compile": True},
        {},
        True,
        "general: compile is on",
    ),
    (
        KIMI + AMD,
        "dspark16",
        {"speculation": "dspark", "num_speculative_tokens": 16},
        {
            "speculative_config": NS(
                **_AMD_SPEC.__dict__ | {"num_speculative_tokens": 16}
            )
        },
        True,
        "general: num_speculative_tokens is 16",
    ),
    (
        KIMI + AMD,
        "adaptive verification",
        {"speculation": "dspark", "num_speculative_tokens": 7},
        {"speculative_config": _AMD_SPEC},
        True,
        "general: adaptive verification",
    ),
    (
        KIMI + AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),
    (
        KIMI + AMD,
        "weight reload",
        {"features": frozenset({"weight_reload"})},
        {},
        True,
        "general: features ['weight_reload']",
    ),
    (
        KIMI + AMD,
        "mooncake consumer",
        {"features": frozenset({"kv_transfer"})},
        {
            "kv_transfer_config": NS(
                kv_connector="MooncakeConnector",
                kv_connector_module_path=None,
                kv_role="kv_consumer",
            )
        },
        True,
        "low_latency",
    ),
    (
        KIMI + AMD,
        "nixl",
        {"features": frozenset({"kv_transfer"}), "kv_connector": "NixlConnector"},
        {
            "kv_transfer_config": NS(
                kv_connector="NixlConnector",
                kv_connector_module_path=None,
                kv_role="kv_consumer",
            )
        },
        True,
        "general: kv_connector is 'NixlConnector'",
    ),
    (
        KIMI + AMD,
        "replayssm",
        {},
        {"cache_config.use_replayssm": True},
        True,
        "general: ReplaySSM",
    ),
    (
        KIMI + AMD,
        "k2 shapes",
        {},
        {
            "model_config.hf_text_config": NS(
                **_K3_AMD_TEXT.__dict__ | {"hidden_size": 4096}
            )
        },
        True,
        "general: model shapes",
    ),
]
FAMILY_BASE[MM + AMD] = (
    dict(
        arch="gfx950",
        checkpoint="quark",
        expert_quantization=None,
        moe_backend="aiter",
        graph_mode="FULL_DECODE_ONLY",
        hf_config=NS(
            num_hidden_layers=60,
            layer_types=["full_attention"] * 3 + ["minimax_m3_sparse"] * 57,
        ),
    ),
    {},
)
TABLE += [
    (MM + AMD, "base auto", {}, {}, False, "general"),
    (MM + AMD, "base pinned", {}, {}, True, "mono"),
    (MM + AMD, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch is 'gfx942'"),
    (MM + AMD, "tp8", {"tp": 8}, {}, True, "general: tp is 8"),
    (MM + AMD, "ep", {"ep": 4}, {}, True, "general: ep is 4"),
    (
        MM + AMD,
        "bf16 kv",
        {"kv_cache_dtype": "bfloat16"},
        {},
        True,
        "general: kv_cache_dtype is 'bfloat16'",
    ),
    (MM + AMD, "block 64", {"block_size": 64}, {}, True, "general: block_size is 64"),
    (
        MM + AMD,
        "bf16 indexer",
        {"indexer_kv_dtype": "auto"},
        {"attention_config.indexer_kv_dtype": "auto"},
        True,
        "general: indexer_kv_dtype is 'auto'",
    ),
    (
        MM + AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora'] not handled",
    ),
    (MM + AMD, "multimodal", {"features": frozenset({"multimodal"})}, {}, True, "mono"),
    (
        MM + AMD,
        "dspark7",
        {"speculation": "dspark", "num_speculative_tokens": 7},
        {},
        True,
        "mono",
    ),
    # Mono needs FULL-only graphs and <= 1M context; the FFN launch neither.
    (
        MM + AMD,
        "piecewise",
        {"graph_mode": "FULL_AND_PIECEWISE"},
        {},
        True,
        "ffn_launch",
    ),
    (MM + AMD, "2M context", {"max_model_len": 1 << 21}, {}, True, "ffn_launch"),
    (
        MM + AMD,
        "piecewise eagle3",
        {"graph_mode": "FULL_AND_PIECEWISE", "speculation": "eagle3"},
        {},
        True,
        "ffn_launch",
    ),
    (
        MM + AMD,
        "piecewise mtp",
        {"graph_mode": "FULL_AND_PIECEWISE", "speculation": "mtp"},
        {},
        True,
        "general: speculation is 'mtp'",
    ),
    (
        MM + AMD,
        "piecewise triton moe",
        {"graph_mode": "FULL_AND_PIECEWISE", "moe_backend": "triton"},
        {},
        True,
        "general: moe_backend is 'triton'",
    ),
    (
        MM + AMD,
        "piecewise layer 2 sparse",
        {
            "graph_mode": "FULL_AND_PIECEWISE",
            "hf_config": NS(
                num_hidden_layers=60,
                layer_types=["full_attention"] * 2 + ["minimax_m3_sparse"] * 58,
            ),
        },
        {},
        True,
        "general: sparse attention on layers 3",
    ),
    (
        MM + AMD,
        "index reuse",
        {
            "hf_config": NS(
                num_hidden_layers=60,
                layer_types=["full_attention"] * 3 + ["minimax_m3_sparse"] * 57,
                use_index_cache=True,
                index_topk_freq=4,
            )
        },
        {},
        True,
        "general: cross-layer index reuse",
    ),
]
DS4 = "vllm.models.deepseek_v4"
_DS_AMD = dict(
    arch="gfx950",
    kv_cache_dtype="bfloat16",
    graph_mode="FULL_DECODE_ONLY",
    speculation="dspark",
    num_speculative_tokens=5,
)
FAMILY_BASE[DS + AMD] = (_DS_AMD, {})
FAMILY_BASE[DS4 + AMD] = (
    dict(_DS_AMD, tp=8, speculation=None, num_speculative_tokens=0),
    {},
)
TABLE += [
    (DS + AMD, "base auto", {}, {}, False, "general"),
    (DS + AMD, "base pinned", {}, {}, True, "mono"),
    (DS + AMD, "gfx942 tp4", {"arch": "gfx942"}, {}, True, "mono"),
    (DS + AMD, "gfx942 tp2", {"arch": "gfx942", "tp": 2}, {}, True, "general: tp is 2"),
    (DS + AMD, "gfx950 tp2", {"tp": 2}, {}, True, "mono"),
    (DS + AMD, "gfx90a", {"arch": "gfx90a"}, {}, True, "general: arch is 'gfx90a'"),
    (DS + AMD, "ep", {"ep": 4}, {}, True, "general: ep is 4"),
    (DS + AMD, "dp2", {"dp": 2}, {}, True, "general: dp is 2"),
    (DS + AMD, "pcp2", {"pcp": 2}, {}, True, "general: pcp is 2"),
    (
        DS + AMD,
        "eplb",
        {"features": frozenset({"eplb"})},
        {},
        True,
        "general: features ['eplb']",
    ),
    (
        DS + AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),
    (
        DS + AMD,
        "multimodal reload",
        {"features": frozenset({"multimodal", "weight_reload"})},
        {},
        True,
        "mono",
    ),
    (
        DS + AMD,
        "no speculation",
        {"speculation": None, "num_speculative_tokens": 0},
        {},
        True,
        "mono",
    ),
    (DS4 + AMD, "base auto", {}, {}, False, "general"),
    (DS4 + AMD, "base pinned", {}, {}, True, "mono"),
    (DS4 + AMD, "gfx942", {"arch": "gfx942"}, {}, True, "general: arch is 'gfx942'"),
    (DS4 + AMD, "tp4", {"tp": 4}, {}, True, "general: tp is 4"),
    (DS4 + AMD, "ep8", {"ep": 8}, {}, True, "general: ep is 8"),
    (
        DS4 + AMD,
        "eplb",
        {"features": frozenset({"eplb"})},
        {},
        True,
        "general: features ['eplb']",
    ),
]
ML4 = "vllm.models.mistral.mistral_large4" + AMD
FAMILY_BASE[ML4] = (
    dict(arch="gfx950", checkpoint="quark", block_size=16),
    {
        "model_config.quantization": "quark",
        "cache_config.kv_offloading_size": None,
        "offload_config": NS(
            uva=NS(cpu_offload_gb=0), prefetch=NS(offload_group_size=0)
        ),
        "aux_output_config": NS(enable_return_routed_experts=False),
    },
)
_ML4_DSPARK = NS(uses_dynamic_speculative_decoding=lambda: False)
TABLE += [
    (ML4, "base auto", {}, {}, False, "general"),
    (ML4, "base pinned", {}, {}, True, "mono"),
    (ML4, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch is 'gfx942'"),
    (ML4, "tp8", {"tp": 8}, {}, True, "general: tp is 8"),
    (ML4, "ep", {"ep": 4}, {}, True, "general: ep is 4"),
    (ML4, "bf16 kv", {"kv_cache_dtype": "bfloat16"}, {}, True, "mono"),
    (
        ML4,
        "e5m2 kv",
        {"kv_cache_dtype": "fp8_e5m2"},
        {},
        True,
        "general: kv_cache_dtype is 'fp8_e5m2'",
    ),
    (ML4, "block 8", {"block_size": 8}, {}, True, "general: needs a multiple of 16"),
    (ML4, "eager", {"graph_mode": "NONE"}, {}, True, "mono"),
    (
        ML4,
        "dspark5",
        {"speculation": "dspark", "num_speculative_tokens": 5},
        {"speculative_config": _ML4_DSPARK},
        True,
        "mono",
    ),
    (
        ML4,
        "dspark12",
        {"speculation": "dspark", "num_speculative_tokens": 12},
        {"speculative_config": _ML4_DSPARK},
        True,
        "general: num_speculative_tokens is 12",
    ),
    (
        ML4,
        "mtp",
        {"speculation": "mtp", "num_speculative_tokens": 1},
        {"speculative_config": _ML4_DSPARK},
        True,
        "general: speculation is 'mtp'",
    ),
    (ML4, "compiled", {"compile": True}, {}, True, "general: compile is on"),
    (ML4, "multimodal", {"features": frozenset({"multimodal"})}, {}, True, "mono"),
    (
        ML4,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),
    (
        ML4,
        "weight reload",
        {"features": frozenset({"weight_reload"})},
        {},
        True,
        "general: features ['weight_reload']",
    ),
    (
        ML4,
        "kv offload",
        {"features": frozenset({"kv_offload"})},
        {"cache_config.kv_offloading_size": 8.0},
        True,
        "general: features ['kv_offload']",
    ),
    (
        ML4,
        "block-fp8 experts",
        {"checkpoint": "fp8"},
        {"model_config.quantization": "fp8"},
        True,
        "general: a4w4",
    ),
]
FAMILY_BASE[MUSE + AMD] = (
    dict(
        arch="gfx950",
        hf_config=NS(**_declared(MUSE, "KERNEL_CONFIG", "amd.specialized.mono.shape")),
        checkpoint="quark",
        tp=8,
        ep=8,
        block_size=16,
        kv_cache_dtype="bfloat16",
        speculation="dspark",
        num_speculative_tokens=7,
        graph_mode="FULL_DECODE_ONLY",
    ),
    {"parallel_config.expert_placement_strategy": "linear"},
)
TABLE += [
    (MUSE + AMD, "base auto", {}, {}, False, "general"),
    (MUSE + AMD, "base pinned", {}, {}, True, "mono"),
    (MUSE + AMD, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch is 'gfx942'"),
    (MUSE + AMD, "tp4", {"tp": 4, "ep": 4}, {}, True, "general: tp is 4"),
    (MUSE + AMD, "no ep", {"ep": 1}, {}, True, "general: --enable-expert-parallel"),
    (MUSE + AMD, "dp2", {"dp": 2, "ep": 16}, {}, True, "general: dp is 2"),
    (MUSE + AMD, "pp2", {"pp": 2}, {}, True, "general: pp is 2"),
    (
        MUSE + AMD,
        "no speculation",
        {"speculation": None, "num_speculative_tokens": 0},
        {},
        True,
        "general: num_speculative_tokens is 0",
    ),
    (
        MUSE + AMD,
        "dspark3",
        {"num_speculative_tokens": 3},
        {},
        True,
        "general: num_speculative_tokens is 3",
    ),
    (
        MUSE + AMD,
        "fp8 kv",
        {"kv_cache_dtype": "fp8"},
        {},
        True,
        "general: kv_cache_dtype is 'fp8'",
    ),
    (MUSE + AMD, "block 64", {"block_size": 64}, {}, True, "general: block_size is 64"),
    (MUSE + AMD, "fp16", {"dtype": "float16"}, {}, True, "general: dtype is 'float16'"),
    (
        MUSE + AMD,
        "triton attn",
        {"attention_backend": "TRITON_ATTN"},
        {},
        True,
        "general: attention_backend is 'TRITON_ATTN'",
    ),
    (MUSE + AMD, "eager", {"graph_mode": "NONE"}, {}, True, "mono"),
    (
        MUSE + AMD,
        "other shape",
        {"hf_config": NS(hidden_size=6144)},
        {},
        True,
        "general: hidden_size is 6144",
    ),
    (
        MUSE + AMD,
        "round robin",
        {},
        {"parallel_config.expert_placement_strategy": "round_robin"},
        True,
        "general: expert placement round_robin",
    ),
    (
        MUSE + AMD,
        "kv offload",
        {"features": frozenset({"kv_offload"})},
        {"cache_config.kv_offloading_size": 8.0},
        True,
        "general: features ['kv_offload']",
    ),
    (
        MUSE + AMD,
        "multimodal",
        {"features": frozenset({"multimodal"})},
        {},
        True,
        "mono",
    ),
    (
        MUSE + AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),
    (
        MUSE + AMD,
        "eplb",
        {"features": frozenset({"eplb"})},
        {},
        True,
        "general: features ['eplb']",
    ),
    (
        MUSE + AMD,
        "weight reload",
        {"features": frozenset({"weight_reload"})},
        {},
        True,
        "general: features ['weight_reload']",
    ),
    (
        MUSE + AMD,
        "kv transfer",
        {"features": frozenset({"kv_transfer"})},
        {},
        True,
        "general: features ['kv_transfer']",
    ),
]


@pytest.fixture(autouse=True)
def _aiter_env(monkeypatch):
    # AMD directories decline with AITER off; DeploymentConfig doesn't carry it.
    for name in ("", "_MOE", "_MLA", "_FP4BMM"):
        monkeypatch.setenv(f"VLLM_ROCM_USE_AITER{name}", "1")


@pytest.mark.parametrize("max_num_seqs", [1, 256])
@pytest.mark.parametrize(
    "family,label,over,settings_over,pinned,expected",
    TABLE,
    ids=[f"{f.rsplit('.', 1)[-1]}-{label}" for f, label, *_ in TABLE],
)
def test_routing_table(
    family, label, over, settings_over, pinned, expected, max_num_seqs
):
    base = _base(family)
    quant = base.settings.model_config.hf_config.quantization_config
    settings = _settings(
        quant,
        **{**FAMILY_BASE.get(family, ({}, {}))[1], **settings_over},
        **{"scheduler_config.max_num_seqs": max_num_seqs},
    )
    cfg = dataclasses.replace(base, settings=settings, **over)
    choice, why = _route(family, cfg, pinned)
    expected, _, reason = expected.partition(": ")
    assert choice == expected, why
    assert not reason or any(reason in r for r in why), why


def test_decline_names_the_flag():
    from vllm.models.model_info import mismatches

    directory = importlib.import_module(f"{MM}.nvidia.specialized.low_latency")
    cfg = dataclasses.replace(_base(MM), block_size=64)
    assert directory.supports(cfg) == [
        "block_size is 64, needs 128 (set --block-size 128)"
    ]
    # Versions compare by PEP 440: a release candidate is older than the release.
    rc = dataclasses.replace(cfg, libraries={"torch": "2.10.0rc1"})
    assert mismatches(rc, libraries={"torch": "2.10"}) == [
        "torch is 2.10.0rc1, needs >= 2.10"
    ]
    # "fp8" also matches "fp8_e4m3", and only that.
    for kv, ok in (("fp8_e4m3", True), ("fp8_e5m2", False)):
        got = mismatches(
            dataclasses.replace(cfg, kv_cache_dtype=kv), kv_cache_dtype={"fp8"}
        )
        assert got == (
            []
            if ok
            else [f"kv_cache_dtype is {kv!r}, needs 'fp8' (set --kv-cache-dtype 'fp8')"]
        )


def test_indexer_kv_dtype_resolved():
    # "auto" becomes the model's declared default; None without an indexer.
    from vllm.config import AttentionConfig
    from vllm.models._routing import _indexer_kv_dtype

    def resolved(arch, **attn):
        return _indexer_kv_dtype(
            NS(
                model_config=NS(architectures=[arch]),
                attention_config=AttentionConfig(**attn),
            )
        )

    assert resolved("DeepseekV41ForCausalLM") == "fp8"
    assert resolved("MiniMaxM3SparseForConditionalGeneration") == "bf16"
    assert resolved("DeepseekV41ForCausalLM", indexer_kv_dtype="mxfp4") == "mxfp4"
    assert resolved("LlamaForCausalLM", indexer_kv_dtype="fp8") is None


def test_ranks_take_first_candidate_all_accept(monkeypatch):
    # Every rank runs each candidate's supports(); a decline on any rank (a
    # raise included) falls through to the next candidate, and a named
    # directory that a rank declines fails startup naming that rank.
    from vllm.models import _routing

    assert _routing._matches_pin(
        f"{GLM}.nvidia.specialized.low_latency", "nvidia/specialized/low_latency"
    )

    def boom(cfg):
        raise RuntimeError("probe failed")

    accept = dataclasses.replace(
        importlib.import_module(f"{GLM}.nvidia.specialized.low_latency").MODEL_INFO,
        speculators={},
    )
    infos = {"fam.nvidia.specialized.a": accept, "fam.nvidia.specialized.b": accept}
    names = list(infos)
    other_rank = [2, 2]  # rank 1's vote per candidate; 2 (world size) accepts
    monkeypatch.setattr(_routing, "_info", infos.__getitem__)
    monkeypatch.setattr(_routing, "family_of", lambda mc: "fam")
    monkeypatch.setattr(_routing, "route_config", lambda cfg, device: _base(GLM))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        _routing,
        "_cpu_all_reduce_min",
        lambda votes: [min(v, o) for v, o in zip(votes, other_rank)],
    )

    def agree(mode="auto", candidates=names):
        target = NS(
            specialized_model=mode,
            specialized_candidates=candidates,
            specialized_choice=None,
            architectures=["Arch"],
        )
        return _routing.agree(NS(model_config=target, speculative_config=None))

    assert agree() == names[0]
    infos[names[0]] = dataclasses.replace(accept, supports=boom)
    assert agree() == names[1]
    infos[names[0]] = accept
    monkeypatch.setenv("VLLM_SPECIALIZED_TEST_DECLINE_RANK", "0:a")
    assert agree() == names[1]
    monkeypatch.delenv("VLLM_SPECIALIZED_TEST_DECLINE_RANK")
    other_rank[0] = 1
    assert agree() == names[1]
    with pytest.raises(ValueError, match="a: declined on rank 1"):
        agree("a", names[:1])
    other_rank[1] = 1
    assert agree() == ""


def test_model_options(monkeypatch):
    # Each class takes the keys it declares; keys no options class of the family
    # declares fail, keys only a non-running directory declares are ignored.
    from vllm.models import _routing
    from vllm.models.model import options

    general = importlib.import_module(f"{GLM}.nvidia")
    Directory = importlib.import_module(  # noqa: N806
        f"{GLM}.nvidia.specialized.low_latency"
    ).MODEL_INFO.options

    @dataclasses.dataclass(frozen=True)
    class Family:
        flag: bool = False

    monkeypatch.setattr(
        general,
        "MODEL_INFO",
        dataclasses.replace(general.MODEL_INFO, options=Family),
    )
    given = {"flag": True, "policy": {"moe": "1-4:per_route"}}
    cfg = NS(model_config=NS(model_options=given))
    assert options(cfg, Family) == Family(flag=True)
    assert options(cfg, Directory) == Directory(policy=given["policy"])
    for choices in ([f"{GLM}.nvidia.specialized.low_latency"], []):
        _routing.check_options(GLM, choices, given)
        with pytest.raises(ValueError, match=r"accepted: \['flag', 'policy'\]"):
            _routing.check_options(GLM, choices, {"polcy": {}})


@pytest.mark.parametrize("family", [GLM, MM, DS])
def test_preset_fills_only_unset_flags(family):
    # Pinning equals typing the preset's flags (config dataclasses included); a
    # flag the user typed wins, also through an alias, dict fields merge per key,
    # and model config fields are refused.
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models._routing import fill_preset

    directory = importlib.import_module(f"{family}.nvidia.specialized.low_latency")
    preset = directory.MODEL_INFO.preset
    pinned = EngineArgs(model="m")
    fill_preset(pinned, preset)
    assert pinned == EngineArgs(model="m", **preset)

    user = EngineArgs(model="m", kv_cache_dtype="bfloat16", additional_config={"a": 1})
    fill_preset(user, {**preset, "additional_config": {"a": 2, "b": 3}})
    assert user.kv_cache_dtype == "bfloat16"
    assert user.additional_config == {"a": 1, "b": 3}
    aliased = EngineArgs(model="m", attention_backend="FLASH_ATTN")
    fill_preset(aliased, {"attention_config": {"backend": "FLASHINFER"}})
    assert aliased.attention_config.backend is None
    for key in ("max_model_len", "limit_mm_per_prompt"):  # a field, an InitVar
        with pytest.raises(ValueError, match="model config field"):
            fill_preset(EngineArgs(model="m"), {key: {}})


def test_draft_only_directory(monkeypatch):
    """Empty `replaces`: the target stays general and the speculator comes from
    the directory."""
    from vllm.models import _routing
    from vllm.models.model_info import ModelInfo

    class Speculator:
        pass

    class FastDraft(Speculator):
        draft_model_class = None

    info = ModelInfo(supports=lambda cfg: [], speculators={"dspark": "spec:FastDraft"})
    monkeypatch.setattr(_routing, "_info", lambda directory: info)
    monkeypatch.setattr(_routing, "_load", lambda ref, package: FastDraft)
    assert _routing.reasons("fam.nvidia.specialized.draft", _base(GLM)) == []
    target = NS(specialized_choice="fam.nvidia.specialized.draft")
    spec = NS(method="dspark", draft_model_config=None)
    cfg = NS(model_config=target, speculative_config=spec)
    assert _routing.model_class(cfg, target, Speculator, "Arch") is Speculator
    assert _routing.speculator_class(cfg, Speculator) is FastDraft
