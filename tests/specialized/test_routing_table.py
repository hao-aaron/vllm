# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Who runs what. Each family's declarations are evaluated over a grid of
deployments and compared to the table below, so a routing change shows up in
review. Tuning knobs (max_num_seqs) must not change the result."""

import copy
import dataclasses
import importlib
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.model_info import DeploymentConfig

GLM = "vllm.models.glm5next"
GLM_LL = f"{GLM}.nvidia.specialized.low_latency"
# AMD rows: "<family>:amd" routes the family's ROCm general model.
AMD = ":amd"


def _settings(**over):
    s = NS(
        model_config=NS(dtype="bfloat16", model_options={}),
        quant_config=NS(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
            online_quantization_config=None,
        ),
        attention_config=NS(backend=None, backend_per_kind={}, hisparse_config=None),
        parallel_config=NS(use_sequence_parallel_moe=False),
        cache_config=NS(
            kv_cache_dtype_skip_layers=[],
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            use_replayssm=False,
            use_kda_recoverssm=False,
        ),
        scheduler_config=NS(max_num_seqs=256),
    )
    for path, value in over.items():
        obj = s
        *parts, last = path.split(".")
        for p in parts:
            obj = getattr(obj, p)
        setattr(obj, last, copy.deepcopy(value))
    return s


# Per family: DeploymentConfig fields and settings that differ from the base.
FAMILY_BASE: dict[str, tuple[dict, dict]] = {}


def _base(family: str = GLM, **settings_over) -> DeploymentConfig:
    base = DeploymentConfig(
        arch="sm100",
        libraries={"nvidia-cutlass-dsl": "4.3.0"},
        compute_units=148,
        nvlink_multicast=True,
        dtype="bfloat16",
        max_model_len=8192,
        checkpoint="fp8",
        expert_quantization=None,
        hf_config=NS(**importlib.import_module(GLM_LL).GEOMETRY),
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
        block_size=64,
        settings=_settings(),
    )
    if family.endswith(AMD):
        # An MI355X rank: every CU free; FlyDSL installed.
        base = dataclasses.replace(
            base,
            arch="gfx950",
            libraries={"flydsl": "0.1.0"},
            compute_units=256,
            nvlink_multicast=False,
        )
    # Copies: rows set attributes inside the family's shared settings objects.
    over, settings = copy.deepcopy(FAMILY_BASE.get(family, ({}, {})))
    return dataclasses.replace(
        base, settings=_settings(**{**settings, **settings_over}), **over
    )


def _route(
    family: str, cfg: DeploymentConfig, pinned: bool | str
) -> tuple[str, list[str]]:
    """The directory routing runs, else the general model unless its `SUPPORTS`
    declines ("none"); and every reason the candidates considered gave.
    `pinned`: the directory named (True: the first), "off" (only the general
    model), or False (auto, the first accepted in `SPECIALIZED` order)."""
    from vllm.models._routing import (
        _matches_pin,
        candidates,
        dropped,
        general_candidate,
        reasons,
    )

    family, _, folder = family.partition(":")
    folder = folder or "nvidia"
    off = pinned == "off"
    names = [] if off else candidates(family, folder)
    pinned = False if off else pinned
    if pinned:
        names = [n for n in names if pinned is True or _matches_pin(n, pinned)][:1]
    why: list[str] = []
    for name in names:
        if gone := dropped(name, cfg.features, "pinned" if pinned else "auto"):
            why.append(gone)
        elif not (found := reasons(name, cfg)):
            return name.rsplit(".", 1)[-1], why
        else:
            why += found
    general = None if pinned else general_candidate(family, folder)
    if general and (found := reasons(general, cfg)):
        return "none", why + found
    return "general", why


_HOPPER = {
    "arch": "sm90",
    "libraries": {"nvidia-cutlass-dsl": "4.3.0", "tilelang": "0.1"},
}
# (family, label, DeploymentConfig overrides, settings overrides, pinned) -> choice;
# pinned is True (the first directory), a directory name, "off", or False (auto);
# "general: <text>" also requires a decline reason containing <text>; "none":
# the general model declines too, so startup fails.
TABLE: list[tuple] = [
    (GLM, "base", {}, {}, False, "low_latency"),
    (GLM, "gb300", {"arch": "sm103"}, {}, False, "low_latency"),
    (GLM, "hopper", _HOPPER, {}, False, "low_latency"),
    (GLM, "hopper tp8", {**_HOPPER, "tp": 8}, {}, False, "low_latency"),
    (
        GLM,
        "hopper bf16 kv",
        {**_HOPPER, "kv_cache_dtype": "bfloat16"},
        {},
        False,
        "low_latency",
    ),  # fmt: skip
    (GLM, "hopper no tilelang", {"arch": "sm90"}, {}, False, "general: TileLang"),
    (
        GLM,
        "hopper moe policy",
        _HOPPER,
        {"model_config.model_options": {"policy": {"moe": "1:per_route"}}},
        False,
        "general: Hopper MoE",
    ),
    (GLM, "ampere", {"arch": "sm80"}, {}, False, "general: arch"),
    (GLM, "tp8", {"tp": 8}, {}, False, "general: --tensor-parallel-size"),
    (
        GLM,
        "bf16 kv",
        {"kv_cache_dtype": "bfloat16"},
        {},
        False,
        "general: --kv-cache-dtype",
    ),  # fmt: skip
    (GLM, "fp8 e4m3 kv", {"kv_cache_dtype": "fp8_e4m3"}, {}, False, "low_latency"),
    (
        GLM,
        "mtp3",
        {"speculation": "mtp", "num_speculative_tokens": 3},
        {},
        False,
        "low_latency",
    ),  # fmt: skip
    (
        GLM,
        "mtp8",
        {"speculation": "mtp", "num_speculative_tokens": 8},
        {},
        False,
        "general: num_speculative_tokens",
    ),  # fmt: skip
    (
        GLM,
        "eagle3",
        {"speculation": "eagle3", "num_speculative_tokens": 3},
        {},
        False,
        "general: speculation",
    ),  # fmt: skip
    (GLM, "eager", {"graph_mode": "NONE"}, {}, False, "general: graph_mode"),
    (GLM, "piecewise", {"graph_mode": "PIECEWISE"}, {}, False, "general"),
    (GLM, "compiled", {"compile": True}, {}, False, "general: compile"),
    (
        GLM,
        "pp2",
        {"pp": 2, "features": frozenset({"pp"})},
        {},
        False,
        "general: features ['pp']",
    ),  # fmt: skip
    (GLM, "ep", {"ep": 4}, {}, False, "general: ep"),
    (GLM, "dbo", {"micro_batching": True}, {}, False, "general: micro_batching"),
    (GLM, "lora", {"features": frozenset({"lora"})}, {}, False, "general"),
    (GLM, "sleep", {"features": frozenset({"sleep_mode"})}, {}, False, "general"),
    (
        GLM,
        "elastic ep",
        {"features": frozenset({"elastic_ep"})},
        {},
        False,
        "general",
    ),  # fmt: skip
    (
        GLM,
        "weight reload",
        {"features": frozenset({"weight_reload"})},
        {},
        False,
        "general",
    ),  # fmt: skip
    (
        GLM,
        "kv transfer",
        {"features": frozenset({"kv_transfer"})},
        {},
        False,
        "general",
    ),  # fmt: skip
    (
        GLM,
        "multimodal",
        {"features": frozenset({"multimodal"})},
        {},
        False,
        "low_latency",
    ),  # fmt: skip
    (
        GLM,
        "other geometry",
        {"hf_config": NS(hidden_size=6144)},
        {},
        False,
        "general: hidden_size",
    ),  # fmt: skip
    (
        GLM,
        "bf16 checkpoint",
        {"checkpoint": "none"},
        {"quant_config": None},
        False,
        "general: checkpoint",
    ),  # fmt: skip
    (
        GLM,
        "per-tensor fp8",
        {},
        {"quant_config.weight_block_size": None},
        False,
        "general: block-FP8",
    ),  # fmt: skip
    (
        GLM,
        "online quant",
        {},
        {"quant_config.online_quantization_config": {}},
        False,
        "general: online quantization",
    ),  # fmt: skip
    (
        GLM,
        "sp moe",
        {},
        {"parallel_config.use_sequence_parallel_moe": True},
        False,
        "general: sequence-parallel",
    ),  # fmt: skip
    (
        GLM,
        "replayssm",
        {},
        {"cache_config.use_replayssm": True},
        False,
        "general: ReplaySSM",
    ),  # fmt: skip
    (
        GLM,
        "bf16 ssm",
        {},
        {"cache_config.mamba_ssm_cache_dtype": "bfloat16"},
        False,
        "general: KDA cache",
    ),  # fmt: skip
    (
        GLM,
        "old cutedsl",
        {"libraries": {"nvidia-cutlass-dsl": "3.9"}},
        {},
        False,
        "general: nvidia-cutlass-dsl",
    ),  # fmt: skip
    (GLM, "pinned", {}, {}, True, "low_latency"),
    (GLM, "off", {}, {}, "off", "general"),
]

MM = "vllm.models.minimax_m3"
_MM_DSPARK3 = {"speculation": "dspark", "num_speculative_tokens": 3}
FAMILY_BASE[MM] = (
    {
        "checkpoint": "modelopt_mxfp8",
        "hf_config": NS(),
        "block_size": 128,
    },
    {
        "quant_config": NS(moe_quant_algo="NVFP4"),
        "scheduler_config.async_scheduling": True,
        "attention_config.indexer_decode_cp": False,
        "attention_config.minimax_m3_indexer_cp": False,
        "speculative_config": None,
        "compilation_config": NS(cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64]),
    },
)
TABLE += [
    (MM, "auto", {}, {}, False, "general: off by default"),
    (MM, "pinned", {}, {}, True, "low_latency"),
    (MM, "gb300", {"arch": "sm103"}, {}, True, "low_latency"),
    (
        MM,
        "multimodal",
        {"features": frozenset({"multimodal"})},
        {},
        True,
        "low_latency",
    ),
    (MM, "dspark3", _MM_DSPARK3, {}, True, "low_latency"),
    (
        MM,
        "dspark8",
        {**_MM_DSPARK3, "num_speculative_tokens": 8},
        {},
        True,
        "general: num_speculative_tokens",
    ),
    (
        MM,
        "adaptive verification",
        _MM_DSPARK3,
        {"speculative_config": NS(enable_adaptive_verification=True)},
        True,
        "general: adaptive verification",
    ),
    (
        MM,
        "eagle3",
        {"speculation": "eagle3", "num_speculative_tokens": 3},
        {},
        True,
        "general: speculation",
    ),
    (MM, "hopper", {"arch": "sm90"}, {}, True, "general: arch"),
    (MM, "tp8", {"tp": 8}, {}, True, "general: --tensor-parallel-size"),
    (MM, "ep", {"ep": 4}, {}, True, "general: ep"),
    (
        MM,
        "bf16 kv",
        {"kv_cache_dtype": "bfloat16"},
        {},
        True,
        "general: --kv-cache-dtype",
    ),
    (
        MM,
        "nvfp4 kv",
        {"kv_cache_dtype": "nvfp4"},
        {},
        True,
        "general: --kv-cache-dtype",
    ),
    (MM, "bf16 index", {"indexer_kv_dtype": "bf16"}, {}, True, "general: -ac.indexer"),
    (MM, "block 64", {"block_size": 64}, {}, True, "general: --block-size"),
    (
        MM,
        "2M context",
        {"max_model_len": 1 << 21},
        {},
        True,
        "general: --max-model-len",
    ),
    (MM, "eager", {"graph_mode": "NONE"}, {}, True, "general: graph_mode"),
    (MM, "full mixed", {"graph_mode": "FULL"}, {}, True, "general: graph_mode"),
    (MM, "compiled", {"compile": True}, {}, True, "general: compile"),
    (MM, "fp8 checkpoint", {"checkpoint": "fp8"}, {}, True, "general: checkpoint"),
    (
        MM,
        "nvfp4 experts only",
        {},
        {"quant_config.moe_quant_algo": None},
        True,
        "general: moe_quant_algo",
    ),
    (
        MM,
        "megamoe",
        {"moe_backend": "deep_gemm_mega_moe"},
        {},
        True,
        "general: --moe-backend",
    ),
    (
        MM,
        "sync scheduling",
        {},
        {"scheduler_config.async_scheduling": False},
        True,
        "general: async scheduling",
    ),
    (
        MM,
        "indexer cp",
        {},
        {"attention_config.indexer_decode_cp": True},
        True,
        "general: indexer context parallelism",
    ),
    (
        MM,
        "large graphs only",
        {},
        {"compilation_config": NS(cudagraph_capture_sizes=[128, 256])},
        True,
        "general: capture size",
    ),
    (
        MM,
        "cpu offload",
        {
            "kv_connector": "SimpleCPUOffloadConnector",
            "features": frozenset({"kv_offload"}),
        },
        {},
        True,
        "low_latency",
    ),
    (
        MM,
        "nixl",
        {"kv_connector": "NixlConnector", "features": frozenset({"kv_transfer"})},
        {},
        True,
        "general: --kv-transfer-config",
    ),
    (MM, "lora", {"features": frozenset({"lora"})}, {}, True, "general: features"),
]

DS = "vllm.models.deepseek_v41"
FAMILY_BASE[DS] = (
    {
        "arch": "sm103",
        "libraries": {"deep_gemm": "2.8.1"},
        "hf_config": NS(hidden_size=5120, hc_mult=4),
        "indexer_kv_dtype": "mxfp4",
        "attention_backend": "FLASHINFER_MLA_SPARSE_DSV41",
        "speculation": "dspark",
        "num_speculative_tokens": 5,
    },
    {
        "attention_config.indexer_sparse_logits": True,
        "speculative_config": NS(enable_adaptive_verification=False),
    },
)
TABLE += [
    (DS, "base pinned", {}, {}, True, "low_latency"),
    (DS, "base auto", {}, {}, False, "general: off by default"),
    (DS, "gb200", {"arch": "sm100"}, {}, True, "general: arch is 'sm100'"),
    (DS, "tp8", {"tp": 8}, {}, True, "general: --tensor-parallel-size"),
    (DS, "ep", {"ep": 4}, {}, True, "general: ep is 4"),
    (DS, "dbo", {"micro_batching": True}, {}, True, "general: micro_batching"),
    (DS, "no spec", {"speculation": None}, {}, True, "general: --speculative-config"),
    (
        DS,
        "adaptive verification",
        {},
        {"speculative_config": NS(enable_adaptive_verification=True)},
        True,
        "general: adaptive verification",
    ),
    (DS, "bf16 kv", {"kv_cache_dtype": "bfloat16"}, {}, True, "general: --kv-cache"),
    (
        DS,
        "fp8 indexer",
        {"indexer_kv_dtype": "fp8"},
        {},
        True,
        "general: -ac.indexer_kv_dtype",
    ),  # fmt: skip
    (
        DS,
        "other backend",
        {"attention_backend": "FLASHMLA_SPARSE"},
        {},
        True,
        "general: --attention-backend",
    ),  # fmt: skip
    (
        DS,
        "dense logits",
        {},
        {"attention_config.indexer_sparse_logits": False},
        True,
        "general: -ac.indexer_sparse_logits",
    ),
    (DS, "full graphs", {"graph_mode": "FULL"}, {}, True, "general: graph_mode"),
    (DS, "compiled", {"compile": True}, {}, True, "general: compile"),
    (DS, "no multicast", {"nvlink_multicast": False}, {}, True, "general: nvlink"),
    (DS, "no deep_gemm", {"libraries": {}}, {}, True, "general: deep_gemm"),
    (
        DS,
        "multimodal",
        {"features": frozenset({"multimodal"})},
        {},
        True,
        "low_latency",
    ),  # fmt: skip
    (
        DS,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),  # fmt: skip
]

# DeepSeek-V4.1's general model (SUPPORTS) on sm80 / sm90: Flash's KV sharing;
# PP2 cuts at layer 20 need no relay, PP4 cuts at 10 (layer 8's KV) do.
_DS_FLASH = NS(
    hidden_size=5120,
    hc_mult=4,
    num_hidden_layers=40,
    compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
    kv_source_layer_ids=[2, 8, 14, 20],
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
    candidate_source_layer_id=20,
    candidate_topk_blocks=32,
)
_DS_PP = {"hf_config": _DS_FLASH, "attention_backend": None, "speculation": None}
TABLE += [
    (
        DS,
        "sm80 lora",
        {"arch": "sm80", "features": frozenset({"lora"})},
        {},
        False,
        "none: LoRA on sm80",
    ),
    (
        DS,
        "sm90 lora",
        {"arch": "sm90", "features": frozenset({"lora"})},
        {},
        False,
        "general",
    ),
    (DS, "sm80 pp2", {**_DS_PP, "arch": "sm80", "pp": 2}, {}, False, "general"),
    (
        DS,
        "sm80 flashmla",
        {**_DS_PP, "arch": "sm80", "attention_backend": "FLASHMLA_SPARSE_DSV41"},
        {},
        False,
        "none: --attention-backend FLASHMLA_SPARSE_DSV41 on sm80",
    ),
    (
        DS,
        "sm80 pcp2",
        {**_DS_PP, "arch": "sm80", "pcp": 2},
        {},
        False,
        "none: context parallelism on sm80",
    ),
    (
        DS,
        "sm80 pp4",
        {**_DS_PP, "arch": "sm80", "pp": 4},
        {},
        False,
        "none: cache relay",
    ),
    (
        DS,
        "sm90 pp4",
        {**_DS_PP, "arch": "sm90", "pp": 4},
        {},
        False,
        "none: FLASHMLA_SPARSE_DSV41",
    ),
    (
        DS,
        "sm90 pp4 flashmla",
        {
            **_DS_PP,
            "arch": "sm90",
            "pp": 4,
            "attention_backend": "FLASHMLA_SPARSE_DSV41",
        },
        {},
        False,
        "general",
    ),
    (
        DS,
        "sm90 pp4 pcp",
        {**_DS_PP, "arch": "sm90", "pp": 4, "pcp": 2},
        {},
        False,
        "general",
    ),
    (DS, "sm100 pp4", {**_DS_PP, "arch": "sm100", "pp": 4}, {}, False, "general"),
    (
        DS,
        "sm80 lora off",
        {"arch": "sm80", "features": frozenset({"lora"})},
        {},
        "off",
        "none: LoRA on sm80",
    ),
]


KIMI = "vllm.models.kimi_k3"
_KIMI_LL = f"{KIMI}.nvidia.specialized.low_latency"
_KIMI_DSA = NS(index_rope_dim=0, index_k_norm_type="layernorm")
_KIMI_K3 = NS(**importlib.import_module(_KIMI_LL).MOE_SHAPE)  # MLA only
_KIMI_EP = {"parallel_config.enable_expert_parallel": True}
_KIMI_TP4_EP = {"tp": 4, "dcp": 4, "ep": 4, "moe_backend": "deep_gemm_mega_moe"}
# Kimi K3.1 (DSA) at TP8 / DCP8 with DSpark k4 on an fp8_ds_mla cache.
FAMILY_BASE[KIMI] = (
    {
        "hf_config": NS(**vars(_KIMI_K3), dsa_config=_KIMI_DSA),
        "tp": 8,
        "dcp": 8,
        "kv_cache_dtype": "fp8_ds_mla",
        "speculation": "dspark",
        "num_speculative_tokens": 4,
    },
    {
        "cache_config.cache_dtype": "fp8_ds_mla",
        "parallel_config.enable_expert_parallel": False,
        "speculative_config": NS(enable_adaptive_verification=False),
    },
)
TABLE += [
    (KIMI, "auto", {}, {}, False, "general: off by default"),
    (KIMI, "pinned", {}, {}, True, "low_latency"),
    (KIMI, "gb300", {"arch": "sm103"}, {}, True, "low_latency"),
    (KIMI, "hopper", {"arch": "sm90"}, {}, True, "general: arch"),
    (
        KIMI,
        "no spec",
        {"speculation": None},
        {"speculative_config": None},
        True,
        "low_latency",
    ),  # fmt: skip
    (
        KIMI,
        "kv transfer",
        {"features": frozenset({"kv_transfer"})},
        {},
        True,
        "low_latency",
    ),  # fmt: skip
    (KIMI, "eplb", {"features": frozenset({"eplb"})}, {}, True, "low_latency"),
    (KIMI, "lora", {"features": frozenset({"lora"})}, {}, True, "general: features"),
    (
        KIMI,
        "pp2",
        {"pp": 2, "features": frozenset({"pp"})},
        {},
        True,
        "general: features",
    ),  # fmt: skip
    (
        KIMI,
        "tp4 no ep",
        {"tp": 4, "dcp": 4},
        {},
        True,
        "general: --tensor-parallel-size",
    ),  # fmt: skip
    (KIMI, "tp4 ep megamoe", _KIMI_TP4_EP, _KIMI_EP, True, "low_latency"),
    (
        KIMI,
        "tp4 ep other moe",
        {**_KIMI_TP4_EP, "moe_backend": "auto"},
        _KIMI_EP,
        True,
        "general: deep_gemm_mega_moe",
    ),  # fmt: skip
    (KIMI, "dcp2", {"dcp": 2}, {}, True, "general: dcp"),
    (KIMI, "dbo", {"micro_batching": True}, {}, True, "general: micro_batching"),
    (KIMI, "eager", {"graph_mode": "NONE"}, {}, True, "general: graph_mode"),
    (KIMI, "compiled", {"compile": True}, {}, True, "general: compile"),
    (KIMI, "eagle3", {"speculation": "eagle3"}, {}, True, "general: speculation"),
    (
        KIMI,
        "dspark8",
        {"num_speculative_tokens": 8},
        {},
        True,
        "general: num_speculative_tokens",
    ),  # fmt: skip
    (
        KIMI,
        "adaptive",
        {},
        {"speculative_config": NS(enable_adaptive_verification=True)},
        True,
        "general: adaptive",
    ),  # fmt: skip
    (
        KIMI,
        "bf16 ssm",
        {},
        {"cache_config.mamba_ssm_cache_dtype": "bfloat16"},
        True,
        "general: KDA cache",
    ),  # fmt: skip
    (
        KIMI,
        "other moe",
        {"hf_config": NS(**{**vars(_KIMI_K3), "num_experts": 384})},
        {},
        True,
        "general: num_experts",
    ),  # fmt: skip
    (
        KIMI,
        "indexer rope",
        {
            "hf_config": NS(
                **vars(_KIMI_K3),
                dsa_config=NS(index_rope_dim=64, index_k_norm_type="layernorm"),
            )
        },
        {},
        True,
        "general: RoPE",
    ),  # fmt: skip
    (
        KIMI,
        "bf16 dsa kv",
        {},
        {"cache_config.cache_dtype": "bfloat16"},
        True,
        "general: DSA layers",
    ),  # fmt: skip
    (
        KIMI,
        "k3 mla",
        {"hf_config": _KIMI_K3},
        {"cache_config.cache_dtype": "fp8"},
        True,
        "low_latency",
    ),  # fmt: skip
    (
        KIMI,
        "k3 mla bf16 kv",
        {"hf_config": _KIMI_K3},
        {"cache_config.cache_dtype": "bfloat16"},
        True,
        "general: MLA layers",
    ),  # fmt: skip
    (
        KIMI,
        "k3 dep",
        {"hf_config": _KIMI_K3, "tp": 1, "dcp": 1, "ep": 8},
        {**_KIMI_EP, "cache_config.cache_dtype": "fp8"},
        True,
        "general: TP1 (DEP) without DSA",
    ),  # fmt: skip
]


MUSE = "vllm.models.muse_spark"
_MUSE_LL = f"{MUSE}.nvidia.specialized.low_latency"


def _muse_spec(**over):
    draft = NS(vocab_size=8, draft_vocab_size=8, sample_from_anchor=True)
    spec = {
        "enable_adaptive_verification": False,
        "draft_sample_method": "probabilistic",
        "draft_model_config": NS(hf_config=draft),
    }
    return NS(**{**spec, **over})


FAMILY_BASE[MUSE] = (
    {
        "hf_config": NS(**importlib.import_module(_MUSE_LL).MUSE_SPARK_CONFIG),
        "checkpoint": "modelopt_fp4",
        "kv_cache_dtype": "bfloat16",
        "block_size": 16,
        "ep": 4,
        "speculation": "dspark",
        "num_speculative_tokens": 7,
    },
    {
        "model_config.head_dtype": "bfloat16",
        "model_config.use_fp64_gumbel": False,
        "model_config.hf_text_config": NS(mlp_layer_types=["sparse"]),
        "attention_config.use_trtllm_attention": None,
        "parallel_config.enable_batch_sharded_sampling": None,
        "compilation_config": NS(mode=0),
        "watermark_config": None,
        "speculative_config": _muse_spec(),
    },
)
TABLE += [
    (MUSE, "auto", {}, {}, False, "general: off by default"),
    (MUSE, "pinned", {}, {}, True, "low_latency"),
    (MUSE, "gb300 tp8", {"arch": "sm103", "tp": 8, "ep": 8}, {}, True, "low_latency"),
    (MUSE, "fp8 kv", {"kv_cache_dtype": "fp8"}, {}, True, "low_latency"),
    (MUSE, "hopper", {"arch": "sm90"}, {}, True, "general: arch"),
    (MUSE, "tp2", {"tp": 2, "ep": 2}, {}, True, "general: --tensor-parallel-size"),
    (MUSE, "no ep", {"ep": 1}, {}, True, "general: --enable-expert-parallel"),
    (MUSE, "dp2", {"dp": 2, "ep": 8}, {}, True, "general: --data-parallel-size"),
    (MUSE, "dcp2", {"dcp": 2}, {}, True, "general: --decode-context-parallel"),
    (MUSE, "dbo", {"micro_batching": True}, {}, True, "general: micro_batching"),
    (MUSE, "eager", {"graph_mode": "NONE"}, {}, True, "general: graph_mode"),
    (MUSE, "no spec", {"speculation": None}, {}, True, "general: speculation"),
    (
        MUSE,
        "dspark3",
        {"num_speculative_tokens": 3},
        {},
        True,
        "general: num_speculative_tokens",
    ),  # fmt: skip
    (MUSE, "fp8 e5m2 kv", {"kv_cache_dtype": "fp8_e5m2"}, {}, True, "general: kv"),
    (MUSE, "block 64", {"block_size": 64}, {}, True, "general: --block-size"),
    (
        MUSE,
        "other geometry",
        {"hf_config": NS(hidden_size=5120)},
        {},
        True,
        "general: hidden_size",
    ),  # fmt: skip
    (
        MUSE,
        "triton attn",
        {"attention_backend": "TRITON_ATTN"},
        {},
        True,
        "general: --attention-backend",
    ),  # fmt: skip
    (
        MUSE,
        "mega moe",
        {"moe_backend": "deep_gemm_mega_moe"},
        {},
        True,
        "general: MegaMoE",
    ),  # fmt: skip
    (
        MUSE,
        "compiled",
        {},
        {"compilation_config": NS(mode=3)},
        True,
        "general: torch.compile",
    ),  # fmt: skip
    (
        MUSE,
        "adaptive",
        {},
        {"speculative_config": _muse_spec(enable_adaptive_verification=True)},
        True,
        "general: adaptive verification",
    ),  # fmt: skip
    (
        MUSE,
        "greedy draft",
        {},
        {"speculative_config": _muse_spec(draft_sample_method="greedy")},
        True,
        "general: draft_sample_method",
    ),  # fmt: skip
    (
        MUSE,
        "dense mlp",
        {},
        {"model_config.hf_text_config": NS(mlp_layer_types=["dense"])},
        True,
        "general: dense MLP",
    ),  # fmt: skip
    (
        MUSE,
        "no trtllm decode",
        {},
        {"attention_config.use_trtllm_attention": False},
        True,
        "general: TRT-LLM decode",
    ),  # fmt: skip
    (
        MUSE,
        "batch-sharded sampling",
        {},
        {"parallel_config.enable_batch_sharded_sampling": True},
        True,
        "general: batch-sharded",
    ),  # fmt: skip
    (MUSE, "lora", {"features": frozenset({"lora"})}, {}, True, "general: lora"),
    (
        MUSE,
        "kv transfer",
        {"features": frozenset({"kv_transfer"})},
        {},
        True,
        "general: kv_transfer",
    ),  # fmt: skip
    (
        MUSE,
        "multimodal",
        {"features": frozenset({"multimodal"})},
        {},
        True,
        "low_latency",
    ),  # fmt: skip
]


ERGO = "vllm.models.ergo"
_ERGO_LL = f"{ERGO}.nvidia.specialized.low_latency"
_ERGO_DSPARK8 = {"speculation": "dspark", "num_speculative_tokens": 8}
# TP8 / EP8 on one node of 8 SM100 GPUs.
FAMILY_BASE[ERGO] = (
    {
        "hf_config": NS(**importlib.import_module(_ERGO_LL).ERGO_CONFIG),
        "tp": 8,
        "ep": 8,
        "kv_cache_dtype": "bfloat16",
    },
    {"speculative_config": NS(enable_adaptive_verification=False)},
)
TABLE += [
    (ERGO, "auto", {}, {}, False, "general: off by default"),
    (ERGO, "pinned", {}, {}, True, "low_latency"),
    (ERGO, "gb300", {"arch": "sm103"}, {}, True, "low_latency"),
    (ERGO, "fp8 kv", {"kv_cache_dtype": "fp8"}, {}, True, "low_latency"),
    (ERGO, "dspark8", _ERGO_DSPARK8, {}, True, "low_latency"),
    (
        ERGO,
        "dspark16",
        {**_ERGO_DSPARK8, "num_speculative_tokens": 16},
        {},
        True,
        "general: num_speculative_tokens",
    ),
    (
        ERGO,
        "adaptive verification",
        _ERGO_DSPARK8,
        {"speculative_config": NS(enable_adaptive_verification=True)},
        True,
        "general: adaptive verification",
    ),
    (ERGO, "hopper", {"arch": "sm90"}, {}, True, "general: arch"),
    (ERGO, "tp4", {"tp": 4, "ep": 4}, {}, True, "general: --tensor-parallel-size"),
    (ERGO, "no ep", {"ep": 1}, {}, True, "general: ep is 1"),
    (ERGO, "dp2", {"dp": 2, "ep": 16}, {}, True, "general: --data-parallel-size"),
    (ERGO, "pp2", {"pp": 2}, {}, True, "general: --pipeline-parallel-size"),
    (ERGO, "dcp2", {"dcp": 2}, {}, True, "general: dcp"),
    (ERGO, "dbo", {"micro_batching": True}, {}, True, "general: micro_batching"),
    (
        ERGO,
        "megamoe",
        {"moe_backend": "deep_gemm_mega_moe"},
        {},
        True,
        "general: --moe-backend",
    ),
    (ERGO, "piecewise", {"graph_mode": "PIECEWISE"}, {}, True, "general: graph_mode"),
    (ERGO, "eager", {"graph_mode": "NONE"}, {}, True, "general: graph_mode"),
    (
        ERGO,
        "other geometry",
        {"hf_config": NS(hidden_size=6144)},
        {},
        True,
        "general: hidden_size",
    ),
    (ERGO, "lora", {"features": frozenset({"lora"})}, {}, True, "general: features"),
    (
        ERGO,
        "sleep",
        {"features": frozenset({"sleep_mode"})},
        {},
        True,
        "general: features",
    ),
    (
        ERGO,
        "kv transfer",
        {"features": frozenset({"kv_transfer"})},
        {},
        True,
        "general: features",
    ),
    (ERGO, "eplb", {"features": frozenset({"eplb"})}, {}, True, "general: features"),
    (ERGO, "off", {}, {}, "off", "general"),
]


@pytest.fixture(autouse=True)
def _deep_gemm_usable(monkeypatch):
    # DeepGEMM's usability probes the GPU and nvcc; rows assume a usable one.
    from vllm.utils import deep_gemm

    monkeypatch.setattr(deep_gemm, "is_deep_gemm_supported", lambda: True)


# DeepSeek V4 on ROCm.
DS4_AMD = "vllm.models.deepseek_v4" + AMD
FAMILY_BASE[DS4_AMD] = (dict(tp=8, block_size=256), {})
TABLE += [
    (DS4_AMD, "base auto", {}, {}, False, "general: off by default"),
    (DS4_AMD, "base pinned", {}, {}, True, "mono"),
    (DS4_AMD, "gfx942", {"arch": "gfx942"}, {}, True, "general: arch"),
    (DS4_AMD, "tp4", {"tp": 4}, {}, True, "general: tp"),
    (DS4_AMD, "ep8", {"ep": 8}, {}, True, "general: ep"),
    (DS4_AMD, "dp2", {"dp": 2}, {}, True, "general: dp"),
    (DS4_AMD, "partitioned", {"compute_units": 128}, {}, True, "general: compute"),
    (DS4_AMD, "no flydsl", {"libraries": {}}, {}, True, "general: flydsl"),
    (
        DS4_AMD,
        "multimodal",
        {"features": frozenset({"multimodal", "weight_reload"})},
        {},
        True,
        "mono",
    ),  # fmt: skip
    (
        DS4_AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),  # fmt: skip
]

# DeepSeek V4.1 on ROCm.
DS41_AMD = "vllm.models.deepseek_v41" + AMD
FAMILY_BASE[DS41_AMD] = (dict(block_size=128), {})
_DSPARK5 = {"speculation": "dspark", "num_speculative_tokens": 5}
TABLE += [
    (DS41_AMD, "base auto", {}, {}, False, "general: off by default"),
    (DS41_AMD, "base pinned", {}, {}, True, "mono"),
    (DS41_AMD, "dspark", _DSPARK5, {}, True, "mono"),
    (DS41_AMD, "gfx950 tp2", {"tp": 2}, {}, True, "mono"),
    (DS41_AMD, "gfx942 tp4", {"arch": "gfx942"}, {}, True, "mono"),
    (DS41_AMD, "gfx942 tp2", {"arch": "gfx942", "tp": 2}, {}, True, "general: tp"),
    (DS41_AMD, "gfx90a", {"arch": "gfx90a"}, {}, True, "general: arch"),
    (DS41_AMD, "ep4", {"ep": 4}, {}, True, "general: ep"),
    (DS41_AMD, "dp2", {"dp": 2}, {}, True, "general: dp"),
    (DS41_AMD, "pcp2", {"pcp": 2}, {}, True, "general: pcp"),
    (DS41_AMD, "partitioned", {"compute_units": 128}, {}, True, "general: compute"),
    (
        DS41_AMD,
        "disaggregated decode",
        {"role": "decode", "features": frozenset({"kv_transfer"})},
        {},
        True,
        "mono",
    ),  # fmt: skip
    (
        DS41_AMD,
        "eplb",
        {"features": frozenset({"eplb"})},
        {},
        True,
        "general: features ['eplb']",
    ),  # fmt: skip
]


@pytest.mark.parametrize(
    "family, env, reason",
    [
        (DS4_AMD, {"VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4": "1"}, "A8W4"),
        (DS4_AMD, {"VLLM_ROCM_USE_AITER_LINEAR": "0"}, "FP8 linears"),
        (DS4_AMD, {"VLLM_ROCM_FP8_PADDING": "0"}, "VLLM_ROCM_FP8_PADDING"),
        (DS41_AMD, {"VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4": "1"}, "A8W4"),
        (DS41_AMD, {"ARCH": "gfx942"}, "unset ARCH"),
    ],
)
def test_deepseek_amd_env_declines(monkeypatch, family, env, reason):
    # The DeepSeek mono kernels read AITER layouts that env vars select.
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    choice, why = _route(family, _base(family), pinned=True)
    assert choice == "general" and any(reason in r for r in why), why


# MiniMax-M3 on ROCm.
MM_AMD = "vllm.models.minimax_m3" + AMD
_MM_LAYERS = ["full_attention"] * 3 + ["minimax_m3_sparse"] * 57
FAMILY_BASE[MM_AMD] = (
    dict(
        checkpoint="modelopt_mxfp8",
        hf_config=NS(num_hidden_layers=60, layer_types=_MM_LAYERS),
        moe_backend="aiter",
        block_size=128,
        graph_mode="FULL_DECODE_ONLY",
    ),
    {"kv_transfer_config": None},
)
_MM_PIECEWISE = {"graph_mode": "FULL_AND_PIECEWISE"}
_MM_ALL_SPARSE = {
    **_MM_PIECEWISE,
    "hf_config": NS(num_hidden_layers=60, layer_types=["minimax_m3_sparse"] * 60),
}
_MM_KV = {"features": frozenset({"kv_transfer"})}
_DRAFTER_ONLY = {"model_config.model_options": {"kernels": ["drafter"]}}


def _connector(name: str):
    from vllm.config import KVTransferConfig

    return {
        "kv_transfer_config": KVTransferConfig(kv_connector=name, kv_role="kv_both")
    }


TABLE += [
    (MM_AMD, "base", {}, {}, False, "general: off by default"),
    (MM_AMD, "base pinned", {}, {}, True, "mono"),
    (
        MM_AMD,
        "nvfp4 caches",
        {"kv_cache_dtype": "nvfp4", "indexer_kv_dtype": "nvfp4"},
        {},
        True,
        "mono",
    ),
    (MM_AMD, "piecewise", _MM_PIECEWISE, {}, True, "general: graph_mode"),
    (MM_AMD, "piecewise ffn_launch", _MM_PIECEWISE, {}, "ffn_launch", "ffn_launch"),
    (
        MM_AMD,
        "eagle3 piecewise",
        {**_MM_PIECEWISE, "speculation": "eagle3", "num_speculative_tokens": 3},
        {},
        "ffn_launch",
        "ffn_launch",
    ),
    (
        MM_AMD,
        "2M context",
        {"max_model_len": 1 << 21},
        {},
        True,
        "general: max_model_len",
    ),
    (
        MM_AMD,
        "2M context ffn_launch",
        {"max_model_len": 1 << 21},
        {},
        "ffn_launch",
        "ffn_launch",
    ),
    (MM_AMD, "decode kernels off", {}, _DRAFTER_ONLY, True, "general: speculation"),
    (
        MM_AMD,
        "drafter only",
        {"speculation": "dspark", "num_speculative_tokens": 7},
        _DRAFTER_ONLY,
        True,
        "mono",
    ),
    (
        MM_AMD,
        "drafter only k3",
        {"speculation": "dspark", "num_speculative_tokens": 3},
        _DRAFTER_ONLY,
        True,
        "general: num_speculative_tokens",
    ),
    (
        MM_AMD,
        "all sparse piecewise",
        _MM_ALL_SPARSE,
        {},
        "ffn_launch",
        "general: sparse attention on layers 3",
    ),
    (
        MM_AMD,
        "no aiter moe",
        {**_MM_PIECEWISE, "moe_backend": "auto"},
        {},
        "ffn_launch",
        "general: moe_backend",
    ),
    (MM_AMD, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch"),
    (
        MM_AMD,
        "partitioned gpu",
        {"compute_units": 128},
        {},
        True,
        "general: compute_units",
    ),
    (MM_AMD, "tp8", {"tp": 8}, {}, True, "general: tp"),
    (
        MM_AMD,
        "bf16 kv",
        {"kv_cache_dtype": "bfloat16"},
        {},
        True,
        "general: needs both fp8",
    ),
    (
        MM_AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),
    (
        MM_AMD,
        "canonical kv connector",
        _MM_KV,
        _connector("UMBPStoreConnector"),
        True,
        "mono",
    ),
    (
        MM_AMD,
        "other kv connector",
        _MM_KV,
        _connector("ExampleConnector"),
        True,
        "general: noncanonical",
    ),
]


@pytest.fixture(autouse=True)
def _shuffle_kv_env(monkeypatch):
    # MiniMax-M3 mono serves fp8 caches only on AITER's shuffled KV layout.
    monkeypatch.setenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", "1")


# Kimi-K3 on ROCm.
KIMI_AMD = "vllm.models.kimi_k3" + AMD
_K3_TEXT = NS(
    hidden_size=7168,
    num_experts=896,
    attn_res_block_size=12,
    linear_attn_config={"num_heads": 96, "head_dim": 128, "short_conv_kernel_size": 4},
)
_K3_SPEC = NS(
    num_speculative_tokens=7,
    enable_adaptive_verification=True,
    uses_dynamic_speculative_decoding=lambda: False,
)
FAMILY_BASE[KIMI_AMD] = (
    {"tp": 8, "dcp": 8, "hf_config": _K3_TEXT},
    {
        "model_config.dtype": torch.bfloat16,
        "model_config.hf_text_config": _K3_TEXT,
        "cache_config.cache_dtype": "fp8",
        "parallel_config.decode_context_parallel_size": 8,
        "speculative_config": None,
        "kv_transfer_config": None,
    },
)


def _k3_kv(connector: str) -> dict:
    return {
        "kv_transfer_config": NS(
            kv_connector=connector, kv_connector_module_path=None, kv_role="kv_consumer"
        )
    }


TABLE += [
    (KIMI_AMD, "base auto", {}, {}, False, "general: off by default"),
    (KIMI_AMD, "base pinned", {}, {}, True, "low_latency"),
    (KIMI_AMD, "dcp1", {"dcp": 1}, {}, True, "low_latency"),
    (KIMI_AMD, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch is 'gfx942'"),
    (KIMI_AMD, "partitioned", {"compute_units": 128}, {}, True, "general: compute_u"),
    (KIMI_AMD, "tp4", {"tp": 4, "dcp": 4}, {}, True, "general: tp is 4"),
    (KIMI_AMD, "dcp2", {"dcp": 2}, {}, True, "general: dcp is 2"),
    (KIMI_AMD, "ep", {"ep": 8}, {}, True, "general: ep is 8"),
    (KIMI_AMD, "compiled", {"compile": True}, {}, True, "general: compile is on"),
    (
        KIMI_AMD,
        "dspark16",
        {"speculation": "dspark", "num_speculative_tokens": 16},
        {"speculative_config": NS(**vars(_K3_SPEC) | {"num_speculative_tokens": 16})},
        True,
        "general: num_speculative_tokens is 16",
    ),
    (
        KIMI_AMD,
        "adaptive verification",
        {"speculation": "dspark", "num_speculative_tokens": 7},
        {"speculative_config": _K3_SPEC},
        True,
        "general: adaptive verification",
    ),
    (
        KIMI_AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),  # fmt: skip
    (
        KIMI_AMD,
        "multimodal",
        {"features": frozenset({"multimodal", "prompt_embeds"})},
        {},
        True,
        "low_latency",
    ),  # fmt: skip
    (
        KIMI_AMD,
        "mooncake consumer",
        {"features": frozenset({"kv_transfer"}), "kv_connector": "MooncakeConnector"},
        _k3_kv("MooncakeConnector"),
        True,
        "low_latency",
    ),
    (
        KIMI_AMD,
        "nixl consumer",
        {"features": frozenset({"kv_transfer"}), "kv_connector": "NixlConnector"},
        _k3_kv("NixlConnector"),
        True,
        "general: kv_connector is 'NixlConnector'",
    ),
    (
        KIMI_AMD,
        "kv offload",
        {"features": frozenset({"kv_offload"})},
        {},
        True,
        "general: features ['kv_offload']",
    ),  # fmt: skip
    (
        KIMI_AMD,
        "replayssm",
        {},
        {"cache_config.use_replayssm": True},
        True,
        "general: ReplaySSM",
    ),  # fmt: skip
    (
        KIMI_AMD,
        "k2 shapes",
        {},
        {"model_config.hf_text_config": NS(**vars(_K3_TEXT) | {"hidden_size": 4096})},
        True,
        "general: model shapes",
    ),
]

# MUSE-Spark on ROCm.
MUSE_AMD = "vllm.models.muse_spark" + AMD
FAMILY_BASE[MUSE_AMD] = (
    dict(
        hf_config=NS(
            **importlib.import_module(
                "vllm.models.muse_spark.amd.specialized.mono.shape"
            ).KERNEL_CONFIG
        ),
        kv_cache_dtype="bfloat16",
        block_size=16,
        tp=8,
        ep=8,
        speculation="dspark",
        num_speculative_tokens=7,
    ),
    {"parallel_config.expert_placement_strategy": "linear"},
)
TABLE += [
    (MUSE_AMD, "auto", {}, {}, False, "general: off by default"),
    (MUSE_AMD, "pinned", {}, {}, True, "mono"),
    (MUSE_AMD, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch"),
    (MUSE_AMD, "tp4", {"tp": 4, "ep": 4}, {}, True, "general: tp is 4"),
    (MUSE_AMD, "no ep", {"ep": 1}, {}, True, "general: --enable-expert-parallel"),
    (MUSE_AMD, "dp2", {"dp": 2, "ep": 16}, {}, True, "general: dp is 2"),
    (
        MUSE_AMD,
        "pp2",
        {"pp": 2, "features": frozenset({"pp"})},
        {},
        True,
        "general: features ['pp']",
    ),
    (MUSE_AMD, "dcp2", {"dcp": 2}, {}, True, "general: dcp is 2"),
    (MUSE_AMD, "block 64", {"block_size": 64}, {}, True, "general: block_size is 64"),
    (MUSE_AMD, "fp16", {"dtype": "float16"}, {}, True, "general: dtype"),
    (
        MUSE_AMD,
        "fp8 kv",
        {"kv_cache_dtype": "fp8"},
        {},
        True,
        "general: kv_cache_dtype",
    ),
    (
        MUSE_AMD,
        "triton attention",
        {"attention_backend": "TRITON_ATTN"},
        {},
        True,
        "general: attention_backend",
    ),
    (
        MUSE_AMD,
        "dspark3",
        {"num_speculative_tokens": 3},
        {},
        True,
        "general: num_speculative_tokens",
    ),
    (
        MUSE_AMD,
        "no spec",
        {"speculation": None, "num_speculative_tokens": 0},
        {},
        True,
        "general: num_speculative_tokens",
    ),
    (
        MUSE_AMD,
        "partitioned gpu",
        {"compute_units": 32},
        {},
        True,
        "general: compute_units",
    ),
    (MUSE_AMD, "no flydsl", {"libraries": {}}, {}, True, "general: flydsl"),
    (
        MUSE_AMD,
        "other geometry",
        {"hf_config": NS(hidden_size=4096)},
        {},
        True,
        "general: hidden_size",
    ),
    (
        MUSE_AMD,
        "round robin",
        {},
        {"parallel_config.expert_placement_strategy": "round_robin"},
        True,
        "general: expert placement",
    ),
    (
        MUSE_AMD,
        "multimodal",
        {"features": frozenset({"multimodal", "prompt_embeds"})},
        {},
        True,
        "mono",
    ),
    (
        MUSE_AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),
    (
        MUSE_AMD,
        "eplb",
        {"features": frozenset({"eplb"})},
        {},
        True,
        "general: features ['eplb']",
    ),
    (
        MUSE_AMD,
        "weight reload",
        {"features": frozenset({"weight_reload"})},
        {},
        True,
        "general: features ['weight_reload']",
    ),
]

# Mistral Large 4 on ROCm.
ML4_AMD = "vllm.models.mistral.mistral_large4" + AMD
# An MXFP4 a4w4 checkpoint; block-FP8 ones need the re-quantization env.
FAMILY_BASE[ML4_AMD] = ({}, {"model_config.quantization": "quark"})
TABLE += [
    (ML4_AMD, "base auto", {}, {}, False, "general: off by default"),
    (ML4_AMD, "base pinned", {}, {}, True, "mono"),
    (ML4_AMD, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch"),
    (ML4_AMD, "240 cus", {"compute_units": 240}, {}, True, "general: compute_units"),
    (ML4_AMD, "no flydsl", {"libraries": {}}, {}, True, "general: flydsl"),
    (ML4_AMD, "tp8", {"tp": 8}, {}, True, "general: tp"),
    (ML4_AMD, "ep", {"ep": 4}, {}, True, "general: ep"),
    (ML4_AMD, "dp2", {"dp": 2}, {}, True, "general: dp"),
    (ML4_AMD, "dbo", {"micro_batching": True}, {}, True, "general: micro_batching"),
    (ML4_AMD, "compiled", {"compile": True}, {}, True, "general: compile"),
    (ML4_AMD, "bf16 kv", {"kv_cache_dtype": "bfloat16"}, {}, True, "mono"),
    (
        ML4_AMD,
        "fp8 e5m2 kv",
        {"kv_cache_dtype": "fp8_e5m2"},
        {},
        True,
        "general: kv_cache_dtype",
    ),  # fmt: skip
    (ML4_AMD, "block 8", {"block_size": 8}, {}, True, "general: block_size"),
    (
        ML4_AMD,
        "dspark3",
        {"speculation": "dspark", "num_speculative_tokens": 3},
        {},
        True,
        "mono",
    ),  # fmt: skip
    (
        ML4_AMD,
        "dspark12",
        {"speculation": "dspark", "num_speculative_tokens": 12},
        {},
        True,
        "general: num_speculative_tokens",
    ),  # fmt: skip
    (
        ML4_AMD,
        "mtp",
        {"speculation": "mtp", "num_speculative_tokens": 1},
        {},
        True,
        "general: speculation",
    ),  # fmt: skip
    (
        ML4_AMD,
        "multimodal",
        {"features": frozenset({"multimodal"})},
        {},
        True,
        "mono",
    ),  # fmt: skip
    (
        ML4_AMD,
        "lora",
        {"features": frozenset({"lora"})},
        {},
        True,
        "general: features ['lora']",
    ),  # fmt: skip
    (
        ML4_AMD,
        "kv transfer",
        {"features": frozenset({"kv_transfer"})},
        {},
        True,
        "general: features ['kv_transfer']",
    ),  # fmt: skip
    (
        ML4_AMD,
        "fp8 not requantized",
        {},
        {"model_config.quantization": "fp8"},
        True,
        "general: MXFP4 a4w4",
    ),  # fmt: skip
]

# Qwen4Exp (Qwen4-35B-A3B) on ROCm.
QWEN4_AMD = "vllm.models.qwen4_exp" + AMD
FAMILY_BASE[QWEN4_AMD] = (
    dict(
        hf_config=NS(
            **importlib.import_module(
                "vllm.models.qwen4_exp.amd.specialized.mono.shape"
            ).MODEL_SHAPE
        ),
        kv_cache_dtype="bfloat16",
        tp=1,
        speculation="mtp",
        num_speculative_tokens=3,
    ),
    {"parallel_config.enable_expert_parallel": False},
)
TABLE += [
    (QWEN4_AMD, "auto", {}, {}, False, "general: off by default"),
    (QWEN4_AMD, "pinned", {}, {}, True, "mono"),
    (
        QWEN4_AMD,
        "no spec",
        {"speculation": None, "num_speculative_tokens": 0},
        {},
        True,
        "mono",
    ),
    (
        QWEN4_AMD,
        "mtp4",
        {"num_speculative_tokens": 4},
        {},
        True,
        "general: num_speculative_tokens",
    ),
    (QWEN4_AMD, "dspark", {"speculation": "dspark"}, {}, True, "general: speculation"),
    (QWEN4_AMD, "mi300x", {"arch": "gfx942"}, {}, True, "general: arch"),
    (QWEN4_AMD, "tp2", {"tp": 2}, {}, True, "general: tp is 2"),
    (QWEN4_AMD, "fp16", {"dtype": "float16"}, {}, True, "general: dtype"),
    (QWEN4_AMD, "no flydsl", {"libraries": {}}, {}, True, "general: flydsl"),
    (
        QWEN4_AMD,
        "partitioned gpu",
        {"compute_units": 32},
        {},
        True,
        "general: compute_units",
    ),
    (
        QWEN4_AMD,
        "other geometry",
        {"hf_config": NS(hidden_size=4096)},
        {},
        True,
        "general: hidden_size",
    ),
    (
        QWEN4_AMD,
        "ep",
        {},
        {"parallel_config.enable_expert_parallel": True},
        True,
        "general: expert parallelism",
    ),
    (
        QWEN4_AMD,
        "sequence-parallel moe",
        {},
        {"parallel_config.use_sequence_parallel_moe": True},
        True,
        "general: sequence-parallel",
    ),
    (
        QWEN4_AMD,
        "replayssm",
        {},
        {"cache_config.use_replayssm": True},
        True,
        "general: ReplaySSM",
    ),
    (
        QWEN4_AMD,
        "multimodal",
        {"features": frozenset({"multimodal"})},
        {},
        True,
        "mono",
    ),
    (
        QWEN4_AMD,
        "prompt embeds",
        {"features": frozenset({"prompt_embeds"})},
        {},
        True,
        "general: features ['prompt_embeds']",
    ),
    (
        QWEN4_AMD,
        "pp2",
        {"pp": 2, "features": frozenset({"pp"})},
        {},
        True,
        "general: features ['pp']",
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
    base = _base(
        family, **settings_over, **{"scheduler_config.max_num_seqs": max_num_seqs}
    )
    cfg = dataclasses.replace(base, **over)
    choice, why = _route(family, cfg, pinned)
    expected, _, reason = expected.partition(": ")
    assert choice == expected, why
    assert not reason or any(reason in r for r in why), why


def test_decline_names_the_flag():
    from vllm.models.model_info import mismatches

    supports = importlib.import_module(GLM_LL).supports
    cfg = dataclasses.replace(_base(), kv_cache_dtype="bfloat16")
    assert supports(cfg) == [
        "kv_cache_dtype is 'bfloat16', needs 'fp8' (set --kv-cache-dtype 'fp8')"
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
        assert bool(got) != ok, got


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

    assert resolved("Glm5NextForCausalLM") == "fp8"
    assert resolved("Qwen4ExpForCausalLM") == "bf16"
    assert resolved("Glm5NextForCausalLM", indexer_kv_dtype="fp8_e4m3") == "fp8_e4m3"
    assert resolved("LlamaForCausalLM", indexer_kv_dtype="fp8") is None


def test_ranks_take_first_candidate_all_accept(monkeypatch, tmp_path):
    # Every rank runs each candidate's supports(); a decline on any rank (a
    # raise included) falls through to the next candidate, and a named
    # directory that a rank declines fails startup naming that rank. The
    # general model's SUPPORTS is the last candidate: its decline fails startup
    # with every candidate's reasons, also under `off`.
    from vllm.models import _routing

    assert _routing._matches_pin(GLM_LL, "nvidia/specialized/low_latency")
    assert not _routing._matches_pin(GLM_LL, "latency")

    def boom(cfg):
        raise RuntimeError("probe failed")

    accept = dataclasses.replace(
        importlib.import_module(GLM_LL).MODEL_INFO, speculators={}
    )
    infos = {"fam.nvidia.specialized.a": accept, "fam.nvidia.specialized.b": accept}
    names = list(infos)
    other_rank = [2, 2, 2]  # rank 1's vote per candidate; 2 (world size) accepts
    monkeypatch.setattr(_routing, "_info", infos.__getitem__)
    monkeypatch.setattr(_routing, "family_of", lambda mc: "fam")
    monkeypatch.setattr(_routing, "route_config", lambda cfg, device: _base())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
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

    # A family with SUPPORTS and no SPECIALIZED, found the way routing finds it.
    (tmp_path / "fam" / "nvidia").mkdir(parents=True)
    (tmp_path / "fam" / "__init__.py").touch()
    (tmp_path / "fam" / "nvidia" / "__init__.py").write_text(
        "WHY = []\n\n\ndef SUPPORTS(cfg):\n    return WHY\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(_routing, "platform_folder", lambda: "nvidia")
    general = _routing.general_candidate("fam", "nvidia")
    assert general == "fam.nvidia"
    general_why = importlib.import_module(general).WHY
    off = NS(specialized_model="off", architectures=["Arch"])
    assert _routing.route(NS(model_config=off)).candidates == [general]
    assert agree(candidates=[*names, general]) == ""
    general_why.append("LoRA on sm80")
    with pytest.raises(
        ValueError, match="b: declined on rank 1; see its log; general: LoRA on sm80$"
    ):
        agree(candidates=[*names, general])
    with pytest.raises(ValueError, match="nothing runs this deployment: general: LoRA"):
        agree("off", [general])
    general_why.clear()
    other_rank[2] = 1
    with pytest.raises(ValueError, match="general: declined on rank 1"):
        agree(candidates=[*names, general])


def test_model_options(monkeypatch):
    # Each class takes the keys it declares; keys no options class of the family
    # declares fail, keys only a non-running directory declares are ignored.
    from vllm.models import _routing
    from vllm.models.model import options

    general = importlib.import_module(f"{GLM}.nvidia")
    Directory = importlib.import_module(GLM_LL).MODEL_INFO.options  # noqa: N806
    assert Directory is not None

    @dataclasses.dataclass(frozen=True)
    class Family:
        flag: bool = False

    monkeypatch.setattr(general, "OPTIONS", Family, raising=False)
    given = {"flag": True, "policy": {"moe": "1-4:per_route"}}
    cfg = NS(model_config=NS(model_options=given))
    assert options(cfg, Family) == Family(flag=True)
    assert options(cfg, Directory) == Directory(policy=given["policy"])
    for choices in ([GLM_LL], []):
        _routing.check_options(GLM, choices, given)
        with pytest.raises(ValueError, match=r"accepted: \['flag', 'policy'\]"):
            _routing.check_options(GLM, choices, {"unknown_key": {}})


def test_preset_fills_only_unset_flags():
    # Naming a directory equals typing its preset's flags; a flag the user typed
    # wins, also through an alias, dict fields merge per key, and model config
    # fields are refused.
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models._routing import fill_preset

    preset = importlib.import_module(GLM_LL).MODEL_INFO.preset
    named = EngineArgs(model="m")
    fill_preset(named, preset)
    assert named == EngineArgs(model="m", **preset)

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

    info = ModelInfo(supports=lambda cfg: [], speculators={"mtp": "spec:FastDraft"})
    monkeypatch.setattr(_routing, "_info", lambda directory: info)
    monkeypatch.setattr(_routing, "_load", lambda ref, package: FastDraft)
    target = NS(specialized_choice="fam.nvidia.specialized.draft")
    spec = NS(method="mtp", draft_model_config=None)
    cfg = NS(model_config=target, speculative_config=spec)
    assert _routing.model_class(cfg, target, Speculator, "Arch") is Speculator
    assert _routing.speculator_class(cfg, Speculator) is FastDraft


def test_draft_class_per_architecture(monkeypatch):
    """A speculator may name one draft class per draft architecture; a draft
    architecture it doesn't list fails startup naming it."""
    from vllm.models import _routing
    from vllm.utils import import_utils

    class General:
        pass

    class Mla(General):
        pass

    class Spec:
        draft_model_class = {"MlaDraft": "draft:Mla"}

    monkeypatch.setattr(_routing, "_load", lambda ref, package: {"draft:Mla": Mla}[ref])
    monkeypatch.setattr(import_utils, "resolve_obj_by_qualname", lambda q: object)
    draft = NS()
    spec = NS(
        method="dspark",
        draft_model_config=draft,
        speculator_config=NS(speculator_class="x.Spec"),
    )
    target = NS(specialized_choice="fam.nvidia.specialized.ll")
    cfg = NS(model_config=target, speculative_config=spec)
    monkeypatch.setattr(_routing, "speculator_class", lambda cfg, general: Spec)
    assert _routing.model_class(cfg, draft, General, "MlaDraft") is Mla
    with pytest.raises(ValueError, match="no draft class for GqaDraft"):
        _routing.model_class(cfg, draft, General, "GqaDraft")
