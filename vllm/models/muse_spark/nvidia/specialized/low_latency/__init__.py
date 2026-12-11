# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark low-latency decode: an executor for FULL-graph DSpark verify steps
(one request, 1 + 7 tokens) over the general backbone, at TP4/8/16 with EP = TP
on SM100-family GPUs, with the fused DSpark draft. Other steps run the general
layers."""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

# The one text config the providers are built for.
MUSE_SPARK_CONFIG = {
    "hidden_size": 8192,
    "num_attention_heads": 128,
    "num_key_value_heads": 16,
    "head_dim": 64,
    "num_local_experts": 256,
    "num_experts_per_tok": 8,
    "moe_hidden_size": 4096,
    "num_shared_experts": 0,
}
# TP sizes whose all-reduce runs FlashInfer's MNNVL backend.
MNNVL_TPS = (8, 16)


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"sm100", "sm101", "sm102", "sm103"},
        model_shape=MUSE_SPARK_CONFIG,
        tp={4, 8, 16},
        pp={1},
        dp={1},
        dcp={1},
        micro_batching=False,
        # The loop runs only in FULL decode graphs; other steps run the general
        # layers.
        graph_mode={"FULL_AND_PIECEWISE", "FULL_DECODE_ONLY", "FULL"},
        speculation={"dspark"},
        # Verify steps are one request of 8 tokens.
        num_speculative_tokens={7},
        kv_cache_dtype={"bfloat16", "fp8"},
        block_size={16},
        # attn2 reads FlashInfer's TRT-LLM decode metadata.
        attention_backend={None, "FLASHINFER"},
    )
    if cfg.ep != cfg.tp:
        out.append(f"ep is {cfg.ep}, needs EP = TP (set --enable-expert-parallel)")
    if cfg.moe_backend == "deep_gemm_mega_moe":
        out.append("the MegaMoE backend (set --moe-backend auto)")

    import vllm.envs as envs
    from vllm.config import CompilationMode

    s = cfg.settings
    model = s.model_config
    # The decode loop runs in forward, and the fused draft layers are exact to
    # the eager ones only.
    if s.compilation_config.mode != CompilationMode.NONE:
        out.append("torch.compile (compilation modes but NONE)")
    if s.parallel_config.enable_batch_sharded_sampling:
        out.append("batch-sharded sampling")
    if getattr(s, "watermark_config", None) is not None:
        out.append("watermarking")
    types = getattr(model.hf_text_config, "mlp_layer_types", ())
    if any(kind != "sparse" for kind in types):
        out.append("dense MLP layers")
    if s.attention_config.use_trtllm_attention is False:
        out.append("FlashInfer attention without its TRT-LLM decode")
    if not envs.VLLM_ALLREDUCE_USE_FLASHINFER:
        out.append("VLLM_ALLREDUCE_USE_FLASHINFER=0")
    backend = envs.VLLM_FLASHINFER_ALLREDUCE_BACKEND
    if cfg.tp in MNNVL_TPS and backend not in ("auto", "mnnvl"):
        out.append(f"TP{cfg.tp} with VLLM_FLASHINFER_ALLREDUCE_BACKEND={backend}")
    spec = s.speculative_config
    if spec is not None:
        # The draft runs the fused Markov loop, which the draft model checks
        # again at load against its weights.
        if spec.enable_adaptive_verification:
            out.append("adaptive verification")
        if spec.draft_sample_method != "probabilistic":
            out.append(
                f"draft_sample_method is {spec.draft_sample_method!r}, needs "
                "'probabilistic' (set --speculative-config)"
            )
        if str(model.head_dtype).removeprefix("torch.") != "bfloat16":
            out.append("draft logits but BF16 (head_dtype)")
        if model.use_fp64_gumbel:
            out.append("FP64 Gumbel sampling")
        draft = spec.draft_model_config.hf_config
        if getattr(draft, "dspark_draft_topk", None) is not None:
            out.append("a DSpark draft top-k")
        if not getattr(draft, "sample_from_anchor", True):
            out.append("DSpark drafts without sample_from_anchor")
        if getattr(draft, "draft_vocab_size", None) not in (
            None,
            getattr(draft, "vocab_size", None),
        ):
            out.append("a reduced DSpark draft vocabulary")
    return out


MODEL_INFO = ModelInfo(
    replaces={"MuseSparkForConditionalGeneration": "model:LowLatencyMuseSpark"},
    supports=supports,
    # The Omni class embeds before forward; the executor takes the embeddings.
    features={"multimodal", "prompt_embeds"},
    # The general model ran by default before; this runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:LowLatencyDSpark"},
    preset={
        "enable_expert_parallel": True,
        "block_size": 16,
        "speculative_config": {
            "method": "dspark",
            "model": "Inferact/Muse-Spark-Open-DSpark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
            "enable_adaptive_verification": False,
        },
    },
)
