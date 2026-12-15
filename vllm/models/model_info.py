# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declarations core reads before importing model code: `ModelInfo`, the
`DeploymentConfig` a directory's `supports` decides on, and `mismatches()`.
Import-light: the only vLLM module a declaration imports."""

from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DeploymentConfig:
    """One deployment, normalized to strings and ints; built on each rank with
    that rank's probed hardware."""

    arch: str
    libraries: Mapping[str, str]
    # SMs (NVIDIA) or CUs (AMD) on the rank's GPU.
    compute_units: int
    # Whether the TP group's communicator has an NVLink multicast buffer.
    nvlink_multicast: bool
    dtype: str
    max_model_len: int
    checkpoint: str
    hf_config: Any
    expert_quantization: str | None
    # Resolved: "auto" becomes the checkpoint's or the model's dtype.
    kv_cache_dtype: str
    # Resolved like kv_cache_dtype; None without an indexer.
    indexer_kv_dtype: str | None
    kv_connector: str | None
    attention_backend: str | None
    moe_backend: str | None
    tp: int
    pp: int
    dp: int
    ep: int
    dcp: int
    pcp: int
    micro_batching: bool
    speculation: str | None
    num_speculative_tokens: int
    graph_mode: str | None
    compile: bool
    role: str
    features: frozenset[str]
    block_size: int | None
    # The whole resolved engine config, read-only.
    settings: Any = field(repr=False, compare=False)


# Engine features: general models handle them all; a directory declines one in
# use that its `features` doesn't list.
ENGINE_FEATURES = (
    "sleep_mode",
    "weight_reload",
    "batch_invariance",
    "kv_transfer",
    "elastic_ep",
    "kv_offload",
    "weight_offload",
    "routed_expert_capture",
    "dynamic_speculation",
)
# Model capabilities, declared by every model.
CAPABILITIES = (
    "lora",
    "eplb",
    "multimodal",
    "prompt_embeds",
    "pp",
    "hc_sp",
    "replayssm",
    "kv_cache_grouping",
    "multi_kv_head_dcp",
    "mm_encoder_tp_data",
    "mm_device_normalize",
)
TASKS = ("generate", "pooling", "transcription", "transcription_only")
KINDS = ("default", "hybrid", "attention_free")
INPUTS = ("raw_tokens", "mm_raw_only")


@dataclass(frozen=True, kw_only=True)
class ModelInfo:
    """One implementation's declaration: a model class's (its registry entry or
    `register_model`) or a specialized directory's (its `__init__.py`). On a
    directory core reads only features, options and the directory fields. Set
    fields are stored as frozensets."""

    features: Set[str] = frozenset()
    # What it serves, and its scoring and default pooling.
    tasks: Set[str] = frozenset({"generate"})
    score_type: str = "bi-encoder"
    seq_pooling: str = "LAST"
    tok_pooling: str = "ALL"
    # Structure: attention type, layer kind, and recurrent state.
    attn_type: str = "decoder"
    kind: str = "default"
    has_inner_state: bool = False
    has_noops: bool = False
    # The sparse-attention indexer key dtype "auto" means; None: no indexer.
    indexer_kv_dtype: str | None = None
    # Raw inputs it needs: "raw_tokens", "mm_raw_only" (multimodal only).
    inputs: Set[str] = frozenset()
    # Draft models: speculator config class (qualified name) and whether it may
    # reuse the target's input embedding under PP.
    speculator_config_class: str | None = None
    may_use_target_embed: bool = False
    # Multimodal: supported video pruning methods.
    video_pruning_methods: tuple[str, ...] = ()
    # Directory: the options dataclass it reads (a general model's is its
    # platform folder's `OPTIONS`).
    options: type | None = None
    # Directory: architecture -> "module:Class" built instead of the general class.
    replaces: Mapping[str, str] = field(default_factory=dict, hash=False)
    # Directory: reasons to decline a deployment; empty accepts. Runs once per
    # rank with every field filled. A general model's is its platform folder's
    # `SUPPORTS` (absent: it accepts).
    supports: Callable[[DeploymentConfig], list[str]] | None = None
    # Directory: False means `auto` skips it; it runs only when named.
    default_on: bool = False
    # Directory: speculation method -> "module:Class" of its speculator.
    speculators: Mapping[str, str] = field(default_factory=dict, hash=False)
    # Directory: EngineArgs field -> value, filled in when it is named.
    preset: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        for name in ("features", "tasks", "inputs"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        for name, value, allowed in (
            ("features", self.features, ENGINE_FEATURES + CAPABILITIES),
            ("tasks", self.tasks, TASKS),
            ("kind", {self.kind}, KINDS),
            ("inputs", self.inputs, INPUTS),
        ):
            if unknown := set(value) - set(allowed):
                raise ValueError(f"ModelInfo {name} {sorted(unknown)} not in {allowed}")


# Fields only a specialized directory sets.
DIRECTORY_FIELDS = ("replaces", "supports", "default_on", "speculators", "preset")
# The flag that sets each field, named in decline messages.
FLAGS = {
    "kv_cache_dtype": "--kv-cache-dtype",
    "indexer_kv_dtype": "-ac.indexer_kv_dtype",
    "kv_connector": "--kv-transfer-config",
    "attention_backend": "--attention-backend",
    "moe_backend": "--moe-backend",
    "block_size": "--block-size",
    "dtype": "--dtype",
    "max_model_len": "--max-model-len",
    "tp": "--tensor-parallel-size",
    "pp": "--pipeline-parallel-size",
    "dp": "--data-parallel-size",
    "dcp": "--decode-context-parallel-size",
    "pcp": "--prefill-context-parallel-size",
    "graph_mode": "-cc.cudagraph_mode",
    "speculation": "--speculative-config",
    "num_speculative_tokens": "--speculative-config",
}
_KEYWORDS = frozenset(DeploymentConfig.__dataclass_fields__) - {"features", "settings"}
# Spellings of one KV cache format: "fp8" also matches these.
_KV_VARIANTS = {"fp8": ("fp8_e4m3",)}


def _older(have: str, minimum: str) -> bool:
    """PEP 440 comparison, so pre-releases and short versions order correctly."""
    from packaging.version import InvalidVersion, Version

    try:
        return Version(have) < Version(minimum)
    except InvalidVersion:
        return True


def _describe(want: Any) -> str:
    if isinstance(want, range):
        return f"{want.start}..{want.stop - 1}"
    numeric = [w for w in want if isinstance(w, int)]
    shown = [
        repr(w) for w in sorted(numeric) + sorted(set(want) - set(numeric), key=str)
    ]
    if len(shown) == 1:
        return shown[0]
    return f"{', '.join(shown[:-1])} or {shown[-1]}"


def mismatches(cfg: DeploymentConfig, **allowed: Any) -> list[str]:
    """Reasons `cfg` falls outside `allowed` (DeploymentConfig field -> allowed
    values; `model_shape` compares hf_config attributes), naming the flag."""
    out: list[str] = []
    for name, want in allowed.items():
        if name == "libraries":
            for lib, minimum in want.items():
                have = cfg.libraries.get(lib)
                if have is None or _older(have, minimum):
                    out.append(f"{lib} is {have}, needs >= {minimum}")
        elif name == "model_shape":
            for key, value in want.items():
                have = getattr(cfg.hf_config, key, None)
                if have != value:
                    out.append(f"{key} is {have!r}, needs {value!r}")
        elif name not in _KEYWORDS:
            raise TypeError(f"mismatches() got an unknown keyword {name!r}")
        elif isinstance(want, bool):
            # False: the setting must be off; True: it must be on.
            have = getattr(cfg, name)
            if bool(have) != want:
                state = "on, not supported" if have else "off, needs on"
                out.append(f"{name} is {state}")
        else:
            have = getattr(cfg, name)
            accepted = want
            if name == "kv_cache_dtype":
                accepted = set(want).union(
                    *(_KV_VARIANTS.get(w, ()) for w in want if isinstance(w, str))
                )
            if have not in accepted:
                need = _describe(want)
                flag = FLAGS.get(name)
                hint = f" (set {flag} {need})" if flag else ""
                out.append(f"{name} is {have!r}, needs {need}{hint}")
    return out
