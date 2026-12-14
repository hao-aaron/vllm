# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core-private routing: the engine filters a family's specialized directories,
every rank chooses the first candidate all accept (the general model last), and
the choice picks the classes."""

import contextlib
import copy
import dataclasses
import importlib
import importlib.metadata
import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import regex as re

from vllm.logger import init_logger
from vllm.models.model_info import ENGINE_FEATURES, DeploymentConfig, ModelInfo

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

logger = init_logger(__name__)

MODES = ("auto", "off")
# Libraries probed for `DeploymentConfig.libraries`.
PROBED_LIBRARIES = (
    "flashinfer-python",
    "nvidia-cutlass-dsl",
    "deep_gemm",
    "flydsl",
    "tilelang",
    "torch",
)


@dataclass
class Decision:
    family: str | None
    candidates: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


# The platform folder of each platform's general model.
FOLDERS = {"cuda": "nvidia", "rocm": "amd"}


def platform_folder() -> str | None:
    from vllm.platforms import current_platform

    if current_platform.is_cuda():
        return FOLDERS["cuda"]
    if current_platform.is_rocm():
        return FOLDERS["rocm"]
    return None


def _arch(device: int) -> str:
    """The GPU arch of a worker's own device: "sm100", "gfx942"."""
    import torch

    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm{major}{minor}"


def _compute_units(device: int) -> int:
    from vllm.platforms import current_platform

    return current_platform.num_compute_units(device)


def _nvlink_multicast() -> bool:
    """Whether this rank's TP communicator has an NVLink multicast buffer."""
    from vllm.distributed.parallel_state import (
        get_tp_group,
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized():
        return False
    comm = get_tp_group().device_communicator
    return comm is not None and comm.has_nvlink_multicast()


def _vendored_version(module: str) -> str | None:
    """`__version__` of a package vendored in vLLM, read without importing it."""
    spec = importlib.util.find_spec("vllm.third_party")
    if spec is None or not spec.submodule_search_locations:
        return None
    for root in spec.submodule_search_locations:
        with contextlib.suppress(OSError):
            text = Path(root, module, "__init__.py").read_text()
            if m := re.search(r"__version__\s*=\s*['\"]([^'\"]+)", text):
                return m.group(1)
    return None


def _libraries() -> dict[str, str]:
    out = {}
    for lib in PROBED_LIBRARIES:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            out[lib] = importlib.metadata.version(lib)
    if "deep_gemm" not in out and (vendored := _vendored_version("deep_gemm")):
        out["deep_gemm"] = vendored
    return out


def family_of(model_config: "ModelConfig") -> str | None:
    """The `vllm.models.<family>` package of the model's architecture, or of its
    text model's when a general wrapper (Pixtral) builds it, if any."""
    from vllm.model_executor.models.registry import ModelRegistry

    text = getattr(model_config.hf_text_config, "architectures", None) or ()
    for arch in [*(model_config.architectures or ()), *text]:
        entry = ModelRegistry.models.get(arch)
        module = getattr(entry, "module_name", "")
        if not module.startswith("vllm.models."):
            continue
        # The package holding the platform folders, possibly nested
        # (vllm.models.mistral.mistral_large4).
        parts = module.split(".")
        cut = next((i for i, p in enumerate(parts) if p in FOLDERS.values()), None)
        return ".".join(parts[:cut])
    return None


def _folder(family: str, folder: str) -> Any:
    """A family's platform folder module, if it declares `SPECIALIZED`, `OPTIONS`
    or `SUPPORTS`; other families' packages are never imported."""
    spec = importlib.util.find_spec(family)
    roots = spec.submodule_search_locations if spec is not None else None
    for root in roots or ():
        init = Path(root, folder, "__init__.py")
        if init.is_file() and re.search(
            r"^(?:def\s+)?(SPECIALIZED|OPTIONS|SUPPORTS)\b|^from .*\bSUPPORTS\b",
            init.read_text(),
            re.M,
        ):
            return importlib.import_module(f"{family}.{folder}")
    return None


def candidates(family: str, folder: str | None) -> list[str]:
    """Module paths of the directories in the folder's `SPECIALIZED` list."""
    found = _folder(family, folder) if folder else None
    names = getattr(found, "SPECIALIZED", [])
    return [f"{family}.{folder}.{rel}" for rel in names]


def general_candidate(family: str, folder: str | None) -> str | None:
    """The platform folder's module when it declares `SUPPORTS`: the general
    model as routing's last candidate. None: the general model accepts."""
    found = _folder(family, folder) if folder else None
    return f"{family}.{folder}" if hasattr(found, "SUPPORTS") else None


def _is_general(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in FOLDERS.values()


def _features(cfg: "VllmConfig") -> frozenset[str]:
    """Features in use: engine features and the capabilities a directory must
    list too."""
    import vllm.envs as envs

    mc, pc = cfg.model_config, cfg.parallel_config
    off, spec = cfg.offload_config, cfg.speculative_config
    used = {
        "lora": cfg.lora_config is not None,
        "eplb": pc.enable_eplb,
        "sleep_mode": mc.enable_sleep_mode,
        "weight_reload": cfg.weight_transfer_config is not None,
        "batch_invariance": envs.VLLM_BATCH_INVARIANT,
        "multimodal": mc.is_multimodal_model
        and not (mc.multimodal_config and mc.multimodal_config.language_model_only),
        "prompt_embeds": mc.enable_prompt_embeds,
        # KV offloading is configured through a connector; it counts once.
        "kv_transfer": cfg.kv_transfer_config is not None
        and cfg.cache_config.kv_offloading_size is None,
        "elastic_ep": pc.enable_elastic_ep,
        "kv_offload": cfg.cache_config.kv_offloading_size is not None,
        "weight_offload": off.offload_backend != "auto"
        or off.prefetch.offload_group_size > 0
        or off.uva.cpu_offload_gb > 0,
        "routed_expert_capture": cfg.aux_output_config.enable_return_routed_experts,
        "dynamic_speculation": spec is not None
        and spec.uses_dynamic_speculative_decoding(),
        "pp": pc.pipeline_parallel_size > 1,
    }
    capabilities = {"lora", "eplb", "multimodal", "prompt_embeds", "pp"}
    assert set(used) == {*ENGINE_FEATURES, *capabilities}
    return frozenset(k for k, v in used.items() if v)


def _checkpoint(cfg: "VllmConfig") -> str:
    """Core's canonical quantization name, after aliases are resolved."""
    if cfg.quant_config is not None:
        return cfg.quant_config.get_name()
    return cfg.model_config.quantization or "none"


def _expert_quantization(cfg: "VllmConfig") -> str | None:
    """The routed experts' format when the checkpoint names one apart."""
    quant = getattr(cfg.model_config.hf_config, "quantization_config", None)
    if quant is not None and not isinstance(quant, dict):
        quant = quant.to_dict()
    algo = (quant or {}).get("moe_quant_algo")
    return str(algo).lower() if algo else None


def _kv_cache_dtype(cfg: "VllmConfig") -> str:
    """The KV cache dtype with "auto" resolved to the checkpoint's or the
    model's dtype."""
    from vllm.utils.torch_utils import resolve_kv_cache_dtype_string

    kv = resolve_kv_cache_dtype_string(
        str(cfg.cache_config.cache_dtype), cfg.model_config
    )
    return str(cfg.model_config.dtype).removeprefix("torch.") if kv == "auto" else kv


def _indexer_kv_dtype(cfg: "VllmConfig") -> str | None:
    """attention_config.indexer_kv_dtype with "auto" resolved to the model's
    declared default; None for a model without an indexer."""
    from vllm.model_executor.models.registry import ModelRegistry

    arch = (cfg.model_config.architectures or ["?"])[0]
    declared = ModelRegistry._try_inspect_model_cls(arch)
    default = None if declared is None else declared.indexer_kv_dtype
    if default is None:
        return None
    return str(cfg.attention_config.resolve_indexer_kv_dtype(default))


def _kv_connector(cfg: "VllmConfig") -> str | None:
    kv = cfg.kv_transfer_config
    return None if kv is None else kv.kv_connector


def route_config(cfg: "VllmConfig", device: int) -> DeploymentConfig:
    """The deployment as a directory sees it, with `device` (the rank's own GPU)
    probed for the hardware facts."""
    from vllm.config import CompilationMode

    mc, pc, cc = cfg.model_config, cfg.parallel_config, cfg.cache_config
    spec = cfg.speculative_config
    backend = cfg.attention_config.backend
    graph_mode = cfg.compilation_config.cudagraph_mode
    kv = cfg.kv_transfer_config
    role = "colocated"
    if kv is not None and getattr(kv, "kv_role", None) in ("kv_producer",):
        role = "prefill"
    elif kv is not None and getattr(kv, "kv_role", None) in ("kv_consumer",):
        role = "decode"
    return DeploymentConfig(
        arch=_arch(device),
        libraries=_libraries(),
        compute_units=_compute_units(device),
        nvlink_multicast=_nvlink_multicast(),
        dtype=str(mc.dtype).removeprefix("torch."),
        max_model_len=mc.max_model_len,
        checkpoint=_checkpoint(cfg),
        expert_quantization=_expert_quantization(cfg),
        hf_config=mc.hf_text_config,
        kv_cache_dtype=_kv_cache_dtype(cfg),
        indexer_kv_dtype=_indexer_kv_dtype(cfg),
        kv_connector=_kv_connector(cfg),
        attention_backend=None if backend is None else backend.name,
        moe_backend=cfg.kernel_config.moe_backend,
        tp=pc.tensor_parallel_size,
        pp=pc.pipeline_parallel_size,
        dp=pc.data_parallel_size,
        ep=(pc.tensor_parallel_size * pc.data_parallel_size)
        if pc.enable_expert_parallel
        else 1,
        dcp=pc.decode_context_parallel_size,
        pcp=pc.prefill_context_parallel_size,
        micro_batching=bool(pc.use_ubatching),
        speculation=None if spec is None else spec.method,
        num_speculative_tokens=0 if spec is None else spec.num_speculative_tokens,
        graph_mode=None if graph_mode is None else graph_mode.name,
        compile=cfg.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE,
        role=role,
        features=_features(cfg),
        block_size=cc.block_size,
        settings=cfg,
    )


def dropped(directory: str, features: frozenset[str], mode: str) -> str | None:
    """Why the engine drops a candidate before any rank checks it, if it does:
    features in use it doesn't list (default-deny), or off by default under auto."""
    if extra := features - _info(directory).features:
        return f"features {sorted(extra)} not handled"
    if mode == "auto" and not _info(directory).default_on:
        return "off by default"
    return None


def reasons(name: str, cfg: DeploymentConfig) -> list[str]:
    """A candidate's reasons to decline `cfg`: a directory's `supports()`, or
    the general model's `SUPPORTS`."""
    if _is_general(name):
        supports = importlib.import_module(name).SUPPORTS
    else:
        supports = _info(name).supports
    assert supports is not None, f"{name} declares no supports"
    return list(supports(cfg))


def _info(directory: str) -> ModelInfo:
    return importlib.import_module(directory).MODEL_INFO


def _short(module: str, family: str) -> str:
    if _is_general(module):
        return "general"
    return module.removeprefix(family + ".").replace(".", "/")


def _matches_pin(module: str, pin: str) -> bool:
    """A pin is a directory's name or any trailing part of its path, written
    with "." or "/" (the printed form)."""
    pin = pin.strip("/").replace("/", ".")
    return module.rsplit(".", 1)[-1] == pin or module.endswith("." + pin)


def _speculator_name(choice: str, spec: Any) -> str:
    ref = None if spec is None else _info(choice).speculators.get(spec.method)
    return "" if ref is None else f" (speculator {spec.method}: {ref.split(':')[-1]})"


def route(cfg: "VllmConfig") -> Decision:
    """Filter the candidates on what the engine knows without a device; the
    ranks choose among the rest (`agree`). Never changes a setting."""
    mc = cfg.model_config
    family = family_of(mc)
    d = Decision(family=family)
    mode = mc.specialized_model
    named = mode not in MODES
    if family is None:
        if named:
            raise ValueError(f"--specialized-model {mode}: model has no family")
        return d
    folder = platform_folder()
    names = candidates(family, folder)
    # Checked last by the ranks; a named directory has no fallback.
    general = None if named else general_candidate(family, folder)
    arch = (mc.architectures or ["?"])[0]
    if mode == "off" or not names:
        if named:
            raise ValueError(f"--specialized-model {mode}: {arch} has none here")
        d.candidates = [general] if general else []
        d.lines.append(f"{arch}: general" + (" (off)" if mode == "off" else ""))
        return d
    if named:
        pinned = [n for n in names if _matches_pin(n, mode)]
        if not pinned:
            raise ValueError(
                f"--specialized-model {mode}: not one of "
                f"{[_short(n, family) for n in names]}"
            )
        names = pinned
    features = _features(cfg)
    reasons_by: dict[str, str] = {}
    for name in names:
        if why := dropped(name, features, mode):
            reasons_by[name] = why
        else:
            d.candidates.append(name)
    if named and not d.candidates:
        raise ValueError(
            f"--specialized-model {mode}: {_short(names[0], family)}: "
            f"{reasons_by[names[0]]}"
        )
    if d.candidates:
        shown = ", ".join(_short(n, family) for n in d.candidates)
        d.lines.append(f"{arch} candidates: {shown}")
    else:
        d.lines.append(f"{arch}: general")
    if general:
        d.candidates.append(general)
    for n, r in reasons_by.items():
        d.lines.append(f"  {_short(n, family)}: {r}")
    return d


def _flag(name: str, key: str | None = None) -> str:
    flag = "--" + name.replace("_", "-")
    return flag if key is None else f"{flag}.{key}"


# Flags that set a sub-key of another flag: one setting, whichever is spelled.
_ALIASES = {"attention_backend": ("attention_config", "backend")}


def fill_preset(args: Any, preset: Mapping[str, Any]) -> list[str]:
    """Set each `preset` key the user left at its EngineArgs default; dict-valued
    keys merge per sub-key. Returns the flags filled."""
    from vllm.config import ModelConfig

    defaults = {
        f.name: f.default
        if f.default_factory is dataclasses.MISSING
        else f.default_factory()
        for f in dataclasses.fields(args)
    }
    preset = {k: dict(v) if isinstance(v, dict) else v for k, v in preset.items()}
    for alias, (name, key) in _ALIASES.items():
        if alias in preset:
            preset.setdefault(name, {})[key] = preset.pop(alias)
    # Sub-keys the user set through an alias flag.
    typed = {
        (name, key)
        for alias, (name, key) in _ALIASES.items()
        if getattr(args, alias) != defaults[alias]
    }
    # InitVars too: create_model_config already consumed the multimodal ones.
    model_fields = set(ModelConfig.__dataclass_fields__)
    filled = []
    for name, value in preset.items():
        if name in model_fields or name not in defaults:
            why = "a model config field" if name in model_fields else "not a flag"
            raise ValueError(f"preset key {name!r} is {why}")
        have, default = getattr(args, name), defaults[name]
        if not isinstance(value, dict) or have is None:
            if have == default:
                setattr(args, name, value)
                filled.append(f"{_flag(name)} {value}")
            continue
        if isinstance(have, dict):
            unset = {
                k: v
                for k, v in value.items()
                if k not in have and (name, k) not in typed
            }
            setattr(args, name, {**have, **unset})
        else:  # a config dataclass
            unset = {
                k: v
                for k, v in value.items()
                if getattr(have, k) == getattr(default, k) and (name, k) not in typed
            }
            if unset:
                # Validate only the preset's keys: replace() would re-check
                # every field, including ones already resolved.
                given = type(have)(**unset)
                have = copy.deepcopy(have)
                for k in unset:
                    setattr(have, k, getattr(given, k))
                setattr(args, name, have)
        filled += [f"{_flag(name, k)} {v}" for k, v in unset.items()]
    return filled


def apply_preset(args: Any, model_config: "ModelConfig") -> None:
    """Fill the named directory's preset into `args` (EngineArgs) before any
    other config is built. Only a named directory has a preset."""
    family = family_of(model_config)
    if family is None:
        return
    names = candidates(family, platform_folder())
    mode = model_config.specialized_model
    pinned = [n for n in names if _matches_pin(n, mode)]
    if mode in MODES or not pinned:
        return  # routing fails on a name that matches nothing
    filled = fill_preset(args, _info(pinned[0]).preset)
    if filled:
        logger.info(
            "Specialized routing: %s preset filled %s",
            _short(pinned[0], family),
            ", ".join(filled),
        )


def route_and_record(cfg: "VllmConfig") -> None:
    """VllmConfig hook, last in `__post_init__`: filter, record, print. Once per
    engine: derived configs (the draft's, copies) keep the stored list."""
    mc = cfg.model_config
    if mc is None or mc.is_submodel_config or mc.specialized_candidates is not None:
        return
    d = route(cfg)
    mc.specialized_candidates = d.candidates
    for line in d.lines:
        logger.info("Specialized routing: %s", line)
    if mc.model_options:
        check_options(family_of(mc), d.candidates, mc.model_options)


def _load(ref: str, package: str) -> Any:
    module, _, name = ref.partition(":")
    return getattr(importlib.import_module(f"{package}.{module}"), name)


def _keys(cls: type | None) -> set[str]:
    return set() if cls is None else {f.name for f in dataclasses.fields(cls)}  # ty: ignore[invalid-argument-type]


def check_options(
    family: str | None, choices: list[str], given: dict[str, Any]
) -> None:
    """Fail on --model-options keys no options class of the family declares (any
    platform); log keys only implementations that can't run here declare
    (`choices`: the candidates left for the ranks)."""
    running: set[str] = set()
    others: set[str] = set()
    here = platform_folder()
    for folder in FOLDERS.values():
        if family is None:
            break
        general = getattr(_folder(family, folder), "OPTIONS", None)
        (running if folder == here else others).update(_keys(general))
        for name in candidates(family, folder):
            keys = _keys(_info(name).options)
            (running if name in choices else others).update(keys)
    if unknown := set(given) - running - others:
        raise ValueError(
            f"--model-options {sorted(unknown)} unknown to "
            f"{family or 'this model'}; accepted: {sorted(running | others)}"
        )
    if ignored := set(given) - running:
        logger.warning(
            "--model-options %s are only read by implementations that are not "
            "running; ignored.",
            sorted(ignored),
        )


def _cpu_all_reduce_min(values: list[int]) -> list[int]:
    """Elementwise MIN over every rank's CPU group, for agreeing on a host
    decision."""
    import torch

    from vllm.distributed.parallel_state import get_world_group

    if not torch.distributed.is_initialized():
        return values
    t = torch.tensor(values, dtype=torch.int64)
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MIN, group=get_world_group().cpu_group
    )
    return t.tolist()


def _forced_decline(directory: str, rank: int) -> str | None:
    """The test env var's decline of `directory` on this rank, if any."""
    import vllm.envs as envs

    forced = envs.VLLM_SPECIALIZED_TEST_DECLINE_RANK
    if forced is None:
        return None
    on, _, pin = forced.partition(":")
    # Unpinned, it declines every directory but not the general model.
    if int(on) != rank or not (
        _matches_pin(directory, pin) if pin else not _is_general(directory)
    ):
        return None
    return f"VLLM_SPECIALIZED_TEST_DECLINE_RANK={forced}"


def _rank_reasons(
    cfg: "VllmConfig", names: list[str], rank: int
) -> dict[str, list[str]]:
    """This rank's reasons to decline each candidate, on its own device; never
    raises, so every rank reaches the all-reduce."""
    import torch

    deployment, failed = None, ""
    try:
        deployment = route_config(cfg, torch.accelerator.current_device_index())
    except Exception as e:
        logger.exception("Specialized routing: probing the deployment raised")
        failed = f"probing the deployment raised {type(e).__name__}: {e}"
    out: dict[str, list[str]] = {}
    for name in names:
        try:
            why = [failed] if deployment is None else reasons(name, deployment)
            if forced := _forced_decline(name, rank):
                why.append(forced)
        except Exception as e:
            logger.warning(
                "Specialized routing: %s supports() raised", name, exc_info=True
            )
            why = [f"its supports() raised {type(e).__name__}: {e}"]
        out[name] = why
    return out


def agree(vllm_config: "VllmConfig") -> str:
    """The directory every rank runs, or "" for the general model: the first
    candidate every rank accepts. Collective until agreed on this model config,
    so every rank calls it before branching."""
    import torch

    target = vllm_config.model_config
    if target.specialized_choice is not None:
        return target.specialized_choice
    names = target.specialized_candidates or []
    if not names:  # the engine already printed the general model
        target.specialized_choice = ""
        return ""
    rank, world = 0, 1
    if torch.distributed.is_initialized():  # else one process, e.g. offline tools
        rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    mine = _rank_reasons(vllm_config, names, rank)
    family = family_of(target) or ""
    for name, why in mine.items():
        if why:
            logger.warning(
                "Specialized routing: this rank declines %s: %s",
                _short(name, family),
                "; ".join(why),
            )
    # Per candidate: the lowest declining rank, or `world` when all accept.
    lowest = _cpu_all_reduce_min([rank if mine[n] else world for n in names])
    accepted = next((n for n, r in zip(names, lowest) if r == world), None)
    # The candidates before the choice: this rank's reasons, or the decliner.
    skipped = names[: names.index(accepted)] if accepted else names
    declined = {
        n: "; ".join(mine[n]) or f"declined on rank {r}; see its log"
        for n, r in zip(names, lowest)
        if n in skipped
    }
    mode = target.specialized_model
    arch = (target.architectures or ["?"])[0]
    # Nothing left: a named directory or the general model declined.
    if accepted is None and (mode not in MODES or _is_general(names[-1])):
        detail = "; ".join(f"{_short(n, family)}: {r}" for n, r in declined.items())
        what = f"--specialized-model {mode}"
        if mode in MODES:
            what = f"{arch}: nothing runs this deployment"
        raise ValueError(f"{what}: {detail}")
    choice = "" if accepted is None or _is_general(accepted) else accepted
    if rank == 0:
        chosen = "general"
        if choice:
            chosen = _short(choice, family)
            chosen += _speculator_name(choice, vllm_config.speculative_config)
        # A warning when a candidate declined: this deployment runs slower.
        log = logger.warning if declined else logger.info
        log("Specialized routing: %s: %s", arch, chosen)
        for n, r in declined.items():
            log("Specialized routing:   %s: %s", _short(n, family), r)
    target.specialized_choice = choice
    return choice


def recheck(vllm_config: "VllmConfig", what: str) -> None:
    """After this rank changed `what` past agreement, fail startup if the
    agreed candidate now declines; its class is already built."""
    import torch

    mc = vllm_config.model_config
    general = [n for n in mc.specialized_candidates or () if _is_general(n)]
    choice = mc.specialized_choice or next(iter(general), None)
    if not choice:
        return
    cfg = route_config(vllm_config, torch.accelerator.current_device_index())
    if why := reasons(choice, cfg):
        name = "the general model" if _is_general(choice) else choice
        raise ValueError(
            f"{name} declines after a worker changed {what}: {'; '.join(why)}"
        )


def speculator_class(vllm_config: "VllmConfig", general_cls: type) -> type:
    """The agreed directory's speculator for the speculation method, a subclass
    of `general_cls`; otherwise `general_cls`."""
    choice = agree(vllm_config)
    spec = vllm_config.speculative_config
    ref = None
    if choice and spec is not None:
        ref = _info(choice).speculators.get(spec.method)
    if ref is None:
        return general_cls
    cls = _load(ref, choice)
    if not (isinstance(cls, type) and issubclass(cls, general_cls)):
        raise TypeError(
            f"{choice} speculator {ref} must subclass {general_cls.__qualname__}"
        )
    logger.info_once(
        "Specialized speculator: building %s.%s", choice, cls.__name__, scope="process"
    )
    return cls


def model_class(
    vllm_config: "VllmConfig",
    model_config: "ModelConfig",
    general_cls: type,
    arch: str,
) -> type:
    """The class to build for one architecture resolution: the agreed
    directory's `replaces` entry, its speculator's `draft_model_class` (or its
    entry for the draft architecture) for the draft, otherwise the general class."""
    choice = agree(vllm_config)
    if not choice:
        return general_cls
    spec = vllm_config.speculative_config
    if (
        spec is not None
        and model_config is spec.draft_model_config
        and model_config is not vllm_config.model_config
    ):
        from vllm.utils.import_utils import resolve_obj_by_qualname

        qualname = spec.speculator_config.speculator_class
        assert qualname is not None
        speculator = speculator_class(vllm_config, resolve_obj_by_qualname(qualname))
        cls = getattr(speculator, "draft_model_class", None)
        if isinstance(cls, Mapping):  # per draft architecture, "module:Class"
            if arch not in cls:
                raise ValueError(
                    f"{choice}: {speculator.__qualname__} has no draft class for "
                    f"{arch}; it builds {sorted(cls)}"
                )
            cls = _load(cls[arch], choice)
        if cls is None:
            return general_cls
        if not issubclass(cls, general_cls):
            raise TypeError(
                f"{speculator.__qualname__}.draft_model_class must subclass "
                f"{general_cls.__qualname__}"
            )
    else:
        ref = _info(choice).replaces.get(arch)
        if ref is None:  # unlisted architectures stay general
            return general_cls
        cls = _load(ref, choice)
    logger.info_once(
        "Specialized model: building %s.%s", choice, cls.__name__, scope="process"
    )
    return cls
