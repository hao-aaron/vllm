# vllm/models

Model families (one package each), the `Model` interface every model gets
(`model.py`), declarations core reads without importing model code
(`model_info.py`) and routing (`_routing.py`, core-internal). Background:
[specialized models guide](../../docs/contributing/model/specialized.md);
architecture: [design doc](../../docs/design/specialized_models.md). To add or
move a fast path, run the [`add-specialized-model`](../../.agents/skills/add-specialized-model/SKILL.md)
skill.

## General model or specialized directory

Every family has a **general model** per platform: it runs every deployment
the family supports, is the fallback, and is the reference fast paths are
compared against. A **specialized directory** is a fast path for some
deployments, picked at startup by routing; the general model runs otherwise.

| The change | Goes in |
| --- | --- |
| Running on new hardware at all (DSv4.1's A100/H100 kernels) | General |
| Small, readable, correct everywhere; best kernel per shape or GPU (per-shape GEMM tables, built into the model's own layers) | General |
| Changes every layer's data flow while it is the only variant (residual stream token-sharded over TP) | General |
| Replaces the forward for the steps it covers with its own kernels (GLM-5.3 decode runtime) | Directory |
| Megakernels, persistent kernels, peer memory, agent-written or hard-to-review code, even when it accepts every deployment | Directory |
| Needs `default_on=False`, pinning or an A/B against the general model | Directory |
| Fast draft kernels used with the general target | Draft-only directory: empty `replaces`, only `speculators` |
| Two fast paths for the same deployment (1-16 rows, 17-256 rows) | One directory, two sub-packages; options switch each part off |

When unsure: small and correct everywhere is general; a new fast path with its
own kernels is a directory.

Only **startup facts** select a directory: hardware, checkpoint, number
formats, parallel layout, backends, graph mode, engine features, speculation
method, disaggregated role. Per-step facts (batch size, prefill vs decode,
sequence length) are branches inside the directory, decided only from host
state every rank shares, never from GPU values: a rank that takes another
branch hangs the collectives.

## Layout

```text
vllm/models/<family>/
├── __init__.py                # registry glue; import-light, loads classes lazily
├── common/                    # code the platform models share
└── nvidia/                    # CUDA ("cuda"); amd/ is ROCm ("rocm")
    ├── __init__.py            # import-light constants: SPECIALIZED, OPTIONS, SUPPORTS
    ├── model.py  ops/ …       # the GENERAL model for this platform
    └── specialized/<name>/    # named by what it does: low_latency, mono
        ├── __init__.py        # import-light: supports(), MODEL_INFO
        ├── model.py           # class LowLatencyX(GeneralX)
        ├── speculator.py      # optional
        └── kernels/ …         # free-form
tests/models/<family>/<platform>/specialized/<name>/   # mirrors the source
```

- A directory never spans platforms and provides classes only for the
  architectures in its `replaces`, usually just the text model; the
  multimodal wrapper stays general.
- Code that the general model and a directory both use is general code: it
  lives in the platform folder (`<family>/<platform>/ops/`), not in the
  directory. Code shared by directories of different families goes in
  `vllm/models/common/<platform>/`.
- Models still in `vllm/model_executor/models/` have no family package and
  so no directories; a fast path for one starts by moving it into a family.

## Declarations

```python
# <family>/nvidia/__init__.py: plain constants, no ModelInfo
SPECIALIZED = ["specialized.low_latency"]  # most specific first; first that fits wins
OPTIONS = FamilyOptions                    # optional, an import-light dataclass
SUPPORTS = general_supports                # optional: deployments the general model refuses

# <family>/nvidia/specialized/low_latency/__init__.py
from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

def supports(cfg: DeploymentConfig) -> list[str]:  # reasons to decline; [] accepts
    out = mismatches(cfg, arch={"sm100", "sm103"}, tp={4}, pp={1}, dp={1},
                     kv_cache_dtype={"fp8"}, speculation={None, "mtp"})
    if cfg.settings.parallel_config.use_sequence_parallel_moe:
        out.append("sequence-parallel MoE")      # names what to change
    return out

MODEL_INFO = ModelInfo(
    replaces={"XForCausalLM": "model:LowLatencyX"},   # arch -> class; others stay general
    speculators={"mtp": "speculator:LowLatencyMTP"},  # optional
    supports=supports,
    features={"multimodal"},   # every feature it handles; anything else in use declines it
    default_on=False,          # auto skips it until CI passes for all it accepts
    preset={"kv_cache_dtype": "fp8"},  # flags filled only when named
)
```

- Model facts (capabilities, tasks, kind) live in the architecture's
  **registry entry** `ModelInfo`; core ignores them on a directory.
- Declaration files import only `vllm.models.model_info`, the standard
  library and the directory's own import-light modules. Heavier helpers are
  imported inside `supports()`.
- `supports()` runs once on every rank. It is cheap and deterministic, reads
  only `cfg` (and core env vars via `vllm.envs`), never probes the device, and
  returns **every** reason, not the first. Use `mismatches()` keywords before
  plain code on `cfg.settings`; it names the flag to change. Don't decline on
  tuning knobs (`max_num_seqs`, capture sizes).
- `speculators[method]` subclasses the speculator that method would build;
  its `draft_model_class` subclasses the general draft class (or maps draft
  architecture to `"module:Class"`).
- `preset` keys are `EngineArgs` fields with user-typed values; model-config
  keys (`dtype`, `max_model_len`, `quantization`) are refused. Only set what
  the directory needs, never settings the old in-place switch didn't set.

## Features vs supports

- A **general model** lists capabilities (`lora`, `pp`, `multimodal`,
  `eplb`, ...) in its registry `ModelInfo`; one in use and not listed fails
  startup. It handles every engine feature without listing them.
- A **directory** lists every feature it handles, capabilities *and* engine
  features (`sleep_mode`, `weight_reload`, `kv_transfer`, `kv_offload`, ...;
  the vocabularies are in `model_info.py`). Any feature in use that it doesn't
  list declines it before `supports()` runs, so `supports()` never re-checks
  features. Default-deny surprises reviewers: when moving an in-place fast
  path, list in the PR which deployments now fall back. List a feature only
  with a test that runs it.
- The general model is routing's **last candidate**. Its platform folder's
  optional `SUPPORTS` (same contract as `supports`) refuses what its own code
  can't run on that platform; if it declines too, startup fails listing every
  candidate's reasons.

## Arch branches

Where code picks a class, kernel or path by GPU arch (in `supports`,
`SUPPORTS`, or a general model's selector):

- Name the arches exactly: `arch={"sm90", "sm100", "sm103"}`, not
  `capability >= 90` or "anything but sm80".
- Every feature the model declares is handled or refused on **each** branch,
  and the refusal names the arch and the feature
  (`"lora is not supported on sm80"` in `SUPPORTS`). DSv4.1's SM80 attention
  silently ignored LoRA and broke pipeline parallelism.

## Hooks: where setup work goes

Startup order: load → `process_weights_after_loading()` → `warmup()` (target,
then speculator) → memory profiling → real KV cache, `initialize_kv_cache()` →
`warmup_kernels(run)` → graph capture.

| Work | Hook |
| --- | --- |
| Copies and re-layouts built only from weights | `process_weights_after_loading()`, super() first. Reruns on reload, so write into the same buffers. Runs under the loader's default dtype: give every new tensor an explicit dtype |
| Views of KV cache tensors | `initialize_kv_cache()`, views only; it also runs for the profiling cache |
| Autotune needing the real KV cache or full engine steps | `warmup_kernels(run)` |
| Per-batch buffers, JIT, executors, runtimes, peer memory | `warmup()`, super() first. Not `__init__` (weight transfer builds on meta), not `process_weights_after_loading` (reruns, moving addresses captured graphs read), not `initialize_kv_cache` (allocations there are uncounted) |
| Extra process groups | Top-level `__init__`: `torch.distributed.new_group(ranks, use_local_synchronization=True)`, the same on every rank; then don't list `elastic_ep` |
| Step metadata (attention metadata, slot mappings, capturing or not) | Read from the forward context inside `forward`; never stored by a hook for a later forward: the runner prepares many graph sizes before capturing any |

- Inherit `Model` only to override a hook; a general model with directories
  always does. Overrides name core's parameters; never forward `*args` or
  `**kwargs` (`check-model-hooks` pre-commit; a stale signature then fails
  only on GPU).
- Core reads `get_language_model()`, `get_embedding_layer()`, `get_lm_head()`;
  don't make speculators read attributes like `.model.embed_tokens`.
- A wrapper calls its language model's `forward` and `compute_logits`, never
  `language_model.model(...)`: otherwise a specialized text model never runs.

## Swap points

A directory overrides only what its general model exposes. When the general
model builds the piece in `__init__` (backbone, decoder layer, layer loop),
the first fast path that needs it adds a swap point: a `*_cls` class attribute
(`model_cls`, `decoder_layer_cls`) or a method (`run_layers()`). One line,
default unchanged, normal review; search the family for `_cls =` before
adding one. The general model never branches on a directory or its options.
A directory that diverges more builds its own `Model`, marking copied code
`# copied-from <path>`.

## Options, never env vars

A model's own settings (debug switches included) are a frozen dataclass with
defaults: `OPTIONS` in the platform folder or `MODEL_INFO.options`, read with
`options(vllm_config, OwnOptions)` naming the calling code's own class, set by
users with `--model-options '{...}'`. Options may switch parts of a chosen
directory off, never a fast path on. No model-named env var, config field or
`additional_config` key.

## Kernels

- JIT kernels (CuTe DSL, Triton, TileLang, runtime-compiled CUDA) live in the
  directory and compile in `warmup()`, never at import or inside a capture.
  Cache keys cover everything the compiled code depends on (input dtypes, the
  source files it was built from, after moves too).
- Ahead-of-time kernels follow [`csrc/AGENTS.md`](../../csrc/AGENTS.md), are
  arch-guarded to the arches `supports()` accepts, and get normal review;
  instantiation-heavy ones go JIT or into a separate package.

## Never

- Effects at import: patches, env writes, global flag changes, registrations.
  `specialized-lint` allows definitions, dataclasses, `ModelInfo`, loggers,
  constants and kernel-DSL decorators; `# specialized-lint: import-time ok`
  only on a reviewed line.
- Imports between directories, or into a directory from outside it and its
  tests; `import_module` with a non-literal string.
- A fast path reached any way but routing: `decode_backend`-style keys,
  model-named env vars or config fields, or an arch check in the general model
  that switches one on.
- State that outlives the model: module globals or process-wide flags a
  directory sets stay per model (a class attribute), or the next model in the
  process inherits them.
- Model names or model branches in core or shared code.

## Tests and CI

- Tests mirror the source. `test_e2e.py` calls `check_against_general` (search
  `tests/specialized/e2e.py`): it pins the directory, compares logprobs with
  `--specialized-model off` in the same job, and fails unless every rank's
  target (and speculator) `_fast_path()` reports what it covered. A fast path
  that silently doesn't run still passes accuracy tests.
- Rows in `tests/specialized/test_routing_table.py` (`TABLE`, `FAMILY_BASE`):
  one accept row per arch and layout `supports` accepts, a decline row per
  check and per unlisted feature, a pinned row.
- A CI step per tested deployment (recipe flag set) naming the directory,
  under 15 minutes on one node per PR (longer runs nightly); add the platform
  folder's `__init__.py` and `specialized/` to the `tests/specialized` step's
  `source_file_dependencies`. `specialized_lint.py --affected FILE...` lists
  the directories a change runs.
- Compare against the general model on the same node in the same job, never
  against a stored result: autotuned choices differ between nodes.
- A shared PR that breaks a directory sets its `default_on=False` and marks its
  cells `xfail` in the same PR; the owners undo both.

```bash
pre-commit run --files <changed>   # specialized-lint, check-model-hooks
.venv/bin/python -m pytest tests/specialized tests/models/test_registry.py -v
```

## Common mistakes

- Building an executor, peer buffers or JIT kernels in
  `process_weights_after_loading()`: graphs capture stale addresses after
  reload, and dtype-less tensors there become bf16 (a GLM MoE kernel then read
  an FP32 bias as BF16).
- Storing step metadata from `prepare_attn` for the next `forward`: it belonged
  to another capture size and decoding degenerated.
- Building a collective runtime lazily on the first eager forward instead of
  in `warmup()`.
- A wrapper calling `language_model.model(...)`: the fast path never ran, yet
  GSM8K and the e2e logprob test passed. Only `_fast_path()` caught it.
- Reading the checkpoint format from `hf_config` instead of the resolved
  `cfg.checkpoint` / `cfg.expert_quantization`.
- A process-wide flag set by a directory and never reset for the next model.
- A JIT cache key missing the source of helpers moved out of the directory.
- Naming a swap point `language_model_cls` on a wrapper whose inner model isn't
  its language model: registry inference then reads it as a capability (DSv4.1
  uses `text_model_cls`).
