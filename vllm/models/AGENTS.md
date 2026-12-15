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

- `test_e2e.py` calls `check_scored_by_general` (`tests/specialized/e2e.py`)
  once per deployment the recipe and tests declare (each speculation method
  included): the directory generates, `--specialized-model off` scores the same
  tokens by teacher forcing, and it fails on a gross error, numerical error
  above the calibrated thresholds, an acceptance-length drop, or a rank whose
  `_fast_path()` reports nothing ran.
- `tools/pre_commit/check_specialized_ci.py` tells you which paths your CI
  step's `source_file_dependencies` miss (imports, family, core surface).
- Compare against the general model on the same node in the same job, never
  against a stored result: autotuned choices differ between nodes.
- A shared PR that breaks a directory sets its `default_on=False` and marks its
  cells `xfail` in the same PR; the owners undo both.

## Common mistakes

- Building an executor, peer buffers or JIT kernels in
  `process_weights_after_loading()`: graphs capture stale addresses after
  reload, and dtype-less tensors there become bf16.
- Storing step metadata from `prepare_attn` for the next `forward`: it belonged
  to another capture size and decoding degenerated.
- Building a collective runtime lazily on the first eager forward.
- A wrapper calling `language_model.model(...)`: the fast path never ran, yet
  GSM8K and the e2e logprob test passed; only `_fast_path()` caught it.
- Reading the checkpoint format from `hf_config` instead of the resolved
  `cfg.checkpoint` / `cfg.expert_quantization`.
- A process-wide flag set by a directory and never reset for the next model;
  a JIT cache key missing the source of helpers moved out of the directory.

## Checklist

Run before opening a PR that adds or changes a general model or a directory.
**auto**: a check fails without it (pre-commit hook or test in
`tests/specialized/test_rules.py` unless named otherwise); **review**: only
reviewers catch it. Sections named are in this file.

### Decide

- [ ] General vs directory by the table; new hardware is general (review: General model or specialized directory)
- [ ] Only startup facts select it; per-step branches read host state all ranks share (review: same)
- [ ] Code the general model also runs lives in the platform folder or `common/<platform>/` (review: Layout)

### Declare

- [ ] Listed in the platform folder's `SPECIALIZED`, most specific first (auto: `test_model_info`)
- [ ] `MODEL_INFO` has `supports` and `replaces` or `speculators`; named classes exist (auto: `test_model_info`)
- [ ] Declarations import only `model_info` and the stdlib (auto: `test_model_info`)
- [ ] Directory fields never on registry entries; registry facts match the class (auto: `test_directory_fields_only_on_directories`, `tests/models/test_registry.py`)
- [ ] `supports` returns every reason naming the flag; no device probes, no tuning-knob declines (review: Declarations)
- [ ] `features` lists only what is handled and tested; PR lists deployments that now fall back (review: Features vs supports)
- [ ] New directory has `default_on=False`; `preset` holds only flags it needs (review: Declarations)

### Implement

- [ ] Each piece of setup in the hook the table names (review: Hooks)
- [ ] Hook overrides name core's parameters (auto: `check-model-hooks`, `tests/models/test_registry.py`)
- [ ] Step metadata read from the forward context; wrappers call the language model's `forward` (review: Hooks)
- [ ] Swap points are one line with unchanged defaults; the general model never names a directory (review: Swap points)
- [ ] Nothing at import, no cross-directory imports, literal `import_module` (auto: `specialized-lint`, `test_no_effect_until_chosen`)
- [ ] Nothing outside the directory imports into it (auto: `test_tests_mirror_source`)
- [ ] Settings are options; no model env vars, config fields or switches outside routing (review: Options, Never)
- [ ] Patches listed by `specialized_lint.py -v` reviewed; no state outlives the model (review: Never)

### Arch-branch checks

- [ ] Arches named exactly; every declared feature handled or refused per branch, naming both (review: Arch branches)
- [ ] Refusals in `supports` / `SUPPORTS`, with routing-table rows (auto once rows exist: `test_routing_table.py`)

### Kernel checks

- [ ] JIT kernels in the directory, compiled in `warmup()`, cache keys complete (review: Kernels)
- [ ] Ahead-of-time kernels arch-guarded to what `supports` accepts (review: Kernels, `csrc/AGENTS.md`)

### Test and CI checks

- [ ] Tests mirror the source; `test_e2e.py` calls `check_scored_by_general` per speculation method (auto: `test_tests_mirror_source`; GPU: the comparison)
- [ ] Classes in `replaces` / `speculators` implement `_fast_path()` (auto: `test_model_info`)
- [ ] Routing-table rows: accept per arch and layout, decline per check and unlisted feature, pinned (review; auto once added)
- [ ] A non-optional CI step runs `test_e2e.py`; steps' deps cover its imports (auto: `check-specialized-ci`); per-PR part under 15 minutes (review)
- [ ] GPU results on one node: named, `auto`, `off` bit-exact with base (review: Tests and CI)
- [ ] Scope: `python tools/pre_commit/specialized_lint.py --fast-track <files>` (tool)

### Docs and recipes

- [ ] Recipes use `--specialized-model` / `--model-options`, no removed switches (review)
- [ ] Options and scope documented in the recipe or the directory's `README.md` / `AGENTS.md` (review)
