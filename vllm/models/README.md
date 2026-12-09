# Models: the `Model` interface and specialized directories (prototype)

| File | Contents |
| --- | --- |
| `model.py` | `Model`, the interface core calls on every model, and `options(vllm_config, cls)` |
| `model_info.py` | `ModelInfo`, `DeploymentConfig`, `mismatches()` and the feature vocabulary; import-light, the only vLLM module a declaration imports |
| `_routing.py` | Core-internal: routing, rank agreement, presets, `--model-options` validation |

A specialized implementation is one directory,
`vllm/models/<family>/<platform>/specialized/<name>/`. It imports core freely
but does nothing at import and never imports another directory (Rule 1).
Examples: `glm5next/nvidia/specialized/low_latency` (`default_on=True`);
`minimax_m3`, `deepseek_v41`, `kimi_k3` and `muse_spark`'s
`nvidia/specialized/low_latency` (run only when named).

| Directory file | Contents |
| --- | --- |
| `__init__.py` | Import-light declaration, `MODEL_INFO = ModelInfo(...)`: `supports` (a function `(cfg) -> list[str]` in the same file: reasons to decline, empty accepts; usually one `mismatches()` call plus plain code on `cfg.settings`) and `replaces` (architecture -> `"module:Class"` built instead of the general class) and/or `speculators` (speculation method -> speculator class); optionally `features` (capabilities and engine features it handles), `default_on`, `options` (a frozen dataclass of settings it reads) and `preset` (EngineArgs field -> value, filled in when named). Imports only `vllm.models.model_info` and the standard library. Empty `replaces` with `speculators` is a draft-only directory: the target stays general |
| `model.py` | A subclass of the general model (which inherits `Model`); free-form otherwise |
| `speculator.py` | Optional: a subclass of the speculator the method would build, naming `draft_model_class` (a subclass of the general draft model) |

A platform folder's `__init__.py` (`<family>/nvidia/`, `<family>/amd/`)
declares plain constants: `SPECIALIZED = [...]`, its directories relative to that
folder, most preferred first (the first that fits wins), and optionally
`OPTIONS`, the general model's options class. `ModelInfo` declares one
implementation: a general model's registry entry, or a directory's
`__init__.py`, where core reads only the directory fields, `features` and
`options`. Code reads options with
`options(vllm_config, cls)` for the class it defines: general code passes the
general model's, directory code its own. A `--model-options` key that no general
model or directory of the family declares (on any platform) fails at startup; a
key only implementations that aren't running declare is logged as ignored.

## Model facts

Every architecture declares a `ModelInfo` instead of vLLM inspecting the class:
`features` (capabilities: `lora`, `multimodal`, `prompt_embeds`, `pp`,
`hc_sp`, `replayssm`, `kv_cache_grouping`, `mm_encoder_tp_data`,
`mm_device_normalize`; general models handle every engine feature and don't
list them), `tasks` (`generate`, `pooling`, `transcription`,
`transcription_only`), `score_type`, `seq_pooling`, `tok_pooling`,
`attn_type`, `kind` (`default`, `hybrid`, `attention_free`),
`has_inner_state`, `has_noops`, `inputs` (`raw_tokens`, `mm_raw_only`), draft
facts (`speculator_config_class`, `may_use_target_embed`) and
`video_pruning_methods`. Defaults describe a plain text decoder without LoRA or
PP, so a typical entry is `ModelInfo(features={"lora", "pp"})`.

- Built-in models, family or not, declare it in their entry of the registry
  table (`vllm/model_executor/models/registry.py`: `arch: (module, class,
  ModelInfo(...))`). Where a family loads another class on a platform (e.g.
  Kimi K3's `amd/` lacks ReplaySSM), the entry gives one declaration per
  platform (`{"cuda": ModelInfo(...), "rocm": ModelInfo(...)}`; "cuda" also
  covers platforms it doesn't name). The core state for the model's kind is
  derived from the declared `kind` and `attn_type`.
- Out-of-tree models pass `register_model(arch, cls, model_info=...)`. Without
  it, a class's facts are inferred from the class; a lazy `"module:Class"` is
  imported on first lookup (with a warning).
- `test_registry_imports` (tests/models/test_registry.py, CPU) imports every
  class and checks its declaration against its interfaces and attributes.

The registry never imports a model to answer a question about it: no
subprocess, cache or file hashing. Class methods the engine calls at config
time (hybrid state shapes, KV-cache grouping) still import the class.

## Core side

- Routing (`--specialized-model auto|off|<name>`) filters once, last in
  `VllmConfig.__post_init__`, on the resolved config. Candidates are the
  `specialized` list of the current platform's folder (cuda -> `nvidia`, rocm ->
  `amd`); the registry still picks the general class. The engine drops a
  candidate if a feature in use (engine features `sleep_mode`, `weight_reload`,
  `batch_invariance`, `kv_transfer`, `elastic_ep`, `kv_offload`,
  `weight_offload`, `routed_expert_capture`, `dynamic_speculation`, or the
  capabilities `lora`, `eplb`, `multimodal`, `prompt_embeds`, `pp`) is missing
  from its `features`, `default_on=False` ones under `auto`, and all but the
  named one; it runs no `supports` and prints what it dropped and why. A named
  directory dropped here fails startup. The ordered rest is stored in
  `model_config.specialized_candidates` (derived configs keep it). It is the
  only switch: model-specific switches (`decode_backend`, `--monokernel`,
  selection env vars) don't exist.
- Only for a name, `apply_preset` (right after `create_model_config`) fills the
  directory's `preset` into every EngineArgs field the user left at its default
  (dict-valued fields such as `speculative_config` per key; any flag including
  `optimization_level`; model config fields are refused) and logs them.
- `DeploymentConfig` holds resolved values (`kv_cache_dtype` "auto" resolved;
  `mismatches(kv_cache_dtype={"fp8"})` also matches "fp8_e4m3"). It is built
  only on each rank, so every field is filled: hardware facts (`arch`,
  `compute_units`, `nvlink_multicast`) are probed by core on the rank;
  directories never probe the device. `libraries` probes flashinfer-python,
  nvidia-cutlass-dsl, deep_gemm, flydsl and torch. `supports` reads only `cfg`
  (core env vars through `vllm.envs`); a model-specific env var is an `options`
  field instead.
- At the top of the model runner's constructor every rank runs each
  candidate's `supports` on its own `DeploymentConfig` (a raise is a decline),
  one MIN all-reduce over the accept flags follows, and every rank takes the
  first candidate all accept (`agree`, stored in
  `model_config.specialized_choice`). None left: `auto` runs the general model,
  a name fails startup. Each rank logs its declines; rank 0 prints the decision.
  `VLLM_SPECIALIZED_TEST_DECLINE_RANK=<rank>[:<directory>]` forces a decline in
  tests. If a worker later changes the CUDA graph mode, the agreed directory is
  checked again and startup fails if it now declines. The agreed choice sets
  the target class (`replaces`), the speculator (`speculators[method]`) and the
  draft class (its `draft_model_class`), so a declining rank moves all three to
  the general path together.
- `Model` hooks: `initialize_kv_cache` (binds KV views only), `add_request`,
  `remove_request`, `apply_staged_writes`, `capture_inner_cudagraphs`,
  `prepare_inputs(input_batch, req_states, scheduled_encoder_inputs)` (returns
  `inputs_embeds` as a key; None encoder inputs on dummy steps),
  `prepare_dummy_inputs`, `prepare_attn`, `postprocess_state`, `custom_sampler`
  (the returned sampler may define `profile_run(hidden_states)`); lifecycle
  `warmup()` and `warmup_kernels(run)`. Each default is core's state for the
  model's kind, reached only through `super()`. Core samples from
  `compute_logits`. Read-only properties `max_num_reqs`, `max_num_tokens` and
  `device` are valid from `warmup()` on; the facts `supports_prompt_embeds`,
  `num_new_sampled_tokens_per_step` and `positions_depend_on_encoder` default to
  the kind's and may be overridden by attributes or properties. A general model
  with directories inherits `Model`; a directory subclasses its general model
  only. Core calls a hook on the top-level model if it overrides it, else on its
  `get_language_model()` if that does (`test_registry_imports` flags a wrapper
  and its `language_model_cls` overriding the same hook). The CPU runner
  refuses models that override per-step hooks. Accessors (`get_embedding_layer`, `get_lm_head`,
  `get_language_model`, optional `get_topk_indices_buffer`) are what
  speculators read. Draft hooks (`set_prefill_rows`, `sample_sequential`,
  `sample_markov_chain`, `combine_hidden_states`) stay on the draft model.
- `tools/pre_commit/specialized_lint.py [-v] [--affected FILE ...]`: errors for
  imports of another directory, non-literal `import_module`, and calls at
  import outside an allow-list (or a line marked `# specialized-lint:
  import-time ok`); lists patches to review; `--affected` prints the
  directories whose tests a change runs: those importing a changed module
  directly, those of the changed family's general model, and all of them for a
  change to `RUN_ALL` (the API files, the GPU runner and `model_states/`, KV
  cache binding and interfaces, the attention backend base, `parallel_state.py`,
  native and build files). A nightly run of every directory catches the rest;
  a miss adds a line to `RUN_ALL`.

Order: `load_weights`; `process_weights_after_loading()`;
`speculator.load_model(target)` (calls `super()` first, then links target and
draft when they share state); `target.warmup()`; `speculator.warmup()`; memory
profiling; `initialize_kv_cache`; `warmup_kernels(run)` (inside FlashInfer's
autotune context when it runs; again on re-warm such as elastic EP); capture.
`run(num_tokens, num_reqs, num_decode_tokens_per_req=1)` executes one dummy
engine step: a prefill for one request, a uniform decode, or else a mixed
prefill+decode step. State derived from weights is refreshed in
`process_weights_after_loading()` wherever it is first built; then a directory
may list `weight_reload` (with a test).

Directories use core's process groups, collectives and step metadata from the
forward context, read inside `forward`, never cached by a hook. Peer memory
comes from `vllm.distributed.peer_memory`.

## Tests

Each directory's tests live in `tests/models/<family>/<platform>/specialized/<name>/`.
Its e2e tests compare against the general model and call
`tests/specialized/e2e.py:check_fast_path`, which fails unless every rank
reports every fast-path component covered. Convention: each directory logs on
every rank what its fast path covers (target and speculator) at capture time
for each captured graph (a replay runs no Python) and at run time for eager
steps, and defines a private `_fast_path()` on its target model and speculator
that the helper reads.

When a shared PR breaks a directory, its author sets `default_on=False` and
adds `pytestmark = pytest.mark.xfail(reason="<PR>", run=False)` to that
directory's test files; its owners undo both when fixed.
