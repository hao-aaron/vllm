# Specialized Models

vLLM lets one model be made fast for one deployment without affecting any
other deployment and without editing core. Every model family keeps a
**general model**, which runs every deployment the family supports, and may add
**specialized directories**, fast paths for particular deployments. At startup,
routing picks the first directory that fits, or the general model.

How to write one: [Specialized Models](../contributing/model/specialized.md).
How to run one: [Specialized Models](../configuration/specialized_models.md).

## Principles

1. **A fast path only affects deployments that chose it.** Declarations are
   import-light, a directory does nothing at import and never imports another
   directory, and routing is the single decision point, agreed by every rank.
   No model-specific environment variable, config field or option switches a
   fast path on.
2. **Freedom inside the boundary.** Once chosen, a directory may import, copy,
   patch and override anything; it is tested rather than restricted.
3. **The general model is the reference and the fallback.** Under `auto`,
   every deployment can fall back to it, `auto` never changes a setting, and
   fast paths are compared against it.
4. **Explicit over inferred.** Implementation facts are declared
   (`ModelInfo`), engine features are refused unless listed, every decline
   names its reason and the flag to change, and fast paths prove they ran.
5. **Breakage is caught, not prevented.** CI follows imports, so a shared
   change runs the directories that depend on it; a broken directory is
   switched off instead of blocking shared work.

## The `Model` interface

`vllm.models.model.Model` is an `nn.Module` that owns its run-time state and
the hooks the model runner calls around each step (`initialize_kv_cache`,
`prepare_inputs`, `prepare_attn`, `add_request`, ..., plus `warmup()` and
`warmup_kernels(run)`). Each default runs core's built-in state for the model's
kind (default, hybrid, encoder-decoder, encoder-only); an override replaces it
and reaches the default with `super()`. A plain `nn.Module` gets every default,
so most models need no change. Speculators reach a target's embedding and LM
head through accessors (`get_embedding_layer()`, `get_lm_head()`) rather than
attributes.

Startup runs: loading and `process_weights_after_loading()` → `warmup()`
(target, then speculator) → memory profiling → the real KV cache, bound by
`initialize_kv_cache()` → `warmup_kernels(run)` → CUDA graph capture. Work
placed in the right hook is counted by memory profiling and rerun on weight
reload as needed, without a separate declaration.

## Declarations

`ModelInfo` (`vllm.models.model_info`) is plain data read without importing
model code:

| Who | Where | What |
| --- | --- | --- |
| Every registered architecture | Its registry entry | Model facts: capabilities (`features`), tasks, kind, attention type; per platform where they differ |
| A family, per platform | `<family>/<platform>/__init__.py` | Plain constants: `SPECIALIZED` (directories in priority order), optional `OPTIONS` and `SUPPORTS` |
| A directory | Its `__init__.py` | `MODEL_INFO`: `replaces`, `supports`, `features`, `default_on`, `speculators`, `preset`, `options` |
| An out-of-tree model | `register_model(arch, cls, model_info=...)` | Model facts; without them, inferred from the class |

`features` has two groups. **Model capabilities** (`lora`, `pp`,
`multimodal`, `eplb`, ...) are checked as before: a general model with one in
use that it doesn't list fails startup. **Engine features** (`sleep_mode`,
`weight_reload`, `kv_transfer`, `kv_offload`, `elastic_ep`, ...) are handled by
every general model without listing them. A directory lists every feature of
both groups it handles; any other feature in use declines it, so a new engine
feature stays off for existing directories until each opts in with a test.

`supports(cfg)` receives a `DeploymentConfig`: the resolved engine config
normalized to strings and ints, plus the rank's probed hardware (`arch`,
`compute_units`, `nvlink_multicast`, library versions). It returns reasons to
decline; `mismatches()` covers the common fields and names the flag to change.

## Routing

```mermaid
flowchart LR
    A[EngineArgs] -->|named: apply preset| B[VllmConfig]
    B --> C[Filter in the engine:<br/>features, default_on, name]
    C --> D[Each rank: supports on<br/>its own DeploymentConfig]
    D --> E[MIN all-reduce:<br/>first candidate all accept]
    E --> F[Apply: target class,<br/>speculator, draft class]
```

1. **Preset.** `--specialized-model <name>` fills the directory's `preset`
   into every flag the user left at its default, right after the model config
   is built. `auto` and `off` fill nothing.
2. **Filter (engine).** Candidates whose `features` don't cover the features
   in use are dropped, as are `default_on=False` directories under `auto` and
   all but the named one. No `supports` runs here.
3. **Choose (every rank).** Each rank runs every candidate's `supports` on its
   own `DeploymentConfig`; a raise counts as a decline. The general model is
   the last candidate, checked with its platform folder's `SUPPORTS` (absent:
   it accepts). One MIN all-reduce gives the first candidate every rank
   accepts, so every rank builds the same class. A named directory that
   declines fails startup; when no candidate is left, startup fails listing
   every candidate's reasons.
4. **Apply.** The choice sets the target class (`replaces`), the speculator
   (`speculators[method]`) and the draft class (its `draft_model_class`).

Options (`--model-options`) fill the options dataclasses of the family and of
the running directory; keys nothing in the family declares fail at startup.

## Enforcement

| Check | How |
| --- | --- |
| Nothing at import | `specialized_lint.py` rejects calls with effects at import (patches, environment writes, global flags) outside an allow-list |
| No cross-directory imports | The same lint; nothing outside a directory and its tests imports into it |
| Declarations import-light | A CPU test imports each declaration and checks no model, kernel or CUDA code loaded |
| Hook signatures | A CPU test binds core's arguments to every hook override; forwarding `*args`/`**kwargs` is a lint error |
| Routing table | `tests/specialized/test_routing_table.py` evaluates every family's declarations over a grid of deployments, so a routing change shows up in review |
| Arch branches | Review: where code picks a path by GPU arch, the arches are named exactly and every declared feature is handled or refused on each branch |
| Fast-track scope | `specialized_lint.py --fast-track` reports whether a PR stays inside one directory, its tests, recipes and its `SPECIALIZED` line |

## CI

- A directory's tests run when its own imports or its family's general model
  change; changes to the API, routing, the model runner, KV-cache binding,
  `parallel_state.py` or native build files run every directory.
- A pre-commit check computes each directory's imports and fails when its CI
  step's `source_file_dependencies` don't cover them and the core surface.
- Each directory's CI cells name it and run its recipe flag sets: the general
  model scores the directory's greedy output by teacher forcing (gross-error
  and numerical-error bounds per position, acceptance length when
  speculating), on the same node in the same job, and its fast path must have
  run on every rank.
- With `--specialized-model off`, and for families without directories,
  outputs are bit-exact with the general model and performance is unchanged.
- A shared change that breaks a directory switches it off (`default_on=False`,
  cells marked as expected failures) in the same PR; its owners fix it.
