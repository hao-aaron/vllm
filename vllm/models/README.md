# Models: the `Model` interface and specialized directories

| File | Contents |
| --- | --- |
| `model.py` | `Model`, the interface core calls on every model, and `options(vllm_config, cls)` |
| `model_info.py` | `ModelInfo`, `DeploymentConfig`, `mismatches()`; import-light, the only vLLM module a declaration imports |
| `_routing.py` | Core-internal: filtering, rank agreement, presets, `--model-options` validation |

## Specialized directories

A specialized implementation is one directory,
`vllm/models/<family>/<platform>/specialized/<name>/` (platform folders:
`nvidia/` for CUDA, `amd/` for ROCm). Once chosen it may import, patch and
override anything; it does nothing at import and never imports another
directory. Example: `glm5next/nvidia/specialized/low_latency`.

| File | Contents |
| --- | --- |
| `<family>/<platform>/__init__.py` | Plain constants: `SPECIALIZED`, the directories relative to the folder, most preferred first; optionally `OPTIONS`, the general model's options class, and `SUPPORTS(cfg) -> list[str]`, the deployments the general model itself refuses on this platform (same contract as `supports`; absent: it accepts) |
| `<directory>/__init__.py` | `MODEL_INFO = ModelInfo(...)`: `supports(cfg) -> list[str]` (reasons to decline, empty accepts; usually one `mismatches()` call plus plain code on `cfg.settings`), `replaces` (architecture -> `"module:Class"`) and/or `speculators` (method -> `"module:Class"`); optionally `features` (capabilities and engine features it handles), `default_on`, `options`, `preset`. Imports only `vllm.models.model_info` and the standard library |
| `<directory>/model.py` | A subclass of the general model |
| `<directory>/speculator.py` | Optional: a subclass of the method's speculator, naming `draft_model_class` (a subclass of the general draft) |

## Routing

`--specialized-model auto|off|<name>`:

1. **Filter (engine)**, last in `VllmConfig.__post_init__`: drop candidates whose
   `features` don't cover the features in use, those with `default_on=False`
   under `auto`, and all but the named one. The ordered list is stored in
   `model_config.specialized_candidates`; derived configs keep it.
2. **Choose (every rank)**, first in the GPU model runner: each rank runs each
   candidate's `supports` on its own `DeploymentConfig` (a raise declines), the
   general model's `SUPPORTS` last when declared, and one MIN all-reduce picks
   the first candidate every rank accepts (`model_config.specialized_choice`).
   A named directory that declines, or nothing left including the general
   model, fails startup with each candidate's reasons (other ranks name the
   declining rank); `off` checks only the general model. A CUDA graph mode
   downgrade after agreement is checked again.
3. **Apply**: the choice sets the target class (`replaces`), the speculator
   (`speculators[method]`) and the draft class (its `draft_model_class`).

Naming a directory applies its `preset` right after the model config is built:
each preset flag the user left at its default takes the preset value.
`--model-options '{...}'` fills the options classes of the family and of the
running directory; unknown keys fail at startup.
`VLLM_SPECIALIZED_TEST_DECLINE_RANK=<rank>[:<directory>]` forces a decline in
tests (of every directory without one; of the general model with `:<platform>`).

## Checks

- `tools/pre_commit/specialized_lint.py`: errors for imports of another
  directory, non-literal `import_module`, and calls at import outside an
  allow-list (or a line marked `# specialized-lint: import-time ok`); lists
  patches to review. `--affected FILE ...` prints the directories a change
  runs; `--fast-track FILE ...` says whether a PR stays in one directory.
- `tests/specialized/test_rules.py`: the lint, declaration checks, tests mirror
  sources. `tests/specialized/test_routing_table.py`: who runs what over a grid
  of deployments.
- Each directory's tests live in `tests/models/<family>/<platform>/specialized/<name>/`;
  its e2e test calls `tests/specialized/e2e.py:check_against_general`, which
  compares against the general model and fails unless every rank reports its
  fast path ran (`_fast_path()` on the target and speculator).

When a shared PR breaks a directory, its author sets `default_on=False` and
marks the directory's tests `xfail`; the directory's owners undo both when fixed.
