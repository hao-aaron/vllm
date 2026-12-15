---
name: add-specialized-model
description: "Add a specialized directory (a fast path for some deployments of a model family) under vllm/models/<family>/<platform>/specialized/<name>/, or move an in-place fast path switched by decode_backend, --monokernel or an env var into one. Use when writing, scaffolding or porting a fast path, low-latency decode, monokernel or draft-only speculator for a model."
---

# Add a specialized directory

Read [`vllm/models/AGENTS.md`](../../../vllm/models/AGENTS.md) first: it holds
the rules (general vs directory, hooks, features, never-do list). This skill is
the order of work. Read one existing directory end to end before starting
(search `SPECIALIZED =` under `vllm/models/`; GLM-5-Next's NVIDIA
`low_latency` is the smallest complete one).

## 1. Decide and scope

- Confirm it belongs in a directory, not the general model (the guide's
  table). If the family still lives in `vllm/model_executor/models/`, stop: it
  needs a family package first.
- Write down the deployments it accepts as `mismatches()` keywords (arch, tp,
  checkpoint, kv dtype, graph mode, speculation ...) and the engine features it
  handles. Each accepted arch and layout needs a CI cell (step 8).
- Name it by what it does (`low_latency`, `mono`). One directory per
  deployment: a second fast path for the same deployment is a sub-package of
  the existing directory, switched off by an option.

## 2. Swap points in the general model

List what the fast path replaces. For each piece the general model builds in
`__init__` (backbone, decoder layer, layer loop, draft head), reuse a swap
point (search the family for `_cls =`) or add one: a class attribute defaulting
to today's class, or a method holding today's code. Behaviour of the general
model must not change; it never imports or names the directory. A wrapper
must call its language model's `forward` / `compute_logits`.

## 3. Scaffold

```text
vllm/models/<family>/<platform>/specialized/<name>/
├── __init__.py      # supports(), MODEL_INFO (copy the guide's example)
├── model.py         # class <Name><Model>(<GeneralModel>)
├── speculator.py    # only if drafting changes
└── ...              # kernels, runtime: anything, nothing runs at import
```

Add `"specialized.<name>"` to `SPECIALIZED` in the platform folder's
`__init__.py` (create the list if missing; more specific directories first).

```python
class LowLatencyX(GeneralX):            # the general model is a Model
    _runtime = None

    def warmup(self) -> None:
        super().warmup()
        if self._runtime is None:       # buffers, JIT, peer memory, executors
            self._runtime = Runtime(self, options(self.vllm_config, Options))

    def _fast_path(self) -> dict[str, Any]:  # read by tests/specialized/e2e.py
        return {"decode sizes": sorted(getattr(self._runtime, "sizes", ()))}

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None, **kwargs):
        step = self._runtime and self._runtime.plan(positions)  # host state only
        if step is not None:
            return self._runtime.run(step, input_ids)
        return super().forward(input_ids, positions, intermediate_tensors,
                               inputs_embeds, **kwargs)
```

- Put each piece of setup in the hook the guide's table names. Log once per
  rank what the fast path covers (at capture for captured sizes, per step for
  eager steps), and make `_fast_path()` return one non-empty entry per
  component (target and speculator), empty when it didn't engage.
- `features`: start from `set()`; add `multimodal` / `prompt_embeds` when the
  general wrapper or prefill handles them, and an engine feature only with a
  test that runs it (`weight_reload` needs weight-derived state rebuilt in
  `process_weights_after_loading()`).
- `default_on=False`. `preset`: the flags `supports()` requires that users
  would otherwise type.
- `speculators={"<method>": "speculator:Cls"}` with `draft_model_class` set;
  core calls `target.warmup()` then `speculator.warmup()`; link shared state in
  `load_model(target_model)` after `super()`.
- Options: a frozen dataclass in `__init__.py`, `MODEL_INFO.options=`.

## 4. Moving an in-place fast path (skip for new ones)

1. `git mv` the package into the directory; kernels change only in imports.
2. Every engagement check (the old `unsupported()` / `_validate_*` / env
   checks) becomes `supports()`, returning all reasons.
3. Remove the switch, its config reads and the fast-path branches from the
   general model; keep only swap points. Code the general model or another
   family still uses moves out to the platform folder or
   `vllm/models/common/<platform>/`.
4. The old switch fails startup naming the new flags (search for
   `replaced by --specialized-model` for the existing messages).
5. Move its tests to the mirrored path; fix CI step paths and `-k` filters.
6. Record in the PR: deployments the default-deny features now send to the
   general model, and any check that moved later (layer build to warmup).

## 5. Tests

- Unit and kernel tests under `tests/models/<family>/<platform>/specialized/<name>/`.
- `test_e2e.py`, parametrized over the speculation modes it accepts:

  ```python
  from tests.specialized.e2e import check_scored_by_general

  @pytest.mark.parametrize("spec", [None, {"method": "mtp", "num_speculative_tokens": 3}],
                           ids=["nospec", "mtp3"])
  def test_scored_by_general(spec):
      check_scored_by_general("X_CHECKPOINT", "<name>",
                              **({"speculative_config": spec} if spec else {}))
  ```

- Routing table rows in `tests/specialized/test_routing_table.py`: a
  `FAMILY_BASE` entry for the family (fields and settings that differ from the
  base), then rows: accept per arch and layout, decline per `supports` check
  (`"general: <reason text>"`), decline per unlisted feature, a pinned row.

## 6. CI

- A step in `.buildkite/test_areas/*.yaml` running the directory's tests, and
  a non-optional one running its `test_e2e.py` (the comparison is per-PR); run
  `python tools/pre_commit/check_specialized_ci.py` and add the paths it says
  `source_file_dependencies` miss (its imports, family, core surface). Under
  15 minutes per PR, longer suites `optional: true` (nightly). No agent with
  the hardware or checkpoint: add `test_e2e.py` to the tethering allowlist
  (search `test_tethering_allowlist`) and say so in the PR.

## 7. Recipes and docs

- Recipes that use the fast path pass `--specialized-model <name>` (the preset
  fills its flags); describe tuning as `--model-options '{...}'`.
- Optional `AGENTS.md` (+ `CLAUDE.md` stub) in the directory: scope, structure,
  dispatch rules a later editor needs.

## 8. Validate

Go through the [checklist](../../../vllm/models/AGENTS.md#checklist) in the
guide; it says which items a lint or test enforces. Then run, on CPU:

```bash
pre-commit run --files $(git diff --name-only origin/main)
python tools/pre_commit/specialized_lint.py -v       # errors, patches to review
python tools/pre_commit/check_specialized_ci.py      # CI step deps cover imports
python tools/pre_commit/specialized_lint.py --fast-track $(git diff --name-only origin/main)
.venv/bin/python -m pytest tests/specialized tests/models/test_registry.py -v
```

GPU, on the target hardware, all arms on the same node in the same job:

| Arm | Expect |
| --- | --- |
| `--specialized-model <name>` | printout `<arch>: <platform>/specialized/<name>`, preset flags listed, fast path logged on every rank |
| `--specialized-model auto` | general with `<name>: off by default` (while `default_on=False`) |
| `--specialized-model off` | bit-exact with the base commit |
| named + a flag `supports` refuses | startup fails naming the flag |
| `test_e2e.py` | every cell passes `check_scored_by_general` (its summary line: positions, KL and logprob-difference mean/p99, worst gap, acceptance) and the fast path ran on every rank |

Report per arm: the scored-by-general summary per cell, accuracy (GSM8K or
the family's eval), acceptance length when speculating, throughput and latency
against the general model. Thresholds come from
`tests/specialized/e2e.py`; a family override needs the general-vs-general
calibration numbers in the PR.
