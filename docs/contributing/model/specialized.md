# Specialized Models

A model family in vLLM has two tiers:

- The **general model** runs every deployment the family supports. It is
  written to be reviewed: readable, correct for every feature, fast where that
  stays simple. It is the fallback and the reference.
- A **specialized directory** is a fast path for particular deployments (some
  hardware, layouts or checkpoints): its own kernels, executors or peer
  memory. Routing picks it at startup when it fits; otherwise the general model
  runs.

A directory can only affect the deployments that chose it, so it gets a fast
review: its declaration, its tests and its results. Everything outside it
(the general model, shared code, core) gets normal review. See the
[design document](../../design/specialized_models.md) for how routing works.

## General model or directory?

| Question | General model | Directory |
| --- | --- | --- |
| Which deployments? | Every one; picks the best kernel per shape or GPU | Some hardware, layouts or checkpoints, or all of them when the code is too large to review as the reference |
| Shape | Changes the model's structure on every step | A runtime replacing the forward for the steps it covers |
| Review risk | Small, readable, existing ops | Large or agent-written; hand-written or persistent kernels, peer memory, hang risk |
| Rollout | Always on | Needs `default_on=False`, pinning, or an A/B against the general model |
| Owners | The model's | Possibly another team (a hardware vendor's kernel team) |

Examples:

| Change | Where |
| --- | --- |
| GLM-5.3 decode runtime: its own kernels and peer memory for decode steps | Directory |
| Kimi-K3 per-shape GEMM tables | General, built into its own layers |
| DeepSeek-V4.1 A100/H100 kernels | General: running on new hardware at all is not a specialization |
| DeepSeek-V4.1 gfx950 mono decode (1-16 rows) and assembly layers (17-256 rows) | One directory with two sub-packages |
| Fast draft kernels used with the general target | A draft-only directory (only `speculators`) |

Only startup facts select a directory: hardware, checkpoint, number formats,
parallel layout, backends, graph mode, engine features, speculation method,
disaggregated role. Per-step facts (batch size, sequence length, prefill or
decode) are branches inside the directory.

## Layout

```text
vllm/models/<family>/
├── __init__.py                 # registry glue, import-light
├── common/                     # shared by the platform models
├── nvidia/                     # CUDA; amd/ is ROCm
│   ├── __init__.py             # SPECIALIZED, OPTIONS, SUPPORTS: plain constants
│   ├── model.py  ops/ ...      # the general model for CUDA
│   └── specialized/
│       └── low_latency/
│           ├── __init__.py     # supports(), MODEL_INFO; import-light
│           ├── model.py        # class LowLatencyX(GeneralX)
│           ├── speculator.py   # optional
│           └── kernels/ ...    # free-form
└── amd/ ...
tests/models/<family>/<platform>/specialized/<name>/   # mirrors the source
```

Code that both the general model and a directory use is general code and lives
in the platform folder. Code that directories of different families share
lives in `vllm/models/common/<platform>/`.

## Declare

A directory's `__init__.py` imports only `vllm.models.model_info` and the
standard library, so routing can read it without importing any kernels:

```python
from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons to decline; empty accepts."""
    return mismatches(
        cfg,
        arch={"sm100", "sm103"},
        tp={4},
        pp={1},
        kv_cache_dtype={"fp8"},
        graph_mode={"FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"},
        speculation={None, "mtp"},
    )


MODEL_INFO = ModelInfo(
    replaces={"XForCausalLM": "model:LowLatencyX"},
    speculators={"mtp": "speculator:LowLatencyMTP"},
    supports=supports,
    features={"multimodal"},
    default_on=False,
    preset={"kv_cache_dtype": "fp8"},
)
```

| Field | Meaning |
| --- | --- |
| `replaces` | Architecture to `"module:Class"` (relative to the directory), built instead of the general class. Unlisted architectures stay general. Empty for a draft-only directory |
| `supports` | Runs once on every rank with that rank's probed hardware. Returns every reason it declines, each naming the flag to change; `mismatches()` does this for the common fields |
| `features` | Every feature it handles: model capabilities (`lora`, `pp`, `multimodal`, ...) and engine features (`sleep_mode`, `weight_reload`, `kv_transfer`, ...). Any feature in use that is not listed declines it |
| `default_on` | `False`: `auto` skips it and only `--specialized-model <name>` runs it. Flip it once CI passes for everything it accepts |
| `speculators` | Speculation method to the speculator class it builds instead of the general one |
| `preset` | Flags filled in when the directory is named and the user left them at their defaults |
| `options` | Its options dataclass, filled from `--model-options` |

Then add the directory to its platform folder:

```python
# vllm/models/<family>/nvidia/__init__.py
SPECIALIZED = ["specialized.low_latency"]  # first that fits wins
```

The general model handles every engine feature and is routing's last
candidate. When the general model's own code can't run a deployment on a
platform, the platform folder declares `SUPPORTS`, a function with the same
contract as `supports`. Where code branches by GPU architecture, name the
architectures exactly and handle or refuse every declared feature on each
branch.

## Implement

A directory subclasses its general model and overrides only what it speeds up.
When the general model builds the piece it needs in `__init__` (a decoder
layer, the backbone), add a one-line swap point to the general model
(`decoder_layer_cls = DecoderLayer`) with unchanged behaviour; it gets normal
review in the same PR. A directory that diverges further builds its own
`Model`, marking copied code with `# copied-from <path>`.

Setup work goes in the hook that matches its lifetime (see
[Model hooks](basic.md#model-hooks)): weight-derived copies in
`process_weights_after_loading()`, per-batch buffers, JIT compilation,
executors and peer memory in `warmup()`. A model's own settings are an options
dataclass, never an environment variable or config field. JIT kernels live in
the directory; kernels compiled ahead of time follow the `csrc/` rules and are
arch-guarded to the hardware `supports()` accepts.

A directory may import, patch and override anything once it is chosen, but
nothing at import time: `tools/pre_commit/specialized_lint.py` rejects calls
with effects at import, imports between directories and non-literal dynamic
imports.

## Test

See [Unit Testing](tests.md#specialized-directories). Every directory has an
end-to-end test that runs it against the general model and checks that its
fast path engaged on every rank, rows in the routing table, and a CI step per
deployment it is tested on.

## Before opening a PR

Go through the [checklist in `vllm/models/AGENTS.md`](../../../vllm/models/AGENTS.md#checklist): one line per item, grouped by phase, each marked as enforced by a lint or test or left to review.

## When a shared change breaks a directory

The shared PR does not wait. Its author sets the directory's
`default_on=False` and marks its CI cells as expected failures in the same PR;
the directory's owners fix it and undo both.
