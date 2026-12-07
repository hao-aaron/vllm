# Direct Weight Reload

Direct reload updates a running model's weights in place. Every
checkpoint-format weight update reloads directly, on every engine: the
checkpoint-format [weight transfer](README.md) backends and `reload_weights`
from disk or from a weights iterator. Cold start records the checkpoint layout
it uses. Each update must load every weight.

```bash
vllm serve Qwen/Qwen3-0.6B --weight-transfer-config '{"backend": "ipc"}'
```

```python
from vllm import LLM

llm = LLM("Qwen/Qwen3-0.6B")
llm.collective_rpc(
    "reload_weights",
    kwargs={"weights_path": "inference-optimization/Qwen3-0.6B-debug-multiply"},
)
```

`reload_weights` also accepts a `weights_iterator` of `(name, tensor)` pairs.
It is meant for loading a checkpoint from disk: a trainer that updates an
`LLM` in its own process should use the [inproc](engines/inproc.md) weight
transfer backend.
For a configuration listed under
[Refused Configurations](#refused-configurations), an update raises
`weight update refused: <reason>` before it touches the model. Startup logs
the reason (a warning with `weight_transfer_config`); the model still serves.
Kernel-format `reload_weights(is_checkpoint_format=False)` is not affected.

`VLLM_RELOAD_MODE` is deprecated and ignored, and will be removed in the next release.

## How It Works

- **Cold start** records each tensor's checkpoint layout after loading.
- **Begin** views every tensor back to its checkpoint layout, in its existing
  storage.
- **Load**: the model's weight loaders write the new checkpoint tensors, as at
  cold start, through `reload_weights` or a checkpoint-format
  [weight transfer](README.md) backend.
- **Finish** reruns the cold-start post-load processing.

No layer is buffered and no tensor changes address, so captured CUDA graphs
stay valid. A draft-only update can omit embeddings and output weights shared
from the target. It must still send every checkpoint weight the drafter owns,
except weights explicitly preserved during sleep.

LoRA engines reload directly from the base model's checkpoint names. Some
models whose `load_weights` looks parameters up by name itself (e.g.
DeepSeek-V2, Llama 4) load LoRA-wrapped layers only under PEFT names
(`...base_layer.weight`).

The [sharded RDT](engines/sharded_rdt.md) backend writes each worker's slices
straight into the tensors the load plan names. With weight offloading, torchao
or `draft_lm_head_quantization` it refuses to start, instead of at the first
update.

## Online Quantization

With `weight_transfer_config`, the
[online quantization](../../features/quantization/online.md) schemes below quantize
each high-precision tensor as it is loaded, into the layout of the matching
pre-quantized checkpoint; the trainer keeps sending BF16 weights under their
checkpoint names.

```bash
vllm serve Qwen/Qwen3-30B-A3B --quantization fp8_per_block \
    --weight-transfer-config '{"backend": "nccl"}'
```

| `--quantization` | Linear layers | MoE layers |
| - | - | - |
| `fp8_per_tensor`, `fp8_per_block`, `fp8_per_channel`, `mxfp8` | Supported | Supported |
| `mxfp4` | Supported | Supported |
| `mxfp4_hadamard32`, `nvfp4_weight_only` | Supported | Stay BF16 |
| `nvfp4_per_token`, `int8_per_channel_weight_only`, `experts_int8` | Stay BF16 | Supported |
| `fp8_per_channel_static` with `activation: null` (`linear` spec) | Supported | - |

`fp8_per_tensor` quantizes each shard of a merged layer (QKV, gate/up) as it
arrives, then requantizes the layer to one scale, so its values differ slightly
from the online method's single quantization of the merged weight. MXFP4 MoE
layers pick their kernel as an MXFP4 checkpoint does, so their activation
format can differ from the online method's.

With NVFP4, the w1 and w3 (gate and up) weights of an expert share one global
scale, so both must arrive in the same update (between one
`start_weight_update` and `finish_weight_update`), in either order. The first
of the two is the only tensor direct reload holds: it waits until the second
arrives, and an update that delivers only one of them fails at finish. The
shards of a fused `nvfp4_weight_only` linear layer (QKV, gate/up) likewise
share one global scale; direct reload holds each until the layer's last shard
arrives.

## Refused Configurations

- Weight offloading (CPU, UVA or prefetch).
- `torchao` quantization.
- `draft_lm_head_quantization`.
- Pre-processed weights (weight cache).
- Online quantization, unless the config lets every online layer quantize on
  load: `--weight-transfer-config` set, schemes from the table above for
  `--quantization` or the `linear`/`moe` specs, no `targets`, activation
  override (except those Quark OCP_MX supports on dense MXFP4) or other
  `hadamard_size`,
  a text-only model, and for `fp8_per_block` MLP and attention widths that
  split into whole 128 blocks per TP shard (a draft is checked against its
  target's widths). Also refused: with EPLB, MoE schemes whose checkpoint
  method does not support EPLB (`mxfp8` and `experts_int8`), online
  quantization composed with a
  pre-quantized checkpoint, and model classes that load some layers around
  their weight loaders (gpt-oss, OpenAI Privacy Filter, Step3, K2 Horizon,
  Nemotron-Parse, Muse Spark, Inkling and MiMo-V2 MTP drafts). A model the
  check misses still starts when a layer is left online, and its first weight
  update is refused; a load around a quantizing loader fails at startup, since
  the model would serve unquantized values.
- The `humming` quantization method (Humming as a kernel backend reloads).
- MegaMoE experts of Muse Spark, DeepSeek-V4 (AITER) and Step-5.
- Qwen4Exp PLE disk offload.
- DeepSeek-V4/V4.1 AMD `--monokernel` decode layers.
- conch W4A16 layers whose output width is padded to its tile.
- Compressed-tensors W6A8 MXFP6, the RDNA3 W4A8 MXFP4 linear kernel, and
  FlashInfer MoE EP experts (`flashinfer_moe_ep_*` backends): their post-load
  processing replaces the checkpoint parameters.

The NCCL weight transfer load plan (`use_load_plan`) and the `sharded_rdt`
weight transfer backend also refuse EPLB.
