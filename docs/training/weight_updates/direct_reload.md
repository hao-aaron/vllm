# Direct Weight Reload

Direct reload updates a running model's weights in place. Every
checkpoint-format weight update reloads directly: the checkpoint-format
[weight transfer](README.md) backends and `reload_weights` from disk or from a
weights iterator. Each update must load every weight.

Weight updates need `weight_transfer_config`, sleep mode (`enable_sleep_mode`,
whose level 2 wakes by `reload_weights`), or fault tolerance with EPLB (whose
scale-down reloads from disk) at startup, because cold start records the
checkpoint layout direct reload uses only then:

```bash
vllm serve Qwen/Qwen3-0.6B --weight-transfer-config '{"backend": "ipc"}'
```

```python
from vllm import LLM

llm = LLM("Qwen/Qwen3-0.6B", weight_transfer_config={"backend": "ipc"})
llm.collective_rpc(
    "reload_weights",
    kwargs={"weights_path": "inference-optimization/Qwen3-0.6B-debug-multiply"},
)
```

`reload_weights` also accepts a `weights_iterator` of `(name, tensor)` pairs.
Without any of these, or for a configuration listed under
[Refused Configurations](#refused-configurations), an update raises
`weight update refused: <reason>` before it touches the model. Startup logs a
warning when a model's updates will be refused; the model still serves.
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
stay valid. Each update must send every weight.

The [sharded RDT](engines/sharded_rdt.md) backend writes each worker's slices
straight into the tensors the load plan names. With weight offloading, torchao,
`draft_lm_head_quantization` or LoRA it refuses to start, instead of at the
first update.

## Online Quantization

Weight updates of [online-quantized](../../features/quantization/online.md)
models are refused for now. Cold start with online quantization is unaffected.

## Refused Configurations

- Weight offloading (CPU, UVA or prefetch).
- `torchao` quantization.
- `draft_lm_head_quantization`.
- LoRA.
- Pre-processed weights (weight cache).
- Online quantization, all schemes.
- Humming quant methods.
- MegaMoE experts of Muse Spark, DeepSeek-V4 (AITER) and Step-5.
- Qwen4Exp PLE disk offload.
- DeepSeek-V4/V4.1 AMD `--monokernel` decode layers.
- conch W4A16 layers whose output width is padded to its tile.
- Compressed-tensors W6A8 MXFP6, the RDNA3 W4A8 MXFP4 linear kernel, and
  FlashInfer MoE EP experts (`flashinfer_moe_ep_*` backends): their post-load
  processing replaces the checkpoint parameters.

The NCCL weight transfer load plan (`use_load_plan`) and the `sharded_rdt`
weight transfer backend also refuse EPLB.
