# What is Layerwise Loading?

Layerwise loading is how [online quantization](../../features/quantization/online.md)
loads a model at cold start: full-precision weights are buffered per layer,
and each layer is quantized and processed as soon as all of its weights have
loaded. It serves [QeRL](https://arxiv.org/pdf/2510.11696)-style flows, where
full-precision trainer weights run as quantized rollouts. The core
implementation is in [layerwise.py](../../../vllm/model_executor/model_loader/reload/layerwise.py).

Weight updates do not use layerwise loading: they always use
[Direct Weight Reload](direct_reload.md); online-quantized layers then
quantize on load, or their updates are refused.

![Layerwise](../../assets/training/layerwise.png)

## Layerwise Loading with Online Quantization

Online quantization quantizes full-precision weights on the fly as they are
loaded into the model, treating quantization as a per-layer **processing**
step. A typical online quantization method looks like this:

```python
class Fp8PerTensorOnlineLinearMethod(LinearMethodBase):
    """Online version of FP8 per-tensor quantization which loads a full
    precision checkpoint and quantizes weights during loading."""

    uses_meta_device: bool = True

    def create_weights(self, layer: torch.nn.Module, ...):
        # weight is materialized and processed during loading
        layer.weight = ModelWeightParameter(
            data=torch.empty(..., device="meta"),
            weight_loader=weight_loader,
        )

        # set up online processing
        initialize_online_processing(layer)

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        layer.weight, layer.weight_scale = ops.scaled_fp8_quant(layer.weight)

        # Prevent duplicate processing (e.g., during weight reload)
        layer._already_called_process_weights_after_loading = True
```

### Low Level `layerwise` API

[layerwise.py](../../../vllm/model_executor/model_loader/reload/layerwise.py) implements the following functions:

| Function | Purpose | Called by |
| - | - | - |
| `record_metadata_for_reloading` | Record tensor metadata so that layers can be restored on the meta device | `BaseModelLoader` |
| `initialize_online_processing` | Wrap weight loaders with the `online_process_loader` wrapper, which buffers weights until all layer weights have been loaded | `...OnlineLinearMethod.create_weights` |
| `_layerwise_process` | Process a layer once all its weights are loaded | `online_process_loader` during loading |
| `finalize_layerwise_processing` | Catch any layers which did not load all weights (for example attention weights or weights with padding) | `BaseModelLoader` |

`initialize_layerwise_reload` and `finalize_layerwise_reload`, exported from
`vllm.model_executor.model_loader.reload`, are deprecated aliases of
`start_reload` and `finish_reload` (direct reload) and will be removed in the next release.

## Troubleshooting Excessive Memory Usage

Layerwise loading processes each layer as soon as its weights are loaded. This system relies on buffering layer weights on device until all weights of a layer have been loaded. However, without offloading, this approach necessarily causes excessive buffering if weights are loaded out of order.

For this reason, checkpoint weights should be loaded "in order", meaning that each layer's weights are fully loaded before beginning to load the next layer's weights. "Out of order" loading can cause layer weights to stay buffered while other layer weights are loading, leading to excessive memory usage. In the example below, q_proj, k_proj, v_proj, and up_proj are all buffered at the same time, using more memory than if up_proj was loaded after q_proj, k_proj and v_proj.

| Correct Loading | Incorrect Loading |
| - | - |
| ![Layerwise](../../assets/training/layerwise_good_loading.png) | ![Layerwise](../../assets/training/layerwise_bad_loading.png) |

Users will see a warning like the one below if weights are loaded out-of-order.

```console
WARNING [layerwise.py:230] Allocating 28.5 MB of device memory to buffers to load ["QKVParallelLinear", "MergedColumnParallelLinear"] layers. This extra memory usage can be avoided by ordering weights by their parent layer when reloading.
```
