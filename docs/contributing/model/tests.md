# Unit Testing

This page explains how to write unit tests to verify the implementation of your model.

## Required Tests

These tests are necessary to get your PR merged into vLLM library.
Without them, the CI for your PR will fail.

### Model loading

Include an example HuggingFace repository for your model in [tests/models/registry.py](../../../tests/models/registry.py).
This enables a unit test that loads dummy weights to ensure that the model can be initialized in vLLM.

!!! important
    The list of models in each section should be maintained in alphabetical order.

!!! tip
    If your model requires a development version of HF Transformers, you can set
    `min_transformers_version` to skip the test in CI until the model is released.

!!! note
    CI should not depend on checkpoints hosted on personal Hugging Face accounts, which can be changed or deleted at any time.
    If a test needs such a checkpoint (e.g. a tiny random model or LoRA you created), ask a maintainer to transfer or copy it into the [vllm-project](https://hf.co/vllm) organization and add it to the [CI collection](https://hf.co/collections/vllm/ci-69cbfc30455b12ac0c6b9b91).

## Optional Tests

These tests are optional to get your PR merged into vLLM library.
Passing these tests provides more confidence that your implementation is correct, and helps avoid future regressions.

### Model correctness

These tests compare the model outputs of vLLM against [HF Transformers](https://github.com/huggingface/transformers). You can add new tests under the subdirectories of [tests/models](../../../tests/models).

#### Generative models

For [generative models](../../models/generative_models.md), there are two levels of correctness tests, as defined in [tests/models/utils.py](../../../tests/models/utils.py):

- Exact correctness (`check_outputs_equal`): The text outputted by vLLM should exactly match the text outputted by HF.
- Logprobs similarity (`check_logprobs_close`): The logprobs outputted by vLLM should be in the top-k logprobs outputted by HF, and vice versa.

#### Pooling models

For [pooling models](../../models/pooling_models/README.md), we simply check the cosine similarity, as defined in [tests/models/utils.py](../../../tests/models/utils.py).

### Specialized directories

A [specialized directory](specialized.md) needs, in `tests/models/<family>/<platform>/specialized/<name>/` (mirroring its source):

- Unit and kernel tests of what it adds.
- A `test_e2e.py` calling `check_against_general` from [tests/specialized/e2e.py](../../../tests/specialized/e2e.py). It runs the directory by name and the general model (`--specialized-model off`) one after the other in the same job, so autotuned kernels are comparable, and checks logprob closeness. It also fails unless every rank's target and specialized speculator report through `_fast_path()` that their fast path ran: a fast path that silently doesn't engage still passes accuracy tests.

    ```python
    from tests.specialized.e2e import check_against_general


    def test_matches_general():
        check_against_general("MY_MODEL_CHECKPOINT", "low_latency")
    ```

- Rows in [tests/specialized/test_routing_table.py](../../../tests/specialized/test_routing_table.py) for the deployments it accepts and declines.
- A CI step per deployment it is tested on, naming the directory. Per-PR tests should finish in 15 minutes on one node; longer sweeps run nightly.

`tests/specialized` also checks the rules every directory follows: nothing runs at import, no imports between directories, import-light declarations, and tests that mirror the source.

### Multi-modal processing

#### Common tests

Adding your model to [tests/models/multimodal/processing/test_common.py](../../../tests/models/multimodal/processing/test_common.py) verifies that the following input combinations result in the same outputs:

- Text + multi-modal data
- Tokens + multi-modal data
- Text + cached multi-modal data
- Tokens + cached multi-modal data

#### Model-specific tests

You can add a new file under [tests/models/multimodal/processing](../../../tests/models/multimodal/processing) to run tests that only apply to your model.

For example, if the HF processor for your model accepts user-specified keyword arguments, you can verify that the keyword arguments are being applied correctly, such as in [tests/models/multimodal/processing/test_phi3v.py](../../../tests/models/multimodal/processing/test_phi3v.py).
