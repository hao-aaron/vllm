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
- A `test_e2e.py` calling `check_scored_by_general` from [tests/specialized/e2e.py](../../../tests/specialized/e2e.py) for every deployment its recipe and tests declare, one cell per speculation method it lists. The directory, run by name, generates greedily over a fixed prompt set (64+ prompts of up to 256 tokens with staggered lengths so every captured decode size runs, ~2k and ~8k token prompts prefilled alongside decodes, single requests, a prefix-cache hit) and records its top-20 logprobs per step. The general model (`--specialized-model off`, same job and node) then scores exactly those tokens in one prefill (`prompt_logprob_token_ids`, teacher forcing), so both sides see the same prefix at every position. Per position it checks for gross errors (the chosen token's general logprob within a margin of the general model's best, so near-ties pass) and bounds numerical error (mean and p99 of the top-k KL and of the chosen token's logprob difference); with speculation, the acceptance length must not drop below the general speculator's by more than a margin. Thresholds are calibrated from the general model against itself under another valid setting; a family may pass its own `Thresholds` (a review item). It also fails unless every rank's target and specialized speculator report through `_fast_path()` that their fast path ran: a fast path that silently doesn't engage still passes accuracy tests.

    ```python
    from tests.specialized.e2e import check_scored_by_general


    @pytest.mark.parametrize("spec", [None, {"method": "mtp", "num_speculative_tokens": 3}])
    def test_scored_by_general(spec):
        check_scored_by_general(
            "MY_MODEL_CHECKPOINT", "low_latency",
            **({"speculative_config": spec} if spec else {}),
        )
    ```

- Rows in [tests/specialized/test_routing_table.py](../../../tests/specialized/test_routing_table.py) for the deployments it accepts and declines.
- A CI step running its tests, and a non-optional (per-PR) one running `test_e2e.py`. `tools/pre_commit/check_specialized_ci.py` (a pre-commit hook) computes the directory's imports under `vllm/models/` plus its family's general model and the core surface, and names the paths the step's `source_file_dependencies` miss. Per-PR tests should finish in 15 minutes on one node; longer sweeps run nightly.

`tests/specialized` also checks the rules every directory follows: nothing runs at import, no imports between directories, import-light declarations, `_fast_path()` on the classes it declares, and tests that mirror the source.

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
