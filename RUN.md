# IQuest-Q1 inference service

## Launch

The tested configuration is a single Linux host with eight H200 GPUs connected by NVLink. The launcher starts eight tensor-parallel workers. A smaller device count is unsupported.

Obtain the [pinned BF16 checkpoint](https://huggingface.co/IQuestLab/IQuest-Q1/tree/5c21b0630586ef77d38cff1094b8cf37a417fcd8) separately. Allow about 650 GB for the weights alone. The model directory must include `config.json`, `tokenizer.json`, the weight index and its shards, and the matching `mtp/config.json` and `mtp/model.safetensors`. Run from the repository root.

```sh
export MODEL=/path/to/IQuest-Q1
python3 tools/check_setup.py --model "$MODEL"
./start.sh --model "$MODEL" --host 127.0.0.1
```

We used Python 3.12.3, PyTorch 2.15.0a0 (NVIDIA 26.11 build with NCCL and `torch._grouped_mm`), Triton 3.9.0, tokenizers 0.23.3 and safetensors 0.8.0. The entrypoint uses installed packages. It requires a writable temporary directory for JIT compilation and shared memory for NCCL. With the checkpoint already on disk the runtime needs no network downloads or prebuilt kernels.

Use `python3 tools/check_setup.py --model "$MODEL" --files-only` on a CPU host to check the configuration and shard paths. This skips package and GPU checks. The loader checks tensors when the server starts. Preflight alone cannot confirm GPU memory capacity, NVLink functionality or graph capture.

Keep `--host 127.0.0.1` for local use. The original launcher defaults to `0.0.0.0:8000` without authentication. If `API_KEY` is set, both endpoints require the corresponding Bearer header. The local benchmark reads the same environment variable. Wait for HTTP 200 at `GET /health` before sending up to two concurrent requests to [`POST /v1/completions`](benchmarks/README.md#request).

## Model and execution

Only the original BF16 weights and the official `mtp/` are loaded. Weight conversion, JIT and graph capture run at startup without data.

Eight tensor-parallel ranks each have six query heads, one KV head and shards of the MLP and vocabulary. Short verification uses split QKV projections. The rotary embedding and cache write combine FP32 partial sums. Attention uses causal masking and the learned sink.

Expert gate and up weights use signed 6-bit coefficients in three groups of 1024 columns per row. Scales are fit from the weights by squared error. The down projection uses 6 bits with one scale per row and tiles of sixteen rows. Four coefficients occupy three bytes. Routing and quantization of the input share one launch. DP4A evaluates a signed byte and its residual byte separately. Grouped prefill shares the gate and up coefficients and uses INT8 down weights. Single steps retain BF16 experts. Long inputs may reuse grouped prefill.

For short verification, attention and feed-forward projections write to separate symmetric buffers on supported H200 systems. A barrier precedes each multicast reduction. Triton reads the sum over NVLink, adds the residual and normalizes the next activation. Each barrier also protects readers of the alternating buffer. All steps run on one stream per rank. Other shapes use standard collectives.

## Decoding

The prompt is tokenized as received. The output budget is the minimum of `max_tokens`, 501 tokens and the remaining space in a 65,536-token context. For up to 2,048 input tokens with at least 32 output tokens available, the official draft proposes three tokens in succession. The target verifies the current token and the proposals in one causal pass. Each row emits the matching prefix and the following target prediction. Verified hidden states refresh the draft cache. Rejected positions are masked. Only the best score and token index from each vocabulary shard are exchanged for greedy tokens.

The two rows advance independently. A row may return its response and start a new request while the other remains active. Single-row graphs use disjoint views of target and draft KV storage. Short budgets or long prompts drain all active work before the regular decoder reuses this storage. Long inputs have a chunked path.

The first reasoning token is chosen by the model among five English words introducing a method or premise listed in `RELATIONS`. During speculation both models apply a fixed -4.00 logit adjustment to common first-person words and words used to narrate the task. The adjustment depends only on vocabulary spelling and applies to greedy reasoning tokens. The limit is 120 verification blocks and 481 reasoning tokens. A complete boxed integer can end the response early. An emitted end-of-thinking token switches to the integer section.

At block 60 an active row may try the integer section early. It keeps the prefix if all four syntax proposals match and the next target token is a digit group with conditional probability at least 0.960 after rounding to six decimals. Otherwise reasoning continues from the same committed state and the next causal pass overwrites the trial.

The integer section begins with a line break. The fast path proposes four syntax tokens and runs one causal target pass. It scores those positions and the next sign or digit group under the grammar. Only a matching prefix and the following target choice are committed. No digit is proposed by this syntax step. Later tokens are selected one at a time. After a full digit group, if only one position remains, its mask permits only closing tokens. Very short budgets allow direct integer generation.

Every returned token, including punctuation, comes from the current model scores under the decoding rules. The server decodes those tokens verbatim. It never inserts a reasoning delimiter, changes the prompt or completes a truncated answer. Request and context limits take priority. Device storage is overwritten or masked before reuse. No requests, completions or trajectories are logged.

## Attribution

Based on the official [iquest-inference-challenge](https://github.com/chenwenxiaolive/iquest-inference-challenge/tree/787987be5dc4574a933678248f1593da64085d33). See the [file mapping](ATTRIBUTION.md), [LICENSE](LICENSE) and [NOTICE](NOTICE) for provenance, including OpenRT.
