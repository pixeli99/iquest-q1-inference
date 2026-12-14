# IQuest-Q1 Inference

[简体中文](README.md) · [Run guide](RUN.md) · [Benchmarks](benchmarks/README.md) · [Attribution](ATTRIBUTION.md)

This is our implementation for the [IQuest-Q1 inference challenge](https://github.com/chenwenxiaolive/iquest-inference-challenge/tree/787987be5dc4574a933678248f1593da64085d33). It serves **two concurrent math requests** on a single eight-GPU H200 node. In the live evaluation on December 13, 2026 it solved **1,386 problems in 600 seconds**. The last correct answer arrived at 599.904 seconds. The organizers handle code review and the isolated rerun separately. This repository contains no model weights, contest questions or grading infrastructure.

## Why two slots matter

One problem can take hundreds of tokens longer than its neighbor. Waiting for the slower answer at the end of each batch leaves a GPU batch slot empty. The [scheduler](starter/scheduler.py) gives each slot separate target and draft KV views. Here is one possible sequence.

| Step | Slot 0 | Slot 1 | Client |
| --- | --- | --- | --- |
| 1 | Prefill A | Prefill B | Send A and B together |
| 2 | Accept three proposals and a target token | Reject the first proposal and take one target token | Both requests stay in flight |
| 3 | Finish A and release the slot | Keep B's state | Receive A and send C |
| 4 | Prefill C | Hold the cache and position for B | Wait for B and C |
| 5 | Verify C | Resume B | Receive whichever finishes first |

- **Speculation.** The official recursive MTP model proposes three tokens. The [target pass](starter/pipeline.py) accepts the matching prefix and one target prediction. [Single-slot graphs](starter/rows.py) let a new request use the free slot without overwriting the other cache. Short budgets and long inputs use the regular decoder.
- **Expert weights.** [Gate and up projections](starter/sixgate.py) use signed six-bit groups of 1,024 columns. The [down projection](starter/sixdown.py) uses one scale per row. Four coefficients fit in three bytes. Short verification uses DP4A. Grouped prefill reuses the gate and up weights with an INT8 down projection. Regular single steps use BF16 experts.
- **Communication.** On supported NVLink systems the [reduction kernel](starter/multicast.py) alternates between two symmetric buffers and fuses the cross-rank sum with the residual and normalization.
- **Integer answers.** The [policy](starter/policy.py) constrains the first reasoning token, adjusts narration logits and can try the integer grammar at block 60. The target scores every emitted token. See the [decoding rules](RUN.md#decoding) for the exact limits and fallback behavior.

We tuned this policy for boxed integer answers. Long padded prompts can produce incorrect answers, and single- and dual-slot decoding can yield different results.

## Try the workload without weights

Run from the repository root. The first command generates and fingerprints 710 original questions with the Python standard library. CPU tests also use PyTorch, Triton, tokenizers and safetensors.

```sh
python3 -m benchmarks.run
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python3 -m unittest discover -s tests -v
```

## Run inference

We tested on Linux with eight H200s, Python 3.12, NVIDIA's 26.11 PyTorch build and Triton 3.9. The server requires NCCL, `torch._grouped_mm` and CUDA Graphs. Prepare the [BF16 snapshot](https://huggingface.co/IQuestLab/IQuest-Q1/tree/5c21b0630586ef77d38cff1094b8cf37a417fcd8), including the matching `mtp/` directory. Startup converts weights, compiles kernels and captures graphs.

```sh
export MODEL=/path/to/IQuest-Q1
python3 tools/check_setup.py --model "$MODEL"
./start.sh --model "$MODEL" --host 127.0.0.1
```

From another terminal, wait for HTTP 200 on `/health`, then try two problems or all four suites.

```sh
curl -fsS http://127.0.0.1:8000/health
python3 -m benchmarks.run --run --suite mixed-140 --limit 2
python3 -m benchmarks.run --run
```

The [completions endpoint](benchmarks/README.md#request) expects a preformatted string. Keep the loopback flag for a local run. Omitting it binds all interfaces. Both endpoints permit unauthenticated requests unless you set `API_KEY`. The benchmark client reads the same variable.

## What changed with the first token?

We compared two initial word sets with continuous refill. All other inference code stayed fixed.

| Initial choices | Correct | Valid integers | Mean time per pair |
| --- | ---: | ---: | ---: |
| Seven words | 490 / 710 | 710 / 710 | 608.22 ms |
| Five words, as submitted | 509 / 710 | 710 / 710 | 557.01 ms |

The five-word version ran faster on all four suites, cutting mean time per pair by 8.42%. It solved 25 more problems across three suites and six fewer on `mixed-140`, a net gain of 19. [See the results by suite and reproduce the comparison.](benchmarks/README.md)

## License

[Apache-2.0](LICENSE), based on the official starter. See [NOTICE](NOTICE). Separate terms apply to the model, tokenizer and contest materials.
