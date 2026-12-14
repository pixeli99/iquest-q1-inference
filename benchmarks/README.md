# Reproducing the two-request benchmark

[中文概览](../README.md) · [English overview](../README.en.md) · [Server setup](../RUN.md)

These four development sets contain 710 distinct, self-authored math questions. All answers are integers. The generators use only the Python standard library. No competition questions, answer keys or grading services are needed.

## Inspect offline

Use Python 3.12 from the repository root.

```sh
python3 -m benchmarks.run
python3 -m unittest tests.test_setup tests.test_benchmark tests.test_composed tests.test_challenge
```

The first command checks [four SHA-256 digests](data.py) and prints group sizes. Each digest covers the UTF-8 JSON array of category, question and reference integer in the original order. The mixed groups draw from five generators. [Selection indices](selection.json) preserve earlier de-duplication decisions. The two composed groups use [multi-step generators](composed.py). To inspect one question and its reference locally, run the following.

```sh
python3 -c 'from benchmarks.data import suites; print(suites()["mixed-140"][0])'
```

## Request

The server accepts a **formatted text prompt**. It expects the caller to provide the chat template. With a [local server](../RUN.md#launch) running and no `API_KEY` set, this example makes a single request.

```sh
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "model": "IQuest-Q1",
  "prompt": "<|iquest_user|>What is 23 times 17?\n\nPut your final answer as a single integer in \\boxed{}.<|iquest_end|><|iquest_assistant|><think>",
  "max_tokens": 32768
}
JSON
```

Read `choices[0].text` in the JSON response. When a server uses `API_KEY`, put the same variable in the benchmark process environment. The [client](run.py) sends the question without the category or reference answer. It only connects to `127.0.0.1:8000`.

## Measure

Wait for HTTP 200 on `GET /health`. Start with two questions, then run all suites.

```sh
python3 -m benchmarks.run --run --suite mixed-140 --limit 2
python3 -m benchmarks.run --run
```

- One eight-token warm-up request runs outside the measurement. Each suite starts a fresh timer with at most two requests in flight. The client replaces completed requests until it exhausts the group. Each measured request sets `max_tokens` to 32,768. The decoder also enforces its [own limits](../RUN.md#decoding).
- `valid` counts responses whose last `\boxed` marker introduces one signed or unsigned decimal integer in braces. Whitespace around the number is allowed. A broken final box invalidates earlier boxes. `correct` counts matches to the reference integer. The client exits unsuccessfully on invalid output or an HTTP failure.
- `ms_per_pair` is 2,000 times the wall-clock seconds divided by question count. It includes loopback HTTP, scheduling and the last unfinished request. The total uses the sum of the four durations and all 710 questions. This is a throughput metric. `p95_ms` describes individual HTTP latency within each group.
- `--limit N` uses the first N examples **per selected group**. Subset hashes are printed after checking all full-group hashes. Only the full ordered groups correspond to the measurements below.

## First-token comparison

The two historical builds differed in one inference constant. For the seven-word run, change the `RELATIONS` line in a separate copy of [starter/policy.py](../starter/policy.py) and restart the server. For the five-word run, use the repository unchanged. Keep the snapshot, hardware, launch flags, group order and request concurrency fixed.

```python
# Seven-word comparison
RELATIONS = ("Since", "By", "Because", "As", "From", "Given", "Using")

# Five-word submission
RELATIONS = ("By", "Using", "Applying", "From", "According")
```

| Suite | Seven words correct | Five words correct | Seven words ms/pair | Five words ms/pair |
| --- | ---: | ---: | ---: | ---: |
| mixed-140 | 125 / 140 | 119 / 140 | 482.59 | 414.64 |
| mixed-240 | 208 / 240 | 216 / 240 | 509.74 | 447.05 |
| composed-150 | 71 / 150 | 79 / 150 | 746.33 | 706.93 |
| composed-180 | 86 / 180 | 95 / 180 | 722.16 | 689.42 |
| **Combined** | **490 / 710** | **509 / 710** | **608.22** | **557.01** |

Both runs returned 710 parseable integers. The five-word version used 8.42% less time per pair and gained 19 correct answers overall, with six fewer on the first group. The first token changes the subsequent reasoning path, including how long the model spends before reaching an answer. The measurements do not isolate kernel throughput.

These are single development runs on eight H200 GPUs. We used the results to choose the policy. The public client reproduces the workload, request format and timing method. It is independent of the contest evaluator. Refill timing can change batch composition, floating-point results and generated tokens. Repeat runs and report variation when comparing new configurations.
