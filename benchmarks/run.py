"""Inspect a reproducible synthetic workload or run it on a local IQuest server."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import http.client
import json
import os
import re
from time import perf_counter

from .data import DIGESTS, fingerprint, suites


def extract(text):
    """Score the last integer box. A broken final box invalidates earlier boxes."""
    marker = text.rfind(r"\boxed")
    if marker < 0:
        return None
    match = re.match(r"\\boxed\{([^{}]{0,2048})\}", text[marker:])
    if match:
        value = match.group(1).strip()
        if re.fullmatch(r"[+-]?[0-9]+", value):
            return int(value)
    return None


def prompt(question):
    return (
        "<|iquest_user|>"
        + question
        + "\n\nPut your final answer as a single integer in \\boxed{}."
        + "<|iquest_end|><|iquest_assistant|><think>"
    )


def send(question, budget, *, port=8000):
    """Connect directly to loopback, without redirects or HTTP proxies."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    body = json.dumps({"model": "IQuest-Q1", "prompt": prompt(question), "max_tokens": budget})
    headers = {"Content-Type": "application/json"}
    if os.environ.get("API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["API_KEY"]
    start = perf_counter()
    try:
        conn.request("POST", "/v1/completions", body, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local inference returned HTTP {response.status}")
        payload = response.read(2_000_001)
        if len(payload) > 2_000_000:
            raise ValueError("Response too large")
        choices = json.loads(payload)["choices"]
        if len(choices) != 1 or not isinstance(choices[0]["text"], str):
            raise ValueError("Expected one text completion")
        return 1000 * (perf_counter() - start), choices[0]["text"]
    finally:
        conn.close()


def measure(rows, request=send):
    """Keep up to two requests active. Answers remain on the client."""
    iterator = iter(rows)
    pending = {}
    correct = valid = 0
    latencies = []
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            while len(pending) < 2:
                try:
                    _, question, expected = next(iterator)
                except StopIteration:
                    break
                future = pool.submit(request, question, 32768)
                pending[future] = expected
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                expected = pending.pop(future)
                milliseconds, text = future.result()
                guess = extract(text)
                correct += int(guess == expected)
                valid += int(guess is not None)
                latencies.append(milliseconds)
    elapsed = perf_counter() - start
    n = len(latencies)
    if not n:
        raise ValueError("Empty workload")
    return {
        "questions": n,
        "valid": valid,
        "correct": correct,
        "elapsed_seconds": elapsed,
        "ms_per_pair": round(2000 * elapsed / n, 2),
        "p95_ms": round(sorted(latencies)[int(0.95 * n)], 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(DIGESTS), help="Default: all four groups")
    parser.add_argument("--limit", type=int, help="Use only the first N questions per group")
    parser.add_argument(
        "--run", action="store_true", help="Send to 127.0.0.1:8000 after verification"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    available = suites()
    selected = [args.suite] if args.suite else list(DIGESTS)
    for name in selected:
        rows = available[name][: args.limit]
        print(f"{name}: {len(rows)} questions, SHA-256 {fingerprint(rows)}", flush=True)
    if not args.run:
        return
    # Warm the service outside the measured interval.
    send("What is one plus one?", 8)
    results = []
    for name in selected:
        result = measure(available[name][: args.limit])
        results.append(result)
        print(json.dumps({"suite": name, **result}), flush=True)
    totals = {
        key: sum(r[key] for r in results)
        for key in ("questions", "valid", "correct", "elapsed_seconds")
    }
    totals["ms_per_pair"] = round(2000 * totals["elapsed_seconds"] / totals["questions"], 2)
    print(json.dumps({"suite": "total", **totals}))
    if totals["valid"] != totals["questions"]:
        raise SystemExit("Some responses did not contain a valid integer box.")


if __name__ == "__main__":
    main()
