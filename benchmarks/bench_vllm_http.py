"""Measure local vLLM batch completions, including HTTP and response handling."""
import csv
import json
import random
import sys
from time import perf_counter
from urllib.request import Request, ProxyHandler, build_opener

client = build_opener(ProxyHandler({}))


def measure(batch, seed, count, length):
    rng = random.Random(seed)
    prompts = [[rng.randrange(100, 30000) for _ in range(length)] for _ in range(batch)]
    data = json.dumps(dict(model="Qwen/Qwen3.5-9B", prompt=prompts, max_tokens=count,
                           temperature=0.1, ignore_eos=True, detokenize=False)).encode()
    req = Request("http://localhost:18000/v1/completions", data,
                  {"Content-Type": "application/json"})
    start = perf_counter()
    with client.open(req, timeout=180) as response:
        result = json.load(response)
    elapsed = perf_counter() - start
    usage = result["usage"]
    assert len(result["choices"]) == batch
    assert usage["prompt_tokens"] == batch * length
    assert usage["completion_tokens"] == batch * count
    return elapsed, usage


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["batch", "trial", "input_seed", "prompt_tokens", "output_tokens",
                     "seconds", "output_tok_s", "cached_tokens"])
    for length, batch in ((128, 1), (128, 4), (2048, 1), (2048, 8), (8192, 1), (8192, 8)):
        for trial in range(4):
            seed = length * 100 + batch * 10 + trial
            elapsed, usage = measure(batch, seed, 128 if trial else 5, length)
            details = usage.get("prompt_tokens_details") or {}
            writer.writerow([batch, trial, seed, usage["prompt_tokens"], usage["completion_tokens"],
                             round(elapsed, 6), round(usage["completion_tokens"] / elapsed, 3),
                             details.get("cached_tokens", "")])
            sys.stdout.flush()
