"""Measure client TTFT/TPOT and per-request vLLM phase durations on localhost."""
import csv
import json
import random
import sys
from statistics import mean
from time import perf_counter
from urllib.request import Request

from benchmarks.bench_vllm_http import client

BASE = "http://localhost:18000"
MODEL = "Qwen/Qwen3.5-9B"
PHASES = ("queue", "prefill", "decode")


def snapshot():
    counters = {}
    with client.open(BASE + "/metrics", timeout=10) as response:
        for line in response.read().decode().splitlines():
            if line.startswith("vllm:request_") and f'model_name="{MODEL}"' in line:
                key = line.split("{")[0]
                if key.endswith(("_sum", "_count")):
                    counters[key] = counters.get(key, 0) + float(line.split()[1])
    return counters


def measure(length, batch, count, seed):
    rng = random.Random(seed)
    prompts = [[rng.randrange(100, 30000) for _ in range(length)] for _ in range(batch)]
    data = json.dumps(dict(model=MODEL, prompt=prompts, max_tokens=count, temperature=0.1,
                           ignore_eos=True, stream=True, return_token_ids=True,
                           stream_options={"include_usage": True})).encode()
    req = Request(BASE + "/v1/completions", data, {"Content-Type": "application/json"})
    arrivals = [[] for _ in prompts]
    usage = {}
    before = snapshot()
    start = perf_counter()
    with client.open(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            elapsed = (perf_counter() - start) * 1000
            event = json.loads(line[6:])
            for item in event["choices"]:
                arrivals[item["index"]].extend([elapsed] * len(item["token_ids"] or []))
            usage = event.get("usage") or usage
    after = snapshot()
    assert usage["prompt_tokens"] == batch * length
    assert usage["completion_tokens"] == batch * count
    assert all(len(times) == count for times in arrivals)
    values = [mean(t[0] for t in arrivals), mean((t[-1]-t[0])/(count-1) for t in arrivals)]
    for phase in PHASES:
        prefix = f"vllm:request_{phase}_time_seconds_"
        for key in ("count", "sum"):
            diff = after[prefix + key] - before[prefix + key]
            if key == "count" and diff != batch:
                raise RuntimeError(f"Unexpected {phase} request count {diff}, retry when idle")
        values.append(diff * 1000 / batch)
    return [round(x, 4) for x in values]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["input_tokens", "output_tokens", "requests", "trial", "seed",
                     "ttft_ms", "tpot_ms", "queue_ms", "prefill_ms", "decode_ms"])
    for length in (2048, 8192):
        for batch in (1, 8):
            for trial in range(4):
                seed = 9000000 + length * 100 + batch * 10 + trial
                count = 128 if trial else 5
                writer.writerow([length, count, batch, trial, seed, *measure(length, batch, count, seed)])
                sys.stdout.flush()
