"""H100 离线吞吐测试。固定输入和输出长度，预热后取中位数。"""
import argparse
import os
import random
from statistics import mean, median
from time import perf_counter

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

from nanovllm_improving import LLM, SamplingParams


def measure(llm, prompts, count):
    params = SamplingParams(temperature=0.1, max_tokens=count, ignore_eos=True)
    arrivals = {}
    torch.cuda.synchronize()
    start = perf_counter()
    for seq_id, _ in llm.stream(prompts, params):
        if seq_id != "stats":
            arrivals.setdefault(seq_id, []).append(perf_counter() - start)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert len(arrivals) == len(prompts)
    assert all(len(ts) == count for ts in arrivals.values())
    first = mean(ts[0] for ts in arrivals.values())
    tpot = mean((ts[-1] - ts[0]) / (count - 1) for ts in arrivals.values())
    return elapsed, first * 1000, tpot * 1000, count * len(prompts) / elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/workspace/models/Qwen3.5-9B")
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 128, 256, 512, 768, 1024])
    parser.add_argument("--input", type=int, default=128)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--kv-cache-dtype", choices=["auto", "int8"], default="auto")
    args = parser.parse_args()
    if not (1 <= min(args.batches) <= max(args.batches) <= 1024 and args.trials > 0
            and args.input > 0 and args.output >= 2 and args.input + args.output <= 4096):
        parser.error("批大小 1–1024，输入至少 1、输出至少 2，合计不超过 4096，测试次数须为正")
    torch.manual_seed(0)
    rng = random.Random(0)
    llm = LLM(args.model, kv_cache_dtype=args.kv_cache_dtype, enforce_eager=False, max_num_seqs=max(args.batches),
              max_num_batched_tokens=16384, max_model_len=args.input + args.output)
    capacity = llm.scheduler.max_num_seqs
    print("capacity", capacity, "input", args.input, "output", args.output)
    print("requests trial seconds mean_ttft_ms mean_tpot_ms output_tok_s peak_allocated_GiB")
    for batch in args.batches:
        prompts = [[rng.randrange(100, 30000) for _ in range(args.input)] for _ in range(batch)]
        measure(llm, prompts, min(5, args.output))
        torch.cuda.reset_peak_memory_stats()
        results = []
        for i in range(args.trials):
            row = measure(llm, prompts, args.output)
            results.append(row)
            print(batch, i + 1, *(round(x, 3) for x in row), round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        print(batch, "median", *(round(median(x), 3) for x in zip(*results)),
              round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)


if __name__ == "__main__":
    main()
