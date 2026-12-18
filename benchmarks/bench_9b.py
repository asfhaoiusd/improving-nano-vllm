"""H100 离线吞吐测试。固定输入和输出长度，预热后取中位数。"""
import argparse
import os
import random
from statistics import mean, median
from time import perf_counter

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

from nanovllm_improving import LLM, SamplingParams


def measure(llm, prompts, count, *, report_gap=False):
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
    row = elapsed, first * 1000, tpot * 1000, count * len(prompts) / elapsed
    if report_gap:
        gap = max(b - a for ts in arrivals.values() for a, b in zip(ts, ts[1:]))
        return (*row, gap * 1000)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/workspace/models/Qwen3.5-9B")
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 128, 256, 512, 768, 1024])
    parser.add_argument("--input", type=int, default=128)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--case", nargs=2, type=int, action="append", metavar=("INPUT", "OUTPUT"),
                        help="可重复指定输入和输出长度，覆盖 --input 和 --output")
    parser.add_argument("--first-input", type=int, help="指定第一条请求的输入长度，测试长短混合批次")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--kv-cache-dtype", choices=["auto", "int8"], default="auto")
    parser.add_argument("--attention-backend", choices=["auto", "fa2", "fa3"], default="auto")
    parser.add_argument("--speculative", action="store_true", help="启用单步 MTP 投机解码")
    parser.add_argument("--mixed-prefill-tokens", type=int, default=4096,
                        help="有解码请求时每轮预填充 token 上限，0 表示只使用全局预算")
    args = parser.parse_args()
    cases = args.case or [(args.input, args.output)]
    if not (1 <= min(args.batches) <= max(args.batches) <= 1024 and args.trials > 0
            and all(n > 0 and k >= 2 for n, k in cases)):
        parser.error("批大小 1–1024，输入至少 1、输出至少 2，测试次数须为正")
    max_length = max(n + k for n, k in cases)
    if args.first_input is not None:
        if args.first_input < 1:
            parser.error("--first-input 必须为正")
        max_length = max(max_length, args.first_input + max(k for _, k in cases))
    if max_length > 4096:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(args.model)
        limit = getattr(config, "text_config", config).max_position_embeddings
        if max_length > limit:
            parser.error(f"输入和输出总长度超过模型上限 {limit}")
    torch.manual_seed(0)
    llm = LLM(args.model, mixed_prefill_tokens=args.mixed_prefill_tokens,
              speculative=args.speculative, attention_backend=args.attention_backend,
              kv_cache_dtype=args.kv_cache_dtype, enforce_eager=False, max_num_seqs=max(args.batches),
              max_num_batched_tokens=16384, max_model_len=max_length)
    capacity = llm.scheduler.max_num_seqs
    print("capacity", capacity, "max_length", max_length, "backend", llm.model_runner.backend)
    for length, count in cases:
        print("input", length, "output", count, "first_input", args.first_input or length, flush=True)
        print("requests trial seconds mean_ttft_ms mean_tpot_ms output_tok_s max_gap_ms peak_allocated_GiB")
        rng = random.Random(0)
        lengths = [args.first_input or length] + [length] * (max(args.batches) - 1)
        prompts = [[rng.randrange(100, 30000) for _ in range(n)] for n in lengths]
        for batch in args.batches:
            measure(llm, prompts[:batch], min(5, count))
            torch.cuda.reset_peak_memory_stats()
            results = []
            for i in range(args.trials):
                row = measure(llm, prompts[:batch], count, report_gap=True)
                results.append(row)
                print(batch, i + 1, *(round(x, 3) for x in row),
                      round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
            print(batch, "median", *(round(median(x), 3) for x in zip(*results)),
                  round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)

    print("Attention:", llm.model_runner.backend)
    if args.speculative:
        print("MTP accepted/proposed:", llm.scheduler.accepted, "/", llm.scheduler.proposed)


if __name__ == "__main__":
    main()
