"""采集单卡、固定批量、无投机解码的稳定生成阶段。"""
import argparse
import random
from pathlib import Path

import torch
from torch.profiler import record_function

from .capture import capture


def label(obj, method, name):
    original = getattr(obj, method)

    def wrapped(*args, **kwargs):
        with record_function(name):
            return original(*args, **kwargs)

    setattr(obj, method, wrapped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="本地 Qwen3.5 权重目录")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--eager", action="store_true", help="关闭 CUDA Graph，观察算子调用")
    args = parser.parse_args()
    if not 1 <= args.batch <= 128:
        parser.error("batch 取 1 到 128")
    if not (args.model / "config.json").is_file() or not any(args.model.glob("*.safetensors")):
        parser.error("请提供包含 config.json 和 safetensors 的本地模型目录")
    if not torch.cuda.is_available():
        parser.error("真实 Decode 需要 CUDA")
    free, total = torch.cuda.mem_get_info()
    if free < total * 0.9:
        parser.error("当前空闲显存低于 90%，请在空闲 GPU 上采集，避免其他任务干扰")

    from nanovllm_improving import LLM, SamplingParams
    torch.manual_seed(0)
    rng = random.Random(0)
    llm = LLM(str(args.model), max_num_seqs=args.batch, max_model_len=512,
              max_num_batched_tokens=16384, enforce_eager=args.eager)
    if llm.scheduler.max_num_seqs < args.batch:
        raise RuntimeError("显存预算不足，请降低 batch")
    params = SamplingParams(temperature=0.1, max_tokens=64, ignore_eos=True)
    for _ in range(args.batch):
        llm.add_sequence([rng.randrange(100, 30000) for _ in range(128)], params)
    _, pre, dec, *_ = llm.step()
    assert pre == args.batch * 128 and dec == 0

    def step():
        _, pre, dec, *_ = llm.step()
        assert pre == 0 and dec == args.batch, "采集窗口混入了 Prefill 或批量发生变化"

    runner = llm.model_runner

    def mark():
        for method in ("schedule", "postprocess"):
            label(llm.scheduler, method, method)
        for method in ("prepare_decode", "prepare_sample", "run_model"):
            label(runner, method, method)
        label(runner.sampler, "forward", "sampling")

    mode = "eager" if args.eager else "graph"
    print("模型", args.model.resolve(), "注意力后端", runner.backend)
    capture(f"decode-{runner.backend}-b{args.batch}-{mode}", step, cuda=True, mark=mark)


if __name__ == "__main__":
    main()
