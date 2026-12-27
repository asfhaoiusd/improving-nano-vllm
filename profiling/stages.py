"""Profile one homogeneous batch, from request admission through final output."""
import argparse
import csv
import random
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function


@contextmanager
def annotate(engine, phase):
    from nanovllm_improving.models import qwen3_5

    with ExitStack() as stack:
        def mark(obj, method, label=None):
            original = getattr(obj, method)

            def wrapped(*args, **kwargs):
                with record_function(f"{phase()}/{label or method}"):
                    return original(*args, **kwargs)

            stack.enter_context(patch.object(obj, method, wrapped))

        runner = engine.model_runner
        mark(engine, "add_sequence")
        if hasattr(engine, "tokenizer"):
            mark(engine.tokenizer, "encode", "tokenize")
            mark(engine.tokenizer, "decode", "detokenize")
        for method in ("schedule", "postprocess"):
            mark(engine.scheduler, method)
        for method in ("allocate", "may_append", "hash_blocks", "deallocate"):
            mark(engine.scheduler.block_manager, method, "kv." + method)
        for method in ("run", "prepare_prefill", "prepare_decode", "prepare_sample",
                       "run_model", "read_tokens"):
            mark(runner, method)
        for layer in runner.linear_layers:
            mark(layer, "bind_decode_state")
        mark(runner.sampler, "forward", "sampling")
        mark(runner.model, "compute_logits", "lm_head")
        text = runner.model.model.language_model
        mark(text.embed_tokens, "forward", "embedding")
        mark(text.rotary_emb, "forward", "rotary_embedding")
        for cls, label in ((qwen3_5.Qwen3_5Attention, "full_attention"),
                           (qwen3_5.Qwen3_5GatedDeltaNet, "deltanet"),
                           (qwen3_5.Qwen3_5MLP, "mlp"),
                           (qwen3_5.Qwen3_5RMSNorm, "rmsnorm"),
                           (qwen3_5.Qwen3_5RMSNormGated, "gated_norm")):
            mark(cls, "forward", label)
        for method in ("attention", "prefill_conv", "causal_conv1d_update", "gated_delta_rule"):
            mark(qwen3_5, method)
        yield


def run_batch(engine, prompts, params, length, trace=False):
    batch = len(prompts)
    phase = "input"
    region = record_function if trace else lambda _: nullcontext()
    with annotate(engine, lambda: phase) if trace else nullcontext():
        start = perf_counter()
        with region("input/total"):
            ids = [engine.add_sequence(prompt, params) for prompt in prompts]
        ready = perf_counter()
        phase = "prefill"
        with region("prefill/total"):
            outputs, pre, dec, *_ = engine.step()
            assert pre == length * batch and not dec and not outputs
        first = perf_counter()
        phase = "decode"
        for _ in range(params.max_tokens - 1):
            with region("decode/total"):
                outputs, pre, dec, *_ = engine.step()
                assert not pre and dec == batch
        last = perf_counter()
        phase = "output"
        with region("output/total"):
            assert engine.is_finished() and len(outputs) == batch
            for seq_id, tokens in outputs:
                assert len(tokens) == params.max_tokens
                if hasattr(engine, "tokenizer"):
                    engine.tokenizer.decode(tokens)
            for seq_id in ids:
                engine.seqs.pop(seq_id)
        end = perf_counter()
    return [(ready-start)*1000, (first-ready)*1000, (last-first)*1000/(params.max_tokens-1),
            (end-last)*1000, (end-start)*1000]


def operator_tables(prof):
    # 沿 CPU 调用树找所属阶段，避免按 GPU 时间戳误分异步任务。
    groups = defaultdict(lambda: defaultdict(list))
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CPU or event.is_user_annotation:
            continue
        parent = event.cpu_parent
        while parent is not None and parent.key not in ("prefill/total", "decode/total"):
            parent = parent.cpu_parent
        if parent is not None:
            groups[parent.key.split("/")[0]][event.key].append(event)
    for phase, ops in groups.items():
        rows = [(name, len(events), sum(e.self_cpu_time_total for e in events),
                 sum(e.self_device_time_total for e in events)) for name, events in ops.items()]
        for key, label in ((2, "CPU"), (3, "CUDA")):
            yield f"\n{phase} · Self {label} 前十（μs）"
            yield "calls     Self CPU    Self CUDA  operation"
            for name, count, cpu, gpu in sorted(rows, key=lambda row: -row[key])[:10]:
                if (cpu if key == 2 else gpu) > 0:
                    yield f"{count:5} {cpu:12.2f} {gpu:12.2f}  {name}"


def report(prof, folder, baseline):
    rows = []
    for event in prof.key_averages():
        if event.device_type != torch.autograd.DeviceType.CPU:
            continue
        phase, _, name = event.key.partition("/")
        if phase in ("input", "prefill", "decode", "output"):
            rows.append((phase, name, event.count, event.cpu_time_total,
                         event.self_cpu_time_total, event.device_time_total))
    with (folder / "stages.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["phase", "stage", "calls", "cpu_total_us", "cpu_self_us", "cuda_total_us"])
        writer.writerows(rows)
    lines = [baseline, "采集区间累计 μs（父行包含子行，不能相加）",
             f"{'phase':9} {'stage':24} {'calls':>6} {'CPU total':>12} {'CPU self':>12} {'CUDA total':>12}"]
    for phase, name, n, cpu, own, gpu in rows:
        lines.append(f"{phase:9} {name:24} {n:6} {cpu:12.2f} {own:12.2f} {gpu:12.2f}")
    print("\n".join(lines))
    lines.extend(operator_tables(prof))
    (folder / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    prof.export_chrome_trace(str(folder / "trace.json"))
    print("报告目录", folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiny", action="store_true", help="两层随机权重，直接执行")
    source.add_argument("--model", type=Path, help="本地模型目录")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--input", type=int, default=64)
    parser.add_argument("--output", type=int, default=5, help="含首 token")
    parser.add_argument("--prompt", help="真实模型文本，覆盖 --input")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch <= 128 or args.output < 2 or args.input < 1:
        parser.error("batch 1–128，输出至少 2，输入至少 1")
    if args.prompt is not None and args.tiny:
        parser.error("--prompt 需要 --model")
    if not torch.cuda.is_available():
        parser.error("需要 CUDA")
    from nanovllm_improving import LLM, SamplingParams
    torch.manual_seed(0)
    length = args.input
    if args.model:
        if not (args.model / "config.json").is_file() or not any(args.model.glob("*.safetensors")):
            parser.error("请提供完整本地模型目录")
        if args.prompt is not None:
            from transformers import AutoTokenizer
            length = len(AutoTokenizer.from_pretrained(str(args.model)).encode(args.prompt))
    if length < 1 or length * args.batch > 16384:
        parser.error("单轮练习要求每条输入非空，整批输入不超过 16384 token")
    context = length + args.output
    if args.tiny:
        from .tiny import build
        engine = build(args.batch, context)
    else:
        engine = LLM(str(args.model), max_num_seqs=args.batch, max_model_len=context,
                     max_num_batched_tokens=16384, enforce_eager=args.eager)
        if engine.scheduler.max_num_seqs < args.batch or engine.model_runner.config.max_model_len < context:
            parser.error("实际容量不足，请减少长度或批量")
    rng = random.Random(0)
    prompts = [args.prompt if args.prompt is not None else
               [rng.randrange(100, 4096 if args.tiny else 30000) for _ in range(length)]
               for _ in range(args.batch)]
    params = SamplingParams(temperature=0.1, max_tokens=args.output, ignore_eos=True)
    runner = engine.model_runner
    mode = "graph" if args.batch in runner.graphs else "eager"
    name = f"stages-{'tiny' if args.tiny else args.model.name}-{runner.backend}-{mode}-b{args.batch}-{length}x{args.output}"
    folder = Path(__file__).parent / "runs" / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir(parents=True)
    inputs = engine, prompts, params, length
    run_batch(*inputs)
    samples = [run_batch(*inputs) for _ in range(3)]
    labels = ("input", "prefill", "decode/step", "output", "batch")
    baseline = f"{name} | {torch.cuda.get_device_name()} | torch {torch.__version__}\n未采集三轮中位数 ms  "
    baseline += "  ".join(f"{key}={median(vals):.3f}" for key, vals in zip(labels, zip(*samples)))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run_batch(*inputs, trace=True)
        torch.cuda.synchronize()
    report(prof, folder, baseline)


if __name__ == "__main__":
    main()
