import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from transformers import AutoTokenizer
from nanovllm_improving import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompts", nargs="*")
    parser.add_argument("--prompts-file", type=Path, help="UTF-8 文本，每个非空行是一条请求")
    parser.add_argument("--model", default="/workspace/models/Qwen3.5-9B")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--eager", action="store_true", help="关闭 Decode CUDA Graph")
    parser.add_argument("--batch-size", type=int, default=768, help="最大并发，按显存和输入长度自动下调")
    parser.add_argument("--kv-cache-dtype", choices=["auto", "int8"], default="auto")
    parser.add_argument("--attention-backend", choices=["auto", "fa2", "fa3"], default="auto")
    parser.add_argument("--speculative", action="store_true", help="启用单步 MTP 投机解码")
    parser.add_argument("--mixed-prefill-tokens", type=int, default=4096,
                        help="有解码请求时每轮预填充 token 上限，0 表示只使用全局预算")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 1024:
        parser.error("--batch-size must be between 1 and 1024")
    if not 1 <= args.max_tokens < 4096:
        parser.error("--max-tokens must be between 1 and 4095")
    if args.prompts_file:
        lines = args.prompts_file.read_text(encoding="utf-8").splitlines()
        args.prompts.extend(line for line in lines if line.strip())
        if not args.prompts:
            parser.error("文件中没有有效请求")
    if not args.prompts:
        args.prompts = ["中国的首都是哪里？请只回答城市名。"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        for prompt in args.prompts
    ]
    max_length = max(map(len, inputs)) + args.max_tokens
    if max_length > 4096:
        parser.error("输入和输出合计不能超过 4096 tokens")
    capacity = min(args.batch_size, len(inputs))
    llm = LLM(args.model, mixed_prefill_tokens=args.mixed_prefill_tokens,
              speculative=args.speculative, attention_backend=args.attention_backend,
              kv_cache_dtype=args.kv_cache_dtype, enforce_eager=args.eager, tensor_parallel_size=1,
              max_num_seqs=capacity, max_num_batched_tokens=16384, max_model_len=max_length)
    print(f"请求数 {len(inputs)}，并发上限 {llm.scheduler.max_num_seqs}，上下文预算 {max_length} tokens")
    params = SamplingParams(temperature=0.1, max_tokens=args.max_tokens)
    for prompt, result in zip(args.prompts, llm.generate(inputs, params, use_tqdm=False)):
        print(prompt)
        print(llm.tokenizer.decode(result["token_ids"], skip_special_tokens=True))

    print("Attention:", llm.model_runner.backend)
    if args.speculative:
        print("MTP accepted/proposed:", llm.scheduler.accepted, "/", llm.scheduler.proposed)


if __name__ == "__main__":
    main()
