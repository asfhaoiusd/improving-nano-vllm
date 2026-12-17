import argparse

from nanovllm_improving import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompts", nargs="*", default=["中国的首都是哪里？请只回答城市名。"])
    parser.add_argument("--model", default="/workspace/models/Qwen3.5-9B")
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.max_tokens < 4096:
        parser.error("--max-tokens must be between 1 and 4095")
    llm = LLM(args.model, enforce_eager=True, tensor_parallel_size=1,
              max_num_seqs=4, max_num_batched_tokens=512, max_model_len=4096)
    inputs = [
        llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        for prompt in args.prompts
    ]
    if any(len(ids) + args.max_tokens > 4096 for ids in inputs):
        parser.error("输入和输出合计不能超过 4096 tokens")
    params = SamplingParams(temperature=0.1, max_tokens=args.max_tokens)
    for prompt, result in zip(args.prompts, llm.generate(inputs, params, use_tqdm=False)):
        print(prompt)
        print(llm.tokenizer.decode(result["token_ids"], skip_special_tokens=True))


if __name__ == "__main__":
    main()
