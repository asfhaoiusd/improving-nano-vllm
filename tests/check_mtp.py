"""H100 上对照逐步解码和 MTP，覆盖跨页、分块 prefill、换批与强制拒绝。"""
import argparse
from nanovllm_improving import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/workspace/models/Qwen3.5-9B")
    parser.add_argument("--kv-cache-dtype", choices=["auto", "int8"], default="auto")
    args = parser.parse_args()
    llm = LLM(args.model, speculative=True, max_model_len=512, max_num_seqs=2,
              max_num_batched_tokens=256, kv_cache_dtype=args.kv_cache_dtype)
    prompt = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": "从1数到100，用逗号分隔。"}],
        tokenize=True, enable_thinking=False, add_generation_prompt=True, return_dict=False)
    runner = llm.model_runner
    original = runner.run

    def generate(mode):
        def run(seqs, is_prefill, allow_verify=True):
            if mode == "reject" and not is_prefill:
                for seq in seqs:
                    seq.draft_token = 0
            return original(seqs, is_prefill, allow_verify and mode != "single")

        runner.run = run
        llm.scheduler.accepted = llm.scheduler.proposed = 0
        inputs = [[123] * (length - len(prompt)) + prompt for length in (254, 258)]
        params = [SamplingParams(temperature=1e-5, max_tokens=n, ignore_eos=True) for n in (33, 12)]
        outputs = llm.generate(inputs, params, use_tqdm=False)
        ids = [row["token_ids"] for row in outputs]
        assert list(map(len, ids)) == [33, 12]
        print(mode, llm.scheduler.accepted, "/", llm.scheduler.proposed)
        return ids

    reference = generate("single")
    assert generate("reject") == reference
    assert llm.scheduler.proposed and not llm.scheduler.accepted
    assert generate("mtp") == reference
    assert llm.scheduler.accepted
    print("MTP check ok")


if __name__ == "__main__":
    main()
