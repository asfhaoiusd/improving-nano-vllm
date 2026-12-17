import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm_improving.config import Config
from nanovllm_improving.sampling_params import SamplingParams
from nanovllm_improving.engine.sequence import Sequence
from nanovllm_improving.engine.scheduler import Scheduler
from nanovllm_improving.engine.model_runner import ModelRunner

class LLMEngine:
    def __init__(self, model, **kwargs):
          #提取Config中的字段， 过滤config中可能没有的数据
          config_fields = {field.name for field in fields(Config)}
          config_kwargs = {k:v for k, v in kwargs.items() if k in config_fields}  
          config = Config(model, **config_kwargs)
          Sequence.block_size = config.kvcache_block_size
          self.seqs = {}
          self.ps = []
          self.events = []
          ctx = mp.get_context("spawn")
          for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target = ModelRunner, args = (config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
          self.model_runner = ModelRunner(config, 0, self.events)
          self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast = True)
          config.eos = self.tokenizer.eos_token_id
          self.scheduler = Scheduler(config)
          #把 exit 登记成「Python 进程要退出时自动调用」。不用在 generate 结束后手动写。
          atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        #等每个子进程结束
        for p in self.ps:
            p.join()

    def add_sequence(self, prompt:str |list[int], sampling_params:SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        self.seqs[seq.seq_id] = seq
        return seq.seq_id

    def is_finished(self):
        return self.scheduler.is_finished()
    
    # def step(self):
    #     seqs, is_prefill = self.scheduelr.schedule()
    #     num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
    #     token_ids = self.model_runner.call("run", seqs, is_prefill)
    #     self.scheduler.postprocess(seqs, token_ids, is_prefill)
    #     outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seps.is_finished]
    #     return outputs, num_tokens

    def step(self):
        prefill_seqs, decode_seqs = self.scheduler.schedule()
        outputs = []
        prefill_tokens = decode_tokens = 0
        prefill_time = decode_time = 0
        if decode_seqs:
            t = perf_counter()
            token_ids = self.model_runner.call("run", decode_seqs, False)
            self.scheduler.postprocess(decode_seqs, token_ids, False)
            decode_time = perf_counter() - t
            decode_tokens = len(decode_seqs)
            outputs.extend(
                (seq.seq_id, seq.completion_token_ids)
                for seq in decode_seqs if seq.is_finished
            )

        if prefill_seqs:
            prefill_tokens = sum(seq.num_scheduled_tokens for seq in prefill_seqs)
            t = perf_counter()
            token_ids = self.model_runner.call("run", prefill_seqs, True)
            self.scheduler.postprocess(prefill_seqs, token_ids, True)
            prefill_time = perf_counter() - t
            outputs.extend(
                (seq.seq_id, seq.completion_token_ids)
                for seq in prefill_seqs if seq.is_finished
            )
        return outputs, prefill_tokens, decode_tokens, prefill_time, decode_time

    #流式生成
    def stream(self, prompts, sampling_params):
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        seqs = [self.seqs[self.add_sequence(prompt, sq)] for prompt, sq in zip(prompts, sampling_params)]
        seen = {seq.seq_id: 0 for seq in seqs}
        while not self.is_finished():
            stats = self.step()
            for seq in seqs:
                new_ids = seq.token_ids[seq.num_prompt_tokens + seen[seq.seq_id]:]
                seen[seq.seq_id] = seq.num_completion_tokens
                for token_id in new_ids:
                    yield seq.seq_id, token_id
            yield "stats", stats
            for seq_id, _ in stats[0]:
                self.seqs.pop(seq_id, None)
            seqs = [seq for seq in seqs if not seq.is_finished]

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        collected = {}
        finished = set()
        prefill_throughput = decode_throughput = 0
        for item in self.stream(prompts, sampling_params):
            if item[0] == "stats":
                _, prefill_tokens, decode_tokens, prefill_time, decode_time = item[1]
                if prefill_tokens and prefill_time > 0:
                    prefill_throughput = prefill_tokens / prefill_time
                if decode_tokens and decode_time > 0:
                    decode_throughput = decode_tokens / decode_time
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
                continue
            seq_id, token_id = item
            collected.setdefault(seq_id, []).append(token_id)
            if seq_id not in finished and self.seqs[seq_id].is_finished:
                finished.add(seq_id)
                pbar.update(1)
        pbar.close()
        return [
            {"text": self.tokenizer.decode(collected[seq_id]), "token_ids": collected[seq_id]}
            for seq_id in sorted(collected)
        ]
    
    
