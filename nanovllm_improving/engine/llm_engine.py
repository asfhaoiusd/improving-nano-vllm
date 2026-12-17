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

    def _step_events(self):
        prefill_seqs, decode_seqs = self.scheduler.schedule()
        outputs = []
        prefill_tokens = sum(s.num_scheduled_tokens for s in prefill_seqs)
        decode_tokens = 0
        prefill_time = decode_time = 0
        # 先交付已生成的 token，再运行可能耗时较长的预填充。
        for seqs, is_prefill in ((decode_seqs, False), (prefill_seqs, True)):
            if not seqs:
                continue
            start = perf_counter()
            lengths = list(map(len, seqs))
            if is_prefill:
                results = self.model_runner.call("run", seqs, True)
            else:
                budget = self.scheduler.max_num_batched_tokens - prefill_tokens
                results = self.model_runner.call("run", seqs, False, 2 * len(seqs) <= budget)
                self.scheduler.proposed += self.model_runner.proposed
            self.scheduler.postprocess(seqs, results, is_prefill)
            if is_prefill:
                prefill_time = perf_counter() - start
            else:
                decode_time = perf_counter() - start
                decode_tokens = sum(map(len, seqs)) - sum(lengths)
            for seq, previous in zip(seqs, lengths):
                if seq.is_finished:
                    outputs.append((seq.seq_id, seq.completion_token_ids))
                for token_id in seq.token_ids[previous:]:
                    yield seq.seq_id, token_id
        yield "stats", (outputs, prefill_tokens, decode_tokens, prefill_time, decode_time)

    def step(self):
        for kind, result in self._step_events():
            if kind == "stats":
                return result

    def stream(self, prompts, sampling_params):
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, params in zip(prompts, sampling_params):
            self.add_sequence(prompt, params)
        while not self.is_finished():
            for kind, result in self._step_events():
                yield kind, result
                if kind == "stats":
                    for seq_id, _ in result[0]:
                        self.seqs.pop(seq_id, None)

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
    
    
