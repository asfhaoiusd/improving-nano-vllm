from collections import deque

from nanovllm_improving.config import Config
from nanovllm_improving.engine.sequence import Sequence, SequenceStatus
from nanovllm_improving.engine.block_manager import BlockManager

class Scheduler:
    def __init__(self, config:Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        layers = getattr(getattr(config, "hf_config", None), "layer_types", ())
        self.block_manager = BlockManager(config.num_kvcache_blocks, self.block_size,
                                          enable_prefix_cache="linear_attention" not in layers)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq:Sequence):
        self.waiting.append(seq)

    def preempt(self, seq:Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    # def schedule(self) -> tuple[List[Sequence], bool]:
    #     scheduled_seqs = []
    #     num_batched_tokens = 0

    #     # prefill
    #     while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
    #         seq = self.waiting[0]
    #         remaining = self.max_num_batched_tokens - num_batched_tokens
    #         if remaining == 0:
    #             break
    #         #判断是否是否分配
    #         if not seq.block_table:
    #             num_cached_blocks = self.block_manager.can_allocate(seq)
    #             if num_cached_block == -1:
    #                 break
    #             num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
    #         else:
    #             num_tokens = seq.num_tokens - num_cached_tokens

    #         if remaining < num_tokens and scheduled_seqs:
    #             break
    #         #开始分配
    #         if not seq.block_table:
    #             self.block_manager.allocate(seq, num_cached_blocks)
    #         seq.num_schedule_tokens = min(ramaining, num_tokens)
    #         num_batched_tokens += seq.num_schedule_tokens
    #         if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
    #             seq.status = SequenceStatus.RUNNING
    #             self.waiting.popleft()
    #             self.running.append()
    #         schedule_seq.append(seq)
        
    #     if scheduled_seqs:
    #         return scheduled_seqs, True

    #     #decode
    #     while self.running and len(scheduled_seqs) < self.max_num_seqs:
    #         seq = self.running[0]
    #         #若无空闲空间则将running序列踢出一条并使用preempt空出位置
    #         while not self.block_manager.can_append(seq):
    #             if self.running:
    #                 self.preempt(self.running.pop())
    #             else:
    #                 self.preempt(seq)
    #                 break
    #         else:
    #             seq.num_scheduled_tokens = 1
    #             seq.is_prefill = False
    #             self.block_manager.may_append(seq)
    #             scheduled_seqs.append(seq)

    #     assert scheduled_seqs
    #     self.running.extendleft(reversed(scheduled_seqs))
    #     return scheduled_seqs, False

    # update 连续批处理
    def schedule(self):
        prefill_seqs = []
        decode_seqs = []
        num_batch_tokens = 0

        #decode
        while self.running and len(decode_seqs) < self.max_num_seqs:
            if num_batch_tokens >= self.max_num_batched_tokens:
                break

            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break

            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                num_batch_tokens += 1
                self.block_manager.may_append(seq)
                decode_seqs.append(seq)

        if decode_seqs:
            #保持队列顺序
            self.running.extendleft(reversed(decode_seqs))

        #prefill
        # 限制首轮递推状态的临时分配，后续 decode 仍可使用全部并发槽。
        while (self.waiting and len(prefill_seqs) < 128
               and len(decode_seqs) + len(prefill_seqs) < self.max_num_seqs):
            seq = self.waiting[0]
            ramaining = self.max_num_batched_tokens - num_batch_tokens
            if ramaining == 0:
                break
            if not seq.block_table:
               num_cached_blocks = self.block_manager.can_allocate(seq)
               if num_cached_blocks == -1:
                  break
               num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            
            if ramaining < num_tokens and prefill_seqs:
                break
            
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)

            seq.num_scheduled_tokens = min(num_tokens, ramaining)
            num_batch_tokens += seq.num_scheduled_tokens
            #要算的和已有的加起来等于总数时
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            prefill_seqs.append(seq)

        return prefill_seqs, decode_seqs

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill:bool):
            for seq, token_id in zip(seqs, token_ids):
                self.block_manager.hash_blocks(seq)
                seq.num_cached_tokens += seq.num_scheduled_tokens
                seq.num_scheduled_tokens = 0
                if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                    continue
                seq.append_token(token_id)
                if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    self.running.remove(seq)
