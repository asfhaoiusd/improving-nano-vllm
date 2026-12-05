from nanovllm_improving.engine.scheduler import Scheduler
from nanovllm_improving.engine.sequence import Sequence, SequenceStatus
from nanovllm_improving.sampling_params import SamplingParams


class _Cfg:
    max_num_seqs = 8
    max_num_batched_tokens = 8
    eos = -1           
    kvcache_block_size = 256
    num_kvcache_blocks = 8


def running(scheduler, n_tokens):
    seq = Sequence([1] * n_tokens, SamplingParams(max_tokens=8))
    cached = scheduler.block_manager.can_allocate(seq)
    assert cached != -1
    scheduler.block_manager.allocate(seq, cached)
    seq.num_cached_tokens = seq.num_tokens
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    scheduler.running.append(seq)
    return seq


def main():
    Sequence.block_size = 256
    scheduler = Scheduler(_Cfg())
    a = running(scheduler, 10)
    b = running(scheduler, 20)
    c = Sequence([3] * 12, SamplingParams(max_tokens=4))
    scheduler.add(c)
    prefill_seqs, decode_seqs = scheduler.schedule()
    assert [seq.seq_id for seq in decode_seqs] == [a.seq_id, b.seq_id]
    assert all(seq.num_scheduled_tokens == 1 for seq in decode_seqs)
    assert prefill_seqs == [c] and c.num_scheduled_tokens == 6
    assert c in scheduler.waiting
    print("schedule check ok")


if __name__ == "__main__":
    main()