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
    # 首个 token 为 EOS 时，即使候选命中也不能再发出 bonus。
    scheduler.eos = 42
    scheduler.postprocess(decode_seqs, [[42, 7, 9], [4, 5, 6]], False)
    assert a.is_finished and a.completion_token_ids == [42]
    assert b.completion_token_ids == [4, 5] and b.draft_token == 6
    assert scheduler.accepted == 1
    # 纯预填充使用全局预算，遇到长请求先交付前面的短请求。
    scheduler = Scheduler(_Cfg())
    scheduler.mixed_prefill_tokens = 3
    short = Sequence([1, 2])
    long = Sequence([3] * 6)
    scheduler.add(short)
    scheduler.add(long)
    assert scheduler.schedule() == ([short], [])
    scheduler.postprocess([short], [5], True)
    assert scheduler.schedule() == ([long], [short])
    assert long.num_scheduled_tokens == 3
    scheduler.postprocess([short], [6], False)
    scheduler.postprocess([long], [None], True)
    assert long.num_cached_tokens == 3 and not long.completion_token_ids
    assert scheduler.schedule() == ([long], [short])
    scheduler.postprocess([long], [7], True)
    assert long.completion_token_ids == [7]
    for cap, expected in [(0, 7), (3, 3)]:
        scheduler = Scheduler(_Cfg())
        scheduler.mixed_prefill_tokens = cap
        running(scheduler, 2)
        seq = Sequence([1] * 12)
        scheduler.add(seq)
        scheduler.schedule()
        assert seq.num_scheduled_tokens == expected
    print("schedule check ok")


if __name__ == "__main__":
    main()
