"""对比 H100 上 BF16 FlashAttention 和分页 INT8 解码，计时不含缓存写入。"""
from types import SimpleNamespace

import torch
import triton
from flash_attn import flash_attn_with_kvcache
from nanovllm_improving.kernel.quant_kv import store_int8, decode_int8, unpack_prefill


@torch.inference_mode()
def check_pages():
    # 续算第一条请求的第 257 个 token，第二条复用前面的物理页。
    lengths = [257, 17]
    ctx = SimpleNamespace(
        seqs=[SimpleNamespace(num_cached_tokens=256, num_scheduled_tokens=1),
              SimpleNamespace(num_cached_tokens=0, num_scheduled_tokens=17)],
        cu_seqlens_k=torch.tensor([0, 257, 274], dtype=torch.int32, device="cuda"),
        max_seqlen_k=max(lengths),
        block_tables=torch.tensor([[2, 0], [1, -1]], dtype=torch.int32, device="cuda"),
    )
    slots = torch.tensor([*range(512, 768), 0, *range(256, 273)], dtype=torch.int32, device="cuda")
    k, v = [torch.randn(sum(lengths), 4, 256, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k[256].zero_()
    v[257].zero_()
    kc, vc = [torch.empty(3, 4, 256, 256, device="cuda", dtype=torch.int8) for _ in range(2)]
    ks, vs = [torch.empty(3, 4, 256, device="cuda") for _ in range(2)]
    for part in (slice(256), slice(256, None)):
        store_int8(k[part], v[part], kc, vc, ks, vs, slots[part])
    restored = unpack_prefill(kc, vc, ks, vs, ctx, k.dtype)
    for src, dst in zip((k, v), restored):
        error = (src.float() - dst.float()).abs().amax(-1)
        assert torch.all(error <= src.float().abs().amax(-1) * 0.008)


@torch.inference_mode()
def check(batch, length):
    pages = triton.cdiv(length, 256)
    count = batch * pages
    shape = (count, 256, 4, 256)
    k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    q = torch.randn(batch, 16, 256, device="cuda", dtype=torch.bfloat16)
    tables = torch.randperm(count, device="cuda", dtype=torch.int32).view(batch, pages)
    lengths = torch.randint(max(1, length - 17), length + 1, (batch,), device="cuda", dtype=torch.int32)
    lengths[0] = length
    kc, vc = [torch.empty(count, 4, 256, 256, dtype=torch.int8, device="cuda") for _ in range(2)]
    ks, vs = [torch.empty(count, 4, 256, device="cuda") for _ in range(2)]
    slots = torch.arange(count * 256, device="cuda", dtype=torch.int32)
    store_int8(k.flatten(0, 1), v.flatten(0, 1), kc, vc, ks, vs, slots)

    def bf16():
        return flash_attn_with_kvcache(q[:, None], k, v, cache_seqlens=lengths,
                                       block_table=tables, causal=True).view(batch, -1)

    def int8():
        return decode_int8(q, kc, vc, ks, vs, tables, lengths)

    cosine = torch.nn.functional.cosine_similarity(bf16().float(), int8().float()).min().item()
    assert cosine > 0.999, cosine
    times = [triton.testing.do_bench(f, warmup=25, rep=150, return_mode="median") * 1000
             for f in (bf16, int8)]
    print(batch, length, *[round(t, 2) for t in times], round(times[0]/times[1], 2), round(cosine, 6))


if __name__ == "__main__":
    check_pages()
    torch.manual_seed(7)
    print("batch max_len bf16_us int8_us speedup min_cosine")
    for case in [(1, 1), (1, 257), (1, 4096), (8, 2048), (64, 256), (64, 2048), (128, 4096)]:
        check(*case)
