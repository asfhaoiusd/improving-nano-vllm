"""INT8 paged KV. Cache layout [page, head, token, dim], FP32 scales per vector."""
import torch
import triton
import triton.language as tl


@triton.jit
def _store(K, V, KC, VC, KS, VS, Slots, H: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row // H)
    dest = (slot // PAGE * H + row % H) * PAGE + slot % PAGE
    d = tl.arange(0, D)
    k = tl.load(K + row * D + d).to(tl.float32)
    v = tl.load(V + row * D + d).to(tl.float32)
    ks = tl.maximum(tl.max(tl.abs(k), 0), 1e-10) / 127.
    vs = tl.maximum(tl.max(tl.abs(v), 0), 1e-10) / 127.
    tl.store(KS + dest, ks)
    tl.store(VS + dest, vs)
    tl.store(KC + dest * D + d, tl.extra.cuda.libdevice.rint(k / ks).to(tl.int8))
    tl.store(VC + dest * D + d, tl.extra.cuda.libdevice.rint(v / vs).to(tl.int8))


def store_int8(k, v, kc, vc, ks, vs, slots):
    n, h, d = k.shape
    _store[(n*h,)](k.contiguous(), v.contiguous(), kc, vc, ks, vs, slots, h, kc.size(2), d, num_warps=1)


@triton.jit
def _decode(Q, K, V, KS, VS, Tables, Lengths, Out, LSE,
            WIDTH: tl.constexpr, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
            PAGE: tl.constexpr, SPLITS: tl.constexpr, TILE: tl.constexpr):
    bh, part = tl.program_id(0), tl.program_id(1)
    b = bh // H
    length = tl.load(Lengths + b)
    tiles = tl.cdiv(length, TILE * SPLITS)
    start = part * tiles * TILE
    stop = tl.minimum(length, start + tiles * TILE)
    r = tl.arange(0, 16)
    d = tl.arange(0, D)
    q = tl.load(Q + (bh * G + r[:, None]) * D + d[None, :], r[:, None] < G, 0.)
    acc = tl.zeros((16, D), tl.float32)
    m = tl.full((16,), -float("inf"), tl.float32)
    z = tl.zeros((16,), tl.float32)
    for pos in range(start, stop, TILE):
        page = tl.load(Tables + b * WIDTH + pos // PAGE)
        t = tl.arange(0, TILE)
        index = (page * H + bh % H) * PAGE + pos % PAGE + t
        valid = pos + t < length
        ks = tl.load(KS + index, valid, 0.)
        vs = tl.load(VS + index, valid, 0.)
        offsets = index[:, None] * D + d[None, :]
        k = tl.load(K + offsets).to(q.dtype)
        v = tl.load(V + offsets).to(q.dtype)
        scores = tl.dot(q, tl.trans(k)) * (ks[None, :] * (1.4426950408889634 / tl.sqrt(float(D))))
        scores = tl.where(valid[None, :], scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, 1))
        alpha = tl.exp2(m - new_m)
        p = tl.exp2(scores - new_m[:, None])
        z = z * alpha + tl.sum(p, 1)
        acc = tl.dot((p * vs[None, :]).to(q.dtype), v, acc * alpha[:, None])
        m = new_m
    row = (bh * SPLITS + part) * G + r
    tl.store(Out + row[:, None] * D + d[None, :], acc / tl.maximum(z[:, None], 1.), r[:, None] < G)
    if SPLITS > 1:
        tl.store(LSE + row, m + tl.log2(z), r < G)


@triton.jit
def _merge(Parts, LSE, Out, G: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr):
    i = tl.program_id(0)
    row = (i // G * SPLITS + tl.arange(0, SPLITS)) * G + i % G
    d = tl.arange(0, D)
    scores = tl.load(LSE + row)
    w = tl.exp2(scores - tl.max(scores, 0))
    x = tl.load(Parts + row[:, None] * D + d[None, :])
    tl.store(Out + i * D + d, tl.sum(x * w[:, None], 0) / tl.sum(w, 0))


def decode_int8(q, kc, vc, ks, vs, tables, lengths):
    b, heads, dim = q.shape
    _, h, page, _ = kc.shape
    group = heads // h
    width = tables.size(1)
    splits = 1 if b*h >= 128 else min(32, triton.next_power_of_2(triton.cdiv(256, b*h)),
                                        triton.next_power_of_2(width * page // 64))
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    parts, lse = out, None
    if splits > 1:
        lse = torch.empty((b*h, splits, group), device=q.device, dtype=torch.float32)
        parts = torch.empty((*lse.shape, dim), device=q.device, dtype=torch.float32)
    _decode[(b*h, splits)](q.contiguous(), kc, vc, ks, vs, tables, lengths, parts, lse,
                            width, h, group, dim, page, splits, 64, num_warps=4 if b*h < 512 else 2, num_stages=2)
    if splits > 1:
        _merge[(b*heads,)](parts, lse, out, group, dim, splits)
    return out.view(b, -1)


@triton.jit
def _unpack(K, V, KS, VS, Tables, Cu, KOut, VOut,
            WIDTH: tl.constexpr, H: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr):
    b, t = tl.program_id(0), tl.program_id(1)
    first = tl.load(Cu + b)
    if first + t >= tl.load(Cu + b + 1):
        return
    page = tl.load(Tables + b * WIDTH + t // PAGE)
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    row = (page * H + h) * PAGE + t % PAGE
    src = row[:, None] * D + d[None, :]
    dst = ((first + t) * H + h[:, None]) * D + d[None, :]
    tl.store(KOut + dst, tl.load(K + src).to(tl.float32) * tl.load(KS + row)[:, None])
    tl.store(VOut + dst, tl.load(V + src).to(tl.float32) * tl.load(VS + row)[:, None])


def unpack_prefill(kc, vc, ks, vs, ctx, dtype):
    # 只有分块续算需要展开本轮请求的历史，decode 始终直接读量化页。
    total = sum(s.num_cached_tokens + s.num_scheduled_tokens for s in ctx.seqs)
    _, h, page, d = kc.shape
    k = torch.empty((total, h, d), dtype=dtype, device=kc.device)
    v = torch.empty_like(k)
    _unpack[(len(ctx.seqs), ctx.max_seqlen_k)](
        kc, vc, ks, vs, ctx.block_tables, ctx.cu_seqlens_k, k, v,
        ctx.block_tables.size(1), h, page, d,
    )
    return k, v
