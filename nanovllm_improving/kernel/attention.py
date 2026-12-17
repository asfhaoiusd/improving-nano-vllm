import torch
from .quant_kv import decode_int8, store_int8, unpack_prefill
from torch.nn.functional import scaled_dot_product_attention

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
except ImportError:
    flash_attn_varlen_func = None


def select_backend(name):
    if name not in ("auto", "fa2", "fa3"):
        raise ValueError("Unknown attention backend")
    if name != "fa2" and torch.cuda.get_device_capability()[0] == 9:
        try:
            import _vllm_fa3_C  # registers the Hopper torch op
            if len(torch.ops._vllm_fa3_C.fwd.default._schema.arguments) == 37:
                return "fa3"
        except (ImportError, OSError, AttributeError):
            pass
    if name == "fa3":
        raise RuntimeError("FA3 requires Hopper and the compatible _vllm_fa3_C extension")
    if flash_attn_varlen_func is not None:
        return "fa2"
    if name == "fa2":
        raise RuntimeError("flash_attn unavailable")
    return "sdpa"


def _fa3(q, k, v, ctx, tables, scale):
    cu_q = cu_k = max_q = max_k = None
    lengths = ctx.context_lens
    if ctx.is_prefill:
        cu_q = ctx.cu_seqlens_q
        max_q, max_k = ctx.max_seqlen_q, ctx.max_seqlen_k
        if tables is None:
            cu_k = ctx.cu_seqlens_k
        else:
            lengths = ctx.cu_seqlens_k.diff()
    else:
        q = q.view(len(lengths), -1, *q.shape[1:])
    return torch.ops._vllm_fa3_C.fwd(
        q, k, v, None, None, None, None, cu_q, cu_k, None, None, lengths,
        max_q, max_k, tables, None, None, None, None, None, None, None, None,
        scale, True, -1, -1, 0., True, None, 0, None, 0, None, 1, 0, None,
    )[0]


def attention(query, key, value, k_cache, v_cache, context, num_heads, num_kv_heads,
              k_scale=None, v_scale=None, backend="fa2"):
    scale = query.size(-1) ** -0.5
    tables = context.block_tables
    if k_scale is not None:
        store_int8(key, value, k_cache, v_cache, k_scale, v_scale, context.slot_mapping)
        if not context.is_prefill:
            if context.verify:
                pair = query.view(-1, 2, *query.shape[1:])
                outs = [decode_int8(pair[:, i].contiguous(), k_cache, v_cache, k_scale, v_scale,
                                    tables, context.context_lens - (1 - i)) for i in range(2)]
                return torch.stack(outs, 1).reshape(len(query), -1)
            return decode_int8(query, k_cache, v_cache, k_scale, v_scale, tables, context.context_lens)
        if tables is not None:
            key, value = unpack_prefill(k_cache, v_cache, k_scale, v_scale, context, query.dtype)
            tables = None
    elif k_cache.numel() and context.slot_mapping is not None:
        k_cache.flatten(0, 1)[context.slot_mapping] = key
        v_cache.flatten(0, 1)[context.slot_mapping] = value
    if query.is_cuda and backend == "fa3":
        k, v = (k_cache, v_cache) if tables is not None else (key, value)
        return _fa3(query, k, v, context, tables, scale).reshape(len(query), -1)
    if not query.is_cuda or flash_attn_varlen_func is None:
        return _sdpa(query, key, value, k_cache, v_cache, context, k_scale is not None)
    if context.is_prefill:
        k, v = (k_cache, v_cache) if tables is not None else (key, value)
        out = flash_attn_varlen_func(
            query, k, v,
            context.cu_seqlens_q, context.cu_seqlens_k,
            context.max_seqlen_q, context.max_seqlen_k,
            softmax_scale=scale, causal=True, block_table=tables,
        )
    else:
        out = flash_attn_with_kvcache(
            query.view(len(context.context_lens), -1, num_heads, query.size(-1)), k_cache, v_cache,
            cache_seqlens=context.context_lens, block_table=tables,
            softmax_scale=scale, causal=True,
        )
    return out.view(query.size(0), -1)


def _sdpa(query, key, value, k_cache, v_cache, context, unpacked=False):
    outputs = []
    start = key_start = 0
    for seq in context.seqs or [None]:
        length = 2 if context.verify else seq.num_scheduled_tokens if seq else len(query)
        end = start + length
        q = query[start:end]
        if unpacked:
            key_end = key_start + seq.num_cached_tokens + length
            k, v = key[key_start:key_end], value[key_start:key_end]
            key_start = key_end
        elif context.block_tables is None:
            k, v = key[start:end], value[start:end]
        else:
            total = seq.num_cached_tokens + length
            blocks = seq.block_table[:(total + k_cache.size(1) - 1) // k_cache.size(1)]
            k = k_cache[blocks].flatten(0, 1)[:total]
            v = v_cache[blocks].flatten(0, 1)[:total]
        mask = None
        if length > 1 and length < len(k):
            # 分块 prefill 的因果边界从已缓存的前缀之后开始。
            mask = torch.ones(length, len(k), device=q.device, dtype=torch.bool).tril(len(k) - length)
        out = scaled_dot_product_attention(
            *(x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)),
            attn_mask=mask, is_causal=length == len(k), enable_gqa=True,
        )
        outputs.append(out.squeeze(0).transpose(0, 1))
        start = end
    return torch.cat(outputs).reshape(len(query), -1)
