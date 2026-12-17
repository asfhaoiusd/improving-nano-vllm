import torch
from .quant_kv import decode_int8, store_int8, unpack_prefill
from torch.nn.functional import scaled_dot_product_attention

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
except ImportError:
    flash_attn_varlen_func = None


def attention(query, key, value, k_cache, v_cache, context, num_heads, num_kv_heads,
              k_scale=None, v_scale=None):
    scale = query.size(-1) ** -0.5
    tables = context.block_tables
    if k_scale is not None:
        store_int8(key, value, k_cache, v_cache, k_scale, v_scale, context.slot_mapping)
        if not context.is_prefill:
            return decode_int8(query, k_cache, v_cache, k_scale, v_scale, tables, context.context_lens)
        if tables is not None:
            key, value = unpack_prefill(k_cache, v_cache, k_scale, v_scale, context, query.dtype)
            tables = None
    elif k_cache.numel() and context.slot_mapping is not None:
        k_cache.flatten(0, 1)[context.slot_mapping] = key
        v_cache.flatten(0, 1)[context.slot_mapping] = value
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
            query.unsqueeze(1), k_cache, v_cache,
            cache_seqlens=context.context_lens, block_table=tables,
            softmax_scale=scale, causal=True,
        )
    return out.view(query.size(0), -1)


def _sdpa(query, key, value, k_cache, v_cache, context, unpacked=False):
    outputs = []
    start = key_start = 0
    for seq in context.seqs or [None]:
        length = seq.num_scheduled_tokens if seq else len(query)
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
