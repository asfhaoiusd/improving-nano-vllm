import torch
from torch.nn.functional import scaled_dot_product_attention

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
except ImportError:
    flash_attn_varlen_func = None


def attention(query, key, value, k_cache, v_cache, context, num_heads, num_kv_heads):
    scale = query.size(-1) ** -0.5
    if not query.is_cuda or flash_attn_varlen_func is None:
        return _sdpa(query, key, value, k_cache, v_cache, context)
    if context.is_prefill:
        k, v = (k_cache, v_cache) if context.block_tables is not None else (key, value)
        out = flash_attn_varlen_func(
            query, k, v,
            context.cu_seqlens_q, context.cu_seqlens_k,
            context.max_seqlen_q, context.max_seqlen_k,
            softmax_scale=scale, causal=True, block_table=context.block_tables,
        )
    else:
        out = flash_attn_with_kvcache(
            query.unsqueeze(1), k_cache, v_cache,
            cache_seqlens=context.context_lens, block_table=context.block_tables,
            softmax_scale=scale, causal=True,
        )
    return out.view(query.size(0), -1)


def _sdpa(query, key, value, k_cache, v_cache, context):
    outputs = []
    start = 0
    for seq in context.seqs or [None]:
        length = seq.num_scheduled_tokens if seq else len(query)
        end = start + length
        q = query[start:end]
        if context.block_tables is None:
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
