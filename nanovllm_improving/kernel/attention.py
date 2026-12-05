import torch


def attention(query, key, value, k_cache, v_cache, context, num_heads, num_kv_heads):
    scale = query.size(-1) ** -0.5
    if not query.is_cuda:
        return _eager(query, key, value, scale, num_heads, num_kv_heads)
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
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


def _eager(query, key, value, scale, num_heads, num_kv_heads):
    q = query.transpose(0, 1)
    repeat = num_heads // num_kv_heads
    k = key.transpose(0, 1).repeat_interleave(repeat, dim=0)
    v = value.transpose(0, 1).repeat_interleave(repeat, dim=0)
    score = torch.matmul(q, k.transpose(-2, -1)) * scale
    causal = torch.ones(score.shape[-2:], device=score.device, dtype=torch.bool).tril()
    score = score.masked_fill(~causal, float("-inf"))
    out = torch.matmul(torch.softmax(score, dim=-1), v)
    return out.transpose(0, 1).contiguous().view(query.size(0), -1)
