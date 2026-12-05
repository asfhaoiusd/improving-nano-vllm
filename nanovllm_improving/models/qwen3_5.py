import torch
from torch import nn
from torch.nn import functional as F

from transformers.models.qwen3_5.modeling_qwen3_5 import (
    causal_conv1d_fn,
    causal_conv1d_update,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

from nanovllm_improving.utils.context import get_context


_FLASH_QLA = None


def _gated_delta_rule(query, key, value, g, beta, initial_state, output_final_state, decode):
    # decode 仍用逐步递推。prefill 在 CUDA 上优先用 Qwen 的 FlashQLA。
    global _FLASH_QLA
    use_flash = (
        not decode
        and query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16)
        and _FLASH_QLA is not False
    )
    if use_flash:
        if _FLASH_QLA is None:
            try:
                from flash_qla import chunk_gated_delta_rule
                _FLASH_QLA = chunk_gated_delta_rule
            except Exception:
                _FLASH_QLA = False
        if _FLASH_QLA:
            try:
                return _FLASH_QLA(
                    q=query,
                    k=key,
                    v=value,
                    g=g.to(query.dtype),
                    beta=beta.to(query.dtype),
                    initial_state=None if initial_state is None else initial_state.to(query.dtype),
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=True,
                )
            except Exception:
                _FLASH_QLA = False
    kernel = torch_recurrent_gated_delta_rule if decode else torch_chunk_gated_delta_rule
    return kernel(
        query, key, value, g=g, beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )


def _text_config(config):
    return getattr(config, "text_config", config)


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, gate):
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * out.type_as(x)
        return out * F.silu(gate.float()).type_as(x)


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class Qwen3_5RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        rope = config.rope_parameters
        partial = rope.get("partial_rotary_factor", 0.25)
        head_dim = config.head_dim
        dim = int(head_dim * partial)
        theta = rope["rope_theta"]
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        sections = rope.get("mrope_section", [11, 11, 10])
        self.mrope_section = sections

    def forward(self, x, positions):
        # 纯文本时时间、高、宽三个网格用同一套位置。
        if positions.ndim == 1:
            position_ids = positions.view(1, 1, -1).expand(3, 1, -1)
        else:
            position_ids = positions
        inv = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        pos = position_ids[:, :, None, :].float()
        freqs = (inv.float() @ pos.float()).transpose(2, 3)
        cos = self._recompose(freqs.cos())
        sin = self._recompose(freqs.sin())
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def _recompose(self, freq):
        out = freq[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            out[..., idx] = freq[dim, ..., idx]
        return torch.cat((out, out), dim=-1)


def _apply_rope(q, k, cos, sin):
    # q, k: [tokens, heads, dim]。cos/sin: [1, tokens, rotary_dim]。
    cos = cos[0].unsqueeze(1)
    sin = sin[0].unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_rot = q_rot * cos + _rotate_half(q_rot) * sin
    k_rot = k_rot * cos + _rotate_half(k_rot) * sin
    return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)


class Qwen3_5MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5Attention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.register_buffer("k_cache", torch.empty(0), persistent=False)
        self.register_buffer("v_cache", torch.empty(0), persistent=False)

    def forward(self, hidden, cos, sin):
        n = hidden.size(0)
        q_gate = self.q_proj(hidden).view(n, self.num_heads, self.head_dim * 2)
        query, gate = q_gate.split(self.head_dim, dim=-1)
        query = self.q_norm(query)
        key = self.k_norm(self.k_proj(hidden).view(n, self.num_kv_heads, self.head_dim))
        value = self.v_proj(hidden).view(n, self.num_kv_heads, self.head_dim)
        query, key = _apply_rope(query, key, cos, sin)
        context = get_context()
        if self.k_cache.numel():
            slot = context.slot_mapping
            self.k_cache.view(-1, self.num_kv_heads, self.head_dim)[slot] = key
            self.v_cache.view(-1, self.num_kv_heads, self.head_dim)[slot] = value
        out = self._attend(query, key, value, context)
        out = out * torch.sigmoid(gate.reshape(n, -1))
        return self.o_proj(out)

    def _attend(self, query, key, value, context):
        scale = self.head_dim ** -0.5
        if not query.is_cuda:
            return self._eager(query, key, value, scale)
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
        if context.is_prefill:
            k, v = (self.k_cache, self.v_cache) if context.block_tables is not None else (key, value)
            out = flash_attn_varlen_func(
                query, k, v,
                context.cu_seqlens_q, context.cu_seqlens_k,
                context.max_seqlen_q, context.max_seqlen_k,
                softmax_scale=scale, causal=True, block_table=context.block_tables,
            )
        else:
            out = flash_attn_with_kvcache(
                query.unsqueeze(1), self.k_cache, self.v_cache,
                cache_seqlens=context.context_lens, block_table=context.block_tables,
                softmax_scale=scale, causal=True,
            )
        return out.view(query.size(0), -1)

    def _eager(self, query, key, value, scale):
        # query: [tokens, heads, dim]，单条序列的因果注意力，给没有 CUDA 时用。
        q = query.transpose(0, 1)
        repeat = self.num_heads // self.num_kv_heads
        k = key.transpose(0, 1).repeat_interleave(repeat, dim=0)
        v = value.transpose(0, 1).repeat_interleave(repeat, dim=0)
        score = torch.matmul(q, k.transpose(-2, -1)) * scale
        causal = torch.ones(score.shape[-2:], device=score.device, dtype=torch.bool).tril()
        score = score.masked_fill(~causal, float("-inf"))
        out = torch.matmul(torch.softmax(score, dim=-1), v)
        return out.transpose(0, 1).contiguous().view(query.size(0), -1)


class Qwen3_5GatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, bias=False,
            kernel_size=self.conv_kernel_size, groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads).uniform_(0.01, 16).log())
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(config.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)

    def forward(self, hidden):
        context = get_context()
        if context.cu_seqlens_q is None:
            return self._one(hidden, None, decode=False)
        bounds = context.cu_seqlens_q.tolist()
        pieces = []
        for i in range(len(bounds) - 1):
            seq = None if context.seqs is None else context.seqs[i]
            piece = hidden[bounds[i]:bounds[i + 1]]
            pieces.append(self._one(piece, seq, decode=not context.is_prefill))
        return torch.cat(pieces, dim=0)

    def _one(self, hidden, seq, decode: bool):
        hidden = hidden.unsqueeze(0)
        batch, seq_len, _ = hidden.shape
        mixed = self.in_proj_qkv(hidden).transpose(1, 2)
        z = self.in_proj_z(hidden).view(batch, seq_len, self.num_v_heads, self.head_v_dim)
        beta = self.in_proj_b(hidden).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden).float() + self.dt_bias)
        conv_state, recurrent = self._states(seq, mixed)
        weight = self.conv1d.weight.squeeze(1)
        if decode and conv_state is not None:
            mixed = causal_conv1d_update(mixed, conv_state, weight, None, "silu")
        else:
            if conv_state is not None:
                tail = mixed[:, :, -(self.conv_kernel_size - 1):]
                if tail.size(-1) < self.conv_kernel_size - 1:
                    tail = F.pad(tail, (self.conv_kernel_size - 1 - tail.size(-1), 0))
                conv_state.copy_(tail)
            mixed = causal_conv1d_fn(mixed, weight, None, "silu")
        mixed = mixed.transpose(1, 2)
        query, key, value = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.view(batch, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.view(batch, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(batch, seq_len, self.num_v_heads, self.head_v_dim)
        repeat = self.num_v_heads // self.num_k_heads
        if repeat > 1:
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)
        kernel_out = _gated_delta_rule(
            query, key, value, g, beta,
            initial_state=recurrent,
            output_final_state=seq is not None,
            decode=decode,
        )
        if seq is not None:
            seq.linear_recurrent[self.layer_idx] = kernel_out[1][0]
        out = kernel_out[0]
        out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(out.view(seq_len, -1))

    def _states(self, seq, mixed):
        if seq is None:
            return None, None
        if not hasattr(seq, "linear_conv"):
            seq.linear_conv = {}
            seq.linear_recurrent = {}
        conv = seq.linear_conv.get(self.layer_idx)
        if conv is None:
            conv = mixed.new_zeros(1, self.conv_dim, self.conv_kernel_size - 1)
            seq.linear_conv[self.layer_idx] = conv
        recurrent = seq.linear_recurrent.get(self.layer_idx)
        if recurrent is not None:
            recurrent = recurrent.unsqueeze(0)
        return conv, recurrent


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden, cos, sin):
        residual = hidden
        hidden = self.input_layernorm(hidden)
        if self.block_type == "linear_attention":
            hidden = self.linear_attn(hidden)
        else:
            hidden = self.self_attn(hidden, cos, sin)
        hidden = residual + hidden
        residual = hidden
        hidden = self.mlp(self.post_attention_layernorm(hidden))
        return residual + hidden


class Qwen3_5TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5RotaryEmbedding(config)

    def forward(self, input_ids, positions):
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(hidden, positions)
        for layer in self.layers:
            hidden = layer(hidden, cos, sin)
        return self.norm(hidden)


class Qwen3_5ForConditionalGeneration(nn.Module):
    # 权重名对齐 Hugging Face 的 Qwen3.5 多模态检查点。视觉塔不建，加载时跳过。
    def __init__(self, config):
        super().__init__()
        text = _text_config(config)
        self.model = nn.Module()
        self.model.language_model = Qwen3_5TextModel(text)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model.language_model(input_ids, positions)

    def compute_logits(self, hidden):
        return self.lm_head(hidden)
