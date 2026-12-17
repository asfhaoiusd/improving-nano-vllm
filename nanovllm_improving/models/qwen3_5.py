from itertools import groupby
import torch
from torch import nn
from torch.nn import functional as F

from nanovllm_improving.kernel import attention, causal_conv1d_update, gated_delta_rule
from nanovllm_improving.utils.context import get_context
from nanovllm_improving.kernel.conv import prefill_conv
from nanovllm_improving.kernel.norm import rms_norm, gated_rms_norm, silu_mul_


def _text_config(config):
    return getattr(config, "text_config", config)


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        if x.is_cuda and x.is_contiguous() and not torch.is_grad_enabled():
            return rms_norm(x, self.weight, self.eps)
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, gate):
        if (x.is_cuda and x.is_contiguous() and gate.is_contiguous() and x.size(-1) == 128
                and x.dtype == self.weight.dtype and not torch.is_grad_enabled() and get_context().is_prefill):
            return gated_rms_norm(x, gate, self.weight, self.eps)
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
        if x.is_cuda and not torch.is_grad_enabled() and get_context().is_prefill:
            return self.down_proj(silu_mul_(self.gate_proj(x), self.up_proj(x)))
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
        self.register_buffer("k_scale", None, persistent=False)
        self.register_buffer("v_scale", None, persistent=False)
        self.register_buffer("k_cache", torch.empty(0), persistent=False)
        self.register_buffer("v_cache", torch.empty(0), persistent=False)

    def forward(self, hidden, cos, sin):
        n = hidden.size(0)
        q_gate = self.q_proj(hidden).view(n, self.num_heads, self.head_dim * 2)
        query, gate = q_gate.split(self.head_dim, dim=-1)
        key = self.k_proj(hidden).view(n, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden).view(n, self.num_kv_heads, self.head_dim)
        if query.is_cuda and not torch.is_grad_enabled():
            query = rms_norm(query, self.q_norm.weight, self.q_norm.eps, cos, sin)
            key = rms_norm(key, self.k_norm.weight, self.k_norm.eps, cos, sin)
        else:
            query, key = _apply_rope(self.q_norm(query), self.k_norm(key), cos, sin)
        context = get_context()
        out = attention(
            query, key, value, self.k_cache, self.v_cache, context,
            self.num_heads, self.num_kv_heads, self.k_scale, self.v_scale, getattr(self, "backend", "fa2"),
        )
        out = out * torch.sigmoid(gate.reshape(n, -1))
        return self.o_proj(out)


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

    def allocate_decode_state(self, capacity):
        w = self.conv1d.weight
        self.conv = w.new_zeros(capacity, self.conv_dim, self.conv_kernel_size - 1)
        self.recurrent = w.new_zeros(capacity, self.num_v_heads, self.head_k_dim,
                                     self.head_v_dim, dtype=torch.float32)

    def bind_decode_state(self, seqs, start):
        # 仅在换批时搬运状态。先收集所有旧行，避免重排覆盖仍在使用的行。
        n, i = len(seqs), self.layer_idx
        conv = torch.stack([seq.linear_conv[i] for seq in seqs])
        state = torch.stack([seq.linear_recurrent[i] for seq in seqs])
        self.conv[start:start+n].copy_(conv)
        self.recurrent[start:start+n].copy_(state)
        for row, seq in enumerate(seqs, start):
            seq.linear_conv[i] = self.conv[row]
            seq.linear_recurrent[i] = self.recurrent[row]

    def forward(self, hidden):
        ctx = get_context()
        if not ctx.is_prefill and ctx.slot_mapping is not None:
            n = len(ctx.context_lens)
            out, _, state = self._batch(hidden.view(n, -1, hidden.size(-1)), self.conv[:n], self.recurrent[:n], True)
            self.recurrent[:n].copy_(state)
            return out
        if not ctx.seqs:
            return self._batch(hidden[None], None, None, False)[0]

        # 相邻等长 prompt 合批，续块沿用对应序列的卷积尾部和递推状态。
        pieces = []
        start = 0
        i = self.layer_idx
        def group_key(seq):
            return seq.num_scheduled_tokens, bool(seq.num_cached_tokens)
        for (length, cached), group in groupby(ctx.seqs, group_key):
            seqs = list(group)
            end = start + length * len(seqs)
            x = hidden[start:end].view(len(seqs), length, -1)
            conv = torch.stack([s.linear_conv[i] for s in seqs]) if cached else None
            state = torch.stack([s.linear_recurrent[i] for s in seqs]) if cached else None
            out, conv, state = self._batch(x, conv, state, False)
            for row, seq in enumerate(seqs):
                seq.linear_conv[i] = conv[row]
                seq.linear_recurrent[i] = state[row]
            pieces.append(out)
            start = end
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    def _batch(self, hidden, conv_state, recurrent, decode):
        batch, seq_len, _ = hidden.shape
        mixed = self.in_proj_qkv(hidden).transpose(1, 2)
        z = self.in_proj_z(hidden).view(batch, seq_len, self.num_v_heads, self.head_v_dim)
        beta = self.in_proj_b(hidden).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden).float() + self.dt_bias)
        weight = self.conv1d.weight.squeeze(1)
        if decode and seq_len == 2:
            first = causal_conv1d_update(mixed[:, :, :1].contiguous(), conv_state, weight, None, "silu")
            next_conv = conv_state.clone()
            second = causal_conv1d_update(mixed[:, :, 1:].contiguous(), next_conv, weight, None, "silu")
            mixed = torch.cat((first, second), dim=2)
        elif decode:
            mixed = causal_conv1d_update(mixed, conv_state, weight, None, "silu")
        else:
            mixed, conv_state = prefill_conv(mixed, weight, conv_state)
        mixed = mixed.transpose(1, 2)
        query, key, value = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.view(batch, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.view(batch, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(batch, seq_len, self.num_v_heads, self.head_v_dim)
        repeat = self.num_v_heads // self.num_k_heads
        if repeat > 1:
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)
        if decode and seq_len == 2:
            # 第一行一定提交，候选行只在主模型接受后提交。
            args = (query, key, value, g, beta)
            first, state = gated_delta_rule(*(t[:, :1].contiguous() for t in args),
                                            recurrent, True, True)
            second, candidate = gated_delta_rule(*(t[:, 1:].contiguous() for t in args),
                                                 state.clone(), True, True)
            get_context().pending.extend(((conv_state, next_conv), (recurrent, candidate)))
            kernel_out = torch.cat((first, second), 1), state
        else:
            kernel_out = gated_delta_rule(query, key, value, g, beta, recurrent, True, decode)
        out = self.norm(kernel_out[0].reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(out.view(batch * seq_len, -1)), conv_state, kernel_out[1]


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


class QwenMTP(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_size
        self.fc = nn.Linear(2 * dim, dim, bias=False)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(dim, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(dim, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(config, config.layer_types.index("full_attention"))])
        self.norm = Qwen3_5RMSNorm(dim, eps=config.rms_norm_eps)

    def forward(self, language_model, ids, hidden, positions):
        emb = self.pre_fc_norm_embedding(language_model.embed_tokens(ids))
        x = self.fc(torch.cat((emb, self.pre_fc_norm_hidden(hidden)), -1))
        return self.norm(self.layers[0](x, *language_model.rotary_emb(x, positions)))


class Qwen3_5ForConditionalGeneration(nn.Module):
    # 权重名对齐 Hugging Face 的 Qwen3.5 多模态检查点。视觉塔不建，加载时跳过。
    def __init__(self, config, speculative=False):
        super().__init__()
        text = _text_config(config)
        self.model = nn.Module()
        self.model.language_model = Qwen3_5TextModel(text)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        if speculative:
            self.mtp = QwenMTP(text)
        if text.tie_word_embeddings:
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model.language_model(input_ids, positions)

    def compute_logits(self, hidden):
        context = get_context()
        if context.is_prefill:
            hidden = hidden[context.cu_seqlens_q[1:] - 1]
        return self.lm_head(hidden)
