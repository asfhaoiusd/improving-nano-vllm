# Qwen3.5 手搓规划书

这份文档给你自己写。仓库里的 `nanovllm_improving/models/qwen3_5.py` 是文本主干的对照，建议你另起文件写，写完再和它对。先把文本 logits 对上，再做第 11 节的视觉塔。视频和 MTP 先不做。Qwen3.5-4B 的 `deepstack_visual_indexes` 是空的，不用把视觉中间层再灌进语言模型。`tensor_parallel_size` 先用 1，`enforce_eager=True`，不要录 CUDA graph。

模型名用 Hugging Face 仓库 `Qwen/Qwen3.5-4B`。`Config` 发现它不是本地目录时，用 `snapshot_download` 拉到缓存，再把缓存路径交给 safetensors 加载。网络结构仍然是你自己的类，不调用 `from_pretrained` 建模型。

## 1. 模型和 Qwen3 差在哪

Qwen3 每一层都是标准注意力，KV 全部进分页块。Qwen3.5-4B 的类名是 `Qwen3_5ForConditionalGeneration`，文本参数在 `text_config` 里。

文本主干 32 层，每 3 层 Gated DeltaNet 再接 1 层完整注意力。`layer_types` 里前一种叫 `linear_attention`，后一种叫 `full_attention`，一共 24 层线性注意力、8 层完整注意力。

完整注意力：Q 有 16 个头，KV 有 4 个头，`head_dim` 是 256。只旋转 head 维的 1/4，用三段 mRoPE。Q 投影的输出维是 `num_heads * head_dim * 2`，后一半是输出门。

Gated DeltaNet：K 有 16 个头，V 有 32 个头，头维都是 128。不用 RoPE。额外有短卷积、`A_log`、`dt_bias`。状态是卷积尾巴和递推矩阵，记在序列上，不进 `block_table`。

隐藏维 2560，MLP 中间维 9216，词表 248320。`lm_head.weight` 和词嵌入是同一块参数。

做到这里算过：你能指出哪 8 层才需要 `k_cache`，以及为什么 DeltaNet 不能塞进现在的块表。

## 2. 权重名和加载

官方检查点的文本权重前缀是 `model.language_model.`。线性层和完整注意力层的模块名不一样：

```text
model.language_model.embed_tokens.weight
model.language_model.layers.0.linear_attn.in_proj_qkv.weight
model.language_model.layers.3.self_attn.q_proj.weight
model.language_model.layers.0.mlp.gate_proj.weight
model.language_model.norm.weight
lm_head.weight
```

文本先写完时，加载可以跳过 `model.visual.*`。做到第 11 节、视觉模块已经建好之后，这些键要留下来。`mtp.*` 始终跳过。

```python
def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    param_names = {name for name, _ in model.named_parameters()}
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                if weight_name not in param_names and not any(k in weight_name for k in packed_modules_mapping):
                    continue
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
```

最外层把词嵌入和输出头绑在一起：

```python
class Qwen3_5ForConditionalGeneration(nn.Module):
    def __init__(self, config):
        super().__init__()
        text = getattr(config, "text_config", config)
        self.model = nn.Module()
        self.model.language_model = Qwen3_5TextModel(text)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model.language_model(input_ids, positions)

    def compute_logits(self, hidden):
        return self.lm_head(hidden)
```

做到这里算过：`lm_head.weight.data_ptr()` 和 `embed_tokens.weight.data_ptr()` 相同，参数名里能看到 `layers.0.linear_attn` 和 `layers.3.self_attn`。

## 3. 从 Hugging Face 取配置

`model` 可以是本地目录，也可以是仓库名 `Qwen/Qwen3.5-4B`。仓库名先下载到缓存，再读配置。层数和 `layer_types` 在 `text_config` 上。

```python
def __post_init__(self):
    assert self.kvcache_block_size % 256 == 0
    assert 1 <= self.tensor_parallel_size <= 8
    if not os.path.isdir(self.model):
        self.model = snapshot_download(repo_id=self.model)
    loaded = AutoConfig.from_pretrained(self.model)
    self.hf_config = loaded
    self.text_config = getattr(loaded, "text_config", loaded)
    self.vision_config = getattr(loaded, "vision_config", None)
    self.max_model_len = min(self.max_model_len, self.text_config.max_position_embeddings)
```

`dtype` 从 `text_config` 取。它可能是 `torch.bfloat16`，也可能是字符串 `"bfloat16"`。创建模型前先转成 `torch.dtype`，再 `torch.set_default_dtype`。语言模型用 `text_config`，视觉塔用 `vision_config`。

```python
dtype = hf_config.dtype
if not isinstance(dtype, torch.dtype):
    dtype = getattr(torch, dtype)
torch.set_default_dtype(dtype)
torch.set_default_device("cuda")
self.model = Qwen3_5ForConditionalGeneration(hf_config)
```

做到这里算过：`hf_config.num_hidden_layers == 32`，`head_dim == 256`，`layer_types` 里 `full_attention` 有 8 个。

## 4. 层和一次前向

`ModelRunner.run` 的入口不要改。`input_ids` 和 `positions` 都是一维，多条序列拼在一起，靠 `cu_seqlens_q` 切开。

```python
input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
hidden = self.model(input_ids, positions)
logits = self.model.compute_logits(hidden)
```

RMSNorm 的权重是「减 1」之后的数：

```python
class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)
```

带门的那一个在门之前做归一化，门走 SiLU。它的 `weight` 初始是 1，和上面那个不一样。

```python
class Qwen3_5RMSNormGated(nn.Module):
    def forward(self, x, gate):
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * out.type_as(x)
        return out * F.silu(gate.float()).type_as(x)
```

MLP 是 SwiGLU，三个线性层都没有 bias：

```python
def forward(self, x):
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

一层的顺序固定：先归一化再做注意力或 DeltaNet，残差相加，再归一化做 MLP。

```python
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
```

哪一层建哪种模块，看 `config.layer_types[layer_idx]`。线性层的子模块必须叫 `linear_attn`，完整注意力必须叫 `self_attn`，否则权重名对不上。

文本模型把 token 嵌进去，算出 cos/sin，再逐层走：

```python
def forward(self, input_ids, positions):
    hidden = self.embed_tokens(input_ids)
    cos, sin = self.rotary_emb(hidden, positions)
    for layer in self.layers:
        hidden = layer(hidden, cos, sin)
    return self.norm(hidden)
```

纯文本时，mRoPE 的时间、高、宽三段用同一套 `positions`。`partial_rotary_factor` 是 0.25，所以只旋转 head 维的前 64 个数。`mrope_section` 默认是 `[11, 11, 10]`，三段加起来是 32，拼上后一半正好 64。

```python
def forward(self, x, positions):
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
```

`_recompose` 把高、宽两段按 3 个一组填回频率，再和自己拼一倍，得到实际要乘的 rotary 维。套到 Q、K 上时，只旋转前 `rotary_dim` 个元素，剩下的原样接回去。

做到这里算过：4 层小配置、4 个 token，`hidden` 是 `(4, hidden_size)`，`logits` 是 `(4, vocab_size)`。

## 5. 完整注意力和 DeltaNet

完整注意力的 Q 投影拆成内容和门。K、V 只做头上的 RMSNorm。RoPE 之后，如果缓存已经分配，按 `slot_mapping` 写进块。

```python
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
```

有 CUDA 时，prefill 走 `flash_attn_varlen_func`，decode 走 `flash_attn_with_kvcache`。前缀缓存命中时，K、V 改从整块缓存里读，并带上 `block_table`。没有 CUDA 时用一条因果的普通注意力，方便在 CPU 上对形状。

```python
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
```

`k_cache` 注册成不写入检查点的 buffer，初始是空张量。`allocate_kv_cache` 之后再换成真正的块。

```python
self.register_buffer("k_cache", torch.empty(0), persistent=False)
self.register_buffer("v_cache", torch.empty(0), persistent=False)
```

分页缓存只数完整注意力层。Qwen3.5-4B 是 8 层，不是 32 层。

```python
num_full_layers = sum(layer == "full_attention" for layer in hf_config.layer_types)
num_kv_heads = hf_config.num_key_value_heads // self.world_size
head_dim = hf_config.head_dim
dtype = hf_config.dtype if isinstance(hf_config.dtype, torch.dtype) else getattr(torch, hf_config.dtype)
block_bytes = 2 * num_full_layers * self.block_size * num_kv_heads * head_dim * dtype.itemsize
config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
self.kv_cache = torch.empty(
    2, num_full_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim,
    dtype=dtype, device="cuda",
)
layer_id = 0
for module in self.model.modules():
    if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
        module.k_cache = self.kv_cache[0, layer_id]
        module.v_cache = self.kv_cache[1, layer_id]
        layer_id += 1
```

DeltaNet 按 `cu_seqlens_q` 把拼在一起的 token 拆回每条序列。decode 时每段长度是 1，走递推核；prefill 走分块核。

```python
def forward(self, hidden):
    context = get_context()
    if context.cu_seqlens_q is None:
        return self._one(hidden, None, decode=False)
    bounds = context.cu_seqlens_q.tolist()
    pieces = []
    for i in range(len(bounds) - 1):
        seq = None if context.seqs is None else context.seqs[i]
        pieces.append(self._one(hidden[bounds[i]:bounds[i + 1]], seq, decode=not context.is_prefill))
    return torch.cat(pieces, dim=0)
```

一条序列内部：投影出 QKV、门 `z`、`beta` 和衰减 `g`。卷积核宽默认 4，状态只留最近 3 个投影。K 头比 V 头少时，把 Q、K 在头那一维重复到 V 的头数。

```python
mixed = self.in_proj_qkv(hidden).transpose(1, 2)
z = self.in_proj_z(hidden).view(batch, seq_len, self.num_v_heads, self.head_v_dim)
beta = self.in_proj_b(hidden).sigmoid()
g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden).float() + self.dt_bias)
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
```

卷积之后把 Q、K、V 拆开，交给 transformers 里的两个参考核。`use_qk_l2norm_in_kernel=True` 要保留，这是和官方实现对齐的开关。

```python
kernel = torch_recurrent_gated_delta_rule if decode else torch_chunk_gated_delta_rule
out, new_state = kernel(
    query, key, value, g=g, beta=beta,
    initial_state=recurrent, output_final_state=seq is not None,
    use_qk_l2norm_in_kernel=True,
)
if seq is not None:
    seq.linear_recurrent[self.layer_idx] = new_state[0]
out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
return self.out_proj(out.view(seq_len, -1))
```

状态挂在序列上，第一次见到才建零张量：

```python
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
```

抢占清块表时，这两本字典也清掉，恢复时整段重新 prefill：

```python
def preempt(self, seq):
    seq.status = SequenceStatus.WAITING
    seq.is_prefill = True
    self.block_manager.deallocate(seq)
    seq.linear_conv = {}
    seq.linear_recurrent = {}
    self.waiting.appendleft(seq)
```

做到这里算过：同一条序列先 prefill 4 个 token，再 decode 1 个。第二步的递推状态不是全零。线性层没有 `k_cache`。

## 6. 把序列传进 context

`Context` 增加 `seqs`。`set_context` 最后一个参数默认 `None`，旧调用还能用。

```python
def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0,
                slot_mapping=None, context_lens=None, block_tables=None, seqs=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                       slot_mapping, context_lens, block_tables, seqs)
```

`prepare_prefill` 组完张量后把本轮序列放进去：

```python
set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            slot_mapping, None, block_tables, seqs)
return input_ids, positions
```

`prepare_decode` 同样要返回两个张量，并带上序列。`context_lens` 是列表名，不要写成 `context_len`。

```python
for seq in seqs:
    input_ids.append(seq.last_token)
    positions.append(len(seq) - 1)
    context_lens.append(len(seq))
    slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
set_context(False, slot_mapping=slot_mapping, context_lens=context_lens,
            block_tables=block_tables, seqs=seqs)
return input_ids, positions
```

`seqs` 是 `None` 时，DeltaNet 只算、不写状态。预热还没分配缓存时可以走这条。

做到这里算过：`prepare_prefill` 之后 `get_context().seqs` 的顺序和传入的列表一致。

## 7. 让 step 调到模型

`llm_engine.py` 的 `step` 要和调度器的两个返回值对齐。prefill 的 token 数在 `postprocess` 之前加总，因为后处理会把 `num_scheduled_tokens` 清零。

```python
def step(self):
    prefill_seqs, decode_seqs = self.scheduler.schedule()
    outputs = []
    prefill_tokens = decode_tokens = 0
    prefill_time = decode_time = 0.
    if decode_seqs:
        t = perf_counter()
        token_ids = self.model_runner.call("run", decode_seqs, False)
        self.scheduler.postprocess(decode_seqs, token_ids, False)
        decode_time = perf_counter() - t
        decode_tokens = len(decode_seqs)
        outputs.extend((seq.seq_id, seq.completion_token_ids) for seq in decode_seqs if seq.is_finished)
    if prefill_seqs:
        prefill_tokens = sum(seq.num_scheduled_tokens for seq in prefill_seqs)
        t = perf_counter()
        token_ids = self.model_runner.call("run", prefill_seqs, True)
        self.scheduler.postprocess(prefill_seqs, token_ids, True)
        prefill_time = perf_counter() - t
        outputs.extend((seq.seq_id, seq.completion_token_ids) for seq in prefill_seqs if seq.is_finished)
    return outputs, prefill_tokens, decode_tokens, prefill_time, decode_time
```

你现在文件里对不上的是这四个名字：`scheduler.schedule`、`decode_tokens`、`num_scheduled_tokens`、`prefill_seqs`。

`enforce_eager=True` 时不要进 `capture_cudagraph`。DeltaNet 的状态不在图里那些固定张量上，第一版录了会算错。

做到这里算过：小配置上 `step` 能对一条短 prompt 返回 token id，不在错误的函数名上崩。

## 8. 和 Hugging Face 对 logits

小配置用 transformers 的 `Qwen3_5TextConfig`。官方文本模型和你的类前缀不同：它是 `model.layers`，你是 `model.language_model.layers`。对数值时按后缀把权重抄过来，不要靠名字整段相等。

```python
import torch
from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
from nanovllm_improving.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from nanovllm_improving.utils.context import set_context

cfg = Qwen3_5TextConfig(
    hidden_size=64, intermediate_size=128, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=4,
    linear_key_head_dim=16, linear_value_head_dim=16,
    vocab_size=128, max_position_embeddings=128,
    rope_parameters={
        "rope_type": "default", "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1],
    },
)
hf = Qwen3_5ForCausalLM(cfg).eval()
ours = Qwen3_5ForConditionalGeneration(cfg).eval()
hf_params = dict(hf.named_parameters())
for name, param in ours.named_parameters():
    src = name.replace("model.language_model.", "model.")
    param.data.copy_(hf_params[src].data)

ids = torch.randint(0, 128, (1, 4))
pos = torch.arange(4)
cu = torch.tensor([0, 4], dtype=torch.int32)
set_context(True, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=4, max_seqlen_k=4, seqs=[None])
with torch.no_grad():
    hidden = ours(ids[0], pos)
    logits = ours.compute_logits(hidden)
    ref = hf(ids).logits[0]
print((logits - ref).abs().max())
```

最大差接近 0 再换正式检查点。正式权重大约 8GB，用仓库名 `Qwen/Qwen3.5-4B`，`snapshot_download` 放进缓存。只比最后一个位置的 logits。不要拿采样出来的整段文本当第一关。

没有 `causal_conv1d` 和 `flash-linear-attention` 时，线性注意力会退回 PyTorch。对 logits 时两边都用这份参考实现，差应该仍然接近 0。装上加速库之后再比一次，确认内核对得上。

## 9. 连续批处理

调度器已经先排 decode，再用剩余预算做分块 prefill。纸面例子不变：预算 8，A、B 各 1 个 token，C 还剩 12 个 token，这一轮只 prefill 6 个，C 留在 `waiting`。

接上模型后多看两步：

- C 的第二段 prefill 必须读第一段留下的 `linear_conv` 和 `linear_recurrent`，不能把前 6 个 token 再卷积一遍。
- A、B 的第二步 decode 必须读到第一步的递推状态，以及 8 层完整注意力里已经写入的 KV。
- `tests/check_schedule.py` 仍然打印 `schedule check ok`。

小配置上再比一次：同一串 token 一次 prefill 完，和拆成 6 加剩下再 prefill，对应位置的隐藏状态要一致。

## 10. 租卡

本机 8GB 放不下 4B 的 bf16 权重再加 8 层 KV。租 16GB 以上的卡。`example.py` 里模型名是 `Qwen/Qwen3.5-4B`，第一次运行会从 Hugging Face 下载。`enforce_eager=True`，`tensor_parallel_size=1`。

```python
path = "Qwen/Qwen3.5-4B"
processor = AutoProcessor.from_pretrained(path)
llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)
```

完整注意力在 CUDA 上走 FlashAttention。线性注意力装上 `causal_conv1d` 和 `flash-linear-attention` 之后再比第 8 步的 logits，然后跑纯文本生成。图像放到第 11 节，文本这条通了再做。

## 11. 视觉塔

图像不进分页 KV 的块管理器。视觉塔把像素变成一段向量，盖掉语言序列里的图像占位 token。decode 只生成新文字，不再跑视觉塔。

Qwen3.5-4B 的 `vision_config`：24 层，隐藏维 1024，patch 16，时间维 patch 2，空间上 2×2 合并，输出维 2560，和语言模型隐藏维一样。位置嵌入有 2304 个，排成 48×48 的格子，每张图再双线性采样过去。

权重前缀是 `model.visual.`：

```text
model.visual.patch_embed.proj.weight
model.visual.pos_embed.weight
model.visual.blocks.{i}.attn.qkv.weight
model.visual.blocks.{i}.mlp.linear_fc1.weight
model.visual.merger.linear_fc2.weight
```

模块挂在和语言模型同一层下面：

```python
class Qwen3_5ForConditionalGeneration(nn.Module):
    def __init__(self, config):
        super().__init__()
        text = config.text_config
        self.model = nn.Module()
        self.model.visual = Qwen3_5VisionModel(config.vision_config)
        self.model.language_model = Qwen3_5TextModel(text)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight
        self.image_token_id = config.image_token_id
```

视觉塔自己的数据流是：三维卷积切 patch，加上采样来的位置嵌入，24 层双向注意力（不是因果），再 2×2 合并到语言模型的隐藏维。

```python
class Qwen3_5VisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = Qwen3_5VisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.blocks = nn.ModuleList([Qwen3_5VisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3_5VisionPatchMerger(config, use_postshuffle_norm=False)

    def forward(self, hidden_states, grid_thw):
        hidden_states = self.patch_embed(hidden_states)
        # interp_indices 来自 48×48 位置格子到这张图网格的双线性采样
        pos = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        hidden_states = hidden_states + pos.to(hidden_states.dtype)
        for blk in self.blocks:
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=rope)
        return self.merger(hidden_states)
```

一张图的 patch 数是 `t * h * w`。合并之后交给语言模型的 token 数是 `t * h * w / spatial_merge_size**2`。这个数必须等于 `input_ids` 里 `image_token_id` 的个数。

```python
def scatter_image_embeds(self, input_ids, inputs_embeds, pixel_values, image_grid_thw):
    if pixel_values is None:
        return inputs_embeds
    image_embeds = self.model.visual(pixel_values, image_grid_thw)
    n_tokens = (input_ids == self.image_token_id).sum()
    assert n_tokens == image_embeds.shape[0]
    mask = (input_ids == self.image_token_id).unsqueeze(-1)
    return inputs_embeds.masked_scatter(mask, image_embeds.to(inputs_embeds.dtype))
```

语言序列里的位置不能再把图像 token 当成普通递增下标。processor 会给出 `mm_token_type_ids`：文字是 0，图像是 1。图像 token 的 mRoPE 用时间、高、宽三个网格，文字 token 三段用同一个下标。prefill 时把这三维 `positions` 送进原来的 `Qwen3_5RotaryEmbedding`。decode 不再重新算图像位置，只在上一段文字位置后面继续加 1，三段仍然相同。

入口改用 `AutoProcessor`，不要只用 `AutoTokenizer`。图像在进调度器之前就算好，结果挂在序列上。decode 步 `pixel_values` 为空，不再进视觉塔。

```python
from transformers import AutoProcessor

processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B")
messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": "cat.jpg"},
        {"type": "text", "text": "描述这张图"},
    ],
}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
)
# inputs 里有 input_ids、pixel_values、image_grid_thw、mm_token_type_ids
```

调度器看见的仍是一条 token 序列。图像占位符已经在 `input_ids` 里，长度就是 prompt 长度，分块 prefill 照旧按 token 预算切。视觉塔在这条序列第一次 prefill 时跑一次，得到的向量按占位符下标填进嵌入。后面的分块如果还含图像 token，用已经算好的向量，不要把卷积再跑一遍。

做到这里算过：同一张图、同一套权重，你的 `merger` 输出和 Hugging Face `get_image_features` 的 `pooler_output` 最大差接近 0。再比带图 prompt 的最后一个文字位置的 logits。图像 token 的个数和合并后的视觉向量行数相等。decode 一步不再调用 `visual`。
