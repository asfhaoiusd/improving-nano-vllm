import torch
#pickle 把 Python 对象变成一段字节，对方再还原成对象。共享内存里只能放字节，放不进 Sequence 这种对象，所以要先打包。
import pickle
import torch.distributed as dist
# event 是一个开关，
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm_improving.config import Config
from nanovllm_improving.engine.sequence import Sequence
from nanovllm_improving.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from nanovllm_improving.layer.sampler import Sampler
from nanovllm_improving.utils.context import set_context, get_context, reset_context
from nanovllm_improving.utils.loader import load_model

class ModelRunner:
    #子进程一次一个，主进程可以创建多个event event:Event | list[Event]
    def __init__(self, config:Config, rank:int, event:Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size = self.world_size, rank = rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        dtype = hf_config.dtype
        if not isinstance(dtype, torch.dtype):
            dtype = getattr(torch, dtype)
        torch.set_default_dtype(dtype)
        torch.set_default_device("cuda")
        from nanovllm_improving.kernel.attention import select_backend
        self.backend = select_backend(config.attention_backend)
        self.model = Qwen3_5ForConditionalGeneration(hf_config, config.speculative)
        for module in self.model.modules():
            if hasattr(module, "k_cache"):
                module.backend = self.backend
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.linear_layers = [layer.linear_attn for layer in self.model.model.language_model.layers
                              if hasattr(layer, "linear_attn")]
        self.capacity = self.plan_capacity()
        if config.speculative:
            # 每行还需要一份临时 DeltaNet 状态，优先优化小批量延迟。
            self.capacity = min(self.capacity, 16)
        config.max_num_seqs = self.capacity
        for layer in self.linear_layers:
            layer.allocate_decode_state(self.capacity)
        self.bound_seqs = ()
        self.graphs = {}
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name = "nanovllm", create = True, size = 2*20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name = "nanovllm")
                self.loop

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        self.graphs.clear()
        torch.cuda.synchronize()
        dist.destroy_process_group()
    
    #在子进程中进行
    def read_shm(self):
        assert world_size > 1 and self.rank > 0
        self.event.wait()
        #将长度信息解压缩出来
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    #在主进程中进行
    def write_shm(self, method_name, args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, args])
        n = len(data)
        #把长度信息压缩成一个4字节的大小的内容让后面的东西看
        self.shm.buf[0:4] = n.to_dtype(4, "little")
        self.shm.buf[4: n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, args)
        method = getattr(self, method_name, None)
        return method(*args)

    def loop(self):        
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
               break

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len, 512)
        seq = Sequence([0] * seq_len)
        seq.num_scheduled_tokens = seq_len
        self.run([seq], True)
        torch.cuda.empty_cache()

    def kv_vector_bytes(self):
        hf = self.config.hf_config
        if self.config.kv_cache_dtype == "int8":
            return hf.head_dim + 4  # 每个向量一个 FP32 scale
        return hf.head_dim * self.model.lm_head.weight.element_size()

    def plan_capacity(self):
        # 每条活跃序列都需要 FP32 递推状态、卷积尾部和完整上下文的分页 KV。
        config = self.config
        hf = config.hf_config
        capacity = min(config.max_num_seqs, config.max_num_batched_tokens)
        if not self.linear_layers:
            return capacity
        dtype_bytes = self.linear_layers[0].conv1d.weight.element_size()
        state_bytes = sum(
            layer.num_v_heads * layer.head_k_dim * layer.head_v_dim * 4
            + layer.conv_dim * (layer.conv_kernel_size - 1) * dtype_bytes
            for layer in self.linear_layers
        )
        blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        kv_bytes = (2 * (hf.layer_types.count("full_attention") + int(config.speculative)) * blocks * self.block_size
                    * (hf.num_key_value_heads // self.world_size) * self.kv_vector_bytes())
        free, total = torch.cuda.mem_get_info()
        # 额外留出一批 prefill 状态及激活、采样和图捕获的空间。
        reserve = min(capacity, 128) * state_bytes + (2 << 30)
        budget = free - int(total * (1 - config.gpu_memory_utilization)) - reserve
        limit = budget // (state_bytes + kv_bytes)
        if limit < 1:
            raise RuntimeError("Insufficient GPU memory for KV and DeltaNet states")
        return min(capacity, limit)

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = hf_config.head_dim
        num_full_layers = sum(layer == "full_attention" for layer in hf_config.layer_types) + int(config.speculative)
        dtype = hf_config.dtype if isinstance(hf_config.dtype, torch.dtype) else getattr(torch, hf_config.dtype)
        block_bytes = 2 * num_full_layers * self.block_size * num_kv_heads * self.kv_vector_bytes()
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        max_blocks = config.max_num_seqs * ((config.max_model_len + self.block_size - 1) // self.block_size)
        config.num_kvcache_blocks = min(config.num_kvcache_blocks, max_blocks)
        assert config.num_kvcache_blocks > 0
        shape = (2, num_full_layers, config.num_kvcache_blocks)
        quantized = config.kv_cache_dtype == "int8"
        if quantized:
            if (dtype != torch.bfloat16 or head_dim != 256 or num_kv_heads not in (1, 2, 4, 8, 16)
                    or hf_config.num_attention_heads % hf_config.num_key_value_heads
                    or hf_config.num_attention_heads // hf_config.num_key_value_heads > 16):
                raise ValueError("INT8 KV requires BF16, head_dim=256 and supported GQA dimensions")
            layout = (*shape, num_kv_heads, self.block_size)
            self.kv_scales = torch.empty(layout, dtype=torch.float32, device="cuda")
            dtype = torch.int8
        else:
            layout = (*shape, self.block_size, num_kv_heads)
        self.kv_cache = torch.empty((*layout, head_dim), dtype=dtype, device="cuda")
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                if quantized:
                    module.k_scale = self.kv_scales[0, layer_id]
                    module.v_scale = self.kv_scales[1, layer_id]
                layer_id += 1

    #将表格长度填充到一样长度
    #A: [3, 7, -1]
    #B: [1, 5,  8]到-1就停了
    def prepare_block_tables(self, seqs:Sequence):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs] 
        block_tables = torch.tensor(block_tables, dtype = torch.int32, pin_memory = True).cuda(non_blocking = True)
        return block_tables
    
    #为prefill阶段准备kvcache位置
    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables, seqs)
        return input_ids, positions

    def prepare_decode(self, seqs, verify):
        # 每个有效 decode 请求恰好占一行；换批或抢占后重新绑定。
        ids = tuple(s.seq_id for s in seqs)
        if ids != self.bound_seqs:
            # 原位置仍有效的连续前缀不搬运。换位时先收集后写入，避免状态覆盖。
            start = 0
            for row, seq in enumerate(seqs):
                if seq.linear_row != row:
                    break
                start += 1
            if start < len(seqs):
                for layer in self.linear_layers:
                    layer.bind_decode_state(seqs[start:], start)
                for row in range(start, len(seqs)):
                    seqs[row].linear_row = row
            self.bound_seqs = ids

        n = len(seqs)
        width = max(len(s.block_table) for s in seqs)
        rows = [[s.last_token for s in seqs], [len(s) - 1 for s in seqs],
                [s.block_table[-1] * self.block_size + s.last_block_num_tokens - 1 for s in seqs],
                [len(s) for s in seqs]]
        data = [v for row in rows for v in row]
        for s in seqs:
            data.extend(s.block_table)
            data.extend([-1] * (width - len(s.block_table)))
        packed = torch.tensor(data, dtype=torch.int32, device="cpu", pin_memory=True).cuda(non_blocking=True)
        tokens, positions, slots, lengths = packed[:4*n].view(4, n).unbind()
        if verify:
            draft = torch.tensor([s.draft_token for s in seqs], device="cpu", dtype=torch.int32,
                                 pin_memory=True).cuda(non_blocking=True)
            tokens = torch.stack((tokens, draft), 1).flatten()
            positions = torch.stack((positions, positions + 1), 1).flatten()
            slots = torch.stack((slots, slots + 1), 1).flatten()
            lengths = lengths + 1
        set_context(False, slot_mapping=slots, context_lens=lengths,
                    block_tables=packed[4*n:].view(n, width), seqs=seqs)
        get_context().verify = verify
        return tokens, positions

    @torch.inference_mode()
    def capture_cudagraph(self):
        if self.backend == "sdpa":
            return
        # 只捕获精确的批大小，不让填充行改写真实的 KV 或 DeltaNet 状态。
        width = (self.config.max_model_len + self.block_size - 1) // self.block_size
        pool = None
        sizes = {self.capacity, 1024, 896, 768, 640, 512, 384, 256, 192, 128, 96, 64, 48, 32, 16, 8, 4, 3, 2, 1}
        for n in sorted(sizes, reverse=True):
            if n > min(self.capacity, self.config.num_kvcache_blocks):
                continue
            stride = 2 if self.config.speculative else 1
            inputs = torch.zeros(4, stride * n, dtype=torch.int32, device="cuda")
            tokens, positions, slots, lengths = inputs.unbind()
            tables = torch.zeros(n, width, dtype=torch.int32, device="cuda")
            tables[:, 0] = torch.arange(n, device="cuda")
            lengths = lengths[:n]
            slots[::stride].copy_(tables[:, 0] * self.block_size)
            if stride == 2:
                slots[1::2].copy_(slots[::2] + 1)
                positions[1::2].fill_(1)
            lengths.fill_(stride)
            temps = torch.ones(n, device="cuda", dtype=torch.float32)
            set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=tables)
            get_context().verify = self.config.speculative
            self._forward(tokens, positions, temps)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                logits = self._forward(tokens, positions, temps)
            pool = graph.pool()
            self.graphs[n] = (graph, tokens, positions, slots, lengths, tables, logits, temps)
            reset_context()

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures


    def _forward(self, ids, positions, temps):
        ctx = get_context()
        hidden = self.model(ids, positions)
        if ctx.is_prefill and not self.config.speculative and all(
            s.num_cached_tokens + s.num_scheduled_tokens < len(s) for s in ctx.seqs
        ):
            # 续块只写 KV 和递推状态，不需要词表投影和采样。
            return None
        logits = self.model.compute_logits(hidden)
        if not self.config.speculative:
            return logits
        sampled = self.sampler(logits, temps.repeat_interleave(2) if ctx.verify else temps)
        shifted = sampled
        if ctx.is_prefill:
            shifted = ids.roll(-1)
            shifted[ctx.cu_seqlens_q[1:] - 1] = sampled
            for i, seq in enumerate(ctx.seqs):
                end = seq.num_cached_tokens + seq.num_scheduled_tokens
                if end < len(seq):
                    shifted[ctx.cu_seqlens_q[i + 1:i + 2] - 1] = seq[end]
        draft_hidden = self.model.mtp(self.model.model.language_model, shifted, hidden, positions)
        if ctx.verify:
            # 确定性提案。主模型采样与提案相同时才使用第二个位置。
            first = sampled[::2]
            accept = first == ids[1::2]
            bonus = torch.where(accept, sampled[1::2], -1)
            for live, candidate in ctx.pending:
                mask = accept.view(-1, *([1] * (live.ndim - 1)))
                torch.where(mask, candidate, live, out=live)
            ctx.pending.clear()
            draft_hidden = torch.where(accept[:, None], draft_hidden[1::2], draft_hidden[::2])
        else:
            first = sampled
            bonus = torch.full_like(first, -1)
        draft = self.model.compute_logits(draft_hidden).argmax(-1)
        return torch.stack((first, bonus, draft), 1)

    @torch.inference_mode()
    def run_model(self, input_ids, positions, is_prefill, temperatures):
        ctx = get_context()
        eager = is_prefill or (self.config.speculative and not ctx.verify)
        entry = None if eager else self.graphs.get(len(ctx.context_lens))
        if entry is None or ctx.block_tables.size(1) > entry[5].size(1):
            return self._forward(input_ids, positions, temperatures)
        graph, tokens, pos, slots, lengths, tables, logits, temps = entry
        if ctx.verify:
            temps.copy_(temperatures)
        tokens.copy_(input_ids)
        pos.copy_(positions)
        slots.copy_(ctx.slot_mapping)
        lengths.copy_(ctx.context_lens)
        tables[:, :ctx.block_tables.size(1)].copy_(ctx.block_tables)
        graph.replay()
        return logits

    def read_tokens(self, tokens):
        return tokens.tolist()

    # 组好输入并前向，主卡采样后返回新token
    def run(self, seqs:list[Sequence], is_prefill = True, allow_verify=True):
        if is_prefill:
            self.bound_seqs = ()
        verify = self.config.speculative and not is_prefill and allow_verify and all(
            s.draft_token is not None and len(s) % self.block_size != 0
            and s.num_completion_tokens + 2 <= s.max_tokens
            and len(s) + 1 < self.config.max_model_len for s in seqs)
        if verify:
            self.proposed = len(seqs)
        else:
            self.proposed = 0
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs, verify)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill, temperatures)
        if logits is None:
            # 保持各阶段独立计时，避免将异步预填充时间记入下一轮解码。
            torch.cuda.current_stream().synchronize()
            token_ids = [None] * len(seqs)
        elif self.config.speculative:
            token_ids = self.read_tokens(logits)
        else:
            token_ids = self.read_tokens(self.sampler(logits, temperatures)) if self.rank == 0 else None
        reset_context()
        return token_ids
