"""两层随机权重练习。跳过下载、分布式初始化、显存规划和图捕获。"""
from types import SimpleNamespace

import torch

from nanovllm_improving.engine.llm_engine import LLMEngine
from nanovllm_improving.engine.model_runner import ModelRunner
from nanovllm_improving.engine.scheduler import Scheduler
from nanovllm_improving.kernel.attention import select_backend
from nanovllm_improving.layer.sampler import Sampler
from nanovllm_improving.models.qwen3_5 import Qwen3_5ForConditionalGeneration


def build(batch, length):
    hf = SimpleNamespace(
        hidden_size=256, intermediate_size=512, vocab_size=4096, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], rms_norm_eps=1e-6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        rope_parameters={"rope_theta": 10000, "mrope_section": [3, 3, 2]},
        linear_conv_kernel_dim=4, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=64, linear_value_head_dim=64, tie_word_embeddings=False,
    )
    blocks = batch * ((length + 255) // 256)
    config = SimpleNamespace(hf_config=hf, max_num_seqs=batch, max_num_batched_tokens=16384,
                             kvcache_block_size=256, num_kvcache_blocks=blocks,
                             eos=-1, speculative=False)
    runner = ModelRunner.__new__(ModelRunner)
    runner.config, runner.block_size = config, 256
    runner.rank, runner.world_size = 0, 1
    runner.graphs, runner.bound_seqs = {}, ()
    runner.backend = select_backend("auto")
    runner.sampler = Sampler()
    runner.model = Qwen3_5ForConditionalGeneration(hf).to("cuda", torch.bfloat16)
    linear, full = runner.model.model.language_model.layers
    runner.linear_layers = [linear.linear_attn]
    linear.linear_attn.allocate_decode_state(batch)
    full.self_attn.backend = runner.backend
    full.self_attn.k_cache, full.self_attn.v_cache = torch.empty(
        2, blocks, 256, 2, 64, dtype=torch.bfloat16, device="cuda")
    engine = LLMEngine.__new__(LLMEngine)
    engine.seqs = {}
    engine.model_runner = runner
    engine.scheduler = Scheduler(config)
    return engine
