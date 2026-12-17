import os
from dataclasses import dataclass
from huggingface_hub import snapshot_download
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    kv_cache_dtype: str = "auto"

    attention_backend: str = "auto"
    speculative: bool = False
    mixed_prefill_tokens: int = 4096

    def __post_init__(self):
        if self.mixed_prefill_tokens < 0:
            raise ValueError("mixed_prefill_tokens must be nonnegative")
        if self.speculative and self.tensor_parallel_size != 1:
            raise ValueError("MTP requires one GPU")
        if self.kv_cache_dtype not in ("auto", "int8"):
            raise ValueError("kv_cache_dtype must be auto or int8")
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        # 本地目录直接用。仓库名则从 Hugging Face 拉到缓存，再把缓存目录交给后面的权重加载。
        if not os.path.isdir(self.model):
            self.model = snapshot_download(repo_id=self.model)
        loaded = AutoConfig.from_pretrained(self.model)
        # Qwen3.5 的层配置在 text_config 里，外层是视觉和文本的总配置。
        self.hf_config = getattr(loaded, "text_config", loaded)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
