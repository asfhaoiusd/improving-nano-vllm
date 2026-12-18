# improving-nano-vllm

分页 KV 的离线推理引擎，包名 `nanovllm_improving`。文本模型按 Qwen3.5 写。用中文回答。

## 先读哪里

讲解或改代码时按调用链走，不要从 `model_runner.py` 或 `kernel/` 开头：

1. `example.py`、`nanovllm_improving/sampling_params.py`、`nanovllm_improving/config.py`
2. `nanovllm_improving/llm.py`、`nanovllm_improving/engine/llm_engine.py`：`add_sequence` → `step` → `stream` → `generate`
3. `nanovllm_improving/engine/sequence.py`、`nanovllm_improving/engine/scheduler.py`
4. `nanovllm_improving/engine/block_manager.py`
5. `nanovllm_improving/utils/context.py`、`nanovllm_improving/engine/model_runner.py`
6. `nanovllm_improving/models/qwen3_5.py`、`nanovllm_improving/kernel/`、`nanovllm_improving/layer/sampler.py`

`LLM` 是 `LLMEngine` 的空子类。学习笔记在 `study_document/计划书.md` 和 `study_document/qwen35手搓.md`。

## 不变量

- 一条序列的状态只有 `WAITING`、`RUNNING`、`FINISHED`。
- `schedule` 返回 `(prefill_seqs, decode_seqs)`。同一轮先排 decode，再用剩余的 `max_num_batched_tokens` 做分块 prefill。
- 分块条件只看本轮的 `prefill_seqs`。正在 decode 的序列不算「已经排过别人」。
- 模型分两次前向：先 `call("run", decode_seqs, False)`，再 `call("run", prefill_seqs, True)`。不要合成一个 kernel。
- decode 时每条序列只算 1 个新 token。`extendleft(reversed(decode_seqs))` 写在 decode 循环结束之后，只放回一次。
- 完整注意力的 KV 按块管理，默认块大小 256，且必须是 256 的倍数。只给 `layer_types == "full_attention"` 的层分配，Qwen3.5-4B 是 8 层，`head_dim` 是 256。
- Gated DeltaNet 的卷积尾巴和递推状态记在序列上，不进 `block_table`。
- 前缀缓存用 token 块的 xxhash。显存不够时抢占正在跑的序列，释放其 KV 块并放回等待队列。
- `enforce_eager=True` 关闭 CUDA graph。第一版不要给混合层录 CUDA graph。`tensor_parallel_size` 取 1 到 8，先把单卡讲清楚。
- 采样温度必须大于 0。模型名可以是本地目录，或 Hugging Face 仓库名 `Qwen/Qwen3.5-4B`。
- 算子只放在 `nanovllm_improving/kernel/`。模型层从这里调用，不要在 `models/qwen3_5.py` 里直接 import `flash_attn` 或 `flash_qla`。
- Prefill 的线性注意力优先用 FlashQLA 的 `chunk_gated_delta_rule`。已发布的 FlashQLA 没有 decode 核，逐步生成用 `flash-linear-attention` 的递推核。没有这些包时退回 PyTorch。

## 改代码

保持短小、直接。匹配现有风格：dataclass、少量类型标注、少注释、少抽象。行为变化落在已有的调度器、块管理器、kernel 或模型层上，不要另起一套并行实现。

只改任务碰到的文件。不要顺手加服务接口、测试框架或与当前改动无关的重构。

`llm_engine.py` 的 `step` 里还有对不上的名字：`scheduler_schedule`、`decode.tokens`、`num_schedule_tokens`、`call("run", prefill, True)`。碰到这条路径时先改成 `scheduler.schedule()`、`decode_tokens`、`num_scheduled_tokens`、`prefill_seqs`。prefill 的 token 数要在 `postprocess` 之前加总。

视觉塔、视频和 MTP 还没建。加载权重时可以跳过 `model.visual` 和 `mtp`。要做图像时读 `study_document/qwen35手搓.md` 第 11 节，不要假装已经接上。

## 运行

需要 Python 3.10–3.12。入口是 `example.py`、`benchmarks/bench.py` 和 `tests/check_schedule.py`。用 `nanovllm` 这个 conda 环境，不要用 base。

没有 GPU 或 Qwen3.5-4B 权重时，把调用链讲清楚，不要假装已经跑过正式推理。4B 的 bf16 权重约 8GB，8GB 卡放不下 KV。小配置上的前向可以在 CPU 上对形状。
