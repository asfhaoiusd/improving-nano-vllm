# Nano-vLLM

轻量离线推理引擎，从零实现 vLLM 的核心路径。约 1500 行 Python，目前只支持 Qwen3。用中文回答。

## 先读哪里

讲解或改代码时，按调用链走，不要从 `model_runner.py` 或 `layers/linear.py` 开头：

1. `example.py`、`nanovllm/sampling_params.py`、`nanovllm/config.py`
2. `nanovllm/engine/llm_engine.py`：`add_request` → `step` → `generate`
3. `nanovllm/engine/sequence.py`、`nanovllm/engine/scheduler.py`
4. `nanovllm/engine/block_manager.py`
5. `nanovllm/utils/context.py`、`nanovllm/engine/model_runner.py`
6. `nanovllm/models/qwen3.py`、`nanovllm/layers/attention.py`、`nanovllm/layers/sampler.py`

`LLM` 是 `LLMEngine` 的空子类。张量并行（`layers/linear.py`、`layers/embed_head.py`）只在单卡路径讲清楚后再碰。

## 不变量

- 一条序列的状态只有 `WAITING`、`RUNNING`、`FINISHED`。
- 同一轮调度要么 prefill，要么 decode，不会混在一个 batch 里。
- Prefill 可以分块；decode 时每条序列只算 1 个新 token。
- KV cache 按块管理，默认块大小 256，且必须是 256 的倍数。
- 前缀缓存用 token 块的 xxhash，复用已算过的块。
- 显存不够时抢占正在跑的序列，释放其 KV 块并放回等待队列。
- `enforce_eager=True` 关闭 CUDA graph。`tensor_parallel_size` 取 1 到 8。
- 采样温度必须大于 0，没有 greedy 采样。

## 改代码

保持短小、直接。匹配现有风格：dataclass、少量类型标注、少注释、少抽象。行为变化落在已有的调度器、块管理器或模型层上，不要另起一套并行实现。

只改任务碰到的文件。不要顺手加服务接口、新模型、测试框架或与当前改动无关的重构。

## 运行

需要本地模型目录、CUDA、Python 3.10–3.12。入口是 `example.py` 和 `bench.py`。没有 GPU 或权重时，把调用链讲清楚，不要假装已经跑过推理。
