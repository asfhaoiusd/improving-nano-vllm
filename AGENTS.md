# improving-nano-vllm

分页 KV 的离线推理引擎，包名 `nanovllm_improving`。文本模型按 Qwen3.5 写。用中文回答。

## 先读哪里

讲解或改代码时按调用链走，不要从 `model_runner.py` 或 `kernel/` 开头：

1. `example.py`、`run_9b.py`、`nanovllm_improving/sampling_params.py`、`nanovllm_improving/config.py`
2. `nanovllm_improving/llm.py`、`nanovllm_improving/engine/llm_engine.py`：`add_sequence` → `_step_events`。单轮由 `step` 取统计，批量生成由 `generate` 消费 `stream`
3. `nanovllm_improving/engine/sequence.py`、`nanovllm_improving/engine/scheduler.py`
4. `nanovllm_improving/engine/block_manager.py`
5. `nanovllm_improving/utils/context.py`、`nanovllm_improving/engine/model_runner.py`
6. `nanovllm_improving/models/qwen3_5.py`、`nanovllm_improving/kernel/`、`nanovllm_improving/layer/sampler.py`

`LLM` 是 `LLMEngine` 的空子类。学习笔记在 `study_document/计划书.md` 和 `study_document/qwen35手搓.md`。

## 不变量

- 一条序列的状态只有 `WAITING`、`RUNNING`、`FINISHED`。
- `schedule` 返回 `(prefill_seqs, decode_seqs)`。同一轮先排 decode，再用剩余的 `max_num_batched_tokens` 做分块 prefill。
- 分块条件只看本轮的 `prefill_seqs`。正在 decode 的序列不算「已经排过别人」。
- 每轮最多安排 128 条 prefill。有 decode 时，`mixed_prefill_tokens` 默认再把 prefill 限制在 4096 个 token 内。设为 0 关闭该限制和长短分批策略，全局预算仍生效。
- `_step_events` 先执行并交付 decode，再执行 prefill。两阶段分开前向。prefill 的 token 数在 `postprocess` 前统计，decode 按实际新增的 token 数统计。普通模式的纯中间分块跳过词表投影和采样。
- 调度时每条 decode 先占 1 个 token。循环结束后用 `extendleft(reversed(decode_seqs))` 一次性恢复队列顺序。扣除 prefill 后，预算须能容纳整批双位置验证才能启用 MTP 验证。

## 缓存和执行

- 分页 KV 块默认 256 个 token，块大小必须是 256 的倍数。主干仅为 `full_attention` 层分配 KV，开启 MTP 时另计一层。默认沿用模型精度，`kv_cache_dtype="int8"` 使用 Triton 量化写入和分页解码。
- Gated DeltaNet 的卷积尾部和递推状态按序列维护。含 `linear_attention` 的模型禁用 xxhash 前缀复用，因为 KV 块没有对应的 DeltaNet 状态快照。抢占时释放 KV、清理两类状态并将请求放回等待队列。
- `attention_backend="auto"` 依次尝试 Hopper 上兼容的 FA3、FA2、PyTorch SDPA。显式指定不可用的 FA2 或 FA3 会报错。
- `enforce_eager=True` 关闭 CUDA Graph。SDPA 跳过捕获。普通 decode 和 MTP 验证按精确批大小重放，未命中或块表过宽时走 eager。prefill 和 MTP 未验证的轮次也走 eager。
- `speculative=True` 启用单步 MTP，需要对应权重，限单卡、最多 16 条并发。检查整批候选、分页边界、上下文和输出余量。仅接受候选时提交第二位置的卷积和递推状态，输出仍须遵守 EOS 和长度上限。
- 采样温度必须大于 0。模型名可以是本地目录，或 Hugging Face 仓库名 `Qwen/Qwen3.5-4B`。
- 算子只放在 `nanovllm_improving/kernel/`。模型层从这里调用，不要在 `models/qwen3_5.py` 里直接 import `flash_attn` 或 `flash_qla`。
- Prefill 的线性注意力优先用 FlashQLA 的 `chunk_gated_delta_rule`。已发布的 FlashQLA 没有 decode 核，逐步生成用 `flash-linear-attention` 的递推核。没有这些包时退回 PyTorch。

## 改代码

保持短小、直接。匹配现有风格：dataclass、少量类型标注、少注释、少抽象。行为变化落在已有的调度器、块管理器、kernel 或模型层上，不要另起一套并行实现。

只改任务碰到的文件。不要顺手加服务接口、测试框架或与当前改动无关的重构。

视觉塔和视频尚未接入。加载时跳过视觉权重，只有关闭投机解码时才跳过 MTP 权重。视觉方案见 `study_document/qwen35手搓.md` 第 11 节。

## 运行

使用 Python 3.10–3.12 和 `nanovllm` conda 环境，不要用 base。在仓库根目录运行，按改动选择检查。

- 调度用 `python -m tests.check_schedule`，无需 GPU 或模型权重。
- 预填充和 KV 用 `python -m tests.check_prefill`、`python -m tests.check_kv`，需要 CUDA，KV 检查还需要 flash-attn。
- MTP 用 `python -m tests.check_mtp --model "$MODEL"`，将 `MODEL` 设为含 MTP 权重的 9B 模型目录。
- 4B 和 9B 推理入口分别是 `example.py`、`run_9b.py`。性能基准见 `benchmarks/`，时间线分析见 `profiling/README.md`。

缺少 GPU 或权重时，说明实际执行的检查。引用 `study_document/` 的 H100 数据时注明是历史实验。4B 的 bf16 权重约 8GB，8GB 卡放不下 KV。
