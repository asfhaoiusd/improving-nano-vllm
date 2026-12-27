# improving-nano-vllm

**一个基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的 Qwen3.5 离线文本推理引擎。** 它在单张 NVIDIA GPU 上批量生成文本，并提供基准测试和性能分析工具，帮助开发者定位从输入提示词到逐个生成 token 的耗时。

仓库提供 [Qwen3.5-4B 示例](example.py) 和 [Qwen3.5-9B 单卡推理脚本](run_9b.py)。你可以直接输入问题，也可以从文件读入一批请求。Python 包名为 `nanovllm_improving`，支持批量生成和流式返回。目前只处理文本，主要性能实验在 H100 NVL 上完成。

## 项目解决哪些问题

| 推理中的问题 | 引擎如何处理 | 从哪里读代码 |
| --- | --- | --- |
| 长提示词进入队列时，正在生成的回答容易停顿 | 优先执行解码（Decode），再用剩余预算分块处理新输入（Prefill） | [请求调度](nanovllm_improving/engine/scheduler.py) |
| Qwen3.5 的两类注意力需要保存不同的历史信息 | 完整注意力使用分页 KV 缓存，Gated DeltaNet 按请求保存卷积和递推状态 | [模型实现](nanovllm_improving/models/qwen3_5.py) |
| 每生成一个 token 都要重复提交大量 GPU 操作 | 批量执行 DeltaNet，用 CUDA Graph 重放解码计算，并用 Triton 融合部分算子 | [模型执行](nanovllm_improving/engine/model_runner.py) · [算子](nanovllm_improving/kernel/) |
| 长上下文占用大量显存 | 可选 INT8 分页 KV 缓存，按 token 和 KV 头量化 | [量化实现](nanovllm_improving/kernel/quant_kv.py) |
| 如何减少生成同样长度回答所需的解码轮数 | 可选单步 MTP 投机解码，候选通过验证时，一轮最多输出两个 token | [验证与状态更新](nanovllm_improving/engine/model_runner.py) |

## 一次优化能快多少

以 CUDA Graph 为例。在单张 H100 NVL 上运行 Qwen3.5-9B，每条输入 128 个 token、输出 4 个 token。首个 token 在 Prefill 阶段生成，后续 3 步用于测量 Decode。下表取关闭 Profiler 后三轮测试的中位数。

| 同时提交的请求数 | Eager 每步 Decode | CUDA Graph 每步 Decode | Decode 加速倍数 |
| ---: | ---: | ---: | ---: |
| 1 | 30.04 ms | 8.30 ms | 3.62× |
| 8 | 30.94 ms | 9.63 ms | 3.21× |

两组 Prefill 耗时的变化都小于 0.5%。引擎只在解码阶段重放图，所以表中的加速倍数仅适用于这次短输出实验的 Decode 阶段。[查看完整实验、算子排行和原始数据](study_document/9B-profiling.md)。

- **运行模型** → [准备环境和运行 4B](#快速开始) · [批量运行 9B](#h100-单卡推理)
- **学习推理原理** → [Qwen3.5 模型笔记](study_document/qwen35手搓.md) · [学习计划](study_document/计划书.md)
- **复现实验** → [分阶段 Profiling 教程](profiling/README.md) · [各项优化收益与 vLLM 对照](study_document/inference-results.md)

## 快速开始

在仓库根目录执行以下命令。项目声明支持 Python 3.10–3.12，需要 CUDA 和兼容的 PyTorch。Qwen3.5-4B 的 bf16 权重大约 8GB，再加上 8 层 KV，8GB 卡放不下。

```bash
conda create -n nanovllm python=3.12 -y  # 已有环境可跳过
conda activate nanovllm
pip install torch transformers huggingface_hub safetensors xxhash flash-attn
pip install flash-qla flash-linear-attention
python example.py
```

`example.py` 使用 `Qwen/Qwen3.5-4B`，`enforce_eager=True`。第一次运行会从 Hugging Face 下载权重。

## H100 单卡推理

[推理性能测试记录](study_document/inference-results.md) 按技术列出优化前后数据，并对照项目历史结果和本地 vLLM 实测的吞吐、首 token 延迟和后续出词间隔。

[长序列与多请求实测](study_document/H100-long.md)覆盖 2K、8K、32K 输入和 1、8、32 条请求，附原始数据和复现命令。

[查看推理加速实测汇总](study_document/H100-performance.md)，对比单请求、各项算子优化、版本升级和大批量吞吐。

H100 NVL 单卡已实测 Qwen3.5-9B 文本生成。详见 [自 7fd82ba 以来的代码改动、测试条件与性能数据](study_document/H100.md)。

在配好 PyTorch、FlashAttention 2 和 [H100 可选依赖](pyproject.toml) 的环境中执行以下命令。将模型路径换成本地包含配置、分词器和权重分片的目录。

```bash
MODEL=/workspace/models/Qwen3.5-9B
python run_9b.py --model "$MODEL" "请简要解释分页 KV 缓存。"
python run_9b.py --model "$MODEL" --kv-cache-dtype int8 --batch-size 768 --prompts-file prompts.txt
```

`prompts.txt` 每个非空行是一条请求。默认使用模型原生 KV 精度，添加 `--eager` 可关闭解码图。`--batch-size` 默认 768，允许 1–1024，实际并发还受请求数和显存预算限制。INT8 KV 可节省显存，但量化可能改变输出。

`run_9b.py` 要求套用聊天模板后的最长输入加上 `--max-tokens`（默认 128）不超过 4096 个 token。测试更长输入请使用基准脚本，例如 `python -m benchmarks.bench_9b --model "$MODEL" --case 32768 128 --batches 1 8`。

## FlashAttention 3 与单步 MTP

以下命令沿用上面的 `MODEL`。只想测试 MTP 时可省略 `--attention-backend fa3`，让引擎自动选择后端。

```bash
python run_9b.py --model "$MODEL" --attention-backend fa3 --speculative "从1数到100，用逗号分隔。"
python -m benchmarks.bench_9b --model "$MODEL" --attention-backend fa3 --speculative --batches 1 2 4 --output 128
python -m tests.check_mtp --model "$MODEL"
```

默认 `--attention-backend auto` 在 Hopper 上优先使用兼容的 `_vllm_fa3_C` 扩展（37 参数版 `fwd`），其次选择 FA2，最后回退到 PyTorch SDPA。安装 flash-attn 2 不包含该 FA3 扩展。显式指定 `fa2` 或 `fa3` 时，后端不可用会报错。INT8 KV 的 decode 仍由 Triton 执行。

普通 decode 和 MTP 验证只在批大小与已捕获的 CUDA Graph 完全一致且块表宽度可容纳时重放。其余情况直接执行，包括 prefill 和未进行验证的 MTP 轮次。SDPA 后端不捕获图。

投机解码默认关闭。开启后需要带一层 mtp 权重的 Qwen3.5 文本模型，限单卡，最多同时运行 16 条请求以控制临时递推状态开销。MTP 用主模型隐状态和下一个 token 的嵌入预测一个候选。主模型并行验证两个位置，第一位置按原温度采样，匹配候选时才输出第二位置的采样结果并提交对应的卷积和递推状态。拒绝时下轮覆盖无效的 KV 槽位。批内任一请求缺少候选、跨页、上下文或输出余量不足，或整批调度预算不足时整批退回单步。随机采样消耗的随机数会变化，同种子不保证逐字相同。

`tests/check_mtp.py` 用低温数数任务比较单步、强制拒绝和正常投机的输出，覆盖分块 prefill、分页边界及换批。吞吐增益受候选接受率影响，大批量请另测普通模式。

## 调度：decode 优先的分块 prefill

流式生成先交付本轮解码结果，再执行预填充。每轮最多安排 128 条预填充请求。两阶段共用 `max_num_batched_tokens`。有解码请求时，预填充默认每轮最多处理 4096 个 token，纯预填充时仍可用满全局预算。队首先到的短请求可以先完成，无需等待后续长输入一起运行。

`benchmarks/bench_9b.py` 和 `run_9b.py` 可用 `--mixed-prefill-tokens` 调整上限，设为 0 可关闭新增的混合预算和长短分批策略。Python 接口使用 `LLM(..., mixed_prefill_tokens=4096)`。详见[实测对照与复现命令](study_document/H100-long.md#预填充算子和混合调度优化前后)。

进度条按这一轮真正跑过的阶段更新。`step` 分开返回 prefill 的 token 数、decode 实际输出的 token 数和各自的耗时。只跑了一种时，另一行保持上一次的值。

## 模型：Qwen3.5 文本主干

`example.py` 使用 `Qwen/Qwen3.5-4B`，`run_9b.py` 使用本地 Qwen3.5-9B。仓库名不是本地目录时，用 `snapshot_download` 拉到缓存，再读 safetensors。配置取外层的 `text_config`。

以 4B 为例，文本主干共 32 层，每 3 层 Gated DeltaNet 再接 1 层完整注意力，一共 24 层线性注意力、8 层完整注意力。完整注意力的 Q 是 16 头、KV 是 4 头，`head_dim` 是 256，只旋转 head 维的四分之一，并带输出门。主干只给这 8 层分配分页 KV。DeltaNet 不用块表，卷积尾巴和递推状态记在序列上。`lm_head` 是否与词嵌入共享权重由 `tie_word_embeddings` 决定，9B 使用独立输出层。加载时跳过视觉权重。默认跳过 `mtp` 权重，开启 `--speculative` 后加载 MTP 层并为其额外分配分页 KV。

**前缀缓存**目前对含线性注意力的模型关闭。仅复用 KV 块无法恢复同一位置的 DeltaNet 卷积和递推状态。请求被抢占时，引擎释放 KV 块、清除这两类状态，重新调度时从头计算。

线性注意力的 prefill 在 CUDA 上优先用 Qwen 的 FlashQLA（`flash_qla.chunk_gated_delta_rule`）。逐步生成优先使用 FLA 0.6.1 的原地递推接口，缺少相应算子时走兼容路径。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [example.py](example.py) 和 [run_9b.py](run_9b.py) | 4B 示例和 9B 推理入口 |
| [nanovllm_improving/](nanovllm_improving/) | 公共接口、配置和采样参数 |
| [engine/](nanovllm_improving/engine/) | 请求调度、序列状态、KV 块管理和模型执行 |
| [models/](nanovllm_improving/models/)、[layer/](nanovllm_improving/layer/)、[kernel/](nanovllm_improving/kernel/) | Qwen3.5 模型、采样层和底层算子 |
| [utils/](nanovllm_improving/utils/) | 执行上下文和权重加载 |
| [benchmarks/](benchmarks/) | 4B 基准和 9B 多批量性能测试 |
| [profiling/](profiling/README.md) | 对照 [9B 实测报告](study_document/9B-profiling.md) 读表，分析 Prefill、Decode 和算子时间线 |
| [tests/](tests/) | 调度、预填充、KV 缓存和 MTP 检查 |
| [study_document/](study_document/) | 学习笔记、性能报告和实验数据 |

在仓库根目录使用 `python -m` 运行基准和检查，确保能导入本地源码。

```bash
python -m tests.check_schedule  # CPU，无需模型权重
python -m tests.check_prefill   # CUDA
python -m tests.check_kv        # CUDA 和 flash-attn
python -m tests.check_mtp       # CUDA 和带 MTP 权重的 9B 模型
python -m benchmarks.bench      # 4B
python -m benchmarks.bench_9b --help
```

## 尚未实现的功能

- 图像和视频输入。视觉塔与语言模型的接入方案见 [Qwen3.5 笔记](study_document/qwen35手搓.md)。
- 混合注意力模型的前缀状态快照与复用、前缀钉住、LRU 淘汰、写时复制和抢占时将 KV 换到 CPU。
- 按已生成长度选择抢占对象、采样截断和多步投机解码。当前 MTP 每次提出一个候选 token。
