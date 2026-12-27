# 用 Profiling 定位推理瓶颈

先读 [demo.py](demo.py)，再看 [capture.py](capture.py) 如何采集，最后用 [decode.py](decode.py) 研究引擎。所有命令从仓库根目录执行。采集用 PyTorch，自带的 [analyze.py](analyze.py) 只需要标准库。

## 从一张表看完整推理

在仓库根目录执行。需要 CUDA 和项目依赖，使用支持 Qwen3.5 的 Transformers。无需下载权重即可练习。

```bash
python -m profiling.stages --tiny --batch 2 --input 64 --output 4
```

[stages.py](stages.py) 预热一批，关闭 Profiler 运行三批取中位数，最后单独采集一批。[tiny.py](tiny.py) 用随机权重构造两层模型，分别执行 DeltaNet 和完整注意力，复用项目调度器、分页 KV、模型前向及采样。跳过分词、权重加载、分布式初始化、显存规划和 CUDA Graph。只用来练习读表，不代表 4B 或 9B 的性能。

终端最后一行给出本次目录。打开其中的 `report.txt` 看阶段和算子排行，`stages.csv` 适合表格软件，`trace.json` 可在 [Perfetto](https://ui.perfetto.dev/) 搜索 `prefill/total`、`decode/total`。输出保存在本机 `profiling/runs/`，不提交到 Git。

### 先读报告的前两行

第一行记录模型、注意力后端、执行模式、批大小和输入输出长度。第二行展示未采集时的墙钟耗时，单位 ms。各列分别取中位数。

| 阶段 | 计时边界 |
|---|---|
| input | 请求入队，传入文本时包括分词 |
| prefill | 调度到产出首 token，含采样、读回和后处理 |
| decode/step | 后续整批生成耗时除以步数，包括首次绑定状态和最后一步释放 KV |
| output | 整理已完成请求，真实模型还会将生成的 token 转成文本 |
| batch | 从入队到输出完成，不含启动、加载权重或图捕获 |

### 再读累计表

上面的练习每条输出 4 个 token。首个来自 prefill，所以 `decode/total` 的 calls 应为 3。每层都有 MLP，因此 prefill 的 mlp 调用 2 次、decode 调用 6 次。批量执行不会让次数再乘 2。

- **CPU total** 包含子调用与等待，**CPU self** 排除子调用。**CUDA total** 是 PyTorch 归属到该区间的设备工作累计时间。三列单位都是 μs。CPU 与 GPU 可重叠，父子行也有包含关系，不能直接求和。
- 比较一次调用时用累计值除以 calls。比较每个 Decode 步时，用该阶段累计值除以 `decode/total` 的 calls。采集本身会增加开销，判断速度请看未采集的基线。
- 最后四张表按阶段分别列出 Self CPU、Self CUDA 前十。按 CPU 调用树归属算子，未关联到 CPU 算子的 GPU 工作可能缺失。CUDA total 为零时也要检查时间线。

| 从上往下看 | 适合验证的问题 |
|---|---|
| schedule、kv.allocate、kv.may_append | 哪一步申请了新页？may_append 仅表示检查是否需要追加 |
| prepare_prefill、prepare_decode、bind_decode_state | 第一次解码和稳定解码有什么区别？ |
| run_model、embedding、rotary_embedding、rmsnorm | 模型前向中哪些阶段重复调用？ |
| full_attention → attention | 含投影的整层与内部 KV 写入、注意力计算相差多少？ |
| deltanet → prefill_conv / causal_conv1d_update、gated_delta_rule、gated_norm | 卷积和递推在两阶段分别占多久？ |
| mlp、lm_head | 改变输入长度时哪个更敏感？ |
| prepare_sample、sampling、read_tokens | 采样与结果读回分别用了多久？读回还可能等待之前的 GPU 任务 |
| postprocess、kv.hash_blocks、kv.deallocate | 哪一步释放了请求？哈希函数被调用不代表启用了前缀缓存 |

### 换成真实模型

单卡空闲时，将 MODEL 改为含配置、分词器和权重的本地目录。先用 eager 看模型内部，再用默认配置看图重放。

```bash
MODEL=/path/to/Qwen3.5-9B
python -m profiling.stages --model "$MODEL" --batch 1 --input 128 --output 5 --eager
python -m profiling.stages --model "$MODEL" --batch 1 --input 128 --output 5
python -m profiling.stages --model "$MODEL" --prompt "用一句话解释分页缓存" --output 5 --eager
```

默认使用随机 token。传入原始文本时覆盖输入长度，不套用聊天模板。为分离阶段，只测等长、单轮预填充、无 MTP 的整批请求，总输入不超过 16384 token。图重放时 Decode 的 Python 层标记可能缺失，可在 run_model 下找 cudaGraphLaunch。大量输出会使时间线很大，入门建议先用 4–8 个 token。

## 练习一 · 为什么读一个数字会很慢？

先预测一下。每步都算 32 次矩阵乘法，只在最后读一次标量，和每次都用 `.item()` 读取标量，哪个版本单次读取更慢？哪个版本整步更慢？

```bash
python -m profiling.demo
python -m profiling.demo --sync-each
python -m profiling.analyze profiling/runs/demo-cuda-*/trace.json
```

本实例可用 `/venv/main/bin/python` 代替 `python`。无 CUDA 时自动使用 CPU，也可以传 `--cpu`，再分析 `profiling/runs/demo-cpu-*/trace.json`。CPU 模式适合练习读表，无法观察 CUDA 异步等待。

每次运行会在 `profiling/runs/` 下生成独立目录。先看 `report.txt` 第一行，记录预热 8 步后、关闭 Profiler 时 24 步的中位数。再看后面的两张表，分别按 Self CPU、Self CUDA 排序。最后打开 `trace.json` 看另外 5 步的时间线。采集开销会放大短操作，尤其要留意第一步。

### 本机 H100 NVL 一次练习的结果

| 指标 | 最后读一次 | 每次都读 |
| --- | ---: | ---: |
| 未采集时的单步中位数 | 0.684 ms | 1.166 ms |
| 采集的 5 步内 GPU kernel 次数 | 160 | 160 |
| CPU 上 read_one_number 次数 | 5 | 160 |
| 采集期间单次读回区间中位数 | 304.73 μs | 28.71 μs |
| 采集期间全部 GPU kernel 累计 | 3.199 ms | 3.145 ms |

只在最后读时，CPU 能提前提交计算，最后一次读取可能等到前面排队的任务都完成。每次读时，CPU 每轮都得等结果再提交下一次计算。**单次等待短了，等待次数却增加了 32 倍。** 此例还增加了索引和标量转换开销。不要把耗时差全部归因于数据传输。练习使用合成 FP32 输入，服务未停，数据只用于学习。

### 在时间线上亲自验证

1. 将两个 `trace.json` 分别保存到本地，在 [Perfetto](https://ui.perfetto.dev/) 选择 Open trace file 打开。只做命令行分析也可以。
2. 搜索 `step_2`，放大到这一步。找 CPU 线程下的 `matmul_loop` 和 `read_one_number`。观察 `aten::item` 附近的等待。
3. 对齐下方 GPU Stream，比较连续两个矩阵乘法之间的间隔。查找 CPU 等待时 GPU 是否仍在执行。多条流要一起看。
4. 对照 `analyze` 输出。CPU 标记包含子调用和等待，父子区间不可相加。Self 排除子调用，Total 包含子调用。GPU 占比分母是所有 kernel 时长之和，不含拷贝和空闲，也不扣除并发重叠。即使某个 kernel 占 100%，GPU 仍可能有空闲。

## 练习二 · 从调度到一个新 token

需要空闲的单张 CUDA GPU、项目推理依赖和完整的本地 Qwen3.5 权重。脚本不下载模型、不停止服务。空闲显存低于 90% 时会退出。该阈值用于减少其他任务干扰，不能保证模型一定放得下。

```bash
MODEL=/root/h100-compare/model
python -m profiling.decode --model "$MODEL" --batch 1
python -m profiling.decode --model "$MODEL" --batch 1 --eager
python -m profiling.decode --model "$MODEL" --batch 8
python -m profiling.analyze profiling/runs/decode-*/trace.json
```

上面的模型目录适用于当前实例。其他机器改为本地权重路径。本实例若使用之前对照实验的环境，可先执行以下两行，再运行上面的命令。

```bash
export PATH="/venv/main/bin:$PATH"
export PYTHONPATH="/root/h100-compare/deps:/venv/main/lib/python3.14/site-packages/vllm/vllm_flash_attn${PYTHONPATH:+:$PYTHONPATH}"
```

固定随机输入长度 128，温度 0.1，忽略 EOS，不开投机解码。先走一次 Prefill，生成第一个 token。之后每步检查 Prefill 数量为零且生成 token 数等于批量。预热、计时和采集在同一请求上依次推进，上下文逐步增长。比较同批量同窗口的运行结果。B8 每步产出 8 个 token，不能把整步延迟当作每个请求只花了八分之一的时间。

按 [LLMEngine.step](../nanovllm_improving/engine/llm_engine.py) → [Scheduler](../nanovllm_improving/engine/scheduler.py) → [ModelRunner.run](../nanovllm_improving/engine/model_runner.py) 阅读。标记只在采集进程里临时添加。

| 时间线标记 | 先看什么 | 下一步验证 |
| --- | --- | --- |
| schedule、postprocess | GPU 在两步之间是否空闲 | 比较 B1、B8 的 CPU 时间和 GPU 间隙 |
| prepare_decode、prepare_sample | 是否反复创建或拷贝 Tensor | 展开 copy、分配和 CUDA API 事件 |
| run_model | 有无 CUDA Graph 回放，GPU 上哪些 kernel 累计最久 | 固定 B1 对比默认和 eager，确认时间线上是否出现图回放 |
| sampling | 采样算子调用和耗时 | 查找该区间之后的 tolist、拷贝及同步，区分采样和读回 |

图回放时 Python 层不会重新逐层执行。若看不到模型内部的 Python 调用，用 eager 辅助定位，再回到默认模式验证。看到矩阵乘法耗时高，只能说明它值得研究。要判断是否受带宽限制，还需要带宽或计算吞吐等硬件指标。

## 练习三 · 写下一个可以验证的假设

选一个热点，记录模型、批量、后端和未采集时的 ms/step。写下要改变的一个因素，预测时间线会怎样变化，再运行对照。比如关闭图回放后，如果 CPU 提交次数增加、GPU 空隙也增加，而且未采集时单步变慢，就有证据支持提交开销影响了这组负载。若 GPU 始终连续忙碌，继续查看执行最久的 kernel。

最后用 [9B 基准](../benchmarks/bench_9b.py) 复测端到端吞吐，并运行相应的正确性检查。单独分析自己的引擎还无法解释与 vLLM 的全部差距。
