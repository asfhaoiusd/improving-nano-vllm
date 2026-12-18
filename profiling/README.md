# 用 Profiling 定位推理瓶颈

先读 [demo.py](demo.py)，再看 [capture.py](capture.py) 如何采集，最后用 [decode.py](decode.py) 研究引擎。所有命令从仓库根目录执行。采集用 PyTorch，自带的 [analyze.py](analyze.py) 只需要标准库。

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
