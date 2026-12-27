# Qwen3.5-9B 单卡分阶段实测

H100 NVL 上，CUDA Graph 使 **B1 每步 Decode 加速 3.62 倍，B8 加速 3.21 倍**。两组 Prefill 耗时差异都不到 0.5%。引擎只对 Decode 重放图，因此不能把这点 Prefill 波动归因于图重放。

## 先看未开启 Profiler 的计时

每条随机输入 128 token，输出 4 token。首个 token 由 Prefill 产出，余下 3 步 Decode 包括首次状态绑定和最后释放缓存。每个配置独立启动，预热一批后重复三批。各列分别取中位数，单位 ms。B8 每步同时生成 8 个 token。

| 原始三轮 | Prefill | Decode 每步 | 整批 | Decode 耗时降幅 |
|---|---:|---:|---:|---:|
| [B1 Eager](9B-profiling/b1-eager/baseline.csv) | 48.815 | 30.044 | 138.888 | 基线 |
| [B1 Graph](9B-profiling/b1-graph/baseline.csv) | 48.602 | 8.302 | 73.554 | 72.37% |
| [B8 Eager](9B-profiling/b8-eager/baseline.csv) | 50.913 | 30.941 | 144.157 | 基线 |
| [B8 Graph](9B-profiling/b8-graph/baseline.csv) | 50.783 | 9.628 | 79.608 | 68.88% |

整批计时从入队到输出转文本，包含调度、采样、读回和后处理，排除加载、分词和捕获图。B1 整批耗时下降 47.04%，B8 下降 44.78%。这是短生成窗口，不能外推稳定长输出吞吐。历史 B4 消融使用另一组长度和后端，见[性能总表](inference-results.md)。

## 再看 Eager 的模块耗时

下表取独立采集批次的 CUDA total，单位 ms。Decode 累计值除以 3，得到整批每步均值。点击行名可看 CPU 等待、调用次数和算子排行。

| 阶段 | DeltaNet | MLP | Full Attention | LM Head | 采样 |
|---|---:|---:|---:|---:|---:|
| [B1 Prefill](9B-profiling/b1-eager/report.txt) | 4.180 | 3.499 | 0.753 | 0.593 | 0.226 |
| [B1 Decode](9B-profiling/b1-eager/stages.csv) | 2.805 | 3.206 | 0.648 | 0.578 | 0.227 |
| [B8 Prefill](9B-profiling/b8-eager/report.txt) | 17.008 | 18.383 | 2.438 | 0.602 | 0.276 |
| [B8 Decode](9B-profiling/b8-eager/stages.csv) | 3.080 | 3.392 | 0.677 | 0.587 | 0.279 |

- **先看调用次数。** B1 和 B8 均执行 32 层。每步 24 次 DeltaNet、8 次 Full Attention、32 次 MLP。三步 Decode 的 MLP 行应有 96 次调用。
- **再找热点。** 两种批量下 Decode 最大的两个模块都是 MLP 和 DeltaNet。在 B8 Prefill 中，算子排行第一的 aten::mm 累计 26.92 ms。矩阵乘法分布在多个模块内，不能与模块行相加。
- **先验证再优化。** 可分别标记 MLP 的 gate、up、down 投影和 DeltaNet 输入投影，检验合并投影能否降低实际每步耗时。现有表格无法判定带宽是否饱和。

## 用时间线交叉验证 CUDA Graph

[B1 Graph 阶段表](9B-profiling/b1-graph/report.txt)中，Decode 的 run_model 只归属了 18.30 μs 的 CUDA 工作，覆盖三步。图内核没有完整归到 Python 调用树。read_tokens 还会等待此前提交的工作，不能把整段 CPU 时间都当成拷贝成本。[B8 Graph 阶段表](9B-profiling/b8-graph/report.txt)也有此现象。

[逐步时间线统计](9B-profiling/timeline.csv)显示 B1 两种模式每步都执行 1374 个 kernel。Graph 每步有一次 cudaGraphLaunch，Eager 为零。第二步的 kernel 覆盖时间分别为 7.754 和 7.837 ms。两者相近，配合未采集时的延迟差异，支持图重放减少了逐算子提交和等待开销。不能据此把差值全部归于某一个操作。

时间线按 kernel 起始时间落入的 CPU 阶段窗口分组。kernel_sum_us 累计时长，kernel_union_us 合并多流重叠并裁到窗口末尾。窗口末端有 token 读回同步。Profiler 会放大 CPU 开销，不用 cpu_window_us 代替基线。

## 复现

- 模型快照 Qwen/Qwen3.5-9B，版本 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。单卡、BF16 权重和 KV、FA3、FLA 0.6.1，无 MTP。未安装 flash-qla 和 causal-conv1d。FA3 使用本机 vLLM 的兼容扩展。
- 本次环境为 Python 3.14.10、PyTorch 2.14.0+cu132、Transformers 5.25.1、Triton 3.8.0。Python 超出项目声明范围，FLA 提示 Hopper 推荐 Triton 3.9 或以上。测试时暂停了 vLLM 服务。
- 随机种子 0，温度 0.1，忽略 EOS，批次预算 16384，最大上下文 132。只测试速度，不评估生成质量。

在项目根目录运行，确保模型目录包含权重分片、配置和分词器，且启动日志中的实际后端为 fa3，默认模式为 graph。

```bash
MODEL=/path/to/Qwen3.5-9B
for b in 1 8; do
  python -m profiling.stages --model "$MODEL" --batch "$b" --input 128 --output 4 --eager
  python -m profiling.stages --model "$MODEL" --batch "$b" --input 128 --output 4
done
python -m profiling.analyze --stages profiling/runs/stages-Qwen3.5-9B-*/trace.json > timeline-rerun.csv
```

每次采集的 trace.json 留在本机。复测时只传入本次生成的四个路径，以免包含旧结果。
