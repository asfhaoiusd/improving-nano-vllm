"""离线汇总 PyTorch Trace。只依赖 Python 标准库。"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(path):
    groups = defaultdict(list)
    kernels = defaultdict(list)
    for event in json.loads(path.read_text(encoding="utf-8"))["traceEvents"]:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        name = event["name"]
        if event.get("cat") == "user_annotation":
            groups["step" if name.startswith("step_") else name].append(event["dur"])
        elif event.get("cat") == "kernel":
            kernels[name].append(event["dur"])

    print(f"\n{path.parent.name}  CPU 标记（包含子调用及等待）")
    print("次数    中位数 μs    累计 μs    名称")
    for name, durations in sorted(groups.items(), key=lambda pair: -sum(pair[1])):
        print(f"{len(durations):4} {median(durations):12.2f} {sum(durations):10.2f}    {name}")

    if not kernels:
        print("未发现 GPU kernel 事件。检查是否为 CPU 模式，或 CUDA 采集不可用。")
        return
    total = sum(map(sum, kernels.values()))
    print(f"GPU kernel 共 {sum(map(len, kernels.values()))} 次，按累计用时列前十")
    print("次数    占比    累计 μs    名称")
    for name, durations in sorted(kernels.items(), key=lambda pair: -sum(pair[1]))[:10]:
        ratio = sum(durations) / total if total else 0
        print(f"{len(durations):4} {ratio:7.1%} {sum(durations):10.2f}    {name[:120]}")


def stage_windows(path):
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    windows = sorted((e for e in events if e.get("cat") == "user_annotation"
                      and e["name"] in ("prefill/total", "decode/total")), key=lambda e: e["ts"])
    if not windows:
        raise ValueError(f"{path} 缺少 profiling.stages 的阶段标记")
    for step, event in enumerate(windows):
        start = event["ts"]
        end = start + event["dur"]
        group = [e for e in events if e.get("ph") == "X" and start <= e["ts"] < end]
        kernels = sorted((e["ts"], e["dur"]) for e in group if e.get("cat") == "kernel")
        launches = sum("cudaGraphLaunch" in e["name"] for e in group)
        # 仅计算阶段窗口内 kernel 覆盖的时间，多流重叠只算一次。
        last, busy = start, 0
        for t, duration in kernels:
            busy += max(0, min(end, t + duration) - max(last, t))
            last = max(last, t + duration)
        yield [path.parent.name, event["name"].split("/")[0], step, launches, len(kernels),
               round(sum(d for _, d in kernels), 2), round(busy, 2), round(event["dur"], 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--stages", action="store_true", help="按 Prefill 和 Decode 窗口输出 CSV")
    args = parser.parse_args()
    if args.stages:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["run", "stage", "step", "graph_launches", "kernel_count",
                         "kernel_sum_us", "kernel_union_us", "cpu_window_us"])
        for path in args.traces:
            writer.writerows(stage_windows(path))
    else:
        for path in args.traces:
            summarize(path)


if __name__ == "__main__":
    main()
