"""离线汇总 PyTorch Trace。只依赖 Python 标准库。"""
import argparse
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    for path in parser.parse_args().traces:
        summarize(path)


if __name__ == "__main__":
    main()
