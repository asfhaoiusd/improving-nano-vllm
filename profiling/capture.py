"""先测量正常运行时间，再单独采集时间线。"""
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile, record_function


def capture(name, step, *, cuda, mark=None, steps=5):
    for _ in range(8):
        step()

    # 两个练习每步都将结果读回 CPU，返回时本步结果已就绪。
    times = []
    for _ in range(24):
        start = perf_counter()
        step()
        times.append((perf_counter() - start) * 1000)

    folder = Path(__file__).parent / "runs" / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir(parents=True)
    device = torch.cuda.get_device_name() if cuda else "CPU"
    baseline = f"{name} | torch {torch.__version__} | {device} | 24 步中位数 {median(times):.4f} ms/step"
    print(baseline, flush=True)
    if mark:
        mark()
    activities = [ProfilerActivity.CPU]
    if cuda:
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
        for i in range(steps):
            with record_function(f"step_{i}"):
                step()
        if cuda:
            torch.cuda.synchronize()

    trace = folder / "trace.json"
    prof.export_chrome_trace(str(trace))
    stats = prof.key_averages()
    tables = [stats.table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=48)]
    if cuda:
        tables.append(stats.table(sort_by="self_cuda_time_total", row_limit=12, max_name_column_width=48))
    report = "\n".join(tables)
    (folder / "report.txt").write_text(baseline + "\n" + report, encoding="utf-8")
    print(report)
    print("时间线", trace)
