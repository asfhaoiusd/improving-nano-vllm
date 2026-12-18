"""对比每步读回一次与每次矩阵乘法后读回。"""
import argparse
from contextlib import nullcontext

import torch
from torch.profiler import record_function

from .capture import capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="只练习 CPU 读表")
    parser.add_argument("--sync-each", action="store_true", help="每次矩阵乘法后都读取标量")
    args = parser.parse_args()
    cuda = not args.cpu and torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    width = 4096 if cuda else 256
    torch.manual_seed(0)
    x = torch.randn(1, width, device=device)
    w = torch.randn(width, width, device=device)
    region = nullcontext

    def mark():
        nonlocal region
        region = record_function

    def step():
        with region("matmul_loop"):
            for i in range(32):
                y = x @ w
                if args.sync_each or i == 31:
                    with region("read_one_number"):
                        value = y[0, 0].item()
        return value

    mode = "each" if args.sync_each else "last"
    capture(f"demo-{device}-{mode}", step, cuda=cuda, mark=mark)


if __name__ == "__main__":
    main()
