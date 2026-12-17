import torch
import triton
import triton.language as tl


@triton.jit
def _rms_rope(X, W, COS, SIN, Y, eps, STRIDE: tl.constexpr, HEADS: tl.constexpr,
              D: tl.constexpr, ROT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    mask = j < D
    x = tl.load(X + row * STRIDE + j, mask, 0.).to(tl.float32)
    w = tl.load(W + j, mask, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = (x * inv * (1. + w)).to(X.dtype.element_ty)
    if ROT:
        # Qwen 部分旋转，仅前 ROT 维的前后两半互为旋转伙伴。
        other = (j + ROT // 2) % ROT
        xp = tl.load(X + row * STRIDE + other).to(tl.float32)
        wp = tl.load(W + other).to(tl.float32)
        yp = (xp * inv * (1. + wp)).to(X.dtype.element_ty)
        offset = row // HEADS * ROT + j
        c = tl.load(COS + offset, j < ROT, 1.)
        s = tl.load(SIN + offset, j < ROT, 0.)
        y = y * c + tl.where(j < ROT // 2, -yp, yp) * s
    tl.store(Y + row * D + j, y, mask)


def rms_norm(x, weight, eps, cos=None, sin=None):
    dim = x.size(-1)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _rms_rope[(x.numel() // dim,)](
        x, weight, cos, sin, out, eps, x.stride(-2),
        x.size(-2) if cos is not None else 1, dim,
        cos.size(-1) if cos is not None else 0, triton.next_power_of_2(dim),
        # 保留 BF16 旋转的逐次舍入，避免合并乘加改变结果。
        enable_fp_fusion=False,
    )
    return out
