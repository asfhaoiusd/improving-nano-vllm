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


@triton.jit
def _gated_rms(X, G, W, Y, eps, rows, D: tl.constexpr):
    r = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, D)
    idx = r[:, None] * D + j[None, :]
    valid = r[:, None] < rows
    x = tl.load(X + idx, valid, 0.).to(tl.float32)
    g = tl.load(G + idx, valid, 0.).to(tl.float32)
    w = tl.load(W + j)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    # 与原实现一致，归一化和乘权重后分别舍入到模型精度。
    y = (x * inv[:, None]).to(X.dtype.element_ty) * w[None, :]
    tl.store(Y + idx, y.to(tl.float32) * (g * tl.sigmoid(g)), valid)


def gated_rms_norm(x, gate, weight, eps):
    rows, dim = x.shape
    out = torch.empty_like(x)
    _gated_rms[(triton.cdiv(rows, 16),)](x, gate, weight, out, eps, rows, dim)
    return out


@triton.jit
def _silu_mul(G, U, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + idx, idx < n, 0.).to(tl.float32)
    u = tl.load(U + idx, idx < n, 0.)
    act = (g * tl.sigmoid(g)).to(G.dtype.element_ty)
    tl.store(G + idx, act * u, idx < n)


def silu_mul_(gate, up):
    # gate 是投影产生的临时张量，复用其存储。
    _silu_mul[(triton.cdiv(gate.numel(), 1024),)](gate, up, gate.numel(), 1024)
    return gate
