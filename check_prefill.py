"""对照 PyTorch 和原有拼接卷积路径，检查预填充算子及续块状态。"""
import torch
from torch.nn import functional as F

from nanovllm_improving.kernel.conv import causal_conv1d_fn, prefill_conv
from nanovllm_improving.kernel.norm import gated_rms_norm, silu_mul_


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(256, 4, **opts)
    x = torch.randn(2, 4197, 256, **opts).transpose(1, 2)
    ref = causal_conv1d_fn(x, weight, None, "silu")
    state = None
    for start, end in [(0, 4096), (4096, 4097), (4097, 4197)]:
        out, state = prefill_conv(x[:, :, start:end], weight, state)
        torch.testing.assert_close(out, ref[:, :, start:end], atol=0, rtol=0)
        torch.testing.assert_close(state, x[:, :, end-3:end], atol=0, rtol=0)
        state = state.contiguous()

    a, gate = [torch.randn(8193, 128, **opts) for _ in range(2)]
    w = torch.randn(128, **opts)
    ref = a.float() * torch.rsqrt(a.float().square().mean(-1, keepdim=True) + 1e-6)
    ref = (w * ref.to(a.dtype)) * F.silu(gate.float())
    for y, expected in [(gated_rms_norm(a, gate, w, 1e-6), ref.to(a.dtype)),
                        (silu_mul_(gate.clone(), a), F.silu(gate) * a)]:
        similarity = F.cosine_similarity(y.float(), expected.float(), dim=-1).min().item()
        print("min cosine", similarity)
        assert similarity > 0.99999
    print("prefill check ok")


if __name__ == "__main__":
    main()
