import torch
import torch.nn.functional as F

try:
    import causal_conv1d as fast
except ImportError:
    fast = None


def causal_conv1d_fn(x, weight, bias, activation):
    if fast is not None and x.is_cuda:
        return fast.causal_conv1d_fn(x, weight, bias, activation=activation)
    y = F.conv1d(x, weight[:, None], bias, padding=weight.size(1) - 1, groups=x.size(1))
    y = y[..., :x.size(-1)]
    return F.silu(y) if activation else y


def causal_conv1d_update(x, state, weight, bias, activation):
    if fast is not None and x.is_cuda:
        return fast.causal_conv1d_update(x, state, weight, bias, activation=activation)
    full = torch.cat((state, x), dim=-1)
    state.copy_(full[..., -state.size(-1):])
    y = F.conv1d(full, weight[:, None], bias, groups=x.size(1))
    return F.silu(y) if activation else y
