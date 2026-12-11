"""Differentiable-free NVFP4 fake quantization in plain torch, used to study calibration offline.

Matches the Comfy Kitchen format: 16-element blocks, E2M1 values, E4M3 block scales relative to a per-tensor scale.
alpha < 1 shrinks the block scale (clips block maxima) which is the calibration knob Kitchen does not expose.
"""
import torch

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
F4_MAX = 6.0
F8_MAX = 448.0


def _round_e2m1(a):
    # a >= 0, already divided by the block scale; nearest E2M1 magnitude with ties to even-ish midpoints
    bounds = a.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    levels = a.new_tensor(E2M1)
    return levels[torch.bucketize(a, bounds)]


def fake_quant(x, alpha=1.0, tensor_scale=None):
    """Quantize and dequantize a 2D tensor (last dim divisible by 16); returns float32 with x's shape."""
    shape = x.shape
    xf = x.float().reshape(-1, 16)
    if tensor_scale is None:
        tensor_scale = x.abs().amax().float() / (F8_MAX * F4_MAX)
    tensor_scale = torch.clamp(tensor_scale, min=1e-30)
    bamax = xf.abs().amax(dim=1, keepdim=True)
    bscale = (alpha * bamax / F4_MAX / tensor_scale).clamp(max=F8_MAX)
    bscale = bscale.to(torch.float8_e4m3fn).float() * tensor_scale
    bscale = torch.where(bscale == 0, torch.ones_like(bscale), bscale)
    q = _round_e2m1(xf.abs() / bscale) * torch.sign(xf)
    return (q * bscale).reshape(shape)


def best_alpha(x, candidates=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)):
    """Alpha minimizing the squared error of x itself."""
    errs = [((fake_quant(x, a) - x.float()) ** 2).sum().item() for a in candidates]
    return candidates[errs.index(min(errs))]
