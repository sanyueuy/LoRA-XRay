"""Measurements on packed FLUX.1 velocity tensors. No model loading here."""

import torch
from torch.nn import functional as F


def unpack(v, grid):
    """[batch, grid_h * grid_w, 64] -> [batch, 16, 2 * grid_h, 2 * grid_w]."""
    h, w = grid
    if v.ndim != 3 or v.shape[1:] != (h * w, 64) or min(h, w) < 5:
        raise ValueError("Expected FLUX.1 packed velocities and a grid of at least 5 by 5")
    b = v.shape[0]
    blocks = v.reshape(b, h, w, 16, 2, 2)
    return blocks.permute(0, 3, 1, 4, 2, 5).reshape(b, 16, 2 * h, 2 * w)


def pack(x):
    """Restore the original FLUX channel order before reducing each velocity."""
    b, c, h, w = x.shape
    blocks = x.reshape(b, c, h // 2, 2, w // 2, 2)
    return blocks.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)


def bands(delta):
    """Separate channel means, smooth variation and the remaining detail."""
    dc = delta.mean((-2, -1), keepdim=True)
    centered = delta - dc
    x = torch.arange(-9, 10, dtype=torch.float32, device=delta.device)
    k = torch.exp(-0.5 * (x / 3.0).square())
    c = delta.shape[1]
    kernel = (k / k.sum()).reshape(1, 1, 1, 19).expand(c, 1, 1, 19).contiguous()
    blurred = F.conv2d(F.pad(centered, (9, 9, 0, 0), mode="reflect"), kernel, groups=c)
    smooth = F.conv2d(
        F.pad(blurred, (0, 0, 9, 9), mode="reflect"), kernel.transpose(-1, -2), groups=c
    )
    low = smooth - smooth.mean((-2, -1), keepdim=True)
    return dc.expand_as(delta), low, centered - low


@torch.no_grad()
def score_step(base, adapted, grid):
    """Return one record per prompt for velocities evaluated at the same latent."""
    if base.shape != adapted.shape or base.dtype != adapted.dtype or not base.is_floating_point():
        raise ValueError("Velocities must have identical shapes and floating-point dtypes")
    if (
        base.ndim != 3
        or not base.shape[0]
        or not torch.isfinite(base).all()
        or not torch.isfinite(adapted).all()
    ):
        raise ValueError("Expected finite non-empty input")
    delta = unpack(adapted.float() - base.float(), grid)
    # Preserve the original probe's round-trip through the inference dtype.
    dc, low, high = [pack(x).to(base.dtype).float() for x in bands(delta)]
    denom = base.float().flatten(1).norm(dim=1) + 1e-8
    low_ratio = low.flatten(1).norm(dim=1) / denom
    total_ratio = (dc + low + high).flatten(1).norm(dim=1) / denom
    scores = torch.stack((low_ratio, total_ratio), dim=1)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite score")
    return [{"low": lo, "total": total} for lo, total in scores.tolist()]
