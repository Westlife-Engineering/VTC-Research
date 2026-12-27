"""PP. Block selected earlier keys only during prefill. No position changes."""
import torch

MODES = ("joint", "visual", "segment")


def mask(n, start, width, mode, device="cpu"):
    assert mode in MODES and start > 0 and n > start+3*(width+2)
    x = torch.arange(n, device=device)
    end = start+3*(width+2)
    group = torch.where((start <= x) & (x < end), (x-start)//(width+2), -1)
    blocked = x[:, None] < x[None, :]
    if mode != "joint":
        inside = group >= 0
        if mode == "visual":
            inside &= ((x-start) % (width+2) - 1).ge(0) & ((x-start) % (width+2) <= width)
        blocked |= inside[:, None] & inside[None, :] & (group[:, None] > group[None, :])
    out = torch.zeros((n, (n+7)//8*8), dtype=torch.half, device=device)[:, :n]
    return out.masked_fill_(blocked, torch.finfo(out.dtype).min)
