"""Channel-wise orthonormal DCT-II on the last two axes."""
import torch


def basis(device):
    n = torch.arange(24, dtype=torch.float64)
    c = torch.cos(torch.pi / 24 * n[:, None] * (n + .5)) / 12**.5
    c[0] /= 2**.5
    k = torch.maximum(n[:, None], n)
    masks = [(k >= lo) & (k <= hi) for lo, hi in
             [(1, 4), (5, 9), (10, 14), (15, 19), (20, 23)]]
    return c.float().to(device), torch.stack(masks).to(device)


def components(x, c, masks):
    assert x.dtype == c.dtype == torch.float32 and x.shape[-2:] == (24, 24)
    coeff = c @ x @ c.T
    for m in masks:
        yield c.T @ (coeff * m) @ c


def response(x, c, masks, check=False):
    maps = []
    if check:
        total = torch.zeros_like(x)
    for y in components(x, c, masks):
        maps.append(y.square().mean(1).sqrt())
        if check:
            total += y
    if check:
        err = (total - (x - x.mean((-1, -2), keepdim=True))).abs()
        rel = err.norm() / x.norm()
        print('reconstruction max_abs, relative_L2', err.max().item(), rel.item())
        assert rel < 2e-6
    return torch.stack(maps, dim=1)
