"""D12. FP32 block-sparse equivalent of vision.prefix.visual_map.

Block queries share the union of their support (the block padded by one
merged cell on each side), then apply each query's 3x3 mask. Clamping at
boundaries duplicates some keys, which does not change a maximum.
"""

import math

import torch
import torch.nn.functional as F


class BlockBank:
    def __init__(self, refs, tile):
        """Pack a contiguous bank [R,N*Q,D] or [R,N,Q,D] for Q=1 or 4."""
        if not torch.is_tensor(refs):
            refs = torch.stack(list(refs))
        assert refs.dtype == torch.float32
        if refs.dim() == 3:
            r, length, d = refs.shape
            refs = refs.reshape(r, length // 4, 4, d)
        r, n, q, d = refs.shape
        side = math.isqrt(n)
        assert side * side == n and side % tile == 0
        self.shape = n, q, d
        self.tile = tile
        offsets = torch.arange(0, side, tile, device=refs.device)

        def indices(lo, hi):
            shift = torch.arange(lo, hi, device=refs.device)
            a = (offsets[:, None] + shift).clamp(0, side - 1)
            return (a[:, None, :, None] * side + a[None, :, None, :]).reshape(len(a) ** 2, -1)

        query = indices(0, tile)
        keys = indices(-1, tile + 1)
        self.order = query.flatten()
        self.inverse = self.order.argsort()
        a, b = query.unsqueeze(-1), keys.unsqueeze(1)
        self.far = (((a // side - b // side).abs() > 1) | ((a % side - b % side).abs() > 1))[
            :, :, None, :, None
        ]
        # Keys of the same merged cell contiguous, regardless of reference.
        self.keys = refs.permute(1, 0, 2, 3).index_select(0, keys.flatten()).reshape(len(keys), -1, d)
        self.size_bytes = sum(
            x.numel() * x.element_size() for x in (self.keys, self.order, self.inverse, self.far)
        )

    def __call__(self, x):
        n, q, d = self.shape
        assert x.shape == self.shape
        unit = F.normalize(x.float().reshape(-1, d), dim=-1)
        y = unit.view(n, q, d).index_select(0, self.order).reshape(len(self.keys), -1, d)
        values = torch.bmm(y, self.keys.transpose(1, 2))
        dots = values.view(len(y), self.tile**2, q, (self.tile + 2) ** 2, -1)
        best = dots.masked_fill_(self.far, -torch.inf).amax((-2, -1))
        return (1 - best).amax(-1).flatten().index_select(0, self.inverse)
