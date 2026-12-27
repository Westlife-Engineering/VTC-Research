"""DINO13. GPU-only spatial proposals and true compressed DINO forward for timing."""

import torch
from smalltower.peaks import raster
from smalltower.stream import Program
from spatialzoom.regions import specs, distributed, overlap
from spatialzoom.short import encode, distance


class Selector:
    """Input low distances in 100 x 4 merged order. Output absolute 56 x 56 IDs."""

    def __init__(self, key, device):
        self.policy, self.n, self.mode = specs()[key]
        assert self.policy in ("area", "mix", "center", "spread")
        self.w = torch.as_tensor(overlap(), device=device)
        self.order = torch.as_tensor(distributed(), device=device)
        k = torch.arange(784, device=device)
        self.groups = torch.arange(3136, device=device).view(28, 2, 28, 2).transpose(1, 2).reshape(784, 4)
        self.single = self.groups[k, 2 * ((k // 28) % 2) + k % 2].view(-1, 1)
        self.fixed = (
            self.order
            if self.policy == "spread"
            else ((2 * (k // 28) - 27) ** 2 + (2 * (k % 28) - 27) ** 2).argsort(stable=True)
        )

    def __call__(self, low):
        if self.policy in ("area", "mix"):
            image = raster(low, 20).view(20, 20).double()
            score = (self.w @ image @ self.w.T).flatten()
            if self.policy == "mix":
                score.index_fill_(0, self.order[:49], torch.inf)
            rank = score.argsort(stable=True, descending=True)
        else:
            rank = self.fixed
        ids = self.groups.index_select(0, rank[: self.n]).flatten().sort().values
        if self.mode == "only":
            return ids, None
        rest = rank[self.n :].sort().values
        outer = self.single if self.mode == "sample" else self.groups
        return ids, outer.index_select(0, rest)


class Zoom(Program):
    def __init__(self, tower, key):
        self.low = torch.zeros(400, device=tower.device)
        self.selector = Selector(key, tower.device)
        k = torch.arange(3136, device=tower.device)
        self.y, self.x = k // 56, k % 56
        self.cell_order = self.selector.groups.flatten()
        super().__init__(tower, 784)

    def encode(self, a):
        ids, context = self.selector(self.low)
        emb = self.tower.network.embeddings(self.tower.normalize(a))
        return encode(self.tower, emb, ids, context), ids

    def read(self, features, ids, bank, method="far32"):
        x = torch.full((3136,), -1.0, dtype=torch.float32, device=ids.device)
        x.index_copy_(0, ids, distance(features, bank))
        if method == "far32":
            first, i = x.max(0)
            blocked = ((self.y - i // 56) ** 2 + (self.x - i % 56) ** 2) * 1024**2 <= (32 * 56) ** 2
            second, j = x.masked_fill(blocked, -2.0).max(0)
            pair = torch.stack([i, j])
        else:
            assert method == "g2"
            y = x.index_select(0, self.cell_order)
            first, i = y.max(0)
            second, j = y.masked_fill(torch.arange(3136, device=ids.device) // 4 == i // 4, -2.0).max(0)
            pair = self.cell_order.index_select(0, torch.stack([i, j]))
        return 0.5 * (first.double() + second.double()), pair
