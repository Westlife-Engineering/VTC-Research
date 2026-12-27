"""K01. Keep absolute positions. Whole native windows up to the first global block."""

import numpy as np
import torch
import torch.nn.functional as F

from accelerated.front import Layout
from common import PRODUCTS, EXPAND, product_rows
from kernels import packed
from roles.data import load_rgb
from synth.blocked import BlockBank

PRODUCTS6 = PRODUCTS + EXPAND
DEPTHS = (8, 16, 23)
SIZES = packed.plan(392).lengths
CONFIGS = {"quarter": (3, 2, 0), "half": (4, 4, 0), "large": (6, 4, 0), "inner": (6, 0, 0), "all": (9, 6, 1)}


def population(product):
    refs = product_rows(product, "extra", roles=("extra",))["extra"]
    normal = product_rows(product, "trainfit", roles=("trainfit",))["trainfit"]
    dev = product_rows(product, "extension" if product in EXPAND else "manifest", roles=("dev",))["dev"]
    assert len(refs) == 8 and len(normal) == 16
    seq = refs + normal + dev
    for key in ("id", "file_sha256", "group", "rgb_sha256"):
        assert len(set(v[key] for v in seq)) == len(seq)
    return refs, normal + dev


def grid_labels():
    cell = np.arange(14 * 14).reshape(14, 14)
    return ((cell // 14) // 4 * 4 + (cell % 14) // 4).flatten()


class Windows:
    def __init__(self, device):
        self.offset = torch.tensor(np.cumsum([0, *SIZES[:-1]]), device=device)
        self.labels = torch.tensor(np.repeat(np.arange(16), SIZES), device=device)
        self.all = torch.arange(784, device=device)
        self.lengths = torch.tensor(SIZES, device=device)
        self.mask = self.labels[None] == torch.arange(16, device=device)[:, None]
        self.mean = self.mask.float() / self.lengths[:, None]
        self.ids = [torch.tensor(np.flatnonzero(np.array(SIZES) == l), device=device) for l in (64, 32, 16)]
        self.within = [torch.arange(l, device=device) for l in (64, 32, 16)]
        self.center = torch.tensor(
            [
                -((min(4 * y + 2, 13) - 7) ** 2) - (min(4 * x + 2, 13) - 7) ** 2
                for y in range(4)
                for x in range(4)
            ],
            device=device,
        )
        self.plans = {}
        for name, counts in CONFIGS.items():
            sizes = [sz for sz, c in zip((64, 32, 16), counts) for _ in range(c)]
            labels = (
                self.labels
                if name == "all"
                else torch.tensor(np.repeat(np.arange(len(sizes)), sizes), device=device)
            )
            self.plans[name] = (labels[None, :, None] == labels[None, None, :]).contiguous()

    def pick(self, values, plan):
        if plan == "all":
            return self.all
        pieces = []
        for group, n, offset in zip(self.ids, CONFIGS[plan], self.within):
            if n:
                local = values.index_select(0, group)
                order = torch.argsort(local, descending=True, stable=True)[:n]
                chosen = group.index_select(0, order)
                pieces.append((self.offset[chosen, None] + offset).flatten())
        return torch.cat(pieces)

    def partial(self, layout, state, indices, plan):
        x = state.x.index_select(0, indices)
        rot = tuple(v.index_select(0, indices) for v in state.rotary)
        for layer in range(7):
            x = packed._step(layout.e.vi.blocks[layer], x, rot, self.plans[plan])
        return x

    def scatter(self, cache, donor, index, selected):
        take = donor.index_select(0, self.labels) * 784 + self.all
        y = cache.flatten(0, 1).index_select(0, take)
        return y.index_copy_(0, index, selected)


class Early:
    def __init__(self, layout, refs, depths=DEPTHS):
        self.layout = layout
        self.win = Windows(layout.e.device)
        assert layout.side == 392 and len(refs) == 8
        self.depths = depths
        self.cost = {}
        full = {k: [] for k in depths}
        patches, cache = [], []
        for im in refs:
            st = layout.begin(im)
            patches.append(F.normalize(st.x.float(), dim=-1))
            cache.append(layout.advance(st, 7).x)
            for k in depths:
                z = layout.advance(st, k).raster()
                full[k].append(F.normalize(z.float(), dim=-1))
        self.patches = torch.stack(patches)
        self.cache = torch.stack(cache)
        self.banks = {k: BlockBank(v, 7) for k, v in full.items()}
        expected = torch.tensor(grid_labels(), device=layout.e.device)
        order = self.win.labels[::4].index_select(0, st.inverse)
        assert torch.equal(order, expected)
        self.ones = torch.zeros(16, device=layout.e.device, dtype=torch.long)
        self.cost["patch"] = self.patches.numel() * 4
        self.cost["b7"] = self.cache.numel() * 2
        self.cost["bank"] = sum(b.size_bytes for b in self.banks.values())

    def propose(self, st):
        q = F.normalize(st.x.float(), dim=-1)
        dist = 1 - (self.patches * q[None]).sum(-1)
        w = self.win
        means = dist @ w.mean.T
        donor = means.argmin(0)
        # Each patch can choose its own nearest reference to estimate deviation.
        deviation = dist.amin(0)
        peaks = deviation[None].expand(16, -1).masked_fill(~w.mask, -torch.inf).topk(2, dim=1).values.mean(1)
        return donor, peaks, means.amin(0)

    def fit(self, images):
        data = [self.propose(self.layout.begin(im))[1] for im in images]
        values = torch.stack(data)
        assert len(values) == 16
        self.mu = values.mean(0)
        self.raw_sd = values.std(0, unbiased=False)
        print("fit", self.mu.tolist(), self.raw_sd.tolist(), flush=True)
        assert torch.isfinite(values).all()
        self.sd = self.raw_sd.clamp_min(self.raw_sd.mean().clamp_min(1e-5) * 0.1)
        assert self.sd.min() > 0

    def resume(self, state, index, donor, plan):
        x = self.win.partial(self.layout, state, index, plan)
        y = self.win.scatter(self.cache, donor, index, x)
        return self.layout.resume(y, 7)

    def finish(self, state):
        return torch.stack([self.banks[k](self.layout.advance(state, k).raster()) for k in self.depths])
