"""Uniform image reduction with T4's same exact RGB table and geometry checks."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from accelerated.front import Layout
from kernels import packed
from vision import prefix
from synth.blocked import BlockBank
from earlywin.core import DEPTHS


class Reduced(Layout):
    def __init__(self, base, side=336):
        assert side in (280, 336)
        self.side = side
        self.e = base.e
        self.table = base.table
        self.bias = base.bias
        self.rgb = torch.empty((side, side, 3), dtype=torch.uint8, device=self.e.device)
        arr = np.random.default_rng(1163).integers(0, 256, (side, side, 3), dtype=np.uint8)
        self.send(Image.fromarray(arr))
        px, grid = prefix.pixels(self.e, Image.fromarray(arr), side)
        st = packed.geometry(self.e, px, grid, side, check=True)
        self.order = st.inverse.argsort()
        self.meta = st.rotary, st.window, st.full, st.inverse
        self.tile = None if side == 336 else 0
        assert torch.equal(self.pixels(), px)
        assert torch.equal(self.state().x, st.x)


class Uniform:
    def __init__(self, base, refs, depths=DEPTHS, side=336):
        self.layout = Reduced(base, side)
        self.depths = depths
        tmp = {k: [] for k in depths}
        for im in refs:
            st = self.layout.begin(im)
            for k in depths:
                z = self.layout.advance(st, k).raster()
                tmp[k].append(F.normalize(z.float(), dim=-1))
        self.banks = {k: BlockBank(v, 4 if side == 336 else 5) for k, v in tmp.items()}

    def __call__(self, im):
        st = self.layout.begin(im)
        return torch.stack([self.banks[k](self.layout.advance(st, k).raster()) for k in self.depths])
