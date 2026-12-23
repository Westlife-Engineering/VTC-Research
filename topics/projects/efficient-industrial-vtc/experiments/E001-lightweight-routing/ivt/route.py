"""Per-image post-merger ordering. No access to questions, labels or reference features."""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys

import numpy as np
from PIL import Image
import torch

from .spec import BANKS, FREE, OLD, RUNS, VERSIONS, VS_PATH, sha

sys.path.append(str(OLD / "E007-native-resolution-routing"))
import e007.common as base

base.R = RUNS
from e007 import select as native
from e007.features import normalize

native.R = RUNS


@dataclass(frozen=True)
class Arm:
    method: str
    divisor: int = 1
    scale: float = 1.0

    def __post_init__(self):
        assert self.method in {"full", "resize", "prefix", "balanced", *FREE, *VERSIONS, *BANKS}
        assert self.divisor in ((1,) if self.method in ("full", "resize") else (3, 8))
        assert self.scale == 1.0 or (self.method == "resize" and 0 < self.scale <= 1)

    @property
    def name(self):
        if self.method == "resize":
            return f"resize-{self.scale:g}"
        return self.method if self.divisor == 1 else f"{self.method}-{self.divisor}"

    def count(self, n):
        return (2 * n + self.divisor) // (2 * self.divisor)


def reshape(im, arm, edge=672):
    if arm.method == "resize":
        # Same nominal area as the square grid, with original aspect and both sides aligned.
        factor = edge * arm.scale / (math.sqrt(im.width * im.height) * 28)
        size = tuple(28 * max(1, math.floor(d * factor + 0.5)) for d in im.size)
    else:
        size = (edge, edge)
    return im.resize(size, Image.Resampling.BICUBIC)


def uniform(h, w, k):
    """Reproduce E008's nearest rectangle if exact. Otherwise apportion exactly K."""
    def ncol(p):
        return min(w, max(1, (2 * k + p) // (2 * p)))

    def mid(size, count):
        return ((2 * np.arange(count) + 1) * size) // (2 * count)

    rows = min(range(1, h + 1), key=lambda p: (abs(p * ncol(p) - k), p))
    cols = ncol(rows)
    if rows * cols == k:
        return (mid(h, rows)[:, None] * w + mid(w, cols)[None, :]).ravel()
    counts = np.diff((2 * np.arange(h + 1) * k + h) // (2 * h))
    return np.concatenate([y * w + mid(w, c) for y, c in enumerate(counts) if c])


def diversity(x, shape, k):
    """E008 DIV local port including initialization and stable tie breaking."""
    unit = normalize(x)
    gram = (unit @ unit.T).cpu().numpy()
    order, _ = native.trajectory(*shape, np.float32(1) - gram, gram,
                                 np.zeros(len(x), dtype=np.float32), k=k, lam=0.0)
    return torch.from_numpy(order).to(x.device)


class Selector:
    def __init__(self, methods, device, products=()):
        self.banks, self.head = {}, None
        if set(methods) & VERSIONS.keys():
            from visionselector import load

            assert sha(VS_PATH) == "e6277802d7b5f533ac869a1416bfaf8c9809fe0610147057a58fb4a4ff279c7e"
            self.head = load(VS_PATH, device)
        if "div" in methods:
            native.prepare_kernel()
        for name in set(methods) & set(BANKS):
            from bank import BankRouter

            self.banks[name] = BankRouter.legacy_many(name, products)

    def pick(self, arm, p, product=None, trace=False, meter=None):
        """Only the last image is the query, even if the LM also sees a reference."""
        name = arm.method
        x, shape = p.query, p.shape
        k = arm.count(len(x))
        info = {}
        if name in BANKS:
            return self.banks[name][product].route(
                x, shape=shape, k=k, blocks=p.blocks, inverse_window=p.inverse,
                trace=trace, meter=meter)
        if name in ("full", "resize"):
            return None, info
        if name == "prefix":
            order = torch.arange(k, device=x.device)
        elif name == "uniform":
            order = torch.from_numpy(uniform(*shape, k)).to(x.device)
        elif name == "balanced":
            assert shape == (24, 24) and k in (72, 192)
            rows, cols = {72: (8, 9), 192: (12, 16)}[k]
            y = ((2 * np.arange(rows) + 1) * 24) // (2 * rows)
            x0 = ((2 * np.arange(cols) + 1) * 24) // (2 * cols)
            order = torch.from_numpy((24 * y[:, None] + x0).ravel()).to(x.device)
        elif name == "div":
            order = diversity(x, shape, k)
        elif name == "norm":
            scores = x.float().norm(dim=-1)
            order = torch.argsort(scores, descending=True, stable=True)[:k]
        elif name in VERSIONS:
            scores = self.head.scores(x, implementation=VERSIONS[name])
            order = self.head.select_scores(scores, k, include_soft_branch=name == "vs")
            if trace:
                top = torch.topk(scores, k).indices
                assert torch.equal(top.sort().values, order)
                order = top
                cut = scores[order[-1]]
                info["boundary_ties"] = int((scores == cut).sum())
                info["boundary_selected"] = int((scores[order] == cut).sum())
                info["cut"] = float(cut)
        else:
            raise KeyError(name)
        if trace:
            info["selection_order"] = order.tolist()
        return order.sort().values, info
