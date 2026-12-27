"""K11. Physical short sequence, original rotary, all 23 blocks."""

import argparse
import numpy as np
import torch
from accelerated.front import Layout
from common import expired, OUT, parent_file, save, sha
from contrast.standalone import VisualOnly
from earlywin.core import DEPTHS, Early, population, PRODUCTS6
from earlywin.score import collect
from earlywin.small import Uniform
from kernels import packed
from roles.data import load_rgb
from scorecard import parents, read, table

ARMS = ("mean", "fixed", "random", "inner_center")


class Compact:
    def __init__(self, layout, images, depths=DEPTHS):
        self.layout = layout
        self.model = Early(layout, images, depths)
        del self.model.cache
        self.small = Uniform(layout, images, depths, 280)
        self.depths = depths
        self.full = torch.ones((1, 384, 384), dtype=torch.bool, device=layout.e.device)
        self.fixed = {p: self.model.win.pick(self.model.win.center, p) for p in ("half", "inner")}
        self.raster = layout.order

    def run(self, im, arm, i=None):
        if arm == "small":
            return self.small(im), None
        st = self.layout.begin(im)
        model = self.model
        plan = "inner" if arm == "inner_center" else "half"
        if arm in ("fixed", "inner_center"):
            ix = self.fixed[plan]
        else:
            if arm == "mean":
                # No donor usage and no peak computation.
                q = torch.nn.functional.normalize(st.x.float(), dim=-1)
                distances = 1 - (model.patches * q[None]).sum(-1)
                values = (distances @ model.win.mean.T).amin(0)
            else:
                assert arm == "random"
                u = np.random.default_rng([12821, i]).uniform(size=(2, 16))[0]
                values = torch.tensor(u, device=st.x.device)
            ix = model.win.pick(values, plan)
        x = st.x.index_select(0, ix)
        rot = tuple(r.index_select(0, ix) for r in st.rotary)
        grid = self.raster.index_select(0, ix[::4] // 4)
        selected = torch.zeros(196, dtype=torch.bool, device=ix.device)
        selected[grid] = True
        result = []
        for layer in range(max(self.depths)):
            mask = self.full if layer in (7, 15) else model.win.plans[plan]
            x = packed._step(self.layout.e.vi.blocks[layer], x, rot, mask)
            if layer + 1 in self.depths:
                # The D12 lookup is dense and masked before peaks. Only the tower is sparse.
                dense = x.new_zeros((196, 4, 1280))
                dense.index_copy_(0, grid, x.view(-1, 4, 1280))
                values = model.banks[layer + 1](dense)
                result.append(values.masked_fill(~selected, -1e4))
        return torch.stack(result), selected


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    k3, source = parents()[:2]
    index = read(k3)["index"]
    e = VisualOnly(source, "7B")
    layout = Layout(e, 392)
    checks = []
    for p in (("bottle_cap",) if args.pilot else PRODUCTS6):
        refs, rows = population(p)
        _, _, _, choices, _ = collect(index[p])
        compact = Compact(layout, list(map(load_rgb, refs)))
        sparse = []
        reduced = []
        for i, row in enumerate(rows[:16] if args.pilot else rows):
            expired()
            im = load_rgb(row)
            outs = []
            for a in ARMS:
                heat, selection = compact.run(im, a, i)
                assert np.array_equal(selection.cpu().numpy(), choices[a][i])
                outs.append(heat)
            result = torch.stack(outs).cpu().numpy()
            small = compact.run(im, "small")[0].cpu().numpy()
            assert np.isfinite(result).all() and np.isfinite(small).all()
            checks.append(dict(id=row["id"], sparse=sha(result.tobytes()), small=sha(small.tobytes())))
            sparse.append(result)
            reduced.append(small)
        np.savez(OUT / (p + ".npz"), sparse=np.stack(sparse), small=np.stack(reduced))
        print(p, len(sparse), flush=True)
        del compact
    table("checks.csv", checks)
    save("summary.json", dict(index=index, arms=ARMS, depths=DEPTHS, n=len(checks), pilot=args.pilot))


if __name__ == "__main__":
    main()
