"""K12. Restore complete context only at global blocks, then gather short rows."""

import argparse
import numpy as np
import torch
from accelerated.front import Layout
from common import OUT, expired, save, sha
from contrast.standalone import VisualOnly
from earlywin.core import Early, DEPTHS, PRODUCTS6, population
from earlywin.score import collect
from kernels import packed
from roles.data import load_rgb
from scorecard import parents, read, table

ARMS = (
    "mean_near_8",
    "mean_near_16",
    "mean_near_both",
    "mean_pool_8",
    "mean_pool_16",
    "mean_pool_both",
    "fixed_pool_both",
    "random_pool_both",
)


class Bridge:
    def __init__(self, layout, images, depths=DEPTHS):
        self.layout = layout
        self.model = Early(layout, images, depths)
        self.depths = depths
        raw7 = self.model.cache
        raw15 = torch.stack([layout.advance(layout.resume(x, 7), 15).x for x in raw7])
        self.states = {7: raw7, 15: raw15}
        self.pool = {k: x.float().mean(0).half() for k, x in self.states.items()}
        self.mask = packed.dense_masks(392, layout.e.device)[1]
        self.full = torch.ones((1, 384, 384), dtype=torch.bool, device=layout.e.device)
        self.fixed = self.model.win.pick(self.model.win.center, "half")

    def run(self, im, arm, i=None):
        select, source, taps = arm.split("_")
        st = self.layout.begin(im)
        w = self.model.win
        if select == "mean":
            q = torch.nn.functional.normalize(st.x.float(), dim=-1)
            dist = 1 - (self.model.patches * q[None]).sum(-1)
            means = dist @ w.mean.T
            ix = w.pick(means.amin(0), "half")
            if source == "near":
                donor = means.argmin(0)
        elif select == "fixed":
            ix = self.fixed
        else:
            assert select == "random"
            values = np.random.default_rng([12821, i]).uniform(size=(2, 16))[0]
            ix = w.pick(torch.tensor(values, device=st.x.device), "half")
        x = st.x.index_select(0, ix)
        rot = tuple(v.index_select(0, ix) for v in st.rotary)
        grid = self.layout.order.index_select(0, ix[::4] // 4)
        selected = torch.zeros(196, dtype=torch.bool, device=ix.device)
        selected[grid] = True
        maps = []
        for layer in range(max(self.depths)):
            block = self.layout.e.vi.blocks[layer]
            if layer in (7, 15) and taps in ("both", str(layer + 1)):
                if source == "cache":
                    x = self.kv_step(block, layer, x, rot, ix)
                    if layer + 1 in self.depths:
                        dense = x.new_zeros((196, 4, 1280))
                        dense.index_copy_(0, grid, x.view(-1, 4, 1280))
                        values = self.model.banks[layer + 1](dense)
                        maps.append(values.masked_fill(~selected, -1e4))
                    continue
                if source == "near":
                    mixed = w.scatter(self.states[layer], donor, ix, x)
                else:
                    assert source == "pool"
                    mixed = self.pool[layer].index_copy(0, ix, x)
                x = packed._step(block, mixed, st.rotary, self.mask).index_select(0, ix)
            else:
                mask = self.full if layer in (7, 15) else w.plans["half"]
                x = packed._step(block, x, rot, mask)
            if layer + 1 in self.depths:
                dense = x.new_zeros((196, 4, 1280))
                dense.index_copy_(0, grid, x.view(-1, 4, 1280))
                values = self.model.banks[layer + 1](dense)
                maps.append(values.masked_fill(~selected, -1e4))
        return torch.stack(maps), selected


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root, source = parents()[:2]
    index = read(root)["index"]
    layout = Layout(VisualOnly(source, "7B"), 392)
    checks = []
    for p in (("usb_adaptor",) if args.pilot else PRODUCTS6):
        refs, rows = population(p)
        _, _, cells, choices, _ = collect(index[p])
        service = Bridge(layout, list(map(load_rgb, refs)))
        output = []
        for i, row in enumerate(rows[:16] if args.pilot else rows):
            expired()
            im = load_rgb(row)
            maps = []
            for tag in ARMS:
                heat, sel = service.run(im, tag, i)
                assert np.array_equal(sel.cpu().numpy(), choices[tag.split("_")[0]][i])
                maps.append(heat)
            result = torch.stack(maps).cpu().numpy()
            assert np.isfinite(result).all()
            for tag in ("mean_near_8", "mean_near_both"):
                np.testing.assert_array_equal(result[ARMS.index(tag), 0], cells["mean_sel", 8][i])
            np.testing.assert_array_equal(
                result[ARMS.index("mean_pool_8"), 0], result[ARMS.index("mean_pool_both"), 0]
            )
            output.append(result)
            checks.append(dict(id=row["id"], sha=sha(result.tobytes())))
        np.save(OUT / (p + ".npy"), np.stack(output))
        print(p, len(output), flush=True)
        del service
    table("checks.csv", checks)
    save("summary.json", dict(index=index, arms=ARMS, n=len(checks), depths=DEPTHS, pilot=args.pilot))


if __name__ == "__main__":
    main()
