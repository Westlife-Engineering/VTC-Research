"""K08. Isolate the two global blocks under the exact same K02 mean choices."""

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

ARMS = ("mean", "truth", "pool", "patch", "block8", "block16", "neither")


def traverse(model, x, keep, arm):
    layout = model.layout
    st = layout.resume(x, 7)
    if arm not in ("block8", "block16", "neither"):
        return model.finish(st)
    mask = keep[None, None, :].expand(1, 784, -1).contiguous()
    maps = []
    for k in DEPTHS:
        if k in (8, 16) and arm in (f"block{k}", "neither"):
            layout.advance(st, k - 1)
            st.x = packed._step(layout.e.vi.blocks[k - 1], st.x, st.rotary, mask)
            st.layer = k
        maps.append(model.banks[k](layout.advance(st, k).raster()))
    return torch.stack(maps)


def execute(model, images, cfg, rows, cells, choices, pilot=False):
    layout = model.layout
    raw = torch.stack([layout.begin(im).x for im in images])
    pool = model.cache.float().mean(0).half()
    checks = []
    maps = []
    for i, row in enumerate(rows):
        expired()
        st = layout.begin(load_rgb(row))
        w = model.win
        donor, _, mean = model.propose(st)
        ix = w.pick(mean, "half")
        keep = torch.zeros_like(w.all, dtype=torch.bool)
        keep[ix] = True
        assert np.array_equal(keep[::4].index_select(0, st.inverse).cpu().numpy(), choices["mean"][i])
        complete = layout.advance(layout.resume(st.x, 0), 7).x
        real = model.resume(st, ix, donor, "half").x
        selected = real.index_select(0, ix)
        tap = donor[w.labels] * 784 + w.all
        reference = raw.flatten(0, 1).index_select(0, tap)
        patch = (real.float() + st.x.float() - reference.float()).half()
        starts = dict(
            truth=complete.index_copy(0, ix, selected),
            pool=pool.index_copy(0, ix, selected),
            patch=patch.index_copy_(0, ix, selected),
        )
        values = torch.stack([traverse(model, starts.get(a, real), keep, a) for a in ARMS])
        if i == 0 or pilot:
            blocked = traverse(model, starts["truth"], keep, "neither")
            raster = keep[::4].index_select(0, st.inverse)
            assert torch.equal(blocked[:, raster], values[-1][:, raster])
        heat = values.cpu().numpy()
        assert np.array_equal(heat[0], np.stack([cells["mean", k][i] for k in DEPTHS]))
        assert np.isfinite(heat).all()
        checks.append(dict(product=cfg["product"], id=row["id"], match=True, sha=sha(heat.tobytes())))
        maps.append(heat)
    return checks, np.stack(maps)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root, source = parents()[:2]
    index = read(root)["index"]
    e = VisualOnly(source, "7B")
    layout = Layout(e, 392)
    runs = []
    for p in (("plastic_plug",) if args.pilot else PRODUCTS6):
        refs, _ = population(p)
        cfg, rows, cells, choices, _ = collect(index[p])
        images = list(map(load_rgb, refs))
        model = Early(layout, images)
        check, maps = execute(
            model, images, cfg, rows[:16] if args.pilot else rows, cells, choices, args.pilot
        )
        np.save(OUT / (p + ".npy"), maps)
        runs.extend(check)
        print(p, len(check), flush=True)
        del model
    table("checks.csv", runs)
    save("summary.json", dict(arms=ARMS, index=index, depths=DEPTHS, count=len(runs), pilot=args.pilot))


if __name__ == "__main__":
    main()
