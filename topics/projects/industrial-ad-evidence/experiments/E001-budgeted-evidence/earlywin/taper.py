"""K28. Run full through block 8 or 12, then shrink the real sequence."""

import argparse
import csv
import numpy as np
import torch
from accelerated.front import Layout
from common import OUT, expired, parent_file, save, sha
from contrast.standalone import VisualOnly
from earlywin.core import PRODUCTS6, grid_labels
from earlywin.width import Wide, Cursor, DEPTHS, PLANS, FILL, load as old_load
from roles.data import load_rgb
from scorecard import parents, read, table

OPTIONS = ("mean", "fixed", "peak", "single")
SPECS = tuple((k, policy, n) for k in (8, 12) for policy in OPTIONS for n in PLANS)
ARMS = tuple(f"{policy}{n}_at{k}" for k, policy, n in SPECS)


class Taper(Wide):
    def __init__(self, layout, images, depths=DEPTHS):
        super().__init__(layout, images, depths)
        device = layout.e.device
        self.windows = (
            torch.tensor(grid_labels(), device=device)[None, :] == torch.arange(16, device=device)[:, None]
        )

    def embedding(self, st):
        assert st.layer == 0
        w = self.model.win
        q = torch.nn.functional.normalize(st.x.float(), dim=-1)
        distances = 1 - (self.model.patches * q[None]).sum(-1)
        return (distances @ w.mean.T).amin(0)

    def peaks(self, heat, k=2):
        return (
            heat[None, :].expand(16, -1).masked_fill(~self.windows, -torch.inf).topk(k, dim=1).values.mean(1)
        )

    def narrow(self, state, n, priority):
        assert state.layer in (8, 12) and not isinstance(state, Cursor)
        plan = PLANS[n]
        ix = self.fixed_ids[n] if priority is None else self.model.win.pick(priority, plan)
        grid = self.layout.order.index_select(0, ix[::4] // 4)
        sel = torch.zeros(196, dtype=torch.bool, device=ix.device)
        sel[grid] = True
        return Cursor(
            state.x.index_select(0, ix),
            tuple(v.index_select(0, ix) for v in state.rotary),
            ix,
            grid,
            sel,
            plan,
            state.layer,
        )

    def batch_maps(self, im):
        dense = self.layout.begin(im)
        preference = self.embedding(dense)
        result = []
        prefix = []
        for k in (8, 12):
            early = self.read_map(self.advance(dense, k))
            prefix.append(early)
            peak = self.peaks(early)
            for priority in (preference, None, peak, self.peaks(early, 1)):
                for n in PLANS:
                    st = self.narrow(dense, n, priority)
                    seq = prefix + [self.read_map(self.advance(st, j)) for j in DEPTHS if j > k]
                    result.append(torch.stack(seq))
        return torch.stack(result)


def validate(maps, old):
    assert maps.shape == (len(next(iter(old.values()))), len(SPECS), len(DEPTHS), 196)
    assert maps.dtype == np.float32 and np.isfinite(maps).all()
    for i, (before, mode, n) in enumerate(SPECS):
        kept = maps[:, i, -1] != FILL
        assert (kept.sum(1) == n // 4).all()
        if mode in ("mean", "fixed"):
            np.testing.assert_array_equal(kept, old[mode + str(n), 23] != FILL)
        if n != 256:
            assert np.all((maps[:, i - 1, -1] != FILL) <= kept)
        for j, layer in enumerate(DEPTHS):
            if layer <= before:
                np.testing.assert_array_equal(maps[:, i, j], old["full", layer])
            else:
                np.testing.assert_array_equal(maps[:, i, j] != FILL, kept)


def load(job):
    cfg = read(job, "design.json")
    assert tuple(cfg["arms"]) == ARMS and tuple(cfg["depths"]) == DEPTHS and not cfg["pilot"]
    p, rows, h, g, ref, old = old_load(cfg["k21"])
    assert cfg["ids"] == [r["id"] for r in rows + h] and cfg["refs"] == [r["id"] for r in ref]
    checks = list(csv.DictReader(parent_file(job, "checks.csv").open()))
    maps = np.load(parent_file(job, "maps.npy"), allow_pickle=False)
    for r, x, c in zip(rows + h, maps, checks, strict=True):
        assert c["id"] == r["id"] and c["sha"] == sha(x.tobytes())
    validate(maps, old)
    maps.setflags(write=False)
    data = {(arm, k): maps[:, i, j] for i, arm in enumerate(ARMS) for j, k in enumerate(DEPTHS)}
    return p, rows, h, g, ref, data


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS6)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    root, source = parents()[:2]
    job = read(root)["index"][args.product]
    p, rows, h, g, ref, old = old_load(job)
    assert p == args.product
    service = Taper(Layout(VisualOnly(source, "7B"), 392), list(map(load_rgb, ref)))
    allrows = rows + h
    idx = [0, 15, 16, len(rows) - 1, len(rows), len(allrows) - 1] if args.pilot else list(range(len(allrows)))
    save(
        "design.json",
        dict(
            product=p,
            arms=ARMS,
            depths=DEPTHS,
            refs=[r["id"] for r in ref],
            k21=job,
            ids=[allrows[i]["id"] for i in idx],
            pilot=args.pilot,
        ),
    )
    output = []
    checks = []
    for j, i in enumerate(idx):
        expired()
        r = allrows[i]
        maps = service.batch_maps(load_rgb(r)).cpu().numpy()
        checks.append(dict(id=r["id"], sha=sha(maps.tobytes())))
        output.append(maps)
        if j % 20 == 0:
            print(p, j, len(idx), flush=True)
    maps = np.stack(output)
    validate(maps, {k: v[idx] for k, v in old.items()})
    table("checks.csv", checks)
    np.save(OUT / "maps.npy", maps)
    save(
        "summary.json",
        dict(product=p, n=len(idx), k21=job, peak_mib=torch.cuda.max_memory_allocated() / 2**20),
    )


if __name__ == "__main__":
    main()
