"""R15. End-to-end, B20 absolute coordinates, shared direct reference bank."""

import json
import numpy as np
import torch

from common import parent_file, sha
from evidence.verify import groups
from focus.context import coarse
from focus.faithful import read, geometry
from focus.frozen import pool, prepare
from focus.patches import indices, project, resample
from focus.runtime import Request, main
from roles.data import load_rgb
from synth.blocked import BlockBank
from vision import prefix
from vision.grid import neighbors

ARMS = ("stop", "fixed", "wide", "absolute", "mean_true")


class Shared(Request):
    def __init__(self, e, p, score):
        self.e, self.p = e, p
        rows, h, g, refs = groups(p)
        self.rows = sorted(rows[16:], key=lambda r: sha(("R05/32749/" + r["id"]).encode()))
        self.truth, self.cut, self.norm = {}, {}, {}
        pred = json.loads(parent_file(score, p + "-predictions.json").read_text())
        assert [r["id"] for r in rows + h] == pred["ids"]
        for key in ARMS:
            v = np.array(pred["scores"]["wide.alone" if key == "fixed" else key])
            self.cut[key] = v[:16].max()
            for i, r in enumerate(rows[16:], 16):
                self.truth[r["id"], key] = v[i], (key not in ("stop", "fixed") and pred["gate"][i])
        source = json.loads(parent_file(score, "summary.json").read_text())["index"][p]
        raw = json.loads(parent_file(source, "spec.json").read_text())["source"]
        x = np.load(parent_file(raw, p + "-392.npy"), mmap_mode="r")[:16, 0]
        first = np.sort(x, axis=-1)[:, -2:].astype(float).mean(1)
        self.norm["stop"] = first.mean(), first.std()
        for key in ARMS[2:]:
            values = np.array(pred["read"][key][:16])
            self.norm[key] = values.mean(), values.std()
        lo, hi, ctx = [], [], []
        for r in refs:
            im = load_rgb(r)
            _, low = coarse(e, im)
            v, z = prepare(e, im)
            lo.append(prefix.normalized(low))
            hi.append(prefix.normalized(z).view(576, 4, -1))
            ctx.append(v)
        self.ref = torch.stack(lo)
        self.full = torch.stack(hi)
        self.bank = BlockBank(self.full, 4)
        self.mean = pool(ctx)
        self.far = {s: neighbors(s, e.device) for s in (392, 336)}
        self.cells = {}
        for y in range(0, 16, 4):
            for x in range(0, 16, 4):
                loc = (y, x)
                geometry(e, loc)
                self.cells[loc] = torch.tensor(indices(np.asarray(loc), 12), device=e.device)

    def __call__(self, image, arm):
        if arm in ("stop", "fixed", "wide"):
            return super().__call__(image, arm)
        from kernels import packed

        st = packed.start(self.e, image, 392)
        z = packed.advance(self.e, st, 20, tile=0).raster()
        orig = prefix.visual_map(z, self.ref, self.far[392])
        first = self.standard(orig, "stop")
        if abs(first - self.cut["stop"]) > 1:
            return first, False
        location, _ = project(orig.cpu().numpy(), 12)
        loc = tuple(map(int, location))
        z = read(self.e, resample(image, False), loc, self.mean if arm == "mean_true" else None)
        bank = self.full.index_select(1, self.cells[loc]).flatten(1, 2)
        heat = prefix.visual_map(z, bank, self.far[336])
        return (first + self.standard(heat, arm)) / 2, True


if __name__ == "__main__":
    main(ARMS, Shared)
