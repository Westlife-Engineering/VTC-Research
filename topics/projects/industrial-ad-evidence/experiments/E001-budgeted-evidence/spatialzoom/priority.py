"""DINO13c. One actual lookup of 784 queries. No extra distances in the selection."""

import numpy as np
import torch
from common import expired, parent_file, save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from fastpixels import device_rgb, prepare
from roles.data import load_rgb
from scorecard import read, parents, table
from smalltower.check_peaks import Several, stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from smalltower.stream import Program
from spatialzoom.cross import policies, slot
from spatialzoom.diagnose import data, route
from spatialzoom.attribute import allocation
from spatialzoom.regions import overlap
from spatialzoom.service import Zoom, Selector
from spatialzoom.short import project, pack, encode


class Priority(Zoom):
    def __init__(self, tower):
        device = tower.device
        k = torch.arange(3136, device=device)
        self.y, self.x = k // 56, k % 56
        self.low = torch.zeros(400, device=device)
        self.selector = Selector("center196sample", device)
        self.cell_order = self.selector.groups.flatten()
        self.target = torch.as_tensor(overlap(20, 56), device=device)
        Program.__init__(self, tower, 784)

    def encode(self, a):
        sel = self.selector
        image = raster(self.low, 20).view(20, 20).double()
        score = (sel.w @ image @ sel.w.T).flatten()
        score.index_fill_(0, sel.fixed[392:], -torch.inf)
        rank = score.argsort(stable=True, descending=True)
        ids = sel.groups.index_select(0, rank[:196]).flatten().sort().values
        outer = sel.single.index_select(0, rank[196:].sort().values).flatten()
        positions = torch.cat([ids, outer])
        val = (self.target @ image @ self.target.T).flatten()
        index = positions.sort().indices
        order = val.index_select(0, positions.index_select(0, index)).argsort(stable=True, descending=True)
        selected = index.index_select(0, order[:784])
        emb = self.tower.network.embeddings(self.tower.normalize(a))
        z = encode(self.tower, emb, positions)
        return z.index_select(0, selected), positions.index_select(0, selected)


@torch.inference_mode()
def main():
    job, pixels = parents()[:2]
    cfg = read(job)
    base = read(read(cfg["score"])["geometry"])
    assert read(pixels)["byte_count"] > 0
    asset = read(read(cfg["jobs"][0])["source"])["asset"]
    prepare((280, 784))
    tower = Small(asset)
    low = Several(tower, 280, (12,))
    program = Priority(tower)
    log = []
    key = "centerarea.priority."
    for p in P:
        rows, h, g, refs = groups(p)
        objects = rows + h
        assert [r["id"] for r in objects] == read(job, p + ".json")["ids"]
        _, _, _, tiny, bank, (x, _) = data(base["curve"], base["read9"], p)
        target = dict(allocation(x, slot(policies(x, objects), "centerarea")))["priority"]
        first = stores(low, [device_rgb(load_rgb(r)) for r in refs])[12]
        gallery = pack(torch.stack([encode(tower, project(tower, r)) for r in refs]))
        predictions = []
        with np.load(parent_file(job, p + ".npz")) as archive:
            gold = {k: archive[key + k] for k in ("score", "coords", "alert", "call")}
        for i, r in enumerate(objects):
            expired()
            rgb = device_rgb(load_rgb(r))
            d = first.whole(pack(upload(low, rgb)[0]))
            program.low.copy_(d)
            features, ids = upload(program, rgb)
            assert len(ids) == len(features) == 784 and len(gallery) == 25088
            z, xy = program.read(features, ids, gallery, "far32")
            predictions.append(float(z))
            ix = ids.cpu().numpy()
            log.append(
                dict(
                    product=p,
                    id=r["id"],
                    score=float(z),
                    error=abs(float(z) - gold["score"][i]),
                    changed=int(not np.array_equal(xy.cpu().numpy(), gold["coords"][i])),
                    exchanged=int(len(set(target[i]) - set(ix))),
                    order=int(not np.array_equal(ix, target[i])),
                )
            )
        actual = route(bank[280, "g2"]["z"], standard(np.array(predictions)), False, False, rows, g, tiny)
        for k in ("alert", "call"):
            np.testing.assert_array_equal(actual[k], gold[k])
        print(p, len(log), flush=True)
    table("check.csv", log)
    save(
        "summary.json",
        dict(
            score=job,
            arm=key[:-1],
            n=len(log),
            query=784,
            global_keys=25088,
            changed=sum(r["changed"] for r in log),
            max_error=max(r["error"] for r in log),
            exchanged=sum(r["exchanged"] for r in log),
            order=sum(r["order"] for r in log),
            alerts_changed=0,
            calls_changed=0,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
