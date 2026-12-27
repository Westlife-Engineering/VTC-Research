"""V05. V03-only MVTec AD 2 RGB with DINO2 support and the final vision block."""
import sys

import numpy as np
import torch

from common import OUT, expired, save, sha
from crossdata.records import LOCK, V03, samples
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small, digest
from smalltower.grid import Memory, SUPPORT

SIDES = (336, 392, 672, 896)
PROBE = "20261226T224216Z-gpu39-c4c37cac83704fd79322110eeaf51ee0"


@torch.inference_mode()
def main(p):
    assert parents() == [V03, PROBE]
    refs, rows = samples(p)
    asset = read(PROBE)["asset"]
    model = Small(asset)
    features = {s: [] for s in SIDES}
    for r in refs:
        expired()
        rgb = load_rgb(r)
        for s in SIDES:
            features[s].append(model.features(rgb, s, (12,))[12])
    banks = {s: Memory(features.pop(s), s) for s in SIDES}
    data = {s: np.empty((len(rows), len(SUPPORT), (s//28)**2, 4), dtype=np.float32)
            for s in SIDES}
    checks = []
    for i, row in enumerate(rows):
        expired()
        rgb = load_rgb(row)
        for s in SIDES:
            x = model.features(rgb, s, (12,))[12]
            if i == 0:
                px = model.pixels(rgb, s)
                assert torch.equal(px, model.normal(model.resize(rgb, s)))
                g = s//28
                raster = x.view(g,g,2,2,384).permute(0,2,1,3,4).reshape(1,-1,384)
                assert torch.equal(raster, model.network(pixel_values=px).last_hidden_state[:,1:])
            a = banks[s](x, i == 0).cpu().numpy()
            assert np.isfinite(a).all() and np.all(a[:-1] >= a[1:])
            assert a.min() > -1.e-5 and a.max() <= 2.00001
            checks.append(dict(id=row["id"], side=s, sha=sha(a.tobytes())))
            data[s][i] = a
        if i % 25 == 0:
            print(p, i, len(rows), flush=True)
    for s in SIDES:
        np.save(OUT/f"{s}.npy", data[s], allow_pickle=False)
    table("checks.csv", checks)
    save("summary.json", dict(asset=asset, product=p, manifest_sha256=LOCK, sides=SIDES,
        ids=[r["id"] for r in rows], refs=[r["id"] for r in refs], layer=12, support=SUPPORT,
        keys={s:digest(banks[s].keys) for s in SIDES}, peak_mib=torch.cuda.max_memory_allocated()/2**20,
        checks="native processor, final hidden state, corner and center direct retrieval at each side for first fit"))


if __name__ == "__main__":
    main(sys.argv[1])
