"""Exact RGB replay of each selected DINO13 graph, including every position."""

import argparse
import numpy as np
import torch
from common import parent_file, save, expired
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare, device_rgb
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.check_peaks import Several, stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from spatialzoom.service import Zoom
from spatialzoom.short import libraries, pack
from spatialzoom.diagnose import data, route
from evidence.policy import standard


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    a = ap.parse_args()
    score, second, pixels = parents()[:3]
    cfg = read(score)
    assert read(second)["geometry"] == cfg["geometry"] and read(pixels)["byte_count"] > 0
    base = read(cfg["geometry"])
    jobs = {k: (j, sc) for sc in [score, second] for j in read(sc)["jobs"] for k in read(j)["arms"]}
    for side in (280, 784):
        prepare(side)
    tower = Small(read(read(cfg["jobs"][0])["source"])["asset"])
    low = Several(tower, 280, (12,))
    progs = {k: Zoom(tower, k) for k in a.arms}
    log = []
    n = 0
    for p in P:
        rows, h, g, tiny, banks, (x, _) = data(base["curve"], base["read9"], p)
        refs = groups(p)[3]
        first = stores(low, [device_rgb(load_rgb(r)) for r in refs])[12]
        gallery, _ = libraries(tower, refs, a.arms)
        truth = {}
        ids = [r["id"] for r in rows + h]
        for key, (job, sc) in jobs.items():
            if key not in progs:
                continue
            assert read(sc, p + ".json")["ids"] == ids
            with np.load(parent_file(job, p + ".npz")) as z, np.load(parent_file(sc, p + ".npz")) as q:
                truth[key] = (
                    z[key + ".ix"],
                    {
                        name: q[name]
                        for name in q
                        if name.split(".")[1] == key and name.split(".")[2] != "subset"
                    },
                )
        result = {}
        for i, row in enumerate(rows + h):
            expired()
            rgb = device_rgb(load_rgb(row))
            z = upload(low, rgb)[0]
            d = first.whole(pack(z))
            np.testing.assert_array_equal(raster(d, 20).cpu().numpy(), x[i])
            for key, prog in progs.items():
                prog.low.copy_(d)
                features, idx = upload(prog, rgb)
                ix, check = truth[key]
                np.testing.assert_array_equal(idx.cpu().numpy(), ix[i])
                n += 1
                for b, name in ((0, "complete"), (2, "short")):
                    for method in ("far32", "g2"):
                        label = f"{method}.{key}.{name}"
                        value, pair = prog.read(features, idx, gallery[key][b], method)
                        np.testing.assert_array_equal(pair.cpu().numpy(), check[label + ".coords"][i])
                        result.setdefault(label, []).append(float(value))
        for label, scores in result.items():
            check = truth[label.split(".")[1]][1]
            err = np.abs(np.array(scores) - check[label + ".score"])
            z = route(banks[280, "g2"]["z"], standard(np.array(scores)), False, False, rows, g, tiny)
            np.testing.assert_array_equal(z["alert"], check[label + ".alert"])
            np.testing.assert_array_equal(z["call"], check[label + ".call"])
            assert err.max() <= 3.0e-6
            log.append(
                dict(product=p, label=label, n=len(scores), maxerr=err.max(), nonzero=np.count_nonzero(err))
            )
        print(p, n, flush=True)
    table("check.csv", log)
    save(
        "summary.json",
        dict(
            arms=a.arms,
            n=n,
            methods=4,
            total=sum(r["n"] for r in log),
            maxerr=max(r["maxerr"] for r in log),
            changed=sum(r["nonzero"] for r in log),
            positions=0,
            decisions=0,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
