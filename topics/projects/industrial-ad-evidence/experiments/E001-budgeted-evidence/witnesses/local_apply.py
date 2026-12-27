"""Apply all fixed deletions and controls before reading any dev labels."""

import numpy as np
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from scorecard import parents, read, table
from peakspace.peaks import select
from witnesses.sparse import remove, replace
from witnesses.subsets import FULL, LEAVE


def apply(p, local, baseline):
    source = read(local)["source"]
    meta = read(local, p + ".json")
    cfg = read(source, p + ".json")
    original = read(baseline, p + ".json")
    assert meta["ids"] == cfg["ids"] == original["ids"]
    assert meta["refs"] == cfg["refs"] == original["refs"]
    with np.load(parent_file(source, p + ".npz")) as f:
        d = f["dist"]
    with np.load(parent_file(baseline, p + ".npz")) as f:
        old = f["raw"]
        prev = f["ix"]
    assert sha(d.tobytes()) == cfg["digest"]["dist"]
    with np.load(parent_file(local, p + ".npz")) as f:
        x = {k: f[k] for k in f}
    assert all(sha(v.tobytes()) == meta["digest"][k] for k, v in x.items())
    out = []
    dense = []
    count = 0
    for i, z in enumerate(d):
        expired()
        rec = []
        for radius in (0, 1):
            data, u = remove(z, x["coords"][i], x["within"][i], radius, 20)
            assert np.all(data["raw"] <= np.repeat(old[np.array(LEAVE) - 1, i], 400))
            assert np.all(data["raw"] >= old[FULL - 1, i])
            if i in meta["sample"]:
                v = []
                for j, y, c in meta["probes"]:
                    k = j * 400 + y * 20 + c
                    field = replace(z.min(1), u, k)
                    v.append(field)
                    gold = select(field[None], 20, "g2")
                    np.testing.assert_array_equal(data["peaks"][k], gold.positions[0])
                    assert data["raw"][k] == gold.score[0]
                    count += 1
                dense.append(np.stack(v))
            rec.append(data)
        out.append({k: np.stack([r[k] for r in rec]) for k in rec[0]})
    checks = np.stack(dense).reshape(len(meta["sample"]), 2, -1, 400).transpose(0, 2, 1, 3).reshape(-1, 400)
    np.testing.assert_array_equal(checks, x["checks"])
    data = {k: np.stack([r[k] for r in out], axis=2) for k in out[0]}
    raw = data["raw"]
    assert raw.shape == (2, 3200, len(d))
    assert (raw[:, :, :16].std(-1) > 1e-8).all()
    assert np.all(raw[1] >= raw[0])
    assert np.all(data["raised"][1] >= data["raised"][0])
    np.savez_compressed(OUT / (p + ".npz"), **data)
    info = dict(product=p, n=len(d), checked=count, cases=raw.size, changed=(raw != old[FULL - 1]).sum())
    print(info, flush=True)
    return info


def main():
    local, baseline = parents()[:2]
    assert read(local)["source"] == read(baseline)["source"]
    stats = [apply(p, local, baseline) for p in P]
    table("by.csv", stats)
    save(
        "summary.json",
        dict(
            local=local,
            baseline=baseline,
            verified=True,
            cases=sum(r["cases"] for r in stats),
            dense=sum(r["checked"] for r in stats),
        ),
    )


if __name__ == "__main__":
    main()
