"""Freeze the ordered support for each alert under the original live decisions."""

import sys
import numpy as np
from common import OUT, parent_file, save, expired
from scorecard import read, parents, table
from contrast.score import P
from mapfusion.area import pixel_set
from dose.prefix import generate, AXES, EXTRA, K, tangent
from dose.spot_plan import ARMS


def resolve(d, loc, arm, j):
    if arm in ("588f", "784f"):
        tag = arm[:3] + "b12f"
        n = int(arm[:3]) // 14 * 15
    else:
        tag = "shape50" if d["calls"][j, ARMS.index(arm)] else "280b12"
        n = 840 if tag == "shape50" else 300
    old = loc[tag + ".old"][j]
    mix = arm == "mix" and n == 300
    pair = loc[tag + ".mix"][j] if mix else old
    assert old[0] == pair[0]
    return pair, n, int(old[1]) if mix else None


def product(plan, p, arm, keys):
    cfg = read(plan)
    with np.load(parent_file(plan, p + ".npz")) as f:
        d = {k: f[k] for k in f}
    with np.load(parent_file(cfg["coords"], p + ".npz")) as f:
        loc = {k: f[k] for k in f}
    np.testing.assert_array_equal(loc["ids"], d["ids"])
    pos = {j: resolve(d, loc, arm, j) for j in np.flatnonzero(d["alerts"][:, ARMS.index(arm)])}
    pool = {
        n: sorted([i for i in pos if pos[i][1] == n], key=lambda i: d["ids"][i])
        for n in {w[1] for w in pos.values()}
    }
    donor = {i: indices[(j + 1) % len(indices)] for indices in pool.values() for j, i in enumerate(indices)}
    orders = []
    records = []
    for i, (pair, n, old) in pos.items():
        expired()
        j = donor[i]
        angle = tangent(pos[j][0], n)
        q = generate(pair, n, angle, old, pos[j][2])
        if arm == "mix" and n != 300:
            q.update({k: q["axis" if k == "axis512" else "circle"] for k in EXTRA})
        np.testing.assert_array_equal(q["circle"], pixel_set(pair, n, K))
        np.testing.assert_array_equal(q["circle"][:2048], d["supports"][i, ARMS.index(arm)])
        v = np.array([q[k] for k in keys])
        assert np.all(np.diff(np.sort(v, axis=1), axis=1) > 0)
        orders.append(v)
        records.append(
            dict(
                product=p,
                arm=arm,
                id=d["ids"][i],
                j=i,
                first=pair[0],
                second=pair[1],
                donor=j,
                grid=n,
                old=old,
                changed=old is not None and old != pair[1],
                early=d["early"][i],
                far=d["far"][i],
            )
        )
    np.savez_compressed(OUT / (p + ".npz"), index=list(pos), order=np.array(orders))
    print(p, len(pos), flush=True)
    return records


def main():
    job = parents()[0]
    arm = sys.argv[1]
    assert arm in ("mix", "VH", "588f", "784f")
    keys = AXES + EXTRA if arm == "mix" else AXES
    rows = [v for p in P for v in product(job, p, arm, keys)]
    table("points.csv", rows)
    save(
        "summary.json",
        dict(
            plan=job,
            arm=arm,
            keys=keys,
            n=len(rows),
            max_area=K,
            verify="Circle prefix equals 2048 live support and 8192 pixel_set. All unique.",
        ),
    )


if __name__ == "__main__":
    main()
