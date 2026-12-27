"""DOSE9 retrospective interventions on the same frozen centers."""

import csv
import numpy as np
from common import OUT, parent_file, save, expired
from contrast.score import P
from scorecard import read, parents
from dose.prefix import tangent, single, merge, trio, K

KEYS = ("circle", "axis", "first512", "inside", "outside", "patch")
LAST = ("late2048",)


def front(a, b):
    # Stable union of the initial circular budget and the subsequent anisotropic ranking.
    return np.r_[a[:512], b[~np.isin(b, a[:512], assume_unique=True)]][:K]


def stages(pair, n, old):
    axis = tangent(pair, n)
    tag = np.array(pair)
    y, x = tag // n, tag % n
    patch = tangent((y // 15) * (n // 15) + x // 15, n // 15)

    def union(axis, d=0):
        return merge(single(pair[0], n, axis, d), single(pair[1], n, axis, -d))

    circle = union(None)
    axial = union(axis)
    q = dict(
        circle=circle[0],
        axis=axial[0],
        first512=front(circle[0], axial[0]),
        inside=union(axis, 1)[0],
        outside=union(axis, -1)[0],
        patch=union(patch)[0],
    )
    if old is not None:
        # At 2048 the left order may contain circular seeds absent from the elliptic prefix.
        # Stable priority preserves the exact combined first 2048 before accessing an extra point.
        late = trio(axial, single(old, n), 2048, int(np.dot(axis, axis)))[0]
        q["late2048"] = front(circle[0], late)
        np.testing.assert_array_equal(q["late2048"][:2048], q["first512"][:2048])
    return q


def main():
    prior = parents()[0]
    cfg = read(prior)
    arm = cfg["arm"]
    keys = KEYS + LAST if arm == "mix" else KEYS
    points = list(csv.DictReader(parent_file(prior, "points.csv").open()))
    for p in P:
        with np.load(parent_file(prior, p + ".npz")) as f:
            idx, prev = f["index"], f["order"]
        group = [r for r in points if r["product"] == p]
        data = []
        for i, (j, r) in enumerate(zip(idx, group, strict=True)):
            expired()
            assert j == int(r["j"])
            q = stages(
                [int(r["first"]), int(r["second"])], int(r["grid"]), int(r["old"]) if r["old"] else None
            )
            for key in ("circle", "axis"):
                np.testing.assert_array_equal(q[key], prev[i, cfg["keys"].index(key)])
            if arm == "mix" and "late2048" not in q:
                q["late2048"] = q["first512"]
            ranks = np.array([q[k] for k in keys], dtype=np.int32)
            assert np.all(np.diff(np.sort(ranks, axis=1), axis=1) > 0)
            data.append(ranks)
        np.savez_compressed(OUT / (p + ".npz"), index=idx, order=np.array(data))
        print(p, len(idx), flush=True)
    save("summary.json", dict(plan=cfg["plan"], prior=prior, arm=arm, keys=keys, verified=True))


if __name__ == "__main__":
    main()
