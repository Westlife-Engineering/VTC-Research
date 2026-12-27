"""DOSE3. Identify individual statistical normals and competing peak regions. Post-hoc only."""

from itertools import product
import numpy as np
from common import parent_file, save, expired
from scorecard import parents, read, table
from peakspace.peaks import select
from dose.probe import SIDES, SITES, PATHS, point_at, flags, observe, load

BOUNDS = (0, 192)


def central_xy(points, margin):
    return ((points >= margin) & (points < 1024 - margin)).all(-1)


def subset(x, side, name, margin):
    mask = central_xy(point_at(np.arange(x.shape[1]), side, name), margin)
    if margin == 0:
        mask = np.ones_like(mask)
    return np.where(mask[None], x, -np.inf), int(mask.sum())


def summary(source, jobs):
    records = []
    influence = []
    crops = []
    with np.load(parent_file(source, "responses.npz")) as f:
        coords = f["coords"]
    for name in PATHS:
        expired()
        obs = {}
        for side in SIDES:
            x = load(jobs[name], side)
            n = side // 14
            positions = select(x[:16], n, "g2")
            yx = point_at(positions.positions, side, name)
            for r in range(16):
                others = np.arange(16) != r
                outside = (~central_xy(yx[r], 192)).sum()
                for j in range(2):
                    k = positions.positions[r, j]
                    y, c = yx[r, j]
                    records.append(
                        dict(
                            path=name,
                            side=side,
                            normal=r,
                            rank=int((positions.score > positions.score[r]).sum() + 1),
                            score=positions.score[r],
                            second_max=positions.score[others].max(),
                            outer_peaks=outside,
                            peak=j + 1,
                            patch=k,
                            y=y,
                            x=c,
                            patch_score=x[r, k],
                            edge=min(k // n, k % n, n - 1 - k // n, n - 1 - k % n),
                        )
                    )
            for margin in BOUNDS:
                xx, count = subset(x, side, name, margin)
                z = observe(xx, side, name, coords)
                t = z["fit"].max()
                assert np.isfinite(t)
                for grp, site in SITES.items():
                    h, row = flags(z, t, slice(None), site)
                    crops.append(
                        dict(
                            path=name,
                            group=grp,
                            side=side,
                            margin=margin,
                            threshold=t,
                            normal=np.argmax(z["fit"]),
                            patches=count,
                            **row
                        )
                    )
                obs[side, margin] = z
        for grp, margin in product(SITES, BOUNDS):
            for leave in range(-1, 16):
                record = dict(path=name, group=grp, margin=margin, leave=leave)
                for side, level in zip(SIDES, ("lo", "hi")):
                    z = obs[side, margin]
                    keep = np.arange(16) != leave
                    t = z["fit"][keep].max()
                    h, r = flags(z, t, slice(None), SITES[grp])
                    record[level] = int(h.sum())
                    record[level + "_t"] = t
                    record[level + "_clean"] = r["clean_fp"]
                record["delta"] = record["hi"] - record["lo"]
                influence.append(record)
    table("peaks.csv", records)
    table("deletions.csv", influence)
    table("inner.csv", crops)


def main():
    source = parents()[0]
    jobs = read(source)["jobs"]
    summary(source, jobs)
    save("summary.json", dict(source=source, jobs=jobs, posthoc=True, bounds=BOUNDS))


if __name__ == "__main__":
    main()
