"""DINO30. Fixed low/high distance tensors. No decisions using development labels."""

import sys
import numpy as np
from common import OUT, parent_file, save, expired
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from peakspace.peaks import select
from scorecard import read, parents, table
from witnesses.expanded import cube
from jointref.match import mapping, views, wrong


def estimate(p, low_job, high_job, check, mode):
    rows, h, g, refs = groups(p)
    ids = [r["id"] for r in rows + h]
    low = read(low_job)["side"]
    n = 56
    assert low in (280, 392) and read(high_job)["side"] == 784
    m = low // 14
    ix = mapping(m, n)
    alt = mapping(m, n, True)
    np.testing.assert_array_equal(alt, ix[::-1])
    a = cube(low_job, p, rows + h, refs)
    b = cube(high_job, p, rows + h, refs)
    result = {}
    sums = []
    groupset = [(0, 8), (0, 64)] if mode != "groups" else [(k, k + 8) for k in range(8, 64, 8)]
    for start, stop in groupset:
        prefix = f"{start}_{stop}."
        size = stop - start
        l = a[:, start:stop].min(1)
        r = b[:, start:stop].min(1)
        first = select(l, m, "g2")
        last = select(r, n, "far32")
        if start == 0:
            for side, pk in ((low, first), (784, last)):
                with np.load(parent_file(check, f"{side}.{p}.npz")) as f:
                    choice = int(size == 64)
                    np.testing.assert_array_equal(pk.score, f["raw"][choice])
                    np.testing.assert_array_equal(pk.positions, f["positions"][choice])

        def record(name, value, pos):
            key = prefix + name
            result[key + ".raw"] = value
            result[key + ".ix"] = pos.astype(np.uint16)

        if mode != "rotate":
            record("high", last.score, last.positions)
            record("low", first.score, first.positions)
            record("late", (first.score + last.score) / 2, last.positions)
            record("late_z", (standard(first.score) + standard(last.score)) / 2, last.positions)
        adjusted = first.score[:16].std() / last.score[:16].std()
        fields = {}

        def stage(k, v, slice_):
            arr = fields.setdefault(k, None)
            if arr is None:
                arr = fields[k] = np.empty((len(ids), n * n), v.dtype)
            arr[slice_] = v

        for lo in range(0, len(ids), 16):
            expired()
            j = slice(lo, lo + 16)
            x = np.ascontiguousarray(np.take(a[j, start:stop], ix, axis=-1))
            y = np.ascontiguousarray(b[j, start:stop])
            u, v = views(x, y)
            np.testing.assert_array_equal(u, (l[j][:, ix] + r[j]) * 0.5)
            stage("free", u, j)
            stage("same", v, j)
            if mode == "rotate":
                for k in range(1, size):
                    w = wrong(x, y, k)
                    assert (w >= u).all()
                    stage("wrong" + str(k), w, j)
            else:
                t = x[:, :, ::-1]
                uu, vv = views(t, y)
                stage("reverse.free", uu, j)
                stage("reverse.same", vv, j)
                stage("wrong1", wrong(x, y, 1), j)
                # Normalize by the standard deviation of the individual frozen branch image scores.
                uz, vz = views(x.astype(float), y.astype(float) * adjusted)
                stage("free_z", uz, j)
                stage("same_z", vz, j)
                ua, va = views(y, y)
                np.testing.assert_array_equal(ua, va)
                np.testing.assert_array_equal(va, r[j])
                stage("duplicate", va, j)
                stage("duplicate.wrong", wrong(y, y, 1), j)
        picks = {}
        for k, v in fields.items():
            pk = select(v, n, "far32")
            picks[k] = pk
            record(k, pk.score, pk.positions)
        if mode != "rotate":
            np.testing.assert_array_equal(picks["duplicate"].score, last.score)
            np.testing.assert_array_equal(picks["duplicate"].positions, last.positions)
            gap = fields["same"].astype(float) - fields["free"]
            result[prefix + "mean_gap"] = gap.mean(1)
            result[prefix + "coincident"] = (gap == 0).mean(1)
            result[prefix + "free_gap"] = np.take_along_axis(gap, picks["free"].positions, axis=1)
            result[prefix + "same_gap"] = np.take_along_axis(gap, picks["same"].positions, axis=1)
        sums.append(
            dict(
                product=p,
                start=start,
                stop=stop,
                low=low,
                n=len(ids),
                arms=len(fields),
                avg_free=picks["free"].score.mean(),
                avg_same=picks["same"].score.mean(),
                ratio=adjusted,
            )
        )
        print(p, mode, start, stop, flush=True)
    np.savez_compressed(OUT / (p + ".npz"), **result)
    save(
        p + ".json",
        dict(ids=ids, arms=[k[:-4] for k in result if k.endswith(".raw")], low=low, groups=groupset),
    )
    return sums


def main():
    a, b, check = parents()[:3]
    mode = sys.argv[1]
    assert mode in ("primary", "groups", "rotate")
    rows = [s for p in P for s in estimate(p, a, b, check, mode)]
    table("inventory.csv", rows)
    save(
        "summary.json",
        dict(
            low_job=a,
            high_job=b,
            low=read(a)["side"],
            high=784,
            check=check,
            mode=mode,
            verified=True,
            products=P,
        ),
    )


if __name__ == "__main__":
    main()
