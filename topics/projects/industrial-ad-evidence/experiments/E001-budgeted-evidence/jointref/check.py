"""Separate true identity, spatial correspondence, support replacement and re-selection."""

import csv
import numpy as np
from common import parent_file, save
from contrast.score import P
from scorecard import read, parents, table


def main():
    base, rotated, independent = parents()[:3]
    primary = read(base)
    control = read(rotated)
    for first, second in zip(primary["jobs"], control["jobs"]):
        assert read(first)["low"] == read(second)["low"]
        for p in P:
            with np.load(parent_file(first, p + ".npz")) as a, np.load(parent_file(second, p + ".npz")) as b:
                shared = set(a.files) & set(b.files)
                assert len(shared) == 12
                for k in shared:
                    np.testing.assert_array_equal(a[k], b[k])

    def rows(j, t="macro"):
        return list(csv.DictReader(parent_file(j, t + ".csv").open()))

    raw = rows(base)
    wrong = rows(rotated)
    others = rows(independent)
    metrics = ("m14", "m14_hit", "micro", "fp", "hit", "joint", "win", "omit", "gained", "lost")
    shift = []
    swap = []
    by = []
    mech = []
    for low in ("280", "392"):
        new = [a for a in others if a["low"] == low]
        assert len(new) > 0
        for k in ("m14", "m14_hit", "micro", "fp", "hit", "joint", "win", "omit"):
            for key, ref in (
                ("same", "free"),
                ("same_z", "free_z"),
                ("same", "wrong1"),
                ("same", "high"),
                ("free", "late"),
            ):
                vals = np.array(
                    [
                        [
                            float(next(a[k] for a in new if a["start"] == str(i) and a["key"] == u))
                            for i in range(8, 64, 8)
                        ]
                        for u in (key, ref)
                    ]
                )
                d = vals[0] - vals[1]
                swap.append(
                    dict(
                        low=low,
                        metric=k,
                        method=key,
                        control=ref,
                        mean=vals[0].mean(),
                        comparator=vals[1].mean(),
                        delta=d.mean(),
                        min_delta=d.min(),
                        max_delta=d.max(),
                        up=(d > 1e-12).sum(),
                        down=(d < -1e-12).sum(),
                    )
                )
        for size in ("8", "64"):
            settings = dict(low=low, size=size)
            a = [x for x in raw if x["low"] == low and x["stop"] == size]
            b = [x for x in wrong if x["low"] == low and x["stop"] == size and x["key"].startswith("wrong")]
            assert len(b) == int(size) - 1
            for k in metrics:
                val = lambda name: float(next(x[k] for x in a if x["key"] == name))
                same = val("same")
                v = np.array([float(x[k]) for x in b])
                shift.append(
                    dict(
                        **settings,
                        metric=k,
                        free=val("free"),
                        same=same,
                        wrong=v.mean(),
                        low_wrong=v.min(),
                        high_wrong=v.max(),
                        same_minus_wrong=same - v.mean(),
                        atleast_same=(v >= same - 1e-12).sum(),
                        n=len(v)
                    )
                )
            z = [u for u in rows(base, "mechanism") if u["low"] == low and u["stop"] == size]
            for group in ("tiny", "normal", "visible", "hidden", "fit"):
                t = [u for u in z if u["group"] == group]
                assert len(t) == 6
                mech.append(
                    dict(
                        **settings,
                        group=group,
                        **{
                            k: np.mean([float(r[k]) for r in t])
                            for k in (
                                "mean_change",
                                "fixed",
                                "repick",
                                "moved",
                                "gap",
                                "same_min",
                                "m14_query",
                                "m14_control",
                                "micro_query",
                                "micro_control",
                            )
                        }
                    )
                )
            for p in P:
                aa = [
                    x for x in rows(base, "by") if x["product"] == p and x["low"] == low and x["stop"] == size
                ]
                bb = [
                    x
                    for x in rows(rotated, "by")
                    if x["product"] == p
                    and x["low"] == low
                    and x["stop"] == size
                    and x["key"].startswith("wrong")
                ]
                cols = {x["key"]: x for x in aa}
                for k in ("m14", "m14_hit", "hit", "micro", "fp"):
                    by.append(
                        dict(
                            **settings,
                            product=p,
                            metric=k,
                            **{
                                key: float(cols[key][k])
                                for key in ("free", "same", "late", "high", "reverse.free", "reverse.same")
                            },
                            wrong=np.mean([float(x[k]) for x in bb])
                        )
                    )
    table("shift.csv", shift)
    table("replacement.csv", swap)
    table("mechanism.csv", mech)
    table("bysite.csv", by)
    save("summary.json", dict(primary=base, rotated=rotated, independent=independent, checked=True))


if __name__ == "__main__":
    main()
