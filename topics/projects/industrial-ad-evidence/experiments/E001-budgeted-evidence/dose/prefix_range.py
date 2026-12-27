"""Count successes at every integer area. All comparisons use the same alarms."""
import csv
import numpy as np
from common import save, parent_file
from scorecard import parents, table
from dose.prefix import K, BUDGET

R = (2048 / (2 * np.pi)) ** 0.5
ARMS = ("mix", "VH", "588f", "784f")


def records(job, filename):
    return list(csv.DictReader(parent_file(job, filename + ".csv").open()))


def load(job, arm, ids):
    with np.load(parent_file(job, arm + ".npz")) as x:
        assert x["ids"].tolist() == ids
        return dict(zip(x["keys"], x["ranks"].transpose(1, 0, 2), strict=True))


def main():
    raw, line, branches = parents()[:3]
    truths = records(raw, "events")
    geometry = {(r["arm"], r["id"]): r for r in records(branches, "events")}
    baseline = {(r["arm"], r["rule"], int(r["area"])): r for r in records(branches, "summary")}
    data, sensitivity = [], []
    for arm in ARMS:
        group = [r for r in truths if r["arm"] == arm]
        ids = [r["id"] for r in group]
        assert len(set(ids)) == len(ids) == 275
        yes = [geometry.get((arm, i)) for i in ids]
        assert [bool(s) for s in yes] == [r["alert"] == "True" for r in group]
        high = np.array([bool(r) and r["high"] == "True" for r in yes])[:, None]
        distance = np.array([float(r["distance"]) if r else 0 for r in yes])[:, None]
        a = load(raw, arm, ids)
        b = load(line, arm, ids)
        for key in ("circle", "axis"):
            np.testing.assert_array_equal(a[key], b[key])
        c = a["circle"]
        u = a["axis"]
        f = b["first512"]
        for k in BUDGET:
            np.testing.assert_array_equal(f <= k, (c if k == 512 else u) <= k)
        variants = dict(
            circle=c,
            axis=u,
            normal=a["normal"],
            first512=f,
            high=np.where(high, u, c),
            guarded_prefix=np.where(high, f, c),
            inverse=np.where(distance > 2 * R, u, c),
            farprefix=np.where(distance > 2 * R, f, c),
            far1R=np.where(distance > R, u, c),
            far4R=np.where(distance > 4 * R, u, c),
        )
        if arm == "mix":
            variants.update(third=a["third"], late2048=b["late2048"])
        for i, metric in enumerate(("tiny_hit", "tiny_half", "ends_hit", "ends_half")):
            subset = np.array([r[metric.split("_")[0]] == "True" for r in group])
            assert subset.sum() == (213 if i < 2 else 96)
            ref = np.bincount(c[subset, i], minlength=K + 2).cumsum()
            for rule, ranks in variants.items():
                curve = np.bincount(ranks[subset, i], minlength=K + 2).cumsum()
                for lo, hi in zip((1, 513, 2049), BUDGET, strict=True):
                    check = baseline.get((arm, rule, hi))
                    if check:
                        assert curve[hi] == int(float(check[metric]))
                    diff = (curve - ref)[lo : hi + 1]
                    data.append(dict(
                        arm=arm, metric=metric, rule=rule, start=lo, end=hi,
                        n=subset.sum(), end_count=curve[hi], end_delta=diff[-1],
                        mean=curve[lo : hi + 1].mean(), delta=diff.mean(),
                        better=(diff > 0).sum(), worse=(diff < 0).sum(),
                        minimum=diff.min(), maximum=diff.max(),
                    ))
        for z in (1, 2, 4):
            sel = distance[distance > 0]
            sensitivity.append(dict(
                arm=arm, multiplier=z, cutoff=z*R, alerts=sum(bool(r) for r in yes),
                selected=(distance > z*R).sum(), min_gap=np.min(np.abs(sel-z*R)),
                selected_high=(high & (distance > z*R)).sum(),
            ))
    table("ranges.csv", data)
    table("thresholds.csv", sensitivity)
    save("summary.json", dict(
        inputs=[raw, line, branches], base="circle", range=[1, K],
        unit="paired counts at each integer budget", verified=True,
    ))


if __name__ == "__main__":
    main()
