"""Scoring of predetermined centers. Identity and masks are opened only after model predictions."""

from itertools import permutations
import csv
import numpy as np
from common import OUT, parent_file, save, expired
from contrast.score import P
from scorecard import parents, read, table
from subpatch.learn import evaluate, aggregate
from centroidstudy.base import FAMILIES, MODELS


def attribution(data):
    out = []
    keys = ("early_mass", "half", "capture", "m14_cover", "m14_half", "joint")
    for p in P:
        for a in (512, 2048):
            d = {r["arm"]: r for r in data if r["product"] == p and r["area"] == a}

            def item(used, k):
                return d["".join(j for j in FAMILIES if j in used) or "bias"][k]

            for j in FAMILIES:
                allrows = []
                for order in permutations(FAMILIES):
                    prev = order[: order.index(j)]
                    allrows.append([item(prev + (j,), k) - item(prev, k) for k in keys])
                out.append(dict(product=p, area=a, component=j, **dict(zip(keys, np.mean(allrows, axis=0)))))
            for k in keys:
                assert abs(sum(r[k] for r in out[-3:]) - d["VHR"][k] + d["bias"][k]) < 1.0e-10
    return out


def main():
    job = parents()[0]
    cfg = read(job)
    root = cfg["source"]
    data = []
    for p in P:
        expired()
        with np.load(parent_file(job, p + ".pred.npz")) as f:
            loc = {k[:-3]: f[k] for k in f if k.endswith(".ix")}
        data.extend(evaluate(cfg["fixed"], p, read(cfg["index"][p])["ids"], loc))
        with np.load(parent_file(root, p + ".areas.npz")) as before, np.load(OUT / (p + ".areas.npz")) as now:
            for key, new in (
                ("zero", "zero"),
                ("warm", "warm"),
                ("median", "median"),
                ("VHR", "joined.near"),
                ("V", "values3.near"),
                ("half.median", "joined.near.half"),
            ):
                np.testing.assert_array_equal(now[key], before[new])
        print("scored", p, flush=True)
    agg = aggregate(data)
    old = list(csv.DictReader(parent_file(root, "macro.csv").open()))
    for r in agg:
        if r["arm"] == "VHR":
            v = next(k for k in old if k["arm"] == "joined.near" and int(k["area"]) == r["area"])
            for k, x in r.items():
                if k != "arm":
                    assert float(v[k]) == x, (k, v[k], x)
    table("groups.csv", data)
    table("macro.csv", agg)
    table("share.csv", attribution(data))
    save("summary.json", dict(fit=job, source=root, exact=True, areas=[512, 2048]))


if __name__ == "__main__":
    main()
