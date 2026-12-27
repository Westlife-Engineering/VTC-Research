"""K31. Paired B1 wall/CPU times and matched stopping cost."""

from collections import defaultdict
import numpy as np
from common import parent_file, read_jsonl, save
from earlywin.core import population, PRODUCTS6
from scorecard import parents, read, table


def main():
    k30, k29 = parents()[:2]
    cfg = read(k30, "protocol.json")
    assert cfg["source"] == k29 and set(cfg["products"]) == set(PRODUCTS6)
    occ = read(k30, "occupancy.json")["samples"]
    assert occ and not any(x.get("error") or x.get("foreign") for x in occ)
    boards = {x["state"].split(",")[0] for x in occ}
    assert len(boards) == 1
    logs = read_jsonl(parent_file(k30, "latency.jsonl"))
    ids = [r for p in PRODUCTS6 for r in population(p)[1][16:]]
    assert len(ids) == 506 and len(logs) == len(cfg["arms"]) * (60 + 2 * 506)
    index = {(r["arm"], r["id"], r["stage"]): r for r in logs}
    assert len(index) == len(logs) and max(r["err"] for r in logs) == 0
    labels = np.array([r["label"] for r in ids], bool)
    tiny = np.array([r["tiny"] for r in ids], bool)
    keys = np.array([r["product"] for r in ids])
    masks = {p: np.flatnonzero(keys == p) for p in PRODUCTS6}
    rng = np.random.default_rng(62019)
    draws = np.concatenate([rng.choice(i, (4000, len(i))) for i in masks.values()], 1)
    summary = []
    details = []
    comparisons = []
    time = {}
    depths = {}
    for tag in cfg["arms"]:
        data = [[index[tag, r["id"], s] for s in ("forward", "reverse")] for r in ids]
        for r, (left, right) in zip(ids, data, strict=True):
            assert left["product"] == right["product"] == r["product"]
            for k in ("depth", "reads", "alert", "z"):
                assert left[k] == right[k]
        d = np.array([a["depth"] for a, _ in data])
        reads = np.array([a["reads"] for a, _ in data])
        reported = np.array([a["alert"] for a, _ in data])
        x = np.array([[r["ms"] for r in u] for u in data])
        cpu = np.array([[r["cpu_ms"] for r in u] for u in data])
        time[tag] = x
        depths[tag] = d
        for label, ii in [("total", np.arange(506)), *masks.items()]:
            z = x[ii]
            row = dict(
                arm=tag,
                scope=label,
                n=len(ii),
                mean=float(z.mean()),
                p50=float(np.median(z)),
                p95=float(np.percentile(z, 95)),
                forward=float(z[:, 0].mean()),
                reverse=float(z[:, 1].mean()),
                cpu=float(cpu[ii].mean()),
                depth=float(d[ii].mean()),
                reads=float(reads[ii].mean()),
                tp=int((labels & reported)[ii].sum()),
                micro=int((tiny & reported)[ii].sum()),
                fp=int((~labels & reported)[ii].sum()),
                ng_ms=float(x[ii][labels[ii]].mean()),
                normal_ms=float(x[ii][~labels[ii]].mean()),
                max_mib=max(r["peak_mib"] for j in ii for r in data[j]),
            )
            for step in (8, 12, 14, 16, 20, 23):
                row["depth" + str(step)] = int((d[ii] == step).sum())
            (summary if label == "total" else details).append(row)
    for arm, x in time.items():
        for ctrl, y in time.items():
            if arm == ctrl:
                continue
            diff = (x - y).mean(1)
            lo, hi = np.percentile(diff[draws].mean(1), [2.5, 97.5])
            comparisons.append(
                dict(
                    arm=arm,
                    control=ctrl,
                    delta=diff.mean(),
                    lo=lo,
                    hi=hi,
                    p95_delta=np.percentile(x, 95) - np.percentile(y, 95),
                    wins=int((diff < 0).sum()),
                    normal=diff[~labels].mean(),
                    anomaly=diff[labels].mean(),
                    delta_depth=(depths[arm] - depths[ctrl]).mean(),
                    forward=(x[:, 0] - y[:, 0]).mean(),
                    reverse=(x[:, 1] - y[:, 1]).mean(),
                )
            )
    table("summary.csv", summary)
    table("products.csv", details)
    table("paired.csv", comparisons)
    save("summary.json", dict(board=next(iter(boards)), results=summary))


if __name__ == "__main__":
    main()
