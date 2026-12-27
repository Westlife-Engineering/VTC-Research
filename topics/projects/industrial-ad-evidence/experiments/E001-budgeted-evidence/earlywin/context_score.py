"""K09. Same masks; separate downstream reads, context, and fixed thresholds."""

import csv
import numpy as np
from common import metrics, parent_file, save, sha
from earlywin.context import ARMS
from earlywin.core import PRODUCTS6, DEPTHS
from earlywin.score import collect, readpos, top2
from evidence.verify import mask_cells
from scorecard import parents, read, roc_weights, table
from vision.analyze import reduce


def main():
    k8, k3 = parents()[:2]
    index = read(k3)["index"]
    cfg = read(k8)
    assert cfg["index"] == index and not cfg["pilot"] and tuple(cfg["arms"]) == ARMS
    checks = {r["id"]: r for r in csv.DictReader(parent_file(k8, "checks.csv").open())}
    assert len(checks) == cfg["count"] == 602
    effects = []
    outcomes = []
    for p in PRODUCTS6:
        meta, rows, original, choices, _ = collect(index[p])
        selected = choices["mean"]
        maps = np.load(parent_file(k8, p + ".npy"))
        assert all(sha(x.tobytes()) == checks[r["id"]]["sha"] for r, x in zip(rows, maps, strict=True))
        arms = {"full": np.stack([original["full", d] for d in DEPTHS], 1)}
        for a in ("full", *ARMS):
            if a != "full":
                arms[a] = maps[:, ARMS.index(a)]
            arms[a + "_sel"] = np.where(selected[:, None, :], arms[a], -1e4)
        z = {k: reduce(x, 2) for k, x in arms.items()}
        prior = read(k3, p + "-predictions.json")["scores"]
        for a in ("full", "mean", "mean_sel"):
            for j, k in enumerate(DEPTHS):
                assert np.array_equal(z[a][:, j], prior[a + "." + str(k)])
        save(p + ".json", dict(ids=meta["ids"], scores={k: v.tolist() for k, v in z.items()}))
        dev = np.arange(len(rows)) >= 16
        y = np.array([r["label"] for r in rows], bool)
        neg = dev & ~y
        tiny = np.array([r["tiny"] for r in rows], bool)
        count = mask_cells([r for r in rows if r["tiny"]], 14)
        coverage = (count * selected[tiny]).sum(-1) / count.sum(-1)
        for j, k in enumerate(DEPTHS):
            cut = {a: x[:16, j].max() for a, x in z.items()}
            b = {a: x[:, j] > cut[a] for a, x in z.items()}
            fixed = {a: x[:, j] > cut["full"] for a, x in z.items()}
            lost = tiny & b["full"] & ~b["mean"]
            hit = {a: readpos(count, top2(x[tiny, j])).any(1) for a, x in arms.items()}
            for a, x in z.items():
                v = x[:, j]
                r, _ = metrics(v[dev], y[dev], tiny[dev], v[:16], b["full"][dev])
                error = np.abs(arms[a][:, j] - arms["full"][:, j])
                r.update(
                    product=p,
                    arm=a,
                    depth=k,
                    roc05=roc_weights(v, neg)[tiny].mean(),
                    fixed_micro=int((fixed[a] & tiny).sum()),
                    fixed_fp=int((fixed[a] & neg).sum()),
                    hit=int(hit[a].sum()),
                    alert_hit=int((hit[a] & b[a][tiny]).sum()),
                    sel_error=error[dev[:, None] & selected].mean(),
                    sel_worst=error[dev[:, None] & selected].max(),
                    rescue=int((lost & b[a]).sum()),
                    fixed_rescue=int((lost & fixed[a]).sum()),
                )
                outcomes.append(r)
            for i, jj in enumerate(np.flatnonzero(tiny)):
                row = dict(
                    product=p,
                    id=rows[jj]["id"],
                    depth=k,
                    lost=int(lost[jj]),
                    gain=int(b["mean"][jj] and not b["full"][jj]),
                    coverage=coverage[i],
                    group="none" if coverage[i] == 0 else ("all" if coverage[i] == 1 else "partial"),
                )
                for a in z:
                    row[a + "_live"] = int(b[a][jj])
                    row[a + "_fixed"] = int(fixed[a][jj])
                    row[a + "_margin"] = z[a][jj, j] - cut["full"]
                    row[a + "_hit"] = int(hit[a][i])
                effects.append(row)
    table("products.csv", outcomes)
    table("tiny.csv", effects)
    losses = [r for r in effects if r["depth"] == 23 and r["lost"]]
    assert len(losses) == 20
    table("losses.csv", losses)
    summary = []
    for d in DEPTHS:
        for a in arms:
            rows = [r for r in outcomes if r["arm"] == a and r["depth"] == d]
            assert len(rows) == 6
            r = dict(depth=d, arm=a)
            for name in ("auc", "roc05", "sel_error"):
                r[name] = float(np.mean([v[name] for v in rows]))
            r["sel_worst"] = float(max(v["sel_worst"] for v in rows))
            for name in (
                "micro",
                "fp",
                "micro_up",
                "micro_down",
                "fixed_micro",
                "fixed_fp",
                "hit",
                "alert_hit",
                "rescue",
                "fixed_rescue",
            ):
                r[name] = sum(v[name] for v in rows)
            summary.append(r)
    table("summary.csv", summary)
    save("summary.json", dict(arms=summary, events=len(losses)))


if __name__ == "__main__":
    main()
