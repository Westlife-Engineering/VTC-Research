"""K13. Pair the physical 384-row paths against equally selected dense controls."""

import csv
import numpy as np
from common import parent_file, metrics, save, sha
from earlywin.core import PRODUCTS6, DEPTHS
from earlywin.score import collect, readpos, top2, paired_roc
from evidence.verify import mask_cells
from scorecard import parents, read, table, roc_weights
from vision.analyze import reduce


def summaries(scores, tiny, neg, name):
    v = scores[name]
    d = name.split(".")[1]
    ref = scores["full." + d]
    y = ~neg
    y[:16] = False
    rec, alarm = metrics(v[16:], y[16:], tiny[16:], v[:16], ref[16:] > ref[:16].max())
    rec["roc05"] = roc_weights(v, neg)[tiny].mean()
    rec["fixed_fp"] = int((neg & (v > ref[:16].max())).sum())
    rec["fixed_micro"] = int((tiny & (v > ref[:16].max())).sum())
    return rec


def main():
    k11, k12, k8 = parents()[:3]
    a, b, c = map(read, (k11, k12, k8))
    assert a["index"] == b["index"] == c["index"] and a["n"] == b["n"] == 602
    assert tuple(a["depths"]) == tuple(b["depths"]) == tuple(c["depths"]) == DEPTHS
    hashes = [
        {r["id"]: r for r in csv.DictReader(parent_file(j, "checks.csv").open())} for j in (k11, k12, k8)
    ]
    outcomes = []
    audits = []
    boots = []
    for p in PRODUCTS6:
        meta, rows, cells, choices, _ = collect(a["index"][p])
        with np.load(parent_file(k11, p + ".npz")) as f:
            compact = f["sparse"]
            small = f["small"]
        bridge = np.load(parent_file(k12, p + ".npy"))
        dense = np.load(parent_file(k8, p + ".npy"))
        ids = [r["id"] for r in rows]
        for i, rid in enumerate(ids):
            assert sha(compact[i].tobytes()) == hashes[0][rid]["sparse"]
            assert sha(small[i].tobytes()) == hashes[0][rid]["small"]
            assert sha(bridge[i].tobytes()) == hashes[1][rid]["sha"]
            assert sha(dense[i].tobytes()) == hashes[2][rid]["sha"]
        maps = {
            t: np.stack([cells[t, k] for k in DEPTHS], 1) for t in ("full", "uniform", "mean", "mean_sel")
        }
        maps.update({"small": small, "small_one": small})
        maps.update({"compact_" + key: compact[:, i] for i, key in enumerate(a["arms"])})
        maps.update({key: bridge[:, i] for i, key in enumerate(b["arms"])})
        for tag, ctrl in (("compact_mean", "neither"), ("mean_near_8", "block16")):
            baseline = dense[:, c["arms"].index(ctrl)]
            sel = choices["mean"]
            for j, d in enumerate(DEPTHS):
                diff = abs(maps[tag][:, j] - baseline[:, j])
                err = diff[sel]
                score = reduce(maps[tag][:, j], 2)
                gold = reduce(np.where(sel, baseline[:, j], -1e4), 2)
                audits.append(
                    dict(
                        product=p,
                        depth=d,
                        arm=tag,
                        control=ctrl,
                        max_grid=err.max(),
                        mean_grid=err.mean(),
                        max_score=abs(score - gold).max(),
                        flip=int(((score[16:] > score[:16].max()) != (gold[16:] > gold[:16].max())).sum()),
                    )
                )
        scores = {}
        for tag, x in maps.items():
            v = reduce(x, 1 if tag == "small_one" else 2)
            for j, d in enumerate(DEPTHS):
                scores[tag + "." + str(d)] = v[:, j]
            t = v[:, 1:]
            scores[tag + ".fusion"] = ((t - t[:16].mean(0)) / t[:16].std(0)).mean(1)
        save(
            p + "-predictions.json",
            dict(ids=ids, refs=meta["refs"], scores={k: v.tolist() for k, v in scores.items()}),
        )
        tiny = np.array([r["tiny"] for r in rows], bool)
        neg = ~np.array([r["label"] for r in rows], bool)
        neg[:16] = False
        count = {n: mask_cells([r for r in rows if r["tiny"]], n) for n in (10, 12, 14)}
        boots.append(paired_roc(scores, neg, tiny, [933, PRODUCTS6.index(p)]))
        for name in scores:
            tag, d = name.split(".")
            rec = summaries(scores, tiny, neg, name)
            rec.update(arm=tag, depth=d, product=p)
            if d != "fusion":
                x = maps[tag][tiny, DEPTHS.index(int(d))]
                y = top2(x)[:, : 1 if tag == "small_one" else 2]
                hit = readpos(count[int(x.shape[1] ** 0.5)], y).any(1)
                rec["hit"] = int(hit.sum())
                rec["alert_hit"] = int((hit & (scores[name][tiny] > rec["cut"])).sum())
            outcomes.append(rec)
    table("audit.csv", audits)
    table("products.csv", outcomes)
    summary = []
    for name in scores:
        tag, d = name.split(".")
        selected = [r for r in outcomes if r["arm"] == tag and r["depth"] == d]
        assert len(selected) == 6
        r = dict(arm=tag, depth=d)
        for col in ("auc", "roc05"):
            r[col] = float(np.mean([x[col] for x in selected]))
        for col in (
            "micro",
            "fp",
            "tp",
            "micro_up",
            "micro_down",
            "hit",
            "alert_hit",
            "fixed_micro",
            "fixed_fp",
        ):
            if col in selected[0]:
                r[col] = sum(v[col] for v in selected)
        for ctrl in ("compact_mean.23", "full.16", "uniform.23"):
            delta = np.mean([batch[name] - batch[ctrl] for batch in boots], 0)
            r[ctrl + "_lo"], r[ctrl + "_hi"] = np.quantile(delta, [0.025, 0.975])
        summary.append(r)
    table("summary.csv", summary)
    best = max(
        (x for x in summary if x["arm"] in b["arms"] and x["arm"].startswith("mean_") and x["depth"] == "23"),
        key=lambda r: r["roc05"],
    )
    save("summary.json", dict(summary=summary, best=best["arm"]))


if __name__ == "__main__":
    main()
