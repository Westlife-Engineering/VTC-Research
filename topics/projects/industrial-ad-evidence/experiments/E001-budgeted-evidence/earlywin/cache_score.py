"""K16. Cached rectangular attention versus the full K12 global block."""

import csv
import numpy as np
from common import parent_file, save, sha
from earlywin.core import DEPTHS, PRODUCTS6
from earlywin.score import top2, readpos, collect
from earlywin.compact_score import summaries
from evidence.verify import mask_cells
from vision.analyze import reduce
from scorecard import table, read, parents


def main():
    k15, k12 = parents()[:2]
    a, b = read(k15), read(k12)
    assert a["index"] == b["index"] and a["n"] == b["n"] == 602
    seq = [
        {r["id"]: r["sha"] for r in csv.DictReader(parent_file(j, "checks.csv").open())} for j in (k15, k12)
    ]
    outcomes = []
    for p in PRODUCTS6:
        meta, rows, cells, choices, _ = collect(a["index"][p])
        fast, base = [np.load(parent_file(j, p + ".npy")) for j in (k15, k12)]
        for i, r in enumerate(rows):
            assert seq[0][r["id"]] == sha(fast[i].tobytes())
            assert seq[1][r["id"]] == sha(base[i].tobytes())
        scores = {"full." + str(d): reduce(cells["full", d], 2) for d in DEPTHS}
        for j, tag in enumerate(a["arms"]):
            for k, d in enumerate(DEPTHS):
                scores[tag + "." + str(d)] = reduce(fast[:, j, k], 2)
        save(
            p + "-predictions.json",
            dict(ids=meta["ids"], refs=meta["refs"], scores={k: v.tolist() for k, v in scores.items()}),
        )
        tiny = np.array([r["tiny"] for r in rows], bool)
        neg = ~np.array([r["label"] for r in rows], bool)
        neg[:16] = False
        masks = mask_cells([r for r in rows if r["tiny"]], 14)
        for j, tag in enumerate(a["arms"]):
            sel = choices[tag.split("_")[0]]
            for k, d in enumerate(DEPTHS):
                x = fast[:, j, k]
                y = base[:, b["arms"].index(tag.replace("cache", "pool")), k]
                assert np.array_equal(sel, x > -1e3) and np.array_equal(sel, y > -1e3)
                z = reduce(x, 2)
                v = reduce(y, 2)
                r = summaries(scores, tiny, neg, tag + "." + str(d))
                hit = readpos(masks, top2(x[tiny])).any(1)
                old = readpos(masks, top2(y[tiny])).any(1)
                alert = z > z[:16].max()
                truth = v > v[:16].max()
                err = abs(x - y)[sel]
                r.update(
                    product=p,
                    arm=tag,
                    depth=d,
                    max_grid=float(err.max()),
                    mean_grid=float(err.mean()),
                    max_score=float(abs(z - v).max()),
                    mean_score=float(abs(z - v).mean()),
                    flips=int((alert[16:] != truth[16:]).sum()),
                    fixed_flips=int(((z[16:] > v[:16].max()) != truth[16:]).sum()),
                    hit=int(hit.sum()),
                    hit_flips=int((hit != old).sum()),
                    alert_hit=int((alert[tiny] & hit).sum()),
                )
                outcomes.append(r)
    table("products.csv", outcomes)
    summary = []
    for tag in a["arms"]:
        for d in DEPTHS:
            records = [r for r in outcomes if r["arm"] == tag and r["depth"] == d]
            assert len(records) == 6
            stats = dict(arm=tag, depth=d)
            for col in ("auc", "roc05", "mean_grid", "mean_score"):
                stats[col] = float(np.mean([r[col] for r in records]))
            for col in ("max_score", "max_grid"):
                stats[col] = max(r[col] for r in records)
            for col in ("micro", "fp", "tp", "flips", "fixed_flips", "hit", "hit_flips", "alert_hit"):
                stats[col] = sum(r[col] for r in records)
            summary.append(stats)
    table("summary.csv", summary)
    save("summary.json", dict(summary=summary, kv_bytes=a["kv_bytes"]))


if __name__ == "__main__":
    main()
