"""K22. All fixed depth/width controls with P20 regression and G02 pair checks."""

import numpy as np
from common import expired, save
from earlywin.core import PRODUCTS6
from earlywin.width import load, ARMS, DEPTHS, FILL
from evidence.verify import mask_cells
from retrieval.score import load as p20_load
from scale.audit import record, effect, pooled, macro
from scale.score import alerts
from scorecard import table, parents, read, roc_weights
from vision.analyze import reduce


def measure(p, rows, g, counts, x, arm, k):
    d, obs = record(p, 392, rows, g, counts, x, arm, 2, depth=k)
    z = reduce(x, 2)
    pos, neg = g["pos"], g["neg"]
    tiny = g["tiny"][pos]
    loc = ((x[pos] != FILL) * counts).sum(-1)
    d.update(
        all_roc05=float(roc_weights(z, neg)[pos].mean()),
        all_m14=float(standard(z, pos, neg).mean()),
        tiny_covered=int((loc[tiny] > 0).sum()),
        tiny_fully=int((loc[tiny] == counts[tiny].sum(-1)).sum()),
        all_covered=int((loc > 0).sum()),
        all_hit=int(
            (np.take_along_axis(counts, np.argsort(-x[pos], kind="stable", axis=1)[:, :2], axis=1) > 0)
            .any(1)
            .sum()
        ),
    )
    return d, obs


def standard(z, pos, neg):
    return alerts(z[pos, None] > z[neg], 14)


def together(records):
    d = macro(records, ("arm", "depth"))
    for k in (
        "tiny_covered",
        "tiny_fully",
        "all_covered",
        "all_hit",
        "n",
        "near_n",
        "tiny_n",
        "tiny_win",
        "v_only",
        "h_only",
    ):
        d[k] = sum(r[k] for r in records)
    for k in ("all_roc05", "all_m14"):
        d[k] = float(np.mean([r[k] for r in records]))
    return d


def movements():
    for k in DEPTHS:
        for group in ("mean", "fixed"):
            for a, b in ((256, 384), (384, 512), (512, 784)):
                yield (group + str(a), k), ("full" if b == 784 else group + str(b), k)
        for n in (256, 384, 512):
            yield ("fixed" + str(n), k), ("mean" + str(n), k)
    for a in ARMS:
        for j, k in zip(DEPTHS, DEPTHS[1:]):
            yield (a, j), (a, k)


def main():
    jobs = parents()
    idx = read(jobs[6])["index"]["7B"]
    index = {}
    summary = {}
    paired = {}
    details = []
    diffs = []
    for job in jobs[:6]:
        expired()
        p, rows, h, g, ref, maps = load(job)
        assert p not in index
        index[p] = job
        name, model, rr, hh, _, dist, cfg = p20_load(idx[p])
        assert (name, model, rr, hh) == (p, "7B", rows, h)
        for k in DEPTHS:
            np.testing.assert_array_equal(maps["full", k], dist[:, k - 1].min(-1).max(-1))
        counts = mask_cells([rows[i] for i in g["pos"]], 14)
        values = {}
        for (arm, k), x in maps.items():
            v = measure(p, rows, g, counts, x, arm, k)
            values[arm, k] = v
            details.append(v[0])
            summary.setdefault((arm, k), []).append(v[0])
        for i, j in movements():
            rec = dict(
                product=p, left=i[0], layer=i[1], right=j[0], target=j[1], **effect(values[i], values[j])
            )
            paired.setdefault((i, j), []).append(rec)
            diffs.append(rec)
    assert set(index) == set(PRODUCTS6)
    table("products.csv", details)
    table("differences.csv", diffs)
    total = [together(q) for q in summary.values()]
    table("summary.csv", total)
    table("paired.csv", [pooled(q, ("left", "layer", "right", "target")) for q in paired.values()])
    save(
        "summary.json",
        dict(index=index, arms=ARMS, depths=DEPTHS, p20=jobs[6], p20_count=774 * len(DEPTHS), summary=total),
    )


if __name__ == "__main__":
    main()
