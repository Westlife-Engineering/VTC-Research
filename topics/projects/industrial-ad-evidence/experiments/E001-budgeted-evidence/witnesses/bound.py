"""Does extending the support displace the largest sensitivity to a new reference?"""

import numpy as np
from common import expired, parent_file, save
from contrast.score import P
from evidence.verify import groups
from peakspace.peaks import select
from scorecard import parents, read, table
from witnesses.expanded import cube
from witnesses.local_score import score
from witnesses.trace import FOCUS
from witnesses.subsets import FULL, LEAVE


def candidates(x, n, rule):
    best = x.argmin(1)
    two = np.partition(x, 1, axis=1)
    first = two[:, 0, :]
    second = two[:, 1, :]
    allow = np.arange(len(x))[:, None]
    query = np.arange(x.shape[2])[None, :]
    assert np.array_equal(first, x[allow, best, query])
    z = select(first, n, rule)
    raw = []
    sep = []
    count = []
    changed = []
    both = []
    assigned = best[np.arange(len(x))[:, None], z.positions]
    for j in range(x.shape[1]):
        where = best == j
        test = np.where(where, second, first)
        pick = select(test, n, rule)
        raw.append(pick.score)
        count.append((test > first).sum(1))
        sep.append((test - first).max(1))
        changed.append((pick.positions != z.positions).any(1))
        both.append((assigned == j).sum(1))
    raw = np.stack(raw)
    if rule == "g2":
        assert np.all(raw >= z.score)
    return z.score, raw, np.stack(count), np.stack(sep), np.stack(changed), np.stack(both)


def inspect(p, job, baseline, side, res):
    expired()
    rows, h, g, refs = groups(p)
    full = cube(job, p, rows + h, refs)
    n = side // 14
    start = FOCUS[p][0] if p in FOCUS else None
    critical = FOCUS[p][1] if p in FOCUS else None
    tiny = g["pos"][g["tiny"][g["pos"]]]
    neg = g["neg"]
    with np.load(parent_file(baseline, p + ".npz")) as f:
        old = f["raw"]
    for rule in (("g2", "far32") if n > 28 else ("g2",)):
        for size in (8, 64):
            base, raw, count, sep, changes, both = candidates(full[:, :size, :], n, rule)
            if size == 8 and read(baseline)["rule"] == rule:
                np.testing.assert_array_equal(base, old[FULL - 1])
                np.testing.assert_array_equal(raw, old[np.array(LEAVE) - 1])
            stats = score(raw, base, g, tiny, len(rows))
            delta = stats["delta"]
            broad = raw - base
            head = dict(product=p, side=side, rule=rule, bank=size)

            def report(key, idx):
                selected = idx[np.argmin(delta[idx])]
                fit = idx[np.argmax(broad[idx, :16].max(1))]
                rec = dict(
                    **head,
                    scope=key,
                    base=stats["m14"][0] - delta[0],
                    active=(abs(delta[idx]) > 1e-12).sum(),
                    min=delta[selected],
                    worst=selected,
                    mean=delta[idx].mean(),
                    max=delta[idx].max(),
                    fit=fit,
                    fitted_delta=delta[fit],
                    raw_up=(broad[idx] > 0).mean(),
                    raw_down=(broad[idx] < 0).mean(),
                    touch=(count[idx] > 0).mean(),
                    dev_max=broad[idx][:, neg].max(),
                    tiny_max=broad[idx][:, tiny].max()
                )
                if start is not None:
                    rec.update(
                        focus=start,
                        focus_lift=broad[idx, start].max(),
                        focus_worst=idx[broad[idx, start].argmax()],
                    )
                res["ranges"].append(rec)

            report("old", np.arange(8))
            if size > 8:
                report("new", np.arange(8, 64))
                report("all", np.arange(64))
            for j in range(size):
                rec = dict(
                    **head,
                    reference=j,
                    critical=int(j == critical),
                    early=broad[j, :16].max(),
                    normal=broad[j, neg].max(),
                    tiny=broad[j, tiny].max(),
                    changed_normal=(broad[j, neg] != 0).sum(),
                    changed_tiny=(broad[j, tiny] != 0).sum(),
                    **{k: v[j] for k, v in stats.items()}
                )
                if start is not None:
                    rec.update(
                        focus=start,
                        focus_lift=broad[j, start],
                        focus_peak=int(changes[j, start]),
                        focus_num=count[j, start],
                        focus_gap=sep[j, start],
                        focus_dominated=both[j, start],
                    )
                res["reference"].append(rec)


def main():
    jobs = parents()
    res = dict(ranges=[], reference=[])
    for job, ref in zip(jobs[:4], jobs[4:8], strict=True):
        side = read(job)["side"]
        assert read(ref)["side"] == side and read(ref)["source"] == read(job)["source"]
        for p in P:
            inspect(p, job, ref, side, res)
        print(side, flush=True)
    agg = []
    for tag in dict.fromkeys((r["side"], r["rule"], r["bank"], r["scope"]) for r in res["ranges"]):
        rows = [r for r in res["ranges"] if (r["side"], r["rule"], r["bank"], r["scope"]) == tag]
        assert len(rows) == 6
        rec = dict(zip(("side", "rule", "bank", "scope"), tag))
        for k in (
            "base",
            "min",
            "mean",
            "max",
            "fitted_delta",
            "raw_up",
            "raw_down",
            "touch",
            "dev_max",
            "tiny_max",
        ):
            rec[k] = np.mean([r[k] for r in rows])
        rec.update(active=sum(r["active"] for r in rows), worst_product=min(r["min"] for r in rows))
        agg.append(rec)
    res["macro"] = agg
    for name, v in res.items():
        table(name + ".csv", v)
    save(
        "summary.json",
        dict(
            jobs=jobs[:4], verified=True, scope="all 8 vs all 64, one deletion", records=len(res["reference"])
        ),
    )


if __name__ == "__main__":
    main()
