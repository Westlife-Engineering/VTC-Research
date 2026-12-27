"""K27. Exact precedence-constrained attribution for tri12, shared object strata."""

import itertools
from collections import defaultdict
import numpy as np
from common import expired, save
from earlywin.width import FILL, load
from decision.sequence import ARMS, reference
from evidence.policy import standard
from evidence.verify import mask_cells
from scale.score import alerts
from scorecard import table, read, parents
from vision.analyze import reduce

LAYERS = (8, 12, 20)
WIDTHS = (256, 384, 512)
STEPS = tuple(itertools.product(range(3), repeat=3))
ZERO = (0, 0, 0)
FULL = (2, 2, 2)


def order_matrix():
    m = np.zeros((6, 27))
    count = 0
    for path in itertools.permutations(range(6)):
        if any(path.index(i) > path.index(i + 1) for i in (0, 2, 4)):
            continue
        stage = [0, 0, 0]
        for step in path:
            m[step, STEPS.index(tuple(stage))] -= 1
            stage[step // 2] += 1
            m[step, STEPS.index(tuple(stage))] += 1
        count += 1
    assert count == 90
    m /= count
    np.testing.assert_allclose(m.sum(0), np.eye(1, 27, 26)[0] - np.eye(1, 27)[0], atol=1e-12)
    return m


def group_ids(maps, tiny, mask):
    result = np.full(len(tiny), 784)
    for n in WIDTHS[::-1]:
        covered = np.any((maps["mean" + str(n), 8][tiny] != FILL) & mask, axis=1)
        result[covered] = n
    return result


def score(maps, key, logs, tiny, neg):
    raw = {}
    for k in LAYERS:
        a = maps[key, k]
        b = maps["full", k]
        raw[k] = [standard(reduce(x, 2)) for x in (a, np.where(a != FILL, b, FILL), b)]
    results = []
    first = []
    signals = []
    for step in STEPS:
        z = {k: raw[k][j] for k, j in zip(LAYERS, step)}
        v = reference(z, *ARMS["tri12"])
        if step in (ZERO, FULL):
            ref = key if step == ZERO else "full"
            np.testing.assert_array_equal(v, logs["plans"][ref]["tri12"]["scores"])
        hit = v[tiny, None] > v[neg]
        first.append(hit)
        results.append(alerts(hit, 14))
        signals.append(v)
    return np.stack(results), np.stack(first), np.stack(signals)


def main():
    k22, u30 = parents()[:2]
    matrix = order_matrix()
    details = []
    strata = []
    controls = []
    for p, job in read(k22)["index"].items():
        expired()
        _, rows, h, g, ref, maps = load(job)
        logs = read(u30, p + ".json")
        assert logs["ids"] == [r["id"] for r in rows + h]
        pos, neg = g["pos"], g["neg"]
        tiny = pos[g["tiny"][pos]]
        mask = mask_cells([rows[i] for i in tiny], 14) > 0
        newly = group_ids(maps, tiny, mask)
        for policy in ("mean", "fixed"):
            for width in WIDTHS:
                arm = policy + str(width)
                m, beats, z = score(maps, arm, logs, tiny, neg)
                attrib = matrix @ m
                np.testing.assert_allclose(attrib.sum(0), m[-1] - m[0], atol=1e-12)
                labels = [f"b{k}_{a}" for k in LAYERS for a in ("context", "peaks")]
                for start in (256, 384, 512, 784):
                    sel = newly == start
                    r = dict(
                        product=p,
                        arm=arm,
                        group=start,
                        n=sel.sum(),
                        base=m[0, sel].sum(),
                        full=m[-1, sel].sum(),
                        delta=(m[-1, sel] - m[0, sel]).sum() / len(tiny),
                    )
                    for name, x in zip(labels, attrib):
                        r[name] = x[sel].sum() / len(tiny)
                    strata.append(r)
                for j, step in enumerate(STEPS):
                    key = "".join(map(str, step))
                    shared = alerts(beats[j] & beats[0], 14)
                    v = z[j]
                    cut = max(v[:16])
                    rec = dict(
                        product=p,
                        arm=arm,
                        step=key,
                        m14=m[j].mean(),
                        gain=(m[j] - shared).sum(),
                        loss=(m[0] - shared).sum(),
                        up=(m[j] - m[0]).mean(),
                        micro=int((v[tiny] > cut).sum()),
                        fp=int((v[neg] > cut).sum()),
                        win=int((v[g["ix"]] > v[len(rows) :]).sum()),
                    )
                    details.append(rec)
    table("products.csv", details)
    table("groups.csv", strata)
    for data, field, file in ((details, "step", "scores.csv"), (strata, "group", "parts.csv")):
        by = defaultdict(list)
        for r in data:
            by[r["arm"], r[field]].append(r)
        out = []
        for (arm, value), entries in by.items():
            assert len(entries) == 6
            result = {"arm": arm, field: value}
            for key in entries[0]:
                if key in (*result, "product"):
                    continue
                agg = (
                    np.sum if key in ("base", "full", "n", "micro", "fp", "win", "gain", "loss") else np.mean
                )
                result[key] = agg([r[key] for r in entries])
            out.append(result)
        if field == "group":
            for arm in {v["arm"] for v in out}:
                subset = [r for r in out if r["arm"] == arm]
                rec = dict(arm=arm, **{k: sum(r[k] for r in subset) for k in ("n", "delta", *labels)})
                assert rec["n"] == 213 and abs(sum(rec[k] for k in labels) - rec["delta"]) < 1.0e-10
                controls.append(rec)
        table(file, out)
    table("summary.csv", controls)
    save(
        "summary.json",
        dict(
            combinations=27, orders=90, groups="first dynamic budget with lesion on selected support", n=213
        ),
    )


if __name__ == "__main__":
    main()
