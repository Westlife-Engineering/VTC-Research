"""K24. All-order averages of six disjoint score-map substitutions."""

from math import comb
import numpy as np
from common import expired, save
from earlywin.width import DEPTHS, FILL, load
from earlywin.wider import PAIRS
from earlywin.score import top2, readpos
from evidence.verify import mask_cells
from scale.score import alerts
from scorecard import table, parents, read
from vision.analyze import reduce

FACTORS = ("old_in", "old_out", "new_in", "new_out", "normal_old", "normal_new")


def coefficients(n):
    m = np.zeros((n, 1 << n))
    for j in range(n):
        for code in range(1 << n):
            if (code >> j) & 1:
                continue
            w = 1 / (n * comb(n - 1, code.bit_count()))
            m[j, code] = -w
            m[j, code | (1 << j)] = w
    assert np.allclose(m.sum(0), np.eye(1, 1 << n, (1 << n) - 1)[0] - np.eye(1, 1 << n)[0])
    return m


def hybrids(x, y, inside=None):
    old = x != FILL
    assert np.all((y != FILL) >= old)
    flags = (old, ~old) if inside is None else (old & inside, old & ~inside, ~old & inside, ~old & ~inside)
    result = []
    for code in range(1 << len(flags)):
        z = x.copy()
        for j, mask in enumerate(flags):
            if code & (1 << j):
                z[mask] = y[mask]
        result.append(z)
    assert np.array_equal(result[-1], y)
    return np.stack(result)


def scores(x, y, inside, pos, neg):
    p = hybrids(x[pos], y[pos], inside)
    n = hybrids(x[neg], y[neg])
    positive = reduce(p, 2)
    negative = reduce(n, 2)
    hit = np.stack([readpos(inside, top2(z)).any(1) for z in p])
    coverage = np.any((p != FILL) & inside[None], axis=-1)
    result = []
    for i in range(4):
        for j in range(16):
            w = alerts(positive[j, :, None] > negative[i], 14)
            result.append(np.stack([w, w * hit[j], hit[j].astype(float), coverage[j].astype(float)]))
    return np.stack(result)


def main():
    k22, k23 = parents()[:2]
    check = read(k22)["summary"]
    matrix = coefficients(6)
    parts = []
    summaries = {}
    for p, job in read(k22)["index"].items():
        expired()
        _, rows, h, g, refs, maps = load(job)
        tiny = g["pos"][g["tiny"][g["pos"]]]
        mask = mask_cells([rows[i] for i in tiny], 14) > 0
        for arm in ("mean", "fixed"):
            for lo, hi in PAIRS:
                a = arm + str(lo)
                b = arm + str(hi) if hi < 784 else "full"
                for depth in DEPTHS:
                    outcomes = scores(maps[a, depth], maps[b, depth], mask, tiny, g["neg"])
                    values = np.einsum("cs,smi->cmi", matrix, outcomes)
                    np.testing.assert_allclose(values.sum(0), outcomes[-1] - outcomes[0], atol=2e-12)
                    for j, metric in enumerate(("m14", "joint", "hit", "coverage")):
                        agg = np.mean if j < 2 else np.sum
                        rec = dict(
                            policy=arm,
                            lo=lo,
                            hi=hi,
                            depth=depth,
                            metric=metric,
                            product=p,
                            before=agg(outcomes[0, j]),
                            after=agg(outcomes[-1, j]),
                        )
                        rec.update({name: agg(values[i, j]) for i, name in enumerate(FACTORS)})
                        parts.append(rec)
                        summaries.setdefault((arm, lo, hi, depth, metric), []).append(rec)
    total = []
    for (arm, lo, hi, k, m), group in summaries.items():
        assert len(group) == 6
        agg = np.mean if m in ("m14", "joint") else np.sum
        entry = dict(policy=arm, lo=lo, hi=hi, depth=k, metric=m)
        for name in ("before", "after", *FACTORS):
            entry[name] = float(agg([r[name] for r in group]))
        entry["delta"] = entry["after"] - entry["before"]
        assert abs(sum(entry[name] for name in FACTORS) - entry["delta"]) < 1.0e-9
        reference = dict(m14="m14", joint="m14_hit", hit="tiny_hit", coverage="tiny_covered")[m]
        for n, col in ((lo, "before"), (hi, "after")):
            target = "full" if n == 784 else arm + str(n)
            value = next(z[reference] for z in check if z["arm"] == target and z["depth"] == k)
            assert abs(entry[col] - value) < 1.0e-9
        total.append(entry)
    table("summary.csv", total)
    table("products.csv", parts)
    save(
        "summary.json",
        dict(
            records=len(total),
            vertices=64,
            factors=FACTORS,
            source=k23,
            note="positive in/out by annotated cells, 'out' may still contain defect context; after-prediction analysis",
        ),
    )


if __name__ == "__main__":
    main()
