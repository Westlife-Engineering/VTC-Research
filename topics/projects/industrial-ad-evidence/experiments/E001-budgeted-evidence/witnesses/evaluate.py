"""DINO28d. Evaluate each bank separately, never choosing subsets based on labels."""

import csv
import numpy as np
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from frontier.quality import median
from peakspace.peaks import select
from scorecard import read, parents, table
from smalltower.pairs import summarize
from witnesses.subsets import FULL, LEAVE, SPECIAL, SIDES, fields, worst


def evaluate(p, side, rule, source, ref):
    rows, h, g, refs = groups(p)
    ids = [r["id"] for r in rows + h]
    bank = [r["id"] for r in refs]
    cfg = read(source, p + ".json")
    other = read(ref, p + ".json")
    assert cfg["ids"] == ids == other["ids"] and cfg["refs"] == bank == other["refs"]
    with np.load(parent_file(source, p + ".npz")) as f:
        d = f["dist"]
    n = side // 14
    assert d.shape == (len(ids), n * n, 8) and sha(d.tobytes()) == cfg["digest"]["dist"]
    N = FULL + len(SPECIAL)
    raw = np.empty((N, len(ids)))
    ix = np.empty((*raw.shape, 2), np.int32)
    center = np.empty_like(ix)
    seen = set()
    maxfield = np.full_like(d[:, :, 0], -np.inf)

    def record(k, x):
        expired()
        assert k not in seen
        seen.add(k)
        peak = select(x, n, rule)
        raw[k - 1] = peak.score
        ix[k - 1] = peak.positions
        v = (x.astype(float) - peak.score[:16].mean()) / peak.score[:16].std()
        center[k - 1] = median(v, peak.positions, n)

    for mask, field in fields(d):
        if mask in LEAVE:
            np.maximum(maxfield, field, out=maxfield)
        record(mask, field)
    assert seen == set(range(1, FULL + 1))
    second = np.partition(d, 1, axis=2)[:, :, 1]
    np.testing.assert_array_equal(maxfield, second)
    record(FULL + 1, second)
    raw[-1], drop = worst(raw)
    src = np.array(LEAVE)[drop] - 1
    ix[-1] = ix[src, np.arange(len(ids))]
    center[-1] = center[src, np.arange(len(ids))]
    assert np.all(raw[:, :16].std(1) > 1e-8)
    score = np.stack([standard(r) for r in raw])
    tiny = g["pos"][g["tiny"][g["pos"]]]
    assert tiny.tolist() == other["tiny"]
    old = list(csv.DictReader(parent_file(ref, "by.csv").open()))
    stats = []
    with np.load(parent_file(ref, p + ".npz")) as baseline:
        for j, (x, z) in enumerate(zip(raw, score)):
            a, flags, beats, m = summarize(z, g, rows)
            assert np.array_equal(flags, x > x[:16].max())
            assert np.array_equal(beats, x[tiny, None] > x[g["neg"]])
            if j in (FULL - 1, FULL):
                arm = rule + "." + ("raw" if j == FULL - 1 else "second")
                for name, v in (("score", z), ("ix", ix[j]), ("center", center[j])):
                    np.testing.assert_array_equal(v, baseline[arm + "." + name])
                rec = next(r for r in old if r["product"] == p and r["arm"] == arm)
                for k, v in a.items():
                    assert float(rec[k]) == v, (k, v, rec[k])
            stats.append(
                dict(
                    product=p,
                    side=side,
                    rule=rule,
                    subset=j + 1 if j < FULL else SPECIAL[j - FULL],
                    k=(j + 1).bit_count() if j < FULL else 7,
                    fit_mu=x[:16].mean(),
                    fit_sd=x[:16].std(),
                    fit_max=x[:16].max(),
                    argmax_train=x[:16].argmax(),
                    argmax_normal=g["neg"][x[g["neg"]].argmax()],
                    normal=len(g["neg"]),
                    ntiny=len(tiny),
                    positive=len(g["pos"]),
                    visible_pairs=len(h),
                    **a
                )
            )
    np.savez_compressed(OUT / (p + ".npz"), raw=raw, score=score, ix=ix, center=center, drop=drop)
    save(p + ".json", dict(ids=ids, refs=bank, side=side, rule=rule, extra=SPECIAL, source=source))
    print(p, side, len(stats), stats[FULL - 1]["m14"], stats[FULL]["m14"], stats[-1]["m14"], flush=True)
    return stats


def main():
    source, ref = parents()[:2]
    side = read(source)["side"]
    assert read(ref)["job"] == source and read(ref)["side"] == side and side in SIDES
    rule = "g2" if side < 588 else "far32"
    stats = [r for p in P for r in evaluate(p, side, rule, source, ref)]
    table("by.csv", stats)
    save(
        "summary.json",
        dict(
            source=source,
            ref=ref,
            side=side,
            products=P,
            rule=rule,
            subsets=FULL,
            extra=SPECIAL,
            verified=True,
            order="Rows 0..254 are subset mask minus one. 255 second. 256 worst_image.",
        ),
    )


if __name__ == "__main__":
    main()
