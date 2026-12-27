"""DINO9. Raw winners, matched-area envelopes, and exact refinement bounds."""

from collections import defaultdict
import numpy as np
from common import OUT, expired, save, sha
from contrast.score import P
from evidence.verify import groups, mask_cells
from phasegrid.score import split
from peakspace.peaks import ARMS, SIZES, select, certificates, localize, distance
from scale.score import alerts
from scorecard import read, parents, table, dump_metrics, metric
from smalltower.bounds import MARGIN
from smalltower.pairs import summarize
from smalltower.score import load as prior, TAPS

MEAN = "m14 roc05 auc_all m14_hit m14_hit8 m14_box cover cover8 boxcover boxarea".split()
SUM = "tp micro fp win tie first hit hit8 box alert_hit alert8 alert_box".split()


def analysis(z, g, rows, loc):
    stats, alarm, beats, w = summarize(z, g, rows)
    pos = g["pos"]
    tiny = pos[g["tiny"][pos]]
    stats.pop("n")
    for key in ("hit", "hit8", "box"):
        stats["m14_" + key] = float((w * loc[key]).mean())
    for key in ("cover", "cover8", "boxcover", "boxarea"):
        stats[key] = float(loc[key].mean())
    for key in ("first", "hit", "hit8", "box"):
        stats[key] = int(loc[key].sum())
    for key, out in (("hit", "alert_hit"), ("hit8", "alert8"), ("box", "alert_box")):
        stats[out] = int((loc[key] & alarm[tiny]).sum())
    return stats, alarm, beats, w


def compare(base, now, g):
    db, ab, bb, mb = base
    d, a, b, m = now
    p = g["pos"]
    tiny = p[g["tiny"][p]]
    shared = alerts(b & bb, 14)
    info = dict(delta=m.mean() - mb.mean(), gain=(m - shared).sum(), loss=(mb - shared).sum())
    for tag, ix in (("up", tiny), ("fp", g["neg"])):
        info[tag + "_new"] = int((a[ix] & ~ab[ix]).sum())
        info[tag + "_lost"] = int((~a[ix] & ab[ix]).sum())
    return info


def macro(rows):
    d = {k: rows[0][k] for k in ("side", "arm", "patches", "pool", "k")}
    assert len(rows) == 6
    for key in SUM + ["gain", "loss", "up_new", "up_lost", "fp_new", "fp_lost"]:
        d[key] = sum(r[key] for r in rows)
    for key in MEAN + ["delta"]:
        v = np.array([r[key] for r in rows])
        d[key] = v.mean()
        if key == "delta":
            loo = (v.sum() - v) / 5
            d.update(loo_min=loo.min(), loo_max=loo.max(), positive=int((v > 1.0e-11).sum()))
    return d


def main():
    curve, d4, d5 = parents()[:3]
    assert read(d4)["curves"] == curve and read(d5)["curves"] == curve
    cfg = read(curve)
    results = defaultdict(list)
    work = defaultdict(list)
    check = []
    for p in P:
        rows, h, g, ref = groups(p)
        old = read(curve, p + ".json")
        assert old["ids"] == [r["id"] for r in rows + h]
        dev = np.arange(16, len(rows))
        pos, neg = g["pos"], g["neg"]
        tiny = pos[g["tiny"][pos]]
        storage = {}
        for side in SIZES:
            expired()
            n = side // 14
            source = cfg["index"][p][str(side)]
            design = read(source, "design.json")
            assert design["ids"] == old["ids"] and design["refs"] == [r["id"] for r in ref]
            x = prior(source, "half", side)[:, TAPS.index(12)]
            truth, upper = [split(x[:, design["support"].index(k)], side) for k in ("global", "local")]
            mask = mask_cells([rows[i] for i in tiny], n)
            native = None
            first = truth.argmax(1)
            for arm in ARMS:
                peaks = select(truth, n, arm)
                need, amount = certificates(truth, upper, peaks, n, arm, MARGIN)
                loc = localize(peaks, arm, tiny, mask, n)
                stats = analysis(peaks.score, g, rows, loc)
                if arm == "g2":
                    native = stats
                    assert peaks.score.tolist() == old["scores"][f"{side}.half.b12.global.cell2"]
                    preferred = peaks.positions
                if arm == "physical10" and side == 280:
                    np.testing.assert_array_equal(peaks.positions, preferred)
                if arm == "one":
                    np.testing.assert_array_equal(peaks.positions[:, 0], first)
                key = f"{side}.{arm}"
                out = dict(
                    product=p,
                    arm=arm,
                    side=side,
                    patches=n * n,
                    pool=peaks.pool,
                    k=peaks.positions.shape[1],
                    **stats[0],
                    **compare(native, stats, g),
                )
                results[key].append(out)
                if arm == "g2":
                    refscore = peaks.score
                equal = refscore == peaks.score
                info = dict(
                    need=need[dev],
                    work=amount[dev],
                    equal=equal[dev],
                    samefirst=peaks.positions[dev, 0] == first[dev],
                )
                if peaks.positions.shape[1] >= 2:
                    gap = distance(peaks.positions, n)
                    info.update(
                        gap=gap[dev],
                        tiny_gap=gap[tiny],
                        normal_gap=gap[neg],
                        adjacent=gap[dev] <= np.sqrt(2) * 1024 / n + 1.0e-10,
                    )
                work[key].append(info)
                for label, y in dict(
                    score=peaks.score,
                    coords=peaks.positions.astype(np.int16),
                    need=need.astype(np.int16),
                    **loc,
                ).items():
                    storage[key + "." + label] = y
            print(p, side, len(dev), flush=True)
        save(p + ".json", dict(ids=old["ids"], tiny=[rows[i]["id"] for i in tiny]))
        np.savez_compressed(OUT / (p + ".npz"), **storage)
        check.extend(dict(product=p, name=k, sha=sha(v.tobytes())) for k, v in storage.items())
    summary = []
    bench = []
    metrics = []
    for key, parts in results.items():
        d = macro(parts)
        summary.append(d)
        data = {f: np.concatenate([r[f] for r in work[key]]) for f in work[key][0]}
        assert len(data["need"]) == 506
        out = {k: d[k] for k in ("side", "arm", "patches", "pool", "k")}
        for f, x in data.items():
            out[f] = x.mean()
            if f in ("need", "work", "gap", "tiny_gap", "normal_gap"):
                out[f + "_p50"] = np.median(x)
                out[f + "_p95"] = np.percentile(x, 95)
        out["upto64"] = int((data["need"] <= 64).sum())
        out["above256"] = int((data["need"] > 256).sum())
        bench.append(out)
        metrics.append(metric("DINO9", "six-dev", key, "m14", d["m14"], "fraction", "macro.csv"))
    for label, v in (
        ("macro", summary),
        ("product", sum(results.values(), [])),
        ("work", bench),
        ("checks", check),
    ):
        table(label + ".csv", v)
    dump_metrics(metrics)
    save(
        "summary.json",
        dict(
            curve=curve,
            d4=d4,
            d5=d5,
            sides=SIZES,
            arms=ARMS,
            products=P,
            n=506,
            score="Original 14px FP32 full-gallery distances. DINO3a B12. Top-2 except one and eight.",
            loc="True selected patch, native selected cells and eight distinct patches nearest the selected set.",
            work="Original local 3x3 upper bound plus margin, replay prefix 64,256,all; counts repeated work, not time.",
            margin=MARGIN,
        ),
    )


if __name__ == "__main__":
    main()
