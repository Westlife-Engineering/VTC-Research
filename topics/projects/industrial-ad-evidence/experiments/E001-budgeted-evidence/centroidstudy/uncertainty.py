"""Product-stratified uncertainty for frozen reporting policies. Scores and calls never change."""

from math import comb
import csv
import numpy as np
from common import save, parent_file
from scale.score import alerts
from evidence.verify import groups
from scorecard import read, parents, table
from contrast.score import P

MAIN = ("V", "H", "R", "VH", "HR", "VR", "VHR", "median")
LIGHT = ("MA", "MG", "isoMG", "plainMG", "plainMA", "MWAG")
ARMS = MAIN + LIGHT
REPS = 8192


def prepare(p, core, cheap, area):
    cfg = read(read(core)["fit"])
    rows, h, g, refs = groups(p)
    with np.load(parent_file(cfg["fixed"], p + ".npz")) as f:
        tiny = f["tiny"]
        x = f["280b12.score"][tiny]
        s = f["mean.score"]
        sizes = f["sizes"]
    observed = []
    for job, keys in ((core, MAIN), (cheap, LIGHT)):
        with np.load(parent_file(job, p + ".areas.npz")) as f:
            np.testing.assert_array_equal(tiny, f["tiny"])
            np.testing.assert_array_equal(sizes, f["sizes"])
            observed += [f[key][:, area] / sizes for key in keys]
    v = np.stack(observed, axis=1)
    t = max(s[:16])
    early = x - 1.5 > t
    assert (early <= (s[tiny] > t)).all()
    beats = x[:, None] - 1.5 > s[g["neg"]]
    w = alerts(beats, 14)
    assert len(tiny) == len(x)
    return v, early, beats, w


def main():
    core, cheap = parents()[:2]
    rng = np.random.default_rng(94861)
    pairs = (
        [("median", k) for k in ARMS if k != "median"]
        + [("VHR", k) for k in ("VH", "HR", "MG", "MA", "isoMG", "plainMG")]
        + [("HR", "MG"), ("plainMG", "MG")]
    )
    tables = []
    intervals = []
    for j, area in enumerate((512, 2048)):
        data = {}
        macro = []
        for p in P:
            v, e, b, w = prepare(p, core, cheap, j)
            n, m = b.shape
            tc = rng.multinomial(n, np.full(n, 1 / n), size=REPS)
            nc = rng.multinomial(m, np.full(m, 1 / m), size=REPS)
            law = np.array([comb(z, 14) / comb(m, 14) for z in range(m + 1)])
            weighted = law[nc @ b.T] * tc
            boot = (weighted @ v) / n
            count = tc @ e.astype(float)
            num = (tc * e) @ v
            half = (tc * e) @ (v >= 0.5).astype(float)
            cover = (w @ v) / n
            loo = np.stack([alerts(np.delete(b, i, axis=1), 14) @ v / n for i in range(m)])
            data[p] = dict(
                v=v, e=e, b=b, w=w, cover=cover, boot=boot, count=count, num=num, half=half, loo=loo
            )
            macro.append(cover)
        for left, right in pairs:
            i, k = ARMS.index(left), ARMS.index(right)

            def change(a):
                return a[..., k] - a[..., i]

            true = change(np.array(macro))
            point = true.mean()
            draws = np.mean([change(d["boot"]) for d in data.values()], 0)
            early = np.concatenate([change(d["v"])[d["e"]] for d in data.values()])
            nboot = sum(d["count"] for d in data.values())
            eboot = sum(change(d["num"]) for d in data.values()) / nboot
            hboot = sum(change(d["half"]) for d in data.values())
            dropneg = []
            droppos = []
            for pid, p in enumerate(P):
                d = data[p]
                effect = change(d["v"])
                q = effect[d["e"]]
                leave = change(d["loo"])
                omit = (d["cover"] * len(effect) - d["w"][:, None] * d["v"]) / (len(effect) - 1)
                dropneg.extend(point + (leave - true[pid]) / 6)
                droppos.extend(point + (change(omit) - true[pid]) / 6)
                lo, hi = np.quantile(change(d["boot"]), [0.025, 0.975])
                tables.append(
                    dict(
                        area=area,
                        product=p,
                        left=left,
                        right=right,
                        early=len(q),
                        n=len(effect),
                        early_change=q.mean(),
                        m14_change=true[pid],
                        better=(q > 0).sum(),
                        worse=(q < 0).sum(),
                        low=lo,
                        high=hi,
                        omit_neg_low=leave.min(),
                        omit_neg_high=leave.max(),
                    )
                )
            lo, hi = np.quantile(draws, [0.025, 0.975])
            elo, ehi = np.quantile(eboot, [0.025, 0.975])
            hlo, hhi = np.quantile(hboot, [0.025, 0.975])
            intervals.append(
                dict(
                    area=area,
                    left=left,
                    right=right,
                    m14_change=point,
                    low=lo,
                    high=hi,
                    early_change=early.mean(),
                    early_lo=elo,
                    early_hi=ehi,
                    early_up=(early > 0).sum(),
                    early_down=(early < 0).sum(),
                    half_lo=hlo,
                    half_hi=hhi,
                    positive_products=(true > 1.0e-12).sum(),
                    loo_min=(true.sum() - true.max()) / 5,
                    loo_max=(true.sum() - true.min()) / 5,
                    normal_min=min(dropneg),
                    normal_max=max(dropneg),
                    tiny_min=min(droppos),
                    tiny_max=max(droppos),
                )
            )
        gold = {
            (row["arm"], int(row["area"])): row
            for job in (cheap, core)
            for row in csv.DictReader(parent_file(job, "macro.csv").open())
        }
        for record in intervals:
            arm, base, a = record["right"], record["left"], record["area"]

            def delta(key):
                return float(gold[arm, a][key]) - float(gold[base, a][key])

            assert abs(record["m14_change"] - delta("m14_cover")) < 1.0e-10
            assert abs(record["early_change"] - delta("early_cover")) < 1.0e-10
    table("intervals.csv", intervals)
    table("by.csv", tables)
    save("summary.json", dict(core=core, cheap=cheap, draws=REPS, seed=94861, verified=True))


if __name__ == "__main__":
    main()
