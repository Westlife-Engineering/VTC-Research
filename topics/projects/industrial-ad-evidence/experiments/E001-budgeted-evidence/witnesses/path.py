"""Exact directed swaps and insertions. Inspect late insertions and global stress tests."""

import csv
import numpy as np
from common import expired, parent_file, save
from contrast.score import P
from evidence.verify import groups
from scorecard import read, parents, table
from witnesses.subsets import FULL, SPECIAL, LEAVE, SIDES
from witnesses.transitions import edges, probability, change


def split(raw, tiny, neg, a, b):
    """Cross scores in the same raw distance unit. Both orders are retained."""

    def compare(i, j):
        c = (raw[i, tiny, None] > raw[j, neg]).sum(1)
        return probability(c, len(neg)).mean(), int((raw[i, tiny] > raw[j, :16].max()).sum())

    aa, ab, ba, bb = (np.array(compare(i, j)) for i, j in ((a, a), (a, b), (b, a), (b, b)))
    r = {}
    for j, key in enumerate(("m14", "micro")):
        r[key + "_old"] = aa[j]
        r[key + "_new"] = bb[j]
        r[key + "_move_query"] = ba[j]
        r[key + "_move_control"] = ab[j]
        r[key + "_query"] = 0.5 * (ba[j] - aa[j] + bb[j] - ab[j])
        r[key + "_control"] = 0.5 * (ab[j] - aa[j] + bb[j] - ba[j])
        assert abs(r[key + "_query"] + r[key + "_control"] - bb[j] + aa[j]) < 1e-10
    return r


def analyze(p, job, side, out):
    rows, h, g, refs = groups(p)
    spec = read(job, p + ".json")
    assert spec["ids"] == [r["id"] for r in rows + h] and spec["refs"] == [r["id"] for r in refs]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    neg = g["neg"]
    dev = np.arange(16, len(rows))
    with np.load(parent_file(job, p + ".npz")) as f:
        raw = f["raw"]
        ix = f["ix"]
        drop = f["drop"]
    fit = raw[:, :16].max(1)
    flag = raw > fit[:, None]
    beats = raw[:, tiny, None] > raw[:, None, neg]
    wins = beats.sum(-1)
    m14 = probability(wins, len(neg)).mean(-1)
    known = [r for r in csv.DictReader(parent_file(job, "by.csv").open()) if r["product"] == p]
    np.testing.assert_allclose(m14, [float(r["m14"]) for r in known], atol=1e-13, rtol=0)
    above = raw[FULL - 1] == raw[FULL]
    match = raw[-1] == raw[FULL]
    out["noncommute"].append(
        dict(
            side=side,
            product=p,
            n=len(dev),
            same_full_second=above[dev].sum(),
            same_worst_second=match[dev].sum(),
            worst_exceeds_second=(raw[-1, dev] > raw[FULL, dev]).sum(),
            full_exceeds_second=(raw[FULL - 1, dev] > raw[FULL, dev]).sum(),
            worst_second_abs=np.mean(abs(raw[-1, dev] - raw[FULL, dev])),
        )
    )
    for kind in ("add", "swap"):
        for k in range(1, 8):
            expired()
            a, b, r = edges(k, kind)
            # Sum within the same pairing without constructing millions of normal assignments.
            shared = probability((beats[a] & beats[b]).sum(-1), len(neg)).mean(-1)
            gain = m14[b] - shared
            loss = m14[a] - shared
            signed = m14[b] - m14[a]
            if kind == "swap":
                assert abs(signed.mean()) < 1e-13
            delta = raw[b][:, dev] - raw[a][:, dev]
            if kind == "add" and side < 588:
                assert delta.max() <= 0
            base = dict(side=side, product=p, kind=kind, k=k)
            rec = dict(
                **base,
                paths=len(a),
                m14=signed.mean(),
                better=(signed > 1e-12).mean(),
                worse=(signed < -1e-12).mean(),
                abs_change=abs(signed).mean(),
                lo=signed.min(),
                hi=signed.max(),
                gain=gain.mean(),
                loss=loss.mean(),
                raw_up=(delta > 0).mean(),
                raw_down=(delta < 0).mean(),
                peaks_changed=np.any(ix[a][:, dev] != ix[b][:, dev], axis=-1).mean(),
                trainmax_changed=(raw[a, :16].argmax(1) != raw[b, :16].argmax(1)).mean(),
                negmax_changed=(raw[a][:, neg].argmax(1) != raw[b][:, neg].argmax(1)).mean()
            )
            for key, j in (("micro", tiny), ("fp", neg), ("tp", g["pos"])):
                first, last = flag[a][:, j], flag[b][:, j]
                rec[key + "_up"] = (last & ~first).sum(1).mean()
                rec[key + "_down"] = (first & ~last).sum(1).mean()
            out["paths"].append(rec)
            if kind == "add":
                for i in range(8):
                    take = r == i
                    out["margins"].append(
                        dict(
                            **base,
                            ref=i,
                            paths=take.sum(),
                            m14=signed[take].mean(),
                            gain=gain[take].mean(),
                            loss=loss[take].mean(),
                            worst=signed[take].min(),
                            best=signed[take].max()
                        )
                    )
    for j, name in enumerate([str(i) for i in range(8)] + list(SPECIAL)):
        a = LEAVE[j] - 1 if j < 8 else FULL + j - 8
        b = FULL - 1
        head = dict(side=side, product=p, old=name)
        gain, loss, share = change(beats[a], beats[b])
        attribution = share.mean(0)
        assert abs(attribution.sum() - m14[b] + m14[a]) < 1e-12
        rec = dict(
            **head,
            **split(raw, tiny, neg, a, b),
            gain=gain.mean(),
            loss=loss.mean(),
            train_old=fit[a],
            train_new=fit[b],
            fit_id_old=raw[a, :16].argmax(),
            fit_id_new=raw[b, :16].argmax(),
            old_normal_max=neg[raw[a, neg].argmax()],
            new_normal_max=neg[raw[b, neg].argmax()],
            tiny_drop=(raw[b, tiny] < raw[a, tiny]).sum(),
            tiny_up=(raw[b, tiny] > raw[a, tiny]).sum(),
            normal_drop=(raw[b, neg] < raw[a, neg]).sum(),
            normal_up=(raw[b, neg] > raw[a, neg]).sum(),
            fp_old=flag[a, neg].sum(),
            fp_new=flag[b, neg].sum()
        )
        assert abs(rec["m14_new"] - rec["m14_old"] - attribution.sum()) < 1e-12
        for m in (1, 4, 8, 14):
            rec["delta_" + str(m)] = (
                probability(wins[b], len(neg), m) - probability(wins[a], len(neg), m)
            ).mean()

        def omit(t):
            return probability(wins[t, :, None] - beats[t], len(neg) - 1).mean(0)

        loo = omit(b) - omit(a)
        impact = abs(attribution).argmax()
        rec.update(
            dominant=neg[impact],
            share=attribution[impact],
            omit=loo[impact],
            min_omit=loo.min(),
            max_omit=loo.max(),
        )
        out["decompose"].append(rec)
        for i, r in enumerate(neg):
            out["normals"].append(
                dict(
                    **head,
                    row=r,
                    share=attribution[i],
                    omit=loo[i],
                    worst=drop[r],
                    old_score=raw[a, r],
                    new_score=raw[b, r],
                    old_flag=int(flag[a, r]),
                    new_flag=int(flag[b, r]),
                    outscored_old=beats[a, :, i].sum(),
                    outscored_new=beats[b, :, i].sum(),
                    dropped=(beats[a, :, i] & ~beats[b, :, i]).sum(),
                    added=(~beats[a, :, i] & beats[b, :, i]).sum()
                )
            )


def main():
    prior = parents()[0]
    jobs = read(prior)["jobs"]
    out = {n: [] for n in ("paths", "margins", "noncommute", "decompose", "normals")}
    for side in SIDES:
        for p in P:
            analyze(p, jobs[str(side)], side, out)
        print(side, flush=True)
    agg = []
    for side in SIDES:
        for kind in ("add", "swap"):
            for k in range(1, 8):
                rows = [r for r in out["paths"] if (r["side"], r["kind"], r["k"]) == (side, kind, k)]
                assert len(rows) == 6
                x = dict(side=side, kind=kind, k=k)
                for key in rows[0]:
                    if key in (*x, "product"):
                        continue
                    a = np.array([r[key] for r in rows])
                    x[key] = a.sum() if key.startswith(("micro", "fp", "tp", "paths")) else a.mean()
                agg.append(x)
    out["macro"] = agg
    for name, rows in out.items():
        table(name + ".csv", rows)
    save(
        "summary.json",
        dict(source=prior, jobs=jobs, verified=True, entries={n: len(y) for n, y in out.items()}),
    )


if __name__ == "__main__":
    main()
