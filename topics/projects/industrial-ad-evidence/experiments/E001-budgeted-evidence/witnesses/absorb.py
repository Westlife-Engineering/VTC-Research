"""Score shifts and post hoc localization. No mask-based changes to images or predictions."""

import csv
import numpy as np
from common import OUT, expired, save, parent_file
from contrast.score import P
from evidence.verify import groups, mask_cells
from peakspace.peaks import select
from scorecard import parents, read, table
from witnesses.expanded import cube
from witnesses.path import split
from witnesses.transitions import change, probability
from witnesses.trace import FOCUS


def paths(p, job):
    rows, h, g, refs = groups(p)
    pool = cube(job, p, rows + h, refs)
    old = pool[:, :8].min(1)
    new = pool[:, 8:].min(1)
    extra = pool[:, 8:].argmin(1) + 8
    return old, np.minimum(old, new), extra


def harvest(jobs, bound):
    truth = list(csv.DictReader(parent_file(bound, "ranges.csv").open()))
    for job in jobs:
        side = read(job)["side"]
        n = side // 14
        rule = "far32" if side > 392 else "g2"
        for p in P:
            expired()
            a, b, extra = paths(p, job)
            peak = [select(v, n, rule) for v in (a, b)]
            raw = np.stack([z.score for z in peak])
            positions = np.stack([z.positions for z in peak])
            np.savez_compressed(
                OUT / f"{side}.{p}.npz",
                old=a,
                new=b,
                extra=extra.astype(np.uint8),
                raw=raw,
                positions=positions,
            )
            rows, h, g, refs = groups(p)
            tiny = g["pos"][g["tiny"][g["pos"]]]
            for j, k in enumerate((8, 64)):
                gold = next(
                    r
                    for r in truth
                    if r["product"] == p
                    and r["rule"] == rule
                    and int(r["side"]) == side
                    and int(r["bank"]) == k
                )
                pred = probability((raw[j, tiny, None] > raw[j, g["neg"]]).sum(-1), len(g["neg"])).mean()
                assert abs(pred - float(gold["base"])) < 1e-12
        print("verified", side, flush=True)


def inspect(job, p, out):
    side = read(job)["side"]
    n = side // 14
    rows, h, g, refs = groups(p)
    tiny = g["pos"][g["tiny"][g["pos"]]]
    neg = g["neg"]
    with np.load(OUT / f"{side}.{p}.npz") as f:
        a, b = f["old"].astype(float), f["new"].astype(float)
        raw = f["raw"]
        first, last = f["positions"]
        extra = f["extra"]
    delta = a - b
    assert delta.min() >= 0
    q = lambda x: np.take_along_axis(x, first, 1)
    fixed = q(delta)
    drop = raw[0] - raw[1]
    rerank = drop - fixed.mean(-1)
    assert np.allclose(rerank, q(b).mean(1) - raw[1])
    if side <= 392:
        assert np.all(rerank <= 0)
    cuts = raw[:, :16].max(1)
    alarm = raw > cuts[:, None]
    beats = raw[:, tiny, None] > raw[:, None, neg]
    gain, loss, share = change(*beats)
    code = dict(side=side, product=p)
    d = split(raw, tiny, neg, 0, 1)
    assert abs((gain - loss).mean() - d["m14_new"] + d["m14_old"]) < 1e-12
    omit = neg[neg != FOCUS[p][0]] if p in FOCUS else neg
    old, new = probability((raw[:, tiny, None] > raw[:, None, omit]).sum(-1), len(omit)).mean(1)
    gap = raw[:, g["ix"]] - raw[:, len(rows) :]
    rec = dict(
        **code,
        **d,
        net=d["m14_new"] - d["m14_old"],
        gain=gain.mean(),
        loss=loss.mean(),
        drop_omit=new - old,
        cut_drop=cuts[0] - cuts[1],
        fp_old=alarm[0, neg].sum(),
        fp_new=alarm[1, neg].sum(),
        micro_gained=(~alarm[0, tiny] & alarm[1, tiny]).sum(),
        micro_lost=(alarm[0, tiny] & ~alarm[1, tiny]).sum(),
        win_old=(gap[0] > 0).sum(),
        win_new=(gap[1] > 0).sum(),
        gap_drop=(gap[0] - gap[1]).mean(),
        dominant=neg[np.argmax(abs(share.mean(0)))],
        dominant_share=share.mean(0)[np.argmax(abs(share.mean(0)))],
    )
    for name, idx in (
        ("tiny", tiny),
        ("normal", neg),
        ("fit", np.arange(16)),
        ("visible", g["ix"]),
        ("hidden", np.arange(len(rows), len(rows) + len(h))),
    ):
        rec.update(
            {
                name + "_drop": drop[idx].mean(),
                name + "_peak_drop": fixed[idx].mean(),
                name + "_repick": rerank[idx].mean(),
                name + "_peak_changed": (first[idx] != last[idx]).any(1).mean(),
                name + "_grid_drop": delta[idx].mean(),
                name + "_same_score": (drop[idx] == 0).sum(),
                name + "_larger": (drop[idx] < 0).sum(),
            }
        )
    # Post-score diagnostics only. Even pixels with no originally selected peak are represented.
    count = mask_cells([rows[i] for i in tiny], n)
    weight = count / count.sum(1, keepdims=True)
    hit = np.take_along_axis(count > 0, first[tiny], axis=1)
    hit_new = np.take_along_axis(count > 0, last[tiny], axis=1)
    changes = fixed[tiny]
    rec.update(
        hit=hit.any(1).sum(),
        hit_new=hit_new.any(1).sum(),
        lost_hit=(hit.any(1) & ~hit_new.any(1)).sum(),
        gained_hit=(~hit.any(1) & hit_new.any(1)).sum(),
        touch_peak=hit.sum(),
        peaks=hit.size,
        touch_delta=changes[hit].sum(),
        others_delta=changes[~hit].sum(),
        q_touch=(changes * hit).mean(),
        q_background=(changes * ~hit).mean(),
        loss_touch=loss[hit.any(1)].sum(),
        gain_touch=gain[hit.any(1)].sum(),
        loss_all=loss.sum(),
        gain_all=gain.sum(),
    )
    for name, x in (("old", a), ("drop", delta), ("fraction", delta / np.maximum(a, 1e-10))):
        transfer = x[tiny] @ weight.T
        own = transfer.diagonal()
        other = (transfer.sum(1) - own) / (len(tiny) - 1)
        rec["region_" + name] = own.mean()
        rec["donor_" + name] = other.mean()
        rec["higher_" + name] = (own > other).sum()
    matched = []
    for j, i in enumerate(tiny):
        target = np.flatnonzero(count[j])
        pool = np.flatnonzero(count[j] == 0)
        dist = abs(a[i, target, None] - a[i, pool])
        best = dist.argmin(1)
        d0 = dist[np.arange(len(target)), best]
        ix = pool[best]
        accept = d0 <= 0.005
        w = weight[j, target] * accept
        matched.append([w.sum(), w @ a[i, target], w @ a[i, ix], w @ delta[i, target], w @ delta[i, ix]])
        out["tiny"].append(
            dict(
                **code,
                row=i,
                drop=drop[i],
                peak_drop=changes[j].mean(),
                touch=(changes[j] * hit[j]).mean(),
                miss=(changes[j] * ~hit[j]).mean(),
                old_hit=int(hit[j].any()),
                new_hit=int(hit_new[j].any()),
                gain=gain[j],
                loss=loss[j],
                old_alert=int(alarm[0, i]),
                new_alert=int(alarm[1, i]),
                first_ref=int(q(extra)[i, 0]) if changes[j, 0] > 0 else None,
                second_ref=int(q(extra)[i, 1]) if changes[j, 1] > 0 else None,
            )
        )
    val = np.array(matched).mean(0)
    rec["matched"] = val[0]
    for k, y in zip(("mask_old", "control_old", "mask_drop", "control_drop"), val[1:]):
        rec[k] = y / val[0] if val[0] > 0 else 0.0
    rec["n"] = len(tiny)
    out["product"].append(rec)
    for j, i in enumerate(neg):
        out["normal"].append(
            dict(
                **code,
                row=i,
                old=raw[0, i],
                new=raw[1, i],
                change=share[:, j].mean(),
                focus=int(p in FOCUS and i == FOCUS[p][0]),
            )
        )


def main():
    jobs = parents()[:4]
    bound = parents()[4]
    harvest(jobs, bound)
    out = dict(product=[], tiny=[], normal=[], macro=[])
    for job in jobs:
        for p in P:
            expired()
            inspect(job, p, out)
        side = read(job)["side"]
        rows = [r for r in out["product"] if r["side"] == side]
        keys = {
            "gain_touch",
            "loss_touch",
            "gain_all",
            "loss_all",
            "touch_peak",
            "peaks",
            "touch_delta",
            "others_delta",
            "hit",
            "hit_new",
            "lost_hit",
            "gained_hit",
            "n",
        }
        record = dict(side=side)
        for k in rows[0]:
            if k in ("side", "product", "dominant", "dominant_share"):
                continue
            values = [r[k] for r in rows]
            record[k] = (
                sum(values)
                if k in keys
                or k.startswith(("micro", "fp_", "win_", "higher_"))
                or k.endswith(("_same_score", "_larger"))
                else np.mean(values)
            )
        out["macro"].append(record)
    for name, data in out.items():
        table(name + ".csv", data)
    save("summary.json", dict(jobs=jobs, bound=bound, matched=0.005, verified=True))


if __name__ == "__main__":
    main()
