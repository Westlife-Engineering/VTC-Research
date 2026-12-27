"""NORMAL1c. Fixed-peak reductions, reselected peaks and a threshold-exact second read."""

import numpy as np
from common import OUT, expired, save, parent_file
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups, mask_cells
from peakspace.peaks import select, get
from phasegrid.score import split
from scorecard import parents, read, table
from smalltower.pairs import summarize, cutoff_law
from smalltower.score import TAPS, load


def row_stats(p, name, mode, s, head, first, last, g, rows, h, ref_flag):
    stats, flag, _, m = summarize(s, g, rows)
    t = stats["cut"]
    pos, neg = g["pos"], g["neg"]
    tiny = pos[g["tiny"][pos]]
    start, stop = slice(16, len(rows)), len(rows)
    near = (s[g["ix"]] > s[stop:])[g["close"]].sum()
    if mode == "paid":
        live = (head - 1.5 <= t) & (head + 1.5 > t)
        np.testing.assert_array_equal(flag, np.where(live, s, head) > t)
        terminal = np.where(live[tiny], last, first)
        u, w = cutoff_law(s[neg])
        open = (head[tiny] - 1.5 <= u[:, None]) & (head[tiny] + 1.5 > u[:, None])
        joint = (w @ ((s[tiny] > u[:, None]) & np.where(open, last, first))).mean()
    else:
        live = np.zeros_like(s, bool)
        terminal = first
        joint = (m * terminal).mean()
    record = dict(
        product=p,
        arm=name,
        mode=mode,
        **stats,
        near=near,
        joint=joint,
        hit=terminal.sum(),
        alert_hit=(terminal & flag[tiny]).sum(),
        calls=live[start].sum(),
        on=(flag[tiny] & ~ref_flag[tiny]).sum(),
        off=(~flag[tiny] & ref_flag[tiny]).sum(),
        fp_on=(flag[neg] & ~ref_flag[neg]).sum(),
        fp_off=(~flag[neg] & ref_flag[neg]).sum()
    )
    return record, np.column_stack((s, flag, live)), m, terminal


def process(p, job, keys, curves, rank):
    rows, h, g, ref = groups(p)
    m = read(job, p + ".json")
    assert [r["id"] for r in rows + h] == m["ids"] and m["refs"] == [r["id"] for r in ref]
    with np.load(parent_file(job, p + ".npz")) as f:
        maps = {k: split(f[k].reshape(len(rows + h), 100, 4), 280) for k in keys}
    run = read(curves)["index"][p]["784"]
    assert read(run, "design.json")["ids"] == m["ids"]
    fine = split(load(run, "half", 784)[:, TAPS.index(12), 2], 784)
    tail = select(fine, 56, "far32")
    old = select(maps["raw"], 20, "g2")
    pos, neg = g["pos"], g["neg"]
    micro = pos[g["tiny"][pos]]
    hidden = np.arange(len(rows), len(rows + h))
    mask = lambda n: mask_cells([rows[i] for i in micro], n) > 0
    target = mask(20)
    last = get(mask(56), tail.positions[micro]).any(1)
    oldhit = get(target, old.positions[micro]).any(1)
    base = old.score
    x = standard(base)
    late = standard(tail.score)
    fuse = lambda a: np.clip((a + late) * 0.5, a - 1.5, a + 1.5)
    with np.load(parent_file(rank, "dino." + p + ".npz")) as f:
        np.testing.assert_array_equal(np.column_stack((x, fuse(x))), f["score"])
    prior = base > base[:16].max()
    high = neg[prior[neg]]
    top = neg[np.argsort(-base[neg])[:3]]
    labels = {
        "fit": np.arange(16),
        "normal": neg,
        "normal_top3": top,
        "normal_fp": high,
        "tiny": micro,
        "tiny_hit": micro[oldhit],
        "tiny_miss": micro[~oldhit],
        "hidden": hidden,
        "matched": g["ix"],
    }
    results = []
    deltas = []
    parts = {}
    for name, z in maps.items():
        peak = select(z, 20, "g2")
        fixed = get(z, old.positions).astype(float).mean(1)
        assert (peak.score <= base + 1e-7).all() and (fixed <= peak.score + 1e-7).all()
        newhit = get(target, peak.positions[micro]).any(1)
        parts[name + ".positions"] = peak.positions
        for mode, s, j, hit in (
            ("fixed", fixed, None, oldhit),
            ("new", peak.score, None, newhit),
            ("paid", fuse(standard(peak.score)), standard(peak.score), newhit),
        ):
            prior_s = fuse(x) if mode == "paid" else base
            r, v, a, b = row_stats(p, name, mode, s, j, hit, last, g, rows, h, prior_s > prior_s[:16].max())
            r.update(
                old_cut_fp=(s[neg] > prior_s[:16].max()).sum(),
                old_cut_tp=(s[micro] > prior_s[:16].max()).sum(),
            )
            results.append(r)
            parts[name + "." + mode] = v
            parts[name + "." + mode + ".tiny"] = np.column_stack((a, b))
        change = (np.sort(old.positions, axis=1) != np.sort(peak.positions, axis=1)).any(1)
        for label, idx in labels.items():
            deltas.append(
                dict(
                    arm=name,
                    product=p,
                    group=label,
                    n=len(idx),
                    initial=base[idx].sum(),
                    fix=(base[idx] - fixed[idx]).sum(),
                    new=(base[idx] - peak.score[idx]).sum(),
                    changed=change[idx].sum(),
                    fraction_fix=(1 - fixed[idx] / base[idx]).sum(),
                    fraction_new=(1 - peak.score[idx] / base[idx]).sum(),
                )
            )
    np.savez_compressed(OUT / (p + ".npz"), **parts)
    return results, deltas


def main():
    job, rank = parents()[:2]
    info = read(job)
    curves = read(info["fit"])["curves"]
    assert curves == read(rank)["dino"]
    results = []
    deltas = []
    for p in P:
        expired()
        a, b = process(p, job, info["keys"], curves, rank)
        results.extend(a)
        deltas.extend(b)
        print(p, flush=True)
    table("product.csv", results)
    table("drop.csv", deltas)
    macro = []
    for src in results:
        if src["product"] != P[0]:
            continue
        name = src["arm"]
        mode = src["mode"]
        entries = [r for r in results if r["arm"] == name and r["mode"] == mode]
        ref = [r for r in results if r["arm"] == "raw" and r["mode"] == mode]
        assert [r["product"] for r in entries] == list(P)
        row = dict(arm=name, mode=mode)
        for k in src:
            if k in row or k in ("product", "cut"):
                continue
            row[k] = (np.mean if k in ("m14", "roc05", "roc05_all", "auc_all", "joint") else np.sum)(
                [r[k] for r in entries]
            )
        delta = np.array([r["m14"] - u["m14"] for r, u in zip(entries, ref)])
        loo = (delta.sum() - delta) / 5
        row.update(
            diff=delta.mean(),
            wins=(delta > 1e-12).sum(),
            losses=(delta < -1e-12).sum(),
            lo=loo.min(),
            hi=loo.max(),
        )
        macro.append(row)
    table("macro.csv", macro)
    summary = []
    for r in deltas:
        if r["product"] != P[0]:
            continue
        v = [x for x in deltas if x["arm"] == r["arm"] and x["group"] == r["group"]]
        n = sum(x["n"] for x in v)
        d = dict(arm=r["arm"], group=r["group"], n=n)
        for k in ("initial", "fix", "new", "changed", "fraction_fix", "fraction_new"):
            d[k] = sum(x[k] for x in v) / n
        summary.append(d)
    table("shift.csv", summary)
    save(
        "summary.json",
        dict(
            source=job,
            rank=rank,
            curves=curves,
            keys=info["keys"],
            modes=["fixed", "new", "paid"],
            products=P,
        ),
    )


if __name__ == "__main__":
    main()
