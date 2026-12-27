"""HAAR4b. Separate new locations from detection and actual last-read coordinates."""

import numpy as np
from common import OUT, expired, parent_file, save
from evidence.policy import standard
from evidence.verify import groups, mask_cells
from haar.audit import take, N, P
from haar.combine import picks
from peakspace.peaks import select
from phasegrid.score import split
from scorecard import parents, read, table
from smalltower.pairs import summarize, cutoff_law
from smalltower.score import load, TAPS


def restrict(data, idx, mode):
    scores = np.full(data.shape, -np.inf)
    np.put_along_axis(scores, idx, take(data, idx), 1)
    pred = select(scores, N, mode)
    assert np.isfinite(pred.score).all()
    return pred


def combine(a, b):
    return np.clip((a + standard(b)) * 0.5, a - 1.5, a + 1.5)


def product(p, first, prior, rank):
    src = read(first)
    rows, h, g, ref = groups(p)
    ids = [r["id"] for r in rows + h]
    assert ids == read(first, p + ".json")["ids"]
    job = read(src["curves"])["index"][p]["784"]
    assert ids == read(job, "design.json")["ids"]
    high = split(load(job, "half", 784)[:, TAPS.index(12), 2], 784)
    peak = select(high, N, "far32")
    with np.load(parent_file(first, p + ".npz")) as f:
        data = {k: f[k] for k in f.files}
    with np.load(parent_file(prior, p + ".npz")) as f:
        np.testing.assert_array_equal(f["up_high32.chosen"], data["new.up_high"])
    head = standard(data["g2"])
    base = combine(head, peak.score)
    with np.load(parent_file(rank, "dino." + p + ".npz")) as f:
        np.testing.assert_array_equal(np.column_stack([head, base]), f["score"])
    ix = g["pos"][g["tiny"][g["pos"]]]
    mask = mask_cells([rows[i] for i in ix], N) > 0
    lowmask = mask_cells([rows[i] for i in ix], 20) > 0
    headhit = take(lowmask, data["first"][ix]).any(1)
    peaks = np.zeros_like(mask)
    np.put_along_axis(peaks, peak.positions[ix], True, axis=1)
    pos = []
    rowsout = []
    bank = {}

    def evaluate(arm, z, loc, mixed=True):
        stats, flags, _, m = summarize(z, g, rows)
        final = headhit if loc is None else take(mask, loc[ix]).any(1)
        cut = stats["cut"]
        live = (head - 1.5 <= cut) & (head + 1.5 > cut) if mixed else np.full(len(head), loc is not None)
        np.testing.assert_array_equal(np.where(live, z, head) > cut, flags)
        last = np.where(live[ix], final, headhit)
        joint = np.mean(m * last)
        if mixed:
            t, w = cutoff_law(z[g["neg"]])
            active = (head[ix] - 1.5 <= t[:, None]) & (head[ix] + 1.5 > t[:, None])
            joint = np.mean(w @ ((z[ix] > t[:, None]) & np.where(active, final, headhit)))
        delta = z[g["ix"]] - z[len(rows) :]
        rowsout.append(
            dict(
                product=p,
                arm=arm,
                **stats,
                joint=joint,
                raw_hit=final.sum(),
                hit=last.sum(),
                alert_hit=(last & flags[ix]).sum(),
                calls=live[16 : len(rows)].sum(),
                near=(delta[g["close"]] > 0).sum()
            )
        )
        bank[arm + ".score"] = z
        bank[arm + ".last"] = last
        bank[arm + ".live"] = live
        if loc is not None:
            bank[arm + ".pos"] = loc

    evaluate("g2", head, None, False)
    evaluate("full", base, peak.positions)
    candidate = data["all.candidate"]
    for name in src["features"]:
        pix = restrict(data["feature." + name], candidate, "pair")
        evaluate("aux." + name, combine(head, pix.score), pix.positions)
    for item in data:
        if not item.startswith("all."):
            continue
        name = item[4:]
        new = data["new." + name][ix]
        assert take(data["allowed"][ix], new).all()
        current = data[item]
        for key, target in (("truth", mask), ("joint", peaks & mask), ("peak", peaks)):
            hit = take(target, new).any(1)
            refhit = take(target, data["new.heat"][ix]).any(1)
            donor = None
            if name in src["features"]:
                field = data["new.candidate"][ix]
                values = data["feature." + name][ix][:, field].swapaxes(0, 1)
                assigned = picks(values, 32)
                observed = np.take_along_axis(take(target, field)[:, None, :], assigned, axis=-1).any(2)
                np.testing.assert_array_equal(observed.diagonal(), hit)
                donor = float((observed.sum() - hit.sum()) / (len(ix) - 1))
            pos.append(
                dict(
                    product=p,
                    arm=name,
                    target=key,
                    hit=hit.sum(),
                    gain=(hit & ~refhit).sum(),
                    loss=(~hit & refhit).sum(),
                    donor=donor,
                    unrestricted=take(target, current[ix]).any(1).sum(),
                )
            )
        proj = restrict(data["shallow"], current, "far32")
        evaluate("proj." + name, standard(proj.score), proj.positions, False)
        paid = restrict(high, current, "far32")
        evaluate("late." + name, combine(head, paid.score), paid.positions)
    np.savez_compressed(OUT / (p + ".npz"), **bank)
    return pos, rowsout


def main():
    first, prior, rank = parents()[:3]
    loc = []
    report = []
    for p in P:
        expired()
        a, b = product(p, first, prior, rank)
        loc.extend(a)
        report.extend(b)
        print(p, flush=True)
    for title, data, names in (("locations", loc, ("arm", "target")), ("quality", report, ("arm",))):
        table(title + "-product.csv", data)
        totals = []
        for source in data:
            if source["product"] != P[0]:
                continue
            row = {k: source[k] for k in names}
            subset = [r for r in data if all(r[k] == s for k, s in row.items())]
            assert [r["product"] for r in subset] == list(P)
            for k in source:
                if k in names or k in ("product", "cut") or source[k] is None:
                    continue
                vals = np.array([r[k] for r in subset])
                row[k] = vals.mean() if k in ("m14", "joint", "roc05", "roc05_all", "auc_all") else vals.sum()
            if title == "quality":
                ref = [r for r in data if r["arm"] == "g2"]
                delta = np.array([a["m14"] - b["m14"] for a, b in zip(subset, ref, strict=True)])
                row.update(vs_head=delta.mean(), wins=(delta > 1e-12).sum(), losses=(delta < -1e-12).sum())
            totals.append(row)
        table(title + ".csv", totals)
    save(
        "summary.json",
        dict(
            first=first,
            prior=prior,
            rank=rank,
            products=P,
            scope="No image exclusion at detection. Local projection is 56-square support, not a finer-scale native prediction. Full late maps, selection restricts retrieval only.",
        ),
    )


if __name__ == "__main__":
    main()
