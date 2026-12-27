"""DOSE8. Replay the frozen gap in paired thresholds and review areas, without choosing new locations."""

import csv
import numpy as np
from common import parent_file, save, expired
from scorecard import parents, read, table
from contrast.score import P
from dose.regions import partition
from dose.rise_score import quota
from evidence.verify import groups, mask_pixels
from peakspace.peaks import select
from mapfusion.area import pixel_set
from smalltower.pairs import cutoff_law, gate

AREAS = (512, 2048, 8192)
KEYS = ("VH", "mix", "wide", "guardVH", "guardWide", "halfWide", "doubleWide", "farVH", "farWide")
METRICS = (
    "total",
    "tiny",
    "cover",
    "main_both",
    "main_each",
    "ends_both",
    "ends_each",
    "ends_total",
    "ends_min",
)
VIEWS = ("280b12.old", "280b12.mix", "shape50.old")


def observe(r, pair):
    y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
    m = np.sort(y.astype(np.int64) * 1024 + x)
    regions = partition(m)
    result = []
    memo = {}
    for view, coord in pair.items():
        grid = 840 if view == "shape50.old" else 300
        key = (grid, *coord)
        if key not in memo:
            ids = pixel_set(coord, grid, max(AREAS))

            def curve(ids1):
                return np.isin(ids, ids1, assume_unique=True).cumsum()[np.array(AREAS) - 1] / len(ids1)

            total = curve(m)
            cols = [total >= 0.5, (total >= 0.5) & bool(r["tiny"]), total * bool(r["tiny"])]
            for label in ("main", "ends"):
                mask = regions[label]
                v = np.minimum(curve(mask[0]), curve(mask[1])) if len(mask) >= 2 else np.zeros(3)
                cols.extend([v > 0, v >= 0.5])
                if label == "ends":
                    cols.extend([(total >= 0.5) & (len(mask) >= 2), v])
            memo[key] = np.stack(cols, axis=1)
        result.append(memo[key])
    return np.stack(result)


def product(p, plan, fair, base, check):
    cfg = read(plan)
    rows, h, _, refs = groups(p)
    ids = [r["id"] for r in rows + h]
    dev = rows[16:]
    tiny = np.array([bool(r["tiny"]) and bool(r["label"]) for r in dev])
    neg = np.array([not r["label"] for r in dev])
    with np.load(parent_file(cfg["coords"], p + ".npz")) as f:
        loc = {k: f[k] for k in VIEWS}
    with np.load(parent_file(plan, p + ".npz")) as f:
        old = {k: f[k] for k in f}
    with np.load(parent_file(cfg["fixed"], p + ".npz")) as f:
        first = f["280b12.score"][: len(rows)]
        final = f["mean.score"][: len(rows)]
    src = read(base)["index"][p]
    assert read(src)["ids"] == ids
    with np.load(parent_file(src, "real.npz")) as f:
        field = f["field"]
        sel = select(field, 20, "g2")
        np.testing.assert_array_equal(sel.positions, f["sites"][:, :2])
    mu = sel.score[:16].mean()
    sd = sel.score[:16].std()
    raw = np.take_along_axis(field, sel.positions, axis=1)[16 : len(rows)].astype(float)
    x = first[16:]
    err = np.abs((raw.mean(1) - mu) / sd - x).max()
    assert err < 1.0e-10
    gap = np.ptp(raw, axis=1) / sd
    z = (raw - mu) / sd
    np.testing.assert_allclose(gap, old["gap"], atol=1.0e-10, rtol=0)
    assert np.array_equal(gap <= 1, old["gap"] <= 1)
    far = old["far"]
    score = final[16:]
    thresholds, mass = cutoff_law(score[neg])
    cuts = np.r_[final[:16].max(), thresholds][:, None]
    alert = score[None] > cuts
    need = gate(x[None], cuts, "r15")
    early = x[None] - 1.5 > cuts
    pool = early & far
    assert np.array_equal(pool[0] & (gap <= 1), old["guard"])
    record = dict(
        product=p,
        n=len(dev),
        mu=mu,
        sd=sd,
        t=cuts[0, 0],
        err=err,
        margin=np.abs(gap - 1).min(),
        far_margin=np.abs(gap[pool[0]] - 1).min(),
        eligible=pool[0].sum(),
        k=old["guard"].sum(),
        mismatch=np.sum((np.ptp(z, axis=1) <= 1) != (gap <= 1)),
    )
    d = np.zeros((3, len(dev), len(AREAS), len(METRICS)))
    for i, r in enumerate(dev):
        if r["label"]:
            d[:, i] = observe(r, {k: loc[k][i] for k in VIEWS})
    low, mix, high = d
    baseout = np.where(need[:, :, None, None], high, mix) * alert[:, :, None, None]
    routes = []
    with np.load(parent_file(fair, p + ".npz")) as ar:
        for key in KEYS:
            expired()
            bound = {"halfWide": 0.5, "doubleWide": 2.0, "farWide": np.inf, "farVH": np.inf}.get(key, 1.0)
            choose = pool & (gap <= bound)
            calls = need.copy()
            if key == "wide":
                calls |= pool
            elif key.endswith("Wide"):
                calls |= choose
            use = low if key in ("VH", "wide") else mix
            if key in ("guardVH", "farVH"):
                use = np.where(choose[:, :, None, None], low, mix)
            out = np.where(calls[:, :, None, None], high, use) * alert[:, :, None, None]
            if key in ("mix", "VH", "wide"):
                checkkey = {"mix": "need.mix.early", "VH": "need.old.early", "wide": "wide.old.early"}[key]
                np.testing.assert_array_equal(out[:, :, :2, 2][:, tiny], ar[checkkey])
            for j, area in enumerate(AREAS):
                row = dict(
                    product=p, arm=key, area=area, k=calls[0].sum(), random14_calls=mass @ calls[1:].sum(1)
                )
                for t, metric in enumerate(METRICS):
                    obs = out[:, :, j, t]
                    change = obs - baseout[:, :, j, t]
                    normalizer = tiny.sum() if metric == "cover" else 1
                    row[metric] = obs[0].sum() / normalizer
                    row[metric + "_14"] = mass @ obs[1:].sum(1) / normalizer
                    if metric == "tiny":
                        row["m14_half"] = row[metric + "_14"] / tiny.sum()
                    row[metric + "_gain"] = (change[0] > 0).sum()
                    row[metric + "_loss"] = (change[0] < 0).sum()
                routes.append(row)
    if check:
        for key in KEYS[:5]:
            b = next(r for r in routes if r["area"] == 2048 and r["arm"] == key)
            for name in ("total", "tiny", "ends_both", "main_both", "ends_each", "main_each"):
                assert b[name] == check[p, key, name]
    ix = pool[0]
    pick = old["guard"][ix]
    highdiff = high[ix] - mix[ix]
    lowdiff = low[ix] - mix[ix]
    sep = old["gap"][ix]
    return (
        record,
        routes,
        (np.repeat(P.index(p), len(sep)), pick, x[ix] > np.median(x[ix]), highdiff, lowdiff),
    )


def main():
    plan, fair, base, score = parents()[:4]
    check = {}

    def items(key):
        return list(csv.DictReader(parent_file(score, key + ".csv").open()))

    full = items("full")
    rows = items("cases")
    for p in P:
        for arm in KEYS[:5]:
            q = [r for r in full if r["product"] == p and r["arm"] == arm and r["label"] == "True"]
            check[p, arm, "total"] = sum(int(r["half"]) for r in q)
            check[p, arm, "tiny"] = sum(int(r["half"]) for r in q if r["tiny"] == "True")
            for kind in ("main", "ends"):
                part = [r for r in rows if r["product"] == p and r["arm"] == arm and r["rule"] == kind]
                for metric in ("both", "each"):
                    check[p, arm, kind + "_" + metric] = sum(r[metric] == "True" for r in part)
    cuts = []
    by = []
    raw = []
    for p in P:
        c, a, b = product(p, plan, fair, base, check)
        cuts.append(c)
        by.extend(a)
        raw.append(b)
    table("constants.csv", cuts)
    table("by.csv", by)
    macro = []
    for key in KEYS:
        for area in AREAS:
            z = [r for r in by if r["area"] == area and r["arm"] == key]
            row = dict(arm=key, area=area)
            for k in z[0]:
                if k in ("product", "arm", "area"):
                    continue
                v = np.array([t[k] for t in z])
                row[k] = v.mean() if k in ("m14_half", "cover", "cover_14") else v.sum()
            macro.append(row)
    table("macro.csv", macro)
    p, pick, high, delta, old = [np.concatenate(v) for v in zip(*raw)]
    assert len(p) == 53 and pick.sum() == 22
    results = []
    for j, area in enumerate(AREAS):
        for arm, z in [("guardWide", delta), ("guardVH", old)]:
            for k, metric in enumerate(METRICS):
                if metric in ("cover", "ends_min"):
                    continue
                val = z[:, j, k]
                row = dict(
                    area=area,
                    arm=arm,
                    metric=metric,
                    pool=len(p),
                    k=pick.sum(),
                    gain=np.sum(val[pick] > 0),
                    loss=np.sum(val[pick] < 0),
                    net=val[pick].sum(),
                    available_gain=(val > 0).sum(),
                    available_loss=(val < 0).sum(),
                )
                for cond, labels in [("product", p), ("score", p * 2 + high)]:
                    ev, t = quota(val, pick, labels)
                    row[cond + "_expected"] = ev
                    row[cond + "_tail"] = t
                results.append(row)
    table("quota.csv", results)
    save(
        "summary.json",
        dict(
            plan=plan,
            fair=fair,
            score=score,
            base=base,
            verified=True,
            method="Recompute alarm and early status at every threshold. m14_half equal weight products. Other counts sum across products.",
        ),
    )


if __name__ == "__main__":
    main()
