"""Score immutable routes. Exact stratified finite-population reassignment."""

import numpy as np
from math import comb
from common import OUT, parent_file, read_jsonl, save
from scorecard import read, parents, table
from contrast.score import P
from evidence.verify import groups, mask_pixels
from semanticpair.review_mix import center, order, d2, combine
from dose.rise import geometry
from dose.rise_plan import agreement, corr


def quota(values, selected, strata):
    # Each observation adds -1, 0, or 1. Condition only on stratum counts.
    law = {0: 1.0}
    for label in np.unique(strata):
        sub = strata == label
        k = int(selected[sub].sum())
        y = values[sub]
        a, b, c = (int(np.sum(y == q)) for q in (1, -1, 0))
        assert a + b + c == len(y)
        mass = {}
        for i in range(min(k, a) + 1):
            for j in range(min(k - i, b) + 1):
                if k - i - j > c:
                    continue
                w = comb(a, i) * comb(b, j) * comb(c, k - i - j) / comb(len(y), k)
                mass[i - j] = mass.get(i - j, 0) + w
        nxt = {}
        for i, a in mass.items():
            for j, b in law.items():
                nxt[i + j] = nxt.get(i + j, 0) + a * b
        law = nxt
    assert abs(sum(law.values()) - 1) < 1.0e-10
    score = values[selected].sum()
    return sum(i * p for i, p in law.items()), sum(p for i, p in law.items() if i >= score)


def attribution(f, d, records):
    rows = {r["id"]: r for p in P for r in groups(p)[0][16:]}
    result = []
    for id in f["ids"][f["early"]]:
        i = list(d["ids"]).index(id)
        r = rows[id]
        y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
        mask = y * 1024 + x
        c = records[id]["output"]["280b12"]["centers"]["VH"]
        a, b = [(center(j, 300), order(j, 300)) for j in c]
        chosen = combine(a, b)[0]["nearest"]
        first = d2(chosen, a[0]) <= d2(chosen, b[0])
        hit = np.isin(chosen, mask)
        occupied = np.array([hit[first].sum(), hit[~first].sum()])
        size = np.array([first.sum(), (~first).sum()])
        common = np.intersect1d(a[1][:1024], b[1][:1024])
        assert np.isclose(occupied.sum() / len(y), f["base"][list(f["ids"]).index(id), 0])
        dist, gap, frac = geometry(d["pos"][i], mask)
        for j in range(2):
            result.append(
                dict(
                    id=id,
                    product=r["product"],
                    far=d["far"][i],
                    rank=j + 1,
                    pixels=len(mask),
                    matched=occupied[j],
                    area=size[j],
                    overlap=len(common),
                    joint_overlap=np.isin(common, mask).sum(),
                    distance=dist[j],
                    edge=gap[j],
                    fraction=frac[j],
                    rise=d["full.rise"][i, j],
                    raw=d["raw"][i, j],
                )
            )
    return result


def main():
    job, prior = parents()[:2]
    meta = read(job)
    records = {v["id"]: v for v in read_jsonl(parent_file(meta["freeze"], "predictions.jsonl"))}
    with np.load(parent_file(job, "plans.npz")) as f:
        d = {k: f[k] for k in f}
    with np.load(parent_file(prior, "local.npz")) as f:
        ix = np.array([list(d["ids"]).index(v) for v in f["ids"]])
        assert len(ix) == 160
        for k in ("early", "far"):
            np.testing.assert_array_equal(f[k], d[k][ix])
        base = np.zeros((506, 4))
        base[ix] = f["base"]
        high = np.zeros_like(base)
        high[ix] = f["high"]
        ray = base.copy()
        ray[ix[f["far"]]] = f["stats"][f["far"][f["early"]], list(f["arms"]).index("ray.vh"), 0]
        assert base[:, 1].sum() == 98 and ray[:, 1].sum() == 108
        pixels = attribution(f, d, records)
    table("ownership.csv", pixels)
    assert len(pixels) == 216
    lookup = {v: i for i, v in enumerate(d["ids"])}
    at = np.array([lookup[v["id"]] for v in pixels[::2]])
    paired = []
    summary = []
    for far in (True, False):
        test = d["far"][at] == far
        i = at[test]

        def field(k):
            return np.array([v[k] for v in pixels]).reshape(-1, 2)[test]

        hit = field("matched")
        direct = field("fraction")
        for rank in (0, 1):
            sub = hit[:, rank]
            edge = field("edge")[:, rank]
            summary.append(
                dict(
                    far=far,
                    rank=rank + 1,
                    n=len(sub),
                    nonempty=(sub > 0).sum(),
                    only=((sub > 0) & (hit[:, 1 - rank] == 0)).sum(),
                    assigned=field("area")[:, rank].sum(),
                    empty_area=field("area")[sub == 0, rank].sum(),
                    covered=sub.sum(),
                    direct=(direct[:, rank] > 0).sum(),
                    outside_near=((edge > 0) & (edge <= 51.2)).sum(),
                    beyond=(edge > 51.2).sum(),
                    beyond100=(edge > 100).sum(),
                    median_distance=np.median(field("distance")[:, rank]),
                    median_edge=np.median(edge),
                )
            )
        for key in meta["methods"]:
            pred = d[key][i]
            r = dict(far=far, method=key, n=len(i), correlation=corr(pred, hit / field("pixels")))
            for k, v in [
                ("occupied", hit),
                ("intersect", direct),
                ("contact", direct > 0),
                ("distance", -field("distance")),
            ]:
                r[k + "_acc"], r[k + "_n"] = agreement(v.astype(float), pred)
            paired.append(r)
    table("regions.csv", summary)
    table("paired.csv", paired)
    by = []
    stats = []
    for (part, rule), pick in zip(meta["routes"], d["actions"], strict=True):
        far = part == "far"
        sel = d["early"] & (d["far"] == far)
        assert (sel | ~pick).all()
        for style, low in [("VH", base), ("ray", ray)]:
            diff = (high[:, 1] - low[:, 1]).astype(int)
            value = np.where(pick[:, None], high, low)
            ix = np.flatnonzero(sel)
            prod = d["product"][ix]
            strata = [int(np.flatnonzero(np.array(P) == p)[0]) for p in prod]
            strata = np.array(strata)
            z = d["raw"][ix].mean(1)
            near = d["sep"][ix]
            a = (z > np.array([np.median(z[prod == p]) for p in prod])).astype(int)
            b = (near > np.array([np.median(near[prod == p]) for p in prod])).astype(int)
            cond = dict(
                product=strata, score=2 * strata + a, distance=2 * strata + b, both=4 * strata + 2 * a + b
            )
            outcome = dict(where=part, rule=rule, style=style)
            gain = np.sum((diff > 0) & pick)
            loss = np.sum((diff < 0) & pick)
            net = (diff * pick).sum()
            outcome.update(
                k=pick.sum(),
                micro=pick[at].sum(),
                half=value[:, 1].sum(),
                strict=value[:, 3].sum(),
                hit=value[:, 2].sum(),
                cover=value[:, 0].sum() / 213,
                gain=gain,
                loss=loss,
                net=net,
            )
            for k, s in cond.items():
                ev, tail = quota(diff[ix], pick[ix], s)
                outcome[k + "_expected"] = ev
                outcome[k + "_tail"] = tail
                outcome[k + "_excess"] = net - ev
            stats.append(outcome)
            for p in P:
                take = d["product"] == p
                by.append(
                    dict(
                        where=part,
                        rule=rule,
                        style=style,
                        product=p,
                        n=(sel & take).sum(),
                        k=(pick & take).sum(),
                        half=value[take, 1].sum(),
                        gain=((diff > 0) & pick & take).sum(),
                        loss=((diff < 0) & pick & take).sum(),
                        pool_gain=((diff > 0) & sel & take).sum(),
                        pool_loss=((diff < 0) & sel & take).sum(),
                    )
                )
    table("routes.csv", stats)
    table("by.csv", by)
    save(
        "summary.json",
        dict(
            plan=job,
            prior=prior,
            primary=meta["primary"],
            verified=True,
            area=2048,
            denominator="213 small positives, 160 flagged, 108 early including 29 far. 168 early choices overall.",
        ),
    )


if __name__ == "__main__":
    main()
