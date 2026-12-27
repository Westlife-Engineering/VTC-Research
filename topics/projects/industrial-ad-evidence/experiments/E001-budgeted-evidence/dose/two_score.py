"""Paired-edit mechanisms and fixed small-score-gap test. Coordinates frozen upstream."""

import csv
import numpy as np
from common import expired, parent_file, save
from scorecard import parents, read, table
from contrast.score import P
from mapfusion.area import pixel_set


def row(job):
    cfg = read(job)
    with np.load(parent_file(job, "heat.npz")) as f:
        fields = (f["fields"].astype(float) - cfg["mu"]) / cfg["sd"]
        pixels = f["pix"]
    obs = list(csv.DictReader(parent_file(job, "observed.csv").open()))
    configs = list(csv.DictReader(parent_file(job, "design.csv").open()))
    ix = lambda r: (int(r["base"]), int(r["shape"]), int(r["area"]), int(r["a"]), int(r["b"]))
    heat = {ix(r): field for r, field in zip(obs, fields, strict=True)}
    assert len(heat) == 704
    out = []
    for r in obs:
        i, k, area, a, b = ix(r)
        if a + b == 0:
            continue
        expired()
        loc = 2 * i + k
        assert configs[loc]["id"] == r["id"]
        use = np.array([a > 0, b > 0])
        pix = pixels[loc, :, :area][use]
        pos = np.array([int(r["first"]), int(r["second"])])
        ctr = (np.stack(np.divmod(pos, 20), 1) + 0.5) * 51.2
        pts = np.stack(np.divmod(pix, 1024), axis=2) + 0.5
        delta = np.abs(ctr[:, None, None] - pts[None])
        edge = np.linalg.norm(np.maximum(delta - 25.6, 0), axis=-1).min(2)
        contact = edge == 0
        direct = contact.any(1)
        pair = bool(
            len(pix) == 2 and ((contact[0, 0] and contact[1, 1]) or (contact[1, 0] and contact[0, 1]))
        )
        score = float(r["score"])
        gap = float(r["gap"])
        dist = float(r["distance"])
        raw = heat[ix(r)]
        np.testing.assert_allclose(raw[pos].mean(), score, rtol=0, atol=1.0e-12)
        np.testing.assert_allclose(np.ptp(raw[pos]), gap, rtol=0, atol=1.0e-12)
        kind = ("equal" if a == b else "unequal") if a * b else ("wide" if area == 640 else "single")
        u = dict(
            product=cfg["product"],
            id=r["id"],
            shape=k,
            kind=kind,
            a=a,
            b=b,
            strength=max(a, b),
            energy=int(r["energy"]),
            score=score,
            gap=gap,
            distance=dist,
            early=score > cfg["threshold"],
            far=dist > 100,
            small=gap <= 1,
            first=direct[0],
            second=direct[1],
            separate=pair,
            first_gap=edge[0].min(),
            second_gap=edge[1].min(),
            at_both=direct.all(),
            none=not direct.any(),
        )
        for tag, key in [("vh", "vh2"), ("ray", "ray")]:
            points = (int(r["vh1"]), int(r[key]))
            ids = pixel_set(points, 300, 2048)
            assert len(np.unique(ids)) == 2048
            hits = np.isin(pix, ids, assume_unique=True).sum(1)
            u[tag + "_cover"] = hits.sum() / pix.size
            u[tag + "_half"] = 2 * hits.sum() >= pix.size
            u[tag + "_hit"] = (hits > 0).all()
            u[tag + "_each"] = (2 * hits >= area).all()
        u["down"] = u["ray_cover"] < u["vh_cover"]
        for metric in ("half", "hit", "each"):
            u[metric + "_lost"] = u["vh_" + metric] and not u["ray_" + metric]
            u[metric + "_saved"] = u["ray_" + metric] and not u["vh_" + metric]
        if a * b:
            clean = heat[i, k, 320, 0, 0]
            left = heat[i, k, 320, a, 0]
            right = heat[i, k, 320, 0, b]
            res = raw - left - right + clean
            u.update(
                mean_abs=np.abs(res).mean(),
                interaction=res[pos].mean(),
                peak_abs=np.abs(res[pos]).mean(),
                minus_a=(raw - right)[pos].mean(),
                minus_b=(raw - left)[pos].mean(),
                dominant=np.maximum(raw - left, raw - right)[pos].mean(),
                weaker=np.minimum(raw - left, raw - right)[pos].mean(),
            )
        out.append(u)
    return out


def describe(t):
    keys = (
        "first",
        "second",
        "separate",
        "at_both",
        "none",
        "vh_half",
        "ray_half",
        "vh_hit",
        "ray_hit",
        "vh_each",
        "ray_each",
        "down",
        "half_lost",
        "half_saved",
        "hit_lost",
        "hit_saved",
        "each_lost",
        "each_saved",
    )
    avg = (
        "gap",
        "score",
        "distance",
        "first_gap",
        "second_gap",
        "vh_cover",
        "ray_cover",
        "mean_abs",
        "interaction",
        "peak_abs",
        "minus_a",
        "minus_b",
        "dominant",
        "weaker",
    )
    result = dict(n=len(t), workers=len(set(r["id"] for r in t)))
    for k in keys:
        result[k] = sum(int(r[k]) for r in t)
    for k in avg:
        if k in t[0]:
            result[k] = np.mean([r[k] for r in t])
    for k in ("half_lost", "hit_lost", "each_lost"):
        result[k + "_workers"] = len(set(r["id"] for r in t if r[k]))
    return result


def main():
    jobs = parents()[:6]
    assert set(read(j)["product"] for j in jobs) == set(P)
    details = [r for j in jobs for r in row(j)]
    assert len(details) == 4032
    table("observations.csv", details)
    summary = []
    for stage in ["all", "far", "early_far", "early"]:
        for kind in dict.fromkeys(r["kind"] for r in details):
            pool = [
                r
                for r in details
                if r["kind"] == kind
                and ("early" not in stage or r["early"])
                and ("far" not in stage or r["far"])
            ]
            for cat in ["all", "small", "large"]:
                a = [r for r in pool if cat == "all" or r["small"] == (cat == "small")]
                if not a:
                    continue
                for key, values in [
                    ("pool", ["all"]),
                    ("product", P),
                    ("strength", (24, 64, 112)),
                    ("shape", (0, 1)),
                ]:
                    for val in values:
                        t = [r for r in a if key == "pool" or r[key] == val]
                        if not t:
                            continue
                        summary.append(
                            dict(stage=stage, kind=kind, bin=cat, group=key, value=val, **describe(t))
                        )
    table("summary.csv", summary)
    save(
        "summary.json",
        dict(
            jobs=jobs,
            n=len(details),
            denominator=96,
            primary="early_far equal by small or large gap",
            gap="score distance <=1",
            unit="within-product normal trainfit score sd",
            per_site=320,
            paired=True,
        ),
    )


if __name__ == "__main__":
    main()
