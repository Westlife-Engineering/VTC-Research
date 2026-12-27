"""DINO39a. Costs are not inferred here. Each alternative changes location only."""
import numpy as np
from common import OUT, expired, save, parent_file
from contrast.score import P
from depthbudget.design import data, shapes
from dose.prefix import single, merge, tangent, BUDGET
from evidence.verify import groups, mask_pixels
from mapfusion.pair import source
from scorecard import table, read, parents
from smalltower.pairs import gate

FIRST = "280.g2.12"
LAST = "784.far32.12"
PRIOR = "784.far32.11"
VIEWS = ("280b12.mix", "280b12.old", "shape50.old", LAST, PRIOR)
PATHS = {
    "cache": (LAST, PRIOR),
    "high11": (VIEWS[0], PRIOR),
    "high12": (VIEWS[0], LAST),
    "fused": (VIEWS[0], VIEWS[2]),
    "vh11": (VIEWS[1], PRIOR),
    "vh12": (VIEWS[1], LAST),
    "vhfuse": (VIEWS[1], VIEWS[2]),
}


def distance(pair, n):
    y, x = np.divmod(np.array(pair, dtype=float), n)
    return np.hypot(y[:, 0] - y[:, 1], x[:, 0] - x[:, 1]) * 1024 / n


def measure(pair, n, mask):
    d = tangent(pair, n)
    q = {}
    for rule, angle in [("circle", None), ("geometry", d if shapes(pair, n) == "axis" else None)]:
        if rule == "geometry" and angle is None:
            q[rule] = q["circle"]
            continue
        ids = merge(*[single(j, n, angle) for j in pair])[0]
        q[rule] = np.isin(ids, mask, assume_unique=True).cumsum()[np.array(BUDGET) - 1] / len(mask)
    return np.array([q["circle"], q["geometry"]])


def observe(p, u, raw, sites, curve, refs, ids):
    side, mode, _ = u.split(".")
    n = int(side) // 14
    z, first, where = source(curve, p, int(side), ids, refs, mode)
    s = raw[u]
    ix = sites[u][16:]
    np.testing.assert_array_equal(where[:len(s)], sites[u])
    x = (s - s[:16].mean()) / s[:16].std()
    np.testing.assert_array_equal(first[:len(s)], x)
    z = z[16:len(s)].reshape(len(ix), -1)
    peaks = np.take_along_axis(z, ix, axis=1)
    np.testing.assert_allclose(x[16:], peaks.mean(1), rtol=0, atol=1e-10)
    return x, distance(ix, n), np.ptp(peaks, axis=1)


def product(p, job, plan, prior):
    cfg = read(plan)
    curve = read(read(read(job)["source"])["curve"])
    rows, h, _, refs = groups(p)
    ids, raw, sites, loc = data(p, job)
    assert ids == [r["id"] for r in rows]
    ids += [r["id"] for r in h]
    views = {k: observe(p, k, raw, sites, curve, refs, ids) for k in (FIRST, LAST)}
    dev = rows[16:]
    with np.load(parent_file(cfg["coords"], p + ".npz")) as f:
        assert f["ids"].tolist() == ids[16:len(rows)]
        loc.update({k: f[k] for k in VIEWS[:3]})
    with np.load(parent_file(cfg["fixed"], p + ".npz")) as f:
        s = f["mean.score"][:len(rows)]
    low, sep, gap = views[FIRST]
    hi = views[LAST][0]
    assert np.allclose(s, np.clip((low + hi) / 2, low - 1.5, low + 1.5), atol=1e-10, rtol=0)
    early = low[16:] - 1.5 > s[:16].max()
    with np.load(parent_file(plan, p + ".npz")) as f:
        np.testing.assert_array_equal(early, f["early"])
        np.testing.assert_array_equal(sep > 100, f["far"])
        np.testing.assert_allclose(gap, f["gap"], rtol=0, atol=1e-10)
    surfaces = {k: np.zeros((len(dev), 2, 3)) for k in VIEWS}
    drift = {}
    for k in VIEWS:
        n = 300 if k.startswith("280") else 840
        drift[k] = distance(loc[k], n)
    for i, r in enumerate(dev):
        if not r["label"]:
            continue
        expired()
        y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
        ids1 = y * 1024 + x
        for k in VIEWS:
            n = 300 if k.startswith("280") else 840
            surfaces[k][i] = measure(loc[k][i], n, ids1)
    pos = np.array([bool(r["label"]) for r in dev])
    tiny = np.array([bool(r["label"] and r["tiny"]) for r in dev])
    with np.load(parent_file(prior, p + ".npz")) as f:
        np.testing.assert_array_equal(np.flatnonzero(tiny), f["tiny"])
        for k in (LAST, PRIOR):
            np.testing.assert_array_equal(surfaces[k][tiny, :, 1], f[k])
    result = []
    for mode, (left, right) in PATHS.items():
        fixed = mode == "cache"
        x, dist, gap = views[LAST if fixed else FIRST]
        score = x if fixed else s
        cut = score[:16].max()
        flag = score[16:] > cut
        want = flag if fixed else early
        assert np.all(~want | flag)
        mandatory = np.zeros_like(flag) if fixed else gate(x[16:], cut, "r15")
        def coverage(k):
            return np.where(want[:, None, None], surfaces[k], surfaces[VIEWS[2]]) * flag[:, None, None]
        current, target = map(coverage, (left, right))
        assert np.all(current[~want] == target[~want])
        for i, r in enumerate(dev):
            row = dict(product=p, id=r["id"], mode=mode, label=pos[i], tiny=tiny[i], alarm=flag[i],
                       mandatory=mandatory[i], eligible=want[i], x=x[16+i], t=cut, margin=x[16+i]-cut,
                       gap=gap[i], sep=dist[i], distance=drift[left][i])
            for name, z in (("before", current), ("after", target)):
                for j, style in enumerate(("circle", "geometry")):
                    for b, area in enumerate(BUDGET):
                        row[f"{name}_{style}_{area}"] = z[i, j, b]
            result.append(row)
    np.savez_compressed(OUT / (p + ".npz"), **surfaces, low=low, hi=hi, final=s, ids=ids[16:len(rows)])
    return result


def main():
    job, plan, prior, swap = parents()[:4]
    assert read(prior)["source"] == job and read(swap)["source"] == prior
    data = []
    for p in P:
        data.extend(product(p, job, plan, prior))
        print(p, len(data), flush=True)
    for mode, count, base, target in [("cache", 213, 111, 119), ("high11", 168, 117, None)]:
        v = [r for r in data if r["mode"] == mode]
        assert sum(x["eligible"] for x in v) == count
        assert sum(x["before_geometry_2048"] >= .5 and x["tiny"] for x in v) == base
        if target:
            assert sum(x["after_geometry_2048"] >= .5 and x["tiny"] for x in v) == target
    table("events.csv", data)
    save("summary.json", dict(inputs=parents(), modes=PATHS, cases=len(data), checked=506))


if __name__ == "__main__":
    main()
