"""DOSE3. Compare support, orientation and geometry separately from fitted normal cutoffs."""

from itertools import product
import numpy as np
from common import OUT, expired, save, read_jsonl, parent_file
from dose.geometry import DOSES, REGIONS, PATHS, SIDES, edits
from dose.score import state
from peakspace.peaks import select
from phasegrid.score import split
from roles.data import load_rgb
from scorecard import parents, read, table
from susceptibility.design import population

SPLITS = dict(all=slice(None), pilot=slice(8), repeat=slice(8, None))
SITES = dict(old=slice(2), new=slice(2, None))
FAMILIES = ("local", "fixed", "upper", "pool95")


def shift(name, side):
    v = PATHS[name][SIDES.index(side)]
    return (v, 0) if name.startswith("pre") else (0, v)


def physical(name, side):
    a, b = shift(name, side)
    return a + b * 1024.0 / side


def point_at(first, side, name):
    n = side // 14
    pre, post = shift(name, side)
    y = ((first // n) * 14 + 7 + post) * 1024 // side + pre
    x = ((first % n) * 14 + 7 - post) * 1024 // side - pre
    return np.stack((y, x), axis=-1)


def box_hit(first, side, name, coords):
    center = point_at(first, side, name)
    corner = (center - 32).clip(0, 960)[..., None, :]
    return ((coords >= corner) & (coords < corner + 64)).all(-1).any(-1)


def metadata(jobs):
    refs, stats, bases = population("bottle_cap")
    gen = [rec for i, r in enumerate(bases) for rec, _ in edits(load_rgb(r), i)]
    assert len(gen) == 16 * 4 * 6
    for name, job in jobs.items():
        cfg = read(job)
        assert cfg["name"] == name and tuple(cfg["steps"]) == PATHS[name]
        assert cfg["sides"] == list(SIDES) and cfg["kind"] == "3B"
        assert cfg["checked_prior"] == (name in ("raw", "preP"))
        for rows, key in [(refs, "refs"), (stats, "stats"), (bases, "base")]:
            assert cfg[key] == [r["id"] for r in rows]
        assert gen == read_jsonl(parent_file(job, "edits.jsonl"))
    rows = []
    for x in gen:
        rows.append({k: v for k, v in x.items() if k not in ("coords", "hashes", "base")})
    table("actual.csv", rows)
    coords = np.array([x["coords"][1] for x in gen]).reshape(16, 4, 6, -1, 2)
    for i in range(2):
        np.testing.assert_array_equal(
            coords[:, i + 2] - coords[:, i], np.tile([0, 192 * (-1) ** i], coords[:, i].shape[:-1] + (1,))
        )
    assert all(g["delta"] == gen[i + 12]["delta"] for i, g in enumerate(gen) if g["site"] < 2)
    return coords


def load(job, side):
    get = lambda key: np.load(parent_file(job, f"{key}.{side}.npy"))
    fit = get("fit")
    maps = get("maps")
    assert fit.shape == (16, (side // 28) ** 2, 4)
    assert maps.shape == (16, 49, (side // 28) ** 2, 4)
    return split(np.concatenate([fit, maps.reshape(-1, *fit.shape[1:])]), side)


def observe(x, side, name, coords):
    v = select(x, side // 14, "g2")
    scores = v.score[16:].reshape(16, 49)
    base = scores[:, 0]
    y, c = scores[:, 1:].reshape(16, 4, 6, 2).transpose(3, 0, 1, 2)
    first = v.positions[16:, 0].reshape(16, 49)[:, 1:].reshape(16, 4, 6, 2)[..., 0]
    point = box_hit(first, side, name, coords)
    return dict(fit=v.score[:16], base=base, y=y, c=c, first=first, point=point)


def validation(obs, prior):
    for j, run in enumerate(prior):
        with np.load(parent_file(run, "3B.npz")) as prior:
            for side in SIDES:
                for a, name in enumerate(("raw", "preP")):
                    z = obs[name, side]
                    before = {k: prior[f"{side}.{a}.{k}"] for k in ("base", "fit", "score", "hit", "loc")}
                    for key, expect in (
                        ("base", before["base"]),
                        ("y", before["score"][..., 1]),
                        ("c", before["score"][..., 2]),
                        ("point", before["hit"][..., 1]),
                        ("first", before["loc"][..., 1]),
                    ):
                        np.testing.assert_array_equal(
                            (
                                z[key][8 * j : 8 * j + 8, ...][:, :2]
                                if key != "base"
                                else z[key][8 * j : 8 * j + 8]
                            ),
                            expect,
                        )
                    np.testing.assert_array_equal(z["fit"], before["fit"])


def thresholds(obs):
    result = {}
    for side in SIDES:
        fit = np.stack([obs[name, side]["fit"] for name in PATHS])
        assert fit.shape == (11, 16)
        pooled = np.sort(fit.ravel())[int(np.ceil(0.95 * fit.size)) - 1]
        for i, name in enumerate(PATHS):
            result[name, side] = dict(local=fit[i].max(), fixed=fit[0].max(), upper=fit.max(), pool95=pooled)
    return result


def flags(z, t, ids, sites):
    y = z["y"][ids, sites]
    c = z["c"][ids, sites]
    b = z["base"][ids, None, None]
    p = z["point"][ids, sites]
    q = (b <= t) & (y > t)
    h = q & p & (c <= t)
    ordered = (y > np.maximum(c, b)) & p
    assert (h <= ordered).all()
    st = state(h)
    record = dict(
        n=len(b),
        trials=y.size,
        clean_fp=(b > t).sum(),
        ctrl_fp=(c > t).sum(),
        alarm=q.sum(),
        point=p.sum(),
        localized=(q & p).sum(),
        order_hit=ordered.sum(),
        strict=h.sum(),
        tail=st["streak"].sum(),
        persistent=st["persistent"].sum(),
        nonmono=st["nonmono"].sum(),
        censored=st["censored"].sum(),
        arc_mean=y.mean(),
        margin_mean=(y - np.maximum(b, c)).mean(),
    )
    return h, record


def boot(a, b, seed=3612):
    n = len(a)
    diff = (b.astype(int) - a).reshape(n, -1).sum(-1)
    pairs = np.random.default_rng(seed).integers(0, n, size=(8192, n))
    lo, hi = np.quantile(diff[pairs].sum(1), [0.025, 0.975])
    return dict(
        low=a.sum(),
        high=b.sum(),
        diff=diff.sum(),
        add=(~a & b).sum(),
        lost=(a & ~b).sum(),
        up=(diff > 0).sum(),
        down=(diff < 0).sum(),
        lo=lo,
        hi=hi,
    )


def main():
    jobs = {read(j)["name"]: j for j in parents()[:-2]}
    assert set(jobs) == set(PATHS)
    coords = metadata(jobs)
    obs = {}
    for name, side in product(PATHS, SIDES):
        expired()
        obs[name, side] = observe(load(jobs[name], side), side, name, coords)
    validation(obs, parents()[-2:])
    cuts = thresholds(obs)
    rows = []
    pair = []
    displacement = []
    fits = []
    dump = {}
    for (name, side), z in obs.items():
        for k, v in z.items():
            dump[f"{name}.{side}.{k}"] = v
        for i, x in enumerate(z["fit"]):
            fits.append(dict(path=name, side=side, normal=i, score=x, **cuts[name, side]))
    np.savez_compressed(OUT / "responses.npz", **dump, coords=coords)
    for name, grp, series, family in product(PATHS, SITES, SPLITS, FAMILIES):
        meta = dict(path=name, group=grp, series=series, cut=family)
        pts = []
        stats = []
        for side in SIDES:
            z = obs[name, side]
            t = cuts[name, side][family]
            h, record = flags(z, t, SPLITS[series], SITES[grp])
            pts.append(h)
            stats.append(record)
            rows.append(
                dict(
                    **meta,
                    side=side,
                    dx=physical(name, side),
                    threshold=t,
                    normal_fp=(z["fit"] > t).sum(),
                    **record,
                )
            )
            if series == "all" and name != "raw":
                v, prev = flags(obs["raw", side], cuts["raw", side][family], SPLITS[series], SITES[grp])
                p = z["point"][:, SITES[grp]]
                raw = obs["raw", side]["point"][:, SITES[grp]]
                displacement.append(
                    dict(
                        **meta,
                        side=side,
                        dx=physical(name, side),
                        **boot(v, h),
                        gain_point=(~raw & p).sum(),
                        lose_point=(raw & ~p).sum(),
                        gain_order=record["order_hit"] - prev["order_hit"],
                    )
                )
        diff = {
            k: stats[1][k] - stats[0][k]
            for k in ("alarm", "point", "localized", "order_hit", "tail", "persistent", "margin_mean")
        }
        comparable = abs(physical(name, 392) - physical(name, 672)) < 1.0e-8
        pair.append(dict(**meta, equal_move=int(comparable), **boot(*pts), **diff))
    table("parts.csv", rows)
    table("compare.csv", pair)
    table("movement.csv", displacement)
    table("normals.csv", fits)
    save(
        "summary.json",
        dict(
            jobs=jobs, prior=parents()[-2:], verified=True, cutoffs=FAMILIES, coordinates=list(coords.shape)
        ),
    )


if __name__ == "__main__":
    main()
