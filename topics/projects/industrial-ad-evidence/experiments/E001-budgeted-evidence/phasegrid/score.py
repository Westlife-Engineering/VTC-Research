"""DINO7. Estimate a physical grid score plus its actual winning patch location."""

from collections import defaultdict
import csv
from itertools import product
import numpy as np
from common import expired, parent_file, save, sha
from contrast.score import P
from evidence.verify import groups, mask_cells
from phasegrid.grid import LEVEL, INPUTS
from scale.audit import record, macro, effect, pooled
from scorecard import read, parents, table, dump_metrics, metric
from smalltower.score import load as prior, TAPS
from vision.analyze import reduce

PHASES = ("00", "01", "10", "11", "all")
INFO = "arm low_side grid qimg rimg qphase rphase qcount rcount family".split()
MAIN = "m14 m14_hit auc_all tiny_roc05 tiny_pixel micro fp tp tiny_hit tiny_hit_alert patch_hit patch_alert win near_win".split()


def load(job, p):
    cfg = read(job, "design.json")
    side = cfg["side"]
    assert cfg["inputs"] == list(INPUTS) and cfg["depth"] == LEVEL and not read(job)["pilot"]
    rows, h, g, ref = groups(p)
    src = cfg["index"][p]
    assert src["ids"] == [r["id"] for r in rows + h] and src["refs"] == [r["id"] for r in ref]
    ctrl = {}
    for w in (side, 2 * side):
        prior_id = src["index"][str(w)]
        assert read(cfg["curve"])["index"][p][str(w)] == prior_id
        design = read(prior_id, "design.json")
        ctrl[w] = prior(prior_id, "half", w)[:, TAPS.index(LEVEL), design["support"].index("global")]
    high = np.load(parent_file(job, p + ".npy"), allow_pickle=False, mmap_mode="r")
    logs = [r for r in csv.DictReader(parent_file(job, "checks.csv").open()) if r["product"] == p]
    assert [r["id"] for r in logs] == src["ids"]
    assert high.shape == (len(logs), 2, 2, (side // 14) ** 2, 4, 4)
    assert high.dtype == np.float32 and np.isfinite(high).all()
    assert np.array_equal(high[:, 1, 1].min(-1), ctrl[2 * side])
    for r, l, h in zip(logs, ctrl[side], high, strict=True):
        assert sha(h.tobytes()) == r["sha"] and sha(l.tobytes()) == r["low"]
    return side, ctrl[side], high


def split(x, side):
    # Raster of 14px low patches = raster of 28px high cells.
    g = side // 28
    assert x.shape[1:] == (g * g, 4)
    return x.reshape(len(x), g, g, 2, 2).transpose(0, 1, 3, 2, 4).reshape(len(x), 4 * g * g)


def group4(x, side):
    g = side // 28
    return x.reshape(len(x), g, 2, g, 2).transpose(0, 1, 3, 2, 4).reshape(len(x), g * g, 4)


def queries(dist, qphase, rphase):
    vals = dist.min(-1) if rphase == "all" else dist[..., PHASES.index(rphase)]
    ix = vals.argmax(-1) if qphase == "all" else np.full(vals.shape[:-1], PHASES.index(qphase), np.int64)
    z = np.take_along_axis(vals, ix[..., None], -1)[..., 0]
    return z, ix


def region(z, xy, side, coarse):
    # xy maps each fine cell to the winning 14px patch in the unpooled encoder.
    if not coarse:
        return z, xy
    a = group4(z, side)
    b = group4(xy, side)
    pick = a.argmax(-1)
    return a.max(-1), np.take_along_axis(b, pick[..., None], -1)[..., 0]


def support_index(side):
    k = side // 14
    return split(np.arange(k * k * 4).reshape(1, k * k, 4), 2 * side).argsort(1).reshape(k * k, 4)


def emit(side, lo, high):
    z = split(lo, side)
    assert np.array_equal(lo, group4(z, side))
    xy = np.broadcast_to(np.arange(z.shape[1]), z.shape)
    # Exact zero-new-information control: replicate all query and reference positions.
    repeat = np.broadcast_to(z[:, :, None, None], z.shape + (4, 4))
    for a, b in product(PHASES, repeat=2):
        assert np.array_equal(queries(repeat, a, b)[0], z)
    yield "low", "low", "low", "low", z, xy
    ids = support_index(side)
    for i, j in product(range(2), repeat=2):
        for a, b in product(PHASES, repeat=2):
            v, ix = queries(high[:, i, j], a, b)
            xy = ids[np.arange(len(ids))[None], ix]
            yield INPUTS[i], INPUTS[j], a, b, v, xy


def count(phase):
    return 4 if phase == "all" else 1


def family(a, b):
    if a == "low":
        return "low"
    return "q" + str(count(a)) + "r" + str(count(b))


def tag(side, grid, i, j, a, b):
    return f"{side}.{grid}.{i}.{j}.{a}.{b}"


def main():
    job = parents()[0]
    cfg = read(job, "design.json")
    side = cfg["side"]
    index = defaultdict(list)
    changes = defaultdict(list)
    curves = cfg["curve"]
    for p in P:
        expired()
        rows, h, g, refs = groups(p)
        width, lo, hi = load(job, p)
        assert width == side
        prev = read(curves, p + ".json")
        assert prev["ids"] == [r["id"] for r in rows + h]
        old = {w: prev["scores"][f"{w}.half.b{LEVEL}.global.cell2"] for w in (side, 2 * side)}
        pos = g["pos"]
        tiny = g["tiny"][pos]
        masks = {n: mask_cells([rows[i] for i in pos], n) for n in (side // 28, side // 14, side // 7)}
        for n in (side // 28, side // 14):
            assert np.array_equal(masks[n], group4(masks[2 * n], n * 28).sum(-1))
        data, items = {}, {}
        for i, j, a, b, z, xy in emit(side, lo, hi):
            patch_map = masks[side // 14 if a == "low" else side // 7]
            for grid in ("coarse", "fine"):
                coarse = grid == "coarse"
                gside = side // 28 if coarse else side // 14
                mat, coord = region(z, xy, side, coarse)
                key = tag(side, grid, i, j, a, b)
                d, v = record(
                    p,
                    gside * 28,
                    rows,
                    g,
                    masks[gside],
                    mat,
                    key,
                    2,
                    low_side=side,
                    grid=grid,
                    qimg=i,
                    rimg=j,
                    qphase=a,
                    rphase=b,
                    qcount=count(a) * z.shape[1],
                    rcount=8 * count(b) * z.shape[1],
                    family=family(a, b),
                )
                pick = np.argsort(-mat[pos], kind="stable", axis=1)[:, :2]
                xy_top = np.take_along_axis(coord[pos], pick, 1)
                hit = (np.take_along_axis(patch_map, xy_top, 1) > 0).any(1)[tiny]
                assert np.all(hit <= v["hit"])
                d["patch_hit"] = int(hit.sum())
                d["patch_alert"] = int((hit & v["micro"]).sum())
                index[key].append(d)
                items[grid, i, j, a, b] = d, v
                y = reduce(mat, 2)
                data[key] = y.tolist()
                if coarse and a == "low":
                    assert data[key] == old[side]
                if not coarse and (i, j, a, b) == ("native", "native", "all", "all"):
                    assert data[key] == old[2 * side]
        save(p + ".json", dict(ids=prev["ids"], scores=data))
        for (grid, i, j, a, b), item in items.items():

            def add(kind, ctrl):
                fields = {k: item[0][k] for k in INFO}
                result = dict(**fields, product=p, source=ctrl[0]["arm"], contrast=kind, **effect(ctrl, item))
                changes[fields["arm"], kind].append(result)

            if grid == "fine":
                add("grid", items["coarse", i, j, a, b])
            if a == "low":
                continue
            add("vs_low", items[grid, "low", "low", "low", "low"])
            if (i, j) == ("native", "native"):
                add("vs_up", items[grid, "up", "up", a, b])
            if a != "all":
                add("q_thin", items[grid, i, j, "all", b])
            if b != "all":
                add("r_thin", items[grid, i, j, a, "all"])
    whole = []
    metrics = []
    for key, rows in index.items():
        d = macro(rows, INFO + ["k", "area"])
        for col in ("patch_hit", "patch_alert"):
            d[col] = sum(r[col] for r in rows)
        whole.append(d)
        metrics.append(metric("DINO7", "six-dev", key, "m14", d["m14"], "fraction", "macro.csv"))
    contrasts = [pooled(rows, INFO + ["source", "contrast"]) for rows in changes.values()]
    for label, d in (
        ("macro", whole),
        ("products", sum(index.values(), [])),
        ("effects", contrasts),
        ("paired", sum(changes.values(), [])),
    ):
        table(label + ".csv", d)
    dump_metrics(metrics)
    save(
        "summary.json",
        dict(
            job=job,
            curve=curves,
            side=side,
            products=P,
            n=506,
            phase=PHASES,
            arms=len(whole),
            reference="Eight fixed normal workpieces. 16 independent trainfit per product.",
            query="Dense vision tower, then fixed phase or all four, per high 28-pixel cell.",
            localization="Grid hit and true winning 14px-phase patch hit. High query summarized at native or shared low grid.",
            equality="Exact DINO3a native low and high image scores. Exact duplicated low scores for each of 25 phase selections.",
        ),
    )


if __name__ == "__main__":
    main()
