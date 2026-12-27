"""M07b. Fixed-position allocations at matched per-cell reference counts."""

import csv
from collections import defaultdict
from functools import lru_cache
import numpy as np
from common import expired, parent_file, save, sha
from contrast.score import P
from evidence.verify import mask_cells, groups
from reach.budget import DEPTHS, SEEDS, supports as get_supports
from reach.grid import SIDES
from reach.attribute import peak_rows
from reach.score import sources
from scale.audit import macro, pooled, record, effect
from scorecard import read, parents, table

BASES = ("cell", "local", "global", "near5")
supports = lru_cache(maxsize=2)(get_supports)


def load(run, p, side):
    cfg = read(run, "design.json")
    size = cfg["model"]
    assert cfg["depths"] == list(DEPTHS[size]) and cfg["seeds"] == list(SEEDS) and not read(run)["pilot"]
    profile = cfg["profile"][str(side)]
    masks = supports(side)
    labels = list(masks)
    for r, label in zip(profile, labels, strict=True):
        assert r["arm"] == label and r["sha"] == sha(masks[label].tobytes())
    rows, h, g, refs = groups(p)
    logs = [
        r
        for r in csv.DictReader(parent_file(run, "checks.csv").open())
        if r["product"] == p and int(r["side"]) == side
    ]
    assert [r["id"] for r in logs] == [r["id"] for r in rows + h]
    x = np.load(parent_file(run, f"{p}.{side}.npy"), allow_pickle=False, mmap_mode="r")
    y = np.load(parent_file(run, f"{p}.{side}.nearest.npy"), allow_pickle=False, mmap_mode="r")
    assert x.shape == (len(logs), len(DEPTHS[size]), len(labels), (side // 28) ** 2) and x.dtype == np.float32
    assert y.shape == x.shape[:2] + x.shape[3:] + (4,) and y.dtype == np.int16
    assert np.isfinite(x).all() and (y >= 0).all() and (y < x.shape[-1]).all()
    for a, b, row in zip(x, y, logs, strict=True):
        assert sha(a.tobytes()) == row["hash"] and sha(b.tobytes()) == row["nearest"]
    return labels, x, y


def collect(parent, marker):
    q = read(parent)
    index = q["index"]
    profiles = {m: read(r, "design.json")["profile"] for m, r in marker.items()}
    studies = defaultdict(list)
    pairs = defaultdict(list)
    cases = []
    displacement = []
    check = {r["arm"]: r for r in csv.DictReader(parent_file(parent, "macro.csv").open())}
    for side in SIDES:
        for p in P:
            expired()
            rows, h, g, refs = groups(p)
            counts = mask_cells([rows[i] for i in g["pos"]], side // 28)
            tiny = g["pos"][g["tiny"][g["pos"]]]
            tmp = {}
            for model, k, base, _ in sources(index, q["dino"], p, side):
                if k not in DEPTHS[model]:
                    continue
                if model not in tmp:
                    tmp[model] = load(marker[model], p, side)
                labels, x, y = tmp[model]
                col = DEPTHS[model].index(k)
                assert np.array_equal(base.max(-1), x[:, col, :3])
                key = dict(side=side, model=model, depth=k)
                for r in peak_rows(
                    dict(**key, product=p),
                    base,
                    y[:, col],
                    tiny,
                    g["neg"],
                    counts[g["tiny"][g["pos"]]] > 0,
                    side,
                ):
                    displacement.append(r)
                observations = {}
                for j, label in enumerate(labels):
                    policy = label.split(".")[0]
                    arm = f"{side}.{model}.b{k}.{label}"
                    obs = record(
                        p,
                        side,
                        rows,
                        g,
                        counts,
                        x[:, col, j],
                        arm,
                        2,
                        policy=policy,
                        seed=0 if label == policy else int(label.split(".s")[1]),
                        mean_candidates=float(profiles[model][str(side)][j]["mean"]),
                        model=model,
                        depth=k,
                    )
                    cases.append(obs[0])
                    studies[arm].append(obs[0])
                    observations[label] = obs
                for label, item in observations.items():
                    ctrl = "local" if label in BASES or label.split(".")[0].endswith("3") else "near5"
                    if label == ctrl:
                        continue
                    info = {f: item[0][f] for f in FIELDS}
                    pairs[item[0]["arm"]].append(
                        dict(**info, source=ctrl, product=p, **effect(observations[ctrl], item))
                    )
    totals = []
    for arm, bag in studies.items():
        r = macro(bag, FIELDS)
        if r["policy"] in ("local", "global", "cell"):
            old = check[arm + ".cell2"]
            for key in ("m14", "m14_hit", "tiny_hit", "micro", "fp", "win", "tp"):
                assert float(old[key]) == r[key]
        totals.append(r)
    return cases, totals, [pooled(group, FIELDS + ["source"]) for group in pairs.values()], displacement


FIELDS = "arm side model depth policy seed mean_candidates".split()


def group_by(rows, fields):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in fields)].append(r)
    for keys, bag in g.items():
        yield dict(zip(fields, keys)), bag


def main():
    ref, *runs = parents()
    marker = {read(run)["model"]: run for run in runs[:3]}
    assert set(marker) == set(DEPTHS)
    cases, totals, pairs, disp = collect(ref, marker)
    aggregate = []
    for key, bag in group_by(totals, "side model depth policy mean_candidates".split()):
        assert {r["seed"] for r in bag} == ({0} if len(bag) == 1 else set(SEEDS))
        out = dict(**key, nseeds=len(bag))
        fields = "m14 m14_hit auc_all tiny_roc05 micro fp tp tiny_hit tiny_hit_alert win near_win".split()
        for metric in fields:
            values = [r[metric] for r in bag]
            out[metric] = np.mean(values)
            if metric in ("m14", "m14_hit"):
                out[metric + "_min"] = min(values)
                out[metric + "_max"] = max(values)
        aggregate.append(out)
    offsets = []
    for key, bag in group_by(disp, "side model depth region".split()):
        n = sum(r["count"] for r in bag)
        d = {name: sum(r[name] for r in bag) / n for name in ("gain", "displaced", "far4", "distance")}
        offsets.append(dict(**key, n=n, **d))
    for name, v in (
        ("product", cases),
        ("seeds", totals),
        ("effects", pairs),
        ("macro", aggregate),
        ("offset", offsets),
    ):
        table(name + ".csv", v)
    save(
        "summary.json",
        dict(
            index=marker,
            m07=ref,
            sides=SIDES,
            seeds=SEEDS,
            depths=DEPTHS,
            treatment="Four fixed spatial index tables averaged after scoring. All products and towers use identical locations per draw.",
            source="Local 3x3 except for the 5x5 budget, matched exactly at every query cell including borders.",
            unit="Reference position includes 4 patches from each of 8 images. Two strongest cells for every score.",
        ),
    )


if __name__ == "__main__":
    main()
