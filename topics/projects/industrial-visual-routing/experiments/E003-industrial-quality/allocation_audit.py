"""Rebuild regional choices from stored scores without a model or the release allocator.

Coverage diagnostics use linearity of expectation, never new model responses.
Each row decomposes realized native support into (i) area-uniform expectation,
(ii) quota, (iii) recursive-cell geometry, and (iv) representative residual.
"""

from __future__ import annotations
from analysis_core import *
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from collections import defaultdict
import sys, math, gzip, hashlib, os

COMPONENTS = ("uniform", "quota", "tiling", "representative", "actual")
QUOTA = ("B", "C", "L", "G", "H", "R42", "R43", "R44", "C128", "B128", "L128", "C64")
PAIRS = (
    ("C", "B"),
    ("C", "L"),
    ("G", "C"),
    ("H", "C"),
    ("C", "random_mean"),
    ("C128", "B128"),
    ("C128", "L128"),
)


def seed(key, random=42):
    return int(hashlib.sha256(f"{random}|{key}".encode()).hexdigest()[:16], 16)


def members(box):
    y, x, h, w = box
    return tuple(t * 24 + s for t in range(y, y + h) for s in range(x, x + w))


@lru_cache(None)
def grid(g):
    edges = [round(j * 24 / g) for j in range(g + 1)]
    return tuple(
        (a, c, b - a, d - c) for a, b in zip(edges, edges[1:]) for c, d in zip(edges, edges[1:])
    )


@lru_cache(None)
def partition(box, n):
    stack = [box]
    while len(stack) < n:
        j = max(range(len(stack)), key=lambda t: stack[t][2] * stack[t][3])
        y, x, h, w = stack.pop(j)
        assert h * w >= 2
        if h >= w:
            split = h // 2
            nexts = [(y, x, split, w), (y + split, x, h - split, w)]
        else:
            split = w // 2
            nexts = [(y, x, h, split), (y, x + split, h, w - split)]
        stack[j:j] = nexts
    return tuple(members(b) for b in stack)


@lru_cache(None)
def geometry(g):
    boxes = grid(g)
    lookup = np.full(576, -1)
    areas = []
    for j, box in enumerate(boxes):
        positions = members(box)
        lookup[list(positions)] = j
        areas.append(len(positions))
    assert np.all(lookup >= 0) and sum(areas) == 576
    return lookup, np.array(areas)


def apportioned(scores, caps, k):
    x = np.array(scores, dtype=np.float32)
    x = ((x - x.min()) / max(float(np.ptp(x)), np.finfo(np.float32).eps)).astype(float)
    free = k - len(scores)
    out = np.ones(len(scores), dtype=int)
    while free:
        index = np.flatnonzero(caps > out)
        a = x[index]
        if a.sum() <= np.finfo(float).eps:
            a = np.ones_like(a)
        weights = a / a.sum() * free
        out[index] += np.minimum(weights.astype(int), caps[index] - out[index])
        free = k - sum(out)
        active = [
            (z - math.floor(z), x[i], -int(i))
            for z, i in zip(weights, index, strict=True)
            if out[i] < caps[i]
        ]
        for fraction, signal, neg_i in sorted(active, reverse=True)[:free]:
            out[-neg_i] += 1
            free -= 1
    return out.tolist()


def replay(r):
    l = r["arm"]
    key = r["id"]
    g = r["grid"]
    k = r["k"]
    erc = r["erc"]
    region, areas = geometry(g)
    if l.startswith("B"):
        base, remainder = divmod(k, g * g)
        bonus = set(sorted(range(g * g), key=lambda i: seed(f"{key}|{i}"))[:remainder])
        quotas = [base + int(i in bonus) for i in range(g * g)]
    else:
        quotas = apportioned(r["raw_complexity"], areas, k)
    assert quotas == r["region_budgets"] and sum(quotas) == k, (key, l)
    uniform = np.full(576, k / 576)
    q = np.array(quotas)[region] / areas[region]
    chosen = []
    if l.startswith("L"):
        for area, b in zip(grid(g), quotas, strict=True):
            chosen.extend(sorted(members(area), key=lambda i: -erc[i])[:b])
        tiled = q
    else:
        all_cells = [cell for box, b in zip(grid(g), quotas, strict=True) for cell in partition(box, b)]
        assert len(all_cells) == k
        if l.startswith("R"):
            rng = np.random.default_rng(seed(key, int(l[1:])))
            chosen = [v[rng.integers(len(v))] for v in all_cells]
        else:
            chosen = [max(v, key=erc.__getitem__) for v in all_cells]
        tiled = np.zeros(576)
        flat = np.fromiter((x for v in all_cells for x in v), int, count=576)
        size = np.fromiter((len(v) for v in all_cells), int, count=k)
        tiled[flat] = np.repeat(1.0 / size, size)
    assert sorted(chosen) == r["selected"], (key, l)
    actual = np.zeros(576)
    actual[chosen] = 1
    assert np.array_equal(np.bincount(region, weights=actual, minlength=g * g), quotas)
    assert math.isclose(q.sum(), k) and math.isclose(tiled.sum(), k)
    return np.stack((uniform, q - uniform, tiled - q, actual - tiled, actual))


def vector(target):
    ids, area = target
    mass = np.zeros(576)
    mass[ids] = np.asarray(area)
    return mass / mass.sum()


def targets(s, arms):
    active = {}
    if "target" in s:
        active["target"] = vector(s["target"])
        if s["source"] == "TRODO":
            if s["point"]:
                active["point"] = vector(s["char_maps"][s["gold"].index(".")])
            if s["leading"]:
                active["initial_zero"] = vector(s["char_maps"][0])
        else:
            if s["micro"]:
                active["micro"] = active["target"]
            if s["contrast_bin"] == "low":
                active["low_contrast"] = active["target"]
    elif s["source"] in DEF:
        top = sorted(range(81), key=lambda i: -arms["C"]["raw_complexity"][i])[:9]
        regions, _ = geometry(9)
        hot = np.isin(regions, top).astype(float)
        active["hot_normal"] = hot / hot.sum()
        if s["texture"] == "high":
            active["hot_texture"] = active["hot_normal"]
        if s["bright"]:
            active["hot_highlight"] = active["hot_normal"]
    return active


def diagnostics(s, arms, components):
    rows = []
    metrics = []
    for objective, mass in targets(s, arms).items():
        base = dict(id=s["id"], category=s["category"], group_id=s["group_id"], target=objective)
        values = {}
        for l, weight in components.items():
            v = weight @ mass
            assert math.isclose(v[:4].sum(), v[-1], abs_tol=1e-9)
            values[l] = v
        if "R42" in values:
            values["random_mean"] = np.mean([values["R" + str(i)] for i in range(42, 45)], axis=0)
        for l, vec in values.items():
            rows.append(dict(**base, arm=l, **dict(zip(COMPONENTS, vec.tolist(), strict=True))))
        for a, b in PAIRS:
            if a in values and b in values:
                vec = values[a] - values[b]
                rows.append(
                    dict(**base, arm=a + "-" + b, **dict(zip(COMPONENTS, vec.tolist(), strict=True)))
                )
        # Q and N share a solver. Measure whether the question weight is larger
        # on target mass, and how much the selected set actually changed.
        for suffix in ("", "128"):
            a, b = "Q" + suffix, "N" + suffix
            if a not in arms or b not in arms:
                continue
            rel = np.asarray(arms[a]["relevance"])
            q = set(arms[a]["selected"])
            n = set(arms[b]["selected"])
            metrics.append(
                dict(
                    **base,
                    arm=a,
                    jaccard=len(q & n) / len(q | n),
                    changed=len(q - n),
                    rel_weighted=rel @ mass,
                    rel_grid=rel.mean(),
                    rel_excess=rel @ mass - rel.mean(),
                    new_mass=mass[list(q - n)].sum(),
                    lost_mass=mass[list(n - q)].sum(),
                    net_mass=mass[list(q)].sum() - mass[list(n)].sum(),
                )
            )
    return rows, metrics


def unit(params):
    run, d, dest, demo = params
    cfg = verify_config(run)
    scale = cfg["scale"]
    data = defaultdict(list)
    score = defaultdict(list)
    counts = Counter()
    path = dest / (d + ".geometry.jsonl.gz")
    with gzip.open(path, "wt", compresslevel=1) as fp:
        for s, arms in groups(run, d):
            components = {}
            for l in QUOTA:
                if l in arms:
                    counts[l] += 1
                    components[l] = replay(arms[l])
            for l in ("A", "A128"):
                if l in arms:
                    a = arms[l]
                    assert a["selected"] == sorted(
                        sorted(range(576), key=lambda i: -a["erc"][i])[: a["k"]]
                    )
                    counts[l] += 1
            if demo and d == "TRODO":
                s = reviewed_trodo([s])[0]
            rows, diag = diagnostics(s, arms, components)
            for r in rows:
                data[r["target"], r["arm"]].append(r)
            for r in diag:
                score[r["target"], r["arm"]].append(r)
            fp.write(
                json.dumps(
                    dict(id=s["id"], rows=rows, questions=diag), allow_nan=False, separators=(",", ":")
                )
                + "\n"
            )
    out = defaultdict(list)
    for table, name, metrics in [
        (data, "allocation", COMPONENTS),
        (
            score,
            "relevance",
            (
                "jaccard",
                "changed",
                "rel_weighted",
                "rel_grid",
                "rel_excess",
                "new_mass",
                "lost_mass",
                "net_mass",
            ),
        ),
    ]:
        grouped = defaultdict(dict)
        for (target, l), rows in table.items():
            grouped[target][l] = rows
        for target, arms in grouped.items():
            ref = sorted(next(iter(arms.values())), key=lambda x: x["id"])
            w = weights(ref)
            den = w.sum(axis=1)
            assert len({r["id"] for r in ref}) == len(ref)
            for l, rows in arms.items():
                rows = sorted(rows, key=lambda r: r["id"])
                assert [x["id"] for x in rows] == [x["id"] for x in ref]
                stat = dict(
                    scale=scale,
                    source=d,
                    arm=l,
                    target=target,
                    n=len(rows),
                    groups=len({x["group_id"] for x in ref}),
                )
                for key in metrics:
                    z = ci(ratio(w @ column(rows, key), den))
                    stat[key] = z["value"]
                    stat[key + "_low"] = z["low"]
                    stat[key + "_high"] = z["high"]
                    assert z["valid_reps"] == 2000
                out[name].append(stat)
    print(scale, d, sum(counts.values()), dict(counts), flush=True)
    return d, dict(counts), out


def main():
    dest = Path(sys.argv[1])
    run = parentruns()[0]
    cfg = verify_config(run)
    demo = cfg["kind"] == "dev"
    assert demo or cfg["kind"] == "test"
    result = defaultdict(list)
    counts = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for d, summary, tables in pool.map(unit, [(run, d, dest, demo) for d in IND]):
            counts[d] = summary
            for key, rows in tables.items():
                result[key].extend(rows)
    for k, v in result.items():
        write(dest / (k + ".csv"), v)
    atomic(
        dest / "summary.json",
        dict(
            rechecked=counts,
            checks=sum(sum(s.values()) for s in counts.values()),
            scale=cfg["scale"],
            dev=demo,
            groups=2000,
            seed=42,
        ),
    )


if __name__ == "__main__":
    main()
