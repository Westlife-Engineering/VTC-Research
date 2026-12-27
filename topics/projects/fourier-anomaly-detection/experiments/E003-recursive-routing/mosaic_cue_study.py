"""Registered D97 evidence. No prompt, prediction, calibration, support or B inputs."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
from PIL import Image, __version__ as pillow

from mosaic_cues import METHODS, BUDGETS, views, cues, choose, ranking

DRAWS = 8192
SIZES = ("normal", "tiny", "other", "anomaly")
TABLES = ("coverage", "pairs", "random", "leave_product")


def config():
    return dict(name="D97", kind="analysis", parents=["R01"], samples=["A"],
                program="mosaic_cue_study.py", code=["mosaic_cues.py"],
                decision="records/R97.md", reserve_bytes=500_000_000,
                outputs=["summary.json", "observations.jsonl", *(x+".csv" for x in TABLES)],
                cues=list(METHODS), budgets=list(BUDGETS), main=16, seed=42, draws=DRAWS)


def _hash(b):
    return sha256(b).hexdigest()


def _bytes(path, expected):
    assert Path(path).is_absolute()
    raw = Path(path).read_bytes()
    assert _hash(raw) == expected
    return raw


def project(mask, side):
    """Integer overlap of unit pixels and a square lattice, in 1/side² pixel units."""
    h, w = mask.shape
    assert mask.dtype == bool and min(h, w) >= side > 0
    y, x = np.nonzero(mask)
    row, yr = np.divmod(y*side, h)
    col, xr = np.divmod(x*side, w)
    sy = np.minimum(h - yr, side)
    sx = np.minimum(w - xr, side)
    result = np.zeros(side*side, np.int64)
    for dy, wy in enumerate((sy, side-sy)):
        for dx, wx in enumerate((sx, side-sx)):
            amount = wy * wx
            ok = amount > 0
            np.add.at(result, (row[ok]+dy)*side+col[ok]+dx, amount[ok])
    assert result.sum() == len(x)*side*side
    return result


def _grid(pair):
    ids, amount = pair
    assert len(set(ids)) == len(ids) == len(amount) > 0
    assert min(ids) >= 0 and max(ids) < 576 and min(amount) > 0
    grid = np.zeros(576)
    grid[ids] = amount
    assert np.isfinite(grid).all()
    return grid


def area_map(s):
    w, h = s["size"]
    assert s["mask"] == s["mask_path"] and s["gold"] == s["label"] in (0, 1)
    if not s["mask"]:
        assert not s["label"] and not s["tiny"] and not s.get("area", 0)
        assert s["annotation_sha256"] == _hash(f"zero:{w}:{h}".encode())
        return np.zeros(144, np.int64)
    raw = _bytes(s["mask"], s["annotation_sha256"])
    with Image.open(BytesIO(raw)) as im:
        assert im.size == (w, h)
        z = np.asarray(im.convert("RGB") if im.mode == "P" else im)
        if z.ndim == 3:
            z = z[:, :, :3].max(axis=2)
        mask = z > 0
    area = int(mask.sum())
    assert s["label"] and area == s["area"] > 0 and mask.shape == (h, w)
    assert s["tiny"] == s["micro"] == (400*area < w*h)
    fine = project(mask, 24)
    macro = project(mask, 12)
    assert np.array_equal(fine.reshape(12, 2, 12, 2).sum(axis=(1, 3)).ravel(), 4*macro)
    # Reconcile both frozen maps, computed independently by components and INTER_AREA.
    historical = np.zeros(576)
    for part in s["components"]:
        piece = _grid(part["grid"])
        assert abs(piece.sum() - part["xywh_area"][4]) < .001
        historical += piece
    target = _grid(s["target"])
    assert np.array_equal(historical > 0, target > 0)
    assert np.array_equal(fine > 0, historical > 0)
    assert np.allclose(fine/576, historical, rtol=0., atol=1e-5)
    assert np.allclose(historical, target, rtol=.001, atol=.001)
    return macro


IDENTITY = ("id", "group_id", "dataset", "product", "role", "sha256",
            "pixel_sha", "annotation_sha256")


def observe(s):
    assert s["role"] == "A" and s["image"] == s["image_path"]
    assert s["dataset"] == s["source"] and s["product"] == s["category"]
    raw = _bytes(s["image"], s["sha256"])
    with Image.open(BytesIO(raw)) as im, im.convert("RGB") as rgb:
        assert list(rgb.size) == s["size"] and _hash(rgb.tobytes()) == s["pixel_sha"]
        pair = views(rgb)
    fields = cues(pair)
    order = {}
    for m in METHODS:
        idx = ranking(fields, m)[:32]
        order[m] = idx.tolist()
        for k in BUDGETS:
            assert np.array_equal(np.flatnonzero(choose(fields, m, k)), np.sort(idx[:k]))
    large = np.asarray(pair[0])
    gray = np.array_equal(large[..., 0], large[..., 1]) and np.array_equal(large[..., 1], large[..., 2])
    # Evaluation starts here. The lookup and sort above have no access to this evidence.
    macro = area_map(s)
    return dict(**{k: s[k] for k in IDENTITY},
                views_sha=[_hash(x.tobytes()) for x in pair], gray672=gray,
                zero_chroma=not bool(fields["chroma"].any()), area144=macro.tolist(),
                size="tiny" if s["tiny"] else "other" if s["label"] else "normal",
                scores={k: v.ravel().tolist() for k, v in fields.items()}, order=order)


def audit_record(s, r):
    assert all(s[k] == r[k] for k in IDENTITY)
    assert r["role"] == "A" and len(r["views_sha"]) == 2
    assert r["size"] == ("tiny" if s["tiny"] else "other" if s["label"] else "normal")
    mass = np.asarray(r["area144"])
    assert mass.shape == (144,) and mass.dtype.kind == "i" and mass.min() >= 0
    assert mass.sum() == 144*s.get("area", 0) and bool(mass.sum()) == bool(s["label"])
    assert set(r["scores"]) == set(r["order"]) == set(METHODS)
    for m in METHODS:
        values = np.asarray(r["scores"][m])
        assert values.shape == (144,) and np.isfinite(values).all() and values.min() >= 0
        if m == "shift":
            assert np.array_equal(values.reshape(12, 12), np.roll(
                np.reshape(r["scores"]["residual"], (12, 12)), 6, axis=1))
            expect = [i//12*12 + (i+6) % 12 for i in r["order"]["residual"]]
        else:
            expect = sorted(range(144), key=lambda i: -values[i])[:32]
        assert r["order"][m] == expect and len(set(expect)) == 32
    assert r["zero_chroma"] == (max(r["scores"]["chroma"]) == 0)


def null_draws():
    rng = np.random.Generator(np.random.PCG64(42))
    return np.stack([rng.permutation(144)[:32] for _ in range(DRAWS)])


def random_half(mass, draws):
    """Joint prefixes across budgets and images. One entry per permutation, not pixel."""
    assert mass.shape == (144,) and mass.sum() > 0
    weights = mass[draws]
    cumulative = np.zeros(len(draws), np.int64)
    result = []
    start = 0
    for end in BUDGETS:
        cumulative += weights[:, start:end].sum(axis=1)
        result.append(2*cumulative >= mass.sum())
        start = end
    return np.array(result)


def null_exact(d, k):
    """d is the number of touched macrocells. All probabilities are image-wise."""
    assert 0 < d <= 144 and k in BUDGETS
    total = comb(144, k)
    empty = comb(144-d, k)
    return ((total-empty)/total, empty/total, comb(144-d, k-d)/total if k >= d else 0.)


def _events(hit, total):
    return dict(any=hit > 0, zero=hit == 0, half=2*hit >= total, complete=hit == total)


def _groups(rr):
    """Include empty products for each base stratum. Overlapping diagnostics stay separate."""
    base = defaultdict(list)
    for i, r in enumerate(rr):
        for product in (r["product"], "ALL"):
            for size in SIZES:
                idx = base[r["dataset"], product, size]
                if size == r["size"] or size == "anomaly" and r["size"] != "normal":
                    idx.append(i)
    for key, items in sorted(base.items()):
        ds, product, size = key
        yield ds, product, size, "all", np.array(items, dtype=int)
        if product == "ALL":
            for attr in ("gray672", "zero_chroma"):
                for value, scope in ((True, attr), (False, "not_"+attr)):
                    yield ds, product, size, scope, np.array(
                        [i for i in items if rr[i][attr] == value], dtype=int)


def _summary(rr, draws):
    mass = np.array([r["area144"] for r in rr], np.int64)
    total = mass.sum(axis=1)
    touched = (mass > 0).sum(axis=1)
    mc = np.zeros((len(BUDGETS), len(rr), len(draws)), bool)
    for i in np.flatnonzero(total):
        mc[:, i] = random_half(mass[i], draws)
    groups = list(_groups(rr))
    gid = np.array([r["group_id"] for r in rr])
    group_counts = [len(set(gid[idx])) for *_, idx in groups]
    tables = {t: [] for t in TABLES}
    n = len(rr)
    pos = np.arange(n)
    main = {}
    for b, k in enumerate(BUDGETS):
        null = np.array([null_exact(d.item(), k) if d else (0., 0., 0.) for d in touched])
        chosen, diagnostics = {}, {}
        for m in METHODS:
            scores = np.array([r["scores"][m] for r in rr])
            ids = np.array([r["order"][m][:k] for r in rr])
            keep = np.zeros((n, 144), bool)
            keep[pos[:, None], ids] = True
            assert np.all(keep.sum(axis=1) == k)
            if m in main:
                assert not np.any(main[m] & ~keep)
            main[m] = chosen[m] = keep
            boundary = scores[pos, ids[:, -1]]
            tied = scores == boundary[:, None]
            assert np.all(~keep | (scores >= boundary[:, None]))
            assert np.all(keep | (scores <= boundary[:, None]))
            tie = (tied & ~keep).any(axis=1)
            grid = keep.reshape(n, 12, 12)
            edges = ((grid[:, 1:] & grid[:, :-1]).sum(axis=(1, 2)) +
                     (grid[:, :, 1:] & grid[:, :, :-1]).sum(axis=(1, 2)))
            hit = (mass * keep).sum(axis=1)
            diagnostics[m] = (hit, edges, tie, (scores.max(axis=1) == scores.min(axis=1)),
                              (tied & keep).sum(axis=1), tied.sum(axis=1))
        assert np.array_equal(chosen["shift"].reshape(n, 12, 12),
                              np.roll(chosen["residual"].reshape(n, 12, 12), 6, axis=2))
        assert np.array_equal(diagnostics["shift"][2], diagnostics["residual"][2])
        inserts = {}
        for ref in METHODS[1:]:
            new = chosen["residual"] & ~chosen[ref]
            old = chosen[ref] & ~chosen["residual"]
            assert np.array_equal(new.sum(axis=1), old.sum(axis=1))
            plus, minus = (mass*new).sum(axis=1), (mass*old).sum(axis=1)
            assert np.array_equal(plus-minus, diagnostics["residual"][0]-diagnostics[ref][0])
            inserts[ref] = (new.sum(axis=1), plus, minus,
                            (new & (mass > 0)).sum(axis=1), (old & (mass > 0)).sum(axis=1))
        for (ds, product, size, scope, ix), g in zip(groups, group_counts, strict=True):
            count = len(ix)
            valid = count > 0 and size != "normal"
            z = total[ix]
            meta = dict(dataset=ds, product=product, size=size, scope=scope, k=k,
                        visual_rows=144+3*k, images=count, groups=g)
            chance = dict(**meta)
            if valid:
                means = mc[b, ix].mean(axis=0)
                chance.update(coverage=k/144, any=null[ix, 0].mean(), zero=null[ix, 1].mean(),
                              complete=null[ix, 2].mean(), half_mc=means.mean(),
                              half_mc_se=means.std(ddof=1)/np.sqrt(len(draws)))
            tables["random"].append(chance)
            for m in METHODS:
                hit, edges, tie, flat, tied_in, tied_n = diagnostics[m]
                row = dict(**meta, method=m)
                if count:
                    freq = chosen[m][ix].sum(axis=0)
                    assert freq.sum() == k*count
                    row.update(tie_images=tie[ix].sum(), flat_images=flat[ix].sum(),
                               tied_selected=tied_in[ix].sum(), tied_total=tied_n[ix].sum(),
                               mean_edges=edges[ix].mean(), random_edges=264*k*(k-1)/(144*143),
                               hhi=np.square(freq/(count*k)).sum(), max_frequency=freq.max()/count,
                               repeat_fraction=(freq*(freq-1)).sum()/(k*count*(count-1))
                               if count > 1 else None,
                               positions="|".join(map(str, freq)))
                if valid:
                    x = hit[ix]
                    row.update(**{key: v.sum() for key, v in _events(x, z).items()},
                               half_rate=(2*x >= z).mean(), coverage=(x/z).mean(),
                               hit144=x.sum(), total144=z.sum(), touched=touched[ix].sum(),
                               refined_touched=(chosen[m][ix] & (mass[ix] > 0)).sum())
                tables["coverage"].append(row)
            for ref, (moved, plus, minus, added, removed) in inserts.items():
                row = dict(**meta, candidate="residual", reference=ref)
                if count:
                    row.update(changed=(moved[ix] > 0).sum(), moved=moved[ix].sum(),
                               common=count*k-moved[ix].sum())
                if valid:
                    x = diagnostics["residual"][0][ix]
                    y = diagnostics[ref][0][ix]
                    row.update(in_cells=added[ix].sum(), out_cells=removed[ix].sum(),
                               in144=plus[ix].sum(), out144=minus[ix].sum(),
                               mean_in=(plus[ix]/z).mean(), mean_out=(minus[ix]/z).mean(),
                               improved=(x > y).sum(), worsened=(x < y).sum(),
                               coverage_delta=((x-y)/z).mean(), half_delta=((2*x >= z).sum()-
                                                                         (2*y >= z).sum())/count)
                    for key, a in _events(x, z).items():
                        ref_event = _events(y, z)[key]
                        row[key+"_gain"] = (a & ~ref_event).sum()
                        row[key+"_loss"] = (~a & ref_event).sum()
                tables["pairs"].append(row)
    return tables


def _key(r):
    return tuple(r[k] for k in ("dataset", "product", "size", "scope", "k"))


def reconcile(tables, rows):
    coverage = {(_key(r), r["method"]): r for r in tables["coverage"]}
    pairs = {(_key(r), r["reference"]): r for r in tables["pairs"]}
    nulls = {_key(r): r for r in tables["random"]}
    assert len(coverage) == len(tables["coverage"]) == len(nulls)*len(METHODS)
    assert len(pairs) == len(tables["pairs"]) == len(nulls)*(len(METHODS)-1)
    assert len(nulls) == len(tables["random"]) and not tables["leave_product"]
    products = defaultdict(set)
    for r in rows:
        products[r["dataset"]].add(r["product"])
    for key, q in nulls.items():
        ds, product, size, scope, k = key
        n = q["images"]
        valid = n and size != "normal"
        if valid:
            assert np.isclose(q["any"] + q["zero"], 1)
            assert 0 <= q["complete"] <= q["coverage"] <= q["any"] <= 1
        a = coverage[key, "residual"]
        for m in METHODS:
            x = coverage[key, m]
            assert x["images"] == n and x["groups"] == q["groups"]
            if scope == "all" and product == "ALL":
                for field in ("images", "zero", "half", "complete", "any", "hit144",
                              "total144", "tie_images", "refined_touched"):
                    got = x.get(field, 0)
                    assert got == sum(coverage[(ds, p, size, scope, k), m].get(field, 0)
                                      for p in products[ds])
                    for cond in ("gray672", "zero_chroma"):
                        assert got == sum(coverage[(ds, product, size, c, k), m].get(field, 0)
                                          for c in (cond, "not_"+cond))
            if not n:
                assert "coverage" not in x and "hhi" not in x
                continue
            assert 0 <= x["flat_images"] <= x["tie_images"] <= n
            assert 0 < x["hhi"] <= 1/k+1e-12
            assert sum(map(int, x["positions"].split("|"))) == n*k
            if valid:
                assert 0 <= x["complete"] <= x["half"] <= x["any"] == n - x["zero"]
                assert 0 <= x["hit144"] <= x["total144"]
                if k != 8:
                    prev = coverage[(ds, product, size, scope, k//2), m]
                    assert all(prev[col] <= x[col] for col in ("any", "half", "complete", "hit144"))
            if m == "residual":
                continue
            t = pairs[key, m]
            assert t["images"] == n and t["common"]+t["moved"] == k*n
            if valid:
                for name in ("any", "zero", "half", "complete"):
                    assert t[name+"_gain"] - t[name+"_loss"] == a[name] - x[name]
                assert t["in144"] - t["out144"] == a["hit144"] - x["hit144"]
                assert t["in_cells"] - t["out_cells"] == a["refined_touched"] - x["refined_touched"]
                assert np.isclose(t["mean_in"]-t["mean_out"], a["coverage"]-x["coverage"])
                assert np.isclose(t["coverage_delta"], a["coverage"]-x["coverage"])
                assert np.isclose(t["half_delta"], a["half_rate"]-x["half_rate"])
            if scope != "all" or product != "ALL" or not valid:
                continue
            for p in sorted(products[ds]):
                pk = (ds, p, size, scope, k)
                omitted = pairs[pk, m]
                left = n - omitted["images"]
                u = dict(dataset=ds, size=size, excluded=p, excluded_images=omitted["images"],
                         candidate="residual", reference=m, k=k, images=left,
                         groups=q["groups"]-omitted["groups"])
                if left:
                    for name in ("half", "any", "complete", "zero"):
                        for suffix in ("gain", "loss"):
                            col = name+"_"+suffix
                            u[col] = t[col] - omitted.get(col, 0)
                        u[name+"_delta"] = (u[name+"_gain"] - u[name+"_loss"]) / left
                        assert np.isclose(left*u[name+"_delta"], a[name] - x[name] -
                            coverage[pk, "residual"].get(name, 0) + coverage[pk, m].get(name, 0))
                    u["coverage_delta"] = (n*t["coverage_delta"] -
                        omitted["images"]*omitted.get("coverage_delta", 0))/left
                tables["leave_product"].append(u)


def publish_table(path, table):
    keys = list(dict.fromkeys(k for r in table for k in r))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    with path.open(newline="") as f:
        for current, expected in zip(csv.DictReader(f), table, strict=True):
            assert current == {k: "" if expected.get(k) is None else str(expected[k]) for k in keys}


def denominators(rows, split, products_path):
    meta = split["files"]["A.jsonl"]
    assert len(rows) == len({r["sha256"] for r in rows}) == len({r["pixel_sha"] for r in rows})
    assert len(rows) == len({r["id"] for r in rows}) == meta["rows"]
    assert len({r["group_id"] for r in rows}) == meta["groups"]
    assert Counter(r["dataset"] for r in rows) == meta["dataset_rows"]
    by_prod = defaultdict(list)
    owner = {}
    for r in rows:
        key = r["dataset"], r["product"]
        assert r["role"] == "A" and key == owner.setdefault(r["group_id"], key)
        by_prod[key].append(r)
    raw = _bytes(products_path, split["products_sha256"])
    checks = [t for t in csv.DictReader(raw.decode().splitlines()) if t["pool"] == "A"]
    assert len(by_prod) == len(checks) == 27
    assert set(by_prod) == {(t["dataset"], t["product"]) for t in checks}
    for t in checks:
        rr = by_prod[t["dataset"], t["product"]]
        assert len(rr) == int(t["images"])
        assert len({r["group_id"] for r in rr}) == int(t["groups"])
        assert sum(bool(r["label"]) for r in rr) == int(t["anomaly"])
        assert sum(bool(r["tiny"]) for r in rr) == int(t["tiny"])
        assert int(t["normal"]) + int(t["anomaly"]) == len(rr)
        assert int(t["other"]) + int(t["tiny"]) == int(t["anomaly"])
    return meta


def main(file):
    from control import get, put, sha, packed, digest
    from launch import SPLIT, SPLIT_SHA, manifest
    from runio import rows
    from study import check_stop
    from verify_run import state_for
    job = get(file)
    assert job["config"] == config()
    root, frozen, status = state_for("R01")
    assert job["parents"] == [root.name] and status["status"] == "verified"
    assert job["receipts"]["R01"] == status["receipt"] == sha(root/"review.json")
    assert job["samples"] == {"A": sha(manifest("A"))}
    assert frozen["split"] == SPLIT_SHA and frozen["samples"]["A"] == job["samples"]["A"]
    src = rows(["A"])
    meta = denominators(src, get(SPLIT), SPLIT.parent/"products.csv")
    out = file.parent/"out"
    out.mkdir()
    log = out/"observations.jsonl"
    with log.open("xb") as stream:
        for i, sample in enumerate(src):
            check_stop()
            rec = observe(sample)
            stream.write(packed(rec)+b"\n")
            if (i+1) % 100 == 0:
                print("verified", i+1, flush=True)
    rr = []
    with log.open("rb") as stream:
        for row, line in zip(src, stream, strict=True):
            rec = json.loads(line)
            audit_record(row, rec)
            rr.append(rec)
    check_stop()
    draws = null_draws()
    tables = _summary(rr, draws)
    reconcile(tables, rr)
    for name in TABLES:
        check_stop()
        publish_table(out/(name+".csv"), tables[name])
    summary = dict(phase="D97", split="A", purpose="fine-area coverage only", source=meta,
                   receipt=job["receipts"]["R01"], parent=root.name,
                   masks=sum(bool(r["label"]) for r in src), images=len(src),
                   groups=meta["groups"], products=27, id_hash=digest([r["id"] for r in rr]),
                   methods=list(METHODS), budgets=list(BUDGETS), rows={k: len(v) for k, v in tables.items()},
                   main=16, draws=DRAWS, seed=42, pillow=pillow, numpy=np.__version__,
                   prefix_sha=_hash(draws.astype("<i8").tobytes()), observations_sha=sha(log),
                   gray672=sum(r["gray672"] for r in rr), zero_chroma=sum(r["zero_chroma"] for r in rr))
    put(out/"summary.json", summary, new=True)
    print(summary, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
