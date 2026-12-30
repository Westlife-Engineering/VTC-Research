"""N9. CPU audit of integer registration on one query and one normal support."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from PIL import Image

from . import inc_gain_input as base
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .runlog import write_json

ZERO = (0, 0)
Y, X = np.indices((11, 11))
RING = (np.maximum(abs(Y-5), abs(X-5)) == 5).ravel()


def arms(d):
    """Query, support displacements in raster (dx,dy). First arm bit moves support."""
    dx, dy = d
    rev = (-dx, -dy)
    grid = tuple(round(v/14)*14 for v in d)
    return {"00": (ZERO, ZERO), "10": (ZERO, d), "01": (rev, ZERO),
            "11": (rev, d), "rev": (ZERO, rev), "grid14": (ZERO, grid)}


def move(x, d):
    """Reflect without repeating the outermost pixel. Positive x moves right."""
    dx, dy = d
    assert x.shape[:2] == (672, 672) and all(type(v) is int and abs(v) <= 28 for v in d)
    if not dx and not dy:
        return x
    pad = [(max(v, 0), max(-v, 0)) for v in (dy, dx)] + [(0, 0)]*(x.ndim-2)
    y, t = max(-dy, 0), max(-dx, 0)
    return np.ascontiguousarray(np.pad(x, pad, mode="reflect")[y:y+672, t:t+672])


def gray(x):
    assert x.dtype == np.uint8 and x.shape == (672, 672, 3)
    return np.asarray(Image.fromarray(x).convert("L"))


def phase(q, r):
    """Peak of unwindowed phase correlation, as materialize._offset. No resize."""
    a, b = (x[112:560, 112:560].astype(np.float32) for x in (q, r))
    cross = np.fft.rfft2(a-a.mean()) * np.conj(np.fft.rfft2(b-b.mean()))
    response = np.fft.irfft2(cross/np.maximum(abs(cross), 1e-9), s=a.shape)
    y, x = np.unravel_index(response.argmax(), response.shape)
    peak, second = np.partition(response.ravel(), -2)[-2:][::-1]
    return int(x)-448*(int(x)>224), int(y)-448*(int(y)>224), float(peak), float(second)


def ncc(a, b):
    x, y = (z.astype(np.float64)-z.mean(dtype=np.float64) for z in (a, b))
    norm = np.sqrt((x*x).sum()*(y*y).sum())
    return float((x*y).sum()/norm) if norm else None


def central(x, d=ZERO):
    dx, dy = d
    return x[28-dy:644-dy, 28-dx:644-dx]


def estimate(q, r):
    """No labels, file names or other samples enter this decision."""
    a, b = gray(q), gray(r)
    dx, dy, peak, second = phase(a, b)
    within = max(abs(dx), abs(dy)) <= 28
    orig = ncc(central(a), central(b))
    shifted = ncc(central(a), central(b, (dx, dy))) if within else None
    ok = within and (dx, dy) != ZERO and orig is not None and shifted is not None and shifted > orig
    d = (dx, dy) if ok else ZERO
    return dict(raw_dx=dx, raw_dy=dy, peak=peak, second=second, gap=peak-second,
                nonzero=(dx, dy)!=ZERO, within=within, original=orig, proposed=shifted,
                accepted=ok, dx=d[0], dy=d[1], offgrid=d!=arms(d)["grid14"][1])


def clear_blocks(coverage):
    """Disjoint 56px blocks in [28,644). Exclude one 28px cell around V labels."""
    if coverage is None:
        return np.ones(121, dtype=bool)
    mask = np.asarray(coverage)
    assert mask.shape == (24, 24) and mask.max()>0 and np.isfinite(mask).all()
    enlarged = np.lib.stride_tricks.sliding_window_view(np.pad(mask>0, 1), (3, 3)).any((2, 3))
    return ~enlarged[1:-1, 1:-1].reshape(11, 2, 11, 2).any((1, 3)).ravel()


def blocks(x):
    return x.reshape(11, 56, 11, 56).transpose(0, 2, 1, 3).reshape(121, -1)


def block_ncc(a, b):
    x, y = (z.astype(np.float64)-z.mean(1, keepdims=True) for z in (a, b))
    norm = np.sqrt((x*x).sum(1)*(y*y).sum(1))
    val = (x*y).sum(1)
    return [float(u/v) if v else None for u, v in zip(val, norm, strict=True)]


def diagnose(q, r, d, coverage):
    # The same central crop for every arm excludes every reflected pixel.
    a, b = gray(q), gray(r)
    clear = clear_blocks(coverage)
    metrics, details = {}, {"clear": clear.tolist()}
    for arm, (qd, rd) in arms(d).items():
        u, v = central(a, qd), central(b, rd)
        c, e = blocks(u), blocks(v)
        dx, dy = rd[0]-qd[0], rd[1]-qd[1]
        metrics[arm] = dict(center=ncc(u, v), ring=ncc(c[RING], e[RING]),
                            overlap=(672-abs(qd[0])-abs(rd[0]))*(672-abs(qd[1])-abs(rd[1])),
                            relative_dx=dx, relative_dy=dy)
        if arm in ("00", "10", "rev"):
            details[arm] = block_ncc(c, e)
    for label, use in (("clear", clear), ("clear_ring", clear & RING)):
        for arm in ("10", "rev"):
            delta = [x-y for x, y, keep in zip(details[arm], details["00"], use, strict=True)
                     if keep and x is not None and y is not None]
            metrics[arm][label+"_n"] = len(delta)
            metrics[arm][label+"_gain"] = float(np.mean(delta)) if delta else None
    return metrics, details


def build(root, by, items, source):
    cache, hashes = {}, {}
    group = None

    def load(view):
        if view not in cache:
            x = base.image(root/"dataset/data"/items[view]["image"], source[view])
            cache[view] = x
        return cache[view]

    def signature(view, d):
        if (view, d) not in hashes:
            x = move(load(view), d)
            px, lut = base.render(x, "0")
            sha = base.smooth.tensor_sha(px)
            if d == ZERO:
                assert sha == source[view]["sha0"]
            else:
                base.smooth.verify_stock(x, lut, px, True)
            hashes[view, d] = dict(dx=d[0], dy=d[1], rgb=base.tone.pixel_hash(x), sha=sha)
        return hashes[view, d]

    for i, p in enumerate(sorted(by.values(), key=lambda z: (z["product"], z["camera"], z["pair_id"]))):
        current = p["product"], p["camera"]
        if group != current:
            cache.clear()
            group = current
        assert set(p["support"]) == {"R1", "R2"}
        vi = items[p["visible"]["view_id"]]
        for side, role in (("V", "visible"), ("N", "normal")):
            view = p[role]["view_id"]
            assert items[view]["pair_id"] == p["pair_id"]
            for s, rid in sorted(p["support"].items()):
                assert items[rid]["label"] == s and p["pair_id"] in items[rid]["pairs"]
                assert all((items[k]["product"], items[k]["camera"]) == current for k in (view, rid))
                q, r = load(view), load(rid)
                trial = estimate(q, r)
                d = trial["dx"], trial["dy"]
                metrics, details = diagnose(q, r, d, items[view]["coverage"])
                assert metrics["00"]["center"] == trial["original"]
                if trial["accepted"]:
                    assert metrics["10"]["center"] == trial["proposed"]
                for arm, (qd, rd) in arms(d).items():
                    metrics[arm].update(Q=signature(view, qd), R=signature(rid, rd))
                yield dict(pair_id=p["pair_id"], batch=p["batch"], product=p["product"], camera=p["camera"],
                           view_id=view, support=s, support_id=rid, side=side, pair_bin=vi["area_bin"],
                           pair_code=vi["defect_code"], arms=metrics, blocks=details, **trial)
        if (i+1)%60 == 0:
            print(i+1, "pairs", len(hashes), "physical inputs", flush=True)


def summarize(rows):
    active = [z for z in rows if z["accepted"]]
    result = dict(n=len(rows), nonzero=sum(z["nonzero"] for z in rows),
                  large=sum(not z["within"] for z in rows), effective=len(active),
                  rate=len(active)/len(rows), products=len({z["product"] for z in active}),
                  offgrid=sum(z["offgrid"] for z in rows))
    result["pass_min"] = len(active)>=60 and result["products"]>=10 and result["offgrid"]>=40
    for field in ("peak", "second", "gap"):
        result[field+"_median"] = float(np.median([z[field] for z in rows]))
    for key in ("center", "ring", "clear_gain", "clear_ring_gain"):
        for arm in ("10", "rev"):
            delta = []
            for z in active:
                a = z["arms"][arm][key]
                b = z["arms"]["00"].get(key, 0.)
                if a is not None and b is not None:
                    delta.append(a-b)
            name = arm+"_"+key
            result[name+"_n"] = len(delta)
            result[name+"_pos"] = sum(x>0 for x in delta)
            result[name+"_mean"] = float(np.mean(delta)) if delta else None
    return result


def reports(rows):
    strata, counts = defaultdict(list), Counter()
    usage = defaultdict(list)
    for z in rows:
        s, role = z["support"], z["side"]
        counts[s, role, z["raw_dx"], z["raw_dy"], z["accepted"]] += 1
        strata[s, role, "all", "all"].append(z)
        for key in ("batch", "product", "camera", "pair_bin", "pair_code"):
            strata[s, role, key, z[key]].append(z)
        for arm, m in z["arms"].items():
            for side in ("both", role):
                usage[s, side, arm].append((z["support_id"], m["R"]))
    main = [dict(support=s, side=b, strat=k, group=g, **summarize(v))
            for (s,b,k,g),v in sorted(strata.items())]
    hist = [dict(support=s, side=b, raw_dx=x, raw_dy=y, accepted=a, n=n)
            for (s,b,x,y,a),n in sorted(counts.items())]
    cache = [dict(support=s, side=b, arm=arm, requests=len(v), original_ids=len({i for i,_ in v}),
                  keys=len({(i,m["dx"],m["dy"]) for i,m in v}),
                  unique_rgb=len({m["rgb"] for _,m in v}), unique_bf16=len({m["sha"] for _,m in v}),
                  reuse=1-len({m["sha"] for _,m in v})/len(v))
             for (s,b,arm),v in sorted(usage.items())]
    return {"main.csv":main, "hist.csv":hist, "support.csv":cache}


def index(root):
    base_dir = root/"summary/shift-input"
    meta = json.loads((base_dir/"audit.json").read_bytes())
    assert meta["manifest"] == X_MANIFEST and meta["module"] == digest(__file__)
    assert meta["helper"] == digest(base.__file__) and meta["gate"] and not meta["smoke"]
    path = base.audited(base_dir/"views.jsonl", meta["sha"]["views.jsonl"], {})
    rows = list(map(json.loads, path.open()))
    result = {(r["view_id"],r["support"]):r for r in rows}
    assert len(result) == len(rows) == 1440
    return result


def run(root, out, smoke_pairs=None):
    root, out = root.resolve(strict=True), out.resolve()
    assert __debug__ and not out.exists()
    smoke = smoke_pairs is not None
    if smoke:
        assert out.is_relative_to(root/"tmp") and 0 < smoke_pairs <= 8
    else:
        assert out == root/"summary/shift-input"
    proof = {}
    manifest, by, items, expected = base.prepare(root, proof)
    assert manifest == X_MANIFEST
    src = base.index(root)
    for name in ("audit.json", "views.jsonl"):
        base.audited(root/"summary/gain-input"/name, None, proof)
    assert {k:z["sha0"] for k,z in src.items()} == expected
    if smoke:
        by = dict(list(by.items())[:smoke_pairs])
    rows = list(build(root, by, items, src))
    assert len(rows) == len({(z["view_id"],z["support"]) for z in rows}) == 4*len(by)
    tabs = reports(rows)
    main = [z for z in tabs["main.csv"] if z["strat"] == "all"]
    assert len(main)==4 and all(z["n"]==len(by) for z in main)
    gate = not smoke and all(z["pass_min"] for z in main)
    out.mkdir()
    with (out/"views.jsonl").open("x") as f:
        for z in rows:
            print(json.dumps(z, sort_keys=True, allow_nan=False), file=f)
    for name, values in tabs.items():
        table(out/name, values)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=manifest, inputs=proof,
               module=digest(__file__), helper=digest(base.__file__), n=len(rows), smoke=smoke, gate=gate,
               sha={k:digest(out/k) for k in ("views.jsonl",*tabs)},
               scope="X, dx right dy down. Gray PIL L, phase in [112,560), no window. "
                     "Apply nonzero d with axes <=28 and positive NCC gain on [28,644). "
                     "10 shifts R by d, 01 shifts Q by -d, 11 both. rev shifts R by -d, "
                     "grid14 rounds d to multiples of 14 (ties to even), reflected edges. "
                     "Blocks in raster order over [28,644), 11x11 of size 56. Ring excludes [84,588). "
                     "Clear means no marked 28px cell expanded by one cell (N all). "
                     "Undefined NCC is null. Summaries use accepted rows for gains; counts are cases. "
                     "Pair strata use V metadata only after registration. Gate per support/side "
                     "requires 60 accepted, 10 products and 40 accepted not already on the 14px grid."))
    if gate:
        assert index(root) == {(z["view_id"],z["support"]):z for z in rows}
    print(out, "gate", gate, [(z["support"],z["side"],z["effective"],z["products"],z["offgrid"]) for z in main])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-pairs", type=int)
    args = parser.parse_args()
    run(args.root, args.out, args.smoke_pairs)
