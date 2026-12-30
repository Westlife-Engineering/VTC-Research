"""N10/S9, X only. Offline guarded masks and matched normal-support windows."""
import argparse
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import images, inc_subcell, inc_outside
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import cohort, read, require, sha
from .materialize import native
from .runlog import write_json

FEATURES = ("brightness", "grad_x", "grad_y", "sd", "edge")
SUPPORTS = ("R1", "R2")
WINDOW = inc_outside.WINDOW


def features(gray):
    """Each measurement is local to a single 112px window, excluding seams."""
    require(gray.shape == (672, 672) and gray.dtype == np.uint8, "gray image")
    a = gray.astype(np.float64).reshape(6,112,6,112).transpose(0,2,1,3).reshape(36,112,112)
    y, x = np.divmod(np.arange(36), 6)
    edge = np.minimum.reduce([x, y, 5-x, 5-y])
    return np.column_stack((a.mean((1,2)), abs(np.diff(a, axis=2)).mean((1,2)),
                            abs(np.diff(a, axis=1)).mean((1,2)), a.std((1,2)), edge))


def ranks2(f):
    """Twice the average one-based rank. Integer costs keep exact ties."""
    require(f.shape == (36,len(FEATURES)) and np.isfinite(f).all(), "window features")
    return 1 + 2*(f[:,None] > f).sum(1) + (f[:,None] == f).sum(1)


def translations(truth):
    require(truth and truth == sorted(set(truth)) and 0 <= truth[0] <= truth[-1] < 36, "T")
    y, x = zip(*(divmod(i,6) for i in truth))
    for dx in range(-min(x), 6-max(x)):
        for dy in range(-min(y), 6-max(y)):
            p = [i+6*dy+dx for i in truth]
            if set(truth).isdisjoint(p):
                yield dx, dy, p


def match(truth, f):
    r = ranks2(f)
    candidates = [(int(abs(r[truth]-r[p]).sum()), dx*dx+dy*dy, dx, dy, p)
                  for dx, dy, p in translations(truth)]
    z = dict(truth=truth, n_windows=len(truth), n_candidates=len(candidates),
             truth_fraction=len(truth)/36, eligible=bool(candidates))
    if not candidates:
        return dict(z, placebo=[], readable=[], dx=None, dy=None, rank_mae=None, n_readable=None,
                    excluded_fraction=None, residuals=None)
    _, _, dx, dy, p = min(candidates)
    u = np.flatnonzero(~np.isin(WINDOW, truth+p)).tolist()
    require(len(u) == 576-32*len(truth) and len(u) >= 12, "cannot read 12 cells")
    rank = abs(r[truth]-r[p])/72
    residuals = {}
    for j, name in enumerate(FEATURES):
        delta = f[p,j]-f[truth,j]
        residuals["rank_mae_"+name] = float(rank[:,j].mean())
        residuals["mae_"+name] = float(abs(delta).mean())
        residuals["delta_"+name] = float(delta.mean())
    return dict(z, placebo=p, readable=u, dx=dx, dy=dy, n_readable=len(u),
                excluded_fraction=2*len(truth)/36, rank_mae=float(rank.mean()), residuals=residuals)


def verified(path, expected, proof):
    raw = read(path, proof)
    require(sha(raw) == expected, f"hash mismatch {path}")
    return raw


def targets(data, v, proof):
    with native(verified(data/v["mask"], v["mask_sha256"], proof), "PNG") as mask:
        mass = inc_subcell.project(np.asarray(mask)>0).sum(1)
    require(mass.sum() == 9*v["mask_pixels"] and
            np.allclose(mass/128**2, np.asarray(v["coverage"]).ravel(), atol=5.01e-7, rtol=0), "mask area")
    safe, raw = inc_outside.guarded(mass.reshape(24,24))
    return np.unique(WINDOW[~safe]).tolist(), np.unique(WINDOW[raw]).tolist()


def build(data, pairs, items, supports, proof):
    cache = {}
    for pid, pair in sorted(pairs.items()):
        require(set(pair["support"]) == set(SUPPORTS), "support pair")
        for role in ("visible", "normal"):
            q = items[pair[role]["view_id"]]
            verified(data/q["image"], q["image_sha256"], proof)
        v = items[pair["visible"]["view_id"]]
        truth, raw = targets(data, v, proof)
        unguarded = any(translations(raw))
        for s in SUPPORTS:
            rid = pair["support"][s]
            ref = supports[rid]
            require(ref["label"] == s and pid in ref["pairs"] and
                    all(ref[k] == pair[k] for k in ("product","camera")), "wrong support")
            if rid not in cache:
                path = data/ref["image"]
                verified(path, ref["image_sha256"], proof)
                rgb = images.rgb(path)
                require(images.resized_digest(rgb) == ref["resized_sha256"], "support RGB")
                cache[rid] = features(np.asarray(rgb.convert("L")))
            yield dict(pair_id=pid, product=pair["product"], camera=pair["camera"], batch=pair["batch"],
                       pair_bin=v["area_bin"], pair_code=v["defect_code"], support=s, support_id=rid,
                       mask_sha256=v["mask_sha256"], support_sha256=ref["image_sha256"],
                       unguarded_eligible=unguarded, **match(truth, cache[rid]))
    require(cache.keys() == supports.keys(), "support coverage")


def validate(rows):
    result = {(z["pair_id"],z["support"]):z for z in rows}
    ids = sorted({pid for pid,s in result})
    require(len(ids) == 360 and len(rows) == len(result) == 720, "input keys")
    for pid in ids:
        a, b = (result[pid,s] for s in SUPPORTS)
        require(all(a[k] == b[k] for k in ("eligible","unguarded_eligible","truth","mask_sha256"))
                and a["support_id"] != b["support_id"], "paired supports")
        options = list(translations(a["truth"]))
        for z in (a,b):
            n = len(z["truth"])
            require(z["eligible"] == bool(options) and z["n_windows"] == n and
                    z["n_candidates"] == len(options), "eligibility")
            if not options:
                require(not z["placebo"] and not z["readable"] and z["n_readable"] is None, "excluded")
                continue
            require((z["dx"],z["dy"],z["placebo"]) in options, "illegal translation")
            blocked = set(z["truth"]+z["placebo"])
            u = [i for i in range(576) if (i//96)*6+(i%24)//4 not in blocked]
            require(len(u) == z["n_readable"] == 576-32*n and len(u) >= 12 and z["readable"] == u
                    and z["excluded_fraction"] == 2*n/36 and 0 <= z["rank_mae"] <= 1, "readout")
    require(sum(z["eligible"] for z in rows) == 702 and
            sum(z["unguarded_eligible"] for z in rows) == 714, "X eligibility changed")
    return result


def reports(index):
    excluded, residuals, change, main = [], [], [], []
    for pid,s in sorted(index):
        z = index[pid,s]
        meta = {k:z[k] for k in ("pair_id","product","camera","batch","pair_bin","pair_code",
                                   "n_windows","truth_fraction","unguarded_eligible")}
        if not z["eligible"]:
            if s == "R1":
                excluded.append(dict(meta, truth=json.dumps(z["truth"]), reason="no disjoint translation"))
            continue
        residuals.append(dict(meta, support=s, n_candidates=z["n_candidates"], dx=z["dx"], dy=z["dy"],
                              n_readable=z["n_readable"], excluded_fraction=z["excluded_fraction"],
                              rank_mae=z["rank_mae"], **z["residuals"]))
        if s == "R1":
            b = index[pid,"R2"]
            p, q = set(z["placebo"]), set(b["placebo"])
            change.append(dict(meta, changed=p!=q, shared=len(p&q), jaccard=len(p&q)/len(p|q),
                               R1=json.dumps(sorted(p)), R2=json.dumps(sorted(q)),
                               readable_symmetric_difference=16*len(p^q)))
    for s in SUPPORTS:
        rows = [z for z in residuals if z["support"] == s]
        summary = dict(support=s, pairs=len(rows)+len(excluded), eligible=len(rows), excluded=len(excluded),
                       changed=sum(z["changed"] for z in change),
                       jaccard_mean=float(np.mean([z["jaccard"] for z in change])))
        for k in ("n_windows","n_readable","excluded_fraction","rank_mae"):
            x = [z[k] for z in rows]
            summary.update({k+"_min":min(x), k+"_mean":float(np.mean(x)), k+"_max":max(x)})
        main.append(summary)
    return {"main.csv":main, "excluded.csv":excluded, "residuals.csv":residuals, "change.csv":change}


def helpers():
    return {m.__name__:digest(m.__file__) for m in (images, inc_subcell, inc_outside)}


def index(root):
    folder = root/"summary/isolate-input"
    meta = json.loads((folder/"audit.json").read_bytes())
    require(meta["manifest"] == X_MANIFEST == digest(root/"dataset/data/MANIFEST.sha256")
            and meta["module"] == digest(__file__) and meta["helpers"] == helpers()
            and meta["gate"], "input audit")
    raw = verified(folder/"inputs.jsonl", meta["sha"]["inputs.jsonl"], {})
    return validate(list(map(json.loads, raw.splitlines())))


def eligible_ids(root):
    return sorted(pid for (pid,s),z in index(root).items() if s == "R1" and z["eligible"])


def run(root, out):
    root, out = root.resolve(strict=True), out.resolve()
    require(out == root/"summary/isolate-input" and not out.exists(), "fresh X input directory")
    data, proof = root/"dataset/data", {}
    lock = verified(data/"MANIFEST.sha256", X_MANIFEST, proof)
    files = {name:h for h,name in (line.split("  ",1) for line in lock.decode().splitlines())}

    def views(name, n):
        raw = verified(data/name, files[name], proof)
        records = list(map(json.loads, raw.splitlines()))
        by = {z["view_id"]:z for z in records}
        require(len(by) == len(records) == n, "view keys")
        return by

    pairs, _, manifest = cohort(data, proof)
    require(manifest == X_MANIFEST and len(pairs) == 360, "X only")
    rows = list(build(data, pairs, views("items.jsonl",720), views("supports.jsonl",180), proof))
    by = validate(rows)
    tabs = reports(by)
    out.mkdir()
    with (out/"inputs.jsonl").open("x") as f:
        for z in rows:
            print(json.dumps(z, sort_keys=True, allow_nan=False), file=f)
    for name, values in tabs.items():
        table(out/name, values)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), module=digest(__file__),
               helpers=helpers(), inputs=proof, manifest=manifest, gate=True, n=len(rows), main=tabs["main.csv"],
               sha={name:digest(out/name) for name in ("inputs.jsonl",*tabs)},
               scope="X only, offline. Both V and N exclude T and P from queries. T covers all positive "
                     "28px cells plus their 8-neighbors with full 112px windows. Raster indices. "
                     "Match on the assigned normal support alone. PIL L after RGB resize. Internal "
                     "absolute horizontal and vertical first differences, mean, population SD, "
                     "distance to nearest edge in windows. Mean absolute difference in midrank / 36 "
                     "over matched windows and features, then shortest Euclidean shift, then (dx,dy) "
                     "lexicographically, positive right/down. Raw deltas P minus T. Summaries over "
                     "eligible pairs only. Ineligible P and U are undefined, stored as empty lists."))
    require(index(root) == by, "input reload")
    print(out, tabs["main.csv"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)
