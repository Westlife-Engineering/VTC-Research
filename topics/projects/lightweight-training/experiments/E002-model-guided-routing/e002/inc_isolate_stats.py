"""N10 / S9. Paired responses with the same forbidden readout region on both items.

The excluded windows are label-derived. These are diagnostic contrasts only.
"""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import EXP, NO, YES, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import read, require
from .inc_fuse_stats import bootstrap
from .inc_gain_stats import ROLES, ROUTES as TAG, SUPPORTS, originals, signals
from .inc_natural import audited
from .runlog import write_json

ROUTES = ("all28", "full", "ad")
CELLS = ("00", "a", "t", "p", "rt", "rp")
EDGES = [(c, "00") for c in CELLS[1:]] + [(c, "a") for c in CELLS[2:]] + [
    ("p", "t"), ("rp", "rt"), ("t", "rt"), ("p", "rp")]
CROSS = ("m_rank", "m_rank_tie", "V_yes", "N_yes", "V_invalid", "N_invalid")
DRAWS, SEED = 4000, 42


def index(rows, unchanged, pairs, baseline):
    """Check the complete crossing and common physical support for the restricted readout."""
    data, domain, geom = {}, {}, {}
    ids = sorted({r["pair_id"] for r in rows})
    cohort = set(ids)
    require(cohort <= pairs.keys(), "unknown pair")
    require(all(z["cell"] in CELLS[1:] for z in rows), "unexpected isolation cell")
    origin = [z for z in unchanged if z["cell"] == "00" and z["route"] in ROUTES and z["pair_id"] in cohort]
    for z in rows + origin:
        key = s, a, i, role, c = tuple(z[k] for k in ("support", "route", "pair_id", "role", "cell"))
        require(key not in data and s in SUPPORTS and a in ROUTES and role in ROLES, f"bad key {key}")
        p, old = pairs[i], baseline[s, i]
        v = p[role]["view_id"]
        truth = "Yes" if role == "visible" else "No"
        require(z["view_id"] == v and z["support_view_id"] == p["support"][s] and
                z.get("question_id", v+"::binary") == v+"::binary" and z.get("truth", truth) == truth and
                all(z[k] == p[k] for k in ("product", "batch", "camera")), f"identity {key}")
        labels = {YES:"Yes", NO:"No"}
        require(z["pred"] in ("Yes","No","") and int(z["yes"]) == (z["pred"] == "Yes") and
                int(z["invalid"]) == (not z["pred"]) and 0 <= int(z["changed_tie"]) <= int(z["tie"]) <= 1 and
                all(z[k] in ("Yes","No","") for k in ("strict","period","library")), f"answer {key}")
        if "first_token" in z:
            require(z["pred"] == labels.get(int(z["first_token"]), "") and
                    z["library"] == labels.get(int(z["library_token"]), "") and
                    int(z["changed_tie"]) == (z["first_token"] != z["library_token"]), f"token {key}")
        q = int(z["rows_query"])
        require(int(z["rows_ref"]) == (16 if a == "all28" else 576) and
                (q == 12 if a == "all28" else q == 576 if c == "00" else 12 <= q < 576), f"budget {key}")
        if c != "00":
            require(all(z[k] == old[k] for k in ("bin","code")), f"stratum {key}")
            cells = json.loads(z["query_cells"])
            require(isinstance(cells, list) and len(cells) == len(set(cells)) == q and
                    all(type(j) is int and 0 <= j < 576 for j in cells), f"selection {key}")
            chosen = frozenset(cells)
            require(cells == sorted(cells), f"cell order {key}")
            if a != "all28":
                require(domain.setdefault((s,i), chosen) == chosen, f"different U {key}")
                chosen = domain[s,i]
            z = dict(z, selection=chosen)
        if a != "ad":
            g = float(z["g16"])
            require(geom.setdefault((s,i,role,c), g) == g, f"different geometry {key}")
        data[key] = z
    require(data.keys() == set(product(SUPPORTS, ROUTES, ids, ROLES, CELLS)), "incomplete crossing")
    for s, i, role, c in product(SUPPORTS, ids, ROLES, CELLS[1:]):
        require(data[s,"all28",i,role,c]["selection"] <= domain[s,i], "forbidden query cell")
    return ids, data


def metrics(data, ids, s, a, baseline, ad, folds, tabs):
    rows = [data[s,a,i,r,c] for i,r,c in product(ids, ROLES, CELLS)]
    def values(k, dtype=float):
        return np.array([r[k] for r in rows], dtype=dtype).reshape(len(ids), 2, len(CELLS))

    old = [baseline[s,i] for i in ids]
    scores, gates = signals(values("m"), None if a == "ad" else values("g16"), a,
                            [folds[s,r["product"]] for r in old])
    if a == "ad":
        require(np.array_equal(values("pred", str)[:,:,0], [ad[s,i] for i in ids]), "AD baseline")
    vectors = {}
    for k, x in scores.items():
        tag = "ad" if a == "ad" else "g16" if k == "g16" else k+TAG[a]
        require(np.array_equal(x[:,:,0], [r["scores"][tag] for r in old]), f"00 drift {s} {a} {k}")
        v, n = x[:,0], x[:,1]
        vectors.update({k+"_rank":v>n, k+"_rank_tie":v==n, k+"_D":v-n, k+"_C":(v+n)/2})
    events = {k:values(k, int).astype(bool) for k in ("yes","invalid","tie","changed_tie")}
    parsers = {k:values(k,str) for k in ("pred","strict","period","library")}
    lengths = values("rows_query", int)
    for j, side in enumerate(("V","N")):
        for k, x in {**events, **gates}.items():
            vectors[side+"_"+k] = x[:,j]
        sel = np.array([[data[s,a,i,ROLES[j],c]["selection"] for c in CELLS[1:]] for i in ids], dtype=object)
        for c, ref in EDGES:
            if ref == "00":
                continue
            u, b = CELLS.index(c), CELLS.index(ref)
            same = {k+"_equal":int((x[:,j,u] == x[:,j,b]).sum()) for k,x in scores.items()}
            tabs["dose"].append(dict(support=s, route=a, side=side, cell=c, reference=ref, n=len(ids),
                selection_equal=int((sel[:,u-1] == sel[:,b-1]).sum()), **same))
        for idx, c in enumerate(CELLS):
            readouts = {}
            for k, decoded in parsers.items():
                col = decoded[:,j,idx]
                for token in ("Yes","No",""):
                    readouts[k+"_"+(token or "invalid")] = int((col == token).sum())
            q = lengths[:,j,idx]
            tabs["answers"].append(dict(support=s, route=a, side=side, cell=c, n=len(ids),
                rows_ref=rows[0]["rows_ref"], query_min=q.min(), query_mean=q.mean(), query_max=q.max(),
                **readouts, **{k:int(x[:,j,idx].sum()) for k,x in events.items()}))
    for j,i in enumerate(ids):
        r = old[j]
        for u,c in enumerate(CELLS):
            row = dict(support=s, route=a, pair_id=i, cell=c, product=r["product"], code=r["code"], bin=r["bin"],
                       rows_query=data[s,a,i,"visible",c]["rows_query"], rows_ref=rows[0]["rows_ref"])
            row.update({k:int(x[j,u]) if x.dtype == bool else x[j,u] for k,x in vectors.items()})
            tabs["cases"].append(row)
    return vectors


def effects(x):
    """Form each contrast on the individual item before computing totals or intervals."""
    columns = dict(zip(CELLS, x.astype(float).T, strict=True))
    for c, ref in EDGES:
        columns[c+"-"+ref] = columns[c] - columns[ref]
    columns["net"] = columns["p-t"] - columns["rp-rt"]
    return columns


def estimates(x, group, weights, cross=False):
    # Denominator changes across draws. Sum items first to preserve exact event contrasts.
    cols = effects(x)
    values = np.column_stack(list(cols.values()))
    size = np.bincount(group, minlength=weights.shape[1])
    totals = np.zeros((len(size), values.shape[1]))
    np.add.at(totals, group, values)
    den = weights @ size
    usable = den > 0
    draws = (weights[usable] @ totals)/den[usable,None]
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    for j, (term, v) in enumerate(cols.items()):
        row = dict(term=term, n=len(v), products=int((size>0).sum()), value=float(v.mean()),
                   lo=float(lo[j]), hi=float(hi[j]), draws=len(draws))
        if cross and term in CELLS:
            row.update(add=int((v>0).sum()), lost=int((v<0).sum()))
        elif x.dtype == bool:
            if term in CELLS:
                row.update(count=int(v.sum()))
            elif term != "net":
                row.update(add=int((v>0).sum()), lost=int((v<0).sum()))
        yield row


def aggregate(ids, data, baseline, ad, folds, draws=DRAWS):
    old = [baseline["R1",i] for i in ids]
    products, group = np.unique([z["product"] for z in old], return_inverse=True)
    weights = bootstrap(len(products), draws, SEED)[1:]
    strata = dict(all=np.ones(len(ids),bool), QS=np.array([z["code"] == "QS" for z in old]),
                  tiny=np.array([z["bin"] == "tiny" for z in old]))
    tabs = defaultdict(list)
    for s in SUPPORTS:
        by = {a:metrics(data, ids, s, a, baseline, ad, folds, tabs) for a in ROUTES}
        by["ad-full"] = {k:by["ad"][k].astype(int) - by["full"][k] for k in CROSS}
        for a, block in by.items():
            for k,x in block.items():
                ctx = dict(support=s, route=a, metric=k)
                for name, mask in strata.items():
                    if mask.any():
                        tabs["main"].extend(dict(**ctx, subset=name, **r)
                            for r in estimates(x[mask], group[mask], weights, cross=a=="ad-full"))
                for j, label in enumerate(products):
                    v = x[group == j]
                    tabs["product"].append(dict(**ctx, product=label, n=len(v),
                        **{term:float(val.mean()) for term,val in effects(v).items()}))
    return tabs


def primary(rows):
    chosen = {(z["support"], z["term"]):z for z in rows
              if z["subset"] == "all" and z["metric"] == "m_rank" and z["route"] == "all28"}
    keep = all(chosen[s,"t"]["value"] >= .6 and chosen[s,"t"]["lo"] > .5 for s in SUPPORTS)
    leak = all(chosen[s,"p-t"]["value"] >= .05 and chosen[s,"p-t"]["lo"] > 0 and
               chosen[s,"net"]["value"] > 0 for s in SUPPORTS)
    return dict(check_residual=keep, check_cross_window=leak,
                beats_absolute=leak and all(chosen[s,"p-t"]["value"]>abs(chosen[s,"rp-rt"]["value"])
                                            for s in SUPPORTS),
                rows=[chosen[s,t] for s,t in product(SUPPORTS, ("t","p-t","rp-rt","net"))])


def run(root, out):
    from .inc_isolate_input import index as masks
    require(__debug__ and out.parent == root/"summary" and not out.exists(), "fresh output, assertions on")
    pairs, baseline, ad, folds, proof = originals(root)
    summary = root/"summary"
    design = masks(root)
    for name in ("audit.json","inputs.jsonl"):
        path = summary/"isolate-input"/name
        proof[str(path)] = digest(path)
    for folder, size in (("gain",360), ("isolate",351)):
        meta = json.loads(read(summary/folder/"audit.json", proof))
        require(meta["manifest"] == X_MANIFEST and meta["source"] == str(root/"dataset") and
                meta["n"] == size and (folder!="isolate" or meta["effective"]), "source or dose "+folder)
    ids, data = index(list(audited(summary/"isolate","cases.csv",proof)),
                      audited(summary/"gain","cases.csv",proof), pairs, baseline)
    require(len(ids) == 351 and set(product(ids,SUPPORTS)) == {k for k,v in design.items() if v["eligible"]},
            "eligible cohort")
    for i,s in product(ids,SUPPORTS):
        require(data[s,"full",i,"visible","a"]["selection"] == set(design[i,s]["readable"]), "wrong U")
    tabs = aggregate(ids, data, baseline, ad, folds)
    decision = primary(tabs["main"])
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_isolate_stats","inc_isolate_input","inc_gain_stats","inc_natural","inc_photometry",
               "inc_cascade","inc_geom_fuse","inc_fuse_stats","inc_fuse","inc_account","config")
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv), inputs=proof, manifest=X_MANIFEST,
        n=len(ids), primary=decision, draws=DRAWS, seed=SEED, numpy=np.__version__,
        calibration=[dict(support=s, product=p, **v) for (s,p),v in sorted(folds.items())],
        modules={k:digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv":digest(out/(k+".csv")) for k in tabs},
        scope="Offline X diagnostic only. Label-derived exclusions. 00 = original N7, a = readout restricted, "
              "t/p = additionally isolate true/placebo windows, rt/rp = same permutations without isolation. "
              "Strict rank V>N, rank_tie V=N, D=V-N, C=(V+N)/2. m=Yes minus No log probability. "
              "f=z(m)+z(g16). Strict 10% gates and moments frozen on the original 340 normals of the other "
              "17 products, same support index. No refit. Paired product percentile 95% intervals, equal item "
              "weight. QS and tiny refer to V. Skip draws empty in a stratum. Event values are fractions. "
              "add/lost count event gains/losses from right to left. net=(p-t)-(rp-rt). ad-full subtracts "
              "native full events from AD on the same pair. dose counts exact equalities, no feature claim. "
              "Both supports separately must pass each all28 m_rank screen. Residual t>=.60 and lo>.50. "
              "Cross-window p-t>=.05, lo>0 and point net>0."))
    print(out, decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
