"""N7. Paired four-cell responses to a fixed contrast change on X (CPU).

The first digit refers to the query. Only 00 has the original images. V/N are
original item strata throughout. No correctness labels are assigned to edits.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import EXP, YES, NO, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_natural import audited, obtain
from .inc_stats import bootstrap
from .runlog import write_json

CELLS = ("00", "10", "01", "11")
ROLES = ("visible", "normal")
SUPPORTS = ("R1", "R2")
ROUTES = {"all28": "28", "global": "88", "full": "full", "ad": "ad"}
SIZES = {"all28": (12, 16), "global": (72, 16), "full": (576, 576), "ad": (576, 576)}
EDGES = ((0, 1), (0, 2), (0, 3), (3, 1), (3, 2))
DRAWS, SEED = 4000, 42


def originals(root):
    """Recover both supports and X normal-only leave-product-out calibration."""
    rows, folds, proof = obtain(root, root)
    baseline = {(r["support"], r["pair_id"]): r for r in rows}
    pairs = {z["pair_id"]: z for z in map(json.loads, (root/"dataset/data/pairs.jsonl").read_bytes().splitlines())}
    require(set(baseline) == set(product(SUPPORTS, pairs)), "missing original")
    counts = Counter((p["product"], p["batch"], p["camera"]) for p in pairs.values())
    require(len(counts) == 180 and set(counts.values()) == {2}, "unbalanced X")

    # inc_natural carries R1 only for AD. Verify that overlap and add R2.
    folder = root/"summary/source-swap"
    require(json.loads((folder/"audit.json").read_bytes())["manifest"] == X_MANIFEST, "AD source")
    ad = {}
    for z in audited(folder, "cases.csv", proof):
        if z["arm"] not in ("ad.r1", "ad.00"):
            continue
        s = "R1" if z["arm"] == "ad.r1" else "R2"
        i = z["pair_id"]
        require((s, i) not in ad and pairs[i]["support"][s] == z["donor"], "AD donor")
        scores = baseline[s, i]["scores"]
        m = (float(z["v"]), float(z["n"]))
        require(scores.setdefault("ad", m) == m, "AD endpoint")
        ad[s, i] = (z["V_binary_pred"], z["N_binary_pred"])
    require(ad.keys() == baseline.keys(), "AD coverage")
    return pairs, baseline, ad, folds, proof


def index(rows, pairs):
    """Require one observation per physical item, route, support and cell."""
    data, geometry = {}, {}
    for z in rows:
        s, a, i, role, c = (z[k] for k in ("support", "route", "pair_id", "role", "cell"))
        key = s, a, i, role, c
        require(s in SUPPORTS and a in ROUTES and role in ROLES and c in CELLS and
                i in pairs and key not in data, f"unexpected/duplicate {key}")
        p = pairs[i]
        view = p[role]["view_id"]
        require(z["support_view_id"] == p["support"][s] and z["view_id"] == view and
                z["question_id"] == view+"::binary" and
                all(z[k] == p[k] for k in ("product", "batch", "camera")), f"identity {key}")
        require((int(z["rows_query"]), int(z["rows_ref"])) == SIZES[a] and
                0 <= int(z["overlap"]) <= SIZES[a][0] and
                (c != "00" or int(z["overlap"]) == SIZES[a][0]), f"selection {key}")
        tokens = {YES: "Yes", NO: "No"}
        require(z["pred"] == tokens.get(int(z["first_token"]), "") and
                z["library"] == tokens.get(int(z["library_token"]), "") and
                z["strict"] in ("Yes", "No", "") and z["period"] in ("Yes", "No", "") and
                int(z["yes"]) == (z["pred"] == "Yes") and int(z["invalid"]) == (not z["pred"]) and
                int(z["tie"]) in (0, 1) and
                int(z["changed_tie"]) == (z["first_token"] != z["library_token"]), f"reading {key}")
        if a != "ad":
            g = float(z["g16"])
            require(geometry.setdefault((s, i, role, c), g) == g, f"geometry differs {key}")
        data[key] = z
    expected = len(pairs)*len(SUPPORTS)*len(ROUTES)*len(ROLES)*len(CELLS)
    require(len(data) == expected, "incomplete four-cell block")
    return data


def signals(m, g, route, params):
    """Pair x V/N x cell. Each fold is frozen across all edits and draws."""
    require(np.isfinite(m).all(), "invalid margin")
    if route == "ad":
        return {"m": m}, {}
    require(np.isfinite(g).all(), "invalid geometry")
    tag = ROUTES[route]
    aliases = {"m": "m"+tag, "g16": "g16", "f": "f"+tag}
    stats = [p["stats"][aliases["f"]] for p in params]
    mean, sd = (np.array([z[k] for z in stats])[:, None, None, :] for k in ("mean", "sd"))
    f = ((np.stack([m, g], axis=-1)-mean)/sd).sum(-1)
    require(np.isfinite(f).all(), "invalid fusion")
    scores = dict(m=m, g16=g, f=f)
    gates = {}
    for k, alias in aliases.items():
        cut = np.array([p["cuts"][alias] for p in params])[:, None, None]
        gates["gate_"+k] = scores[k] > cut
    return scores, gates


def metrics(data, ids, s, a, baseline, ad, folds):
    rows = [data[s, a, i, role, c] for i, role, c in product(ids, ROLES, CELLS)]

    def read(name, dtype=float):
        return np.array([z[name] for z in rows], dtype=dtype).reshape(len(ids), 2, 4)

    old = [baseline[s, i] for i in ids]
    g = None if a == "ad" else read("g16")
    scores, events = signals(read("m"), g, a, [folds[s, r["product"]] for r in old])
    for k, values in scores.items():
        alias = "ad" if a == "ad" else "g16" if k == "g16" else k+ROUTES[a]
        require(np.array_equal(values[:, :, 0], [r["scores"][alias] for r in old]),
                f"00 drift {s} {a} {k}")
    if a == "ad":
        require(np.array_equal(read("pred", str)[:, :, 0], [ad[s, i] for i in ids]), "AD 00 first")
    for k in ("yes", "invalid", "tie", "changed_tie"):
        events[k] = read(k)
    for k in ("strict", "period", "library"):
        values = read(k, str)
        events[k+"_yes"] = values == "Yes"
        events[k+"_invalid"] = values == ""
    vectors = {}
    binary = set()
    for k, values in {**scores, **events, "overlap": read("overlap")}.items():
        for j, side in enumerate(("V", "N")):
            name = side+"_"+k
            vectors[name] = values[:, j].astype(float)
            if k in events:
                binary.add(name)
        if k in scores:
            v, n = values[:, 0], values[:, 1]
            vectors[k+"_D"] = v-n
            vectors[k+"_C"] = (v+n)/2
            vectors[k+"_rank"] = (v > n).astype(float)
            vectors[k+"_rank_tie"] = (v == n).astype(float)
            binary.update((k+"_rank", k+"_rank_tie"))
    return vectors, binary, scores


def interaction(x):
    return ((x[..., 1]-x[..., 0]) + (x[..., 2]-x[..., 3]))/2


def auc(x):
    """All V by all N inside one product or one product-camera."""
    d = x[:, None, 0, :] - x[None, :, 1, :]
    return (1+np.sign(d).mean((0, 1)))/2


def summary(x, weights=None, scale=1):
    """Use product totals for event draws, so an exactly zero contrast stays zero."""
    cols = {"I": interaction(x)}
    for i, j in EDGES:
        cols["d"+CELLS[j]+"_"+CELLS[i]] = x[:, j]-x[:, i]
    result = {"c"+c: float(z) for c, z in zip(CELLS, x.mean(0)/scale)}
    values = np.column_stack(list(cols.values()))
    result.update({k: float(v) for k, v in zip(cols, values.mean(0)/scale)})
    if weights is not None:
        lo, hi = np.quantile((weights @ values)/(len(x)*scale), [.025, .975], axis=0)
        for k, lower, upper in zip(cols, lo, hi):
            result[k+"_lo"], result[k+"_hi"] = float(lower), float(upper)
        result.update(products_up=int((cols["I"] > 1e-12).sum()),
                      products_down=int((cols["I"] < -1e-12).sum()))
    return result


def transitions(x):
    for i, j in EDGES:
        a, b = x[:, i], x[:, j]
        yield dict(reference=CELLS[i], cell=CELLS[j], n=len(x),
                   zero_to_one=int(((a == 0) & (b == 1)).sum()),
                   one_to_zero=int(((a == 1) & (b == 0)).sum()),
                   both_one=int(((a == 1) & (b == 1)).sum()),
                   both_zero=int(((a == 0) & (b == 0)).sum()))


def aggregate(data, pairs, baseline, ad, folds):
    ids = sorted(pairs)
    names, groups = np.unique([pairs[i]["product"] for i in ids], return_inverse=True)
    cameras = np.array([pairs[i]["camera"] for i in ids])
    require(len(names) == 18 and np.all(np.bincount(groups) == 20), "product balance")
    weights = bootstrap(len(names), DRAWS, SEED)[1:]
    tabs = defaultdict(list)
    for s, a in product(SUPPORTS, ROUTES):
        vectors, binary, scores = metrics(data, ids, s, a, baseline, ad, folds)
        context = dict(support=s, route=a)
        # Retain the signed contribution of each original item, including
        # unchanged responses. The source cases.csv carries the raw tokens.
        cases = [dict(**context, product=pairs[i]["product"], camera=pairs[i]["camera"],
                      batch=pairs[i]["batch"], pair_id=i, support_view_id=pairs[i]["support"][s],
                      view_v=pairs[i]["visible"]["view_id"], view_n=pairs[i]["normal"]["view_id"])
                 for i in ids]
        for name, x in vectors.items():
            for r, vals, effect in zip(cases, x, interaction(x), strict=True):
                for c, val in zip(CELLS, vals):
                    r[name+"_"+c] = val
                r[name+"_I"] = effect
            if name in binary:
                tabs["transitions"].extend(dict(**context, metric=name, product="all", **z)
                                           for z in transitions(x))
        tabs["cases"].extend(cases)

        # Average all V x N comparisons within the product, or within
        # each of its five cameras first. Ties get half credit in AUC.
        grouped = defaultdict(list)
        units = {}
        for j, p in enumerate(names):
            mask = groups == j
            cams = np.unique(cameras[mask])
            require(len(cams) == 5, "camera coverage")
            block = {k: x[mask] for k, x in vectors.items()}
            for k, x in scores.items():
                block[k+"_within_auc"] = auc(x[mask])[None, :]
                block[k+"_camera_auc"] = np.stack([auc(x[mask & (cameras == c)]) for c in cams])
            for name, x in block.items():
                require(units.setdefault(name, len(x)) == len(x), "different product denominators")
                grouped[name].append(x.sum(0))
                tabs["product"].append(dict(**context, metric=name, product=p, pairs=int(mask.sum()),
                                            **summary(x)))
                if name in binary:
                    tabs["transitions"].extend(dict(**context, metric=name, product=p, **z)
                                               for z in transitions(x))
        for name, block in grouped.items():
            tabs["main"].append(dict(**context, metric=name, pairs=len(ids),
                                     **summary(np.array(block), weights, units[name])))
    return tabs


def primary(main):
    rows = {z["support"]: z for z in main if z["route"] == "all28" and z["metric"] == "N_gate_f"}
    require(rows.keys() == set(SUPPORTS), "missing primary")
    if all(z["I"] >= .02 and z["I_lo"] > 0 for z in rows.values()):
        decision = "prioritize"
    elif all(z["I_hi"] < .02 for z in rows.values()):
        decision = "lower_priority_at_this_dose"
    else:
        decision = "unresolved"
    return dict(rows=rows, decision=decision)


def run(root, out):
    require(__debug__, "upstream endpoint checks require assertions")
    require(not out.exists() and out.parent.is_dir(), "need new output directory")
    pairs, baseline, ad, folds, proof = originals(root)
    folder = root/"summary/gain"
    dose = root/"summary/gain-input/audit.json"
    proof[str(dose)] = digest(dose)
    cert = json.loads(dose.read_bytes())
    require(cert["manifest"] == X_MANIFEST and cert["gate"] and cert["gain"] == .9, "unverified dose")
    source = json.loads((folder/"audit.json").read_bytes())
    require(source["manifest"] == X_MANIFEST and source["n"] == len(pairs) and
            source["inputs"][str(dose)] == proof[str(dose)], "gain source")
    data = index(audited(folder, "cases.csv", proof), pairs)
    tabs = aggregate(data, pairs, baseline, ad, folds)
    result = primary(tabs["main"])
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_gain_stats", "inc_natural", "inc_photometry", "inc_cascade", "inc_geom_fuse",
               "inc_fuse", "inc_stats", "inc_account", "config")
    write_json(out/"audit.json", dict(
        command=shlex.join(sys.orig_argv), manifest=X_MANIFEST, inputs=proof,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs}, pairs=len(pairs),
        source_rows=len(data), counts={k: len(v) for k, v in tabs.items()},
        primary=result, calibration=[dict(support=s, product=p, **v) for (s,p),v in sorted(folds.items())],
        draws=DRAWS, seed=SEED,
        scope="X discovery only. V and N refer to original items. c00 is the unchanged baseline. "
              "Other cells measure responses to original questions. First digit = query, second = support. "
              "I=(c10+c01-c00-c11)/2. d10_00=c10-c00, etc. Event units are fractions. "
              "m = Yes minus No log probability. f = z(m)+z(g16). gate_* = strict > 10% cutoff "
              "from the 340 original normals in the other 17 products with the same support index. "
              "D=V-N, C=(V+N)/2. rank uses strict V>N. AUC splits ties, equal product weights, "
              "camera_auc averages cameras equally inside each product. overlap counts query cells shared "
              "with 00. Paired percentile 95% intervals resample products only, fixing supports and folds. "
              "Primary all28 N_gate_f requires both I>=0.02 and both lower bounds >0 to prioritize, "
              "both upper bounds <0.02 to lower priority at this dose."))
    print(out, json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
