"""N8/S6. Paired responses to corner donors on X. CPU, no model calls.

Cells V and N are the next pair's two donors, P is the previous pair's
normal donor. The two recipient roles always index the original pair.
No truth labels or quality estimates are attached to the composites.
"""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_gain_stats as gain
from .config import EXP, YES, NO, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_natural import audited
from .inc_stats import bootstrap
from .runlog import write_json

CELLS = ("00", "V", "N", "P")
ROLES, SUPPORTS = gain.ROLES, gain.SUPPORTS
ROUTES = {**gain.ROUTES, "fixed28": "28"}
SIZES = {**gain.SIZES, "fixed28": (12, 16)}
DOSE = ("h7_l2", "h7_cos", "z_l2", "z_cos", "seam")
EDGES = {"V_N": (1, 2), "P_N": (3, 2), "V_P": (1, 3)}
DRAWS, SEED = 4000, 42


def cycle(pairs):
    grouped = defaultdict(list)
    for i in sorted(pairs):
        grouped[pairs[i]["product"], pairs[i]["camera"]].append(i)
    result = {}
    for ids in grouped.values():
        require(len(ids) == 4, "X camera size")
        for j, i in enumerate(ids):
            result[i] = ids[(j+1) % 4], ids[j-1]
    return result


def outside(root, pairs, proof):
    """Use the N6 guard and selector counts computed before these edits."""
    folder = root/"summary/outside"
    path = str(root/"dataset/data/MANIFEST.sha256")
    require(json.loads((folder/"audit.json").read_bytes())["inputs"][path] == X_MANIFEST, "N6 source")
    result = {}
    for z in audited(folder, "cases.csv", proof):
        if z["region"] != "corner":
            continue
        key = z["support"], z["pair_id"]
        p = pairs[key[1]]
        require(key not in result and all(z[k] == p[k] for k in ("product", "batch", "camera"))
                and int(z["clear"]) in (0, 1), "N6 key")
        result[key] = z
    require(set(result) == set(product(SUPPORTS, pairs)), "N6 coverage")
    return result


def index(rows, pairs, neighbors, n6):
    data, doses, seams, geometry = {}, {}, {}, {}
    tokens = {YES: "Yes", NO: "No"}
    for z in rows:
        key = tuple(z[k] for k in ("support", "route", "pair_id", "role", "cell"))
        s, a, i, role, cell = key
        require(s in SUPPORTS and a in ROUTES and i in pairs and role in ROLES and cell in CELLS
                and key not in data, f"unexpected/duplicate {key}")
        nxt, prev = neighbors[i]
        p = pairs[i]
        view = p[role]["view_id"]
        donor = {"00": view, "V": pairs[nxt]["visible"]["view_id"],
                 "N": pairs[nxt]["normal"]["view_id"], "P": pairs[prev]["normal"]["view_id"]}
        clear = all(int(n6[s, pid]["clear"]) for pid in (i, nxt))
        require(z["donor"] == donor[cell] and int(z["clear"]) == clear and z["view_id"] == view
                and z["support_view_id"] == p["support"][s] and z["question_id"] == view+"::binary"
                and all(z[k] == p[k] for k in ("product", "batch", "camera")), f"identity {key}")
        q, r = SIZES[a]
        require((int(z["rows_query"]), int(z["rows_ref"])) == (q, r)
                and 0 <= int(z["overlap"]) <= q and 0 <= int(z["corner_n"]) <= min(64, q)
                and (cell != "00" and a in ("all28", "global") or int(z["overlap"]) == q)
                and (q != 576 or int(z["corner_n"]) == 64), f"selection {key}")
        require(z["pred"] == tokens.get(int(z["first_token"]), "")
                and z["library"] == tokens.get(int(z["library_token"]), "")
                and all(z[k] in ("Yes", "No", "") for k in ("strict", "period"))
                and int(z["yes"]) == (z["pred"] == "Yes") and int(z["invalid"]) == (not z["pred"])
                and int(z["tie"]) in (0, 1)
                and int(z["changed_tie"]) == (z["first_token"] != z["library_token"]), f"answer {key}")
        dose = tuple(float(z[k]) for k in DOSE)
        require(np.isfinite(dose).all() and min(dose) >= 0 and max(dose[1], dose[3]) <= 2
                and dose[-1] <= 255 and (cell != "00" or not any(dose[:-1]))
                and doses.setdefault((s, a == "ad", view, cell), dose) == dose
                and seams.setdefault((view, cell), (dose[-1], z["changed"])) == (dose[-1], z["changed"])
                and 0 <= int(z["changed"]) <= 64 and (cell != "00" or int(z["changed"]) == 0), f"dose {key}")
        if a != "ad":
            g = float(z["g16"]), int(z["g4_n"])
            geom_key = (s, view, "00" if a == "fixed28" else cell)
            require(0 <= g[1] <= 4 and geometry.setdefault(geom_key, g) == g, f"geometry {key}")
            if a == "fixed28" or (a == "all28" and cell == "00"):
                side = "v" if role == "visible" else "n"
                require(int(z["corner_n"]) == int(n6[s, i][side+"_core_n"])
                        and g[1] == int(n6[s, i][side+"_g4_n"]), f"N6 selector {key}")
        data[key] = z
    require(len(data) == len(pairs)*len(SUPPORTS)*len(ROUTES)*len(ROLES)*len(CELLS), "missing cell")
    for s, i, role in product(SUPPORTS, pairs, ROLES):
        a, b = (data[s, route, i, role, "00"] for route in ("all28", "fixed28"))
        require(a["answer_sha256"] == b["answer_sha256"], "fixed28 original answer")
    return data


def metrics(data, ids, s, a, baseline, ad, folds):
    """Each matrix is pair x recipient role x donor cell, in CELLS order."""
    rows = [data[s, a, i, role, c] for i, role, c in product(ids, ROLES, CELLS)]

    def read(k, dtype=float):
        return np.array([z[k] for z in rows], dtype=dtype).reshape(len(ids), 2, 4)

    old = [baseline[s, i] for i in ids]
    g = None if a == "ad" else read("g16")
    scores, events = gain.signals(read("m"), g, "all28" if a == "fixed28" else a,
                                  [folds[s, z["product"]] for z in old])
    for k, x in scores.items():
        alias = "ad" if a == "ad" else "g16" if k == "g16" else k+ROUTES[a]
        require(np.array_equal(x[:, :, 0], [z["scores"][alias] for z in old]), f"00 drift {s} {a} {k}")
    if a == "ad":
        require(np.array_equal(read("pred", str)[:, :, 0], [ad[s, i] for i in ids]), "AD 00 first")
    for k in ("yes", "invalid", "tie", "changed_tie"):
        events[k] = read(k)
    for k in ("strict", "period", "library"):
        vals = read(k, str)
        events[k+"_yes"] = vals == "Yes"
        events[k+"_invalid"] = vals == ""
    out = {**scores, **{k: x.astype(float) for k, x in events.items()}}
    if a in ("all28", "global", "fixed28"):
        out.update(corner_n=read("corner_n"), g4_n=read("g4_n"), replaced=SIZES[a][0]-read("overlap"))
    if a in ("all28", "ad"):
        out.update({k: read(k) for k in DOSE})
    if a == "all28":
        out["changed"] = read("changed")
    return out


def matched(h7, seam):
    """A zero denominator never satisfies the H7 ratio condition."""
    v, n = h7[..., 1], h7[..., 2]
    ratio = np.divide(v, n, out=np.zeros_like(v, dtype=float), where=n > 0)
    return (.8 <= ratio) & (ratio <= 1.25) & (abs(seam[..., 1]-seam[..., 2]) <= 2)


def strata(old, donors, clear, outside12, match):
    def expand(mask):
        return np.broadcast_to(np.asarray(mask)[:, None], clear.shape)

    return dict(all=np.ones_like(clear), clear=clear, no_corner=clear & outside12,
                corner=clear & ~outside12, matched=clear & match,
                matched_no_corner=clear & outside12 & match,
                no_phone_battery=clear & expand([r["product"] != "phone_battery" for r in old]),
                no_qs=clear & expand([r["code"] != "QS" for r in old]),
                tiny=clear & expand([r["bin"] == "tiny" for r in old]),
                donor_no_qs=clear & expand([r["code"] != "QS" for r in donors]),
                donor_tiny=clear & expand([r["bin"] == "tiny" for r in donors]))


def weights(mask, group, camera, draws):
    """Each nonempty product-camera has unit mass. Draw whole products."""
    k = draws.shape[1]
    present, block = np.unique(np.column_stack((group, camera))[mask], axis=0, return_inverse=True)
    camera_n = np.bincount(present[:, 0], minlength=k)
    item_n = np.bincount(group[mask], minlength=k)
    counts = draws @ camera_n
    valid = counts > 0
    # Product x item gives the sum of the nonempty camera means for each product.
    mass = np.zeros((k, len(mask)))
    mass[group[mask], mask] = 1/np.bincount(block)[block]
    require(np.allclose(mass.sum(1), camera_n), "camera weighting")
    return mass, item_n, camera_n, draws[valid]/counts[valid, None]


def summarize(tabs, context, names, x, mask, groups, products):
    """x has one row per original pair and one column per metric and cell."""
    mass, item_n, camera_n, w = groups
    n, k = int(item_n.sum()), int((camera_n > 0).sum())
    header = dict(**context, n=n, products=k, cameras=int(camera_n.sum()),
                  insufficient=int(k < 10 or n < 60), draws=len(w)-1 if k >= 2 else 0)
    if not n:
        tabs["main"].extend(dict(**header, metric=name) for name in names)
        return
    # Form contrasts before weighting, including any all28 - full differences.
    delta = np.stack([x[..., a]-x[..., b] for a, b in EDGES.values()], axis=-1)

    def reduce_items(v):
        return (mass @ v.reshape(len(mask), -1)).reshape(len(products), *v.shape[1:])

    means = reduce_items(x)
    diff = reduce_items(delta)
    point = np.einsum("p,pmc->mc", w[0], means)
    absolute = np.einsum("p,pmc->mc", w[0], reduce_items(abs(delta)))
    up, down = (d.sum(0) for d in (delta[mask] > 0, delta[mask] < 0))
    values = (w @ diff.reshape(len(products), -1)).reshape(len(w), len(names), len(EDGES))
    if header["draws"]:
        lo, hi = np.quantile(values[1:], [.025, .975], axis=0)
    for j, name in enumerate(names):
        row = dict(**header, metric=name, **{"c"+c: float(v) for c, v in zip(CELLS, point[j])})
        for t, edge in enumerate(EDGES):
            key = "d"+edge
            row[key] = float(values[0, j, t])
            if header["draws"]:
                row[key+"_lo"], row[key+"_hi"] = float(lo[j, t]), float(hi[j, t])
            row[key+"_abs"] = float(absolute[j, t])
            row[key+"_up"], row[key+"_down"] = int(up[j, t]), int(down[j, t])
        row["products_up"] = int((diff[:, j, 0] > 1e-12).sum())
        row["products_down"] = int((diff[:, j, 0] < -1e-12).sum())
        tabs["main"].append(row)
        if (context["role"] not in ROLES or context["subset"] not in ("clear", "no_corner") or
                name not in ("m", "yes", "g16", "f", "gate_f", *DOSE)):
            continue
        for p, label in enumerate(products):
            result = dict(**context, product=label, n=int(item_n[p]), cameras=int(camera_n[p]), metric=name)
            if camera_n[p]:
                result.update({"d"+e: float(diff[p, j, t]/camera_n[p]) for t, e in enumerate(EDGES)})
                v = delta[mask & (mass[p] > 0), j, 0]
                result.update(up=int((v > 0).sum()), down=int((v < 0).sum()))
            tabs["product"].append(result)


def flips(tabs, context, values, mask):
    """Keep actual Yes/No/invalid transitions distinct from changes of a gate."""
    codes = (values["yes"]+2*values["invalid"]).astype(int)[mask]
    tie = values["tie"][mask] > 0
    for edge, (a, b) in EDGES.items():
        matrix = np.bincount(3*codes[:, b]+codes[:, a], minlength=9)
        labels = ("no", "yes", "invalid")
        counts = {u+"_to_"+v: int(matrix[i]) for i, (u, v) in enumerate(product(labels, repeat=2))}
        if "gate_f" in values:
            gate = values["gate_f"][mask]
            delta = gate[:, a]-gate[:, b]
            counts.update(gate_added=int((delta == 1).sum()), gate_removed=int((delta == -1).sum()),
                          gate_net=int(delta.sum()), gate_before=int(gate[:, b].sum()),
                          gate_after=int(gate[:, a].sum()))
        changes = codes[:, b] != codes[:, a]
        tabs["flips"].append(dict(**context, edge=edge, n=len(codes), changed=int(changes.sum()),
                                  changed_with_tie=int((changes & (tie[:, b] | tie[:, a])).sum()), **counts))


def cases(tabs, data, ids, old, neighbors, s, arrays, match):
    # Compact per-item scores join the accepted raw rows on (support, route,
    # pair_id, role, cell). Raw answers, witness digests and donors stay there.
    for j, role in enumerate(ROLES):
        for t, i in enumerate(ids):
            z = data[s, "all28", i, role, "00"]
            row = dict(support=s, pair_id=i, role=role, product=z["product"], camera=z["camera"],
                       batch=z["batch"], successor=neighbors[i][0], predecessor=neighbors[i][1],
                       code=old[t]["code"], bin=old[t]["bin"], clear=int(z["clear"]),
                       original_corner_n=int(z["corner_n"]), dose_match=int(match[t, j]),
                       matched=int(match[t, j] and int(z["clear"])))
            for c, cell in enumerate(CELLS[1:], 1):
                for k in ("h7_l2", "seam", "changed"):
                    row[k+"_"+cell] = arrays["all28"][k][t, j, c]
            for route, scores in arrays.items():
                if route not in ROUTES:
                    continue
                for name in ("m", "f", "gate_f", "yes", "g16"):
                    if name not in scores or (name == "g16" and route != "all28"):
                        continue
                    for cell, value in zip(CELLS, scores[name][t, j]):
                        row[f"{route}_{name}_{cell}"] = int(value) if name in ("gate_f", "yes") else value
            tabs["cases"].append(row)


def aggregate(data, pairs, neighbors, baseline, ad, folds):
    ids = sorted(pairs)
    products, group = np.unique([pairs[i]["product"] for i in ids], return_inverse=True)
    cams, camera = np.unique([pairs[i]["camera"] for i in ids], return_inverse=True)
    require(len(products) == 18 and len(cams) == 5 and (np.bincount(group) == 20).all(), "X balance")
    draws = bootstrap(len(products), DRAWS, SEED)
    tabs = defaultdict(list)
    for s in SUPPORTS:
        old = [baseline[s, i] for i in ids]
        donors = [baseline[s, neighbors[i][0]] for i in ids]
        arrays = {a: metrics(data, ids, s, a, baseline, ad, folds) for a in ROUTES}
        main = arrays["all28"]
        for ref in ("full", "fixed28"):
            arrays["all28-"+ref] = {k: main[k]-arrays[ref][k] for k in ("m", "yes", "f", "gate_f")}
        clear = np.array([int(data[s, "all28", i, "visible", "00"]["clear"]) for i in ids], bool)
        clear = np.repeat(clear[:, None], 2, axis=1)
        match = matched(main["h7_l2"], main["seam"])
        masks = strata(old, donors, clear, main["corner_n"][:, :, 0] == 0, match)
        cases(tabs, data, ids, old, neighbors, s, arrays, match)
        for j, role in enumerate((*ROLES, "D", "C")):
            def recipient(x):
                if j < 2:
                    return x[:, j]
                return x[:, 0]-x[:, 1] if role == "D" else (x[:, 0]+x[:, 1])/2

            for subset, both in masks.items():
                # Pair contrasts never subtract two separately filtered populations.
                mask = both[:, j] if j < 2 else both.all(1)
                groups = weights(mask, group, camera, draws)
                mass, item_n, camera_n, w = groups
                ok = match[:, j] if j < 2 else match.all(1)
                n = int(mask.sum())
                ctx = dict(support=s, role=role, subset=subset)
                dose_info = {}
                if j < 2:
                    v, normal = main["h7_l2"][mask, j, 1:3].T
                    dose_info = dict(zero_v=int((v == 0).sum()), zero_n=int((normal == 0).sum()),
                                     both_zero=int(((v == 0) & (normal == 0)).sum()))
                tabs["coverage"].append(dict(**ctx, n=n, products=int((item_n > 0).sum()), **dose_info,
                    cameras=int(camera_n.sum()), matched=int((ok & mask).sum()),
                    raw_rate=float(ok[mask].mean()) if n else "",
                    balanced_rate=float(w[0] @ (mass @ ok)) if n else ""))
                for a, scores in arrays.items():
                    key = dict(**ctx, route=a)
                    if j < 2:
                        values = {k: recipient(x) for k, x in scores.items()}
                        if a in ROUTES:
                            flips(tabs, key, values, mask)
                    else:
                        values = {k: recipient(x) for k, x in scores.items() if k in ("m", "g16", "f")}
                    x = np.stack(list(values.values()), axis=1)
                    summarize(tabs, key, list(values), x, mask, groups, products)
    return tabs


def primary(rows):
    # Report criteria separately. The reference is always the N donor.
    result = [z for z in rows if (
        z["subset"] == "no_corner" and z["route"] in ("fixed28", "all28")
        and z["role"] in ROLES and z["metric"] == "m") or (
        z["subset"] == "clear" and z["route"] in ("all28", "full", "all28-full")
        and z["role"] == "normal" and z["metric"] == "gate_f")]
    require(len(result) == 14 and all(z["n"] for z in result), "missing primary rows")
    return result


def run(root, out):
    require(__debug__ and out.parent == root/"summary" and not out.exists(), "need new output and assertions")
    pairs, baseline, ad, folds, proof = gain.originals(root)
    neighbors = cycle(pairs)
    n6 = outside(root, pairs, proof)
    folder = root/"summary/corner"
    source = json.loads((folder/"audit.json").read_bytes())
    require(source["manifest"] == X_MANIFEST and source["source"] == str(root/"dataset")
            and source["n"] == len(pairs) and source["h7_checks"] == 11520, "corner acceptance")
    dose = root/"summary/corner-input/audit.json"
    proof[str(dose)] = digest(dose)
    require(source["inputs"][str(dose)] == proof[str(dose)], "changed physical input audit")
    data = index(audited(folder, "cases.csv", proof), pairs, neighbors, n6)
    tabs = aggregate(data, pairs, neighbors, baseline, ad, folds)
    result = primary(tabs["main"])
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_corner_stats", "inc_gain_stats", "inc_natural", "inc_photometry", "inc_cascade",
               "inc_geom_fuse", "inc_fuse", "inc_stats", "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(
        command=shlex.join(sys.orig_argv), manifest=X_MANIFEST, inputs=proof,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs}, pairs=len(pairs),
        source_rows=len(data), counts={k: len(v) for k, v in tabs.items()}, primary=result,
        calibration=[dict(support=s, product=p, **v) for (s, p), v in sorted(folds.items())],
        draws=DRAWS, seed=SEED,
        scope="X binary responses only. 00 original. V/N are the next pair's visible/normal corners, "
              "P the previous normal, cyclic by pair_id in product-camera. Roles describe recipients. "
              "D = visible - normal and C = their mean on jointly eligible pairs. No composite truth.",
        filters="All subsets except all require N6 clear on recipient and successor pairs. "
                "no_corner and corner use zero vs any original all28 corner cells for this recipient. "
                "tiny and no_qs refer to original pair V, donor_* to successor V. "
                "matched requires Qwen H7 L2 V/N in [0.8,1.25] with positive N dose, and |seam V-N| <=2 "
                "on the same recipient, shared across routes. dose_match applies this dose criterion alone. "
                "Coverage rates for dose_match condition on the stated subset. "
                "zero_v/zero_n count zero H7 L2. Insufficient below 10 products or 60 observations.",
        readings="m = log P(Yes) - log P(No), f = z(m)+z(g16), gate_* strict > 10% cutoff on 340 "
                 "original normals of the other products per support. Fixed28 uses original all28 cells "
                 "and g16. all28-full and all28-fixed28 subtract per observation. replaced counts query "
                 "cells lost from 00. changed counts BF16 cells changed vs 00. "
                 "Qwen dose under all28 applies to all native routes. H7 covers corners, "
                 "z covers original 12. Seam is mean absolute RGB jump across eight inner boundaries.",
        stats="dV_N = V minus N, likewise P_N and V_P. _abs averages absolute within-item changes. "
              "up/down count raw increases/decreases, including 0 to 1 and 1 to 0 for events. "
              "flips tracks first responses and raw gate_f counts from right to left cell in the contrast name. "
              "Equal eligible recipients within camera, then equal nonempty product-cameras. "
              "Paired percentile 95% intervals redraw 18 products, omit empty samples, keep folds fixed. "
              "Products_up/down count V-N signs beyond 1e-12. Blank means no eligible estimate."))
    print(out, {k: len(v) for k, v in tabs.items()})
    for z in result:
        print(z["support"], z["role"], z["route"], z["metric"], z["n"],
              z["dV_N"], z["dV_N_lo"], z["dV_N_hi"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
