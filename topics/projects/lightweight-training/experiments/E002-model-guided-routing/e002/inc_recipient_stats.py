"""C1. Paired evidence for sharing directions across receivers on the exposed X pairs."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import EXP, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import read, require, sha
from .inc_fuse_stats import SUPPORTS, bootstrap
from .inc_restore_input import X_GRAPH
from .runlog import write_json

MODELS = ("ad", "qwen")
REGIONS = ("t", "p")
ARMS = ("x", "r", "h", "v", "f", "b", "d", "n")
PRIMARY = ("w", "f", "b")
CONTROLS = (*PRIMARY, "d", "n", "h", "v")
COMPARISONS = (("r", "x"), *(("r", z) for z in CONTROLS), ("w", "f"),
               *((z, "x") for z in CONTROLS), *((z, "d") for z in CONTROLS if z != "d"))
TERMS = ("T", "P", "E")
FLAGS = tuple(f"{side}_{k}" for k in ("yes", "invalid", "tie", "changed_tie") for side in ("V", "N"))
CROSS = ("rank", "V_yes", "N_yes", "yes_sep")
DRAWS, SEED = 4000, 42


def index(rows):
    """A single physical pair and window budget across all 64 conditions."""
    pairs, data = {}, {}
    for row in rows:
        key = i, m, s, region, arm = tuple(row[k] for k in ("pair_id", "model", "support", "region", "arm"))
        require(None not in row and None not in row.values() and i and m in MODELS and s in SUPPORTS
                and region in REGIONS and arm in ARMS and key not in data, f"case key {key}")
        pair = {k: row[k] for k in ("product", "camera", "batch", "bin", "code")}
        nt, nu = int(row["n_t"]), int(row["n_u"])
        require(all(pair.values()) and 1 <= nt <= 12 and nu == 576-32*nt, f"identity or budget {key}")
        pair.update(n_t=nt, n_u=nu)
        require(pairs.setdefault(i, pair) == pair, f"pair drift {key}")
        require(all(str(row[k]) in ("0", "1") for k in FLAGS), f"flag {key}")
        values = (float(row["v"]), float(row["n"]), *(int(row[k]) for k in FLAGS))
        for side in (0, 1):
            margin, yes, invalid, tie, changed = values[side::2]
            require(math.isfinite(margin) and yes+invalid <= 1 and changed <= tie, f"answer {key}")
        data[key] = values
    require(pairs and len(data) == len(pairs)*len(MODELS)*len(SUPPORTS)*len(REGIONS)*len(ARMS),
            "incomplete crossing")
    return pairs, data


def metrics(data, ids, m, s):
    """Pair x region x physical arm. Compute nonlinear endpoints before averaging h and v."""
    values = np.array([[[data[i, m, s, region, arm] for arm in ARMS] for region in REGIONS] for i in ids])
    v, n = values[..., 0], values[..., 1]
    x = {k: values[..., j] for j, k in enumerate(FLAGS, 2)}
    x.update(V_m=v, N_m=n, D=v-n, C=(v+n)/2, rank=(v > n).astype(float), rank_tie=(v == n).astype(float),
             yes_sep=x["V_yes"]-x["N_yes"], N_correct=1-x["N_yes"]-x["N_invalid"])
    return x


def effects(values):
    """Both raw arms and paired contrasts. Each result has columns T, P, T-P."""
    raw = {a: values[..., j] for j, a in enumerate(ARMS)}
    raw["w"] = (raw["h"]+raw["v"])/2
    contrasts = {f"{y}-{a}": raw[y]-raw[a] for y, a in COMPARISONS}
    return {k: np.column_stack((x, x[:, 0]-x[:, 1])) for k, x in {**raw, **contrasts}.items()}


def detail(tabs, pairs, ids, m, s, x, subsets):
    """Transitions always count actual first answers, never a synthetic w prediction."""
    for j, region in enumerate(REGIONS):
        for name, mask in subsets.items():
            head = dict(stratum=name, model=m, support=s, region=region, n=int(mask.sum()))
            for b, arm in enumerate(ARMS):
                totals = {k: int(x[k][mask, j, b].sum()) for k in (*FLAGS, "N_correct", "rank", "rank_tie")}
                tabs["answers"].append(dict(head, arm=arm, **totals))
            for y, a in COMPARISONS:
                if "w" in (y, a):
                    continue
                for k in ("rank", "V_yes", "N_correct", "N_yes", "V_invalid", "N_invalid"):
                    before = x[k][mask, j, ARMS.index(a)]
                    after = x[k][mask, j, ARMS.index(y)]
                    tabs["changes"].append(dict(head, contrast=y+"-"+a, metric=k, reference=a, arm=y,
                        before=int(before.sum()), after=int(after.sum()), added=int((after > before).sum()),
                        lost=int((after < before).sum())))
    block = {k: effects(values) for k, values in x.items()}
    for contrast in block["rank"]:
        fields = {term+"_"+k: cols[contrast][:, j] for j, term in enumerate(TERMS) for k, cols in block.items()}
        for b, i in enumerate(ids):
            tabs["examples"].append(dict(pair_id=i, **pairs[i], model=m, support=s, contrast=contrast,
                                         **{k: v[b] for k, v in fields.items()}))
    return block


def contrasts(tabs, pairs, ids, data, subsets):
    cols = {}
    for s in SUPPORTS:
        models = {m: detail(tabs, pairs, ids, m, s, metrics(data, ids, m, s), subsets) for m in MODELS}
        # Subtract on the original pairs before aggregating or drawing any intervals.
        models["ad-qwen"] = {k: {c: z-models["qwen"][k][c] for c, z in models["ad"][k].items()}
                             for k in CROSS}
        for m, block in models.items():
            for k, terms in block.items():
                for c, values in terms.items():
                    for j, term in enumerate(TERMS):
                        cols[m, s, c, term, k] = values[:, j]
    return list(cols), np.column_stack(list(cols.values()))


def estimates(tabs, labels, values, groups, products, weights, name, mask):
    """Draw zero contains each product once. Use the same draws in all strata."""
    size = np.bincount(groups[mask], minlength=len(products))
    sums = np.zeros((len(products), len(labels)))
    np.add.at(sums, groups[mask], values[mask])
    den = size
    if name == "product_equal":
        sums /= np.maximum(size[:, None], 1)
        den = (size > 0).astype(int)
    counts = weights @ den
    used = counts > 0
    require(used[0] and used.sum() >= 2, f"empty draws for {name}")
    w = weights[used].astype(float)
    n = int(size.sum())
    info = dict(n=n, products=int((size > 0).sum()), draws=len(w)-1)
    for start in range(0, len(labels), 128):
        draws = (w @ sums[:, start:start+128])/counts[used, None]
        lo, hi = np.quantile(draws[1:], [.025, .975], axis=0)
        for j, (m, s, c, term, k) in enumerate(labels[start:start+128]):
            head = dict(stratum=name, model=m, support=s, contrast=c, term=term, metric=k)
            tabs["main"].append(dict(head, **info, value=float(draws[0, j]), lo=float(lo[j]), hi=float(hi[j])))
            if name == "all" and k in (*CROSS, "D", "C", "V_m", "N_m"):
                totals = sums[:, start+j]
                total = totals.sum()
                for p, label in enumerate(products):
                    other = n-size[p]
                    tabs["product"].append(dict(head, product=label, n=size[p], value=totals[p]/size[p],
                        omitted_n=other, omitted_value=(total-totals[p])/other))


def decisions(main):
    """Separate evidence of loss, bounded loss, and model differences for each comparison."""
    cells = {(z["model"], z["contrast"], z["term"], z["metric"], z["support"]): z
             for z in main if z["stratum"] == "all" and "-" in z["contrast"]}
    results = defaultdict(list)
    for m in MODELS:
        passed = {}

        def both(c, field, term="E", metric="rank"):
            return [cells[m, c, term, metric, s][field] for s in SUPPORTS]

        for y, a in COMPARISONS:
            c = y+"-"+a
            checks = dict(E_rank_size=min(both(c, "value")) >= .05,
                          E_rank_lower=min(both(c, "lo")) > 0,
                          T_rank_lower=min(both(c, "lo", "T")) > 0,
                          T_D_lower=min(both(c, "lo", "T", "D")) > 0)
            passed[c] = all(checks.values())
            results["decision"].append(dict(model=m, contrast=c, spatial_primary=y == "r" and a in PRIMARY,
                                             **checks, passed=passed[c]))
        for z in CONTROLS:
            checks = dict(E_rank_upper=max(both("r-"+z, "hi")) < .05,
                          T_rank_upper=max(both("r-"+z, "hi", "T")) < .05,
                          over_x_lower=min(both(z+"-x", "lo")) > 0)
            # A blind control has no comparison with itself. Its own substitution
            # screen needs only bounded loss and evidence against closure.
            over_d = min(both(z+"-d", "value")) > 0 if z != "d" else None
            candidate = all(checks.values()) and (z == "d" or over_d)
            results["substitute"].append(dict(model=m, arm=z, **checks, over_d_positive=over_d,
                candidate=candidate, d_insufficient=passed["r-d"],
                specific_direction=z not in ("d", "n") and candidate and passed["r-d"]))
    for (m, c, term, k, s), row in cells.items():
        if m != "ad-qwen" or s != SUPPORTS[0]:
            continue
        other = cells[m, c, term, k, SUPPORTS[1]]
        results["model_diff"].append(dict(contrast=c, term=term, metric=k,
            ad_higher=min(row["lo"], other["lo"]) > 0, qwen_higher=max(row["hi"], other["hi"]) < 0))
    return {key: [{k: int(v) if isinstance(v, bool) else v for k, v in z.items()} for z in rows]
            for key, rows in results.items()}


def summarize(pairs, data, draws=DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = bootstrap(len(products), draws, SEED)
    subsets = dict(all=np.ones(len(ids), bool), tiny=np.array([pairs[i]["bin"] == "tiny" for i in ids]),
                   QS=np.array([pairs[i]["code"] == "QS" for i in ids]))
    subsets = {k: v for k, v in subsets.items() if v.any()}
    tabs = defaultdict(list)
    labels, values = contrasts(tabs, pairs, ids, data, subsets)
    require(np.isfinite(values).all(), "nonfinite contrast")
    for name, mask in dict(subsets, product_equal=subsets["all"]).items():
        estimates(tabs, labels, values, groups, products, weights, name, mask)
    tabs.update(decisions(tabs["main"]))
    return tabs


def run(root, out):
    require(__debug__ and out == root/"summary/recipient-stats" and not out.exists(), "fresh C1 output only")
    folder = root/"summary/recipient"
    proof = {}
    meta = json.loads(read(folder/"audit.json", proof))
    raw = read(folder/"cases.csv", proof)
    require(meta["manifest"] == X_MANIFEST and meta["n"] == X_GRAPH["pairs"] and
            meta.get("stage", "recipient01") == "recipient01" and meta.get("root", str(root)) == str(root) and
            sha(raw) == meta["sha"]["cases.csv"], "C1 source audit")
    reader = csv.DictReader(raw.decode().splitlines(), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate header")
    pairs, data = index(reader)
    require(len(pairs) == meta["n"] and len({p["product"] for p in pairs.values()}) == X_GRAPH["products"],
            "X coverage")
    tabs = summarize(pairs, data, draws=DRAWS)
    require(all(digest(p) == h for p, h in proof.items()), "input changed")
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_recipient_stats", "inc_restore_input", "inc_cascade", "inc_fuse", "inc_fuse_stats",
               "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), inputs=proof,
        manifest=X_MANIFEST, n=len(pairs), draws=DRAWS, seed=SEED, numpy=np.__version__,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs},
        decision=tabs["decision"], substitute=tabs["substitute"],
        scope="C1 exploratory diagnostic on the same exposed X pairs as S9. Label-derived masks. "
              "All U, 576 support rows, no comparison rows. Neither a new replication nor compression.",
        inference="Pair-weighted percentile 95% intervals. Resample sorted products with replacement, "
                  "redrawing samples with fewer than two distinct products. Use identical draws across "
                  "all quantities and omit empty subset draws. Tiny and QS condition on V. product_equal "
                  "weights product means equally. Product omitted_value drops a whole product.",
        effects="Raw arm or y-a, recorded per pair in examples. T and P are direct terms and E=T-P. "
                "r-x has T=rt-t and P=rp-p from S9. D=V_m-N_m, C=(V_m+N_m)/2, rank is strict D>0. "
                "yes_sep=V_yes-N_yes. Rates are fractions. w averages h,v after scoring each endpoint. "
                "ad-qwen uses paired differences on rank, V_yes, N_yes and yes_sep only.",
        trace="Answers and changes count physical arms. Changes go from reference a to arm y. "
              "V_yes and N_correct count correct answers. N_yes counts false alarms. Invalid answers "
              "are wrong. Ties remain in denominators. For w inspect h and v separately.",
        gates="Within model each contrast requires both supports E rank >=.05 and lower >0, T rank and "
              "T D lower >0. Only r-w, r-f and r-b are the primary spatial screens. For substitution "
              "require both supports r-z E and T rank upper <.05 and z-x E rank lower >0. Except for "
              "d itself also require z-d E rank positive points. Specific direction is limited to "
              "w/f/b/h/v candidates with r-d passing the loss screen. Check norm-only n separately. "
              "Model differences require both intervals to exclude zero "
              "in the same direction. Gates use all pairs only, with no multiplicity adjustment."))
    print(out, {k: len(v) for k, v in tabs.items()}, [z for z in tabs["decision"] if z["spatial_primary"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
