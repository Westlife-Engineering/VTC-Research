"""S10. Does U still matter with the direct rows restored? Offline paired X screen."""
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
from .inc_fuse_stats import bootstrap
from .inc_restore_input import SUPPORTS, X_GRAPH
from .runlog import write_json

MODELS, ROUTES, ARMS = ("qwen", "ad"), ("u", "d", "k"), ("a", "t", "p", "rt", "rp")
SIDES = ("V", "N")
FLAGS = tuple(f"{s}_{k}" for k in ("yes", "invalid", "tie", "changed_tie") for s in SIDES)
IDENTITY = ("product", "camera", "batch", "code", "bin")
DIRECT = (("rt", "t"), ("rp", "p"))
DRAWS, SEED = 4000, 42


def index(rows):
    """Identify cases by key, checking both orientations and the common readout budgets."""
    pairs, windows, lengths, data = {}, {}, {}, {}
    base, fixed, empty = {}, {}, {}
    for z in rows:
        i, j, s, m, r, a = (z[k] for k in ("pair_id", "peer", "support", "model", "route", "arm"))
        key = (i, j), s, m, r, a
        require(None not in z and None not in z.values() and i and i != j and s in SUPPORTS and
                m in MODELS and r in ROUTES and a in ARMS and key not in data, f"case key {key}")
        nt, np_ = int(z["n_t"]), int(z["n_p"])
        info = {k: z[k] for k in IDENTITY}
        require(all(info.values()) and pairs.setdefault(i, info) == info and
                1 <= nt <= 12 and 1 <= np_ <= 12 and (j or nt == np_) and
                windows.setdefault((i, j), (nt, np_)) == (nt, np_), f"pair or windows {key}")
        require(all(str(z[k]) in ("0", "1") for k in FLAGS), f"flag {key}")
        scores = (float(z["v"]), float(z["n"]), *(int(z[k]) for k in FLAGS))
        require(all(math.isfinite(x) for x in scores), f"nonfinite {key}")
        if r != "u" and a == "a":
            require(base.setdefault((i, s, m, r), scores) == scores, f"original drift {key}")
        for b, side in enumerate(SIDES):
            response = scores[b::2]
            _, yes, invalid, tie, changed = response
            require(yes + invalid <= 1 and changed <= tie, f"answer {key}")
            q = tuple(int(z[side+"_"+k]) for k in "utp")
            require(lengths.setdefault(((i, j), s, r, side), q) == q, f"budget drift {key}")
            if r == "k":
                require(min(q) >= 0 and sum(q) == 12 and fixed.setdefault((i, s, side), q[1]) == q[1],
                        f"selection drift {key}")
                if not q[0]:
                    h = (i, s, m, side)
                    require(empty.setdefault(h, response) == response, f"zero U drift {key}")
            else:
                direct = (16*nt, 16*np_) if r == "d" else (0, 0)
                require(q == (576-16*(nt+np_), *direct), f"budget {key}")
        data[key] = scores
    require(all((i, "") in windows for i in pairs) and
            len(data) == len(windows)*len(SUPPORTS)*len(MODELS)*len(ROUTES)*len(ARMS), "incomplete grid")
    for (i, j), (nt, np_) in windows.items():
        if j:
            require(windows.get((j, i)) == (np_, nt) and windows[i, ""][0] == nt and
                    all(pairs[i][k] == pairs[j][k] for k in ("product", "camera")), "reciprocal edge")
    return pairs, windows, lengths, data


def inventory(pairs, windows):
    edges = [(i, j) for i, j in windows if j and i < j]
    equal = [(i, j) for i, j in edges if windows[i, j][0] == windows[i, j][1]]
    return dict(pairs=len(pairs), covered=len({p for edge in edges for p in edge}), edges=len(edges),
                groups=len({(pairs[i]["product"], pairs[i]["camera"]) for i, _ in edges}),
                products=len({pairs[i]["product"] for i, _ in edges}), equal_edges=len(equal),
                equal_covered=len({p for edge in equal for p in edge}),
                equal_products=len({pairs[i]["product"] for i, _ in equal}))


def metrics(data, keys, s, m, r):
    values = np.array([[data[key, s, m, r, a] for a in ARMS] for key in keys])
    v, n = values[:, :, 0], values[:, :, 1]
    x = {k: values[:, :, b] for b, k in enumerate(FLAGS, 2)}
    x.update(rank=(v > n).astype(float), rank_tie=(v == n).astype(float), D=v-n, C=(v+n)/2,
             yes_sep=x["V_yes"]-x["N_yes"], N_correct=1-x["N_yes"]-x["N_invalid"])
    return x


def effects(x):
    cols = dict(zip(ARMS, x.T, strict=True))
    for a in ARMS[1:]:
        cols[a+"-a"] = cols[a]-cols["a"]
    for b, a in DIRECT:
        cols[b+"-"+a] = cols[b]-cols[a]
    cols["E"] = cols["rt-t"]-cols["rp-p"]
    return cols


def detail(tabs, keys, pairs, windows, x, **head):
    """Raw directed observations for tracing rescues, errors, ceiling effects and reversals."""
    for j, a in enumerate(ARMS):
        tabs["answers"].append(dict(head, arm=a, directions=len(keys),
            **{k: int(x[k][:, j].sum()) for k in (*FLAGS, "N_correct", "rank", "rank_tie")}))
    for ref, a in [("a", c) for c in ARMS[1:]] + list(DIRECT):
        for metric in ("rank", "V_yes", "N_correct", "N_yes", "V_invalid", "N_invalid"):
            before, after = x[metric][:, ARMS.index(ref)], x[metric][:, ARMS.index(a)]
            tabs["changes"].append(dict(head, metric=metric, reference=ref, arm=a, directions=len(keys),
                before=int(before.sum()), after=int(after.sum()), added=int((after > before).sum()),
                lost=int((after < before).sum())))
    cols = {k+"_"+t: v for k in ("rank", "D", "yes_sep", "V_yes", "N_yes")
            for t, v in effects(x[k]).items() if t in ("a", "rt-t", "rp-p", "E")}
    for b, (i, j) in enumerate(keys):
        nt, np_ = windows[i, j]
        tabs["examples"].append(dict(head, pair_id=i, peer=j, **pairs[i], n_t=nt, n_p=np_,
                                     **{k: v[b] for k, v in cols.items()}))


def contrasts(tabs, keys, pairs, windows, lengths, data, method):
    """Keep every paired difference on its original direction until edge aggregation."""
    cols = {}
    for s in SUPPORTS:
        for r, side in product(ROUTES, SIDES):
            q = np.array([lengths[key, s, r, side] for key in keys])
            for name, values in zip("utp", q.T, strict=True):
                tabs["rows"].append(dict(method=method, support=s, route=r, side=side, region=name,
                    directions=len(keys), ref=16 if r == "k" else 576, zero=int((values == 0).sum()),
                    minimum=values.min(), mean=values.mean(), maximum=values.max()))
        blocks = {}
        for m, r in product(MODELS, ROUTES):
            x = metrics(data, keys, s, m, r)
            detail(tabs, keys, pairs, windows, x, method=method, support=s, model=m, route=r)
            blocks[m, r] = {k: v for k, v in x.items() if "tie" not in k or k == "rank_tie"}
        for m in MODELS:
            for left, right in (("u", "d"), ("d", "k")):
                blocks[m, left+"-"+right] = {k: v-blocks[m, right][k] for k, v in blocks[m, left].items()}
        for r in (*ROUTES, "u-d", "d-k"):
            blocks["ad-qwen", r] = {k: v-blocks["qwen", r][k] for k, v in blocks["ad", r].items()
                                    if k not in ("D", "C")}
        for (m, r), block in blocks.items():
            for k, x in block.items():
                for t, v in effects(x).items():
                    cols[m, s, r, k, t] = v
    return list(cols), np.column_stack(list(cols.values()))


def strata(keys, pairs, windows, method):
    """Each unit holds one pair or the eligible direction(s) of one undirected edge."""
    pos = {key: b for b, key in enumerate(keys)}
    edges = [(i, j) for i, j in sorted(windows) if j and i < j]
    if method == "swap":
        units = [(pos[i, j], pos[j, i]) for i, j in edges]
    else:
        units = [(b,) for b in range(len(keys))]
        mirrored = [(pos[i, ""], pos[j, ""]) for i, j in edges]
        yield "covered", [(b,) for b in sorted({b for u in mirrored for b in u})]
        yield "edge_weighted", mirrored
    yield "all", units
    yield "product_equal", units
    filters = {"tiny": lambda i, j: pairs[i]["bin"] == "tiny",
               "QS": lambda i, j: pairs[i]["code"] == "QS"}
    if method == "swap":
        filters.update(same=lambda i, j: windows[i, j][0] == windows[i, j][1],
                       larger=lambda i, j: windows[i, j][0] > windows[i, j][1],
                       smaller=lambda i, j: windows[i, j][0] < windows[i, j][1])
    for name, ok in filters.items():
        selected = [tuple(b for b in u if ok(*keys[b])) for u in units]
        yield name, [u for u in selected if u]


def estimates(tabs, keys, pairs, labels, values, products, weights, method, stratum, units):
    """Average within edge, then total within product. Draw zero is the observed pool."""
    first, last = [u[0] for u in units], [u[-1] for u in units]
    g = [products.index(pairs[keys[b][0]]["product"]) for b in first]
    size = np.bincount(g, minlength=len(products))
    sums = np.zeros((len(products), len(labels)))
    np.add.at(sums, g, (values[first]+values[last])*.5)
    den = size
    if stratum == "product_equal":
        den = (size > 0).astype(int)
        sums /= np.maximum(size[:, None], 1)
    counts = weights @ den
    used = counts > 0
    require(used[0] and used.sum() >= 2, "no nonempty bootstrap draws")
    w = weights[used].astype(float)
    head = dict(stratum=stratum, method=method)
    detail_n = dict(n=len(units), directions=sum(map(len, units)), products=int((size > 0).sum()),
                    pairs=len({keys[b][0] for u in units for b in u}), draws=len(w)-1)
    for start in range(0, len(labels), 128):
        draws = (w @ sums[:, start:start+128])/counts[used, None]
        lo, hi = np.quantile(draws[1:], [.025, .975], axis=0)
        for b, (m, s, r, k, t) in enumerate(labels[start:start+128]):
            z = dict(head, model=m, support=s, route=r, metric=k, term=t)
            tabs["main"].append(dict(z, **detail_n, value=float(draws[0, b]), lo=float(lo[b]), hi=float(hi[b])))
            if stratum == "all" and t in ("rt-t", "rp-p", "E") and k in ("rank", "D", "C", "yes_sep"):
                totals = sums[:, start+b]
                total = totals.sum()
                for p in np.flatnonzero(size):
                    other = len(units)-size[p]
                    tabs["product"].append(dict(z, product=products[p], n=size[p], value=totals[p]/size[p],
                        omitted_n=other, omitted_value=(total-totals[p])/other if other else None))


def decisions(main):
    """Separate the original screen from mask sensitivity and the narrower operational claims."""
    cells = {(z["method"], z["stratum"], z["model"], z["route"], z["metric"], z["term"], z["support"]): z
             for z in main if z["stratum"] in ("all", "same")}
    rows = {}
    for m, r in product(MODELS, ROUTES):
        def both(method, field="value", metric="rank", term="E", route=r, stratum="all", model=m):
            return [cells[method, stratum, model, route, metric, term, s][field] for s in SUPPORTS]

        e = dict(rank_size=min(both("original")) >= .05, rank_lower=min(both("original", "lo")) > 0,
                 direct_rank=min(both("original", "lo", term="rt-t")) > 0,
                 direct_D=min(both("original", "lo", "D", "rt-t")) > 0)
        swap = dict(swap_lower=min(both("swap", "lo")) > 0,
                    swap_rank=min(both("swap", term="rt-t")) > 0,
                    swap_D=min(both("swap", metric="D", term="rt-t")) > 0)
        if r != "u":
            e.update(yes_size=min(both("original", metric="yes_sep")) >= .02,
                     direct_yes=min(both("original", metric="yes_sep", term="rt-t")) > 0)
            swap.update(swap_yes=min(both("swap", metric="yes_sep", term="rt-t")) > 0)
        passed, replicated = all(e.values()), all(swap.values())
        same = min(both("swap", stratum="same")) > 0
        robust = passed and replicated and same
        status = ("unresolved" if not passed else "mixed" if not same else
                  "consistent" if replicated else "original_only")
        row = dict(model=m, route=r, **e, primary=passed, **swap, swap=replicated, same_positive=same,
                   independent_of_original_P=robust, status=status)
        if r == "u":
            row.update(d_upper=max(both("original", "hi", route="d")) < .05,
                       u_d_lower=min(both("original", "lo", route="u-d")) > 0,
                       swap_backup=min(both("swap")) > 0 and max(both("swap", route="d")) < .05 and
                                   min(both("swap", route="u-d")) > 0)
            backup = passed and row["d_upper"] and row["u_d_lower"] and row["swap_backup"]
            same_backup = same and min(both("swap", route="u-d", stratum="same")) > 0
            row.update(backup_screen=backup, backup_swap_points_only=backup and same_backup,
                       backup_and_u_robust=backup and same_backup and robust,
                       backup_status=("point_consistent" if same_backup else "mixed")
                       if backup else "unresolved")
        elif r == "k" and m == "qwen":
            row.update(native_28_screen=passed, native_28_robust=robust)
        elif r == "k":
            advantage = min(both("original", "lo", model="ad-qwen")) > 0
            transfer = passed and not rows["qwen", "k"]["primary"] and advantage
            swap_delta = min(both("swap", "lo", model="ad-qwen")) > 0
            same_delta = min(both("swap", model="ad-qwen", stratum="same")) > 0
            row.update(ad_qwen_lower=advantage, transfer_screen=transfer, transfer_ad_robust=transfer and robust,
                       swap_delta_lower=swap_delta, same_delta_positive=same_delta,
                       transfer_with_delta=transfer and robust and swap_delta and same_delta)
        rows[m, r] = row
    return [{k: int(v) if isinstance(v, bool) else v for k, v in z.items()} for z in rows.values()]


def summarize(pairs, windows, lengths, data, draws=DRAWS):
    products = sorted({v["product"] for v in pairs.values()})
    weights = bootstrap(len(products), draws, SEED)
    tabs = defaultdict(list)
    for method in ("original", "swap"):
        keys = sorted(key for key in windows if bool(key[1]) == (method == "swap"))
        labels, values = contrasts(tabs, keys, pairs, windows, lengths, data, method)
        require(np.isfinite(values).all(), "nonfinite contrast")
        for name, units in strata(keys, pairs, windows, method):
            if units:
                estimates(tabs, keys, pairs, labels, values, products, weights, method, name, units)
    tabs["decision"] = decisions(tabs["main"])
    return tabs


def run(root, out):
    require(__debug__ and out == root/"summary/restore-stats" and not out.exists(), "fresh S10 output only")
    folder = root/"summary/restore"
    proof = {}
    meta = json.loads(read(folder/"audit.json", proof))
    raw = read(folder/"cases.csv", proof)
    require(meta["manifest"] == X_MANIFEST and meta["n"] == X_GRAPH["pairs"] and
            meta.get("stage", "restore01") == "restore01" and meta.get("root", str(root)) == str(root) and
            meta.get("edges", X_GRAPH["edges"]) == X_GRAPH["edges"] and
            sha(raw) == meta["sha"]["cases.csv"], "S10 source audit")
    reader = csv.DictReader(raw.decode().splitlines(), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate header")
    grid = index(reader)
    graph = inventory(*grid[:2])
    # Changed P between supports is a geometry check upstream. These cases only expose sizes.
    require(graph == {k: v for k, v in X_GRAPH.items() if k != "changed"} and
            len({p["product"] for p in grid[0].values()}) == graph["products"], "S10 graph drift")
    tabs = summarize(*grid)
    require(all(digest(p) == h for p, h in proof.items()), "input changed")
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_restore_stats", "inc_restore_input", "inc_cascade", "inc_fuse", "inc_fuse_stats",
               "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), inputs=proof, manifest=X_MANIFEST,
        n=graph["pairs"], graph=graph, draws=DRAWS, seed=SEED, numpy=np.__version__,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs}, decision=tabs["decision"],
        scope="Offline exploratory X diagnostic. Label-derived masks. Same pairs across supports. "
              "u reads U, d restores original T and P, k takes the fixed native 12 cells of d. "
              "Readout contrasts can include changes in positions, context, selection and saturation.",
        inference="Matched product bootstrap percentile 95% intervals. Same product multiplicities for "
                  "every arm, support, route and model. Skip empty draws in subsets. n counts original "
                  "pairs or undirected edges. For swap average eligible directions per edge before "
                  "equal edge weighting. Tiny and QS condition on the target V. Larger and smaller "
                  "refer to T relative to P. product_equal gives equal weight to product means. "
                  "Original covered keeps each connected pair once. Original edge_weighted evaluates "
                  "original outcomes with the swap graph weights. Neither sensitivity enters a gate.",
        effects="Rates in fractions. rank is strict v>n. D=v-n, C=(v+n)/2. yes_sep=V_yes-N_yes. "
                "E=(rt-t)-(rp-p), positive indicates greater loss from blocking T. "
                "ad-qwen contrasts common units only. product omitted_value drops one whole product.",
        trace="Answers, changes, examples and rows describe directed cases before edge averaging. "
              "Repeated endpoints are dependent. Changes count events gained or lost from reference "
              "to arm. V_yes and N_correct score the first answer. Invalid answers are wrong. "
              "N_yes is a false alarm. Rows are common to both models and all arms, zeros retained. "
              "Use the example keys to join restore/cases.csv for per-arm shard and origin details.",
        gates="backup_status reports point consistency only, see backup_and_u_robust for the full u check. "
              "transfer_ad_robust checks AD itself after the original transfer screen, transfer_with_delta "
              "also checks the swapped AD-Qwen interval and same-size direction. Both are sensitivity checks. "
              "Both supports required. Original E rank >=.05 and lower bound >0, rt-t rank and D "
              "lower bounds >0. For d/k also E yes_sep >=.02 and rt-t yes_sep >0. Swap requires "
              "positive E rank lower bounds and corresponding positive rt-t points. Same-size "
              "nonpositive E rank leaves consistency unresolved. Transfer screens AD-only k with "
              "positive original paired AD minus native E rank lower bounds. Backup requires u, "
              "original d E upper <.05 and u-d E lower >0, plus swap E points u>0, d<.05, u-d>0. "
              "Same-size u or u-d E <=0 flags a mixed backup result. All are exploratory screens."))
    print(out, {k: len(v) for k, v in tabs.items()}, tabs["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
