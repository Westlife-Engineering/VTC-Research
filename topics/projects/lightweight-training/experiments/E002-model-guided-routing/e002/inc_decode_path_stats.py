"""C2. Paired support-path contrasts on a common S9 mask, X discovery only."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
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
from .inc_recipient_stats import estimates
from .inc_restore_input import X_GRAPH
from .runlog import write_json

MODELS = ("ad", "qwen")
REGIONS = ("t", "p")
ARMS = ("x", "r")
FLOWS = "aa bb cc dd ee ff ab ba cd dc ac ca".split()
SUPPORTS = {"R1": ("a", "b"), "R2": ("c", "d")}
FLAGS = tuple(f"{side}_{k}" for k in ("yes", "invalid", "tie", "changed_tie") for side in ("V", "N"))
CROSS = ("rank", "V_yes", "N_yes", "yes_sep")
METRICS = (*CROSS, "D", "C", "V_m", "N_m")
TERMS = ("T", "P", "E")
DRAWS, SEED = 4000, 42
EXPECTED = dict(n=X_GRAPH["pairs"], products=X_GRAPH["products"], same_p=227, R1=174, R2=177)


def index(rows):
    """Check the complete 96-cell crossing and a single common partition per pair."""
    pairs, data = {}, {}
    for row in rows:
        key = i, m, region, arm, flow = tuple(row[k] for k in ("pair_id", "model", "region", "arm", "flow"))
        require(None not in row and None not in row.values() and i and m in MODELS and region in REGIONS
                and arm in ARMS and flow in FLOWS and key not in data, f"case key {key}")
        meta = {k: row[k] for k in ("product", "batch", "camera", "bin", "code", "anchor")}
        anchor = ("R1", "R2")[sha256(("C2-"+i).encode()).digest()[0] % 2]
        nt, nu = int(row["n_t"]), int(row["n_u"])
        require(all(meta.values()) and anchor == meta["anchor"] and 1 <= nt <= 12 and nu == 576-32*nt,
                f"identity or budget {key}")
        require(all(str(row[k]) in ("0", "1") for k in (*FLAGS, "same_p")), f"flag {key}")
        meta.update(n_t=nt, n_u=nu, same_p=int(row["same_p"]))
        require(pairs.setdefault(i, meta) == meta, f"pair drift {key}")
        values = (float(row["v"]), float(row["n"]), *(int(row[k]) for k in FLAGS))
        for side in (0, 1):
            margin, yes, invalid, tie, changed = values[side::2]
            require(math.isfinite(margin) and yes+invalid <= 1 and changed <= tie, f"answer {key}")
        data[key] = values
    require(pairs and len(data) == len(pairs)*len(MODELS)*len(REGIONS)*len(ARMS)*len(FLOWS),
            "incomplete crossing")
    return pairs, data


def endpoints(data, ids, m):
    """Each physical endpoint has one value per pair and region. Score before differencing."""
    result = {}
    for a, f in product(ARMS, FLOWS):
        arr = np.array([[data[i, m, r, a, f] for r in REGIONS] for i in ids])
        v, n = arr[..., 0], arr[..., 1]
        z = {k: arr[..., j] for j, k in enumerate(FLAGS, 2)}
        z.update(V_m=v, N_m=n, D=v-n, C=(v+n)/2, rank=(v > n).astype(float), rank_tie=(v == n).astype(float),
                 yes_sep=z["V_yes"]-z["N_yes"], N_correct=1-z["N_yes"]-z["N_invalid"])
        result[a+"."+f] = z
    return result


def paths(L, c, w):
    """First letter supplies the U trajectory. Second supplies the directly accessible support."""
    cc, cw, wc, ww = L[c+c], L[c+w], L[w+c], L[w+w]
    qc, qw = cc-wc, cw-ww
    bc, bw = cc-cw, wc-ww
    q, b = (qc+qw)/2, (bc+bw)/2
    require(np.allclose(q+b, cc-ww, atol=1e-12, rtol=1e-12), "Q+B != I")
    return {"I": cc-ww, "Q_c": qc, "Q_w": qw, "B_c": bc, "B_w": bw, "Q": q, "B": b,
            "Q-B": q-b, "penalty": cc+ww-cw-wc}


def effects(raw):
    """Endpoints and L represented once. The foreign and same-camera controls are shared."""
    terms = {("flow", key): value for key, value in raw.items()}
    L = {}
    for f in FLOWS:
        x = raw["r."+f]-raw["x."+f]
        L[f] = np.column_stack((x, x[:, 0]-x[:, 1]))
        terms["flow", "L."+f] = L[f]
    number = L["ee"]-L["ff"]
    terms["control", "number"] = number
    for s, (c, w) in SUPPORTS.items():
        work = paths(L, c, w)
        work["I-number"] = work["I"]-number
        # Same-camera, different object. Keep both orientations, without using them as a gate.
        swap = paths(L, c, "c" if c == "a" else "a")
        penalty = swap.pop("penalty")
        if s == "R1":
            terms["control", "swap_penalty"] = penalty
        work.update({"swap_"+k: z for k, z in swap.items()})
        terms.update({(s, k): z for k, z in work.items()})
    return terms


def comparisons():
    """Before and after are physical endpoints, including each fixed-side contrast."""
    for f in FLOWS:
        yield "x."+f, "r."+f
    pairs = [("ff", "ee")]
    for c, w in (*SUPPORTS.values(), ("a", "c"), ("c", "a")):
        pairs.extend([(w+w, c+c), (w+c, c+c), (w+w, c+w), (c+w, c+c), (w+w, w+c), (w+c, c+w)])
    for a, (before, after) in product(ARMS, pairs):
        yield a+"."+before, a+"."+after


def transitions(tabs, endpoints, subsets, m):
    """Record 3x3 transitions so invalid answers and rank ties stay distinct."""
    for j, r in enumerate(REGIONS):
        states = {}
        for name, z in endpoints.items():
            states[name] = {"V": z["V_yes"][:, j]+2*z["V_invalid"][:, j],
                            "N": z["N_yes"][:, j]+2*z["N_invalid"][:, j],
                            "rank": z["rank"][:, j]+2*z["rank_tie"][:, j]}
        for label, mask in subsets.items():
            head = dict(model=m, region=r, stratum=label, n=int(mask.sum()))
            for name, z in endpoints.items():
                counts = {k: int(z[k][mask, j].sum()) for k in (*FLAGS, "rank", "rank_tie", "N_correct")}
                tabs["answers"].append(dict(head, endpoint=name, **counts))
            for before, after in comparisons():
                for side, correct in (("V", 1), ("N", 0), ("rank", 1)):
                    x, y = states[before][side][mask], states[after][side][mask]
                    counts = np.bincount((3*x+y).astype(int), minlength=9)
                    tabs["changes"].append(dict(head, before=before, after=after, side=side,
                        rescued=int(((x != correct) & (y == correct)).sum()),
                        lost=int(((x == correct) & (y != correct)).sum()),
                        **{f"n{k//3}{k%3}": int(v) for k, v in enumerate(counts)}))


def contrasts(tabs, pairs, ids, data, subsets):
    columns = {}
    for m in MODELS:
        z = endpoints(data, ids, m)
        transitions(tabs, z, subsets, m)
        block = {k: effects({name: v[k] for name, v in z.items()}) for k in METRICS}
        for (s, c), arr in block["rank"].items():
            fields = {}
            for j, term in enumerate(TERMS[:arr.shape[1]]):
                for k in METRICS:
                    values = block[k][s, c][:, j]
                    columns[m, s, c, term, k] = values
                    fields[term+"_"+k] = values
                    if m == "qwen" and k in CROSS:
                        columns["ad-qwen", s, c, term, k] = columns["ad", s, c, term, k]-values
                if c in z:
                    for k in (*FLAGS[2:], "rank_tie"):
                        fields[term+"_"+k] = z[c][k][:, j]
            for b, i in enumerate(ids):
                tabs["examples"].append(dict(pair_id=i, **pairs[i], model=m, support=s, contrast=c,
                                             **{k: x[b] for k, x in fields.items()}))
    return list(columns), np.column_stack(list(columns.values()))


def decisions(main):
    """Only all-pair estimates enter screens. A point-sign check never asserts equivalence."""
    cells = {(z["model"], z["support"], z["contrast"], z["term"], z["metric"]): z
             for z in main if z["stratum"] == "all" and z["support"] in SUPPORTS}
    result = defaultdict(list)
    for m in MODELS:
        def both(c, field="value", term="E", k="rank"):
            return [cells[m, s, c, term, k][field] for s in SUPPORTS]

        for s in SUPPORTS:
            fixed = {k: cells[m, s, k, "E", "rank"]["value"] for k in ("Q_c", "Q_w", "B_c", "B_w")}
            result["reverse"].append(dict(model=m, support=s, **fixed,
                Q_reversal=int(fixed["Q_c"]*fixed["Q_w"] < 0),
                B_reversal=int(fixed["B_c"]*fixed["B_w"] < 0),
                diagonals_higher=int(min(fixed["Q_c"], fixed["B_c"]) > 0 > max(fixed["Q_w"], fixed["B_w"]))))
        over = min(both("I-number", "lo")) > 0
        passed = {}
        for c in ("I", "Q", "B"):
            checks = dict(E_rank_lower=min(both(c, "lo")) > 0, T_rank_positive=min(both(c, term="T")) > 0,
                          T_D_positive=min(both(c, term="T", k="D")) > 0)
            if c == "I":
                checks.update(E_rank_size=min(both(c)) >= .03)
            else:
                checks.update(total=passed["I"], fixed_c=min(both(c+"_c")) > 0, fixed_w=min(both(c+"_w")) > 0)
            passed[c] = all(checks.values())
            normal = {}
            for t in ("E", "T"):
                normal[t+"_N_m_upper_negative"] = max(both(c, "hi", t, "N_m")) < 0
                normal[t+"_N_yes_negative"] = max(both(c, "value", t, "N_yes")) < 0
                normal[t+"_V_yes_nonnegative"] = min(both(c, "value", t, "V_yes")) >= 0
            flags = dict(**checks, passed=passed[c], I_over_number_point=min(both("I-number")) > 0,
                         I_over_number_lower=over, object_related=passed[c] and over, **normal,
                         normal_verification=passed[c] and all(normal.values()))
            result["decision"].append(dict(model=m, contrast=c, **{k: int(v) for k, v in flags.items()}))
        q, b = min(both("Q-B", "lo")) > 0, max(both("Q-B", "hi")) < 0
        result["strength"].append(dict(model=m, Q_minus_B_lower_positive=int(q), Q_minus_B_upper_negative=int(b),
                                       Q_stronger=int(q and passed["Q"]), B_stronger=int(b and passed["B"])))
    for (m, s, c, t, k), z in cells.items():
        # swap_ reverses the very same two objects, so agreement across its directions is meaningless.
        if m == "ad-qwen" and s == "R1" and not c.startswith("swap_"):
            other = cells[m, "R2", c, t, k]
            result["model_diff"].append(dict(contrast=c, term=t, metric=k,
                ad_higher=int(min(z["lo"], other["lo"]) > 0), qwen_higher=int(max(z["hi"], other["hi"]) < 0)))
    return result


def summarize(pairs, data, draws=DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = bootstrap(len(products), draws, SEED)
    subsets = {"all": np.ones(len(ids), bool)}
    for key, value, name in (("bin", "tiny", "tiny"), ("code", "QS", "QS"), ("same_p", 1, "same_p"),
                             ("same_p", 0, "changed_p"), ("anchor", "R1", "anchor_R1"),
                             ("anchor", "R2", "anchor_R2"), ("batch", "expand_1", "expand_1"),
                             ("batch", "expand_2", "expand_2")):
        mask = np.array([pairs[i][key] == value for i in ids])
        if mask.any():
            subsets[name] = mask
    tabs = defaultdict(list)
    labels, values = contrasts(tabs, pairs, ids, data, subsets)
    require(np.isfinite(values).all(), "nonfinite contrast")
    # C1 and C2 use the same X pairs and the same pair/product weighting and percentile intervals.
    for name, mask in dict(subsets, product_equal=subsets["all"]).items():
        estimates(tabs, labels, values, groups, products, weights, name, mask)
    tabs.update(decisions(tabs["main"]))
    return tabs


def run(root, out):
    require(__debug__ and out == root/"summary/decode-path-stats" and not out.exists(), "fresh C2 output only")
    src = root/"summary/decode-path"
    proof = {}
    meta = json.loads(read(src/"audit.json", proof))
    raw = read(src/"cases.csv", proof)
    require(meta["manifest"] == X_MANIFEST and meta["n"] == EXPECTED["n"] and
            meta.get("stage", "decodepath01") == "decodepath01" and meta.get("root", str(root)) == str(root)
            and meta["sha"]["cases.csv"] == sha(raw), "C2 source audit")
    reader = csv.DictReader(raw.decode().splitlines(), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate header")
    pairs, data = index(reader)
    counts = dict(n=len(pairs), products=len({p["product"] for p in pairs.values()}),
                  same_p=sum(p["same_p"] for p in pairs.values()),
                  **{s: sum(p["anchor"] == s for p in pairs.values()) for s in SUPPORTS})
    require(counts == EXPECTED, f"X coverage {counts}")
    tabs = summarize(pairs, data, draws=DRAWS)
    require(all(digest(p) == h for p, h in proof.items()), "input changed")
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_decode_path_stats", "inc_recipient_stats", "inc_cascade", "inc_restore_input",
               "inc_fuse", "inc_fuse_stats", "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), inputs=proof,
        manifest=X_MANIFEST, n=len(pairs), counts=counts, draws=DRAWS, seed=SEED, numpy=np.__version__,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs}, decision=tabs["decision"], strength=tabs["strength"],
        scope="C2 exploratory mechanism screen on exposed X pairs. All U plus 576 normal rows, no comparison "
              "rows. One S9 partition per pair. Mixed inputs and incorrect supports are controls.",
        inference="Pair-weighted 95% percentile intervals. Resample sorted products with replacement, redraw "
                  "if fewer than two distinct products and omit empty subset draws. All columns and strata "
                  "share draws. product_equal weights products equally. omitted_value drops one product. "
                  "R1 and R2 are repeated measures. anchor_R1/2 identifies the partition source only.",
        effects="rank is strict V_m>N_m. D=V_m-N_m, C=(V_m+N_m)/2, yes_sep=V_yes-N_yes. Rates are fractions. "
                "x and r are raw endpoints. L=r-x in T and P. E=L(T)-L(P). First flow letter supplies U, "
                "second the direct support. (c,w)=(a,b) for R1, (c,d) for R2. I=cc-ww, Q_c=cc-wc, Q_w=cw-ww, "
                "B_c=cc-cw, B_w=wc-ww. Q and B average their two terms. penalty=cc+ww-cw-wc. number=ee-ff. "
                "swap_ uses (a,c) and (c,a) in the same equations, with one shared penalty. No swap gate. "
                "ad-qwen subtracts matched rank and Yes events only.",
        trace="examples links effects to pair_id and raw cases. Tie and invalid flags refer to endpoints "
              "only. changes counts before-to-after transitions. "
              "For nIJ, I and J encode No/Yes/invalid or rank loss/win/tie as 0/1/2. Correct states for "
              "V/N/rank are 1/0/1, invalid and tied outcomes remain in denominators.",
        gates="All pairs, both supports, no multiplicity adjustment. I requires E rank >=.03 and lower >0, "
              "T rank and D positive points. Q or B requires I, its own E rank lower >0, both fixed-side "
              "E rank and direct T rank and D positive points. object_related additionally requires paired "
              "I-number E rank lower >0. Stronger requires the named path and signed Q-B intervals. "
              "Normal verification requires a passing contrast and both E,T N_m upper <0, N_yes point <0 "
              "and V_yes point >=0. A failed check leaves the claim unresolved."))
    print(out, {k: len(v) for k, v in tabs.items()}, tabs["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
