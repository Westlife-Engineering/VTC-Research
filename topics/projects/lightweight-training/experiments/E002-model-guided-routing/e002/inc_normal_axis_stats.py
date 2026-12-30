"""C3. Paired local sensitivity to normal directions on the exposed S9 receivers."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations, product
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
from .inc_recipient_stats import DRAWS, FLAGS, MODELS, REGIONS, SEED, TERMS, estimates
from .inc_restore_input import X_GRAPH
from .runlog import write_json

TARGETS = ("a", "o")
CONTROLS = ("w", "f", "b")
AXES = TARGETS + CONTROLS
ARMS = ("x", "r", *(a+sign for a in AXES for sign in ("p", "m")))
DIRECT = (("r", "x"), *((a, "r") for a in ARMS[2:]))
TRANSITIONS = (*DIRECT, *((a+"p", a+"m") for a in AXES))
METRICS = ("N_m", "V_m", "D", "C", "rank", "yes_sep", "V_yes", "N_yes")
CROSS = ("N_yes", "rank", "yes_sep")


def index(rows):
    """One physical pair, fixed budget and identical natural cosine for both signs."""
    pairs, data = {}, {}
    for row in rows:
        key = i, m, s, region, arm = tuple(row[k] for k in ("pair_id", "model", "support", "region", "arm"))
        require(None not in row and None not in row.values() and i and m in MODELS and s in SUPPORTS
                and region in REGIONS and arm in ARMS and key not in data, f"case key {key}")
        meta = {k: row[k] for k in ("product", "camera", "batch", "bin", "code")}
        nt, nu = int(row["n_t"]), int(row["n_u"])
        require(all(meta.values()) and 1 <= nt <= 12 and nu == 576-32*nt, f"identity or budget {key}")
        require(all(str(row[k]) in ("0", "1") for k in (*FLAGS, "same_p")), f"flag {key}")
        meta.update(n_t=nt, n_u=nu, same_p=int(row["same_p"]))
        require(pairs.setdefault(i, meta) == meta, f"pair drift {key}")
        values = (float(row["v"]), float(row["n"]), *(int(row[k]) for k in FLAGS))
        for side in (0, 1):
            margin, yes, invalid, tie, changed = values[side::2]
            require(math.isfinite(margin) and yes+invalid <= 1 and changed <= tie, f"answer {key}")
        cos = (float(row["V_cos"]), float(row["N_cos"]))
        require(all(abs(v) <= 1 for v in cos), f"cosine {key}")
        if arm in ("x", "r"):
            require(cos == (0, 0), f"endpoint cosine {key}")
        else:
            other = (i, m, s, region, arm[0]+("m" if arm[1] == "p" else "p"))
            require(other not in data or cos == data[other][-2:], f"sign cosine drift {key}")
        data[key] = values + cos
    require(pairs and len(data) == len(pairs)*len(MODELS)*len(SUPPORTS)*len(REGIONS)*len(ARMS),
            "incomplete crossing")
    return pairs, data


def metrics(data, ids, m, s):
    """Score every physical endpoint before any contrast, including strict wins and Yes."""
    values = np.array([[[data[i, m, s, g, a] for a in ARMS] for g in REGIONS] for i in ids])
    v, n = values[..., 0], values[..., 1]
    x = {k: values[..., j] for j, k in enumerate(FLAGS, 2)}
    x.update(V_m=v, N_m=n, D=v-n, C=(v+n)/2, rank=(v > n).astype(float), rank_tie=(v == n).astype(float),
             yes_sep=x["V_yes"]-x["N_yes"], N_correct=1-x["N_yes"]-x["N_invalid"])
    # The natural source does not change with sign. Count it once, never as an H.
    gap = {}
    for a in AXES:
        b = ARMS.index(a+"p")
        gap[a] = values[..., b, -1]-values[..., b, -2]
    gap.update({a+"-"+b: gap[a]-gap[b] for a, b in combinations(AXES, 2)})
    return x, gap


def effects(values):
    raw = {a: values[..., j] for j, a in enumerate(ARMS)}
    diff = {a+"-"+b: raw[a]-raw[b] for a, b in DIRECT}
    half = {"H_"+a: (raw[a+"p"]-raw[a+"m"])/2 for a in AXES}
    for a, b in (*product(TARGETS, CONTROLS), TARGETS):
        diff[f"H_{a}-H_{b}"] = half["H_"+a]-half["H_"+b]
    return {**raw, **diff, **half}


def transitions(tabs, x, subsets, m, s):
    """Only real answer changes. The p-m transitions have full counts, unlike H."""
    for j, g in enumerate(REGIONS):
        for name, mask in subsets.items():
            head = dict(stratum=name, model=m, support=s, region=g, n=int(mask.sum()))
            z = {k: col[mask, j] for k, col in x.items()}
            for b, a in enumerate(ARMS):
                counts = {k: int(z[k][:, b].sum()) for k in (*FLAGS, "N_correct", "rank", "rank_tie")}
                tabs["answers"].append(dict(head, arm=a, **counts))
            for a, ref in TRANSITIONS:
                for k in ("rank", "V_yes", "N_correct", "N_yes", "V_invalid", "N_invalid"):
                    before, after = z[k][:, ARMS.index(ref)], z[k][:, ARMS.index(a)]
                    tabs["changes"].append(dict(head, contrast=a+"-"+ref, reference=ref, arm=a, metric=k,
                        before=int(before.sum()), after=int(after.sum()), added=int((after > before).sum()),
                        lost=int((after < before).sum())))


def contrasts(tabs, pairs, ids, data, subsets):
    cols = {}
    for s, m in product(SUPPORTS, MODELS):
        x, gap = metrics(data, ids, m, s)
        transitions(tabs, x, subsets, m, s)
        block = {k: effects(x[k]) for k in METRICS}
        for tab, scores in (("examples", block), ("natural_examples", {"cos_gap": gap})):
            for c in next(iter(scores.values())):
                fields = {}
                for k, results in scores.items():
                    t, p = results[c].T
                    for term, values in zip(TERMS, (t, p, t-p), strict=True):
                        cols[m, s, c, term, k] = values
                        fields[term+"_"+k] = values
                for b, i in enumerate(ids):
                    tabs[tab].append(dict(pair_id=i, **pairs[i], model=m, support=s, contrast=c,
                                          **{k: v[b] for k, v in fields.items()}))
    for s, t, k in product(SUPPORTS, TERMS, CROSS):
        tail = (s, "H_a", t, k)
        cols[("ad-qwen", *tail)] = cols[("ad", *tail)]-cols[("qwen", *tail)]
    return list(cols), np.column_stack(list(cols.values()))


def natural_products(tabs, labels, values, groups, products):
    """C1 estimates emits per-product results for answer and score endpoints only."""
    idx = [j for j, label in enumerate(labels) if label[-1] == "cos_gap"]
    for b, label in enumerate(products):
        mask = groups == b
        selected, other = values[mask][:, idx], values[~mask][:, idx]
        for j, v, omitted in zip(idx, selected.mean(0), other.mean(0), strict=True):
            m, s, c, t, k = labels[j]
            tabs["product"].append(dict(stratum="all", model=m, support=s, contrast=c, term=t, metric=k,
                product=label, n=len(selected), value=v, omitted_n=len(other), omitted_value=omitted))


def decisions(main, geometry_pass):
    """Separate local sensitivity, specificity, natural alignment and actual answers."""
    cells = {(z["model"], z["support"], z["contrast"], z["term"], z["metric"]): z
             for z in main if z["stratum"] == "all"}
    results = defaultdict(list)

    def both(m, c, t, k, field):
        return [cells[m, s, c, t, k][field] for s in SUPPORTS]

    for m in MODELS:
        checks = dict(geometry_pass=geometry_pass)
        for a in TARGETS:
            h = "H_"+a
            local = dict(T_N_m_upper=max(both(m, h, "T", "N_m", "hi")) < 0,
                         E_N_m_upper=max(both(m, h, "E", "N_m", "hi")) < 0,
                         E_D_lower=min(both(m, h, "E", "D", "lo")) > 0)
            specific = {}
            for b in CONTROLS:
                c = h+"-H_"+b
                specific[b+"_E_N_m_upper"] = max(both(m, c, "E", "N_m", "hi")) < 0
                specific[b+"_T_N_m_point"] = max(both(m, c, "T", "N_m", "value")) < 0
            natural = {t+"_cos_lower": min(both(m, a, t, "cos_gap", "lo")) > 0 for t in ("T", "E")}
            passed = geometry_pass and all(local.values())
            fields = dict(**local, **specific, **natural, main=passed, specific=passed and all(specific.values()),
                          natural=geometry_pass and all(natural.values()))
            checks.update({a+"_"+k: v for k, v in fields.items()})
        checks["both_specific"] = checks["a_specific"] and checks["o_specific"]
        answers = dict(ap_T_N_yes_size=max(both(m, "ap-r", "T", "N_yes", "value")) <= -.02,
                       ap_T_N_yes_upper=max(both(m, "ap-r", "T", "N_yes", "hi")) < 0,
                       ap_T_V_yes_bound=min(both(m, "ap-r", "T", "V_yes", "lo")) > -.02,
                       ap_E_yes_sep_lower=min(both(m, "ap-r", "E", "yes_sep", "lo")) > 0)
        checks.update(answers, practical_answers=all(answers.values()),
                      practical=checks["a_specific"] and all(answers.values()))
        results["decision"].append(dict(model=m, **{k: int(v) for k, v in checks.items()}))
    for t, k in product(TERMS, CROSS):
        diff = ("ad-qwen", "H_a", t, k)
        results["model_diff"].append(dict(contrast="H_a", term=t, metric=k,
            ad_higher=int(geometry_pass and min(both(*diff, "lo")) > 0),
            qwen_higher=int(geometry_pass and max(both(*diff, "hi")) < 0)))
    return results


def summarize(pairs, data, geometry_pass, draws=DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = bootstrap(len(products), draws, SEED)
    subsets = {"all": np.ones(len(ids), bool)}
    for key, val, name in (("bin", "tiny", "tiny"), ("code", "QS", "QS"),
                           ("same_p", 1, "same_p"), ("same_p", 0, "changed_p")):
        mask = np.array([pairs[i][key] == val for i in ids])
        if mask.any():
            subsets[name] = mask
    tabs = defaultdict(list)
    labels, values = contrasts(tabs, pairs, ids, data, subsets)
    require(np.isfinite(values).all(), "nonfinite contrast")
    for name, mask in dict(subsets, product_equal=subsets["all"]).items():
        estimates(tabs, labels, values, groups, products, weights, name, mask)
    natural_products(tabs, labels, values, groups, products)
    tabs.update(decisions(tabs["main"], geometry_pass))
    return tabs


def run(root, out):
    require(__debug__ and out == root/"summary/normal-axis-stats" and not out.exists(), "fresh C3 output only")
    src = root/"summary/normal-axis"
    proof = {}
    meta = json.loads(read(src/"audit.json", proof))
    raw = read(src/"cases.csv", proof)
    require(meta.get("stage") == "normalaxis01" and meta.get("manifest") == X_MANIFEST and
            meta.get("n") == X_GRAPH["pairs"] and meta.get("root", str(root)) == str(root) and
            type(meta.get("geometry_pass")) is bool and meta.get("sha", {}).get("cases.csv") == sha(raw),
            "C3 source audit")
    reader = csv.DictReader(raw.decode().splitlines(), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate header")
    pairs, data = index(reader)
    require(len(pairs) == meta["n"] and len({p["product"] for p in pairs.values()}) == X_GRAPH["products"]
            and sum(1-p["same_p"] for p in pairs.values()) == X_GRAPH["changed"], "X coverage")
    tabs = summarize(pairs, data, meta["geometry_pass"], draws=DRAWS)
    require(all(digest(p) == h for p, h in proof.items()), "input changed")
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_normal_axis_stats", "inc_recipient_stats", "inc_cascade", "inc_restore_input",
               "inc_fuse", "inc_fuse_stats", "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), inputs=proof,
        stage=meta["stage"], manifest=X_MANIFEST, n=len(pairs), cases=len(data),
        same_p=sum(p["same_p"] for p in pairs.values()), geometry_pass=meta["geometry_pass"],
        draws=DRAWS, seed=SEED, numpy=np.__version__, modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs},
        decision=tabs["decision"], model_diff=tabs["model_diff"],
        scope="C3 exploratory local sensitivity on exposed S9 pairs, label-derived masks. All U and 576 "
              "support rows, AD without comparison rows. This intervention does not establish compression.",
        inference="Pair-weighted percentile 95% intervals from common draws of sorted products with replacement. "
                  "Redraw fewer than two distinct products. Omit empty subset draws. Supports remain separate. "
                  "Tiny and QS refer to V. same_p uses identical P across supports. product_equal averages "
                  "product means. omitted_value drops the named product.",
        effects="Each physical endpoint scored separately. D=V_m-N_m, C=(V_m+N_m)/2, rank=1(D>0), "
                "yes_sep=V_yes-N_yes. Rates are fractions. H_j=(jp-jm)/2. E=T-P after within-pair contrasts. "
                "cos_gap=N_cos-V_cos on natural directions once per axis. ad-qwen subtracts paired H_a "
                "values for N_yes, rank and yes_sep only.",
        trace="examples records pair endpoints and effects, natural_examples the cosine gaps and differences. "
              "Changes count physical arms from reference to arm, including full p versus m. V_yes and "
              "N_correct count correct answers. Invalid answers are wrong. Ties stay in denominators.",
        gates="All pairs, both supports, no multiplicity adjustment. Failed geometry makes directions "
              "uninterpretable. For a and o separately require H T and E N_m upper<0 and E D lower>0. "
              "Specificity also requires H minus each w,f,b E N_m upper<0 and T N_m point<0. "
              "Natural alignment separately requires T and E cos_gap lower>0. Practical requires a_specific "
              "and ap-r T N_yes <=-.02 with upper<0, T V_yes lower>-.02 and E yes_sep lower>0. "
              "Model differences require intervals excluding zero in the same direction."))
    print(out, {k: len(v) for k, v in tabs.items()}, tabs["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
