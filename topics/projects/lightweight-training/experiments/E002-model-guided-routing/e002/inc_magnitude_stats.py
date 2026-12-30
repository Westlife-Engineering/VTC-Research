"""V4. Paired amplitude interventions on X. Only accepted BF16 endpoints enter."""
import argparse
from collections import defaultdict
import csv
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
from .inc_recipient_stats import CROSS, MODELS, REGIONS, TERMS, estimates
from .inc_restore_input import X_GRAPH
from .runlog import write_json

ARMS = ("x", "r", "h", "b", "f", "d")
SIDES = ("V", "N")
FLAGS = ("yes", "invalid", "tie", "changed_tie")
METRICS = ("V_m", "N_m", "D", "C", *CROSS)
PRIMARY = ("D", "rank", "yes_sep")
DRAWS, SEED = 4000, 42


def index(rows):
    pairs, data = {}, {}
    for row in rows:
        key = i, m, s, g, a = tuple(row[k] for k in ("pair_id", "model", "support", "region", "arm"))
        require(None not in row and None not in row.values() and i and m in MODELS and s in SUPPORTS
                and g in REGIONS and a in ARMS and key not in data, f"case key {key}")
        meta = {k: row[k] for k in ("product", "camera", "batch", "bin", "code")}
        nt, nu = int(row["n_t"]), int(row["n_u"])
        require(all(meta.values()) and 1 <= nt <= 12 and nu == 576-32*nt, f"identity or budget {key}")
        meta.update(n_t=nt, n_u=nu)
        require(pairs.setdefault(i, meta) == meta, f"pair drift {key}")
        data[key] = []
        for side in SIDES:
            flags = [row[side+"_"+k] for k in FLAGS]
            require(all(str(x) in ("0", "1") for x in flags), f"flag {key}")
            yes, invalid, tie, changed = map(int, flags)
            margin = float(row[side.lower()])
            amp, dose = (float(row[side+"_"+k]) for k in ("A", "dose2"))
            require(math.isfinite(margin) and yes+invalid <= 1 and changed <= tie, f"answer {key}")
            require(0 <= amp < math.inf and 0 <= dose < math.inf and
                    (a != "x" or (amp == 0 and dose > 0)) and (a != "r" or (amp > 0 and dose == 0)),
                    f"geometry {key}")
            data[key].append((margin, yes, invalid, tie, changed, amp, dose))
    require(pairs and len(data) == len(pairs)*len(MODELS)*len(SUPPORTS)*len(REGIONS)*len(ARMS),
            "incomplete crossing")
    return pairs, data


def arrays(ids, data, m, s):
    """Each endpoint has axes pair, side (V,N), region (T,P), field."""
    return {a: np.array([[data[i, m, s, g, a] for g in REGIONS] for i in ids]).swapaxes(1, 2)
            for a in ARMS}


def delta(x):
    """Match V2 log-ratio order. Exact collapse to x makes that contrast undefined."""
    a = x[..., -2]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.log(a[:, :, 0]/a[:, :, 1])
        return z[:, 0]-z[:, 1]


def center(sign, groups):
    return sign-(np.bincount(groups, weights=sign)/np.bincount(groups))[groups]


def complementary(r, contracted):
    """Positive configuration leaves VT and NP open. Keep each item's own answer."""
    keep = np.eye(2, dtype=bool)[None, :, :, None]
    return np.where(keep, r, contracted), np.where(keep, contracted, r)


def orient(r, plus, minus, sign):
    """A zero sign leaves both configurations open, including on the blind control."""
    sign = sign[:, None, None, None]
    return (np.where(sign > 0, plus, np.where(sign < 0, minus, r)),
            np.where(sign > 0, minus, np.where(sign < 0, plus, r)))


def metrics(x):
    v, n = x[:, 0, :, 0], x[:, 1, :, 0]
    z = {side+"_"+flag: x[:, j, :, k] for j, side in enumerate(SIDES) for k, flag in enumerate(FLAGS, 1)}
    z.update(V_m=v, N_m=n, D=v-n, C=(v+n)/2, rank=(v > n).astype(float),
             rank_tie=(v == n).astype(float), yes_sep=z["V_yes"]-z["N_yes"],
             N_correct=1-z["N_yes"]-z["N_invalid"])
    return z


def geometry(tabs, ids, pairs, m, s, raw, base, sign, fixed):
    """Return the actual endpoint configurations, including the blind ones."""
    true, blind = ("f", "d") if fixed else ("h", "b")
    head = dict(model=m, support=s, mode="fixed" if fixed else "adaptive")
    rate = np.full(len(ids), .08) if fixed else np.abs(base)/2
    expected = 4*rate
    details = dict(delta=base, sign=sign, target_lambda=np.exp(-rate), expected=expected)
    configs = {}
    for tag, a in (("true", true), ("blind", blind)):
        y = raw["r"]
        plus, minus = complementary(y, raw[a])
        if fixed:
            high, low = plus, minus
            labels = ("fixed_plus", "fixed_minus")
        else:
            high, low = orient(y, plus, minus, sign)
            labels = ("double", "flat")
        prefix = "" if tag == "true" else "blind_"
        configs[prefix+labels[0]], configs[prefix+labels[1]] = high, low
        hi, lo = delta(high), delta(low)
        details[labels[0]+"_"+tag] = hi
        details[labels[1]+"_"+tag] = lo
        details["directed_"+tag] = hi-lo if fixed else sign*(hi-lo)
        details["dose2_"+tag] = raw[a][..., -1].sum(axis=(1, 2))
        for j, side in enumerate(SIDES):
            for k, g in enumerate(REGIONS):
                details["ratio_"+tag+"_"+side+g.upper()] = raw[a][:, j, k, -2]/y[:, j, k, -2]
    for j, i in enumerate(ids):
        tabs["doses"].append(dict(pair_id=i, **pairs[i], **head,
            **{k: x[j] if np.isfinite(x[j]) else "" for k, x in details.items()}))
    target = float(expected.sum())
    shift = details["directed_true"]
    positive = int((np.isfinite(shift) & (shift > 0)).sum())
    actual = float(shift.sum()) if np.isfinite(shift).all() else None
    ratio = actual/target if target > 0 and actual is not None else None
    t, b = (float(details["dose2_"+tag].sum()) for tag in ("true", "blind"))
    l2 = math.sqrt(b/t) if t > 0 else None
    checks = dict(shift_ok=ratio is not None and .90 <= ratio <= 1.10,
                  positive_ok=positive/len(ids) >= .90, dose_ok=l2 is not None and .90 <= l2 <= 1.10)
    distribution = {}
    def describe(tag, values):
        keep = np.isfinite(values)
        distribution[tag+"_n"] = int(keep.sum())
        for q in (50,95,100):
            distribution[tag+"_p"+str(q)] = float(np.percentile(values[keep],q)) if keep.any() else None

    if not fixed:
        describe("flat_error", np.abs(details["flat_true"]))
        describe("double_error", np.abs(details["double_true"]-2*base))
    with np.errstate(divide="ignore", invalid="ignore"):
        for tag in ("true","blind"):
            imbalance = [np.abs(np.log(details["ratio_"+tag+"_"+s+"T"]/details["ratio_"+tag+"_"+s+"P"]))/2
                         for s in SIDES]
            describe("log_geom_gap_"+tag, np.concatenate(imbalance))
        describe("blind_over_true", np.sqrt(details["dose2_blind"]/details["dose2_true"]))
    tabs["geometry"].append(dict(**head, **distribution, n=len(ids), expected=target, actual=actual, ratio=ratio,
        positive=positive, positive_rate=positive/len(ids), true_dose2=t, blind_dose2=b, l2_ratio=l2,
        undefined_true=int((~np.isfinite(shift)).sum()),
        undefined_blind=int((~np.isfinite(details["directed_blind"])).sum()),
        **{k: int(v) for k, v in checks.items()}, passed=int(all(checks.values()))))
    return configs


def strata(ids, pairs, sign, centered, cameras):
    mixed = np.bincount(cameras, weights=centered["qwen"]**2)[cameras] > 0
    masks = dict(all=np.ones(len(ids), bool), tiny=np.array([pairs[i]["bin"] == "tiny" for i in ids]),
                 QS=np.array([pairs[i]["code"] == "QS" for i in ids]),
                 same=sign["ad"]*sign["qwen"] > 0, opposite=sign["ad"]*sign["qwen"] < 0,
                 qwen_constant=~mixed, qwen_mixed=mixed)
    for m in MODELS:
        masks.update({m+"_pos": sign[m] > 0, m+"_neg": sign[m] < 0, m+"_tie": sign[m] == 0})
    return {k: v for k, v in masks.items() if v.any()}


def transitions(tabs, m, s, configs, scores, masks):
    """Numerators count observed first answers. No transitions on centered weights."""
    compare = [("r", "x"), *((a, "r") for a in configs if a not in ("x", "r")),
               ("double", "flat"), ("blind_double", "blind_flat"),
               ("fixed_plus", "fixed_minus"), ("blind_fixed_plus", "blind_fixed_minus"),
               ("fixed_qwen_high", "fixed_qwen_low"), ("blind_fixed_qwen_high", "blind_fixed_qwen_low")]
    for j, g in enumerate(REGIONS):
        for name, mask in masks.items():
            head = dict(model=m, support=s, stratum=name, region=g, n=int(mask.sum()))
            for a, z in scores.items():
                flags = [side+"_"+k for side in SIDES for k in FLAGS]
                totals = {k: int(z[k][mask, j].sum()) for k in (*flags, "N_correct", "rank", "rank_tie")}
                for p, side in enumerate(SIDES):
                    totals[side+"_repeat_x"] = int((configs[a][mask, p, j, -2] == 0).sum())
                    totals[side+"_repeat_r"] = int((configs[a][mask, p, j, -1] == 0).sum())
                tabs["answers"].append(dict(head, arm=a, **totals))
            for a, ref in compare:
                for k in ("rank", "V_yes", "N_correct", "N_yes", "V_invalid", "N_invalid"):
                    before, after = (scores[arm][k][mask, j] for arm in (ref, a))
                    tabs["changes"].append(dict(head, contrast=a+"-"+ref, metric=k, reference=ref, arm=a,
                        before=int(before.sum()), after=int(after.sum()), added=int((after > before).sum()),
                        lost=int((after < before).sum())))


def contrasts(scores, sign, centered):
    """T and P contrasts on complete, scored four-cell configurations. E is T minus P."""
    cols = {a: np.stack([z[k] for k in METRICS], axis=2) for a, z in scores.items()}
    result = {"r-x": cols["r"]-cols["x"]}
    for a in cols:
        if a not in ("r", "x"):
            result[a+"-r"] = cols[a]-cols["r"]
    for a in ("double", "flat", "blind_double", "blind_flat"):
        result[a+"-x"] = cols[a]-cols["x"]
    result["J"] = cols["double"]-cols["flat"]
    result["J_blind"] = cols["blind_double"]-cols["blind_flat"]
    result["J_net"] = result["J"]-result["J_blind"]
    result["J-half"] = result["J"]-.5*result["r-x"]
    result["flat-half"] = result["flat-x"]-.5*result["r-x"]
    for suffix, prefix in (("", ""), ("_blind", "blind_")):
        fixed = cols[prefix+"fixed_plus"]-cols[prefix+"fixed_minus"]
        result["fixed_plus"+suffix] = fixed
        for m in MODELS:
            result["fixed_"+m+suffix] = sign[m][:, None, None]*fixed
            result["center_"+m+suffix] = centered[m][:, None, None]*fixed
        require(np.array_equal(result["fixed_qwen"+suffix],
                cols[prefix+"fixed_qwen_high"]-cols[prefix+"fixed_qwen_low"]), "fixed orientation")
    for c in ("fixed_plus", "fixed_qwen", "fixed_ad", "center_qwen", "center_ad"):
        result[c+"_net"] = result[c]-result[c+"_blind"]
    return {k: np.concatenate([x, x[:, :1]-x[:, 1:]], axis=1) for k, x in result.items()}


def examples(tabs, ids, pairs, m, s, values, sign, centered):
    weights = {**{model+"_sign": x for model, x in sign.items()},
               **{model+"_center": x for model, x in centered.items()}}
    for c, x in values.items():
        head = dict(model=m, support=s, contrast=c)
        for j, i in enumerate(ids):
            tabs["examples"].append(dict(pair_id=i, **pairs[i], **head, **{k: v[j] for k, v in weights.items()},
                **{term+"_"+k: x[j, t, p] for t, term in enumerate(TERMS) for p, k in enumerate(METRICS)}))
        for k in PRIMARY:
            p = METRICS.index(k)
            y, orig = x[:, 2, p], values["r-x"][:, 2, p]
            tabs["counter"].append(dict(head, metric=k, n=len(ids), positive=int((y > 0).sum()),
                zero=int((y == 0).sum()), negative=int((y < 0).sum()),
                original_positive=int((orig > 0).sum()), positive_to_negative=int(((orig > 0) & (y < 0)).sum()),
                original_negative=int((orig < 0).sum()), negative_to_positive=int(((orig < 0) & (y > 0)).sum()),
                worst=ids[y.argmin()] if y.min() < 0 else "", minimum=y.min(),
                best=ids[y.argmax()] if y.max() > 0 else "", maximum=y.max()))


def analyze(tabs, ids, pairs, data, s, products, groups, cameras, weights):
    raw = {m: arrays(ids, data, m, s) for m in MODELS}
    base = {m: delta(raw[m]["r"]) for m in MODELS}
    require(all(np.isfinite(x).all() for x in base.values()), "nonfinite baseline delta")
    sign = {m: np.sign(x) for m, x in base.items()}
    centered = {m: center(x, cameras) for m, x in sign.items()}
    masks = strata(ids, pairs, sign, centered, cameras)
    values, cols = {}, {}
    for m in MODELS:
        configs = dict(raw[m])
        for fixed in (False, True):
            configs.update(geometry(tabs, ids, pairs, m, s, raw[m], base[m], sign[m], fixed))
        for prefix in ("", "blind_"):
            high, low = orient(configs["r"], configs[prefix+"fixed_plus"], configs[prefix+"fixed_minus"], sign["qwen"])
            configs[prefix+"fixed_qwen_high"], configs[prefix+"fixed_qwen_low"] = high, low
        scores = {a: metrics(x) for a, x in configs.items()}
        transitions(tabs, m, s, configs, scores, masks)
        values[m] = contrasts(scores, sign, centered)
        examples(tabs, ids, pairs, m, s, values[m], sign, centered)
        for c, x in values[m].items():
            for t, term in enumerate(TERMS):
                for p, k in enumerate(METRICS):
                    cols[m, s, c, term, k] = x[:, t, p]
                    if m == "qwen" and k in CROSS:
                        cols["ad-qwen", s, c, term, k] = values["ad"][c][:, t, p]-x[:, t, p]
    matrix = np.column_stack(list(cols.values()))
    require(np.isfinite(matrix).all(), "nonfinite contrast")
    for name, mask in dict(masks, product_equal=masks["all"]).items():
        # C1 aggregation uses the same draws for each column, in blocks of 128.
        estimates(tabs, list(cols), matrix, groups, products, weights, name, mask)


def decisions(main, geometry_rows):
    cells = {(z["model"], z["support"], z["contrast"], z["term"], z["metric"]): z
             for z in main if z["stratum"] == "all"}
    ok = {(z["model"], z["support"], z["mode"]): z["passed"] for z in geometry_rows}

    def dose(mode, m):
        return all(ok[m, s, mode] for s in SUPPORTS)

    def both(m, c, k, field="lo", term="E"):
        return all(cells[m, s, c, term, k][field] > 0 for s in SUPPORTS)

    out = defaultdict(list)
    for mode in ("adaptive", "fixed"):
        checks = {m: int(dose(mode, m)) for m in MODELS}
        out["dose_gate"].append(dict(mode=mode, **checks, passed=int(all(checks.values()))))
    adaptive, fixed = (z["passed"] for z in out["dose_gate"])
    for m in MODELS:
        for k in PRIMARY:
            size = k == "D" or all(cells[m, s, "J", "E", k]["value"] >= .02 for s in SUPPORTS)
            checks = dict(size=int(size), J_lower=int(both(m, "J", k)), J_net_lower=int(both(m, "J_net", k)),
                          T_positive=int(both(m, "J", k, "value", "T")))
            head = dict(model=m, metric=k, own_dose=int(dose("adaptive", m)), all_dose=adaptive)
            out["decision"].append(dict(head, **checks, passed=int(adaptive and all(checks.values()))))
            residual = dict(original_positive=int(both(m, "r-x", k, "value")),
                J_below_half=int(all(cells[m, s, "J-half", "E", k]["hi"] < 0 for s in SUPPORTS)),
                flat_lower=int(both(m, "flat-x", k)))
            partial = adaptive and all(residual.values())
            majority = both(m, "flat-half", k)
            out["residual"].append(dict(head, **residual, passed=int(partial), flat_half_lower=int(majority),
                                        majority=int(partial and majority)))
    centered_ad = both("ad", "center_qwen_net", "D")
    for k in ("rank", "yes_sep"):
        raw = both("ad-qwen", "center_qwen", k)
        net = both("ad-qwen", "center_qwen_net", k)
        own = both("ad", "center_qwen", k)
        own_net = both("ad", "center_qwen_net", k)
        relative = fixed and centered_ad and net
        out["transfer"].append(dict(metric=k, all_dose=fixed, centered_ad_net_lower=int(centered_ad),
            diff_lower=int(raw), diff_net_lower=int(net), passed=int(relative),
            own_lower=int(own), own_net_lower=int(own_net),
            own_and_relative=int(relative and raw and own and own_net)))
    for m, s, c, term, k in cells:
        if m == "ad-qwen" and s == SUPPORTS[0]:
            out["model_diff"].append(dict(contrast=c, term=term, metric=k,
                ad_higher=int(both(m, c, k, term=term)),
                qwen_higher=int(all(cells[m, r, c, term, k]["hi"] < 0 for r in SUPPORTS))))
    return out


def summarize(pairs, data, draws=DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    cameras = np.unique([(pairs[i]["product"], pairs[i]["camera"]) for i in ids],
                        axis=0, return_inverse=True)[1].reshape(-1)
    weights = bootstrap(len(products), draws, SEED)
    tabs = defaultdict(list)
    for s in SUPPORTS:
        analyze(tabs, ids, pairs, data, s, products, groups, cameras, weights)
    tabs.update(decisions(tabs["main"], tabs["geometry"]))
    return tabs


def run(root, out):
    require(__debug__ and out == root/"summary/magnitude-stats" and not out.exists(), "fresh V4 output only")
    folder = root/"summary/magnitude"
    proof = {}
    meta = json.loads(read(folder/"audit.json", proof))
    raw = read(folder/"cases.csv", proof)
    require(meta["manifest"] == X_MANIFEST and meta["n"] == X_GRAPH["pairs"] and
            meta["stage"] == "magnitude01" and meta.get("root", str(root)) == str(root) and
            sha(raw) == meta["sha"]["cases.csv"], "V4 source audit")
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
    modules = ("inc_magnitude_stats", "inc_recipient_stats", "inc_restore_input", "inc_cascade",
               "inc_fuse", "inc_fuse_stats", "inc_account", "config", "runlog")
    gates = {k: tabs[k] for k in ("geometry", "dose_gate", "decision", "residual", "transfer")}
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), inputs=proof,
        manifest=X_MANIFEST, stage="magnitude-stats", n=len(pairs), draws=DRAWS, seed=SEED, numpy=np.__version__,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs}, **gates,
        scope="V4 offline diagnostic on exposed X, label-defined T/P/U, 576 support rows, all U, no comparison rows.",
        inference="Pair means. Paired percentile 95% CIs using sorted whole products with replacement, redrawing "
                  "draws with fewer than two distinct products and omitting empty subset draws. Same draws for "
                  "every column and support. product_equal averages product means. Tiny and QS refer to V. "
                  "Sign groups use r per support. Same/opposite exclude ties. No multiplicity adjustment.",
        geometry_rule="A=mean absolute distance to x. dose2=squared Frobenius distance to r. Log-ratio delta "
                      "is log(VT/VP)-log(NT/NP) from A. Doses report A/A(r) per side and region. Directed "
                      "change is sign(delta)*(double-flat) for adaptive and plus-minus for fixed. Require "
                      "sum divided by 2*sum(abs(delta)) or .32*n respectively and sqrt(sum(blind dose2)/"
                      "sum(true dose2)) both in [.90,1.10], at least 90% positive. Undefined actual deltas "
                      "are blank. All four model-support cells must pass for the relevant mode.",
        effects="First compute D=V_m-N_m, C=(V_m+N_m)/2, rank=1(D>0), yes_sep=V_yes-N_yes on each complete "
                "configuration. Rates are fractions. E=T-P. J=double-flat. J-half=J-.5*(r-x). fixed_plus "
                "is J+ (keep VT,NP minus keep VP,NT). fixed_MODEL multiplies this by sign(delta_MODEL), "
                "center_MODEL by that sign minus its product-camera mean on all 351 pairs before subsetting. "
                "_blind keeps the r signs. _net subtracts the matched blind contrast. ad-qwen subtracts "
                "on the same pair for rank, V_yes, N_yes and yes_sep only.",
        trace="x closed, r open, h/b adaptive true/blind, f/d fixed true/blind. In answers and changes "
              "fixed_plus denotes the configuration keeping VT,NP. fixed_qwen_high/low order the complementary "
              "configurations by Qwen sign. Zero sign gives r in both. Changes count observed transitions "
              "from reference to arm. N_yes is false alarm, N_correct excludes invalids. Counter rows compare "
              "the sign of E against E(r-x). Worst and best use sorted pair ID to break ties.",
        gates="Both supports separately, all pairs. Adaptive J and J_net E lower >0 and J T point >0. Rank "
              "and Yes separation also require J E >=.02. Only majority supports over half remaining and requires flat-half lower >0. "
              "Residual passed alone requires original E positive points, "
              "J-half E upper <0 and flat-x E lower >0. Transfer requires fixed center_qwen_net AD E D "
              "and paired AD-Qwen E rank or yes_sep lower >0. This is relative only. own_and_relative also "
              "requires positive AD lower bounds with and without blind subtraction, and the raw model gap."))
    print(out, {k: len(v) for k, v in tabs.items()}, gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
