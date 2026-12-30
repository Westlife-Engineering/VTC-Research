"""U1. Paired cross-question effects from the accepted finite interventions."""
import argparse
from collections import defaultdict
import csv
from io import StringIO
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_stats
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import read, require, sha
from .runlog import write_json

DRAWS, SEED = 4000, 42
SUPPORTS = ("R1", "R2")
ROLES = ("visible", "normal")
TARGETS = ("b", "t", "l", "ts", "ls")
SOURCES = ("b", "t", "l", "j", "bt", "bl")
DONORS = ("b", "t", "l", "j")
ARMS = ("a", *(x+k for x in (*SOURCES, *("d"+s for s in DONORS)) for k in "+-"))
FLAGS = ("correct", "none", "invalid", "tie", "changed_tie", "strict_correct", "period_correct",
         "library_first_correct", "first_in_candidates")
FIELDS = ("score", "separation", *FLAGS)
META = ("product", "camera", "batch", "bin", "code", "donor_id")


def reading(z):
    require(all(str(z[k]) in ("0", "1") for k in FLAGS), "nonbinary flag")
    v = {k: int(z[k]) for k in FLAGS}
    normal = z["role"] == "normal"
    binary = z["target"] == "b"
    require(v["changed_tie"] <= v["tie"] and
            v["invalid"] + v["correct"] + (0 if normal else v["none"]) <= 1 and
            (not normal or v["correct"] == v["none"]) and
            (normal or not binary or v["correct"] + v["none"] + v["invalid"] == 1),
            "inconsistent answer flags")
    x, y = float(z["score"]), float(z["separation"])
    require(np.isfinite(x) and np.isfinite(y) and
            (not (normal or binary) or np.isclose(x, -y if normal else y, rtol=0, atol=1e-6)),
            "score or separation")
    return (x, y, *(v[k] for k in FLAGS))


def index(rows):
    meta, views, observed, predicted = {}, {}, {}, {}
    for z in rows:
        i, s, r, a, t = (z[k] for k in ("pair_id", "support", "role", "arm", "target"))
        key = s, r, a, t, i
        info = tuple(z[k] for k in META)
        require(i and s in SUPPORTS and r in ROLES and a in ARMS and t in TARGETS and key not in observed
                and z["view_id"] and all(info) and meta.setdefault(i, info) == info
                and views.setdefault((i, r), z["view_id"]) == z["view_id"], "case identity")
        observed[key] = reading(z)
        predicted[key] = z["pred"] or ""
        require(bool(predicted[key]) == (int(z["invalid"]) == 0), "parsed answer")
    require(len(meta) == 62 and len(set(views.values())) == 124 and len(observed) == 26040, "case coverage")
    groups = defaultdict(list)
    ids = sorted(meta)
    for i in ids:
        groups[meta[i][0]].append(i)
    require(len(groups) == 18, "product count")
    for group in groups.values():
        require(len(group) in (3, 4) and len({meta[i][1] for i in group}) == 1
                and [meta[i][-1] for i in group] == group[1:] + group[:1], "camera or donor cycle")
    by = {}
    for s, r in product(SUPPORTS, ROLES):
        by[s, r] = {}
        for a, t in product(ARMS, TARGETS):
            values = np.array([observed[s, r, a, t, i] for i in ids]).T
            by[s, r][a, t] = dict(zip(FIELDS, values))
            by[s, r][a, t]["pred"] = np.array([predicted[s, r, a, t, i] for i in ids])
    return by, np.array([meta[i][0] for i in ids])


def dose_check(audit):
    require(0 <= audit["max_drift"] <= .05 and 0 <= audit["max_norm_error"] <= .005 and
            .8/64 <= audit["min_angle"] <= audit["max_angle"] <= 1.2/64,
            "inspect nomination drift and angular dose before inference")


def load(root):
    folder = root/"summary/shared"
    hashes = {}
    audit = json.loads(read(folder/"audit.json", hashes))
    data = read(folder/"cases.csv", hashes)
    require(audit["manifest"] == X_MANIFEST and audit["source"] == str(root/"dataset")
            and audit["n"] == 62 and audit["sha"]["cases.csv"] == sha(data), "shared provenance")
    dose_check(audit)
    reader = csv.DictReader(StringIO(data.decode()))
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "column names")
    return *index(reader), hashes


def weights(labels):
    """Each draw repeats whole products. Keep per-item means even for unequal product sizes."""
    names, group = np.unique(labels, return_inverse=True)
    w = inc_stats.bootstrap(len(names), DRAWS, SEED)[:, group]
    return w


def intervals(w, **metrics):
    estimates = (w @ np.column_stack(list(metrics.values()))) / w.sum(axis=1, keepdims=True)
    require(np.isfinite(estimates).all(), "nonfinite effect")
    low, high = np.quantile(estimates[1:], [.025, .975], axis=0)
    return {key+suffix: float(v) for j, key in enumerate(metrics)
            for suffix, v in (("", estimates[0, j]), ("_lo", low[j]), ("_hi", high[j]))}


def changes(now, before):
    gain = int((now > before).sum())
    loss = int((now < before).sum())
    return dict(correct=int(now.sum()), base_correct=int(before.sum()), gain=gain, loss=loss, net=gain-loss)


def response(cur, base, mask):
    return dict(n=int(mask.sum()), **changes(cur["correct"][mask], base["correct"][mask]),
                score_delta=float((cur["score"] - base["score"])[mask].mean()) if mask.any() else "",
                none_delta=int((cur["none"] - base["none"])[mask].sum()))


def transitions(z, base):
    """None/No takes precedence over correctness for N. Other includes wrong Yes."""
    def which(v):
        return np.select([v[k].astype(bool) for k in ("invalid", "none", "correct")],
                         ["invalid", "none", "correct"], default="other")
    before, after = which(base), which(z)
    states = ("none", "correct", "other", "invalid")
    counts = {x+"_to_"+y: int(((before == x) & (after == y)).sum())
              for x, y in product(states, states)}
    require(sum(counts.values()) == len(before), "answer transitions")
    counts["other_option_swap"] = int(((before == "other") & (after == "other") &
                                        (base["pred"] != z["pred"])).sum())
    return counts


def answers(d, w, info, out):
    for a, t in product(ARMS, TARGETS):
        z, base = d[a, t], d["a", t]
        out.append(dict(info, arm=a, target=t, n=len(z["score"]),
                        score=z["score"].mean(), separation=z["separation"].mean(),
                        **{k: int(z[k].sum()) for k in FLAGS if k != "correct"},
                        **changes(z["correct"], base["correct"]), **transitions(z, base),
                        none_gain=int((z["none"] > base["none"]).sum()),
                        none_loss=int((z["none"] < base["none"]).sum()),
                        **intervals(w, score_delta=z["score"]-base["score"],
                                    separation_delta=z["separation"]-base["separation"],
                                    accuracy_delta=z["correct"]-base["correct"])))


def finite(d, source, target):
    plus, minus = d[source+"+", target], d[source+"-", target]
    return {k: (plus[k]-minus[k])/2 for k in ("score", "separation", "none", "correct")}


def contrasts(d, w, labels, info, out):
    for x, t in product(SOURCES, TARGETS):
        plus, minus, base = d[x+"+", t], d[x+"-", t], d["a", t]
        e = finite(d, x, t)
        metrics = dict(effect=e["score"], separation=e["separation"], none=e["none"], accuracy=e["correct"])
        if x in DONORS:
            donor = finite(d, "d"+x, t)
            metrics.update(donor=donor["score"], corrected=e["score"]-donor["score"],
                           separation_corrected=e["separation"]-donor["separation"])
        more = changes(plus["correct"], minus["correct"])
        header = dict(info, source=x, target=t)
        out["effects"].append(dict(header, n=len(labels), donor_available=x in DONORS,
            positive=int((e["score"] > 0).sum()), negative=int((e["score"] < 0).sum()),
            plus_correct=more["correct"], minus_correct=more["base_correct"],
            plus_gain_vs_minus=more["gain"], plus_loss_vs_minus=more["loss"],
            plus_net_vs_minus=more["net"], **intervals(w, **metrics)))
        if t not in ("b", "ts", "ls"):
            continue
        if x in ("b", "t", "l") and x != t[0]:
            for split, q in (("source", x), ("target", t)):
                for correct in (0, 1):
                    mask = d["a", q]["correct"] == correct
                    out["strata"].append(dict(header, split=split, baseline_correct=correct,
                        products=len(np.unique(labels[mask])),
                        effect=e["score"][mask].mean() if mask.any() else "",
                        corrected=metrics["corrected"][mask].mean() if mask.any() else "",
                        **response(plus, base, mask)))
        if info["role"] == "visible":
            for p in np.unique(labels):
                mask = labels == p
                out["product"].append(dict(header, product=p, effect=e["score"][mask].mean(),
                    corrected=metrics["corrected"][mask].mean() if x in DONORS else "",
                    **response(plus, base, mask)))


def mixture(d, info, out):
    for y, suffix in product(("t", "l"), ("s", "")):
        t = y+suffix
        for x in ("bt", "bl", "j"):
            a = x+"+"
            row = dict(info, pair="b"+y, target=t, arm=a, n=len(d[a,t]["score"]))
            for k, q in (("b", "b"), ("other", t)):
                cur, base = d[a,q], d["a",q]
                row[k+"_delta"] = float((cur["score"]-base["score"]).mean())
                row.update({k+"_"+name: v for name, v in changes(cur["correct"], base["correct"]).items()})
            def joint(arm):
                return d[arm,"b"]["correct"] * d[arm,t]["correct"]
            row.update({"joint_"+k: v for k, v in changes(joint(a), joint("a")).items()})
            row["improves"] = (row["b_delta"] > 0 and row["other_delta"] > 0 and
                               row["b_net"] >= 0 and row["other_net"] >= 0)
            out.append(row)


def decisions(out):
    """Intersect directed tests, never average supports, menus, questions or arms."""
    def lookup(table_name, *keys):
        return {tuple(z[k] for k in keys): z for z in out[table_name] if z["role"] == "visible"}
    e = lookup("effects", "support", "source", "target")
    a = lookup("answers", "support", "arm", "target")
    m = lookup("mixture", "support", "arm", "target")
    for y in ("t", "l"):
        pair = "b"+y
        rows = []
        for s in SUPPORTS:
            for x, t in (("b", y+"s"), (y, "b")):
                cross = e[s,x,t]
                own = e[s,x,x]
                z = a[s,x+"+",t]
                rows.append(dict(pair=pair, support=s, source=x, target=t, n=z["n"],
                    **{k: cross[k] for k in ("effect", "effect_lo", "effect_hi", "donor",
                                            "corrected", "corrected_lo", "corrected_hi")},
                    self_effect=own["effect"], self_lo=own["effect_lo"], self_ok=own["effect_lo"] > 0,
                    negative=cross["effect_hi"] < 0, negative_corrected=cross["corrected_hi"] < 0,
                    positive=cross["effect_lo"] > 0, positive_corrected=cross["corrected_lo"] > 0,
                    **{k: z[k] for k in ("score_delta", "base_correct", "correct", "gain", "loss", "net")}))
        out["primary"].extend(rows)
        checks = {k: all(r[k] for r in rows) for k in
                  ("self_ok", "negative", "negative_corrected", "positive", "positive_corrected")}
        conflict = checks["self_ok"] and checks["negative"] and checks["negative_corrected"]
        benefit = checks["self_ok"] and checks["positive"] and checks["positive_corrected"]
        losses = all(z["net"] < 0 for z in rows)
        gains = all(z["net"] > 0 for z in rows)
        mix, alt, joint = (all(m[s,arm,y+"s"]["improves"] for s in SUPPORTS)
                           for arm in (pair+"+", "bt+" if y == "l" else "bl+", "j+"))
        out["decision"].append(dict(pair=pair, **checks, local_conflict=conflict, local_transfer=benefit,
            cross_net_loss=losses, cross_net_gain=gains, harmful_candidate=conflict and losses,
            pair_mix_improves=mix, other_mix_improves=alt, j_improves=joint,
            prefer_split=conflict and losses and not (mix or alt or joint)))


def summarize(by, labels):
    out = defaultdict(list)
    w = weights(labels)
    for s, r in product(SUPPORTS, ROLES):
        d = by[s, r]
        info = dict(support=s, role=r)
        answers(d, w, info, out["answers"])
        contrasts(d, w, labels, info, out)
        mixture(d, info, out["mixture"])
    decisions(out)
    return out


def run(root, out):
    require(__debug__ and out == root/"summary/shared-stats" and not out.exists(), "new private destination")
    by, labels, hashes = load(root)
    records = summarize(by, labels)
    out.mkdir()
    for name, rows in records.items():
        table(out/(name+".csv"), rows)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=X_MANIFEST,
        inputs=hashes, modules={str(p): digest(p) for p in (__file__, inc_stats.__file__)},
        sha={f.name: digest(f) for f in sorted(out.glob("*.csv"))},
        rows={k: len(v) for k,v in records.items()}, decision=records["decision"],
        n=len(labels), products=len(set(labels)), cases=26040, missing=0, seed=SEED, draws=DRAWS,
        ci="Paired 95% percentile. Resample whole products with replacement, weight by item count.",
        effects="Half (+ minus -), original signs. Corrected subtracts the donor half-difference per item. "
                "No donor exists for bt/bl. Separation is Yes-No or concrete minus none, on either side.",
        answers="Raw counts. Gain/loss/net and deltas vs a for the same target, except effects (+ vs -). "
                "None means No on b. Transition states prioritize None over correct for N. "
                "Library first correctness scores only the top token, including on option questions. "
                "Empty strata show n=0 with no mean. Strata and product use + vs a.",
        primary="Visible b to ts/ls and t/l to b. Both directions and both supports. Self lower bound >0 "
                "on original source. Raw and corrected cross intervals strictly negative for conflict or "
                "positive for transfer. No answer gate for local transfer.",
        split="Conflict plus strictly negative net correct counts on every directed + vs a. Deprioritize "
              "if a fixed bt+, bl+ or j+ improves both mean scores and neither correct count falls "
              "on both supports (b and ts/ls). Original target menus are secondary. Discovery only."))
    print(out, {k: len(v) for k,v in records.items()}, records["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.out.resolve())
