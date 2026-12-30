"""V7. Product-paired inference for Qwen outside-window competition in the X cohort."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_camera_stats as camera, inc_stats as stats, inc_terminal_stats as terminal
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_compete_op import ARMS as EDITS
from .inc_fuse import require
from .inc_parent import auc
from .inc_score import folds
from .runlog import write_json

DRAWS, SEED = 4000, 42
ARMS = ("a", *EDITS)
SUPPORTS, QUESTIONS, IDENTITY = terminal.SUPPORTS, terminal.QUESTIONS, terminal.IDENTITY
TASKS = ("type", "location")
EVENTS = (*terminal.CORRECT, "N_yes", "rank", "pair_tie", "hit10", "fp10", "frozen_hit10", "frozen_fp10",
          *(k+"_"+f for k in TASKS for f in ("rank1", "beats_normal")))
MARGINS = ("v", "n", "D", "C", "within_auc", "yes_gap",
           *(k+"_"+f for k in TASKS for f in ("E", "E_control", "E_gap")))
COMPARISONS = [(a, "a") for a in EDITS] + [("y", a) for a in EDITS if a != "y"]


def check_case(z):
    require(all(z[k] for k in IDENTITY), "missing identity")
    v, n = float(z["v"]), float(z["n"])
    require(np.isfinite([v, n]).all() and v-n == float(z["D"]) and (v+n)/2 == float(z["C"])
            and z["rank"] == str(int(v > n)), "margin identity")
    for q in QUESTIONS:
        truth, pred = z[q+"_truth"], z[q+"_pred"]
        if q.endswith("binary"):
            require(truth == ("Yes" if q[0] == "V" else "No") and pred in ("Yes", "No", ""),
                    "binary label")
        else:
            require((len(truth) == 1 and (not pred or len(pred) == 1) and np.isfinite(float(z[q+"_gate"])))
                    if truth else not z[q+"_gate"], "choice label or gate")
        if truth:
            require(z[q] == str(int(pred == truth)) and
                    all(z[q+"_"+f] in ("0", "1") for f in ("tie", "library_changed")), "score")
        else:
            require(q == "V_location" and not any((z[q], pred, z[q+"_tie"], z[q+"_library_changed"])),
                    "absent question")
    for key, left, right in (("both_binary", "V_binary", "N_binary"), ("V_joint", "V_type", "V_location"),
                             ("N_joint", "N_type", "N_location")):
        require(z[key] == (str(int(z[left])*int(z[right])) if z[right] else ""), "joint")
    for k in TASKS:
        e, control, top, beats = (z[k+"_"+f] for f in ("E", "E_control", "rank1", "beats_normal"))
        if z["V_"+k]:
            x, y = float(e), float(control)
            require(np.isfinite([x, y]).all() and top == str(int(x > 0)) and beats == str(int(x > y)),
                    "forced margin")
        else:
            require(not any((e, control, top, beats)), "forced mask")


def load(stream, arms=ARMS):
    """Shared exact 360-pair, 2128-question crossing for V7 and C7."""
    data = {(s, a): {} for s in SUPPORTS for a in arms}
    identity = {}
    reader = csv.DictReader(stream)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "invalid header")
    for z in reader:
        key, i = (z["support"], z["arm"]), z["pair_id"]
        require(z["model"] == "qwen" and key in data and None not in z and None not in z.values(), "case key")
        require(i not in data[key], "duplicate pair")
        check_case(z)
        meta = tuple(z[k] for k in (*IDENTITY, *(q+"_truth" for q in QUESTIONS)))
        require(identity.setdefault(i, meta) == meta, "cohort drift")
        data[key][i] = z
    require(len(identity) == 360 and all(rows.keys() == identity.keys() for rows in data.values()), "coverage")
    ids = sorted(identity)
    rows = {k: [group[i] for i in ids] for k, group in data.items()}
    base = rows["R1", "a"]
    require(sum(bool(z["V_location"]) for z in base) == 328, "expected 2128 questions per arm/support")
    counts = Counter((z["product"], z["batch"], z["camera"]) for z in base)
    require(len(counts) == 180 and set(counts.values()) == {2} and len({z["product"] for z in base}) == 18
            and {z["batch"] for z in base} == set(camera.SPLITS)
            and {z["camera"] for z in base} == {"C1", "C2", "C3", "C4", "C5"}, "unbalanced X")
    return rows


def measure(rows, g, batch, w, frozen=None):
    """Keep whole products together. Both batches contribute to the same within-product AUROC."""
    def column(k):
        return np.array([float(z[k]) if z[k] else np.nan for z in rows])
    x = {k: column(k) for k in (*terminal.CORRECT, "v", "n", "D", "C", "rank")}
    v, n = x["v"], x["n"]
    x["N_yes"] = np.array([z["N_binary_pred"] == "Yes" for z in rows], float)
    x["yes_gap"] = x["V_binary"] - x["N_yes"]
    x["pair_tie"] = (v == n).astype(float)
    for k in TASKS:
        for field in ("E", "E_control", "rank1", "beats_normal"):
            x[k+"_"+field] = column(k+"_"+field)
        x[k+"_E_gap"] = x[k+"_E"] - x[k+"_E_control"]
    sizes = np.bincount(g)
    require(len(set(sizes)) == 1 and len(sizes) == w.shape[1], "unequal product sizes")
    # Integer half-win counts avoid a spurious positive CI boundary on exact ties.
    wins = np.empty(len(g))
    for j in range(len(sizes)):
        mask = g == j
        diff = v[mask, None] - n[mask]
        wins[mask] = (2*(diff > 0) + (diff == 0)).sum(1)
        require(np.isclose(wins[mask].mean()/(2*sizes[j]), auc(v[mask], n[mask])), "product AUROC")
    x["within_auc"] = wins/(2*sizes[0])
    limits = {k: t for k, t in camera.thresholds(n, g, batch, w).items() if k[2] == 10}
    rates, flags = camera.gates(n, v, g, batch, w, limits)
    for b in np.unique(batch):
        take = batch == b
        hit, fp, ts = folds(v[take], n[take], g[take], .10)
        require(np.array_equal(flags["hit10"][take], hit) and np.array_equal(flags["fp10"][take], fp)
                and np.array_equal(flags["t10"][take], [ts[j] for j in g[take]]), "10% fold mismatch")
    ref_rates, ref_flags = ((rates.copy(), flags) if frozen is None else camera.gates(n, v, g, batch, w, frozen))
    for key in ("hit10", "fp10"):
        x[key], x["frozen_"+key] = flags[key], ref_flags[key]
        rates["frozen_"+key] = ref_rates[key]
    rates["within_auc"] = stats.weighted(wins, g, w)/(2*sizes[0])
    estimates = {}
    for k, values in x.items():
        draws = rates[k] if k in rates else stats.weighted(values, g, w)
        require(np.isclose(draws[0], np.nanmean(values)), "point estimate")
        estimates[k] = (draws, int(np.isfinite(values).sum()))
    return x, estimates, limits


def groups(rows):
    result = defaultdict(list)
    for i, z in enumerate(rows):
        for axis in ("product", "batch", "camera", "bin", "code"):
            result[axis, z[axis]].append(i)
    return result


def changes(x, ref, take, **head):
    for k in (*EVENTS, *MARGINS):
        a, b = x[k][take], ref[k][take]
        valid = np.isfinite(a)
        require(np.array_equal(valid, np.isfinite(b)), "mask drift")
        a, b = a[valid], b[valid]
        record = dict(head, metric=k, n=len(a))
        if k in EVENTS:
            record.update(before=int(b.sum()), after=int(a.sum()), added=int((a > b).sum()), lost=int((a < b).sum()))
        if len(a):
            record.update(value=a.mean(), base=b.mean(), delta=(a-b).mean())
        yield record


def flips(rows, x, ref, **head):
    for i, z in enumerate(rows):
        changed = {k: int(x[k][i]-ref[k][i]) if np.isfinite(x[k][i]) else None for k in EVENTS}
        if any(changed.values()):
            delta = {k+"_delta": x[k][i]-ref[k][i] if np.isfinite(x[k][i]) else None for k in MARGINS}
            yield dict(head, **{k: z[k] for k in IDENTITY}, **changed, **delta)


def decision(contrasts):
    """Use points for directional checks and paired lower bounds only where stipulated."""
    result = []
    for s in SUPPORTS:
        c = {(r["reference"], r["metric"]): r for r in contrasts if r["support"] == s and r["arm"] == "y"}
        def point(k):
            return c["a", k]["value"]
        def beats(a):
            bound = "value" if a in ("q", "w") else "lo"
            return c[a, "within_auc"][bound] > 0 and c[a, "hit10"]["value"] > 0
        rules = dict(raw_fp=point("N_yes") <= -.02+1e-12, raw_hit=point("V_binary") >= 0,
                     hit10=point("hit10") >= .03-1e-12, fp10=point("fp10") <= .01+1e-12,
                     auc=c["a", "within_auc"]["lo"] > 0)
        rules["binary"] = all(rules.values())
        rules.update({"vs_"+a: beats(a) for a in "mesqwd"})
        rules["row"] = rules["binary"] and all(rules["vs_"+a] for a in "mes")
        rules["normal_dose"] = rules["row"] and rules["vs_q"] and rules["vs_w"]
        rules["direction"] = rules["row"] and rules["vs_d"]
        for side in ("V", "N"):
            rules[side+"_safe"] = all(point(side+"_"+k) >= -.02-1e-12 for k in (*TASKS, "joint"))
        rules["three"] = rules["binary"] and rules["V_safe"] and rules["N_safe"]
        result.append(dict(support=s, **{k: int(v) for k, v in rules.items()}))
    result.append(dict(support="both", **{k: min(r[k] for r in result) for k in rules}))
    return result


def analyze(path, draws=DRAWS):
    with path.open(newline="") as stream:
        rows = load(stream)
    base = rows["R1", "a"]
    products, g = np.unique([z["product"] for z in base], return_inverse=True)
    batch = np.array([z["batch"] for z in base])
    w = stats.bootstrap(len(products), draws, SEED)
    strata, out = groups(base), defaultdict(list)
    for s in SUPPORTS:
        head = dict(model="qwen", support=s)
        x, estimates, frozen = {}, {}, None
        for a in ARMS:
            group = rows[s, a]
            x[a], estimates[a], limits = measure(group, g, batch, w, frozen)
            if a == "a":
                frozen = limits
            out["arms"].extend(terminal.intervals(estimates[a], **head, arm=a))
            out["answers"].extend(terminal.answers(group, **head, arm=a))
            for (b, j, _), t in limits.items():
                donors = x[a]["n"][(batch == b) & (g != j)]
                out["thresholds"].append(dict(**head, arm=a, batch=b, held=products[j], donors=len(donors),
                    fp=int((donors > t[0]).sum()), ties=int((donors == t[0]).sum()), t10=t[0]))
        for a, ref in COMPARISONS:
            key = dict(head, arm=a, reference=ref)
            diff = terminal.subtract(estimates[a], estimates[ref])
            out["contrasts"].extend(terminal.intervals(diff, **key))
            out["changes"].extend(changes(x[a], x[ref], slice(None), **key))
            out["flips"].extend(flips(base, x[a], x[ref], **key))
            if a == "y":
                for (axis, level), take in strata.items():
                    out["strata"].extend(changes(x[a], x[ref], take, **key, axis=axis, level=level, pairs=len(take)))
    out["decision"] = decision(out["contrasts"])
    return out


def run(root, out):
    require(__debug__ and out == root/"summary/compete-stats" and not out.exists(), "fresh V7 output only")
    folder = root/"summary/compete"
    audit, path = folder/"audit.json", folder/"cases.csv"
    proof = {str(p): digest(p) for p in (audit, path)}
    meta = json.loads(audit.read_bytes())
    require(meta["manifest"] == X_MANIFEST and meta["stage"] == "compete01" and meta["n"] == 360
            and meta["sha"][path.name] == proof[str(path)], "source audit")
    result = analyze(path)
    require(all(digest(p) == proof[str(p)] for p in (audit, path)), "input changed")
    out.mkdir()
    for k, rows in result.items():
        if rows:
            table(out/(k+".csv"), rows)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=X_MANIFEST, inputs=proof,
        stage=meta["stage"], modules={str(p): digest(p) for p in
            (__file__, camera.__file__, stats.__file__, terminal.__file__)},
        sha={p.name: digest(p) for p in sorted(out.glob("*.csv"))}, n=360, questions_per_arm_support=2128,
        draws=DRAWS, seed=SEED, decision=result["decision"],
        inference="Exploratory percentile 95% intervals. Resample 18 whole products jointly across both batches, "
                  "supports and arms. Refit each arm's 10% threshold on other products' normals in the same batch "
                  "in each draw, strict >. frozen_ uses arm a thresholds in the corresponding draw. "
                  "within_auc pools batches per product with half ties. rank is strict within-pair V > N.",
        measures="Rates are fractions. v and n are Yes minus No log scores. N_yes counts only normal Yes. "
                 "Invalid answers are wrong. Omit absent questions. See upstream main.csv for alternate readings. "
                 "E_gap subtracts the normal's forced margin for the visible target from the visible margin.",
        contrasts="arm minus reference. Changes and strata report event counts and paired mean differences. "
                  "Added fp or N_yes is harm. Strata group by the visible member's metadata. within_auc retains "
                  "all normals of the same product. Flips list pair IDs with at least one event change.",
        decisions="Both supports required. y-a raw fp <= -.02, hit >= 0, hit10 >= .03, fp10 <= .01 and "
                  "within_auc lower bound > 0. Row also requires positive AUROC lower and hit10 point vs m/e/s. "
                  "Normal dose adds positive points vs q/w. Direction adds positive lower and point vs d to row. "
                  "Three questions require binary and type/location/joint drops <= .02 on V and N separately. "
                  "Statistical screens only. Inspect alpha variation, actual doses and shared shifts separately."))
    print(out, {k: len(v) for k, v in result.items()}, result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
