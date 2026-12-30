"""O5. Paired camera advantages under changes to normal-row history, X discovery only."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

import numpy as np

from .config import EXP, NO, YES, digest
from .inc_account import table
from .inc_camera_inputs import allocation
from .inc_camera_stats import gates, thresholds
from .inc_cascade import X_MANIFEST
from .inc_fuse import cohort, read, require, sha
from .inc_parent import auc
from .inc_stats import bootstrap, weighted
from .runlog import write_json

MODELS = ("ad", "qwen")
SUPPORTS = ("R1", "R2")
MODES = ("same", "shift")
ARMS = ("a", "b", "s", "r")
ROLES = ("visible", "normal")
DONORS = dict(zip(product(SUPPORTS, MODES), "abcd", strict=True))  # J7 camera IDs, independent of O5 arms
META = ("product", "batch", "camera", "bin", "code")
FLAGS = ("yes", "invalid", "tie", "changed_tie")
READINGS = ("strict", "period", "library")
SENSITIVITY = tuple(r+"_"+k for r in READINGS for k in ("yes", "invalid"))
KEY = ("pair_id", "model", "support", "camera_mode", "arm", "role")
MARGINS = ("mV", "mN", "D", "C", "N_contrib_minus_V")
DRAWS, SEED = 4000, 42


def readings(z, yes, invalid, changed):
    """Cross-check inc_gain_check.decode fields, retaining distinct parsing rules."""
    first = "" if invalid else ("Yes" if yes else "No")
    truth = "Yes" if z["role"] == "visible" else "No"
    require(z.get("pred", first) == first and z.get("truth", truth) == truth
            and int(z.get("correct", first == truth)) == int(first == truth), "first-token parsing")
    if not any(k in z for k in READINGS):
        return ()
    require(all(z.get(k) in ("", "No", "Yes") for k in READINGS)
            and (not z["strict"] or z["strict"] == z["period"])
            and (z["library"] != first) == bool(changed), "alternative readings")
    if "first_token" in z and "library_token" in z:
        binary = {YES: "Yes", NO: "No"}
        require(binary.get(int(z["first_token"]), "") == first
                and binary.get(int(z["library_token"]), "") == z["library"], "first or library token")
    return tuple(int(z[k] == v) for k in READINGS for v in ("Yes", ""))


def index(rows, pairs, donors, arms=ARMS):
    """Join by physical question, including the exact camera and support identity."""
    data = {}
    for z in rows:
        key = i, m, s, mode, a, role = tuple(z[k] for k in KEY)
        require(None not in z and None not in z.values() and key not in data and i in pairs
                and m in MODELS and (s, mode) in DONORS and a in arms and role in ROLES, f"case key {key}")
        p = pairs[i]
        view = p[role]["view_id"]
        require(all(z[k] == p[k] for k in META) and z["view_id"] == view
                and z["question_id"] == view+"::binary" and z["ref_id"] == donors[i][DONORS[s, mode]],
                f"physical identity {key}")
        require(all(str(z[k]) in ("0", "1") for k in FLAGS), f"flag {key}")
        margin = float(z["m"])
        yes, invalid, tie, changed = (int(z[k]) for k in FLAGS)
        require(math.isfinite(margin) and yes+invalid <= 1 and changed <= tie <= 1-invalid, f"answer {key}")
        data[key] = (margin, yes, invalid, tie, changed, *readings(z, yes, invalid, changed))
    require(len(data) == 23040 and len(pairs) == 360, "incomplete O5 crossing")
    return data


def load(root, proof, study="history", arms=ARMS):
    require(study in ("history", "spacing"), "unknown camera contrast")
    src = root/"summary"/study
    audit = json.loads(read(src/"audit.json", proof))
    raw = read(src/"cases.csv", proof)
    require(audit["stage"] in (study+"01", study+"01b") and audit["root"] == str(root)
            and audit["manifest"] == X_MANIFEST and audit["n"] == 360 and audit["sha"]["cases.csv"] == sha(raw),
            "O5 source audit")
    folder = root/"dataset/data"
    pairs, _, manifest = cohort(folder, proof)
    require(manifest == X_MANIFEST, "X manifest")
    lock = dict(line.split()[::-1] for line in read(folder/"MANIFEST.sha256", proof).decode().splitlines())
    refs = read(folder/"supports.jsonl", proof)
    require(sha(refs) == lock["supports.jsonl"], "X support bank")
    bank = {z["view_id"]: z for z in map(json.loads, refs.splitlines())}
    donors = allocation(SimpleNamespace(pairs=list(pairs.values()), support_rows=bank))
    rows = csv.DictReader(raw.decode().splitlines(), strict=True)
    fields = {*KEY, *META, *FLAGS, "m", "question_id", "view_id", "ref_id"}
    require(rows.fieldnames and fields <= set(rows.fieldnames)
            and len(set(rows.fieldnames)) == len(rows.fieldnames), "O5 CSV header")
    return pairs, index(rows, pairs, donors, arms), audit["stage"]


def measure(data, ids, m, s, mode, a, g, batch, w, control):
    """Reduce actual answers before contrasts. Gate rates refit on every bootstrap draw."""
    x = {}
    for role, tag in zip(ROLES, "VN", strict=True):
        arr = np.array([data[i, m, s, mode, a, role] for i in ids])
        x["m"+tag] = arr[:, 0]
        flags = FLAGS+SENSITIVITY if arr.shape[1] > 1+len(FLAGS) else FLAGS
        for k, col in zip(flags, arr[:, 1:].T, strict=True):
            x[tag+"_"+k] = col.astype(int)
    v, n = x["mV"], x["mN"]
    x.update(D=v-n, C=(v+n)/2, N_contrib_minus_V=-n-v, rank=(v > n).astype(int), rank_tie=(v == n).astype(int),
             N_correct=1-x["N_yes"]-x["N_invalid"], yes_sep=x["V_yes"]-x["N_yes"])
    x.update(rank_half=x["rank"]+.5*x["rank_tie"], both_correct=x["V_yes"]*x["N_correct"])
    # All X products have 20 pairs split equally between batches.
    by_product = np.array([auc(v[g == j], n[g == j]) for j in range(w.shape[1])])
    x["within_auc"] = by_product[g]
    own = {k: t for k, t in thresholds(n, g, batch, w).items() if k[2] == 10}
    rates, cuts = {}, {}
    for policy, limits in (("batch", own), ("control", control if control is not None else own)):
        draws, decisions = gates(n, v, g, batch, w, limits)
        cuts[policy+"_t10"] = decisions["t10"]
        for event, values in draws.items():
            require(np.isclose(values[0], decisions[event].mean()), "gate reconstruction")
            rates[policy+"_"+event] = values
            x[policy+"_"+event] = decisions[event]
    require(all(np.isfinite(col).all() for col in x.values()), "nonfinite O5 endpoint")
    return x, rates, cuts, own


def effects(cells, arms=ARMS, extra=()):
    """Identical linear contrasts for per-pair outcomes and draw-specific refitted gate rates."""
    def subtract(left, right):
        return {k: x-right[k] for k, x in left.items()}

    out = dict(cells)
    for a in arms:
        out[a, "A"] = subtract(cells[a, "same"], cells[a, "shift"])
    comparisons = [("a", a) for a in arms[1:]] + list(extra)
    for (left, right), term in product(comparisons, (*MODES, "A")):
        out[left+"-"+right, term] = subtract(out[left, term], out[right, term])
    return out


def changes(cells, masks, arms=ARMS, extra=()):
    """Direct interventions only. Matrices keep invalid and tied outcomes distinct."""
    states = {}
    for key, x in cells.items():
        fields = [k[:-4] for k in x if k.endswith("_yes")]
        states[key] = {tag: x[tag+"_yes"]+2*x[tag+"_invalid"] for tag in fields}
        states[key].update(rank=x["rank"]+2*x["rank_tie"], both_correct=x["both_correct"])
        for policy in ("batch", "control"):
            for event in ("hit10", "fp10"):
                k = policy+"_"+event
                states[key][k] = x[k]
    edges = [((a, "shift"), (a, "same")) for a in arms]
    edges.extend(((a, mode), ("a", mode)) for a, mode in product(arms[1:], MODES))
    edges.extend(((a, mode), (b, mode)) for (a,b), mode in product(extra, MODES))
    for before, after in edges:
        for k, left in states[before].items():
            correct = 0 if k.startswith("N") or k.endswith("_fp10") else 1
            right = states[after][k]
            for label, mask in masks.items():
                x, y = left[mask], right[mask]
                matrix = np.bincount(3*x+y, minlength=9)
                rescued = int(((x != correct) & (y == correct)).sum())
                lost = int(((x == correct) & (y != correct)).sum())
                yield dict(before=".".join(before), after=".".join(after), metric=k, product=label,
                           n=len(x), rescued=rescued, lost=lost, net=rescued-lost,
                           **{f"n{i//3}{i%3}": int(v) for i, v in enumerate(matrix)})


def interval(header, metric, x):
    lo, hi = np.quantile(x[1:], [.025, .975])
    return dict(header, metric=metric, value=x[0], lo=lo, hi=hi, draws=len(x)-1)


def decisions(main):
    """Both supports must pass within a model. Reversal has its own criterion."""
    d = {(r["model"], r["support"], r["contrast"], r["term"]): r for r in main if r["metric"] == "D"}
    for m in MODELS:
        def both(c, term="A", field="lo"):
            return int(min(d[m, s, c, term][field] for s in SUPPORTS) > 0)

        tests = dict(A_a=both("a"))
        for a in ARMS[1:]:
            tests["A_a_minus_"+a] = both("a-"+a)
            tests["same_a_minus_"+a] = both("a-"+a, "same", "value")
        history = all(tests[k] for k in ("A_a", "A_a_minus_b", "A_a_minus_s", "same_a_minus_b", "same_a_minus_s"))
        yield dict(model=m, **tests, history=int(history), reverse=tests["A_a_minus_r"]*tests["same_a_minus_r"])


def trace(tabs, head, ids, pairs, points, arms=ARMS):
    """Keep both directions of every contrast. Select extrema only as trace locators."""
    for (c, term), x in points.items():
        if term != "A" and c in arms:
            continue
        base = dict(head, contrast=c, term=term)
        row = dict(base, n=len(ids))
        for k in ("D", "mV", "mN", "C"):
            v = x[k]
            row.update({k: v.mean(), k+"_abs": np.abs(v).mean(), k+"_up": int((v > 0).sum()),
                        k+"_down": int((v < 0).sum()), k+"_equal": int((v == 0).sum())})
        row.update(V_net=int(x["V_yes"].sum()), N_net=int(x["N_correct"].sum()),
                   N_contribution=-row["mN"], V_contribution=row["mV"])
        tabs["direction"].append(row)
        for kind, i in (("max", x["D"].argmax()), ("min", x["D"].argmin())):
            p = pairs[ids[i]]
            tabs["examples"].append(dict(base, extreme=kind, pair_id=ids[i], **{k: p[k] for k in META},
                **{k: v[i] for k, v in x.items() if k != "within_auc"}))


def summarize(pairs, data, draws, arms=ARMS, extra=(), rule=decisions):
    ids = sorted(pairs)
    products, g = np.unique([pairs[i]["product"] for i in ids], return_inverse=True)
    batch = np.array([pairs[i]["batch"] for i in ids])
    masks = {name: g == j for j, name in enumerate(products)}
    full = np.ones(len(ids), bool)
    w = bootstrap(len(products), draws, SEED)
    tabs = defaultdict(list)
    for s in SUPPORTS:
        ad = {}
        for m in MODELS:
            head = dict(model=m, support=s)
            cells, refits, control = {}, {}, None
            for a, mode in product(arms, MODES):
                x, refits[a, mode], cuts, own = measure(data, ids, m, s, mode, a, g, batch, w, control)
                cells[a, mode] = x
                if (a, mode) == ("a", "same"):
                    control = own
                endpoint = dict(head, arm=a, camera_mode=mode)
                for label, mask in dict(all=full, **{b: batch == b for b in np.unique(batch)}).items():
                    counts = {k: int(v[mask].sum()) for k, v in x.items()
                              if k not in (*MARGINS, "within_auc", "rank_half")}
                    tabs["answers"].append(dict(endpoint, batch=label, n=int(mask.sum()), **counts))
                for i, pid in enumerate(ids):
                    tabs["pairs"].append(dict(endpoint, pair_id=pid, **{k: pairs[pid][k] for k in META},
                        **{k: v[i] for k, v in cuts.items()}, **{k: v[i] for k, v in x.items() if k != "within_auc"}))
            tabs["changes"].extend(dict(head, **r) for r in changes(cells, dict(all=full, **masks), arms, extra))
            points = effects(cells, arms, extra)
            trace(tabs, head, ids, pairs, points, arms)
            gate_draws = effects(refits, arms, extra)
            for (c, term), x in points.items():
                label = dict(head, contrast=c, term=term)
                for name, mask in masks.items():
                    tabs["products"].append(dict(label, product=name, n=int(mask.sum()),
                                                 **{k: v[mask].mean() for k, v in x.items()}))
                for k, v in x.items():
                    estimate = gate_draws[c, term].get(k)
                    if estimate is None:
                        estimate = weighted(v, g, w)
                    require(np.isfinite(estimate).all() and np.isclose(estimate[0], v.mean()), "contrast mismatch")
                    tabs["main"].append(interval(dict(label, n=len(ids)), k, estimate))
                    if k in MARGINS:
                        continue
                    if m == "ad":
                        ad[c, term, k] = estimate
                    else:
                        tabs["main"].append(interval(dict(label, n=len(ids), model="ad-qwen"),
                                                     k, ad[c, term, k]-estimate))
    tabs["decision"] = list(rule(tabs["main"]))
    return tabs


def run(root, out):
    require(__debug__ and out == root/"summary/history-stats" and not out.exists()
            and out.resolve() == out, "fresh O5 output only")
    modules = ("inc_history_stats", "inc_account", "inc_camera_inputs", "inc_source_swap", "inc_camera_stats",
               "inc_cascade", "inc_fuse", "inc_parent", "inc_stats", "config", "runlog")
    code = {k: digest(EXP/"e002"/(k+".py")) for k in modules}
    proof = {}
    pairs, data, stage = load(root, proof)
    tabs = summarize(pairs, data, DRAWS)
    require(all(digest(path) == h for path, h in proof.items())
            and all(digest(EXP/"e002"/(k+".py")) == h for k, h in code.items()), "input or code changed")
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), stage=stage,
        inputs=proof, modules=code, manifest=X_MANIFEST, n=len(pairs), answers=len(data), numpy=np.__version__,
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs}, draws=DRAWS, seed=SEED, decision=tabs["decision"],
        scope="O5 exploratory X screen. AD without comparison rows and native Qwen. Two full images of 576 rows "
              "each. a original, b block earlier normal rows, s move earlier mass to self value, r reverse "
              "normal-to-normal order. Only query rows read edited history. Text retains the original normal bank.",
        inference="Shared paired product bootstrap. 18 sorted products with replacement, redraw if fewer than two "
                  "distinct. Two-sided 95% percentile intervals. R1 and R2 are repeated measures, never pooled. "
                  "ad-qwen compares rates and differences of rates only. No multiplicity adjustment.",
        effects="A = same - shift. a-b, a-s, a-r are signed within each term. D=mV-mN, C=(mV+mN)/2. "
                "N_contrib_minus_V=-mN-mV compares signed contributions to D. rank uses strict V>N, rank_half and "
                "within-product AUROC count ties half. answers counts events. main and products use rates or "
                "means. pairs gives physical endpoints for joining to cases. direction reports mean and "
                "mean absolute changes, up/down/equal counts and net correct changes. examples selects D maxima "
                "and minima by sorted pair ID, including zero or same-sign extremes if no opposite case exists.",
        gates="Target FPR 10%. Per batch fit on other products' N only, excluding every held copy on each draw. "
              "Strict m > cutoff. batch refits per endpoint, control applies that model and support's a.same gate "
              "to all endpoints. Report realized rates, thresholds in pairs. Neither policy changes actual answers.",
        changes="before to after, nIJ counts transitions with 0/1/2 = No/Yes/invalid or rank loss/win/tie. "
                "V_yes is detection, N_yes is false alarm. Strict, period and library suffixes denote parser "
                "sensitivities where supplied. Invalid is incorrect for either side. For FP metrics "
                "rescue removes a false alarm. N_net counts net correct No. A net is a difference of net counts. "
                "BF16 tie and changed_tie come from the checked first-token decoder, independent of rank ties.",
        decision_rule="Require both supports in each model. A_* tests D lower bound > 0, same_* tests D point "
                      "> 0. history requires A_a and both tests for b and s. reverse uses both tests for r alone. "
                      "A failed screen does not imply equivalence. Side contributions are descriptive."))
    print(out, {k: len(v) for k, v in tabs.items()}, tabs["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.out.resolve())
