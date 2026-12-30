"""B10. Native 12+16 binary outcomes on X after the Gram packet audit.

Resample products jointly across arms and supports. Each seed receives its
own refitted margin gate. Only finished estimates are averaged across seeds.
"""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
import shlex
import sys

from . import inc_binary_contrasts as b
from .config import EXP, NO, YES, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import cohort, require
from .inc_fuse_stats import SUPPORTS
from .runlog import write_json

SEEDS = {42: ("g", "d"), 43: ("h", "e")}
ARMS = ("a", "g", "d", "h", "e")
MEANS = {"full": ("g", "h"), "diag": ("d", "e")}
DIRECT = [(a, "a") for a in ARMS[1:]] + list(SEEDS.values()) + list(MEANS.values())
READINGS = ("pred", "strict", "period", "library")
HIT, FP, AUC = "batch_m_hit10", "batch_m_fp10", "within_auc"
EPS = 1e-12


def index(rows, pairs):
    answers = {}
    tokens = {YES: "Yes", NO: "No"}
    for z in rows:
        key = s, a, i, role = tuple(z[k] for k in ("support", "arm", "pair_id", "role"))
        require(key not in answers and s in SUPPORTS and a in ARMS and i in pairs and role in b.ROLES
                and z["model"] == "qwen", f"B10 unknown or duplicate {key}")
        pair = pairs[i]
        require(z["view_id"] == pair[role]["view_id"] and all(
            z[k] == str(pair[k]) for k in ("product", "camera", "batch", "bin", "code")),
            f"B10 identity {key}")
        first, lib = int(z["first_token"]), int(z["library_token"])
        require(math.isfinite(float(z["m"])) and int(z["steps"]) > 0
                and z["truth"] == ("Yes" if role == "visible" else "No")
                and z["pred"] == tokens.get(first, "") and z["library"] == tokens.get(lib, "")
                and all(z[k] in ("Yes", "No", "") for k in READINGS)
                and int(z["yes"]) == (z["pred"] == "Yes") and int(z["invalid"]) == (not z["pred"])
                and int(z["correct"]) == (z["pred"] == z["truth"])
                and int(z["changed_tie"]) == (first != lib) and (first != lib) <= int(z["tie"]) <= 1,
                f"B10 reading {key}")
        answers[key] = z
    require(len(answers) == len(SUPPORTS)*len(ARMS)*len(pairs)*2, "incomplete B10 answers")
    return answers


def load(root):
    hashes = {}
    pairs, _, manifest = cohort(root/"dataset/data", hashes)
    rows, meta = b.source(root, "gram", hashes)
    require(manifest == X_MANIFEST and meta["source"] == str(root/"dataset")
            and meta["n"] == len(pairs) == 360, "B10 manifest")
    return pairs, index(rows, pairs), hashes


def readings(tabs, ctx, raw, result, design):
    """Keep invalid answers in the denominator, including normal regressions."""
    _, stats, flags, sizes = result
    for side, role in enumerate(b.ROLES):
        vals = [r[side] for r in raw]
        counts = {}
        for field in READINGS:
            for val in ("Yes", "No", ""):
                counts[field+"_"+(val or "invalid")] = sum(z[field] == val for z in vals)
        tabs["answers"].append(dict(**ctx, role=role, n=len(vals), **counts,
            ties=sum(int(z["tie"]) for z in vals), changed_ties=sum(int(z["changed_tie"]) for z in vals)))
        name = ("V_correct", "N_correct")[side]
        flags[name] = b.observed(raw, "correct", int)[:, side]
        stats[name] = design.mean(flags[name])
        sizes[name] = len(vals)


def contrasts(tabs, s, estimates):
    def compare(a, ref, coeff):
        b.contrast(tabs, dict(model="qwen", support=s, arm=a, reference=ref), estimates, coeff)

    for a, ref in DIRECT:
        compare(a, ref, {a: 1, ref: -1})
    for name, (left, right) in MEANS.items():
        compare(name, "a", {left: .5, right: .5, "a": -1})
    compare("full", "diag", {"g": .5, "h": .5, "d": -.5, "e": -.5})


def screen(tabs):
    idx = {(z["support"], z["arm"], z["reference"], z["metric"]): z for z in tabs["paired"]}
    for s, (seed, arms) in product(SUPPORTS, SEEDS.items()):
        for family, a in zip(MEANS, arms, strict=True):
            hit, fp, auc = (idx[s, a, "a", k]["contrast"] for k in (HIT, FP, AUC))
            tabs["decision"].append(dict(support=s, seed=seed, family=family, arm=a, reference="a",
                hit_change=hit, fp_change=fp, auc_change=auc,
                passed=hit >= -.02-EPS and fp <= EPS and auc >= -.01-EPS))
    passed = {family: all(z["passed"] for z in tabs["decision"] if z["family"] == family)
              for family in MEANS}
    # One common superiority metric must clear every support and seed.
    for k, target in ((AUC, .01), (HIT, .03)):
        for s in SUPPORTS:
            mean = idx[s, "full", "diag", k]
            changes = {f"seed{seed}": idx[s, g, d, k]["contrast"] for seed, (g, d) in SEEDS.items()}
            tabs["superiority"].append(dict(support=s, metric=k, target=target, **changes,
                mean=mean["contrast"], lo=mean["lo"], hi=mean["hi"], draws=mean["draws"],
                passed=min(changes.values()) >= target-EPS and mean["lo"] > EPS))
    wins = [k for k in (AUC, HIT) if all(z["passed"] for z in tabs["superiority"] if z["metric"] == k)]
    retain = passed["full"] and not passed["diag"] and bool(wins)
    choice = ("diag" if passed["diag"] else "full" if retain else
              "full_only_unresolved" if passed["full"] else "none")
    return dict(full_pass=passed["full"], diag_pass=passed["diag"], superiority_metrics=wins,
                retain_full=retain, followup_hypothesis=any(passed.values()), choice=choice)


def analyze(design, answers):
    tabs = defaultdict(list)
    for s in SUPPORTS:
        estimates = {}
        original = None
        for a in ARMS:
            ctx = dict(model="qwen", support=s, arm=a)
            raw = [[answers[s, a, i, t] for t in b.ROLES] for i in design.ids]
            estimates[a] = b.estimate(design, raw, original, ("m",), {}, {}, tabs, ctx)
            if a == "a":
                original = estimates[a][0]
            readings(tabs, ctx, raw, estimates[a], design)
        contrasts(tabs, s, estimates)
    return tabs, screen(tabs)


def run(root, out):
    require(__debug__ and out == root/"summary/gram-stats" and not out.exists(), "fresh B10 output")
    pairs, answers, hashes = load(root)
    tabs, decision = analyze(b.Design(pairs), answers)
    out.mkdir()
    for key, rows in tabs.items():
        table(out/(key+".csv"), rows)
    modules = ("inc_gram_stats", "inc_binary_contrasts", "inc_cycle_stats", "inc_fuse_stats",
               "inc_geom_fuse", "inc_fuse", "inc_cascade", "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=X_MANIFEST,
        source=str(root/"dataset"), n=len(pairs), inputs=hashes, model="qwen", rows_query=12, rows_ref=16,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules},
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs}, draws=b.DRAWS, seed=b.SEED,
        seed_arms=SEEDS, means=MEANS, **decision,
        scope="Exposed X binary. Main and product events are counts. Paired differences are means. "
              "Batch margin gates refit per arm and product draw. Fixed uses observed a cutoffs. "
              "Full and diag average seed estimates on each shared draw. Intervals are 95% percentile. "
              "B10 stops at discovery. Prefer diag when both pass. No new Y evaluation."))
    print(out, {k: len(v) for k, v in tabs.items()}, decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
