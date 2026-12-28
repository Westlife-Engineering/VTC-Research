"""V7e. Post-hoc paired analysis of four pinned Real-IAD development predictions."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import sys

import numpy as np

from . import projection_shift as ps
from .exposure_audit import DEV, LOCKS
from .locks import ROOT, digest
from .records import EXP, new, read
from .score import bootstrap, interval
from .score_compare import auc_replicates
from .score_io import FIELDS, NONE, check, load_manifest

SOURCE = ROOT/"scores/v7d-audit-20261228T105935Z-d4cd0a66-276c-46f7-a66e-b37e9d810d14/summary.json"
LOCK = "126efc0e227b395c56391e7f32f0a99d2e22495aac31aa17b5cf49e579f63e24"
ARMS = ("EE", "LE", "constant", "mean")
TASKS = FIELDS[:3]
DRAWS, SEED = 2000, 20261228


def observe(row, arm):
    """Separate native answers, forced menu, null rejection and concrete ranking."""
    out = ps.ev.measure(row, arm, Counter())
    mismatch = 0
    concrete = []
    for field in TASKS:
        q = row["questions"][field]
        p = arm[q["question_id"]]
        scores = dict(zip((q["option_ids"][l] for l in q["letters"]), p["logits"], strict=True))
        null = "No" if field == "vis" else NONE
        actual = q["option_ids"].get(p["pred"])
        forced = max(scores, key=scores.get)
        mismatch += actual != forced
        out[field] = actual is not None and actual != null
        out[field+"_menu"] = forced != null
        empty = scores.pop(null)
        best = max(scores, key=scores.get)
        out[field+"_gap"] = scores[best] - empty
        if field != "vis" and row["visibility"] == "visible":
            truth = q["semantic_answer"]
            concrete.append(best == truth)
            target = scores.pop(truth)
            out[field+"_rank"] = target - max(scores.values())
    out["disagree"] = mismatch
    out["open"] = all(out[f] for f in TASKS)
    if concrete:
        out["concrete"] = all(concrete)
        out["strict_menu"] = out["strict_attrs"] and all(out[f+"_gap"]>0 for f in TASKS)
        check(out["strict_attrs"] == all(out[f+"_rank"] > 0 for f in TASKS[1:]), "strict rank")
        check(out["menu"] == (out["concrete"] and all(out[f+"_menu"] for f in TASKS)), "menu")
    check(out["vis"] == out["vis_alarm"] and out["vis_menu"] == out["menu_alarm"], "alarm")
    return out


def panels():
    check(digest(SOURCE) == LOCK, "V7d audit lock")
    source = read(SOURCE)
    for name, sha in source["modules"].items():
        check(digest(EXP/"lt"/(name+".py")) == sha, "V7d module "+name)
    path = SOURCE.with_name("effects.csv")
    check(digest(path) == source["outputs"][path.name], "V7d effects")
    with path.open() as f:
        effects = list(csv.DictReader(f))
    runs = {k:source["runs"][k] for k in ARMS}
    data, files = {}, []
    check(tuple(DEV) == ("dev1", "dev2"), "development only")
    for dev in DEV:
        rows, qs, meta = load_manifest(ROOT/"manifests"/(dev+".jsonl"), FIELDS, files, 1)
        check(files[-1]["sha256"] == LOCKS[dev] and meta["role"] == "design"
              and Counter(r["visibility"] for r in rows) == dict(visible=96, normal=48, invisible=48),
              "panel drift")
        arms, geometry = ps.inputs(dev, rows, qs, runs)
        check(list(geometry) == source["geometry"][dev], "V7d layout or input")
        ids = [r["group_id"] for r in rows]
        data[dev] = [dict(group=g, product=r["category"], state=r["visibility"],
                          **{k:observe(r, arm) for k,arm in arms.items()})
                     for g,r in zip(ids, rows, strict=True)]
        for k in ARMS[1:]:
            check(all(r[k]["valid"] and not r[k]["disagree"] for r in data[dev]),
                  "decomposition assumes native and menu agree on all three")
        # Compare each per-panel arm total against the frozen V7d output.
        for e in effects:
            if e["dev"] == dev and e["base"] == "EE" and e["arm"] in ARMS:
                subset = [r for r in data[dev] if e["subset"] in ("all", r["state"])]
                for name,col in (("EE","before"), (e["arm"],"after")):
                    check(sum(r[name][e["metric"]] for r in subset) == int(e[col]), "V7d totals")
    check(len({r["group"] for rows in data.values() for r in rows}) == 384, "duplicate workpiece")
    return data, files, runs


def counts(dev, subset, rows):
    fields = ["valid", "vis", "vis_menu", "type", "type_menu", "loc", "loc_menu",
              "open", "actual", "menu"]
    if subset.startswith("visible"):
        fields += ["concrete", "strict_attrs", "strict_menu"]
    groups = [r["group"] for r in rows]
    for field in fields:
        x = np.array([[r[k][field] for k in ARMS] for r in rows], dtype=int)
        delta = x[:,3] - x[:,2]
        draw = bootstrap(delta[:,None], groups, DRAWS, SEED)
        yield dict(dev=dev, subset=subset, metric=field, n=len(rows), **dict(zip(ARMS, x.sum(0))),
                   up=(delta>0).sum(), down=(delta<0).sum(), delta=delta.mean(), **interval(draw))


def failures(dev, rows):
    """Classify every directional three-answer switch on visible workpieces."""
    tally = Counter()
    for r in rows:
        c, m = r["constant"], r["mean"]
        if r["state"] != "visible" or c["actual"] == m["actual"]:
            continue
        loser = "constant" if m["actual"] else "mean"
        bad = r[loser]
        missing = "+".join(f for f in TASKS if not bad[f]) or "none"
        winner = m if m["actual"] else c
        tally[loser, missing, bad["concrete"], bad["strict_attrs"], bad["loc_gap"] == 0,
              winner["strict_attrs"], winner["loc_gap"] == 0] += 1
    for (loser, missing, concrete, strict, tie, w_strict, w_tie), n in sorted(tally.items()):
        yield dict(dev=dev, wrong_arm=loser, no_or_empty=missing, concrete_correct=int(concrete),
                   strict_correct=int(strict), loc_empty_tie=int(tie), winner_strict=int(w_strict),
                   winner_loc_empty_tie=int(w_tie), n=n)


def contrast(rows, field):
    return np.array([[r[k][field] for k in ("constant","mean")] for r in rows])


def margins(dev, subset, rows):
    fields = [f+"_gap" for f in TASKS]
    if subset.startswith("visible"):
        fields += ["type_rank", "loc_rank"]
    for field in fields:
        c, m = contrast(rows, field).T
        d = m - c
        draws = bootstrap(d[:,None], [r["group"] for r in rows], DRAWS, SEED)
        yield dict(dev=dev, subset=subset, metric=field, n=len(rows), constant=c.mean(), mean=m.mean(),
                   up=(d>0).sum(), down=(d<0).sum(), delta=d.mean(), **interval(draws),
                   constant_positive=(c>0).sum(), mean_positive=(m>0).sum(),
                   constant_tie=(c==0).sum(), mean_tie=(m==0).sum())


def separation(dev, rows):
    """AUC uses paired workpieces. Also compare only within the same product category."""
    for negative in ("both", "normal", "invisible"):
        sub = [r for r in rows if negative=="both" or r["state"] in ("visible",negative)]
        y = np.array([r["state"]=="visible" for r in sub])
        product = np.array([r["product"] for r in sub])
        groups = [r["group"] for r in sub]
        for field in TASKS:
            scores = contrast(sub, field+"_gap")
            area, draws = auc_replicates(scores, y, groups, DRAWS, SEED)
            within, labels = [], []
            for p in np.unique(product):
                sel = product == p
                if y[sel].any() and not y[sel].all():
                    diff = scores[sel & y, None, :] - scores[sel & ~y]
                    labels.append(p)
                    within.append(((diff>0) + .5*(diff==0)).mean((0,1)))
            within = np.array(within)
            by_product = bootstrap(within, labels, DRAWS, SEED)
            band = interval(by_product[:,1]-by_product[:,0])
            delta = scores[:,1]-scores[:,0]
            yield dict(dev=dev, field=field, negative=negative, pos=y.sum(), neg=(~y).sum(),
                       constant=area[0], mean=area[1], delta=area[1]-area[0],
                       **interval(draws[:,1]-draws[:,0]), products=len(within),
                       within_constant=within[:,0].mean(), within_mean=within[:,1].mean(),
                       within_lo=band["lo"], within_hi=band["hi"],
                       gap_interaction=delta[y].mean()-delta[~y].mean())


def translate(dev, rows, other, fit):
    """Translate constant logits using only the opposite panel's unlabelled mean differences."""
    offsets = {}
    for field in TASKS:
        c,m = contrast(fit, field+"_gap").T
        offsets[field] = (m-c).mean()
    for subset in ps.ev.BASE:
        sub = [r for r in rows if r["state"] == subset]
        moved = {}
        for field, offset in offsets.items():
            gap = np.array([r["constant"][field+"_gap"] for r in sub]) + offset
            # A new exact zero would need the original letter order.
            check(not (gap==0).any(), "ambiguous translated gate")
            moved[field] = gap > 0
        if subset == "visible":
            moved["actual"] = (np.logical_and.reduce(list(moved.values()))
                               & [r["constant"]["concrete"] for r in sub])
        for field, t in moved.items():
            c,m = contrast(sub, field).T
            yield dict(dev=dev, fit=other, subset=subset, metric=field, offset=offsets.get(field),
                       n=len(sub), constant=c.sum(), translated=t.sum(), mean=m.sum(),
                       mean_only=(m & ~t).sum(), translated_only=(t & ~m).sum())


def audit(dest):
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    check(dest.resolve() == dest and dest.parent == ROOT/"scores" and
          dest.name.startswith("v7e-") and not dest.exists(), "fresh V7e directory")
    data, files, runs = panels()
    tables = dict(counts=[], failures=[], margins=[], separation=[], translate=[])
    for dev, rows in data.items():
        subsets = {s:[r for r in rows if r["state"] == s] for s in ps.ev.BASE}
        for valid,name in ((True,"visible_valid"), (False,"visible_invalid")):
            subsets[name] = [r for r in subsets["visible"] if r["EE"]["valid"] == valid]
        for name, sub in subsets.items():
            tables["counts"].extend(counts(dev, name, sub))
            tables["margins"].extend(margins(dev, name, sub))
        tables["failures"].extend(failures(dev, rows))
        tables["separation"].extend(separation(dev, rows))
        other, = set(DEV)-{dev}
        tables["translate"].extend(translate(dev, rows, other, data[other]))
    dest.mkdir()
    outputs = {}
    for name, table in tables.items():
        path = dest/("shift_breakdown_"+name+".csv")
        with path.open("x") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        outputs[path.name] = digest(path)
    modules = ("shift_breakdown", "projection_shift", "exchange_validity", "score_io",
               "score_compare", "score", "tune_path_eval", "tune_audit", "exposure_audit")
    new(dest/"summary.json", dict(command=sys.orig_argv, cpu=sorted(os.sched_getaffinity(0)),
        source=str(SOURCE), sha256=LOCK, runs=runs, files=files, seed=SEED, draws=DRAWS,
        modules={k:digest(EXP/"lt"/(k+".py")) for k in modules}, outputs=outputs))
    print(dest, digest(dest/"summary.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    audit(p.parse_args().out)
