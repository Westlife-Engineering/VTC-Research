"""DScale3t. Paired, post-hoc coverage audit of the twelve fixed DScale3 endpoints."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_null as fn, fit_probe as fp, fit_read as fr
from . import scale_fork as sf, scale_ranking as sr
from .locks import ROOT, REVISION, REAL, digest, disk
from .records import EXP, new, read, stamp
from .score_io import check, read_jsonl

PLAN = ROOT/"scores/coverage-effect-plan-20261228T1005Z/plan.md"
PLAN_HASH = "ce26908b5544457085ce51fc09d6254ad50b1daaed5fa50f9719c4bd329b35e7"
SELECT = "a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830"
PANEL = "a6_recheck"
LOCKS = {sf.PREFIX:fp.DATA[sf.PREFIX][1], **sf.SUFFIX, PANEL:fp.LOCK[PANEL]}
NETS, MODES, STEPS = ("m512", "t320"), ("camera", "new"), (576, 672)
CAMERAS = tuple(f"C{i}" for i in range(1, 6))
METRICS = ("conditional", "type", "loc", "strict", "alarm")
STRATA = ("filled", "still_low", "already_3")


def verified_sources():
    """Never search runs by label. Take only IDs certified by the accepted DScale3 receipts."""
    sel, rec = sr.CHOICE.parent, sr.RECHECK
    check(digest(sel/"summary.json") == SELECT and digest(rec/"summary.json") == sr.SHA,
          "unknown DScale3 parent")
    select, recheck = read(sel/"summary.json"), read(rec/"summary.json")
    check(digest(sr.CHOICE) == select["outputs"][sr.CHOICE.name] == recheck["choice"]
          and select["stage"] == "select" and recheck["stage"] == "recheck"
          and recheck["modules"] == sr.sc.modules() == select["modules"], "DScale3 receipt drift")
    choice = read(sr.CHOICE)
    check(choice["panels"][PANEL] == LOCKS[PANEL], "panel hash")
    tables = []
    for name in ("sources.csv", "metrics.csv"):
        check(digest(rec/name) == recheck["outputs"][name], name)
        with (rec/name).open() as stream:
            tables.append(list(csv.DictReader(stream)))
    src, metrics = tables
    expected = set(product(NETS, MODES+("replay",), STEPS))
    for r in src:
        if r["step"] == "384":
            continue
        a, m, t = r["arch"], r["mode"], int(r["step"])
        label = f"DScale3-recheck-{m}-{a}-{t}"
        check((a,m,t) in expected and r["stage"] == "recheck" and r["label"] == label
              and r["checkpoint_sha256"] == choice["evaluations"][label], "unapproved run")
        expected.remove((a,m,t))
        d = ROOT/"runs"/r["run"]
        check(d.resolve() == d and d.parent == ROOT/"runs" and digest(d/"evidence.json") == r["evidence"],
              "unverified source")
        pred = d/"pred.jsonl"
        h = read(d/"evidence.json")[pred.name]["sha256"]
        check(pred.resolve() == pred and digest(pred) == h, "prediction drift")
        baseline, = (x for x in metrics if (x["arch"], x["mode"], int(x["step"])) == (a,m,t))
        yield (a,m,t), r, pred, h, baseline
    check(not expected, "missing endpoints")


def read_answers(key, src, pred, h, baseline, rows):
    a, m, t = key
    files = []
    answers = list(read_jsonl(pred, files))
    check(files[0]["sha256"] == h and len(answers) == 3*len(rows), "prediction hash or length")
    obs = []
    for i, row in enumerate(rows):
        triple = answers[3*i:3*i+3]
        for f, p in zip(fp.SINGLES, triple, strict=True):
            q = row["questions"][f]
            check(p["panel"] == PANEL and p["index"] == p["layout_id"] == i and p["run_id"] == src["run"]
                  and p["route"] == fp.ROUTES[i%3] and p["adapter"] == f"dscale3_{m}_{a}_{t}"
                  and p["field"] == f and p["question_id"] == q["question_id"]
                  and p["prompt_sha256"] == hashlib.sha256(q["prompt"].encode()).hexdigest()
                  and all(row[k] == p[k] for k in ("view_id","group_id","object_id","support_view_ids"))
                  and (p["kq"], p["kr"], p["kextra"]) == (64, [16], 0), "misaligned question")
        obs.append(fr.observation(row, triple))
    arr = {k:np.array([r[k] for r in obs], float) for k in obs[0]}
    line = dict(arch=a, mode=m, step=t, **fc.line(rows, arr, PANEL, "all"))
    check({k:str(v) for k,v in line.items()} == baseline, "parent metrics drift")
    parts, err = fn.decompose(rows, iter(answers), arr)
    # A6g outputs contributions per three questions. Restore the per-question units.
    ty, loc = parts[:,3]*3, parts[:,4]*3
    return np.column_stack(((ty+loc)/2, ty, loc, arr["joint_strict"], arr["vis_alarm"])), err


def cell(row, index):
    return row["category"], row["camera"], fp.ROUTES[index%3]


def panels():
    data = {}
    for tag, sha in LOCKS.items():
        path = ROOT/"manifests"/(tag+".jsonl")
        check(path.resolve() == path and digest(path) == sha, "unlocked input")
        data[tag], h = fr.manifest(tag)
        n = 576 if tag == PANEL else 3072 if tag == sf.PREFIX else 2304
        check(h == sha and len(data[tag]) == n, "manifest drift")
    rows, base = data[PANEL], data[sf.PREFIX]
    suffix = {m:data["scale_"+m+"_2304"] for m in sr.MODES}
    sr.panel(rows)
    for k in ("group_id", "view_id", "rgb_sha256"):
        reserved = {r[k] for r in rows}
        check(len(reserved) == 576 and not reserved.intersection(
            r[k] for part in (base, *suffix.values()) for r in part), "training overlap")
    check(all(sf.alignment(s) == sf.ALIGNMENT for s in suffix.values()), "suffix alignment")
    old = {r["group_id"]:(i,r) for i,r in enumerate(base)}
    for j, (r,c,n) in enumerate(zip(suffix["replay"],suffix["camera"],suffix["new"],strict=True)):
        i, prev = old[r["group_id"]]
        check(prev == r and i%3 == j%3 and c["group_id"] == r["group_id"]
              and c["camera"] != r["camera"] and n["group_id"] not in old, "suffix identity")
    return rows, base, suffix


def photos(rows):
    sets, events = defaultdict(set), Counter()
    for i, row in enumerate(rows):
        if row["visibility"] == "visible":
            k = cell(row, i)
            sets[k].add(row["rgb_sha256"])
            events[k] += 1
    return Counter({k:len(s) for k,s in sets.items()}), events


def classify(before, after):
    check(0 <= before <= after, "coverage decreased")
    if before >= 3:
        return "already_3"
    return "filled" if after >= 3 else "still_low"


def partition(rows, base, suffix, mode, step):
    n = (step-384)*8
    before, _ = photos(base)
    replay, seen = photos(base+suffix["replay"][:n])
    after, events = photos(base+suffix[mode][:n])
    check(before == replay and sum(before.values()) == 1536 and after == events
          and sum(after.values()) == sum(seen.values()) == step*4, "visible photos or exposures")
    grouped = defaultdict(list)
    for i,r in enumerate(rows):
        grouped[cell(r,i),r["visibility"]].append(i)
    grid = list(product(sorted({r["category"] for r in rows}), CAMERAS, fp.ROUTES))
    check(len(grid) == 360 and set(before)|set(after)|{k for k,v in grouped} <= set(grid), "cell domain")
    cells = []
    for k in grid:
        cells.append(dict(product=k[0], camera=k[1], route=k[2], stratum=classify(before[k],after[k]),
                          initial=before[k], added=after[k]-before[k], repeated=seen[k]-before[k],
                          visible=grouped[k,"visible"], normal=grouped[k,"normal"],
                          invisible=grouped[k,"invisible"]))
    return cells


def overlap(cells):
    """Count distinct eligible cell pairs. Do not treat these as independent outcomes."""
    sides = [[c for c in cells if c["visible"] and c["stratum"] == k] for k in STRATA[:2]]
    for keys in ((), ("initial",), ("route",), ("camera",), ("initial","repeated"),
                 ("initial","route"), ("initial","camera")):
        pairs = [(i,j) for i,j in product(*sides) if i["product"] == j["product"]
                 and all(i[k] == j[k] for k in keys)]
        yield dict(match="+".join(("product",*keys)), products=len({i["product"] for i,j in pairs}),
                   pairs=len(pairs), filled_cells=len({(i["product"],i["camera"],i["route"]) for i,j in pairs}),
                   still_low_cells=len({(j["product"],j["camera"],j["route"]) for i,j in pairs}))


def strata_summary(cells, delta):
    """Descriptive transitions are per object, including those in the paired subsets."""
    common = set.intersection(*({c["product"] for c in cells if c["visible"] and c["stratum"] == k}
                                for k in STRATA[:2]))
    for stratum in ("all", "initial_low", *STRATA, "paired_filled", "paired_still_low"):
        group = [c for c in cells if stratum in ("all", c["stratum"])
                 or (stratum == "initial_low" and c["initial"] < 3)]
        paired_only = stratum.startswith("paired_")
        if paired_only:
            group = [c for c in cells if c["product"] in common and c["visible"]
                     and stratum == "paired_"+c["stratum"]]
        for state in (("visible",) if paired_only else ("visible", "normal", "invisible")):
            used = [c for c in group if c[state]]
            indices = [i for c in used for i in c[state]]
            out = dict(stratum=stratum, state=state, grid=len(group),
                       pre_zero=sum(c["initial"] == 0 for c in group),
                       post_zero=sum(c["initial"]+c["added"] == 0 for c in group),
                       no_addition=sum(not c["added"] for c in group),
                       cells=len(used), products=len({c["product"] for c in used}), n=len(indices),
                       observed_pre_zero=sum(not c["initial"] for c in used),
                       observed_post_zero=sum(c["initial"]+c["added"] == 0 for c in used),
                       observed_no_addition=sum(not c["added"] for c in used))
            for j, name in enumerate(METRICS):
                y = delta[indices,j] if state == "visible" or name == "alarm" else []
                out[name] = np.mean(y) if len(y) else None
                if name in ("strict", "alarm"):
                    out[name+"_up"] = int((y > 0).sum()) if len(y) else None
                    out[name+"_down"] = int((y < 0).sum()) if len(y) else None
            yield out


def paired(available, names, weights):
    """Mean within each cell, then each side per product, then matched products."""
    details = []
    for p in names:
        groups = [[c for c in available if c["product"] == p and c["stratum"] == k]
                  for k in STRATA[:2]]
        if not all(groups):
            continue
        out = dict(product=p)
        for k, group in zip(STRATA[:2], groups, strict=True):
            out[k+"_cells"] = len(group)
            out[k+"_n"] = sum(len(c["visible"]) for c in group)
            for name in (*METRICS, "initial", "repeated", "added"):
                out[k+"_"+name] = np.mean([c[name] for c in group])
        for name in METRICS:
            out[name] = out["filled_"+name] - out["still_low_"+name]
        details.append(out)
    eligible = [names.index(row["product"]) for row in details]
    w = weights[:, eligible]
    y = np.array([[row[k] for k in METRICS] for row in details]).reshape(-1,len(METRICS))
    means = np.full((len(weights),len(METRICS)),np.nan)
    den = w.sum(1, keepdims=True)
    np.divide(w@y, den, out=means, where=den>0)
    return details, means


def slopes(available, names, weights, adjusted):
    """Remove within-product fixed effects first. Refit common slopes on each cluster draw."""
    blocks, residual_df = [], 0
    columns = ("added","initial","repeated","conditional") if adjusted else ("added","conditional")
    for p in names:
        group = [c for c in available if c["product"] == p]
        x = np.array([[c[k] for k in columns] for c in group], float)
        fixed = np.ones((len(group),1))
        if adjusted:
            fixed = np.array([[c["camera"] == cam for cam in CAMERAS] +
                              [c["route"] == r for r in fp.ROUTES] for c in group], float)
        coeff, _, rank, _ = np.linalg.lstsq(fixed, x, rcond=None)
        residual_df += len(group)-rank
        e = x-fixed@coeff
        blocks.append(e.T@e)
    base = np.array(blocks)
    grams = np.einsum("bp,pij->bij",weights,base)
    a, b = grams[:,:-1,:-1], grams[:,:-1,-1]
    valid = np.linalg.eigvalsh(a)[:,0] > 1e-9
    result = np.full(len(a), np.nan)
    # Use a trailing singleton dimension for identical behaviour in NumPy 1 and 2.
    coefficients = np.linalg.solve(a[valid],b[valid,:,None])
    result[valid] = coefficients[:,0,0]
    ss, effective = None, 0
    if valid[0]:
        direction = np.linalg.inv(a[0])[:,0]
        direction /= direction[0]
        residual_ss = np.einsum("i,pij,j->p",direction,base[:,:-1,:-1],direction)
        effective = int((residual_ss>1e-9).sum())
        ss = residual_ss.sum()
    return result, effective, residual_df, ss


def describe(y, n):
    loo, draws = y[1:n+1], y[n+1:]
    loo, draws = loo[np.isfinite(loo)], draws[np.isfinite(draws)]
    lo, hi = fc.ci(draws) if len(draws) else (None,None)
    return dict(value=y[0] if np.isfinite(y[0]) else None, lo=lo, hi=hi, draws=len(draws),
                loo_n=len(loo), loo_min=loo.min() if len(loo) else None,
                loo_max=loo.max() if len(loo) else None)


def analyze(cells, delta, names, weights):
    available = [c for c in cells if c["visible"]]
    for c in available:
        c.update(zip(METRICS,delta[c["visible"]].mean(0),strict=True))
    details, means = paired(available,names,weights)
    results = []
    for name, values in zip(METRICS,means.T,strict=True):
        results.append(dict(method="filled_minus_still_low", metric=name, products=len(details),
                            cells=sum(z["filled_cells"]+z["still_low_cells"] for z in details),
                            n=sum(z["filled_n"]+z["still_low_n"] for z in details),
                            residual_df=None, residual_ss=None, **describe(values,len(names))))
    for adjusted in (False,True):
        values, effective, df, ss = slopes(available,names,weights,adjusted)
        results.append(dict(method="adjusted_slope" if adjusted else "within_slope",
                            metric="conditional", products=effective, cells=len(available),
                            n=sum(len(c["visible"]) for c in available),
                            residual_df=df, residual_ss=ss, **describe(values,len(names))))
    return results, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    d = parser.parse_args().out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and d.parent == ROOT/"scores" and d.resolve() == d and d.name.startswith("coverage-effect-")
          and not d.exists(), "new CPU score directory")
    free = disk(extra=10<<20)
    start, wall = stamp(), time.monotonic()
    check(digest(PLAN) == PLAN_HASH and (EXP/"records/COVERAGE-EFFECT.md").read_bytes().startswith(
        PLAN.read_bytes()), "diagnostic plan changed")
    rows, base, suffix = panels()
    outputs, sources = {}, []
    for key, src, path, h, baseline in verified_sources():
        outputs[key], err = read_answers(key,src,path,h,baseline,rows)
        sources.append(dict(**src,path=str(path),prediction_sha256=h,max_error=err))
        print(src["label"], "matched", err, flush=True)
    names = sorted({r["category"] for r in rows})
    weights = np.vstack((np.ones(24), 1-np.eye(24), np.rint(24*fc.product_matrix(np.arange(24)))))
    groups, effects, products, detail, support = [], [], [], [], []
    for t,m in product(STEPS, MODES):
        cells = partition(rows,base,suffix,m,t)
        support.extend(dict(step=t,mode=m,**z) for z in overlap(cells))
        for a in NETS:
            delta = outputs[a,m,t] - outputs[a,"replay",t]
            key = dict(step=t, mode=m, arch=a)
            groups.extend(dict(**key,**z) for z in strata_summary(cells,delta))
            est, pairs = analyze(cells,delta,names,weights)
            effects.extend(dict(**key,**z) for z in est)
            products.extend(dict(**key,**z) for z in pairs)
            detail.extend(dict(**key,**c) for c in cells if c["visible"])
    d.mkdir()
    for tab, records in (("sources", sources), ("cells",detail), ("coverage_effect_groups",groups),
                         ("coverage_effect_overlap",support), ("coverage_effect",effects), ("coverage_effect_products",products)):
        if records:
            fc.save(d, tab, records)
    new(d/"summary.json",dict(
        kind="score-only", topic="lightweight-training", experiment="E001", node="DScale3t", run=d.name,
        start=start, end=stamp(), elapsed_s=time.monotonic()-wall, command=sys.orig_argv,
        host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), gpu_hours=0, free_bytes=free,
        head=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(), python=sys.version, numpy=np.__version__,
        model=REVISION, dataset=REAL, seed=fc.SEED, draws=fc.DRAWS, manifests=LOCKS,
        choice=str(sr.CHOICE),choice_sha256=digest(sr.CHOICE),select_summary=SELECT,
        recheck=str(sr.RECHECK),recheck_summary=sr.SHA,plan=str(PLAN),plan_sha256=PLAN_HASH,
        modules={**sr.sc.modules(),"scale_ranking":digest(sr.__file__),"fit_null":digest(fn.__file__),
                 "coverage_effect":digest(__file__),"test_coverage_effect":digest(EXP/"tests/test_coverage_effect.py")},
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
