"""A14c. Paired development-only diagnostics at 20% normal false alarms."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from itertools import product
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_recall as recall, tail_deployment as td
from .control_score import stable
from .exposure_audit import expect
from .locks import ROOT, digest
from .score_io import check

BASE = ROOT/"scores/a14b-16-20261228T121008Z-8cd65be8-ea1d-48bc-a88c-d9ca3ef422ae"
BASE_SHA = "3dd0df5ad5afd6c6a1de5c600f14e6092047ee7f8626dbe95bbefd91165d224f"
PLAN = "2bc3189dde5113de95bde130b91673c9edef187066dadf1ffe185d5e2764bc29"
TARGET = 20
NETS, ROUTES, SEEDS, MODES = td.rd.NETS, td.nt.ROUTES, td.SEEDS, td.MODES
METRICS = {
    "visible": ("native_recall", "native_singles", "type_hit", "loc_hit", "both_hit",
                "type_strict", "loc_strict", "joint_strict", "rank_recall", "rank_alarm_and_both_hit"),
    "normal": ("native_normal_fpr", "rank_normal_fpr"),
    "invisible": ("native_invisible_fpr", "rank_invisible_fpr"),
}


def receipt(path, expected):
    file = path/"summary.json"
    check(path.parent == ROOT/"scores" and file.resolve() == file and digest(file) == expected,
          "A14b receipt location or digest")
    r = td.tp.summary(path, ("primary.csv","effects.csv"))
    expect(r, groups=384, training_seeds=list(SEEDS), bootstrap=td.fc.DRAWS, seed=td.fc.SEED,
           tokenizer=td.vs.rs.TOKENIZER, preregistration=td.PLAN, a11_sha256=td.A11_SHA)
    check(digest(td.EXP/"records/TAIL-DEPLOYMENT.md") == td.PLAN and
          r["source"] == td.tp.modules(r["source"]) and "tail_deployment" in r["source"],
          "A14b code or plan drift")
    return r


def accepted(budget, path, h):
    base = receipt(BASE, BASE_SHA)
    expect(base, budgets=[16])
    reports = {BASE:base}
    if budget == "both":
        check(path is not None and h is not None, "need accepted A14b receipt including K64")
        extra = receipt(path, h)
        check(extra["budgets"] in ([64],[16,64]), "wrong supplementary budgets")
        for key in ("a9_sha256","a14_sha256","definitions","source"):
            check(extra[key] == base[key], "different A14b parents or code")
        reports[path] = extra
    else:
        check(budget == "16" and path is None and h is None, "unexpected supplementary inputs")
    return reports


def replay(tables, report):
    """Reproduce every A14b CSV byte, including paired CIs and transition counts."""
    for name, rows in tables.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        check(sha256(buf.getvalue().encode()).hexdigest() == report["outputs"][name+".csv"],
              "A14b replay mismatch "+name)


def collect(reports, budgets):
    """Follow only registered dev1/dev2 predictions identified by the accepted receipts."""
    files, runs, trace, obs, weights = [], {}, defaultdict(dict), {}, {}
    panels = td.nr.load_panels(ROOT/"manifests", td.nr.PANELS, 1, files)
    rows = panels["dev1"] + panels["dev2"]
    check(len({r["group_id"] for r in rows}) == len(rows) == 384 and
          all(r["role"] == "design" and r["support_role"] == "bank" for r in rows)
          and all(Counter(r["visibility"] for r in p) == dict(visible=96,normal=48,invisible=48)
                  for p in panels.values()), "development coverage")
    manifests = {f["path"]:f["sha256"] for f in files}
    for report in reports.values():
        keys = list(product(report["budgets"], SEEDS, NETS, MODES))
        for key, run in zip(keys,report["runs"],strict=True):
            k,s,a,m = key
            expect(run, k=k, training_seed=s, arch=a, mode=m, step=384, label=td.label(a,s,m,k),
                   labels=list(td.nr.PANELS), included=list(ROUTES))
            stable(runs,key,run,"A14b run")
            stable(weights,(s,a,m),(run["owner"],run["parent"],run["protocol"]["init_sha256"],
                                    run["protocol"]["weights"]),"cross-budget endpoint")
    check(len({r["run_id"] for r in runs.values()}) == len(runs) == 12*len(budgets), "A14b coverage")
    tok = td.fit_read.tokenizer()
    for (k,s,a,m),ref in runs.items():
        d = td.ts.run_dir(ref["run_id"])
        c, result, proof = td.vs.registered(d, ROOT, td.EXP)
        expect(c, panels=list(td.nr.PANELS), manifests=manifests, label=ref["label"], arch=a,
               k=k, env_hash=td.ts.ft.ENV, init_sha256=ref["protocol"]["init_sha256"])
        expect(result, processed=384, cache_hits=768, cache_writes=0, weights=ref["protocol"]["weights"])
        check(Path(c["init"]) == td.ts.run_dir(ref["parent"])/"step-00384.pt"
              and ref["parent"] in c["parents"], "wrong checkpoint")
        raw, run = td.vs.ingest((d,c,proof,c["adapter"],list(ROUTES)),ROOT,panels,files,tok,trace,None)
        check(dict(run,arch=a,mode=m,step=384,owner=ref["owner"],parent=ref["parent"],training_seed=s)
              == ref, "A14b deployment receipt mismatch")
        for route,pred in raw.items():
            obs[k,s,a,m,route] = [td.rd.fd.observe(row,pred) for row in rows]
        print(ref["label"],d.name,"verified",flush=True)
    for report in reports.values():
        ks = report["budgets"]
        selected = {k:v for k,v in obs.items() if k[0] in ks}
        arms = [dict(k=k,kq=k,kr=[16],arch=a,mode=m,route=r,training_seed=s,label=td.label(a,s,m,k),
                     invalid=sum(v["invalid"] for v in seq),greedy_conflicts=0)
                for (k,s,a,m,r),seq in selected.items()]
        layout = {f:td.nr.trace_hash({key:v for key,v in trace[f].items() if f=="support" or key[0] in ks})
                  for f in ("support","query","position")}
        inputs = files[:2]+[f for f,run in zip(files[2:],runs.values(),strict=True) if run["k"] in ks]
        expect(report, files=inputs, trace=layout, arms=arms,
               configuration={str(k):digest(td.EXP/f"configs/a14b-{k}.json") for k in ks})
        replay(td.analyze(panels,selected,tuple(ks)),report)
    return panels, obs, files


def blocks(products, draws):
    """One vector of product counts per draw, including products absent in a subset."""
    names, index = np.unique(products, return_inverse=True)
    n = len(names)
    check(n > 1 and draws > 0, "insufficient products or draws")
    rng = np.random.default_rng(td.fc.SEED)
    counts = rng.multinomial(n, np.full(n,1/n), size=draws)
    return np.vstack((np.ones(len(products),dtype=int),counts[:,index]))


def outcomes(y, seq, w):
    score = np.array([v["vis_score"] for v in seq],dtype=float)
    alarm = np.array([v["vis_alarm"] for v in seq])
    normal = y == "normal"
    visible = y == "visible"
    check(score.shape == y.shape and np.isfinite(score).all() and np.isin(alarm,[0,1]).all()
          and all((y == state).any() for state in METRICS), "invalid panel or alarm")
    # A6e returns all of its standard points. Only the fixed 20% interpolation is used.
    _,_,cut,mix,rank = next(p for p in recall.operating_points(score,normal,alarm,w)
                            if p[:2] == ("interpolated",TARGET))
    n = w[:,normal].sum(axis=1)
    check(np.all(n>0) and np.allclose((w[:,normal]*rank[:,normal]).sum(axis=1),n*TARGET/100,
                                    rtol=0,atol=1e-12), "normal FPR mismatch")
    data = {}
    for state, (native,scaled) in zip(METRICS,(("native_recall","rank_recall"),
            ("native_normal_fpr","rank_normal_fpr"),("native_invisible_fpr","rank_invisible_fpr")),strict=True):
        data[native] = alarm[None,y==state]
        data[scaled] = rank[:,y==state]
    for name in ("singles","type_hit","loc_hit","type_strict","loc_strict","joint_strict"):
        x = np.array([v[name] for v,t in zip(seq,visible,strict=True) if t])
        check(np.isin(x,[0,1]).all(), "invalid "+name)
        data["native_singles" if name=="singles" else name] = x[None,:]
    both = data["type_hit"] * data["loc_hit"]
    check(np.array_equal(data["native_singles"],data["native_recall"]*both) and
          np.array_equal(data["joint_strict"],data["type_strict"]*data["loc_strict"]),
          "native or strict attribute mismatch")
    data["both_hit"] = both
    data["rank_alarm_and_both_hit"] = data["rank_recall"] * both
    info = dict(boundary=cut, tie_fraction=mix, normal_above=int((normal & (score>cut)).sum()),
                normal_tied=int((normal & (score==cut)).sum()))
    return data,info


def rates(y, w, data):
    result = {}
    for state,names in METRICS.items():
        weight = w[:,y==state]
        total = weight.sum(axis=1)
        for name in names:
            x = data[name]
            values = recall.ratio((weight*x).sum(axis=1),total)
            if name=="rank_normal_fpr":
                check(np.allclose(values,TARGET/100), "normal budget")
                values[:] = TARGET/100
            result[name] = values, x[0] if x.shape[0]==1 else None
    return result


def contrasts(stats, y, header):
    wide,div = ROUTES
    base,tail = MODES
    for state,names in METRICS.items():
        for name in names:
            def pair(m,r):
                return stats[m,r][name]
            def gap(m):
                return pair(m,wide)[0] - pair(m,div)[0], None
            comparisons = [
                ("tail_minus_base",wide,pair(base,wide),pair(tail,wide)),
                ("tail_minus_base",div,pair(base,div),pair(tail,div)),
                ("wide_minus_div",base,pair(base,div),pair(base,wide)),
                ("wide_minus_div",tail,pair(tail,div),pair(tail,wide)),
                ("change_in_wide_minus_div","",gap(base),gap(tail)),
            ]
            for contrast,fixed,(before,left),(after,right) in comparisons:
                diff = after-before
                lo,hi,draws = recall.interval(diff)
                up = down = None
                if left is not None and header["seed"] != "mean":
                    up,down = int((right>left).sum()),int((right<left).sum())
                    check(np.isclose(diff[0],(up-down)/len(left)), "transition mismatch")
                yield dict(header,contrast=contrast,fixed=fixed,subset=state,metric=name,
                           n=int((y==state).sum()),before=before[0],after=after[0],delta=diff[0],
                           lo=lo,hi=hi,draws=draws,up=up,down=down)


def analyze(panels, obs, budgets, draws=td.fc.DRAWS):
    rows = panels["dev1"] + panels["dev2"]
    check(set(obs) == set(product(budgets,SEEDS,NETS,MODES,ROUTES))
          and all(len(seq)==len(rows) for seq in obs.values()), "unpaired arms")
    visibility = np.array([r["visibility"] for r in rows])
    categories = np.array([r["category"] for r in rows])
    ids = np.arange(len(rows))
    cut = len(panels["dev1"])
    points,effects = [],[]
    for panel,ii in (("pooled",ids),("dev1",ids[:cut]),("dev2",ids[cut:])):
        y = visibility[ii]
        w = blocks(categories[ii],draws)
        sizes = {state:int((y==state).sum()) for state in METRICS}
        for k,a in product(budgets,NETS):
            header = dict(panel=panel,k=k,arch=a,products=len(set(categories[ii])))
            by_seed = defaultdict(dict)
            for m,r in product(MODES,ROUTES):
                total = {}
                for s in SEEDS:
                    seq = obs[k,s,a,m,r]
                    data,info = outcomes(y,[seq[i] for i in ii],w)
                    stat = rates(y,w,data)
                    by_seed[s][m,r] = stat
                    points.append(dict(header,mode=m,route=r,seed=s,**sizes,**info,
                                       **{name:x[0] for name,(x,_) in stat.items()}))
                    # Average within each item and draw, after seed-specific thresholding.
                    for name,x in data.items():
                        if name not in total:
                            total[name] = x.astype(float,copy=True)
                        else:
                            total[name] += x
                for x in total.values():
                    x /= len(SEEDS)
                by_seed["mean"][m,r] = rates(y,w,total)
            for seed,stats in by_seed.items():
                effects.extend(contrasts(stats,y,dict(header,seed=seed)))
    pooled = [r for r in effects if r["panel"]=="pooled" and r["seed"]=="mean"]
    primary = [r for r in pooled if r["k"]==16 and r["metric"]=="rank_recall"]
    return dict(primary=primary,pooled=pooled,points=points,effects=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget",choices=("16","both"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--a14b",type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    start,cpu = time.monotonic(),time.process_time()
    d = args.out
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="" and os.sched_getaffinity(0)<={42,43},
          "CPU allocation")
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and not d.is_symlink(),
          "fresh score directory")
    plan = (td.EXP/"records/TAIL-ALARM.md").read_bytes()
    marker = b"<!-- end protocol -->\n"
    check(marker in plan and sha256(plan.split(marker)[0]+marker).hexdigest()==PLAN, "A14c protocol")
    budgets = td.BUDGETS[args.budget]
    reports = accepted(args.budget,args.a14b,args.sha256)
    panels,obs,files = collect(reports,budgets)
    tables = analyze(panels,obs,budgets)
    check(len(tables["primary"])==10 and all(r["n"]==192 and r["products"]==24
          and r["draws"]==td.fc.DRAWS for r in tables["primary"]), "primary coverage")
    inputs = {str(path/"summary.json"):digest(path/"summary.json") for path in reports}
    check(list(inputs.values())==([BASE_SHA] if len(budgets)==1 else [BASE_SHA,args.sha256]),
          "changed A14b receipt")
    modules = td.tp.modules((*reports[BASE]["source"],"fit_recall","tail_alarm","exposure_audit"))
    td.vs.save(d,tables,dict(stage="A14c",protocol=PLAN,inputs=inputs,files=files,source=modules,
        budgets=budgets,training_seeds=SEEDS,seed=td.fc.SEED,draws=td.fc.DRAWS,target_pct=TARGET,
        command=sys.orig_argv,python=sys.version,numpy=np.__version__,gpu_hours=0,
        cpus=sorted(os.sched_getaffinity(0)),elapsed=time.monotonic()-start,cpu_seconds=time.process_time()-cpu))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
