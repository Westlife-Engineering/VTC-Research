"""A10d. Paired 384-step transfer on the accepted A10 recheck only, CPU only."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import gradient_choice as gc
from .exposure_audit import expect, read
from .locks import ROOT, digest, disk
from .records import EXP, RUNS, new
from .score_io import CODES, NONE, check, unique_keys

PLAN_SHA = "c0ccbd7aa76c148a774af2d27f7858590ccd3a8246ad437fddca671c8083a72e"
AMENDMENT_SHA = "5950ea622b0bdd18adfd0f9109b31687b89d3ab1fad00891b12851a2ba12b5b6"
TRAIN_SHA = "18220176bfacc0a93ebb65f32182bc1a0fd2e860415c6020c9273fa551ca6ce8"
STAGE = "recheck"
PANEL = "a6_recheck"
RARE = ("YW","BX")
MODES = ("negative","matched_negative")
STEP = 384
VISIBLE = ("true_win","type_strict","type_conditional_ce","type_hit","type_null",
           "type_invalid","vis_alarm","singles")
NEGATIVE = ("vis_alarm","type_alarm","type_rare","type_null","type_invalid")
DISTRACTORS = ("rare_win","YW_win","BX_win")
BINARY = set(VISIBLE[3:]+NEGATIVE+("type_strict",))
SUBSETS = {"visible_rare":VISIBLE, "visible_other":VISIBLE+DISTRACTORS, "visible":VISIBLE,
           "normal":NEGATIVE+DISTRACTORS, "invisible":NEGATIVE+DISTRACTORS}


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def training_lock():
    path = EXP/"results/gradient_semantic.csv"
    check(digest(path)==TRAIN_SHA, "A10c training table")
    for arch in gc.NETS:
        counts = {r["code"]:int(r["true_n"]) for r in records(path)
                  if r["trajectory"]=="negative" and r["arch"]==arch and r["field"]=="type"
                  and (r["first"],r["last"])==("1","384")}
        check(counts.keys()==CODES.keys() and sum(counts.values())==1536
              and {k:v for k,v in counts.items() if v<=29}=={"YW":15,"BX":29}, "rare training group")


def source_index(sources, frozen):
    wanted = {(a,m,t):h for a,m,t,h in frozen["selected_weights"]}
    found = {(r["arch"],r["mode"],int(r["step"])):r for r in sources}
    check(all(r["stage"]==STAGE for r in sources) and len(wanted)==len(frozen["selected_weights"])
          and len(sources)==len(found)==len({r["run"] for r in sources}) and
          {k:r["checkpoint_sha256"] for k,r in found.items()}==wanted, "accepted sources")
    subset = {}
    for a in gc.NETS:
        for m in (gc.BASE,*MODES):
            key = (a,m,STEP)
            check(key in found and list(key) in frozen["required"], "384 endpoint")
            row = found[key]
            spec = (gc.fp if m==gc.BASE else gc.gp).plan(STAGE,*key)
            expect(row,label=spec["label"],reused=str(int(m==gc.BASE)))
            subset[a,m] = row
    return subset


def accepted(selection, d, receipt_sha):
    """Only the signed-off recheck report can admit runs. Never replay selection."""
    check(d is not None and d!=selection and gc.fp.HOLD[STAGE]==PANEL, "recheck only")
    for path in (selection,d):
        check(path.parent==ROOT/"scores" and path.resolve()==path, "score directory")
    summary = d/"summary.json"
    check(summary.resolve()==summary and digest(summary)==receipt_sha, "recheck receipt hash")
    report = read(summary)
    expect(report,stage=STAGE,panel=gc.fp.LOCK[PANEL],version=gc.gp.VERSION,modules=gc.modules(),
           a6=gc.fn.CHOICE,a6_recheck=gc.fn.RECHECK,training=gc.gp.TRAIN_SHA,
           preregistration=gc.gp.PLAN_SHA,seed=gc.fc.SEED,draws=gc.fc.DRAWS,tolerance=gc.fn.TOL)
    files = report["outputs"]
    expected = {"branches.json","sources.csv","metrics.csv","points.csv","comparisons.csv"}
    check(files.keys()==expected and 0<=report["max_error"]<=gc.fn.TOL
          and all((d/f).resolve()==d/f and digest(d/f)==h for f,h in files.items()), "recheck outputs")
    # gradient_choice verified the grid before issuing this recheck. Only the
    # frozen receipt itself is in scope here, never selection tables or scores.
    path = selection/gc.RECEIPT
    check(path.resolve()==path and digest(path)==report["choice"], "choice receipt")
    frozen = read(path)
    expect(frozen,version=gc.gp.VERSION,panels=gc.fp.LOCK,anchor=gc.rp.ANCHOR_SHA,
           preregistration=gc.gp.PLAN_SHA,training=gc.gp.TRAIN_SHA,branches=files["branches.json"],
           a6_choices=gc.fn.CHOICE,a6_summary=gc.A6_SUMMARY)
    return source_index(records(d/"sources.csv"),frozen),report["choice"]


def wins(score,others):
    return sum((score>v)+.5*(score==v) for v in others)/len(others)


def item(q,p,observation):
    """Compare semantic types, including ties. An invalid vocabulary winner is never null."""
    ids = [q["option_ids"][a] for a in q["letters"]]
    y = q["semantic_answer"]
    z = dict(zip(ids,p["logits"],strict=True))
    check(set(z)==set(CODES)|{NONE} and len(z)==len(ids) and p["option_order"]==ids
          and ids[q["target"]]==y and np.isfinite(p["logits"]).all(), "type menu")
    winner = q["option_ids"].get(p["pred"])
    result = {k:observation[k] for k in ("vis_alarm","singles","type_hit","type_strict",
                                        "type_alarm","type_invalid")}
    result.update(type_rare=winner in RARE,type_null=winner==NONE)
    check(int(result["type_null"])+int(result["type_alarm"])+int(result["type_invalid"])==1,
          "type response partition")
    if y!=NONE:
        result["true_win"] = wins(z[y],[z[k] for k in CODES if k!=y])
        result["type_conditional_ce"] = gc.fn.factor(ids,p["logits"],q["target"],True)[1]
    if y not in RARE:
        others = [z[k] for k in CODES if k not in RARE and k!=y]
        check(len(others)==(6 if y==NONE else 5), "distractor denominator")
        result["YW_win"],result["BX_win"] = (wins(z[k],others) for k in RARE)
        result["rare_win"] = (result["YW_win"]+result["BX_win"])/2
    return result


def replay(source,rows,locks,choice_sha):
    expect(source,stage=STAGE,step=str(STEP))
    mode = source["mode"]
    check(mode in (gc.BASE,*MODES), "unexpected arm")
    spec = (gc.fp if mode==gc.BASE else gc.gp).plan(STAGE,source["arch"],mode,STEP)
    expect(source,label=spec["label"])
    d = RUNS/source["run"]
    check(d.parent==RUNS and d.resolve()==d and all((d/f).resolve()==d/f for f in
          ("config.json","evidence.json","pred.jsonl","layouts.jsonl.gz"))
          and digest(d/"evidence.json")==source["evidence"]
          and digest(d/"config.json")==source["config"], "registered run")
    # receipt() hashes predictions. Check the run's exclusive panel before that I/O.
    c = read(d/"config.json")
    expect(c,**spec)
    expect(c,action="eval",panels=[PANEL],manifests=gc.rp.expected(STAGE),
           fit_choice_sha256=gc.fn.CHOICE if mode==gc.BASE else choice_sha,
           init_sha256=source["checkpoint_sha256"],routes=list(gc.fp.ROUTES))
    registered,files = gc.fr.receipt(d,"eval")
    check(registered==c and files["pred.jsonl"]["sha256"]==source["prediction_sha256"]
          and read(d/"result.json")["weights"]==source["weights"], "accepted predictions")
    data = []
    with gzip.open(d/"layouts.jsonl.gz","rt") as layouts, (d/"pred.jsonl").open() as predictions:
        for i,(row,line) in enumerate(zip(rows,layouts,strict=True)):
            layout = json.loads(line,object_pairs_hook=unique_keys)
            expect(layout,panel=PANEL)
            triple = [json.loads(next(predictions),object_pairs_hook=unique_keys) for _ in range(3)]
            check(all(p["panel"]==PANEL for p in triple), "mixed panels")
            obs = gc.fr.triplet(d,c,row,PANEL,i,i,layout,triple)
            gc.fr.stable(locks,row["group_id"],gc.fr.sha([layout["route"],layout["slots"],layout["positions"]]))
            data.append(item(row["questions"]["type"],triple[1],obs))
        check(not predictions.readline() and len(data)==len(rows), "incomplete stage")
    return data


def groups(rows):
    state = np.asarray([r["visibility"] for r in rows])
    rare = np.array([r["questions"]["type"]["semantic_answer"] in RARE for r in rows])
    visible = state=="visible"
    check(len({r["group_id"] for r in rows})==len(rows) and not np.any(rare & ~visible)
          and np.isin(state,("visible","normal","invisible")).all(), "workpiece identity or state")
    return dict(visible_rare=visible & rare,visible_other=visible & ~rare,visible=visible,
                normal=state=="normal",invisible=state=="invisible")


def estimate(x,y,weights,products,binary):
    n = len(x)
    check(x.shape==y.shape==(n,) and weights.shape[1]==n and np.isfinite(x).all()
          and np.isfinite(y).all(), "paired observations")
    result = dict(before=None,after=None,delta=None,lo=None,hi=None,draws=0,
                  before_count=None,after_count=None,up=None,down=None)
    if n==0:
        return result
    result.update(before=x.mean(),after=y.mean(),delta=(y-x).mean())
    if binary:
        check(np.isin(x,(0.,1.)).all() and np.isin(y,(0.,1.)).all(), "binary metric")
        result.update(before_count=int(x.sum()),after_count=int(y.sum()),
                      up=int((y>x).sum()),down=int((y<x).sum()))
        check(abs(result["delta"]-(result["up"]-result["down"])/n)<1e-12, "paired counts")
    if n>=24 and products>=6:
        draws = gc.recall.ratio(weights@(y-x),weights.sum(axis=1))
        check(abs(draws[0]-result["delta"])<1e-12, "object average")
        result["lo"],result["hi"],result["draws"] = gc.recall.interval(draws)
    return result


def compare(rows,weights,values):
    products = np.asarray([r["category"] for r in rows])
    for subset,mask in groups(rows).items():
        ix = np.flatnonzero(mask)
        nprod = len(set(products[ix]))
        w = weights[:,ix].astype(float)
        counts = {route+"_n":int(sum(ix%3==i)) for i,route in enumerate(gc.fp.ROUTES)}
        for name in SUBSETS[subset]:
            for arch in gc.NETS:
                def scores(m):
                    return np.asarray([values[arch,m][i][name] for i in ix],float)
                x = scores(gc.BASE)
                for mode in MODES:
                    stats = estimate(x,scores(mode),w,nprod,name in BINARY)
                    yield dict(stage=STAGE,arch=arch,mode=mode,step=STEP,subset=subset,metric=name,
                               n=len(ix),products=nprod,**counts,**stats)


def crosscheck(results,points):
    ref = {(r["arch"],r["mode"],r["subset"],r["metric"]):r for r in points if int(r["step"])==STEP}
    for r in results:
        if r["subset"] not in ("visible","normal","invisible") or r["metric"] not in BINARY:
            continue
        if r["metric"]=="type_rare" or (r["metric"]=="type_null" and r["subset"]!="visible"):
            continue
        for mode,value in ((gc.BASE,r["before"]),(r["mode"],r["after"])):
            point = ref[r["arch"],mode,r["subset"],r["metric"]]
            check(int(point["n"])==r["n"] and abs(float(point["mean"])-value)<1e-12,
                  "A10 native result mismatch")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection",type=Path,required=True,help="A10 directory, only gradient_choices.json is read")
    ap.add_argument("--recheck",type=Path,required=True,help="accepted A10 gradient_choice recheck directory")
    ap.add_argument("--sha256",required=True,help="SHA-256 of the accepted recheck summary.json")
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    d = args.out
    start = time.monotonic()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="", "CPU only")
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists(), "fresh output")
    disk(1<<26)
    plan = (EXP/"records/GRADIENT-TRANSFER.md").read_bytes()
    check(sha256(plan[:2555]).hexdigest()==PLAN_SHA and sha256(plan[:7785]).hexdigest()==AMENDMENT_SHA,
          "transfer preregistration and recheck restriction")
    training_lock()
    sources,choice_sha = accepted(args.selection,args.recheck,args.sha256)
    rows,weights = gc.cohort(STAGE)
    locks = {}
    values = {k:replay(s,rows,locks,choice_sha) for k,s in sources.items()}
    results = list(compare(rows,weights,values))
    crosscheck(results,records(args.recheck/"points.csv"))
    d.mkdir()
    gc.fc.save(d,"gradient_transfer_recheck",results)
    gc.fc.save(d,"sources",list(sources.values()))
    new(d/"summary.json",dict(command=sys.orig_argv,stage=STAGE,step=STEP,rare=RARE,
        host=os.uname().nodename,cpu=sorted(os.sched_getaffinity(0)),elapsed=time.monotonic()-start,
        plan=PLAN_SHA,amendment=AMENDMENT_SHA,training_table=TRAIN_SHA,choice=choice_sha,
        receipt=str(args.recheck/"summary.json"),receipt_sha256=args.sha256,panel=gc.fp.LOCK[PANEL],
        seed=gc.fc.SEED,draws=gc.fc.DRAWS,python=sys.version,numpy=np.__version__,
        modules=dict(gc.modules(),gradient_transfer=digest(__file__),
                     tests=digest(EXP/"tests/test_gradient_transfer.py")),
        outputs={f.name:digest(f) for f in sorted(d.iterdir())}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
