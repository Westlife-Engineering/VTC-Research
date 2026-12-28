"""A12b. Frozen replay of early peak-rate screening on complete A12 trajectories."""
import argparse
import csv
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np

from . import peak_choice as pc
from .locks import ROOT, digest
from .peak_probe import NETS, SCHEDULES, MODES, STEPS, read
from .records import EXP, new
from .score_io import check

PLAN = "00974f7460fd5a9ff07e3140b8e6c5dc02430e37563c37a721e687253b326565"
# Total updates, calls to the selection panel, number of schedules taken to the terminal step.
BUDGET = dict(center=(384,0,1), top1_96=(576,3,1), top1_192=(768,3,1),
              stages=(672,5,1), top2_96=(864,5,2), full=(1152,3,3))
METRICS = ([("all",m) for m in ("ce","vis_ce","type_ce","loc_ce","auroc","hit","invalid")]
           + [("visible",m) for m in ("singles","joint_strict","type_hit","loc_hit")]
           + [(v,"vis_alarm") for v in ("visible","normal","invisible")])


def screen(x):
    """Loss tensor: bootstrap replicate x step x rate, in canonical tie order."""
    x = np.asarray(x)
    check(x.ndim==3 and x.shape[1:]==(3,3) and len(x)>0 and
          np.isfinite(x).all() and np.all(x>=0), "expected finite 3x3 CE grid")
    check(MODES==("base","slow","fast") and STEPS==(96,192,384), "grid order")
    keep2 = np.argsort(x[:,0],axis=1,kind="stable")[:,:2]
    # Resolve ties with A12's original order, independent of the 96-step rank.
    eligible = (keep2[:,:,None] == np.arange(3)).any(axis=1)
    def best(j, short=False):
        return (np.where(eligible,x[:,j],np.inf) if short else x[:,j]).argmin(1)
    return dict(center=np.zeros(len(x),dtype=int),top1_96=best(0),top1_192=best(1),
                stages=best(1,True),top2_96=best(2,True),full=best(2))


def choices(data,w):
    check(set(data)==set(pc.candidates()), "incomplete training grid")
    out=[]
    n=w.shape[1]
    check(len(w)>1 and np.all(w>=0) and np.all(w[0]==1) and np.all(w.sum(1)==n),
          "paired product sampling")
    for a,s in product(NETS,SCHEDULES):
        values=np.array([data[a,s,m,t]["ce"] for m,t in pc.OPTIONS])
        check(values.shape==(9,n), "wrong grid or manifest size")
        losses=(w@values.T/n).reshape(len(w),3,3)
        losses[0]=values.mean(1).reshape(3,3)
        picks=screen(losses)
        for rule,idx in picks.items():
            total,calls,terminal=BUDGET[rule]
            m=MODES[idx[0]]
            selected=float(losses[0,2,idx[0]])
            full=float(losses[0,2,picks["full"][0]])
            check(selected>=full, "invalid terminal choice")
            out.append(dict(arch=a,schedule=s,rule=rule,mode=m,lr=pc.rp.RATES[m],
                updates=total,nonzero=total-terminal*int(s=="warm_cosine"),events=8*total,
                answers=24*total,selection_calls=calls,selection_questions=3*n*calls,
                terminal_ce=selected,terminal_gap=selected-full,full_mode=MODES[picks["full"][0]],
                match=int(idx[0]==picks["full"][0]),
                match_frequency=float(np.mean(idx[1:]==picks["full"][1:])),
                **{f"p_{m}":float(np.mean(idx[1:]==j)) for j,m in enumerate(MODES)}))
    return out


def comparisons(selected):
    cells={(r["arch"],r["schedule"],r["rule"]):(r["arch"],r["schedule"],r["mode"],384)
           for r in selected}
    check(len(selected)==len(cells)==len(NETS)*len(SCHEDULES)*len(BUDGET) and
          set(cells)==set(product(NETS,SCHEDULES,BUDGET)), "screen decision keys")
    for a,s in product(NETS,SCHEDULES):
        for rule in BUDGET:
            if rule!="full":
                yield a,s,rule,"minus_full",cells[a,s,"full"],cells[a,s,rule]
    for a,rule in product(NETS,BUDGET):
        yield a,"both",rule,"cosine_minus_constant",cells[a,"constant",rule],cells[a,"warm_cosine",rule]


def effects(selected,stats,y):
    for a,s,rule,contrast,before,after in comparisons(selected):
        for subset,m in METRICS:
            n=len(y) if subset=="all" else int((y==subset).sum())
            (x,b),(z,e)=(stats[k][subset,m] for k in (before,after))
            diff=z-x
            lo,hi,num=pc.gc.recall.interval(diff)
            check(num==pc.fc.DRAWS and (before!=after or not np.any(diff)), "draw coverage")
            up=down=None
            if b is not None:
                up,down=int((e>b).sum()),int((e<b).sum())
                check(len(b)==len(e)==n and np.isclose(diff[0],(up-down)/n), "paired counts")
            yield dict(arch=a,schedule=s,rule=rule,contrast=contrast,subset=subset,metric=m,
                       base_mode=before[2],mode=after[2],n=n,before=x[0],after=z[0],
                       delta=diff[0],lo=lo,hi=hi,draws=num,up=up,down=down)


def verify(d,sha):
    check(d.resolve()==d and d.parent==ROOT/"scores" and digest(d/"summary.json")==sha,
          "unverified receipt")
    info=read(d/"summary.json")
    check(all((d/k).resolve().parent==d and digest(d/k)==v
              for k,v in info["outputs"].items()), "changed tables")
    return info


def audit_select(d,sha):
    receipt=d/pc.RECEIPT
    info=verify(d,sha)
    check(info["stage"]=="select","selection first")
    frozen=pc.audit_receipt(receipt)
    paths={s:Path(v["path"]) for s,v in frozen["prior"].items()}
    prior=pc.previous(paths)
    locks={}
    rows,w=pc.gc.cohort("select")
    data,sources,_,_=pc.collect(paths,prior,rows,locks)
    check(pc.selection(paths,prior,data,sources,w[1:]/len(rows))==frozen, "peak choice drift")
    chosen=choices(data,w)
    return dict(plan=PLAN,program=digest(Path(__file__)),selection=sha,version=pc.pp.VERSION,
                peaks=digest(receipt),seed=pc.fc.SEED,draws=pc.fc.DRAWS,decisions=chosen), (
                {r["group_id"] for r in rows},paths,prior,locks,receipt,frozen)


def audit_recheck(d,sha,args,decision,context):
    info=verify(args.frozen,args.frozen_sha)
    check(info["stage"]=="select" and info["source"]==args.select_sha and
          set(info["outputs"])=={"choices.csv","choices.json"} and
          read(args.frozen/"choices.json")==decision, "screening choices changed")
    seen,paths,prior,locks,receipt,frozen=context
    info=verify(d,sha)
    check(info["stage"]=="recheck" and info["version"]==pc.pp.VERSION and
          info["choice"]==digest(receipt) and info["prior"]==frozen["prior"] and
          info["panel"]==pc.fp.LOCK["a6_recheck"] and info["modules"]==pc.modules() and
          info["training"]==pc.pp.TRAIN_SHA and info["preregistration"]==pc.pp.PLAN_SHA
          and {"sources.csv","metrics.csv","comparisons.csv"}<=set(info["outputs"]),
          "incompatible A12 recheck")
    rows,w=pc.gc.cohort("recheck")
    check(not seen.intersection(r["group_id"] for r in rows), "recheck overlap")
    data,sources,_,parts=pc.collect(paths,prior,rows,locks,receipt,frozen)
    with (d/"sources.csv").open() as f:
        check(list(csv.DictReader(f))==[{k:str(v) if v is not None else "" for k,v in r.items()}
                                       for r in sources], "recheck sources changed")
    y=np.array([r["visibility"] for r in rows])
    stats={k:pc.estimates(y,data[k],parts[k],w) for k in data if k[-1]==384}
    check(len(stats)==12, "incomplete recheck grid")
    outputs=[]
    for r in decision["decisions"]:
        a,s,m=r["arch"],r["schedule"],r["mode"]
        outputs.append(dict(arch=a,schedule=s,rule=r["rule"],mode=m,
                            **pc.fc.line(rows,data[a,s,m,384],"a6_recheck","all")))
    return outputs,list(effects(decision["decisions"],stats,y))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--select",type=Path,required=True)
    p.add_argument("--select-sha",required=True)
    p.add_argument("--frozen",type=Path)
    p.add_argument("--frozen-sha")
    p.add_argument("--recheck",type=Path)
    p.add_argument("--recheck-sha")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    flags=[a.frozen,a.frozen_sha,a.recheck,a.recheck_sha]
    check(all(flags) or not any(flags), "incomplete second stage")
    d=a.out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and d.resolve()==d and
          d.parent==ROOT/"scores" and d.name.startswith("a12b-") and not d.exists(),
          "new CPU evidence only")
    for path in (ROOT/"scores/a12b-prereg",EXP/"records"):
        check(digest(path/"PEAK-SCREEN.md")==PLAN,"screening plan drift")
    decision,context=audit_select(a.select,a.select_sha)
    if a.recheck:
        arms,comparisons=audit_recheck(a.recheck,a.recheck_sha,a,decision,context)
        d.mkdir()
        pc.fc.save(d,"metrics",arms)
        pc.fc.save(d,"effects",comparisons)
    else:
        d.mkdir()
        new(d/"choices.json",decision)
        pc.fc.save(d,"choices",decision["decisions"])
    new(d/"summary.json",dict(stage="recheck" if a.recheck else "select",source=a.select_sha,
        frozen=a.frozen_sha,recheck=a.recheck_sha,program=digest(Path(__file__)),
        plan=PLAN,command=sys.orig_argv,outputs={x.name:digest(x) for x in d.iterdir()}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
