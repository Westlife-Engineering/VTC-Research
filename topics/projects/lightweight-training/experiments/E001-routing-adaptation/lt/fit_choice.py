"""Frozen training and validation curves, minima and held-out comparisons for A6."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

from .fit_probe import ARCHES, SHARED, LATE, ROUTES, HOLD, VERSION, plan
from .fit_read import manifest, parse, sha
from .locks import ROOT,digest
from .records import labels,read,new
from .score_io import check

PHASES = ("original","repeat")
GRID = SHARED+LATE
START = (0,96,384)
SEED = 20261228
DRAWS = 2000


def key(arch,phase,step):
    return arch, ("shared" if step in SHARED else phase), step


def unique_keys(steps=GRID):
    return list(dict.fromkeys(key(a,p,s) for s in steps for p in PHASES for a in ARCHES))


def save(d,name,items):
    check(items and all(x.keys()==items[0].keys() for x in items),"heterogeneous table "+name)
    with (d/(name+".csv")).open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def auroc(status,score):
    pos,neg=score[status],np.sort(score[~status])
    if not len(pos) or not len(neg):
        return None
    return float((np.searchsorted(neg,pos,"left")+np.searchsorted(neg,pos,"right")).mean()/2/len(neg))


def product_matrix(products,draws=DRAWS,seed=SEED):
    names,inds=np.unique(np.asarray(products),return_inverse=True)
    n=len(names)
    check(n>1,"insufficient products")
    rng=np.random.default_rng(seed)
    reps=rng.multinomial(n,np.full(n,1/n),size=draws)
    weights=reps[:,inds].astype(float)
    return weights/weights.sum(axis=1,keepdims=True)


def ci(x):
    return tuple(map(float,np.quantile(x,[.025,.975])))


def select(losses,weights):
    """Rows are checkpoints, columns are paired observations."""
    check(losses.ndim==2 and losses.shape[1]==weights.shape[1] and np.isfinite(losses).all(),"loss shape")
    means=losses.mean(axis=1)
    best=int(np.argmin(means))
    boot=weights@losses.T
    delta=boot-boot[:,best,None]
    sd=delta.std(axis=0,ddof=1)
    early=int(np.flatnonzero(means-means[best]<=sd)[0])
    p=np.bincount(boot.argmin(axis=1),minlength=len(means))/len(boot)
    return best,early,p,sd,delta


def line(rows,data,name,part,n=None):
    n=len(rows) if n is None else n
    check(0<n<=len(rows),"cohort length")
    y=np.asarray([r["visibility"] for r in rows[:n]])
    v=y=="visible"
    a={k:z[:n] for k,z in data.items()}
    stats=dict(cohort=name,route=part,n=n,visible=int(v.sum()),normal=int((y=="normal").sum()),
               invisible=int((y=="invisible").sum()))
    for k in ("ce","vis_ce","type_ce","loc_ce","brier","confidence","hit","invalid","menu_hit"):
        stats[k]=float(a[k].mean())
    stats["menu_confidence_minus_accuracy"]=stats["confidence"]-stats["menu_hit"]
    for state in ("normal","invisible","visible"):
        idx=y==state
        stats[state+"_ce"]=float(a["ce"][idx].mean()) if idx.any() else None
        stats[state+"_vis_alarm"]=int(a["vis_alarm"][idx].sum())
        stats[state+"_singles"]=int(a["singles"][idx].sum())
    for k in ("type_hit","loc_hit","type_strict","loc_strict","joint_strict"):
        stats["visible_"+k]=int(a[k][v].sum())
    stats["auroc"]=auroc(v,a["vis_score"])
    return stats


def read_grid(stage,keys,choice=None):
    ids=[plan(stage,*k)["label"] for k in keys]
    dirs=labels(*ids)
    data,provenance,locks={},[],{}
    for d,k in zip(dirs,keys,strict=True):
        probe,meta=parse(d,stage,*k,locks,choice)
        data[k]=probe
        provenance.append(meta)
        print(meta["label"],meta["run"],"verified",flush=True)
    return data,provenance


def summary_tables(data):
    out=[]
    for (arch,phase,step),e in data.items():
        header=dict(arch=arch,phase=phase,step=step)
        for panel,a in e.items():
            rows,_=manifest(panel)
            if panel in HOLD.values():
                out.append(dict(header,**line(rows,a,panel,"all")))
                for i,name in enumerate(ROUTES):
                    out.append(dict(header,**line(rows[i::3],{k:v[i::3] for k,v in a.items()},panel,name)))
            else:
                out.append(dict(header,**line(rows,a,"fixed192","all",192)))
                out.append(dict(header,**line(rows,a,"warm","all",768)))
                if step:
                    out.append(dict(header,**line(rows,a,"seen","all",min(8*step,len(rows)))))
    return out


def choose_curves(data):
    rows,_=manifest("a6_select")
    weights=product_matrix([r["category"] for r in rows])
    all_metrics=summary_tables(data)
    fixed={(r["arch"],r["phase"],r["step"]):r["ce"] for r in all_metrics if r["cohort"]=="fixed192"}
    check(len(fixed)==len(data),"fixed training cohort coverage")
    points,decisions=[],[]
    needed=set()
    for arch in ARCHES:
        for phase in PHASES:
            keys=[key(arch,phase,s) for s in GRID]
            train=np.array([fixed[k] for k in keys])
            losses=np.stack([data[k]["a6_select"]["ce"] for k in keys])
            idx,first,win,err,gaps=select(losses,weights)
            means=losses.mean(1)
            put=GRID[idx]
            needed.update(key(arch,phase,s) for s in (put,*START))
            for j,s in enumerate(GRID):
                lo,hi=ci(gaps[:,j])
                step_gap=float(means[j]-means[j-1]) if j else None
                sl,sh=ci(weights@(losses[j]-losses[j-1])) if j else (None,None)
                tl=float(train[j]-train[j-1]) if j else None
                points.append(dict(arch=arch,phase=phase,step=s,selected=int(j==idx),bootstrap_frequency=float(win[j]),
                                   first192_ce=float(train[j]),select_ce=float(means[j]),gap=float(means[j]-means[idx]),
                                   gap_lo=lo,gap_hi=hi,paired_se=float(err[j]),train_delta=tl,
                                   select_delta=step_gap,delta_lo=sl,delta_hi=sh))
            late=list(range(idx+1,len(GRID)))
            separated=[means[j]>means[idx] and train[j]<train[idx] for j in late]
            consecutive=[j for j in range(len(late)-1) if separated[j] and separated[j+1]
                         and train[late[j+1]]<train[late[j]]]
            strong=any(ci(gaps[:,late[j]])[0]>0 and ci(gaps[:,late[j+1]])[0]>0 for j in consecutive)
            decisions.append(dict(arch=arch,phase=phase,minimum=put,earliest_paired_se=GRID[first],
                       minimum_ce=float(means[idx]),minimum_frequency=float(win[idx]),last_ce=float(means[-1]),
                       sustained_divergence=bool(consecutive),positive_lower_limits=strong,
                       improving_at_boundary=bool(idx==len(GRID)-1 and means[-1]<means[-2] and train[-1]<train[-2]),
                       improvement_over_96=float(means[GRID.index(96)]-means[idx]),
                       improvement_over_384=float(means[-1]-means[idx])))
    return all_metrics,points,decisions,sorted(needed)

def recheck_tables(data,decisions):
    rows,_=manifest("a6_recheck")
    w=product_matrix([r["category"] for r in rows])
    statuses=np.asarray([r["visibility"] for r in rows])
    metrics,comparisons=summary_tables(data),[]
    chosen={(r["arch"],r["phase"]):r["minimum"] for r in decisions}
    for a in ARCHES:
        for phase in PHASES:
            target=chosen[a,phase]
            before=[(a,s,"selected_vs_"+str(s)) for s in START]
            if a!="m512":
                before.append(("m512",chosen["m512",phase],"selected_vs_selected"))
                before.extend(("m512",s,"equal_steps") for s in (96,384))
                before.extend(("m512",s,"selection_interaction") for s in (96,384))
            for b,s,name in before:
                ls=chosen["m512",phase] if name=="selection_interaction" else s
                rs=s if name=="equal_steps" else target
                left=data[key(b,phase,ls)]["a6_recheck"]
                right=data[key(a,phase,rs)]["a6_recheck"]
                for field,subset in (("ce","all"),("vis_ce","all"),("loc_ce","all"),("type_ce","all"),
                                     ("brier","all"),("hit","all"),("singles","visible"),("joint_strict","visible"),
                                     ("vis_alarm","normal"),("vis_alarm","invisible"),("loc_hit","visible"),
                                     ("type_hit","visible")):
                    ids=statuses==subset if subset!="all" else np.ones(len(rows),bool)
                    l,r=left[field][ids],right[field][ids]
                    if name=="selection_interaction":
                        l=l-data[key(b,phase,s)]["a6_recheck"][field][ids]
                        r=r-data[key(a,phase,s)]["a6_recheck"][field][ids]
                    d=r-l
                    weights=w[:,ids]
                    total=weights.sum(axis=1)
                    valid=total>0
                    lo,hi=ci((weights[valid]@d)/total[valid])
                    binary=name!="selection_interaction" and field not in ("ce","vis_ce","loc_ce","type_ce","brier","hit")
                    comparisons.append(dict(arch=a,phase=phase,comparison=name,before_arch=b,before_step=ls,
                                       common_reference=s if name=="selection_interaction" else None,
                                       after_step=rs,subset=subset,metric=field,n=len(d),before=float(l.mean()),
                                       after=float(r.mean()),delta=float(d.mean()),lo=lo,hi=hi,draws=int(valid.sum()),
                                       up=int((d>0).sum()) if binary else None,down=int((d<0).sum()) if binary else None))
    return metrics,comparisons


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--recheck",type=Path)
    ap.add_argument("--prefix",action="store_true")
    args=ap.parse_args()
    start=time.monotonic()
    d=args.out
    check(d.parent==ROOT/"scores" and not d.exists(),"fresh scores location")
    check(not(args.prefix and args.recheck),"one stage")
    stage="recheck" if args.recheck else "select"
    d.mkdir()
    if args.recheck:
        f=args.recheck
        c=read(f)
        check(c["version"]==VERSION and digest(f)==read(f.parent/"summary.json")["outputs"]["choices.json"],
              "invalid choice lock")
        needed=[tuple(x) for x in c["needed"]]
        check(len(set(needed))==len(needed) and set(needed)<=set(unique_keys()),"duplicate choices")
        data,src=read_grid(stage,needed,f)
        lines,effects=recheck_tables(data,c["decisions"])
        save(d,"recheck",lines)
        save(d,"effects",effects)
    else:
        data,src=read_grid(stage,unique_keys(SHARED if args.prefix else GRID))
        if args.prefix:
            save(d,"prefix",summary_tables(data))
        else:
            lines,points,decisions,needed=choose_curves(data)
            save(d,"curves",lines)
            save(d,"selection",points)
            save(d,"decisions",decisions)
            refs={(e["arch"],e["phase"],e["step"]):e["checkpoint_sha256"] for e in src}
            new(d/"choices.json",dict(version=VERSION,decisions=decisions,needed=needed,selection_sources=sha(src),
                                      evaluations={plan("recheck",*k)["label"]:refs[k] for k in needed},
                                      select=manifest("a6_select")[1],recheck=digest(ROOT/"manifests/a6_recheck.jsonl")))
    save(d,"sources",src)
    files={path.name:digest(path) for path in sorted(d.iterdir())}
    new(d/"summary.json",dict(outputs=files,seed=SEED,draws=DRAWS,version=VERSION,
                stage="prefix" if args.prefix else stage,choice=digest(args.recheck) if args.recheck else None,
                command=sys.argv,python=sys.version,numpy=np.__version__,elapsed=time.monotonic()-start,
                modules={m:digest(Path(__file__).with_name(m+".py")) for m in ("fit_probe","fit_read","fit_choice")}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
