"""A8. Schedule sensitivity at fixed duration and after individual checkpoint selection."""
import argparse
from pathlib import Path
import sys

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, rate_grid as rg, rate_probe as rp
from .rate_probe import SCHEDULE_ARCHES as NETS, SCHEDULES, SCHEDULE_STEPS as STEPS
from .locks import ROOT,digest
from .records import labels,read,new
from .score_io import check

METHODS = (*SCHEDULES,"winner")
PAIRS = (("tail_cosine","constant"),("warm_constant","constant"),("warm_cosine","warm_constant"))


def resolve(a,m,t):
    check(a in NETS and m in SCHEDULES and (t in STEPS or t==336 and m in SCHEDULES[:2]), "endpoint")
    use_a6 = m=="constant" and t!=336 or m=="tail_cosine" and t<=288
    return a,"historic" if use_a6 else m,t


def candidates():
    return sorted({resolve(a,m,t) for a in NETS for m in SCHEDULES
                   for t in STEPS+((336,) if m in SCHEDULES[:2] else ())})


def reuse(k,stage,a6):
    a,m,t=k
    return m=="historic" and rg.reusable(a,"base",t,stage,a6)


def collect(a6path,keys,stage,choice=None):
    a6 = rg.load_a6(a6path)
    ordered = sorted(keys,key=lambda k:(not reuse(k,stage,a6),k))
    def name(k):
        a,_,t = k
        return (fp.plan(stage,*rg.old_key(a,t)) if reuse(k,stage,a6) else rp.plan(stage,*k))["label"]
    dirs = labels(*(name(k) for k in ordered))
    data,locks,sources,train = {},{},[],[]
    for k,d in zip(ordered,dirs,strict=True):
        a,m,t = k
        old = reuse(k,stage,a6)
        if old:
            receipt = a6path/"choices.json" if stage=="recheck" else None
            arrays,meta = fr.parse(d,stage,*rg.old_key(a,t),locks,receipt)
        else:
            arrays,meta = rg.new_run(d,stage,a,m,t,locks,choice)
        if stage=="select":
            train.append(rg.anchor(arrays,a,m,t))
        data[k] = arrays[fp.HOLD[stage]]
        sources.append(dict(meta,mode=m,reused=int(old)))
        print(name(k), d.name, "verified",flush=True)
    check(len(data)==len(keys), "duplicate keys")
    return data,sources,train


def choose(data,weights):
    decisions,points = [],[]
    for a in NETS:
        for method in METHODS:
            options = [(m,t) for t in STEPS for m in SCHEDULES if m==method or method=="winner"]
            losses = np.stack([data[resolve(a,m,t)]["ce"] for m,t in options])
            best,_,freq,_,gap = fc.select(losses,weights)
            for i,(m,t) in enumerate(options):
                lo,hi = fc.ci(gap[:,i])
                row = dict(arch=a,method=method,schedule=m,step=t,owner=resolve(a,m,t)[1],
                           selected=int(i==best),ce=float(losses[i].mean()),frequency=float(freq[i]),
                           gap=float((losses[i]-losses[best]).mean()),lo=lo,hi=hi)
                points.append(row)
                if i==best:
                    decisions.append(row)
    return points,decisions


def endpoints(decisions):
    cells = {(a,m,"end"):resolve(a,m,384) for a in NETS for m in SCHEDULES}
    for item in decisions:
        a,m = item["arch"],item["method"]
        check(item["step"] in STEPS and item["schedule"] in SCHEDULES and
              m in (item["schedule"],"winner") and item["selected"]==1,"out of policy")
        cells[a,m,"chosen"] = resolve(a,item["schedule"],item["step"])
    check(len(decisions)==10 and set(cells)==
          {(a,m,z) for a in NETS for m in METHODS for z in ("end","chosen") if (m,z)!=("winner","end")},
          "incomplete decisions")
    return cells


def contrasts(v):
    """Subtract before from after, using exactly the same product draws for both architectures."""
    for a in NETS:
        for m,n in PAIRS:
            for z in ("end","chosen"):
                yield a,m+"_minus_"+n,z,v[a,n,z],v[a,m,z],True
        for m in SCHEDULES:
            yield a,m+"_chosen_minus_end","within",v[a,m,"end"],v[a,m,"chosen"],True
        yield a,"winner_minus_constant","chosen",v[a,"constant","chosen"],v[a,"winner","chosen"],True
    for z in ("end","chosen"):
        allowed = SCHEDULES if z=="end" else METHODS
        gap = {}
        for m in allowed:
            left,right = (v[a,m,z] for a in NETS)
            yield "t320-m512",m,z,left,right,True
            gap[m] = right-left
        for m,n in PAIRS + ((("winner","constant"),) if z=="chosen" else ()):
            yield "interaction",m+"_minus_"+n,z,gap[n],gap[m],False


def paired(data,rows,decisions,weights):
    cells = endpoints(decisions)
    state = np.asarray([r["visibility"] for r in rows])
    out = []
    for field,subset in (("ce","all"),("vis_ce","all"),("type_ce","all"),("loc_ce","all"),
                         ("hit","all"),("brier","all"),("singles","visible"),("joint_strict","visible"),
                         ("type_hit","visible"),("loc_hit","visible"),("vis_alarm","normal"),
                         ("vis_alarm","invisible"),("vis_alarm","visible")):
        keep = state==subset if subset!="all" else np.ones(len(rows),bool)
        w = weights[:,keep]
        w = w[w.sum(axis=1)>0]
        w = w/w.sum(axis=1,keepdims=True)
        values = {k:data[physical][field][keep] for k,physical in cells.items()}
        for a,contrast,z,l,r,pair in contrasts(values):
            diff = r-l
            lo,hi = fc.ci(w@diff)
            binary = pair and subset!="all"
            out.append(dict(arch=a,contrast=contrast,policy=z,metric=field,subset=subset,n=len(diff),
                       before=float(l.mean()),after=float(r.mean()),delta=float(diff.mean()),lo=lo,hi=hi,
                       draws=len(w),up=int((diff>0).sum()) if binary else None,
                       down=int((diff<0).sum()) if binary else None))
    return out


def audit_receipt(path,a6path):
    c = read(path)
    report = read(path.parent/"summary.json")
    check(path.name=="schedule_choices.json" and report["version"]==c["version"]==rp.VERSION and
          report["stage"]=="select" and c["preregistration"]==rp.SCHEDULE_SHA and
          c["a6_choices"]==digest(a6path/"choices.json") and c["panels"]==fp.LOCK and
          all(digest(path.parent/f)==h for f,h in report["outputs"].items()),"invalid choice receipt")
    check(sorted(set(endpoints(c["decisions"]).values()))==[tuple(k) for k in c["required"]],
          "incomplete recheck")
    return c


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--a6",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--recheck",type=Path)
    args=p.parse_args()
    d = args.out
    check(d.parent==ROOT/"scores" and not d.exists(),"output")
    a6 = rg.load_a6(args.a6)
    stage = "recheck" if args.recheck else "select"
    if args.recheck:
        choice = audit_receipt(args.recheck,args.a6)
        keys = [tuple(k) for k in choice["required"]]
    else:
        keys = candidates()
    data,sources,train = collect(args.a6,keys,stage,args.recheck)
    refs = {(s["arch"],s["mode"],s["step"]):s["checkpoint_sha256"] for s in sources}
    tag = fp.HOLD[stage]
    rows,h = fr.manifest(tag)
    check(h==fp.LOCK[tag],"holdout hash")
    w = fc.product_matrix([r["category"] for r in rows])
    metrics = [dict(arch=a,mode=m,step=t,**fc.line(rows,arr,tag,"all"))
               for (a,m,t),arr in data.items()]
    d.mkdir()
    if args.recheck:
        check({(a,m,t):h for a,m,t,h in choice["selected_weights"]}==refs, "weights changed")
        fc.save(d,"comparisons",paired(data,rows,choice["decisions"],w))
    else:
        grid,decisions = choose(data,w)
        required = sorted(set(endpoints(decisions).values()))
        todo = {rp.plan("recheck",*k)["label"]:refs[k] for k in required if not reuse(k,"recheck",a6)}
        new(d/"schedule_choices.json",dict(version=rp.VERSION,panels=fp.LOCK,decisions=decisions,
             a6_choices=digest(args.a6/"choices.json"),required=required,evaluations=todo,
             selected_weights=[[a,m,t,refs[a,m,t]] for a,m,t in required],
             preregistration=rp.SCHEDULE_SHA,provenance=fr.sha(sources)))
        fc.save(d,"decisions",decisions)
        fc.save(d,"grid",grid)
        fc.save(d,"training",train)
    fc.save(d,"metrics",metrics)
    fc.save(d,"sources",sources)
    new(d/"summary.json",dict(outputs={f.name:digest(f) for f in d.iterdir()},stage=stage,
         version=rp.VERSION,command=sys.argv,a6=digest(args.a6/"choices.json"),seed=fc.SEED,draws=fc.DRAWS,
         choice=digest(args.recheck) if args.recheck else None,numpy=np.__version__,python=sys.version,
         modules={m:digest(Path(__file__).with_name(m+".py"))
                 for m in ("fit_probe","fit_read","fit_choice","rate_probe","rate_grid","schedule_choice")}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
