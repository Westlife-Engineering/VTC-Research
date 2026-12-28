"""DScale3p. Relate actual held-out alarm changes to the product mix of the suffix."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import json

import numpy as np

from . import fit_choice as fc, scale_choice as sc
from .locks import ROOT, digest
from .records import EXP, new, read
from .score_io import check

PLAN = "948eb3f620b4ef79802d200df4423ed3062d1207f0678e323b90b33bde3533cf"
PANELS = ("all","visible","normal","invisible")
OUTCOMES = ("margin","probability","alarm")
STEPS = (576,672)
MODES = ("new","camera","replay")


def fitting(x,y,weights):
    """Paired product resamples. NaN denotes an undefined estimate, never a zero effect."""
    x,y = np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    w = np.asarray(weights,dtype=float)
    check(x.shape==y.shape==(w.shape[1],) and np.all(w>=0) and np.all(w.sum(1)>0)
          and all(np.isfinite(t).all() for t in (x,y,w)),"regression data")
    w=w/w.sum(1,keepdims=True)
    a,b = x-w@x[:,None],y-w@y[:,None]
    xx,yy,xy = ((w*v).sum(1) for v in (a*a,b*b,a*b))
    valid = xx>1e-18
    slope=np.divide(xy,xx,out=np.full_like(xy,np.nan),where=valid)
    corr=np.divide(xy,np.sqrt(xx*yy),out=np.full_like(xy,np.nan),where=valid & (yy>1e-18))
    return {"slope":slope,"pearson":corr}


def regression(x,y,draws=fc.DRAWS,seed=fc.SEED):
    n=len(x)
    check(n>=4 and len(y)==n,"insufficient products")
    bs=fc.product_matrix(np.arange(n),draws,seed)
    both=fitting(x,y,np.vstack((np.ones(n),1-np.eye(n),bs)))
    ans={}
    for label,values in both.items():
        loo=values[1:n+1]; boot=values[n+1:]
        actual=np.isfinite(boot); jk=np.isfinite(loo)
        ans[label]=float(values[0]) if np.isfinite(values[0]) else None
        ans[label+"_draws"]=int(actual.sum())
        ans[label+"_loo_n"]=int(jk.sum())
        ans[label+"_lo"],ans[label+"_hi"]=(np.quantile(boot[actual],[.025,.975])
                                            if actual.any() else (None,None))
        ans[label+"_loo_min"]=float(loo[jk].min()) if jk.any() else None
        ans[label+"_loo_max"]=float(loo[jk].max()) if jk.any() else None
    return ans


def composition():
    data={}
    for m in MODES:
        tag="scale_"+m+"_2304"
        rows,h=sc.fr.manifest(tag)
        check(h==sc.sf.SUFFIX[tag] and len(rows)==2304,"training suffix")
        data[m]=[(r["category"],r["visibility"]) for r in rows]
    check(data["camera"]==data["replay"] and data["camera"][:1536]==data["new"][:1536],
          "paired prefix")
    names=sorted(set(z[0] for row in data.values() for z in row))
    check(len(names)==24,"training products")
    counts={}
    for product in names:
        r=dict(product=product)
        for m in ("new","camera"):
            for period,start in (("last",1536),("full",0)):
                a=Counter(s for p,s in data[m][start:] if p==product)
                n=sum(a.values())
                key=m+"_"+period
                r[key+"_n"]=n
                r[key+"_positive"]=a["visible"]
                r[key]=a["visible"]/n if n else None
        for period in ("last","full"):
            l,h=r["camera_"+period],r["new_"+period]
            r["delta_"+period]=None if l is None or h is None else h-l
        counts[product]=r
    return counts


def outcomes(arr):
    v=np.asarray(arr["vis_score"],dtype=float)
    return dict(margin=v, probability=np.exp(-np.logaddexp(0.,-v)),
                alarm=np.asarray(arr["vis_alarm"],dtype=float))


def measures(data, rows, counts, nets=sc.NETS,draws=fc.DRAWS):
    prod=np.array([r["category"] for r in rows])
    state=np.array([r["visibility"] for r in rows])
    check(set(prod)==set(counts) and set(state)==set(PANELS[1:]),"held-out coverage")
    eligible=[p for p,x in counts.items() if x["delta_last"] is not None]
    observed=[]; effects=[]
    for a in nets:
        res={(m,t):outcomes(data[a,m,t]) for m in MODES for t in STEPS}
        for group in PANELS:
            mask=(np.ones(len(rows),dtype=bool) if group=="all" else state==group)
            good=[p for p in eligible if np.any((prod==p)&mask)]
            size={p:int(((prod==p)&mask).sum()) for p in good}
            weights=np.vstack([((prod==p)&mask)/size[p] for p in good])
            x=[counts[p]["delta_last"] for p in good]
            for outcome in OUTCOMES:
                r={key:weights@v[outcome] for key,v in res.items()}
                z={m:r[m,672]-r[m,576] for m in MODES}
                values={m+"_change":z[m] for m in MODES}
                for i,j in (("new","camera"),("new","replay"),("camera","replay")):
                    key=i+"_minus_"+j
                    values[key+"_change"]=z[i]-z[j]
                    for t in STEPS:
                        values[key+"_"+str(t)]=r[i,t]-r[j,t]
                for q,p in enumerate(good):
                    observed.append(dict(arch=a,state=group,outcome=outcome,product=p,
                                         n=size[p],delta_last=x[q],
                                         **{k:v[q] for k,v in values.items()}))
                for kind,y in values.items():
                    effects.append(dict(arch=a,state=group,outcome=outcome,contrast=kind,
                                        products=len(good),objects=sum(size.values()),
                                        mean_x=np.mean(x),mean_y=np.mean(y),
                                        **regression(x,y,draws)))
    return observed,effects


def verified(choice,check_dir,sha):
    check(check_dir.resolve()==check_dir and check_dir.parent==ROOT/"scores"
          and digest(check_dir/"summary.json")==sha,"recheck path or digest")
    report=read(check_dir/"summary.json")
    check(report["stage"]=="recheck" and report["modules"]==sc.modules()
          and all(digest(check_dir/k)==s for k,s in report["outputs"].items())
          and report["choice"]==digest(choice),"DScale3 recheck proof")
    rec=sc.audit_receipt(choice)
    a6=Path(rec["a6"])
    audits,points=sc.branches()
    check(read(check_dir/"branches.json")==json.loads(json.dumps(audits)),"training chain drift")
    data,sources,_,_=sc.collect(a6,points,{},choice)
    check(sc.weights_of(sources)=={(a,m,t):s for a,m,t,s in rec["selected_weights"]},
          "replayed weights")
    rows,_=sc.cohort("recheck")
    return data,sources,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("choice","recheck","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--sha256",required=True)
    a=p.parse_args()
    d=a.out
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and __debug__,"new output")
    check(digest(EXP/"records/SCALE-PRIOR.md")==PLAN==digest(ROOT/"scores/dscale3p-prereg/SCALE-PRIOR.md"),
          "preregistration")
    counts=composition()
    data,sources,rows=verified(a.choice,a.recheck,a.sha256)
    products,effects=measures(data,rows,counts)
    d.mkdir()
    fc.save(d,"sources",sources)
    check(digest(d/"sources.csv")==digest(a.recheck/"sources.csv"),"registered evaluations")
    fc.save(d,"mix",list(counts.values()))
    fc.save(d,"products",products)
    fc.save(d,"effects",effects)
    new(d/"summary.json",dict(command=sys.argv,plan=PLAN,code=digest(Path(__file__)),
        recheck=a.sha256,choice=digest(a.choice),suffix=sc.sf.SUFFIX,modules=sc.modules(),
        python=sys.version,numpy=np.__version__,draws=fc.DRAWS,seed=fc.SEED,
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
