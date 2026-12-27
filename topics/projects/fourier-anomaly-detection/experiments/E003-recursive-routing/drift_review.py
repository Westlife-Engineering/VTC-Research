"""D101. A direct challenge to nuisance cancellation with frozen normal supports."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

import action_matrix as am
import compact_fields as cf
import detector_score as ds
from gate_replay import old
import paired as p
import study as st
from tables import output

BASE=("d8","d16","d8d16")
OPS=("sub","add","bg","adapt","null","relative")
PAIRS=[(a+"_"+m,a) for a in BASE for m in OPS]+[
    (a+"_"+m,a+"_"+b) for a in BASE for m,b in (
        ("sub","add"),("adapt","sub"),("adapt","null"),("relative","sub"))]+[
    ("d8d16_"+m,b) for m in ("sub","adapt","relative") for b in (am.P,am.M,"PKB_p")]
OUT=("quality","pairs","ties","products","changes","omitted","stability")


def config(name="D101"):
    return dict(name=name,program="drift_review.py",samples=["support","A","calibration"],
                decision="records/R101.md",code=["compact_fields.py","test_drift_review.py",
                    "detector_score.py","test_detector_score.py","paired.py","gate_replay.py",
                    "action_matrix.py","handoff_band.py","tables.py"],
                parents=["D95","D96","D101f"],pred=[],kind="analysis",seed=p.SEED,
                resamples=p.REPS,outputs=[n+".csv" for n in OUT]+["summary.json","scores.npz"],
                reserve_bytes=200_000_000,bases=list(BASE),ops=list(OPS),pairs=list(map(list,PAIRS)))


def slope(x,y):
    assert x.shape==y.shape and x.ndim==1 and len(x)
    x=x-x.mean()
    y=y-y.mean()
    return float((x@y)/(x@x)) if x@x else 0.


def scatter(x):
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert x.ndim==2 and x.shape[1]==576
    peak=np.partition(x,-2,axis=1)[:,-2:].mean(1)
    b=np.median(x,axis=1)
    r=np.median(np.abs(x-b[:,None]),axis=1)
    local=peak-b
    assert (local>=0).all()
    return peak,b,r


def interventions(x,params):
    peak,b,r=scatter(x)
    assert np.isfinite(params).all() and len(params)==2
    sub=peak-b
    return peak,dict(sub=sub,add=peak+b,bg=b,adapt=peak-params[0]*b,null=peak-params[1]*b,
                     relative=np.divide(sub,r,where=r>0,out=sub.copy())),int((r==0).sum())


def stability(peak,ops):
    b=ops["bg"]
    assert len(b) and len(peak)==len(b)
    var=peak.var()
    base=dict(n=len(peak),w=slope(b,peak),var=var,var_b=b.var(),
              corr=float(np.corrcoef(b,peak)[0,1]) if var and b.var() else None)
    for z in ("sub","adapt","null","add"):
        base[z+"_ratio"]=ops[z].var()/var if var else None
    return base


def combine(x,params):
    x=x.astype(np.float64)
    assert x.shape[1:]==(4,576)
    f=old.standardize(x,params)
    return dict(d8=x[:,1],d16=x[:,2],d8d16=f[:,1:3].mean(1))


def fit(x,order):
    assert np.array_equal(np.sort(order),np.arange(len(x)))
    peak,b,_=scatter(x)
    return slope(b,peak),slope(b,peak[order])


def build(rows,ref,x,support):
    rng=np.random.default_rng(42)
    fields={a+"_"+m:np.full(len(rows),np.nan) for a in BASE for m in OPS}
    profile=[]
    for d,z,ai,ci in am.grouped(rows):
        s=support[d,z].astype(np.float64)
        order=rng.permutation(len(s))
        params=old.location_scale(s,(0,2))
        sup=combine(s,params)
        ij=np.r_[ai,ci]
        ff=combine(x[ij],params)
        groups={"support":None,"calibration":np.arange(len(ai),len(ij)),
                "A_normal":np.flatnonzero([not rows[i]["label"] for i in ai])}
        for a in BASE:
            w=fit(sup[a],order)
            value,ops,count=interventions(ff[a],w)
            assert np.array_equal(value,ref[a][ij])
            for k in OPS:
                fields[a+"_"+k][ij]=ops[k]
            for role,ids in groups.items():
                t,u,r=interventions(sup[a] if role=="support" else ff[a][ids],w)
                assert r==0 or role=="support" or r<=count
                profile.append(dict(dataset=d,product=z,arm=a,role=role,fit=w[0],null=w[1],
                                    order_sha=st.digest(order.tolist()),zero_mad=r,**stability(t,u)))
    assert all(np.isfinite(v).all() for v in fields.values()) and len(profile)==27*3*3
    return fields,profile


def main(path):
    state=st.get(path)
    assert state["config"]==config(state["name"])
    rows,data=am.reload()
    ref=ds.early(data)
    fields,profile=build(rows,ref,*cf.load(state,rows,data))
    fields.update(ref)
    tables,seen=ds.evaluate(rows,fields,{},PAIRS)
    tables["stability"]=profile
    assert set(tables)==set(OUT)
    matched=ds.verify_previous(tables,seen,data["ids"])
    assert matched==56
    dst=path.parent/"out"
    dst.mkdir()
    for name in OUT:
        output(dst,name,tables[name])
    np.savez(dst/"scores.npz",ids=data["ids"],methods=np.array(list(fields)),
             x=np.column_stack(list(fields.values())),alarms=np.column_stack([seen[k] for k in fields]))
    p.write(dst/"summary.json",dict(arms=list(fields),roles=state["samples"],pairs=PAIRS,
        verified_d96=matched,counts={k:len(v) for k,v in tables.items()},profiles=len(profile)))
    print(len(fields),"detectors",matched,"D96 checks",len(profile),"variance profiles")


if __name__=="__main__":
    main(Path(sys.argv[1]))
