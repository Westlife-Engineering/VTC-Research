"""Audit the complete frozen-X cascade, including calls after an alarm.

Compare saved work and conditional diagnostics against the always-28 control.
A missing semantic question does not suppress an alarm or its quadrant.
Neither its label nor the presence of an annotation is a routing signal.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import digest
from .inc_account import table
from .inc_stats import bootstrap
from .runlog import write_json


# key, actual input of the binary/type step, binary score, visual rows per call
ROUTES = (
    ("fixed28","core12.pool","m+g16",28), ("all28","core12.pool","m+g16",28),
    ("all20","late4.pool","m+g16",20), ("global","q16.pool","m+g16",88),
    ("h24","late24.avg64","m+g16",88), ("all76","core12.avg64","m+g16",76),
    ("full","full.full","m+g16",1152), ("div","div.pool","m+g16",88),
    ("m28","core12.pool","m",28), ("g16","core12.pool","g16",28))
SUPPORTS=("R1","R2")
METRICS=("hit","fp","located","type_correct","joint","n_type_wrong")
CONTROLS=("all28","all20","global","h24","all76","full","div","m28","g16")


def read_cases(root,name,hashes,keep,key):
    folder=root/"summary"/name
    audit=folder/"audit.json"
    path=folder/"cases.csv"
    data=json.loads(audit.read_text())
    for p in (audit,path):
        hashes[str(p)]=digest(p)
    assert data["sha"]["cases.csv"]==hashes[str(path)]
    out={}
    with path.open() as f:
        for z in csv.DictReader(f):
            if keep(z):
                k=key(z)
                assert k not in out
                out[k]=z
    return out,data["manifest"]


def eligible(row,metric):
    return int(row[metric]) if row.get(metric,"")!="" else None


def assess(s,pid,route,actual,grade,decision):
    name,arm,method,rows=route
    v,n=actual
    live=name=="fixed28"
    pure=name=="g16"
    available=tuple(bool(grade["V_"+k+"_truth"]) for k in ("type","location"))
    assert available==(bool(int(v["type_available"])),bool(int(v["location_available"])))
    assert int(n["type_available"])==int(n["location_available"])==1
    hit=int(decision["alarm"])
    fp=int(decision["fp"])
    bv=bn=int(not pure)
    if name in ("all28","fixed28"):
        assert (hit,fp)==(int(v["full10"]),int(n["full10"]))
        if live:
            bv,bn=int(v["binary_call"]),int(n["binary_call"])
            hit,fp=hit*bv,fp*bn
            assert (hit,fp)==(int(v["original_t10"]),int(n["original_t10"]))
    assert decision["product"]==grade["product"]==v["product"]==n["product"]
    assert decision["batch"]==v["batch"]==n["batch"] and grade["code"]==v["code"]
    position=eligible(decision,"located")
    assert available[1]==(position is not None)
    loc=hit*position if available[1] else None
    correct=hit*int(grade["V_type"]) if available[0] else None
    joint=loc*correct if all(available) else None
    if not pure and not live:
        assert correct==eligible(decision,"type_correct") and joint==eligible(decision,"located_joint")
    vt=int(available[0])*hit
    nt=fp
    nc=nt*int(grade["N_type"])
    vc=rows*(bv+vt)
    ncalls=rows*(bn+nt)
    vb=16+16*(bv if not pure else int(hit))
    nb=16+16*(bn if not pure else int(fp))
    if live:
        for z,bc,tc,b,vis in ((v,bv,vt,vb,vc),(n,bn,nt,nb,ncalls)):
            assert (bc,tc,b,vis)==tuple(int(z[x]) for x in ("binary_call","type_call","query_blocks","visual_rows"))
        assert tuple(int(x or 0) for x in (loc,correct,joint,nc))==tuple(int(v[x]) for x in (
            "located","type_correct","joint"))+(int(n["type_correct"]),)
    assert int(grade["N_type"]) in (0,1)
    return dict(support=s,pair_id=pid,arm=name,product=grade["product"],batch=v["batch"],
                camera=grade["camera"],code=grade["code"],bin=grade["bin"],
                hit=hit,fp=fp,located=loc,type_correct=correct,joint=joint,n_type_wrong=nt-nc,
                V_binary=bv,N_binary=bn,V_type=vt,N_type=nt,V_blocks=vb,N_blocks=nb,
                V_visual=vc,N_visual=ncalls,V_no_type=hit-vt)


def load(root,hashes):
    obs,m=read_cases(root,"cascade",hashes,lambda z:True,lambda z:(z["support"],z["pair_id"],z["role"]))
    raw,m2=read_cases(root,"short",hashes,lambda z:z["arm"].removesuffix(".r2") in {a[1] for a in ROUTES},
                      lambda z:("R2" if z["arm"].endswith(".r2") else "R1",z["pair_id"],z["arm"].removesuffix(".r2")))
    diag,m3=read_cases(root,"diagnosis",hashes,lambda z:z["policy"]=="frozen" and z["target"]=="10"
                       and z["method"] in ("m","m+g16","g16"),
                       lambda z:(z["support"],z["pair_id"],z["arm"],z["method"]))
    assert m==m2==m3
    ids=sorted({k[1] for k in obs})
    assert len(obs)==4*len(ids) and len(raw)==14*len(ids)
    result={}
    for s in SUPPORTS:
        for route in ROUTES:
            name,a,method,rows=route
            decision="geometry" if name=="g16" else a
            result[s,name]=[assess(s,i,route,(obs[s,i,"visible"],obs[s,i,"normal"]),raw[s,i,a],
                                   diag[s,i,decision,method]) for i in ids]
    return result,m


def array(rows,k):
    return np.asarray([z[k] if z[k] is not None else np.nan for z in rows],float)


def both(a,b,is_error):
    assert np.array_equal(np.isfinite(a),np.isfinite(b))
    return (np.maximum if is_error else np.minimum)(a,b)


def stats(a,b,g,w):
    keep=np.isfinite(a)
    assert np.array_equal(keep,np.isfinite(b)) and keep.any()
    n=np.bincount(g[keep],minlength=w.shape[1])
    diff=np.bincount(g[keep],weights=(a-b)[keep],minlength=len(n))
    den=w@n
    dist=(w@diff)[den>0]/den[den>0]
    lo,hi=np.quantile(dist[1:],[.025,.975])
    return dict(n=int(keep.sum()),value=float(a[keep].sum()),control=float(b[keep].sum()),
                gained=float(np.sum(np.maximum(0,(a-b)[keep]))),lost=float(np.sum(np.maximum(0,(b-a)[keep]))),
                contrast=float(dist[0]),lo=float(lo),hi=float(hi),draws=len(dist)-1,
                up=int((diff>0).sum()),down=int((diff<0).sum()))


def analyze(data):
    base=data["R1","all28"]
    products,g=np.unique([z["product"] for z in base],return_inverse=True)
    assert len(products)==18
    w=bootstrap(len(products),4000,42)
    out={k:[] for k in ("main","ci","cost","products","screen")}
    joint={}
    indices=np.arange(len(g))
    qs=np.asarray([z["code"]=="QS" for z in base])
    assert 0<qs.sum()<len(g)
    def restrict(x,where):
        return np.where(where,x,np.nan)
    for (s,a),rows in data.items():
        assert [(z["pair_id"],z["code"],z["product"]) for z in rows]==[
            (z["pair_id"],z["code"],z["product"]) for z in base]
        calls={k:array(rows,k) for k in ("V_binary","N_binary","V_type","N_type","V_visual",
                                         "N_visual","V_blocks","N_blocks","V_no_type")}
        total=calls["V_binary"]+calls["N_binary"]
        combined=total+calls["V_type"]+calls["N_type"]
        out["cost"].append(dict(support=s,arm=a,pairs=len(rows),
            **{k:int(v.sum()) for k,v in calls.items()},queries=2*len(rows),
            binary_calls=int(total.sum()),all_calls=int(combined.sum()),
            mean_binary_rows=(total.mean()/2)*next(t[3] for t in ROUTES if t[0]==a),
            mean_total_rows=(calls["V_visual"]+calls["N_visual"]).mean()/2,
            mean_blocks=(calls["N_blocks"]+calls["V_blocks"]).mean()/2))
        for k in METRICS:
            joint[s,a,k]=array(rows,k)
        if a=="fixed28":
            b=data[s,"all28"]
            zero=np.zeros(len(rows))
            checks=(("saved_N_binary",1-calls["N_binary"],zero,.30),
                    ("saved_binary",1-total/2,zero,.20),
                    ("hit",array(rows,"hit"),array(b,"hit"),-.02),
                    ("hit_QS",restrict(array(rows,"hit"),qs),restrict(array(b,"hit"),qs),-.05))
            for k,x,y,limit in checks:
                report=stats(x,y,g,w)
                out["screen"].append(dict(support=s,metric=k,**report,min_delta=limit,
                    point_meets=int(report["contrast"]>=limit),interval_reaches_below=int(report["lo"]<limit)))
    for s in (*SUPPORTS,"both"):
        for a in ("fixed28",*CONTROLS):
            record=dict(support=s,arm=a)
            for k in METRICS:
                if s=="both":
                    joint[s,a,k]=both(joint["R1",a,k],joint["R2",a,k],k in ("fp","n_type_wrong"))
                x=joint[s,a,k]
                record[k]=int(np.nansum(x))
                record[k+"_n"]=int(np.isfinite(x).sum())
            out["main"].append(record)
        for k in METRICS:
            x=joint[s,"fixed28",k]
            for a in CONTROLS:
                y=joint[s,a,k]
                out["ci"].append(dict(support=s,arm="fixed28",reference=a,metric=k,**stats(x,y,g,w)))
                if a=="all28":
                    assert np.nanmax(x-y)<=0
                    for j,p in enumerate(products):
                        ii=indices[g==j]
                        out["products"].append(dict(support=s,metric=k,product=p,
                            n=int(np.isfinite(x[ii]).sum()),fixed28=int(np.nansum(x[ii])),
                            all28=int(np.nansum(y[ii])),lost=int(np.nansum(y[ii]-x[ii]))))
    return out


def run(root,out):
    hashes={}
    data,manifest=load(root,hashes)
    tables=analyze(data)
    tables["cases"]=[z for records in data.values() for z in records]
    out.mkdir(exist_ok=False,parents=True)
    sha={}
    for name,rows in tables.items():
        p=out/(name+".csv")
        table(p,rows)
        sha[p.name]=digest(p)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),module=digest(Path(__file__)),
        helpers={n:digest(Path(__file__).with_name(n+".py")) for n in ("inc_stats","inc_account")},
        inputs=hashes,sha=sha,manifest=manifest,arms=ROUTES,draws=4000,seed=42,
        scope="Frozen X cut 10%. fixed28 ran from pixels. Other rows compose verified predictions. "
              "g16 requires H16 for all, then H24 for alarm quadrants and 28 rows for type if eligible. "
              "No location LLM. No runtime inference from row counts. Normal wrong type includes invalid. "
              "A false alarm always carries a position. Both means intersection on V, union on N. "
              "Each cost counts only a single support, excludes building it. "
              "The saved_binary criterion measures skipped binary calls across V and N. "
              "All_calls includes follow-ups, independent of annotation availability at alarm time. "
              "Intervals use paired clusters, fixed external calibration, no multiplicity control."))
    print(out,{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    run(args.root.resolve(),args.out.resolve())
