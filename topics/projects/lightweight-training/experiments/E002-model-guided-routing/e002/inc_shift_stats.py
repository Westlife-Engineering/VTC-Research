"""N9. Does pairwise integer alignment help the same original 28-row policy?"""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_binary_contrasts as binary
from .config import EXP, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import cohort, read, require
from .inc_fuse_stats import METRICS, SUPPORTS
from .runlog import write_json

ROUTES={"all28":"core12.pool","full":"full.full"}
CELLS=("00","10","01","11","rev","grid14")
METHODS=("m","m+g16","g16")
DIRECT=[(c,"00") for c in CELLS[1:]]+[("10","rev"),("10","grid14"),("10","01")]
ROLES=binary.ROLES


def load(root):
    proof={}
    pairs,_,signature=cohort(root/"dataset/data",proof)
    require(signature==X_MANIFEST,"X cohort")
    trial_path=root/"summary/shift-input/audit.json"
    trials=json.loads(read(trial_path,proof))
    require(trials["gate"] and trials["manifest"]==signature and trials["n"]==1440,"N9 preflight")
    raw,info=binary.source(root,"shift",proof)
    require(info["n"]==360 and info["source"]==str(root/"dataset"),"cohort link")
    recs,shifts,coords={}, {}, {}
    for z in raw:
        key=s,a,c,i,t=tuple(z[k] for k in ("support","route","cell","pair_id","role"))
        pair=pairs[i]
        require(key not in recs and z["view_id"]==pair[t]["view_id"] and
                all(pair[k]==z[k] for k in ("product","camera","batch","bin","code")) and
                z["support_view_id"]==pair["support"][s],"registration identity")
        active=int(z["accepted"])
        require(active in (0,1) and active==int(int(z["dx"])!=0 or int(z["dy"])!=0),"acceptance flag")
        state=active,z["offgrid"],z["dx"],z["dy"]
        require(shifts.setdefault((s,i,t),state)==state,"displacement mismatch")
        fields=[z[k] for k in ("g16","query_pixels","ref_pixels","retained_mask","changed")]
        require(coords.setdefault((s,c,i,t),fields)==fields,"different physical pair")
        if t=="visible":
            area,total=map(float,(z["coverage"],z["retained_mask"]))
            require(0<=area<=total+1e-10 and total<=1+1e-10,"mask fraction")
            require(a!="full" or abs(total-area)<1e-10,"full coverage")
            require(c in ("01","11") or abs(total-1)<1e-10,"unchanged query")
        else:
            require(z["coverage"]==z["retained_mask"]=="","normal mask")
        recs[key]=z
    require(recs.keys()==set(product(SUPPORTS,ROUTES,CELLS,pairs,ROLES)),"shift coverage")
    old={}
    rows,_=binary.source(root,"geom-fuse",proof)
    for row in rows:
        if row["policy"]!="batch":
            continue
        name,method=row["arm"],row["method"]
        if (name=="geometry" and method=="g16") or (name in ROUTES.values() and method in ("m","m+g16")):
            loc=row["support"],name,method,row["pair_id"]
            require(loc not in old,"reference coverage")
            old[loc]=row
    require(len(old)==2*5*360,"baseline keys")
    return pairs,recs,old,proof


def ring(root,proof):
    """Intersect defined blocks before comparing positive and negative displacements."""
    path=root/"summary/shift-input"
    meta=json.loads(read(path/"audit.json",proof))
    raw=read(path/"views.jsonl",proof)
    require(meta["sha"]["views.jsonl"]==binary.sha(raw),"block source")
    data={}
    for z in map(json.loads,raw.splitlines()):
        key=z["support"],z["side"],z["pair_id"]
        require(key not in data,"block duplicate")
        data[key]=z
    require(len(data)==1440,"block count")
    for support,side in product(SUPPORTS,("N","V")):
        ids=[i for s,t,i in data if (s,t)==(support,side)]
        active=[data[support,side,i] for i in ids if data[support,side,i]["accepted"]]
        paired=sum(all(data[s,side,i]["accepted"] for s in SUPPORTS) for i in ids)
        moved=sum(z["arms"]["grid14"]["R"]["sha"]!=z["arms"]["00"]["R"]["sha"] for z in active)
        for outside in (True,False):
            rows=[]
            blocks=0
            for z in active:
                b=z["blocks"]
                use=[]
                for j,ok in enumerate(b["clear"]):
                    y,x=divmod(j,11)
                    if ok and (not outside or max(abs(y-5),abs(x-5))==5):
                        triple=[b[k][j] for k in ("00","10","rev")]
                        if None not in triple:
                            use.append(triple)
                if use:
                    blocks+=len(use)
                    rows.append(np.mean(use,axis=0))
            a,b,c=np.array(rows).T
            yield dict(support=support,side=side,region="ring" if outside else "center",
                       effective=len(active),both=paired,grid14=moved,returned_zero=len(active)-moved,
                       views=len(rows),blocks=blocks,diff=(b-a).mean(),reverse=(c-a).mean(),
                       advantage=(b-c).mean(),moved_up=int((b>a).sum()),reverse_up=int((c>a).sum()))


def zero_dose(data,s,route,tables):
    r={(t["cell"],t["pair_id"]):t for t in tables["cases"] if t["support"]==s and t["route"]==route}
    for c,(role,event) in product(CELLS[1:],zip(ROLES,("hit","fp"))):
        for active in (0,1):
            ids=[i for k,i in r if k==c and int(data[s,route,c,i,role]["changed"])==active]
            for model,policy in product(METHODS,("batch","fixed")):
                name=policy+"_"+model+"_"+event+"10"
                x,y=[np.array([int(r[k,i][name]) for i in ids]) for k in ("00",c)]
                if not active and policy=="fixed":
                    require(np.array_equal(x,y),"identical images changed the frozen gate")
                tables["dose"].append(dict(support=s,route=route,cell=c,side=role,changed=active,
                    method=model,policy=policy,event=event,n=len(ids),before=int(x.sum()),after=int(y.sum()),
                    added=int((y>x).sum()),lost=int((y<x).sum())))


def scores(design,data,base,s,route,tables):
    estimates={}
    original=None
    for c in CELLS:
        raw=[[data[s,route,c,i,t] for t in ROLES] for i in design.ids]
        def check(method,rows):
            if c!="00":
                return
            for z in rows:
                name="geometry" if method=="g16" else ROUTES[route]
                before=base[s,name,method,z["pair_id"]]
                require(all(float(before[k])==z[k] for k in ("v","n","t10","t5",*METRICS)), "old scores")
        active=binary.observed(raw,"accepted",int).astype(bool)
        offgrid=binary.observed(raw,"offgrid",int).astype(bool)
        masks=dict(V_moved=active[:,0],N_moved=active[:,1],both_moved=active.all(1),
                   V_offgrid=offgrid[:,0],N_offgrid=offgrid[:,1])
        other=dict(coverage=np.array([float(t[0]["coverage"]) for t in raw]),
                   retained_mask=np.array([float(t[0]["retained_mask"]) for t in raw]))
        for j,t in enumerate(("V_","N_")):
            for key in ("g16","overlap","changed"):
                other[t+key]=binary.observed(raw,key)[:,j]
        ctx=dict(support=s,route=route,cell=c)
        estimates[c]=binary.estimate(design,raw,original,METHODS,masks,other,tables,ctx,check)
        if original is None:
            original=estimates[c][0]
        for role,side in enumerate(ROLES):
            vals=[z[role] for z in raw]
            parsers={}
            for name in ("pred","strict","period","library"):
                for label in ("Yes","No",""):
                    parsers[name+"_"+(label or "invalid")]=sum(z[name]==label for z in vals)
            tables["answers"].append(dict(**ctx,role=side,n=len(vals),**parsers,
                ties=sum(int(z["tie"]) for z in vals),changed_tie=sum(int(z["changed_tie"]) for z in vals)))
    for a,b in DIRECT:
        binary.contrast(tables,dict(support=s,route=route,cell=a,reference=b),estimates,{a:1,b:-1})
    binary.contrast(tables,dict(support=s,route=route,cell="aligned",reference="misaligned"),
                    estimates,{"10":.5,"01":.5,"00":-.5,"11":-.5})
    for key in ("coverage","V_overlap","N_overlap","D","V_yes","N_yes","batch_m+g16_hit10","batch_m+g16_fp10"):
        for c in ("10","01","11"):
            delta=estimates[c][1][key]-estimates["00"][1][key]
            require(np.isfinite(delta[0]),"contrast")
    zero_dose(data,s,route,tables)
    return estimates


def screen(tables):
    refs={(t["support"],t["route"],t["cell"],t["reference"],t["metric"]):t
          for t in tables["paired"]}
    for s,a in product(SUPPORTS,ROUTES):
        def get(i,j="00",k="hit10"):
            return refs[s,a,i,j,"batch_m+g16_"+k]
        d=get("10")
        move=get("aligned","misaligned")
        vs_rev=get("10","rev")
        fp=get("10",k="fp10")
        ok=d["contrast"]>=.05-1e-12 and d["lo"]>1e-12 and fp["contrast"]<=1e-12 and vs_rev["contrast"]>1e-12
        tables["decision"].append(dict(support=s,route=a,n=d["n"],hit_change=d["contrast"],lo=d["lo"],
                 hi=d["hi"],fp_change=fp["contrast"],vs_rev=vs_rev["contrast"],vs_grid=get("10","grid14")["contrast"],
                 aligned=move["contrast"],aligned_lo=move["lo"],aligned_hi=move["hi"],passed=ok))
    return all(t["passed"] for t in tables["decision"] if t["route"]=="all28")


def run(root,out):
    require(__debug__ and out.parent==root/"summary" and not out.exists(),"fresh output")
    pairs,data,base,proof=load(root)
    design=binary.Design(pairs)
    tabs=defaultdict(list)
    for s in SUPPORTS:
        arms={a:scores(design,data,base,s,a,tabs) for a in ROUTES}
        for c in ("10","01","11","rev","grid14"):
            for k in ("within_auc","camera_auc","V_yes","N_yes","D","C","batch_m_hit10","batch_m_fp10",
                      "batch_m+g16_hit10","batch_m+g16_fp10","fixed_m+g16_hit10","fixed_m+g16_fp10"):
                d=[arms[a][c][1][k]-arms[a]["00"][1][k] for a in ROUTES]
                tabs["cross"].append(dict(support=s,cell=c,metric=k,core=d[0][0],full=d[1][0],**binary.ci(d[0]-d[1])))
    tabs['blocks']=list(ring(root,proof))
    promote=screen(tabs)
    out.mkdir()
    for name,rows in tabs.items():
        table(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),inputs=proof,manifest=X_MANIFEST,
        modules={k:digest(EXP/"e002"/(k+".py")) for k in ("inc_shift_stats","inc_binary_contrasts",
                 "inc_cycle_stats","inc_fuse_stats","inc_geom_fuse","inc_fuse")},
        draws=binary.DRAWS,seed=binary.SEED,n=len(pairs),promote=promote,
        sha={n+".csv":digest(out/(n+".csv")) for n in tabs},
        scope="Counts in main for events. Fractions in paired/strata. Refit per batch and bootstrap draw. "
              "Fixed retains original 00 parameters by batch. Subsets never re-fit on a subset. "
              "aligned = (10+01)/2; misaligned=(00+11)/2. Coverage divided by original mask area. "
              "QS and tiny use this pair's V. V_moved and N_moved refer to effective displacements."))
    print(out,{k:len(v) for k,v in tabs.items()},promote)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.out.resolve())
