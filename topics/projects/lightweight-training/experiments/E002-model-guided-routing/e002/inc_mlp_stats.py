"""M7. Paired product uncertainty for the gate, value and matched-dose interventions."""
import argparse
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import digest
from .inc_account import table
from .inc_camera_stats import thresholds, gates
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_parent import auc
from .inc_stats import bootstrap, weighted
from .runlog import write_json

DRAWS,SEED=4000,42
MODES=("a","g","u","b","p","e","f")
MODELS=("ad","qwen")
ROLES=("visible","normal")
SUPPORTS=("R1","R2")
SPECIAL=(("u","g"),("u","p"),("f","e"))
RANK=("h31","h32","selected31","selected32")


def events(rows):
    result={}
    for k in ("yes","tie","changed_tie","invalid"):
        result[k]=np.array([int(z[k]) for z in rows])
    for k in ("strict","period","library"):
        result[k+"_yes"]=np.array([z[k]=="Yes" for z in rows],int)
        result[k+"_invalid"]=np.array([not z[k] for z in rows],int)
    require(all(np.isin(x,(0,1)).all() for x in result.values()),"event")
    return result


def load(root):
    folder=root/"summary/mlp"
    proof={str(folder/"audit.json"):digest(folder/"audit.json")}
    meta=json.loads((folder/"audit.json").read_bytes())
    require(meta["manifest"]==X_MANIFEST,"wrong study")
    def rows(k):
        file=folder/(k+".csv")
        proof[str(file)]=digest(file)
        require(proof[str(file)]==meta["sha"][file.name],"source")
        with file.open() as f:
            return list(csv.DictReader(f))
    data,index={},{}
    for z in rows("cases"):
        m,s,a,r,i=(z[x] for x in ("model","support","mode","role","pair_id"))
        key=m,s,a,r,i
        require(key not in data and m in MODELS and s in SUPPORTS and a in MODES and r in ROLES,"case key")
        p={k:z[k] for k in ("product","camera","batch","code","bin","n_mixed")}
        require(index.setdefault(i,p)==p,"item drift")
        data[key]=z
    for (m,s,a,r,i),z in data.items():
        count=int(z["n_selected"])
        require(count==int(data[m,s,"a","visible",i]["n_selected"]) and 0<=count<=12 and
                all((z[k]!="")==bool(count) for k in RANK[2:]),"selected V footprint")
    blocks=Counter((v["product"],v["batch"],v["camera"]) for v in index.values())
    require(len(data)==len(index)*len(MODELS)*2*len(MODES)*2 and len(blocks)==180 and
            set(blocks.values())=={2} and len(index)==360,"incomplete")
    return data,index,rows("doses"),proof


def measure(v,n,g,batch,cameras,w,keep):
    v_scores,n_scores=[np.array([float(z["m"]) for z in r]) for r in (v,n)]
    require(np.isfinite(v_scores).all() and np.isfinite(n_scores).all(),"margin")
    outcomes={"D":v_scores-n_scores,"C":(v_scores+n_scores)/2,"rank":(v_scores>n_scores).astype(float),
              "V_yes":np.array([int(z["yes"]) for z in v]),"N_yes":np.array([int(z["yes"]) for z in n])}
    for k in RANK:
        x,y=[np.array([float(z[k]) if z[k]!="" else np.nan for z in rows]) for rows in (v,n)]
        require(np.array_equal(np.isfinite(x),np.isfinite(y)),"rank missingness")
        outcomes[k]=x-y
        outcomes["V_"+k]=x
        outcomes["N_"+k]=y
    est={k:(weighted(t,g,w),int(np.isfinite(t).sum())) for k,t in outcomes.items()}
    for tag in ("h31","h32"):
        est[tag+"_exclude_phone"]=(weighted(outcomes[tag][keep],g[keep],w),int(np.isfinite(outcomes[tag][keep]).sum()))
    cut=thresholds(n_scores,g,batch,w)
    rates,flags=gates(n_scores,v_scores,g,batch,w,cut)
    for k in ("hit10","fp10","hit5","fp5"):
        est[k]=rates[k],len(v)
        outcomes[k]=flags[k]
    for tag in ("within_auc","camera_auc"):
        prods=[]
        for j in range(w.shape[1]):
            cond=g==j
            masks=[cond] if tag=="within_auc" else [cond&(cameras==c) for c in sorted(set(cameras[cond]))]
            prods.append(np.mean([auc(v_scores[t],n_scores[t]) for t in masks]))
        est[tag]=(w@prods/w.shape[1],len(v))
    return est,outcomes


def record(est,baseline):
    require(est.keys()==baseline.keys() or not baseline,"same metrics")
    for k,(x,n) in est.items():
        if baseline:
            require(n==baseline[k][1],"same denominator")
            d=x-baseline[k][0]
        else:
            d=x
        lo,hi=np.nanquantile(d[1:],(.025,.975))
        yield dict(metric=k,n=n,value=x[0],contrast=d[0],lo=lo,hi=hi,draws=int(np.isfinite(d[1:]).sum()))


def transitions(active,base):
    return {k:dict(n=len(v),before=int(base[k].sum()),after=int(v.sum()),
                   added=int((v>base[k]).sum()),lost=int((v<base[k]).sum()))
            for k,v in active.items() if k in ("V_yes","N_yes","hit10","fp10","hit5","fp5")}


def decision(records):
    rows={(z["model"],z["support"],z["mode"],z["reference"],z["metric"]):z for z in records}
    for model in MODELS:
        for s in SUPPORTS:
            main=rows[model,s,"u","g","within_auc"]
            sign=np.sign(main["contrast"])
            def matches(a,b,k,ci=False):
                x=rows[model,s,a,b,k]
                return sign*x["contrast"]>0 and (not ci or min(sign*x["lo"],sign*x["hi"])>0)
            rule=dict(auc_size=abs(main["contrast"])>=.02-1.e-12,
                      auc_ci=matches("u","g","within_auc",True),hit=matches("u","g","hit10"),
                      ranking=all(matches("u","g",k) for k in ("h31","h32")),
                      post=matches("u","p","within_auc",True),equal=matches("f","e","within_auc",True))
            yield dict(model=model,support=s,test="selectivity",sign=sign,passed=int(all(rule.values())),
                       **{k:int(v) for k,v in rule.items()})
            if model=="qwen":
                for a in ("b","g","u"):
                    quality=dict(auc_size=rows[model,s,a,"a","within_auc"]["contrast"]>-.01+1.e-12,
                                 hit=rows[model,s,a,"a","hit10"]["contrast"]>-.02+1.e-12)
                    yield dict(model=model,support=s,test=a,passed=int(all(quality.values())),
                               **{k:int(v) for k,v in quality.items()})

def summarize(data,index,doses,draws=DRAWS):
    ids=sorted(index)
    def column(k):
        return np.array([index[i][k] for i in ids])
    products,g=np.unique(column("product"),return_inverse=True)
    keep=column("product")!="phone_battery"
    batch,cameras=column("batch"),column("camera")
    require(len(products)==18,"products")
    w=bootstrap(len(products),draws,SEED)
    out=defaultdict(list)
    estimates={}
    for s in SUPPORTS:
        for model in MODELS:
            endpoints={}
            for a in MODES:
                group=[[data[model,s,a,r,i] for i in ids] for r in ROLES]
                head=dict(model=model,support=s,mode=a)
                for r,rows in zip(ROLES,group,strict=True):
                    out["answers"].append(dict(head,role=r,n=len(ids),
                             **{k:int(x.sum()) for k,x in events(rows).items()}))
                row,endpoints[a]=measure(*group,g,batch,cameras,w,keep)
                estimates[model,s,a]=row
                out["main"].extend(dict(head,reference="",**t) for t in record(row,{}))
                for j,label in enumerate(products):
                    mask=g==j
                    out["products"].append(dict(head,product=label,
                        **{k:np.nanmean(v[mask]) if np.isfinite(v[mask]).any() else None
                           for k,v in endpoints[a].items()}))
            for a,b in [*((m,"a") for m in MODES if m!="a"),*SPECIAL]:
                head=dict(model=model,support=s,mode=a,reference=b)
                out["main"].extend(dict(head,**t) for t in record(estimates[model,s,a],estimates[model,s,b]))
                out["flips"].extend(dict(head,metric=k,**z)
                                    for k,z in transitions(endpoints[a],endpoints[b]).items())
                for i,pid in enumerate(ids):
                    flips={key:int(endpoints[a][key][i])-int(endpoints[b][key][i])
                           for key in ("V_yes","N_yes","hit10","fp10")}
                    if any(flips.values()):
                        out["changed"].append(dict(head,pair_id=pid,**index[pid],**flips))
        for a,b in SPECIAL:
            def change(model):
                left,right=estimates[model,s,a],estimates[model,s,b]
                return {k:(x-right[k][0],n) for k,(x,n) in left.items()
                        if k not in ("D","C") and not k.startswith("selected") and "_selected" not in k}
            out["cross"].extend(dict(support=s,mode=a,reference=b,**t)
                                for t in record(change("ad"),change("qwen")))
    for z in doses:
        if z["mode"] not in ("e","f"):
            continue
        out["matched"].append(dict(model=z["model"],support=z["support"],mode=z["mode"],layer=z["layer"],
            role=z["role"],n=int(z["n"]),before=float(z["before_ratio_mean"]),after=float(z["after_ratio_mean"]),
            n_before=float(z["before_n"]),n_after=float(z["after_n"]),
            fraction_1pct=float(z["after_within_1pct"])/576))
    out["decision"]=list(decision(out["main"]))
    for model in MODELS:
        criteria=[x for x in out["decision"] if x["model"]==model and x["test"]=="selectivity"]
        require(len(criteria)==2,"missing support")
        passed=all(x["passed"] for x in criteria) and criteria[0]["sign"]==criteria[1]["sign"]
        out["joint"].append(dict(test="selectivity",model=model,passed=int(passed),
                                     sign=criteria[0]["sign"] if passed else 0))
    for a,b in SPECIAL:
        ci=[x for x in out["cross"] if x["mode"]==a and x["reference"]==b and x["metric"]=="within_auc"]
        require(len(ci)==2,"missing difference")
        sign=int(all(x["lo"]>0 for x in ci))-int(all(x["hi"]<0 for x in ci))
        out["joint"].append(dict(test=a+"-"+b,model="ad-qwen",passed=int(sign!=0),sign=sign))
    return out


def run(root,out):
    require(not out.exists() and out.parent==root/"summary","new private output")
    data,index,doses,proof=load(root)
    result=summarize(data,index,doses)
    out.mkdir()
    for k,rows in result.items():
        if rows:
            table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,inputs=proof,
      module=digest(__file__),sha={p.name:digest(p) for p in sorted(out.glob("*.csv"))},draws=DRAWS,seed=SEED,
      scope="main contrast = mode minus reference, value = mode. cross compares AD minus Qwen in mode effects. "
            "No cross-model margin comparison. h31/h32 are differences of within-cell win rates V minus N, "
            "equal mixed-cell weight in an image then one vote per image. N uses V positions. "
            "Matched dose is local to the live input of each layer, not across whole trajectories."))
    print(out,{k:len(v) for k,v in result.items()},result["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.out.resolve())
