"""D129. Test coverage, sensitivity and actual utility under an explicit row budget."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

import paired as p
from paired import check
import prefix_bound as bound
from prefix_features import DOC, FEATURES
import prefix_predict as predict

MAIN="radius"
MATCHED=(MAIN,"reverse","mean","shift","risk")
ARMS=(*MATCHED,"online","short","long")
METRICS=tuple(p.LIMIT)
SITES=("A","calibration","both")
DRAWS=99
BASE={"short":"b109_short","long":"r69_mad"}
TABLES=("quality","pairs","products","leave_product","oracle","allocation","swap","draws",*predict.TABLES)


def config(name="D129",signals="D129i"):
    from budget_rank import config as rank
    parent=rank()
    return dict(parent,name=name,program="prefix_difficulty.py",decision=DOC,draws=DRAWS,
                signals=signals,parents=parent["parents"]+[signals,"D109i"],code=parent["code"]+
                ["prefix_features.py","prefix_bound.py","test_prefix_bound.py","PREFIX_BOUND.md",
                 "prefix_predict.py","test_prefix_predict.py","PREFIX_PREDICT.md","test_prefix_difficulty.py",
                 "oracle_core.py","budget_rank.py","records/D118.md"],
                outputs=["summary.json","witnesses.jsonl",*(name+".csv" for name in TABLES)])


def column(items,key,dtype=float):
    return np.array([r[key] for r in items],dtype=dtype)


def short_slots(items,arm):
    """Label-blind, but conditions on the other observations in the same split."""
    masks=np.zeros(len(items),dtype=bool)
    signal="radius" if arm=="reverse" else arm
    for b in ("H","L"):
        idx=[i for i,r in enumerate(items) if r["branch"]==b]
        direction=-1 if arm=="reverse" else 1
        idx.sort(key=lambda i:(items[i][signal]*direction,items[i]["id"]))
        masks[idx[:len(idx)//2]]=True
    return masks


def median_policy(cal,queries,w):
    """One normal threshold per branch per resample. Never observe other queries."""
    v,u=column(cal,"radius"),column(queries,"radius")
    a,b=column(cal,"branch",str),column(queries,"branch",str)
    gates=np.zeros(w.shape,bool)
    active=np.zeros((len(w),len(queries)),bool)
    cuts={}
    for branch in ("H","L"):
        idx=np.flatnonzero(a==branch)
        if not idx.size:
            cuts[branch]=None
            continue
        ids=idx[v[idx].argsort(kind="stable")]
        cw=w[:,ids].cumsum(axis=1)
        total=cw[:,-1]
        pos=(cw>=(total[:,None]+1)//2).argmax(axis=1)
        boundary=np.where(total>0,v[ids[pos]],-np.inf)
        cuts[branch]=float(boundary[0]) if total[0] else None
        gates[:,idx]=v[idx]<=boundary[:,None]
        active[:,b==branch]=u[b==branch]<=boundary[:,None]
    return gates,active,cuts


def shuffle(items,original,rng,draws):
    """Exchange whole group budget vectors preserving both gate counts exactly."""
    groups=p.bucket(range(len(items)),lambda i:items[i]["group_id"])
    layout={}
    for gid,idx in sorted(groups.items()):
        idx.sort(key=lambda i:(items[i]["branch"],items[i]["id"]))
        key=tuple(items[i]["branch"] for i in idx)
        layout.setdefault(key,[]).append(idx)
    result=np.broadcast_to(original,(draws,len(items))).copy()
    for key,entries in sorted(layout.items()):
        if len(entries)<2:
            continue
        loc=np.array(entries)
        for j in range(draws):
            result[j,loc]=original[loc[rng.permutation(len(entries))]]
    for side in ("H","L"):
        subset=column(items,"branch",str)==side
        check((result[:,subset].sum(1)==original[subset].sum()).all(),"changed branch quota")
    return result


def counts(hits,y,tiny):
    return tuple(int(np.sum(hits&mask)) for mask in (~y,y,tiny))


def quota_oracle(ds,parts,out):
    """One certificate per fixed stratum and one exact-budget result per dataset."""
    front=bound.join([z["front"] for z in parts])
    controls=[z for z in out["anchors"] if z["dataset"]==ds]
    check(len(controls)==2 and {z["arm"] for z in controls}=={"P61-160510",BASE["long"]},"anchors")
    def limit(m,sign=1):
        baseline=[z["numerator"][m] for z in controls]
        n,={z["denominator"][m] for z in controls}
        return int((max(baseline) if sign>0 else min(baseline))-sign*(abs(p.LIMIT[m])*n//100))
    cap,floor,minimum=limit("fpr",-1),limit("recall"),limit("tiny_recall")
    goal=bound.target(front,max_fp=cap,min_tp=floor)
    fp,tp,small=goal
    violation=max(fp-cap,0)+max(0,floor-tp)
    total=np.zeros(3,dtype=np.int64)
    for chosen,part in zip(front[goal],parts,strict=True):
        ids=part["front"][chosen]
        gate=np.zeros(len(part["rows"]),dtype=bool)
        gate[list(ids)]=True
        long,short,y,tiny=[part[k] for k in ("long","short","y","tiny")]
        check(gate.sum()==len(ids)==part["q"],"wrong number of short slots")
        calls=np.where(gate,short,long)
        check(counts(calls,y,tiny)==chosen,"not a feasible bound")
        total+=chosen
        head=dict(dataset=ds,product=part["name"],branch=part["b"])
        opt=np.where(short==y,short,long)
        r=part["real"]
        old=np.where(r,short,long)
        helpful=(long!=short)&(long==y)
        costly=(long!=short)&(short==y)
        out["allocation"].append(dict(**head,n=len(y),q=len(ids),only_long=int(helpful.sum()),
            only_short=int(costly.sum()),neither=int(((long!=y)&(short!=y)).sum()),
            both=int(((long==y)&(short==y)).sum()),used_long_win=int((helpful&~r).sum()),
            used_short_win=int((costly&r).sum()),real_errors=int((old!=y).sum()),
            unconstrained_errors=int((opt!=y).sum()),oracle_errors=int((calls!=y).sum()),
            oracle_fp=chosen[0],oracle_tp=chosen[1],oracle_tiny=chosen[2],front=len(part["front"])))
        out["witnesses"].append(dict(**head,cut=part["cut"].hex(),
            assigned_short=[part["rows"][i]["id"] for i in ids],point=chosen))
    check(tuple(total)==goal,"oracle sums")
    strata=[r for r in out["allocation"] if r["dataset"]==ds]
    rec=dict(dataset=ds,max_fp=cap,min_tp=floor,min_tiny=minimum,front=len(front),cost=violation,
             fp=fp,tp=tp,tiny_tp=small,meets=violation==0 and small>=minimum)
    for k in ("n","q","only_long","only_short","neither","both","used_long_win","used_short_win",
              "real_errors","unconstrained_errors","oracle_errors"):
        rec[k]=sum(r[k] for r in strata)
    check(rec["unconstrained_errors"]<=rec["oracle_errors"]<=rec["real_errors"],"impossible error count")
    out["oracle"].append(rec)


def masks(rows):
    y,tiny=column(rows,"label",bool),column(rows,"tiny",bool)
    return np.column_stack([tiny,y,~y])


def randomization(a,c,qa,qc,rng):
    """Each row of the output is one null assignment, including identity at position zero."""
    def perm(part,selected):
        x=np.vstack([selected,shuffle(part,selected,rng,DRAWS)])
        move=(x!=selected).sum(1)
        scores=np.where(x,column(part,"short"),column(part,"long"))
        return move,scores
    am,query=perm(a,qa)
    cm,cal=perm(c,qc)
    k=len(c)-1-len(c)//20
    cut=np.partition(cal,k,axis=1)[:,k,None]
    out={}
    labels=masks(a).astype(np.int64)
    actual=query[0]>cut[0]
    for name,results in zip(SITES,(query>cut[0],query[0]>cut,query>cut),strict=True):
        out[name]=np.column_stack([results@labels,(results&~actual)@labels,(~results&actual)@labels,
                                   am if name!="calibration" else am*0,cm if name!="A" else cm*0])
    return out


def product(ds,name,a,c,rng,wc_rng,draw_rng,out,oracle):
    w=p.weights(a,rng)[0][:p.BASE]
    wc=p.weights(c,wc_rng)[0][:p.BASE]
    labels=masks(a)
    den=w@labels.astype(np.int64)
    cs,cl=column(c,"short"),column(c,"long")
    s,l=column(a,"short"),column(a,"long")
    short_cal,short_a,medians=median_policy(c,a,wc)
    point={}
    for j,arm in enumerate(ARMS):
        if arm in MATCHED:
            aa,cc=short_slots(a,arm),short_slots(c,arm)
        elif arm=="online":
            aa,cc=short_a,short_cal
        else:
            aa,cc=(np.full(len(part),arm=="short",bool) for part in (a,c))
        if arm=="online":
            cut=p.thresholds(np.r_[cs,cl],np.hstack([wc*cc,wc*~cc]))
        else:
            cut=p.thresholds(np.where(cc,cs,cl),wc)
        if j==0:
            parent=cut
            random=randomization(a,c,aa,cc,draw_rng)
        x=np.where(aa,s,l)
        calls=x>cut[:,None]
        fixed=x>parent[:,None]
        selected=np.broadcast_to(aa,w.shape)
        length=192-120*(w*selected).sum(1)/w.sum(1)
        mask=labels.astype(np.int64)
        point[arm]=dict(cut=float(cut[0]),own=(calls*w)@mask,fixed=(fixed*w)@mask,
                        alarms=calls[0],frozen=fixed[0],length=length,assign=selected[0])
        row=dict(dataset=ds,product=name,arm=arm,n=len(a),cal=len(c),short=int(selected[0].sum()),
                 short_cal=int(cc[0].sum() if arm=="online" else cc.sum()),cut_hex=float(cut[0]).hex(),
                 median_h=medians["H"] if arm=="online" else None,median_l=medians["L"] if arm=="online" else None)
        for k,m in enumerate(METRICS):
            row[m+"_n"]=int(den[0,k])
            row[m+"_hit"]=int(point[arm]["own"][0,k])
        out["products"].append(row)
    check(all(np.array_equal(point[MAIN]["length"][0],point[v]["length"][0]) for v in MATCHED),"cost mismatch")
    check(all(np.array_equal(random[key][0,:3],point[MAIN]["own"][0]) for key in SITES),"identity shuffle")
    ref=float(parent[0])
    for i,r in enumerate(a):
        r["call_short"],r["call_long"]=bool(s[i]>ref),bool(l[i]>ref)
    for b in ("H","L"):
        ind=column(a,"branch",str)==b
        if not ind.any():
            continue
        y,tiny=labels[ind,1],labels[ind,0]
        longs,shorts=l[ind]>ref,s[ind]>ref
        q=int(ind.sum()//2)
        real=point[MAIN]["assign"][ind]
        check(real.sum()==q,"unequal within-arm slots")
        rows=[r for i,r in enumerate(a) if ind[i]]
        front=bound.front(y,tiny,longs,shorts,q)
        oracle.append(dict(name=name,b=b,y=y,tiny=tiny,q=q,rows=rows,front=front,
                           long=longs,short=shorts,real=real,cut=ref))
    return dict(name=name,points=point,den=den,n=w.sum(1),labels=labels,swap=random)

def interval(key,series):
    return {key+"_"+k:v for k,v in p.interval(series).items()}


def summarize(ds,parts,out):
    den=sum(x["den"] for x in parts)
    n=sum(x["n"] for x in parts)
    pool=np.vstack([x["labels"] for x in parts])
    rates={}
    for arm in ARMS:
        data=[x["points"][arm] for x in parts]
        lengths=sum(x["n"]*v["length"] for x,v in zip(parts,data,strict=True))/n
        total=sum(int(v["assign"].sum()) for v in data)
        check(abs(lengths[0]-(192-120*total/n[0]))<1.e-10,"aggregate cost")
        for site in ("own","fixed"):
            num=sum(v[site] for v in data)
            row=dict(dataset=ds,arm=arm,site=site,n=int(n[0]),short=total,**interval("k",lengths))
            rate=100*p.divide(num,den)
            rates[arm,site]=rate
            for k,m in enumerate(METRICS):
                row[m+"_hit"]=int(num[0,k])
                row[m+"_n"]=int(den[0,k])
                row.update(interval(m,rate[:,k]))
            out["quality"].append(row)
    for a,b in ([(MAIN,b) for b in ARMS if b!=MAIN]+[("online","long")]):
        for site,key in (("own","alarms"),("fixed","frozen")):
            x,y=(np.concatenate([u["points"][name][key] for u in parts]) for name in (a,b))
            for k,m in enumerate(METRICS):
                correct=x if m!="fpr" else ~x
                changed=(x!=y)&pool[:,k]
                positive=int((correct&changed).sum())
                negative=int((~correct&changed).sum())
                d=rates[a,site][:,k]-rates[b,site][:,k]
                direct=(positive-negative)*(1 if m!="fpr" else -1)
                check(abs(d[0]-100*direct/den[0,k])<1.e-8,"paired direction")
                head=dict(dataset=ds,site=site,candidate=a,reference=b,metric=m)
                out["pairs"].append(dict(**head,n=int(den[0,k]),rescued=positive,lost=negative,**p.interval(d)))
                for u in parts:
                    rem=int(den[0,k]-u["den"][0,k])
                    delta=int(direct-(u["points"][a][site][0,k]-u["points"][b][site][0,k]))
                    out["leave_product"].append(dict(**head,removed=u["name"],n=rem,
                        point=100*delta/rem if rem else None,original=float(d[0]),
                        reversal=direct*delta<0 if rem else None))
    for site in SITES:
        stats=sum(part["swap"][site] for part in parts)
        for k,m in enumerate(METRICS):
            actual=int(stats[0,k])
            diff=actual-stats[1:,k]
            head=dict(dataset=ds,site=site,metric=m,actual=actual)
            saved=stats[1:,k+(3 if m=="fpr" else 6)]
            lost=stats[1:,k+(6 if m=="fpr" else 3)]
            check(np.array_equal(saved-lost,diff*(-1 if m=="fpr" else 1)),"randomized direction")
            for j,(v,g,b) in enumerate(zip(diff,saved,lost,strict=True),1):
                out["draws"].append(dict(**head,draw=j,delta=int(v),rescued=int(g),lost=int(b),
                    moved_A=int(stats[j,-2]),moved_cal=int(stats[j,-1])))
            out["swap"].append(dict(**head,draws=DRAWS,median=float(np.median(diff)),
                minimum=int(diff.min()),maximum=int(diff.max()),mean_gain=float(np.mean(saved)),
                mean_loss=float(np.mean(lost)),median_moved_A=float(np.median(stats[1:,-2])),
                median_moved_cal=float(np.median(stats[1:,-1]))))


def evaluate(items,anchors,stop=lambda:None):
    check(tuple(predict.SIGNALS)==FEATURES,"mismatched predictors")
    groups={}
    ids=set()
    for r in items:
        p.identifiers(r)
        check(r["branch"] in ("H","L") and r["role"] in ("A","calibration")
              and r["id"] not in ids and not (r["role"]=="calibration" and r["label"]),"roles")
        key=(*p.product(r),r["role"])
        check(groups.setdefault(r["group_id"],key)==key,"group mismatch")
        check(all(math.isfinite(r[k]) for k in (*FEATURES,"long","short")),"non-finite score")
        ids.add(r["id"])
    batch=p.bucket(sorted(items,key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    rng,rc=map(np.random.default_rng,np.random.SeedSequence(p.SEED).spawn(2))
    draw=np.random.default_rng(p.SEED)
    out={k:[] for k in (*TABLES,"witnesses")}
    out["anchors"]=anchors
    products=sorted({k[:2] for k in batch})
    check(2*len(products)==len(batch)>0,"missing products")
    for ds,keys in p.bucket(products,lambda z:z[0]).items():
        parts=[]
        optimum=[]
        for _,k in keys:
            stop()
            a,c=batch[ds,k,"A"],batch[ds,k,"calibration"]
            parts.append(product(ds,k,a,c,rng,rc,draw,out,optimum))
        summarize(ds,parts,out)
        quota_oracle(ds,optimum,out)
    out.pop("anchors")
    out.update(predict.evaluate([r for r in items if r["role"]=="A"],stop=stop))
    return out


def validate(out,score,detail):
    check((score["split"],score["seed"],score["resamples"])==("A",42,2000),"wrong scorer")
    for arm,alias in BASE.items():
        rows={(r["dataset"],r["product"]):r for r in out["products"] if r["arm"]==arm}
        check(len(rows)==27,"expected 27 products")
        for prod in detail["products"]:
            r=rows.pop(p.product(prod))
            check(float.fromhex(r["cut_hex"])==prod["thresholds"][alias]["point"],"S109 cut")
            v,=[z for z in prod["quality"] if z["arm"]==alias]
            for m in METRICS:
                check(r[m+"_hit"]==v["numerator"][m] and r[m+"_n"]==v["denominator"][m],"S109 product")
        check(not rows,"missing S109 rows")
        for ds in ("VisA","MVTec"):
            v,=[z for z in score["quality"] if (z["arm"],z["dataset"])==(alias,ds)]
            r,=[z for z in out["quality"] if (z["arm"],z["site"],z["dataset"])==(arm,"own",ds)]
            for m in METRICS:
                check(r[m+"_hit"]==v["numerator"][m] and r[m+"_n"]==v["denominator"][m],"S109 totals")
                check(all(abs(r[m+"_"+k]-v[m][k])<1e-8 for k in ("point","lo","hi","valid")),"S109 interval")
    check(len(out["predict"])==32 and len(out["draws"])==DRAWS*2*len(SITES)*len(METRICS),"missing checks")


def main(path):
    import study as st
    from budget_effects import inputs
    from budget_source import lookup
    from verify_run import readlines
    from tables import output
    state=st.get(path)
    cfg=state["config"]
    tag=cfg["signals"]
    check(cfg==config(state["name"],tag),"design")
    items=inputs(cfg)
    auth=st.get(st.path_for("S109","out/audit.json"))
    check(auth["evaluator"]==state["code"]["paired.py"] and
          all(auth["parents"][k]==state["receipts"][k] for k in cfg["pred"]),"S109 parents")
    meta=st.get(st.path_for(tag,"out/summary.json"))
    path_in=st.path_for(tag,"out/signals.jsonl")
    check(meta["signals"]==st.sha(path_in) and meta["samples"]==state["samples"]
          and meta["features"]==list(FEATURES) and
          all(state["receipts"][k]==v for k,v in meta["parents"].items()),"feature provenance")
    by_id={r["id"]:r for r in items}
    order=lookup(st.path_for("D109i","out/choices.jsonl"),by_id)
    for sig in readlines(path_in):
        sid=sig["id"]
        r=by_id.pop(sid)
        check(all(r[k]==sig[k]==order[sid][k] for k in ("role","sha256","branch"))
              and sig["prefix"]==st.digest(order[sid][r["branch"]][:72]),"visual assignment")
        r.update({k:sig[k] for k in FEATURES})
    check(not by_id and len(items)==12221,"missing observations")
    score=st.get(st.path_for("S109","out/summary.json"))
    anchors=[r for r in score["quality"] if r["arm"] in ("P61-160510",BASE["long"])]
    values=evaluate(items,anchors,stop=st.check_stop)
    validate(values,score,st.get(st.path_for("S109","out/details.json")))
    out=path.parent/"out"
    out.mkdir()
    with (out/"witnesses.jsonl").open("x") as f:
        for r in values.pop("witnesses"):
            f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    for key in TABLES:
        output(out,key,values[key])
    p.write(out/"summary.json",dict(split="A",seed=p.SEED,resamples=p.REPS,draws=DRAWS,
        samples=state["samples"],parents=state["receipts"],checks=["S109","D109i",tag],
        objective="fixed_calibration_and_quota",counts={k:len(v) for k,v in values.items()}))


def export(tag="D129"):
    from reference_tables import Export
    ex=Export(tag)
    summary=ex.source(tag,"summary.json")
    check(summary["split"]=="A" and summary["objective"]=="fixed_calibration_and_quota","unexpected protocol")
    for key in TABLES:
        data=ex.source(tag,key+".csv")
        check(len(data)==summary["counts"][key],"missing rows")
        if key=="draws":
            continue
        if key=="leave_product":
            data=[r for r in data if r["site"]=="own"]
        ex.add(key,data)
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
