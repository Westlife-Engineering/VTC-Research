"""A2/A3, training only. Compare pre-update losses on exactly matched exposures."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import specialization as spec
from .control_score import digest, read
from .pixel_audit import save
from .score import bootstrap
from .score_io import check, unique_keys
from .train_extension import stratified_order

ROOT=Path(os.environ["LT_ROOT"])
EXP=spec.EXP
F=spec.FIELDS[:3]
ORIGINAL="a2_original_3072"
COST="7f53d626054ed8e170232de55824ab23eb94207b21d80483a39cca36cfd139ee"
MIX=spec.MIX


def verify_schedule(before,after):
    n=len(before)
    check(len(after)==n and n%24==0 and all(r["role"]==r["support_role"]=="train" for r in before),
          "training cohort")
    check(all(Counter(r["visibility"] for r in before[i:i+4])==dict(visible=2,invisible=1,normal=1)
              for i in range(0,n,4)),"four-object balance")
    order=stratified_order(before)
    check(all(after[i]==before[j] and i//4==j//4 for i,j in enumerate(order)),"stratified permutation")
    return dict(n=n,moved=sum(i!=j for i,j in enumerate(order)),
                residue_changed=sum(i%3!=j%3 for i,j in enumerate(order)),
                permutation_sha256=sha256(np.asarray(order,dtype="<i8").tobytes()).hexdigest())


def manifest(files):
    raw=[]
    for name in (ORIGINAL,spec.PANEL):
        path=ROOT/"manifests"/(name+".jsonl")
        check(digest(path)==spec.LOCKS[name],"schedule hash")
        raw.append([json.loads(line,object_pairs_hook=unique_keys) for line in path.read_bytes().splitlines()])
    schedule=verify_schedule(*raw)
    panel,qs,info=spec.load_manifest(ROOT/"manifests"/(spec.PANEL+".jsonl"),F,files,1)
    check(files[-1]["sha256"]==spec.LOCKS[spec.PANEL] and len(panel)==info["groups"]==3072
          and len(qs)==9216 and info["role"]=="train","training manifest")
    schedule.update(source_sha256=spec.LOCKS[ORIGINAL],manifest_sha256=spec.LOCKS[spec.PANEL])
    return panel,schedule


def trials():
    path=EXP/"results/specialization_cost.csv"
    check(digest(path)==COST,"cost index drift")
    out={}
    with path.open() as f:
        for row in csv.DictReader(f):
            k,m=int(row["kq"]),row["train"]
            d=ROOT/"runs"/row["run"]
            check(d.parent==ROOT/"runs" and not d.is_symlink() and d.name==row["run"],"run path")
            reg=read(EXP/"results/runs"/(d.name+".json"))
            check(reg["run_id"]==d.name and reg["action"]=="train" and reg["status"]=="passed"
                  and reg["artifact_uri"]==str(d) and reg["label"]==row["label"] and (k,m) not in out
                  and reg["acceptance"]["complete"] and reg["acceptance"]["rc"]==0
                  and row["model"]==reg["acceptance"]["model_hash"]
                  and row["stream_sha256"]==reg["acceptance"]["stream"],"training registration")
            out[k,m]=(d,row)
    check(set(out)=={(k,m) for k in spec.BUDGETS for m in spec.TRAIN},"12 training jobs")
    return out


def signature(item):
    # Full slots, supports, questions, step and input lengths. Drop exactly the outcome.
    check(set(item)=={"i","epoch","view_id","route","k","supports","qids","step","lengths","ce","slots"},
          "unexpected fields")
    x={k:v for k,v in item.items() if k!="ce"}
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def losses(path,record,card,n):
    outcomes=np.empty((n,3),float)
    events=[]
    with gzip.open(path/"inputs.jsonl.gz") as f:
        for i,line in zip(range(n),f,strict=True):
            x=json.loads(line,object_pairs_hook=unique_keys)
            check(x["i"]==i and x["step"]==i//8,"training index")
            events.append(signature(x))
            outcomes[i]=x["ce"]
    check(np.isfinite(outcomes).all() and (outcomes>=0).all()
          and abs(outcomes.mean()-read(path/"result.json")["mean_ce"])<1e-6
          and card["packed_total"]==int(record["raw_input_tokens"])
          and card["weights"]==record["model"] and card["hashes"]["stream.json"]==record["stream_sha256"],
          "training receipt or mean CE")
    quarter=outcomes.reshape(4,-1,3).mean(1)
    check(all(abs(quarter[i,j]-float(record[f"q{i+1}_{field}_ce"]))<5.1e-9
              for i in range(4) for j,field in enumerate(F)),"historical quarter CE")
    return outcomes,np.array(events)


def aligned(ce,hashes):
    n=len(next(iter(ce.values())))
    idx=np.arange(n)
    rows=[]
    for k in spec.BUDGETS:
        for mix,routes in MIX.items():
            for j,route in enumerate(routes):
                ids=idx[j::3]
                first=ids[ids<8]
                check(len(ids)==n//3 and np.array_equal(hashes[k,mix][ids],hashes[k,route][ids]),
                      "unequal supervision, layout, reference, or order")
                drift=np.abs(ce[k,mix][first]-ce[k,route][first])
                check(np.array_equal(drift,np.zeros_like(drift)),"different CE at common initialization")
                rows.append(dict(k=k,mix=mix,residue=j,route=route,n=len(ids),first=len(first),
                                 first_max_abs=drift.max(),
                                 inputs=sha256("".join(hashes[k,mix][ids]).encode()).hexdigest()))
    return rows


def collect():
    files=[]
    tasks=trials()
    panel,schedule=manifest(files)
    token_hash=digest(spec.fo.TOKENIZER)
    check(token_hash==read(ROOT/"provenance/model.json")["files"][str(spec.fo.TOKENIZER)][0],"tokenizer")
    tok=Tokenizer.from_file(str(spec.fo.TOKENIZER))
    plans=spec.jobs()
    locks,ce,inputs={},{},{}
    runs=[]
    for (k,m),(path,record) in tasks.items():
        card=spec.train_run(path,k,m,panel,tok,plans,locks)
        c=read(path/"config.json")
        reg=read(EXP/"results/runs"/(path.name+".json"))
        check(c["action"]=="train" and c["parents"]==reg["parent_run_ids"]
              and c["source_hash"]==reg["working_tree_hash"] and c["fields"]==list(F)
              and c["objects_per_step"]==8 and c["lr"]==1e-4 and c.get("epochs",1)==1,
              "training parent or recipe")
        ce[k,m],inputs[k,m]=losses(path,record,card,len(panel))
        runs.append(card)
        print(card["label"],"verified",flush=True)
    check(len({r["weights"] for r in runs})==12,"reused weights")
    audit=aligned(ce,inputs)
    return panel,ce,audit,dict(files=files,runs=runs,training=schedule,cost=COST,plans=spec.PLANS,
                              tokenizer=token_hash,initial=spec.INITIAL)


def compare(x,y,labels,draws,seed,info):
    """x and y are [2,batch,3] at fixed deployment-independent training indices."""
    check(x.shape==y.shape==(2,len(labels),3) and np.isfinite(x).all() and np.isfinite(y).all(),
          "paired tensor")
    def add_all(a):
        return np.concatenate([a,a.mean(-1,keepdims=True)],axis=-1)
    left,right=add_all(x),add_all(y)
    left,right=(np.concatenate([a,(a[1]-a[0])[None]]) for a in (left,right))
    diff=right-left
    reps=bootstrap(diff.transpose(1,0,2).reshape(len(labels),-1),labels,draws,seed)
    check(reps is not None,"too few products")
    ci=np.percentile(reps.reshape(draws,3,4),[2.5,97.5],axis=0)
    for i,k in enumerate(("16","64","64-16")):
        for j,f in enumerate((*F,"mean")):
            delta=diff[i,:,j]
            yield dict(**info,k=k,field=f,n=len(labels),products=len(set(labels)),
                       before=left[i,:,j].mean(),after=right[i,:,j].mean(),delta=delta.mean(),
                       lo=ci[0,i,j],hi=ci[1,i,j],lower=int((delta<0).sum()),higher=int((delta>0).sum()),
                       median=np.median(delta))


def subsets(rows):
    n=len(rows)
    check(n%96==0,"four complete exposure periods")
    yield "all",np.arange(n)
    for j,ids in enumerate(np.split(np.arange(n),4),1):
        yield f"q{j}",ids
    for state in ("visible","normal","invisible"):
        yield state,np.asarray([i for i,r in enumerate(rows) if r["visibility"]==state])


def summaries(rows,ce,draws,seed):
    def get(m):
        return np.stack([ce[k,m] for k in spec.BUDGETS])
    n=len(rows)
    pool={}
    for mix,routes in MIX.items():
        composite=np.empty_like(get(mix))
        for j,route in enumerate(routes):
            composite[:,j::3]=get(route)[:,j::3]
        pool[mix]=composite,get(mix)
    effects=[]
    def report(name,route,indices,a,b):
        labels=[rows[i]["category"] for i in indices]
        info=dict(contrast=name,route=route,subset=subset)
        effects.extend(compare(a[:,indices],b[:,indices],labels,draws,seed,info))
    for subset,idx in subsets(rows):
        for mix,routes in MIX.items():
            for j,route in enumerate(routes):
                report(mix,route,idx[idx%3==j],*pool[mix])
            report(mix,"all",idx,*pool[mix])
        # Both rotations allocate the same DIV and pool items. Only the other residue changes.
        for j,route in ((1,"div"),(2,"pool"),(-1,"shared")):
            ids=idx[idx%3==j] if j>=0 else idx[idx%3!=0]
            report("replace_global_with_wide",route,ids,get("mixed"),get("wideMix"))
    cohort=[]
    for k in spec.BUDGETS:
        for j,routes in enumerate((("global","wide"),("div",),("pool",))):
            for route in routes:
                arr=ce[k,route]
                for field,v in zip((*F,"mean"),[*arr.T,arr.mean(1)],strict=True):
                    cohort.append(dict(k=k,route=route,residue=j,field=field,all=v.mean(),
                                       selected=v[j::3].mean(),gap=v[j::3].mean()-v.mean(),
                                       r0=v[::3].mean(),r1=v[1::3].mean(),r2=v[2::3].mean()))
    return effects,cohort

def alias_score(values,residue,period):
    """Distribution overlap plus quarter-held-out predictability of i%3 from one key."""
    levels,y=np.unique(values,return_inverse=True)
    counts=np.bincount(3*y+residue,minlength=3*len(levels)).reshape(-1,3)
    check(np.all(counts.sum(0)>0),"missing residue")
    prior=counts.sum(1)/len(y)
    tv=(.5*abs(counts/counts.sum(0)-prior[:,None]).sum(0)).max()
    seen=0
    correct=0.
    for q in np.unique(period):
        test=period==q
        fit=np.bincount(3*y[~test]+residue[~test],minlength=3*len(levels)).reshape(-1,3)
        choices=fit[y[test]]
        ties=choices==choices.max(1,keepdims=True)
        correct+=(ties[np.arange(test.sum()),residue[test]]/ties.sum(1)).sum()
        seen+=(choices.sum(1)>0).sum()
    return dict(n=len(y),distinct=len(levels),shared=int(np.all(counts>0,axis=1).sum()),
                max_tv=tv,largest_range=int(np.ptp(counts,axis=1).max()),
                cv_overlap=seen/len(y),cv_predict=correct/len(y),
                mode_gain=int(counts.max(0).sum()-counts.sum(1).max())),levels,counts


def aliases(rows):
    idx=np.arange(len(rows))
    period=idx//(len(rows)//4)
    groups=[]
    def add(name,key,which="all"):
        ids=np.array([i for i,r in enumerate(rows) if which=="all" or r["visibility"]==which])
        groups.append((name,which,ids,[key(rows[i]) for i in ids]))
    for field in ("category","camera","visibility"):
        add(field,lambda r:r[field])
    add("product_camera",lambda r:r["category"]+"/"+r["camera"])
    add("product_camera",lambda r:r["category"]+"/"+r["camera"],"visible")
    add("support",lambda r:r["support_view_ids"][0])
    add("joint_target",lambda r:r["code"]+"/"+r["loc"],"visible")
    for field in F:
        for subset in ("all","visible"):
            add(field+"_target",lambda r:r["questions"][field]["semantic_answer"],subset)
            add(field+"_letter",lambda r:r["questions"][field]["answer"],subset)
            add(field+"_prompt",lambda r:r["questions"][field]["prompt"],subset)
            negative="No" if field=="vis" else "no-visible-defect"
            add(field+"_empty_option",lambda r:next(a for a,v in r["questions"][field]["option_ids"].items()
                                                     if v==negative),subset)
    summary=[]
    frequency=[]
    for name,subset,ids,values in groups:
        obs,levels,counts=alias_score(values,ids%3,period[ids])
        summary.append(dict(feature=name,subset=subset,**obs))
        for level,(a,b,c) in zip(levels,counts,strict=True):
            if name.endswith("_prompt"):
                level=sha256(level.encode()).hexdigest()
            frequency.append(dict(feature=name,subset=subset,value=level,r0=a,r1=b,r2=c))
    return summary,frequency


def matched_items(rows,ce):
    for k in spec.BUDGETS:
        for mix,routes in MIX.items():
            for i,r in enumerate(rows):
                j=i%3
                route=routes[j]
                record=dict(k=k,mix=mix,route=route,i=i,residue=j,group_id=r["group_id"],
                            product=r["category"],camera=r["camera"],visibility=r["visibility"],
                            completed_steps=i//8,quarter=1+i//(len(rows)//4))
                for f,x,y in zip(F,ce[k,route][i],ce[k,mix][i],strict=True):
                    record[f+"_specialist"]=x
                    record[f+"_mix"]=y
                    record[f+"_delta"]=y-x
                yield record


def compact(effects):
    by={}
    for v in effects:
        if v["subset"]!="all":
            continue
        key=v["contrast"],v["route"]
        row=by.setdefault(key,dict(contrast=v["contrast"],route=v["route"],n=v["n"]))
        suffix=v["k"].replace("-","m")
        row[v["field"]+"_"+suffix]=v["delta"]
        if v["field"]=="mean":
            for field in ("lo","hi"):
                row[field+"_"+suffix]=v[field]
    return list(by.values())


def probabilities(losses,states):
    """Recover Yes or concrete mass only when the target makes this identifiable."""
    check(losses.shape[-2:]==(len(states),3) and (losses>=0).all(),"CE shape or sign")
    values=-np.expm1(-losses)
    positive=np.array(states)=="visible"
    values[...,positive,0]=np.exp(-losses[...,positive,0])
    # On visible rows CE only identifies one concrete class, not all non-null classes.
    values[...,positive,1:]=np.nan
    return values


def alarm(rows,ce,draws,seed):
    """Exploratory decomposition added after the first paired CE inspection."""
    table=[]
    for mix,routes in MIX.items():
        for j,route in enumerate(routes):
            ids=np.arange(j,len(rows),3)
            states=np.asarray([rows[i]["visibility"] for i in ids])
            products=np.asarray([rows[i]["category"] for i in ids])
            for k in spec.BUDGETS:
                left,right=probabilities(np.stack([ce[k,m][ids] for m in (route,mix)]),states)
                info=dict(mix=mix,route=route,k=k)
                for subset in ("visible","normal","invisible","negative"):
                    use=states==subset if subset!="negative" else states!="visible"
                    cols=1 if subset=="visible" else 3
                    diff=(right-left)[use,:cols]
                    rep=bootstrap(diff,products[use],draws,seed)
                    check(rep is not None and np.isfinite(rep).all(),"alarm subgroup")
                    lo,hi=np.percentile(rep,[2.5,97.5],axis=0)
                    for i,name in enumerate(("yes","type_concrete","loc_concrete")[:cols]):
                        table.append(dict(**info,subset=subset,metric=name,n=use.sum(),
                                          products=len(set(products[use])),before=left[use,i].mean(),
                                          after=right[use,i].mean(),delta=diff[:,i].mean(),lo=lo[i],hi=hi[i]))
                # Reuse exactly the same resampled products on both sides of the visibility contrast.
                pos=(states=="visible").astype(float)
                d=right[:,0]-left[:,0]
                rep=bootstrap(np.stack([pos*d,(1-pos)*d,pos],axis=1),products,draws,seed)
                check(((rep[:,2]>0)&(rep[:,2]<1)).all(),"missing class in product draw")
                lo,hi=np.percentile(rep[:,0]/rep[:,2]-rep[:,1]/(1-rep[:,2]),[2.5,97.5])
                x,y=[z[pos==1,0].mean()-z[pos==0,0].mean() for z in (left,right)]
                table.append(dict(**info,subset="visible_minus_negative",metric="yes",n=len(ids),
                                  products=len(set(products)),before=x,after=y,delta=y-x,lo=lo,hi=hi))
    return table


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a=cli.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(24,28))
          and a.out.parent.resolve()==(ROOT/"scores").resolve() and not a.out.exists() and not a.out.is_symlink()
          and a.out.name.startswith("mixed-exposure-") and a.bootstrap>0 and a.seed>=0,"CPU or output boundary")
    rows,ce,alignment,meta=collect()
    effects,cohort=summaries(rows,ce,a.bootstrap,a.seed)
    checks,frequencies=aliases(rows)
    tables=dict(alignment=alignment,compact=compact(effects),effects=effects,cohort=cohort,aliases=checks,
                frequencies=frequencies,items=list(matched_items(rows,ce)))
    tables["alarm"]=alarm(rows,ce,a.bootstrap,a.seed)
    modules=("mixed_exposure","specialization","exposure_audit","swap_brief","field_order","control_score",
             "score","score_io","pixel_audit","train_extension","host","learn","locks")
    meta.update(command=[sys.executable,"-B","-m","lt.mixed_exposure",*sys.argv[1:]],
                source={m:digest(EXP/"lt"/(m+".py")) for m in modules},seed=a.seed,bootstrap=a.bootstrap,
                groups=len(rows),products=len({r["category"] for r in rows}),fields=F,
                panel=dict(groups=len(rows),names=[spec.PANEL]),mix=MIX,versions=dict(numpy=np.__version__,
                python=sys.version),tables={k:len(v) for k,v in tables.items()})
    save(a.out,tables,meta)
    print(a.out,digest(a.out/"summary.json"),flush=True)


if __name__=="__main__":
    main()
