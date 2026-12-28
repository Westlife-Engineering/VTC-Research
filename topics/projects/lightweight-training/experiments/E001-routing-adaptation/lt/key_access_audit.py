"""K1 independent comparison of image-internal and suffix access to 48 additional keys."""
import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import field_order as fo, reference_score as rs
from .control_score import digest, load_panels, read, run_predictions, stable
from .pixel_audit import save
from .resolution import pool_groups
from .score import bootstrap, slices, specific
from .score_compare import auc_replicates, tie_sensitivity
from .score_io import check, FIELDS, NONE

EXP=Path(__file__).resolve().parents[1]
CONFIG=EXP/"configs/k1.json"
CONFIG_SHA="89f7acfc1d41a82343c73559275c2b186cec3cdf76256170aa0ccc81656fd7bc"
MODULES={"key_access":"b7917cacd215095cbb631db4302515288046a2e19569335e9405c670eebf299d",
         "mass":"809c201a22558d144345b28f1e1712577c81dba42700b98a65c2bd1078c749a9"}
DEVS=("dev1","dev2")
WEIGHTS=("wide","full")
ROUTES=("wide","div")
POLICIES=("dense","inner","tail","both","compensate","rest","offset","uniform")
ARMS=("native16","native64",*POLICIES)
# Each entry compares an increase in access (or the named alternative) against its left endpoint.
PAIRS={
    "native_span":("native16","native64"),"dense_vs_native64":("native64","dense"),
    "both_vs_native16":("native16","both"),"open_both":("both","dense"),
    "inner_without_tail":("both","tail"),"inner_with_tail":("inner","dense"),
    "tail_without_inner":("both","inner"),"tail_with_inner":("tail","dense"),
    "compensate_vs_tail":("tail","compensate"),"rest_vs_tail":("tail","rest"),
    "offset_vs_tail":("tail","offset"),"uniform_vs_dense":("dense","uniform"),
    "compensate_vs_dense":("dense","compensate"),"uniform_vs_tail":("tail","uniform"),
}


def policy(idx,core,kind):
    """Independent list-based reconstruction in sorted 64-key space."""
    check(kind in POLICIES and len(idx)==64 and len(core)==16 and idx==sorted(set(idx))
          and core==sorted(set(core)) and set(core)<=set(idx) and 0<=idx[0]<=idx[-1]<256,"core inputs")
    active=list(core)
    if kind in ("dense","uniform"):
        active=list(idx)
    elif kind=="offset":
        active=[i for j,i in enumerate(idx) if idx[(j+32)%64] in core]
    elif kind=="rest":
        active=[i for i in idx if i not in core]
    gain={"compensate":4.,"uniform":.25}.get(kind,1.)
    scope={"dense":"all","both":"all","inner":"inner"}.get(kind,"tail")
    return dict(policy=kind,scope=scope,core=core,active=active,gain=gain,
                overlap=len(set(active)&set(core)),base=64)


def jobs(root,paths):
    check(digest(CONFIG)==CONFIG_SHA,"K1 configuration changed")
    locked=read(CONFIG)["jobs"]
    requested={j["label"]:j for j in locked}
    parents={}
    for j in locked:
        weight=j["adapter"].removeprefix("k1_")
        for n,parent in zip((16,64),j["parents"],strict=True):
            stable(parents,(weight,n),parent,"parent order")
    todo=[(root/"runs"/parents[w,n],w,n,None) for w in WEIGHTS for n in (16,64)]
    for d in paths:
        cfg=read(d/"config.json")
        j=requested.pop(cfg["label"],None)
        check(j is not None,"unknown K1 job or duplicate")
        # dispatch.py appends the checkpoint run to the two analysis parents.
        expected=dict(j,parents=j["parents"]+[Path(j["init"]).parent.name])
        check(all(cfg[k]==v for k,v in expected.items()),"K1 configuration mismatch")
        todo.append((d,j["adapter"].removeprefix("k1_"),64,j["key_access"]))
    check(not requested,"missing K1 jobs")
    return todo


def protocol(root,d,w,n,base):
    c=read(d/"config.json")
    reg=read(EXP/"results/runs"/(d.name+".json"))
    res=read(d/"result.json")
    check(d.resolve()==(root/"runs"/d.name).resolve() and reg["status"]=="passed" and
          reg["label"]==c["label"] and reg["parent_run_ids"]==c["parents"] and reg["config_hash"]==digest(d/"config.json") and
          reg["working_tree_hash"]==c["source_hash"] and reg["acceptance"]["weights"]==res["weights"]
          and reg["evidence"][0]["sha256"]==digest(d/"evidence.json"),"unregistered job or drift")
    check(c["fields"]==list(FIELDS) and c["panels"]==list(DEVS) and c["micro_eval"]==4 and
          c["slots"]==[0] and c["ref_k"]==[16] and c["taps"]==[16] and c["side"]==448 and
          c["k"]==n and c["arch"]=="m512" and c["deterministic"] and c["require_cache"] and
          c["model_revision"]==rs.MODEL and c["dataset_revision"]==rs.DATA and
          c["manifests"]=={str(root/"manifests"/(p+".jsonl")):rs.LOCKS[p] for p in DEVS} and
          (c["start"],c["stop"],c["stride"])==(0,None,1) and not c.get("feature") and
          not c.get("control") and res["cache_hits"]==768 and res["cache_writes"]==0,"protocol")
    if base is None:
        label="low" if n==16 else "dev"
        check(c["label"]==f"A2-{label}-{w}-384" and set(ROUTES)<=set(c["routes"]) and
              not c.get("key_access"),"native parent")
    else:
        source=Path(c["source_dir"])
        snapshot=read(source/"sha256.json")
        for module in ("host","learn","worker",*MODULES):
            key=f"lt/{module}.py"
            check(digest(source/key)==snapshot[key] and MODULES.get(module,snapshot[key])==snapshot[key],
                  f"code mismatch {key}")
    return c


def layout(row,t,route,n,arm,locks):
    vid=row["view_id"]
    ref,q=t["slots"]
    groups=pool_groups(448,16)
    check(set(t)=={"id","view_id","route","slots","positions"} and ref["sources"]==groups and
          ref["idx"]==[g[0] for g in groups] and ref["meta"]==dict(name="pool",hw=[16,16],k=16,grid=[4,4]),
          "fixed support geometry")
    stable(locks["ref"],row["support_view_ids"][0],ref,"reference")
    idx=q["idx"]
    check(set(q)=={"idx","sources","meta","feature_sha256"} and
          idx==sorted(set(idx)) and 0<=idx[0]<=idx[-1]<256 and len(idx)==n and
          q["sources"]==[[x] for x in idx] and len(bytes.fromhex(q["feature_sha256"]))==32,
          "query geometry")
    expected=dict(name=route,k=n,hw=[16,16])
    if n==64:
        core=locks["idx"][vid,route,16]
        key=arm if arm in POLICIES else "dense"
        meta=policy(idx,core,key)
        if arm in POLICIES:
            expected["key_access"]=meta
            stable(locks["policies"],(vid,route,arm),meta,"intervention")
    check(q["meta"]==expected,"unexpected access policy")
    stable(locks["idx"],(vid,route,n),idx,"query indices")
    stable(locks["feature"],(vid,route,n),q["feature_sha256"],"query embeddings")
    stable(locks["pos"],(vid,route,n),t["positions"],"coordinates")


def collect(root,todo):
    check(digest(fo.TOKENIZER)==rs.TOKENIZER,"tokenizer")
    tok=Tokenizer.from_file(str(fo.TOKENIZER))
    files,runs=[],[]
    panels=load_panels(root/"manifests",DEVS,1,files)
    rows=[r for d in DEVS for r in panels[d]]
    check(len(rows)==len({r["group_id"] for r in rows})==384,"group coverage")
    locks,arms=defaultdict(dict),{}
    for d,w,n,base in todo:
        c=protocol(root,d,w,n,base)
        selected={c["adapter"]+"/"+s for s in c["routes"]}
        result=run_predictions(d,panels,1,selected,defaultdict(dict),
                               defaultdict(lambda:defaultdict(dict)),files)
        stable(locks["model"],w,{k:v for k,v in result["protocol"].items() if k!="k"},"checkpoint")
        result["hashes"]["evidence.json"]=digest(d/"evidence.json")
        runs.append(dict(label=c["label"],**result))
        routes={}
        for s in c["routes"]:
            if base is None and s not in ROUTES:
                continue
            route,arm=s.split("__") if base else (s,"native"+str(n))
            key=w,route,arm
            check(key not in arms and (not base or base==route),"duplicate condition")
            routes[s]=key
            arms[key]={}
        with gzip.open(d/"layouts.jsonl.gz") as layouts,(d/"pred.jsonl").open("rb") as pred:
            for row in rows:
                for s in c["routes"]:
                    t=rs.parse(next(layouts))
                    records=[rs.parse(next(pred)) for _ in FIELDS]
                    if s not in routes:
                        continue
                    _,route,arm=routes[s]
                    layout(row,t,route,n,arm,locks)
                    for field,p,pos in zip(FIELDS,records,t["positions"],strict=True):
                        q=row["questions"][field]
                        qid=q["question_id"]
                        check(p["question_id"]==qid and p["route"]==s and p["layout_id"]==t["id"]
                              and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
                              and (pos,p["length"])==fo.positions(fo.tokens(tok,q["prompt"],1),t["slots"],16),
                              "request order, symbols or positions")
                        arms[w,route,arm][qid]=p
            check(not layouts.read() and not pred.read(),"unexpected tail")
        print(c["label"],"passed",flush=True)
    return panels,arms,locks,dict(files=files,runs=runs,tokenizer=rs.TOKENIZER)


def metrics(row,arm):
    out={}
    correct={}
    for f in FIELDS:
        q=row["questions"][f]
        p=arm[q["question_id"]]
        choice=q["option_ids"].get(p["pred"])
        negative="No" if f=="vis" else NONE
        correct[f]=p["pred"]==q["answer"]
        out[f+"_hit"]=correct[f]
        if f!="binding":
            scores=dict(zip(p["option_order"],p["logits"],strict=True))
            no=scores.pop(negative)
            out[f+"_alarm"]=choice is not None and choice!=negative
            out[f+"_score"]=max(scores.values())-no
        if f in ("type","loc") and row["visibility"]=="visible":
            out[f+"_concrete"]=specific(q,p["logits"])["specific_top1"]
            tie=tie_sensitivity(q,[p["logits"]])
            out[f+"_strict"]=tie["strict_top1"][0]
            out[f+"_fractional"]=tie["fractional_top1"][0]
            out[f+"_margin"]=tie["truth_margin"][0]
            out[f+"_truth_vs_none"]=p["logits"][q["target"]]-no
    out["singles"]=all(correct[f] for f in FIELDS[:3])
    if row["visibility"]=="visible":
        out["joint_concrete"]=out["loc_concrete"] and out["type_concrete"]
    return out


def contrast(x):
    """Linear effects on an array whose final dimension follows ARMS."""
    y=dict(zip(ARMS,np.moveaxis(x,-1,0),strict=True))
    results={name:(y[a],y[b]) for name,(a,b) in PAIRS.items()}
    d,i,t,b=(y[k] for k in ("dense","inner","tail","both"))
    results.update(inner=((b+i)/2,(t+d)/2),tail=((b+t)/2,(i+d)/2),interaction=(i-b,d-t))
    return results


def estimates(means,reps,names,info,observed=None):
    # Products are resampled in common across the 10 policies in each block.
    values,uncertainty=contrast(means),contrast(reps)
    pairs=contrast(observed) if observed is not None else {}
    for effect,(left,right) in values.items():
        low,high=np.percentile(uncertainty[effect][1]-uncertainty[effect][0],[2.5,97.5],axis=0)
        changes=pairs[effect][1]-pairs[effect][0] if pairs else None
        for j,name in enumerate(names):
            yield dict(**info,effect=effect,metric=name,before=left[j],after=right[j],delta=right[j]-left[j],
                       lo=low[j],hi=high[j],reps=len(reps),
                       up=int((changes[:,j]>0).sum()) if pairs else None,
                       down=int((changes[:,j]<0).sum()) if pairs else None)


def performance(rows,by,draws,seed,info):
    data=[[metrics(r,by[a]) for a in ARMS] for r in rows]
    for subset in ("all","visible","normal","invisible","tiny"):
        ii=[i for i,r in enumerate(rows) if subset in slices(r)]
        if not ii:
            continue
        labels=[rows[i]["category"] for i in ii]
        keys=sorted(set.intersection(*(set(data[i][0]) for i in ii)))
        x=np.asarray([[[m[k] for m in data[i]] for k in keys] for i in ii],float)
        reps=bootstrap(x.reshape(len(ii),-1),labels,draws,seed)
        check(reps is not None,"need at least two products")
        meta=dict(**info,subset=subset,n=len(ii),products=len(set(labels)))
        yield from estimates(x.mean(0),reps.reshape(draws,len(keys),len(ARMS)),keys,meta,x)
    for negative in ("normal","invisible","both"):
        ii=[i for i,r in enumerate(rows) if negative=="both" or r["visibility"] in ("visible",negative)]
        labels=[rows[i]["category"] for i in ii]
        scores=[[m["vis_score"] for m in data[i]] for i in ii]
        pos=[rows[i]["visibility"]=="visible" for i in ii]
        mean,reps=auc_replicates(scores,pos,labels,draws,seed)
        check(reps is not None,"insufficient AUROC resamples")
        meta=dict(**info,subset="visible_vs_"+negative,n=len(ii),products=len(set(labels)))
        yield from estimates(mean[None,:],reps[:,None,:],["AUROC"],meta)


def endpoints(rows,by,info):
    """Reported candidate logits, first generated symbol and sensitivity of concrete winners."""
    for native,mode in (("native64","dense"),("native16","both")):
        for subset in ("all","visible","normal","invisible"):
            eligible=[r for r in rows if subset in slices(r)]
            if not eligible:
                continue
            for f in FIELDS:
                qs=[r["questions"][f] for r in eligible]
                x,y=([by[k][q["question_id"]] for q in qs] for k in (native,mode))
                a,b=(np.array([p["logits"] for p in ps],float) for ps in (x,y))
                gap=np.abs(a-b)
                null="No" if f=="vis" else NONE
                neg=np.asarray([p["option_order"].index(null) for p in x])
                mask=np.arange(a.shape[1])[None,:]==neg[:,None]
                u,v=(np.where(mask,-np.inf,t) for t in (a,b))
                margin=[p.max(1)-t[mask] for p,t in ((u,a),(v,b))]
                changed=np.array([s["first_id"]!=t["first_id"] for s,t in zip(x,y,strict=True)])
                old,new=(np.array([p["pred"]==q["answer"] for p,q in zip(ps,qs,strict=True)]) for ps in (x,y))
                ranks=np.sort(a,axis=1)
                yield dict(**info,native=native,mode=mode,subset=subset,field=f,n=len(qs),
                    first_changed=int(changed.sum()),rescued=int((new&~old).sum()),lost=int((old&~new).sum()),
                    invalid_before=sum(p["pred"] not in q["letters"] for p,q in zip(x,qs,strict=True)),
                    invalid_after=sum(p["pred"] not in q["letters"] for p,q in zip(y,qs,strict=True)),
                    max_abs=gap.max(),mean_abs=gap.mean(),nonzero=int((gap.max(1)>0).sum()),
                    argmax_changed=int((a.argmax(1)!=b.argmax(1)).sum()),
                    concrete_changed=int((u.argmax(1)!=v.argmax(1)).sum()) if f!="vis" else None,
                    first_changed_on_native_tie=int((changed&(ranks[:,-1]==ranks[:,-2])).sum()),
                    score_mae=np.abs(margin[1]-margin[0]).mean(),score_delta=(margin[1]-margin[0]).mean())


def overlap(panels,locks):
    """Nominal policy coverage, including offset collisions with the retained core."""
    for panel,rows in panels.items():
        for route in ROUTES:
            for name in POLICIES:
                obs=[locks["policies"][r["view_id"],route,name] for r in rows]
                same=[d["overlap"] for d in obs]
                yield dict(panel=panel,route=route,policy=name,n=len(obs),scope=obs[0]["scope"],
                    keys=len(obs[0]["active"]),gain=obs[0]["gain"],overlap_mean=np.mean(same),
                    overlap_min=min(same),overlap_max=max(same),exact_core_sets=same.count(16)
                    if len(obs[0]["active"])==16 else 0)


def summarize(panels,arms,locks,draws,seed):
    check(set(arms)=={(w,r,a) for w in WEIGHTS for r in ROUTES for a in ARMS},"missing conditions")
    tables=dict(policies=list(overlap(panels,locks)),effects=[],endpoints=[])
    groups={**panels,"pooled":[r for rows in panels.values() for r in rows]}
    for w in WEIGHTS:
        for route in ROUTES:
            by={a:arms[w,route,a] for a in ARMS}
            for panel,rows in groups.items():
                info=dict(train=w,route=route,panel=panel)
                tables["effects"].extend(performance(rows,by,draws,seed,info))
                tables["endpoints"].extend(endpoints(rows,by,info))
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",nargs=8,type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    args=parser.parse_args()
    root=Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and args.bootstrap>0 and args.seed>=0 and
          args.out.resolve().parent==(root/"scores").resolve() and
          (not args.out.exists() or (args.out.is_dir() and not any(args.out.iterdir()))),
          "CPU and new scores directory required")
    panels,arms,locks,meta=collect(root,jobs(root,args.runs))
    tables=summarize(panels,arms,locks,args.bootstrap,args.seed)
    source=("key_access_audit","control_score","score_io","score","score_compare","reference_score",
            "field_order","pixel_audit","resolution")
    meta.update(groups=384,seed=args.seed,bootstrap=args.bootstrap,command=sys.argv,cluster="category",
                source={m:digest(EXP/"lt"/(m+".py")) for m in source},operator=MODULES,configuration=CONFIG_SHA,
                layout_pairs=len(locks["idx"])//2,policies=len(locks["policies"]),pairs=PAIRS)
    save(args.out,tables,meta)
    print(args.out,digest(args.out/"summary.json"),flush=True)


if __name__=="__main__":
    main()
