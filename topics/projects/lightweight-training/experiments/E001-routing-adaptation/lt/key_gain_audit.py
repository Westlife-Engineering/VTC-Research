"""K2. Compare suffix and image gain on real K=16/64 against frozen K1 and A2."""
import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import key_access_audit as k1
from .control_score import digest, read, run_predictions, stable
from .score_io import check, FIELDS, NONE

CONFIG=k1.EXP/"configs/k2.json"
CONFIG_SHA="daa39deaa0465a83f01e1f9b9dddaa79bdc9b3816d559f85f99ae261589f9cb6"
MODES=("native","zero","tail4","inner4","q4")
BUDGETS=(16,64)
ARMS=("native16","native64","dense","both","tail","compensate",
      *(f"{mode}_{n}" for n in BUDGETS for mode in MODES))
# Native16/64 without underscore are the A2 parents. K1 has no suffix.
REPLAY={"native16_vs_A2":("native16","native_16"),"native64_vs_A2":("native64","native_64"),
        "zero64_vs_dense":("dense","zero_64")}
PAIRS={**REPLAY,"zero16_vs_both":("both","zero_16"),"zero16_vs_tail":("tail","zero_16"),
       "tail4_vs_compensate":("compensate","tail4_16"),"tail4_16_vs_zero64":("zero_64","tail4_16"),
       "K1_compensate_vs_tail":("tail","compensate"),"K1_compensate_vs_dense":("dense","compensate")}
for n in BUDGETS:
    for a,b in (("native","zero"),("zero","tail4"),("zero","inner4"),("zero","q4"),
                ("inner4","q4"),("tail4","q4"),("native","tail4")):
        PAIRS[f"{b}_vs_{a}_{n}"]=(f"{a}_{n}",f"{b}_{n}")


def passed(root,d):
    check(d.resolve()==(root/"runs"/d.name).resolve(),"unexpected run path")
    reg=read(k1.EXP/"results/runs"/(d.name+".json"))
    check(reg["status"]=="passed" and read(d/"exit.json")["status"]=="passed","not registered and passed")
    return reg["label"]


def parents(root):
    check(digest(CONFIG)==CONFIG_SHA,"K2 configuration drift")
    jobs=read(CONFIG)["jobs"]
    dirs=[root/"runs"/p for p in dict.fromkeys(p for j in jobs for p in j["parents"])]
    check(len(dirs)==8,"K1 parent coverage")
    labels={d.name:passed(root,d) for d in dirs}
    for j in jobs:
        _,weight,base,n=j["label"].split("-")
        check([labels[p] for p in j["parents"]]==[f"K1-{weight}-{base}-{i}" for i in range(2)]
              and j["mass_base"]==base and str(j["k"])==n and
              j["routes"]==[base+"__"+mode for mode in MODES],"K1 lineage")
    todo=k1.jobs(root,dirs)
    for d,*_ in todo:
        passed(root,d)
    return k1.collect(root,todo)


def layout(row,t,base,n,mode,locks):
    """Strip only the expected scalar gain, then demand the exact pre-existing A2 layout."""
    check(n in BUDGETS and mode in MODES and t["route"]==base+"__"+mode,"K2 policy")
    ref,q=t["slots"]
    meta=dict(q["meta"])
    if mode!="native":
        scope={"inner4":"inner","tail4":"tail"}.get(mode,"all")
        check(meta.pop("multiplicity",None)==dict(policy=mode,query=[1. if mode=="zero" else 4.]*n,
                                                  reference=1.,scope=scope),"gain, scope or support")
    check((row["view_id"],base,n) in locks["feature"] and
          row["support_view_ids"][0] in locks["ref"],"unmatched layout")
    k1.layout(row,dict(t,slots=[ref,dict(q,meta=meta)]),base,n,"native"+str(n),locks)


def collect(root,dirs):
    jobs=read(CONFIG)["jobs"]
    expected={j["label"]:j for j in jobs}
    todo=[]
    for d in dirs:
        label=passed(root,d)
        job=expected.pop(label,None)
        check(job is not None,"duplicate or unknown K2 job")
        _,weight,base,n=label.split("-")
        c=k1.protocol(root,d,weight,int(n),base)
        resolved=dict(job,parents=job["parents"]+[Path(job["init"]).parent.name])
        check(all(c[k]==v for k,v in resolved.items()) and not any(c.get(k) for k in
              ("key_access","pool","spatial","route_k","resolution","pixel_mirror","prefix_distance",
               "bridge","math_lm","tile_views","scan_order","distractors","exchange_labels","reference_factor")),
              "unexpected K2 configuration")
        todo.append((d,c,weight,base,int(n)))
    check(not expected,"missing K2 jobs")
    panels,arms,locks,meta=parents(root)
    rows=[r for name in k1.DEVS for r in panels[name]]
    tok=Tokenizer.from_file(str(k1.fo.TOKENIZER))
    for d,c,w,base,n in todo:
        selected={c["adapter"]+"/"+s for s in c["routes"]}
        run=run_predictions(d,panels,1,selected,defaultdict(dict),
                            defaultdict(lambda:defaultdict(dict)),meta["files"])
        stable(locks["model"],w,{k:v for k,v in run["protocol"].items() if k!="k"},"A2 weights or protocol")
        run["hashes"]["evidence.json"]=digest(d/"evidence.json")
        meta["runs"].append(dict(label=c["label"],**run))
        for mode in MODES:
            arms[w,base,f"{mode}_{n}"]={}
        with gzip.open(d/"layouts.jsonl.gz") as trace,(d/"pred.jsonl").open("rb") as pred:
            for row in rows:
                for mode in MODES:
                    t=k1.rs.parse(next(trace))
                    layout(row,t,base,n,mode,locks)
                    for field,pos in zip(FIELDS,t["positions"],strict=True):
                        p=k1.rs.parse(next(pred))
                        qid=row["questions"][field]["question_id"]
                        anchor=arms[w,base,"native"+str(n)][qid]
                        check(p["field"]==field and p["route"]==t["route"] and p["layout_id"]==t["id"] and
                              all(p[k]==anchor[k] for k in ("question_id","prompt_sha256","option_order",
                                  "target","length","support_view_ids","kq","kr","kextra")) and
                              tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],
                              "request mismatch vs A2")
                        arms[w,base,f"{mode}_{n}"][qid]=p
            check(not trace.read() and not pred.read(),"trailing layout or prediction")
        print(c["label"],"passed",flush=True)
    return panels,arms,locks,meta


def contrasts(x):
    y=dict(zip(ARMS,np.moveaxis(x,-1,0),strict=True))
    out={name:(y[a],y[b]) for name,(a,b) in PAIRS.items()}
    for n in BUDGETS:
        z,t,i,q=[y[f"{name}_{n}"] for name in MODES[1:]]
        out[f"tail_mean_{n}"]=((z+i)/2,(t+q)/2)
        out[f"inner_mean_{n}"]=((z+t)/2,(i+q)/2)
        out[f"interaction_{n}"]=(t-z,q-i)
    gain=y["tail4_16"]-y["zero_16"]
    out["tail_gain_16_vs_64"]=(y["tail4_64"]-y["zero_64"],gain)
    out["tail_gain_16_vs_K1"]=(y["compensate"]-y["tail"],gain)
    return out


def estimates(x,reps,metrics,info,items=None):
    samples=contrasts(reps)
    changes=contrasts(items) if items is not None else {}
    for name,(a,b) in contrasts(x).items():
        lo,hi=np.percentile(samples[name][1]-samples[name][0],[2.5,97.5],axis=0)
        z=changes[name][1]-changes[name][0] if changes else None
        for j,m in enumerate(metrics):
            yield dict(**info,effect=name,metric=m,before=a[j],after=b[j],delta=b[j]-a[j],
                       lo=lo[j],hi=hi[j],reps=len(reps),
                       up=None if z is None else int((z[:,j]>0).sum()),
                       down=None if z is None else int((z[:,j]<0).sum()))


def matched(rows,negative):
    """Each eligible positive-negative pair occurs once. Never resample reused images singly."""
    cells=defaultdict(lambda:[[],[]])
    for i,r in enumerate(rows):
        if negative=="both" or r["visibility"] in ("visible",negative):
            key=r["category"],r["camera"],r["support_view_ids"][0],r["questions"]["vis"]["prompt"]
            cells[key][int(r["visibility"]!="visible")].append(i)
    return [(i,j) for pos,neg in cells.values() for i in pos for j in neg]


def separation(x,positive,labels,draws,seed):
    """Product-paired positive minus negative means, preserving distinct denominators."""
    positive=np.asarray(positive,bool)
    names,index=np.unique(labels,return_inverse=True)
    n=len(names)
    totals=np.zeros((n,2,x.shape[1]*x.shape[2]+1))
    np.add.at(totals,(index,positive.astype(int)),np.c_[x.reshape(len(x),-1),np.ones(len(x))])
    counts=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),draws)
    a,b=[np.vstack((np.ones(n),counts)) @ totals[:,j,:] for j in (0,1)]
    keep=(a[:,-1]>0)&(b[:,-1]>0)
    gaps=(b[keep,:-1]/b[keep,-1:]-a[keep,:-1]/a[keep,-1:]).reshape(-1,*x.shape[1:])
    return gaps[0],gaps[1:]


def effects(rows,by,draws,seed,info):
    data=[[k1.metrics(r,by[a]) for a in ARMS] for r in rows]
    def stats(x,keys,subset,ii,pairs=0,unique=None):
        labels=[rows[i]["category"] for i in ii]
        meta=dict(**info,subset=subset,n=unique or len(ii),pairs=pairs,products=len(set(labels)))
        boot=k1.bootstrap(x.reshape(len(x),-1),labels,draws,seed)
        check(boot is not None,"not enough products")
        yield from estimates(x.mean(0),boot.reshape(draws,len(keys),-1),keys,meta,None if pairs else x)
    for subset in ("all","visible","normal","invisible","tiny"):
        ii=[i for i,r in enumerate(rows) if subset in k1.slices(r)]
        keys=sorted(set.intersection(*(set(data[i][0]) for i in ii)))
        x=np.asarray([[[m[k] for m in data[i]] for k in keys] for i in ii],float)
        yield from stats(x,keys,subset,ii)
    scores=np.array([[v["vis_score"] for v in obs] for obs in data])
    alarm=np.array([[v["vis_alarm"] for v in obs] for obs in data],float)
    for negative in ("normal","invisible","both"):
        ii=[i for i,r in enumerate(rows) if negative=="both" or r["visibility"] in ("visible",negative)]
        labels=[rows[i]["category"] for i in ii]
        pos=[rows[i]["visibility"]=="visible" for i in ii]
        mean,reps=k1.auc_replicates(scores[ii],pos,labels,draws,seed)
        meta=dict(**info,subset="visible_vs_"+negative,n=len(ii),pairs=sum(pos)*(len(ii)-sum(pos)),
                  products=len(set(labels)))
        yield from estimates(mean[None,:],reps[:,None,:],["AUROC"],meta)
        gap,boot=separation(np.stack([scores[ii],alarm[ii]],axis=1),pos,labels,draws,seed)
        yield from estimates(gap,boot,["score_gap","alarm_gap"],meta)
        pairs=matched(rows,negative)
        if len({rows[i]["category"] for i,j in pairs})>=2:
            i,j=np.array(pairs).T
            d=scores[i]-scores[j]
            x=np.stack([(d>0)+.5*(d==0),d,alarm[i]-alarm[j]],axis=1)
            yield from stats(x,["pair_auc","score_gap","alarm_gap"],"matched_"+negative,
                             i,pairs=len(pairs),unique=len(set(i)|set(j)))


def endpoints(rows,by,info):
    """Use the K1 per-field drift and tie definitions for each specified endpoint pair."""
    names=[*REPLAY,"zero_vs_native_16","zero_vs_native_64","zero16_vs_both","zero16_vs_tail",
           "tail4_vs_compensate","tail4_vs_zero_16","K1_compensate_vs_tail"]
    for first,second in zip(names[::2],names[1::2],strict=True):
        a,b=PAIRS[first]
        c,d=PAIRS[second]
        mapped=dict(native64=by[a],dense=by[b],native16=by[c],both=by[d])
        for record in k1.endpoints(rows,mapped,info):
            key=first if record.pop("mode")=="dense" else second
            record.pop("native")
            record["changed_on_left_tie"]=record.pop("first_changed_on_native_tie")
            yield dict(**record,effect=key,left=PAIRS[key][0],right=PAIRS[key][1])


def alignment(rows,by,info):
    """Are the same images driving the K1 and K2 gains? Compare signed, not absolute, margins."""
    for subset in ("visible","normal","invisible"):
        eligible=[r for r in rows if r["visibility"]==subset]
        for field in FIELDS:
            qs=[r["questions"][field] for r in eligible]
            null="No" if field=="vis" else NONE
            def margins(name):
                ps=[by[name][q["question_id"]] for q in qs]
                a=np.array([p["logits"] for p in ps])
                blank=np.arange(a.shape[1])[None,:]==np.array([p["option_order"].index(null) for p in ps])[:,None]
                x=np.where(blank,-np.inf,a)
                out=dict(alarm=x.max(1)-a[blank])
                if subset=="visible" and field!="vis":
                    truth=np.arange(a.shape[1])[None,:]==np.array([q["target"] for q in qs])[:,None]
                    out["concrete"]=x[truth]-np.where(truth,-np.inf,x).max(1)
                return out
            a,b,c,d=[margins(name) for name in ("tail","compensate","zero_16","tail4_16")]
            for key in a:
                old,new=b[key]-a[key],d[key]-c[key]
                yield dict(**info,subset=subset,field=field,margin=key,n=len(old),
                           k1=old.mean(),k2=new.mean(),mae=np.abs(new-old).mean(),
                           same=int((old*new>0).sum()),opposite=int((old*new<0).sum()),
                           tied=int((old*new==0).sum()),both_zero=int(((old==0)&(new==0)).sum()))


def summarize(panels,arms,draws,seed):
    tables=dict(effects=[],endpoints=[],alignment=[])
    for w in k1.WEIGHTS:
        for base in k1.ROUTES:
            by={a:arms[w,base,a] for a in ARMS}
            for panel,rows in {**panels,"pooled":sum(panels.values(),[])}.items():
                info=dict(train=w,route=base,panel=panel)
                tables["effects"].extend(effects(rows,by,draws,seed,info))
                tables["endpoints"].extend(endpoints(rows,by,info))
                tables["alignment"].extend(alignment(rows,by,info))
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs=8,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    args=parser.parse_args()
    root=Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and args.bootstrap>0 and args.seed>=0 and
          args.out.resolve().parent==(root/"scores").resolve() and args.out.name.startswith("key-gain-audit-")
          and not args.out.exists(),"CPU and new score directory required")
    panels,arms,locks,meta=collect(root,args.runs)
    tables=summarize(panels,arms,args.bootstrap,args.seed)
    tables["policies"]=[dict(train=w,route=base,k=n,policy=mode,groups=384,explicit=mode!="native",
                            inner_gain=4 if mode in ("q4","inner4") else 1,
                            tail_gain=4 if mode in ("q4","tail4") else 1,
                            reference_gain=1,ref_k=16)
                        for w in k1.WEIGHTS for base in k1.ROUTES for n in BUDGETS for mode in MODES]
    replay=[v for v in tables["endpoints"] if v["effect"] in REPLAY and v["subset"]=="all" and v["panel"]=="pooled"]
    source=("key_gain_audit","key_access_audit","control_score","score_io","score","score_compare",
            "reference_score","field_order","pixel_audit","resolution")
    meta.update(groups=384,seed=args.seed,bootstrap=args.bootstrap,command=sys.argv,cluster="category",
                source={m:digest(k1.EXP/"lt"/(m+".py")) for m in source},operator=k1.MODULES,
                configuration=dict(K1=k1.CONFIG_SHA,K2=CONFIG_SHA),layouts=len(locks["idx"])*len(MODES)*2,
                pairs=PAIRS,replay=dict(questions=sum(v["n"] for v in replay),
                    changed=sum(v["first_changed"] for v in replay),nonzero=sum(v["nonzero"] for v in replay),
                    max_abs=float(max(v["max_abs"] for v in replay))))
    k1.save(args.out,tables,meta)
    print(args.out,digest(args.out/"summary.json"),meta["replay"],flush=True)


if __name__=="__main__":
    main()
