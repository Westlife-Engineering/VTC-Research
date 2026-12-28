"""K3 answer/layout audit. Shares themselves are audited separately by the producer."""
import argparse
from collections import Counter, defaultdict
import gzip
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import key_access_audit as k1, key_gain_audit as k2
from .control_score import digest, read, run_predictions, stable
from .score_io import check, FIELDS

MODES=("DD","CC","CD","DC","OD")
ARMS=(*MODES,"dense","tail")
REPLAY={"DD_vs_dense":("dense","DD"),"CC_vs_tail":("tail","CC")}
PAIRS={**REPLAY,"K1_span":("dense","tail"),"total":("DD","CC"),
       "content_at_D":("DD","CD"),"content_at_C":("DC","CC"),
       "share_at_D":("DD","DC"),"share_at_C":("CD","CC"),
       "OD_vs_CD":("CD","OD"),"OD_vs_DD":("DD","OD")}
BLOCKED=("key_access","pool","mass_base","spatial","route_k","resolution","pixel_mirror",
         "prefix_distance","bridge","math_lm","tile_views","scan_order","distractors",
         "exchange_labels","reference_factor","coordinate_edit","selector","vision_position","map_factor",
         "tile_factor","rank_transport","swap","auxiliary","pair_mode","w2")


def layout(row,t,route,arm,locks):
    """Reconstruct membership in the original 16x16 grid independently of the K3 worker."""
    vid=row["view_id"]
    check(arm in MODES and t["route"]==route+"__"+arm and t["view_id"]==vid,"K3 route/view")
    ref,q=t["slots"]
    check((vid,route,64) in locks["feature"] and row["support_view_ids"][0] in locks["ref"],
          "missing anchor")
    meta=dict(q["meta"])
    core=locks["idx"][vid,route,16]
    kind={"D":"dense","C":"tail","O":"offset"}[arm[0]]
    active=k1.policy(q["idx"],core,kind)["active"]
    expected=dict(arm=arm,scope="tail",core=core,active=active,source=arm[1])
    check(meta.pop("key_share",None)==expected,"K3 source or active keys")
    k1.layout(row,dict(t,slots=[ref,dict(q,meta=meta)]),route,64,"native64",locks)
    stable(locks["share"],(vid,route,arm),expected,"policy")


def jobs(root,dirs):
    expected={f"K3-{w}-{r}":(w,r) for w in k1.WEIGHTS for r in k1.ROUTES}
    init={(j["adapter"][3:],j["key_access"]):j["init"] for j in read(k1.CONFIG)["jobs"]}
    lineage={(j["label"].split("-")[1],j["mass_base"]):j["parents"] for j in read(k2.CONFIG)["jobs"]}
    source={}
    result=[]
    for d in dirs:
        label=k2.passed(root,d)
        check(label in expected,"unknown or duplicate K3 run")
        w,route=expected.pop(label)
        c=k1.protocol(root,d,w,64,route)
        check(c["action"]=="eval" and c["adapter"]=="k3_"+w and c["key_share"]==route
              and c["share_version"]=="share-v1"
              and c["routes"]==[route+"__"+a for a in MODES] and c["init"]==init[w,route]
              and set(lineage[w,route]+[Path(c["init"]).parent.name])<=set(c["parents"]) and not any(c.get(k) for k in BLOCKED),
              "K3 job mismatch")
        src=Path(c["source_dir"])
        snap=read(src/"sha256.json")
        for module in ("key_share","host","learn","worker"):
            key=f"lt/{module}.py"
            check(digest(src/key)==snap[key],"operator hash")
            stable(source,module,snap[key],"operator across K3 jobs")
        result.append((d,c,w,route))
    check(not expected,"incomplete K3 grid")
    return result,source


def collect(root,dirs):
    todo,source=jobs(root,dirs)
    panels,arms,locks,meta=k2.parents(root)
    meta["operator"]=source
    meta["parents_operator"]=k1.MODULES
    rows=sum(panels.values(),[])
    tok=Tokenizer.from_file(str(k1.fo.TOKENIZER))
    for d,c,w,r in todo:
        routes={c["adapter"]+"/"+s for s in c["routes"]}
        run=run_predictions(d,panels,1,routes,defaultdict(dict),
                            defaultdict(lambda:defaultdict(dict)),meta["files"])
        stable(locks["model"],w,{k:v for k,v in run["protocol"].items() if k!="k"},"K1 protocol")
        run["hashes"]["evidence.json"]=digest(d/"evidence.json")
        meta["runs"].append(dict(label=c["label"],**run))
        for a in MODES:
            arms[w,r,a]={}
        with gzip.open(d/"layouts.jsonl.gz") as layouts,(d/"pred.jsonl").open("rb") as pred:
            for row in rows:
                for a in MODES:
                    t=k1.rs.parse(next(layouts))
                    layout(row,t,r,a,locks)
                    for field in FIELDS:
                        p=k1.rs.parse(next(pred))
                        qid=row["questions"][field]["question_id"]
                        anchor=arms[w,r,"dense"][qid]
                        check(p["field"]==field and p["route"]==t["route"] and p["layout_id"]==t["id"]
                              and all(p[k]==anchor[k] for k in ("question_id","prompt_sha256","option_order",
                                  "target","length","support_view_ids","kq","kr","kextra"))
                              and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],
                              "K3 request drift")
                        arms[w,r,a][qid]=p
            check(not layouts.read() and not pred.read(),"extra K3 rows")
        print(c["label"],"passed",flush=True)
    return panels,arms,locks,meta


def contrasts(x):
    """All effects oriented as after minus before, from D towards C."""
    y=dict(zip(ARMS,np.moveaxis(x,-1,0),strict=True))
    dd,cc,cd,dc=(y[a] for a in MODES[:4])
    out={name:(y[a],y[b]) for name,(a,b) in PAIRS.items()}
    out.update(content=((dd+dc)/2,(cd+cc)/2),share=((dd+cd)/2,(dc+cc)/2),
               interaction=(cd-dd,cc-dc),drift=(y["tail"]-y["dense"],cc-dd),
               content_minus_share=(dc,cd))
    return out


def estimates(point,boot,keys,info,items=None):
    """Each draw covers both routes on exactly the same resampled products."""
    for route in (*k1.ROUTES,"wide_minus_div"):
        def view(arr):
            if route=="wide_minus_div":
                return arr[...,0,:]-arr[...,1,:]
            return arr[...,k1.ROUTES.index(route),:]
        samples=contrasts(view(boot))
        changes=contrasts(view(items)) if items is not None and route!="wide_minus_div" else {}
        for effect,(left,right) in contrasts(view(point)).items():
            lo,hi=np.percentile(samples[effect][1]-samples[effect][0],[2.5,97.5],axis=0)
            z=changes[effect][1]-changes[effect][0] if changes else None
            for i,name in enumerate(keys):
                yield dict(**info,route=route,metric=name,effect=effect,before=left[i],after=right[i],
                           delta=right[i]-left[i],lo=lo[i],hi=hi[i],reps=len(boot),
                           up=None if z is None else int((z[:,i]>0).sum()),
                           down=None if z is None else int((z[:,i]<0).sum()))


def effects(rows,by,draws,seed,info):
    def get(row,arm):
        m=k1.metrics(row,arm)
        m["all_fields"]=all(m[f+"_hit"] for f in FIELDS)
        return m
    data=[[get(r,by[route,a]) for route in k1.ROUTES for a in ARMS] for r in rows]
    shape=(len(k1.ROUTES),len(ARMS))

    def stats(x,keys,subset,ii,pairs=None):
        labels=[rows[i]["category"] for i in ii]
        reused=Counter(k for p in pairs for k in p) if pairs else None
        meta=dict(**info,subset=subset,n=len(reused) if reused else len(ii),pairs=len(pairs or []),
                  products=len(set(labels)),max_reuse=max(reused.values()) if reused else None)
        boot=k1.bootstrap(x.reshape(len(ii),-1),labels,draws,seed)
        check(boot is not None,"too few products")
        yield from estimates(x.mean(0).reshape(-1,*shape),boot.reshape(draws,-1,*shape),keys,
                             meta,x.reshape(len(ii),-1,*shape))
    for subset in ("all","visible","normal","invisible","tiny"):
        ii=[i for i,r in enumerate(rows) if subset in k1.slices(r)]
        if not ii:
            continue
        keys=sorted(set.intersection(*(set(data[i][0]) for i in ii)))
        x=np.asarray([[[v[k] for v in data[i]] for k in keys] for i in ii],float)
        yield from stats(x,keys,subset,ii)
    scores,alarm,hit=[np.array([[v[k] for v in obs] for obs in data],float)
                      for k in ("vis_score","vis_alarm","vis_hit")]
    for negative in ("normal","invisible","both"):
        ii=[i for i,r in enumerate(rows) if negative=="both" or r["visibility"] in ("visible",negative)]
        labels=[rows[i]["category"] for i in ii]
        pos=[rows[i]["visibility"]=="visible" for i in ii]
        meta=dict(**info,subset="visible_vs_"+negative,n=len(ii),pairs=sum(pos)*(len(ii)-sum(pos)),
                  products=len(set(labels)),max_reuse=None)
        point,boot=k1.auc_replicates(scores[ii],pos,labels,draws,seed)
        yield from estimates(point.reshape(1,*shape),boot.reshape(-1,1,*shape),["AUROC"],meta)
        gap,rep=k2.separation(np.stack([scores[ii],alarm[ii]],axis=1),pos,labels,draws,seed)
        yield from estimates(gap.reshape(2,*shape),rep.reshape(-1,2,*shape),["score_gap","alarm_gap"],meta)
        pairs=k2.matched(rows,negative)
        check(len({rows[i]["category"] for i,j in pairs})>=2,"insufficient matched support")
        i,j=np.array(pairs).T
        d=scores[i]-scores[j]
        x=np.stack([(d>0)+.5*(d==0),d,alarm[i]-alarm[j],hit[i]*hit[j],d==0],axis=1)
        yield from stats(x,["pair_auc","score_gap","alarm_gap","both_hit","pair_tie"],
                         "matched_"+negative,i,pairs)


def summarize(panels,arms,locks,draws,seed):
    tables=dict(effects=[],endpoints=[],policies=[])
    for panel,rows in {**panels,"pooled":sum(panels.values(),[])}.items():
        for route in k1.ROUTES:
            for a in MODES:
                obs=[locks["share"][r["view_id"],route,a] for r in rows]
                same=[len(set(v["active"])&set(v["core"])) for v in obs]
                tables["policies"].append(dict(panel=panel,route=route,arm=a,n=len(obs),
                    source=obs[0]["source"],scope="tail",keys=len(obs[0]["active"]),
                    overlap_mean=np.mean(same),overlap_min=min(same),overlap_max=max(same)))
        for w in k1.WEIGHTS:
            info=dict(train=w,panel=panel)
            by={(r,a):arms[w,r,a] for r in k1.ROUTES for a in ARMS}
            tables["effects"].extend(effects(rows,by,draws,seed,info))
            for r in k1.ROUTES:
                mapped=dict(native64=by[r,"dense"],dense=by[r,"DD"],native16=by[r,"tail"],both=by[r,"CC"])
                for rec in k1.endpoints(rows,mapped,dict(**info,route=r)):
                    name="DD_vs_dense" if rec.pop("mode")=="dense" else "CC_vs_tail"
                    rec.pop("native")
                    rec["changed_on_left_tie"]=rec.pop("first_changed_on_native_tie")
                    tables["endpoints"].append(dict(**rec,effect=name,left=REPLAY[name][0],right=REPLAY[name][1]))
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs=4,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    args=parser.parse_args()
    root=Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and args.bootstrap>0 and args.seed>=0 and
          args.out.resolve().parent==(root/"scores").resolve() and not args.out.exists(),
          "CPU and new score directory required")
    panels,arms,locks,meta=collect(root,args.runs)
    tables=summarize(panels,arms,locks,args.bootstrap,args.seed)
    replay=[r for r in tables["endpoints"] if r["subset"]=="all" and r["panel"]=="pooled"]
    modules=("key_share_audit","key_gain_audit","key_access_audit","control_score","score_io",
             "score","score_compare","reference_score","field_order","pixel_audit","resolution")
    meta.update(groups=384,bootstrap=args.bootstrap,seed=args.seed,command=sys.argv,cluster="category",
                source={m:digest(k1.EXP/"lt"/(m+".py")) for m in modules},
                parent_configs=dict(K1=k1.CONFIG_SHA,K2=k2.CONFIG_SHA),pairs=PAIRS,
                layouts=len(locks["share"])*len(k1.WEIGHTS),share_trace_audited=False,
                replay=dict(questions=sum(r["n"] for r in replay),changed=sum(r["first_changed"] for r in replay),
                            nonzero=sum(r["nonzero"] for r in replay),max_abs=float(max(r["max_abs"] for r in replay))))
    args.out.mkdir()
    k1.save(args.out,tables,meta)
    print(args.out,digest(args.out/"summary.json"),meta["replay"],flush=True)


if __name__=="__main__":
    main()
