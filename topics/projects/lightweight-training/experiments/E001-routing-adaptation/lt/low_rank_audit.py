"""A2. Does lowering the inspection budget affect ranking within the same camera and product?"""
import argparse
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from .control_score import LOCK, digest, load_panels, read, semantic, stable
from .score import bootstrap
from .score_compare import auc_replicates
from .score_io import FIELDS, check, load_predictions, unique_keys
from .swap_brief import receipt

EXP=Path(__file__).resolve().parents[1]
DEVS={"dev1":"20261228T012054Z-gpu41-0036726b4cc9401cb103ef65d6b04c3b",
      "dev2":"20261228T012106Z-gpu41-8aedf15045d34b308cb4ca3459c91d61"}
PLANS={"a2-low":"57e14308aba79b26087f9b7157b9fd3d1d568b6fbad5516dbeb395b7d81d436f",
       "a2-curve":"7437c792d4398ba5329edc73f04a880a8aadb825cfcedbbd906e30c87f4e7171",
       "a2-cross":"678caf480bc7a87add7fc0f65455e78821848a97c7ccd935314e86209ea368aa"}
MODELS=("wide-384","wide16-384","div-384","full-384","original-96","original-192","original-384","stratified-384")
CELLS=(("wide",16),("wide",64),("div",16),("div",64))
COLUMNS=("wide16","wide64","div16","div64","wide_shift","div_shift","interaction")


def verify(d,ledger,files):
    hashes={f:digest(d/f) for f in files}
    check(all(ledger[f]["sha256"]==h for f,h in hashes.items()),"evidence changed")
    return hashes


def score_runs(root):
    shared,prior,inputs,proofs={}, {}, {}, []
    for n,(panel,sid) in enumerate(DEVS.items(),1):
        d=root/"runs"/sid
        c,ledger,info=receipt(d,"score")
        check(c["label"]==f"S{n}-A2savings" and c["panels"]==[panel] and len(set(c["parents"]))==16,
              "unexpected registered score")
        stable(shared,"parents",c["parents"],"scoring parents")
        hashes=verify(d,ledger,["score/summary.json","score/arm.csv"])
        summary=read(d/"score/summary.json")
        check(summary["outputs"]["arm.csv"]==hashes["score/arm.csv"] and
              summary["panel"]["groups"]==192 and summary["panel"]["shot"]==1,"score coverage")
        for f in summary["files"]:
            inputs[f["path"]]=f["sha256"]
        with (d/"score/arm.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["metric"]=="auroc" and row["route"] in ("wide","div"):
                    key=panel,row["adapter"],row["route"],row["subset"]
                    check(key not in prior,"duplicate prior score")
                    prior[key]=float(row["value"])
        proofs.append(dict(**info,hashes=hashes))
    return shared["parents"],prior,inputs,proofs


def collect(root):
    plans={}
    for name,h in PLANS.items():
        path=EXP/"configs"/(name+".json")
        check(digest(path)==h,"A2 plan")
        spec=read(path)
        for j in spec["jobs"]:
            if j["label"].split("-",2)[-1] in MODELS:
                plans[j["label"]]={**spec["common"],**j}
    parents,prior,inputs,proofs=score_runs(root)
    files=[]
    panels=load_panels(root/"manifests",DEVS,1,files)
    rows=[]
    templates={}
    for panel in DEVS:
        check(inputs[str(root/"manifests"/(panel+".jsonl"))]==LOCK[panel],"score panel lock")
        for r in panels[panel]:
            q=r["questions"]["vis"]
            stable(templates,q["option_ids"]["A"],q["prompt"],"literal visibility prompt")
            rows.append(dict(r,panel=panel,yes="A" if q["option_ids"]["A"]=="Yes" else "B"))
    check(len({r["group_id"] for r in rows})==384 and set(templates)=={"Yes","No"},"panel identities")
    questions={r["questions"][f]["question_id"]:(r,f,r["questions"][f]) for r in rows for f in FIELDS}
    shared,raw,adapters={}, {}, {}
    score=np.empty((len(rows),len(MODELS),4))
    alarm=np.empty_like(score)
    for run in parents:
        d=root/"runs"/run
        c,ledger,info=receipt(d,"eval")
        label=c["label"]
        job=plans.pop(label)
        model=label.split("-",2)[2]
        ad,k=c["adapter"],c["k"]
        check(all(c[key]==v for key,v in job.items()) and c["side"]==448 and c["slots"]==[0]
              and c["taps"]==c["ref_k"]==[16] and c["fields"]==list(FIELDS)
              and list(c["manifests"].items())==[(str(root/"manifests"/(p+".jsonl")),LOCK[p]) for p in DEVS]
              and (c["start"],c["stop"],c["stride"])==(0,None,1) and not c.get("feature")
              and not any(c.get(key) for key in ("mass_base","bridge","spatial","scan_order","pixel_mirror")),
              "incompatible experiment")
        hashes=verify(d,ledger,["request.json","result.json","pred.jsonl","layouts.jsonl.gz",
                                 "panel-dev1.jsonl","panel-dev2.jsonl"])
        result=read(d/"result.json")
        check(read(d/"request.json")["config_sha256"]==info["config"] and result["complete"]
              and result["predictions"]==384*4*len(c["routes"]) and result["processed"]==384
              and result["layouts"]==384*len(c["routes"]),"request or source coverage")
        check((d/"pred.jsonl").read_bytes()==b"".join((d/f"panel-{p}.jsonl").read_bytes() for p in DEVS)
              and all(inputs[str(d/f"panel-{p}.jsonl")]==hashes[f"panel-{p}.jsonl"] for p in DEVS),
              "different scored predictions")
        stable(shared,model,(c["init"],c["init_sha256"],result["weights"]),"paired checkpoint")
        stable(shared,"host",[c[key] for key in ("model_revision","dataset_revision","attention","precision",
                                                 "env_hash","seed")],"shared host")
        adapters[model,k]=ad
        predictions=load_predictions([d/"pred.jsonl"],questions,files)
        check(set(predictions)=={(ad,t) for t in c["routes"]},"route coverage")
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for i,r in enumerate(rows):
                q=r["questions"]["vis"]
                for j,name in enumerate(c["routes"]):
                    t=json.loads(next(stream),object_pairs_hook=unique_keys)
                    if name not in ("wide","div"):
                        continue
                    p=predictions[ad,name][q["question_id"]]
                    ref,slot=t["slots"]
                    check(t["view_id"]==r["view_id"] and t["route"]==name and p["run_id"]==run
                          and t["id"]==p["layout_id"]==i*len(c["routes"])+j
                          and p["object_id"]==r["object_id"] and len(t["positions"])==4
                          and (p["kq"],p["kr"],p["kextra"])==(k,[16],0)
                          and p["option_order"]==[q["option_ids"][l] for l in q["letters"]]
                          and p["pred"] in q["letters"]
                          and p["logits"][q["letters"].index(p["pred"])]==max(p["logits"]),"record mismatch")
                    idx=slot["idx"]
                    check(slot["meta"]["name"]==name and ref["meta"]["name"]=="pool" and
                          idx==sorted(set(idx)) and 0<=min(idx)<=max(idx)<256 and len(idx)==k and
                          slot["sources"]==[[x] for x in idx] and len(ref["idx"])==16,"layout mismatch")
                    stable(shared,r["support_view_ids"][0],ref,"support")
                    stable(raw,(name,k,i),slot,"same visual input")
                    stable(shared,(i,k),p["length"],"length")
                    stable(shared,(name,k,i),t["positions"][0],"M-RoPE")
                    stable(shared,("token",p["pred"]),p["first_id"],"choice token")
                    answer,margin=semantic(q,p)
                    cell=i,MODELS.index(model),CELLS.index((name,k))
                    score[cell],alarm[cell]=margin,answer=="Yes"
            check(not stream.read(),"extra layout")
        proofs.append(dict(**info,hashes=hashes,adapter=ad,kq=k,checkpoint=c["init_sha256"],
                           weights=result["weights"],source=c["source_hash"]))
    check(not plans and len(adapters)==16,"incomplete budget grid")
    nested={name:sum(set(raw[name,16,i]["idx"])<=set(raw[name,64,i]["idx"]) for i in range(384))
            for name in ("wide","div")}
    return rows,score,alarm,prior,adapters,dict(files=files,runs=proofs,templates=templates,nested=nested)


def effects(x):
    a,b,c,d=np.moveaxis(x,-1,0)
    return np.stack([a,b,c,d,a-b,c-d,(a-b)-(c-d)],axis=-1)


def rank(x):
    return (x>0)+.5*(x==0)


def subsets(rows,p,n,pooled):
    i,j=np.meshgrid(p,n,indexing="ij")
    def same(k):
        labels=np.asarray([r[k] for r in rows])
        return labels[i]==labels[j]
    cell=same("category") & same("camera")
    ref=np.asarray([r["support_view_ids"][0] for r in rows])
    check(np.all(ref[i[cell]]==ref[j[cell]]),"different reference")
    fixed=cell & same("yes")
    yes=np.asarray([r["yes"] for r in rows])
    masks=dict(cell=cell,fixed=fixed,yes_A=fixed&(yes[i]=="A"),yes_B=fixed&(yes[i]=="B"),
               different=cell&~same("yes"))
    if pooled:
        masks.update(within=cell&same("panel"),cross=cell&~same("panel"))
    for tag,mask in masks.items():
        yield tag,i[mask],j[mask]


def summarized(info,center,reps):
    means=effects(center.reshape(-1,4))
    n=0 if reps is None else len(reps)
    if n:
        draws=effects(reps.reshape(n,-1,4))
        bounds=np.percentile(draws,[2.5,97.5],axis=0)
    for j,model in enumerate(MODELS):
        r=dict(**info,model=model,valid=n,**dict(zip(COLUMNS,means[j])))
        for k in (4,5,6):
            r[COLUMNS[k]+"_lo"]=None if not n else bounds[0,j,k]
            r[COLUMNS[k]+"_hi"]=None if not n else bounds[1,j,k]
        yield r


def means(data,labels,count,seed):
    values=data.reshape(len(data),-1)
    return values.mean(0),bootstrap(values,labels,count,seed)


def compare(rows,score,alarm,prior,adapters,count,seed):
    report=dict(views=[],coverage=[],estimates=[])
    products=np.array([r["category"] for r in rows])
    for i,r in enumerate(rows):
        for j,model in enumerate(MODELS):
            report["views"].append(dict(model=model,panel=r["panel"],group=r["group_id"],product=products[i],
                camera=r["camera"],support=r["support_view_ids"][0],visibility=r["visibility"],yes=r["yes"],
                **dict(zip(COLUMNS,effects(score[i,j]))),
                **{"alarm_"+k:int(v) for k,v in zip(COLUMNS[:4],alarm[i,j])}))
    verified=0
    for panel in (*DEVS,"pooled"):
        def select(state):
            return np.array([i for i,r in enumerate(rows) if (panel=="pooled" or r["panel"]==panel) and
                (r["visibility"]==state or state=="both" and r["visibility"]!="visible")])
        p=select("visible")
        for state in ("visible","normal","invisible","both"):
            n=select(state)
            meta=dict(panel=panel,state=state,scope="image",n=len(n),products=len(set(products[n])))
            for metric,data in (("margin",score),("alarm",alarm)):
                report["estimates"].extend(summarized(dict(**meta,metric=metric),
                                          *means(data[n],products[n],count,seed)))
            if state=="visible":
                continue
            ix=np.r_[p,n]
            positive=np.arange(len(ix))<len(p)
            center,reps=auc_replicates(score[ix].reshape(len(ix),-1),positive,products[ix],count,seed)
            unrestricted=dict(panel=panel,state=state,scope="all",metric="auc",n=len(p)*len(n),
                              products=len(set(products[ix])))
            report["estimates"].extend(summarized(unrestricted,center,reps))
            if panel!="pooled":
                for j,model in enumerate(MODELS):
                    for t,(route,k) in enumerate(CELLS):
                        ref=prior[panel,adapters[model,k],route,"visible_vs_"+state]
                        check(abs(ref-center[j*4+t])<1e-12,"AUROC disagrees with registered score")
                        verified+=1
            for scope,i,j in subsets(rows,p,n,panel=="pooled"):
                labels=products[i]
                meta=dict(panel=panel,state=state,scope=scope,n=len(i),products=len(set(labels)))
                report["coverage"].append(dict(**meta,positive=len(set(i)),negative=len(set(j)),
                   cells=len({(products[h],rows[h]["camera"]) for h in i}),
                   max_degree=max(Counter(np.r_[i,j]).values(),default=0)))
                if not len(i):
                    continue
                gap=score[i]-score[j]
                auc,draws=means(rank(gap),labels,count,seed)
                report["estimates"].extend(summarized(dict(**meta,metric="auc"),auc,draws))
                for metric,values in (("gap",gap),("positive",score[i]),("negative",score[j])):
                    report["estimates"].extend(summarized(dict(**meta,metric=metric),
                                              *means(values,labels,count,seed)))
                if scope in ("cell","fixed"):
                    # Same endpoint weights, but freely re-pair the positive and negative views.
                    items=np.r_[i,j]
                    m,b=auc_replicates(score[items].reshape(len(items),-1),np.arange(len(items))<len(i),
                                       products[items],count,seed)
                    report["estimates"].extend(summarized(dict(**meta,metric="remix"),m,b))
                    check((draws is None)==(b is None),"cluster draw mismatch")
                    report["estimates"].extend(summarized(dict(**meta,metric="cell_minus_remix"),
                                              auc-m,None if b is None else draws-b))
    check(verified==len(prior)==192,"missing prior AUROC")
    return report


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    args=cli.parse_args(argv)
    root=Path(os.environ["LT_ROOT"]).resolve()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4 and
          args.seed>=0 and args.bootstrap>0,"CPU-only, at most four cores")
    check(args.out.parent.resolve()==root/"scores" and not args.out.exists()
          and args.out.name.startswith("low-rank-audit-"),"new audit output")
    rows,z,alarm,prior,adapters,proofs=collect(root)
    report=compare(rows,z,alarm,prior,adapters,args.bootstrap,args.seed)
    args.out.mkdir()
    hashes={}
    for name,table in report.items():
        path=args.out/(name+".csv")
        with path.open("x",newline="") as stream:
            w=csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        hashes[path.name]=digest(path)
    summary=dict(**proofs,plans=PLANS,outputs=hashes,validated_auc=len(prior),seed=args.seed,
                 bootstrap=args.bootstrap,numpy=np.__version__,python=sys.version,
                 code={m:digest(EXP/"lt"/(m+".py")) for m in ("low_rank_audit","swap_brief","score",
                       "score_compare","score_io","control_score")},
                 command=[sys.executable,"-m","lt.low_rank_audit",*(sys.argv[1:] if argv is None else argv)])
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
