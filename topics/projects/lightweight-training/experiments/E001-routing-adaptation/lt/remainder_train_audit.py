"""C5r. Compare matched train-by-deployment squares at 70+16 visual tokens."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import remainder_audit as b5
from .control_score import LOCK, digest, load_panels, model_lock, read, stable
from .score import bootstrap
from .score_compare import auc_replicates
from .score_io import NONE, check, unique_keys
from .swap_brief import receipt

EXP=Path(__file__).resolve().parents[1]
PLANS={"c5":"98948dd4bf139e79ba5d9d81fa00a8776b17f02d31d8a01f10d319f297ae979e",
       "c5-dev":"b144b650f1f610f34e402b18eaafe65a0e6672c99375738e23b24ea8eda84ecb",
       "c5s":"dd4eb63712a13278d43af65b8d4ea4b5e34c88b0c79a62adca212771941d9e8b",
       "c5r":"a2f50d507dc6d204ec646b1c4446602ef6d9a0ca231bd8fee341f104d74bb514"}
TUNE="05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"
HIST=("20261228T005111Z-gpu41-4838d697e7f64b1aba3457d1585d4fec",
      "20261228T005112Z-gpu41-152e3ca57d2f4263bebfa9160f9b20c0",
      "20261228T005112Z-gpu41-859ee79140be4f4daaa7610a8e1b940e",
      "20261228T005112Z-gpu41-7e16ac4b5edb4c13babf0e31406c0895",
      "20261228T005112Z-gpu41-56665fc97f69446394fcbc0dc6aa77ee",
      "20261228T005112Z-gpu41-2b16faa824484b8683307959b535dc76")
AUDIT="remainder-audit-20261228T010844Z-gpu41-d216694e-f4a0-42c0-861d-4a76ead12e6d"
AUDIT_SHA="70479f48fc5ee25237d5d1d9adfbcf1ccc759f79b020910c825a8907dfeae892"
MODES=("mlp","map")
DEPLOY=(*b5.HISTORY,*(f"rest_{a}_{t}" for a in b5.ACTIONS for t in ("value","peak")))


def squares():
    for action in b5.ACTIONS:
        key=b5.routes(action)
        base,v,p=key["base"],key["value"],key["peak"]
        yield action,"content",base,v
        yield action,"position_order",v,p
        yield action,"wide_value","wide",v
        yield action,"wide_peak","wide",p


def plans():
    jobs={}
    for stem,lock in PLANS.items():
        path=EXP/"configs"/(stem+".json")
        check(digest(path)==lock,"C5 grid changed")
        spec=read(path)
        for j in spec["jobs"]:
            if not j["label"].endswith("policy_image"):
                jobs[j["label"]]={**spec["common"],**j}
    return jobs


def operator(c):
    src=Path(c["source_dir"])
    check(digest(src/"sha256.json")==c["source_hash"],"source snapshot")
    files=read(src/"sha256.json")
    for name in ("learn","routes","routes_action","routes_remainder","evidence","host"):
        f=f"lt/{name}.py"
        check(digest(src/f)==files[f],"worker code")
    check(files["lt/routes_remainder.py"]==b5.OP,"remainder operator")


def verify_files(d,ledger,names):
    hashes={f:digest(d/f) for f in names}
    check(all(ledger[k]["sha256"]==h for k,h in hashes.items()),"changed evidence")
    return hashes


def training(root,d,mode,route,job,locks):
    c,ledger,info=receipt(d,"train")
    operator(c)
    hashes=verify_files(d,ledger,["result.json","stream.json","updates.jsonl","inputs.jsonl.gz",
                                  "stdout.log","step-00000.pt","step-00048.pt"])
    check(all(c[k]==v for k,v in job.items() if k!="parents") and c.get("epochs",1)==1
          and c.get("feature")==("map" if mode=="map" else None)
          and c["manifests"]=={str(root/"manifests/tune.jsonl"):TUNE}
          and c["slots"]==[0] and c["ref_k"]==c["taps"]==[16] and c["side"]==448
          and not any(c.get(k) for k in ("resume","auxiliary","menu","control","budgets","pool")),
          "training job mismatch")
    initial=Path(c["init"])
    check(initial.name=="step-00096.pt" and c["init_sha256"]==digest(initial),"A1 initialization")
    stable(locks,"A1",(c["init_sha256"],c["seed"],c["model_revision"],c["dataset_revision"]),"origin")
    result=read(d/"result.json")
    updates=[json.loads(s) for s in (d/"updates.jsonl").read_text().splitlines()]
    check(result["complete"] and result["initial_step"]==0 and result["step"]==result["total_steps"]==48
          and result["training_routes"]=={route:384} and result["teacher_calls"]==0
          and result["stream"]==hashes["stream.json"] and [v["step"] for v in updates]==list(range(1,49)),
          "steps, stream or routing")
    saves=[json.loads(s) for s in (d/"stdout.log").read_text().splitlines() if s.startswith('{"saved":')]
    for filename in ("step-00000.pt","step-00048.pt"):
        models={e["model"] for e in saves if e["saved"]==filename and e["sha256"]==hashes[filename]}
        check(len(models)==1,"checkpoint state")
        if filename=="step-00000.pt":
            stable(locks,mode,(models.pop(),result["trainable"],[u["lr"] for u in updates]),"initial model/schedule")
        else:
            check(models=={result["model_hash"]},"final model")
    return dict(**info,hashes=hashes,weights=result["model_hash"],mode=mode,route=route,
                init=c["init_sha256"],trainable=result["trainable"],source=c["source_hash"])


def jobs(root,paths):
    check(len(set(paths))==len(paths) and len(paths) in (14,20),"expected C5s and C5r-dev, optionally C5-dev")
    todo=list(paths)
    if len(paths)==14:
        todo.extend(root/"runs"/name for name in HIST)
    train,runs,labels,locks={},{},set(),{}
    plan=plans()
    for d in todo:
        check(d.parent==root/"runs","run path")
        c,ledger,info=receipt(d,"eval")
        operator(c)
        label=c["label"]
        old=label.startswith("C5-dev-")
        new=label.startswith("C5r-dev-")
        prefix="C5-dev-" if old else "C5r-dev-" if new else "C5s-"
        check(label.startswith(prefix) and label not in labels and old==(d.name in HIST),"job label")
        labels.add(label)
        mode,r=label[len(prefix):].split("-",1)
        check(mode in MODES and r in (DEPLOY[3:] if new else b5.HISTORY),"training route")
        if new:
            _,action,_=r.split("_")
            keys=b5.routes(action)
            check(c["routes"]==["wide",keys["base"],keys["value"],keys["peak"]]
                  and c["adapter"]=="c5r_"+mode+"_"+r,"C5r deployment")
        else:
            check(all(c[k]==v for k,v in plan[label].items() if k!="parents"),"C5 deployment")
        check(c["panels"]==list(b5.DEVS) and c["k"]==70 and c["ref_k"]==c["taps"]==[16] and
              c["fields"]==list(b5.FIELDS) and c["slots"]==[0] and c["side"]==448 and c.get("micro_eval",3)==3
              and c.get("feature")==("map" if mode=="map" else None) and c["arch"]=="m512"
              and (c["start"],c["stop"],c["stride"])==(0,None,1)
              and not any(c.get(k) for k in ("mass_base","spatial","pixel_mirror","route_k","pool","control"))
              and list(c["manifests"].items())==[(str(root/"manifests"/(p+".jsonl")),LOCK[p]) for p in b5.DEVS],
              "deployment protocol")
        hashes=verify_files(d,ledger,["result.json","layouts.jsonl.gz","pred.jsonl","panel-dev1.jsonl","panel-dev2.jsonl"])
        result=read(d/"result.json")
        check(result["complete"] and result["processed"]==384 and result["layouts"]==1536
              and result["predictions"]==4608 and (d/"pred.jsonl").read_bytes()==b"".join(
                  (d/f"panel-{p}.jsonl").read_bytes() for p in b5.DEVS),"prediction count or panel drift")
        model=model_lock(c,result)
        stable(locks,"host",{k:v for k,v in model.items() if k not in ("weights","init_sha256","feature")},"host")
        init=Path(c["init"])
        key=mode,r
        if key not in train:
            expected=plan[("C5r-" if new else "C5-")+mode+"-"+r]
            train[key]=training(root,init.parent,mode,r,expected,locks)
        tr=train[key]
        check(init.name=="step-00048.pt" and init.parent.name==tr["run"] in c["parents"]
              and model["init_sha256"]==tr["hashes"][init.name] and model["weights"]==tr["weights"],
              "deployment weights")
        runs[d]=(c,key,dict(**info,hashes=hashes,protocol=model,source=c["source_hash"]))
    check(len(train)==14 and len(runs)==20,"incomplete cross")
    return train,runs


def slot(lock,mode,name,slots,positions=None):
    ref,q=slots
    m=q["meta"]
    check(m["name"]==name and m["k"]==70 and ref["meta"]["name"]=="pool"
          and len(ref["idx"])==16 and len(q["idx"])==len(q["sources"])==70,"deployment name or cost")
    stable(lock,"ref",ref,"normal support")
    stable(lock,("raw",name),(q["idx"],q["sources"],q["feature_sha256"],positions),"ordered input")
    if mode=="map":
        check(m["evidence"]=="map" and m["control"]=="aligned" and
              all(len(bytes.fromhex(q[k]))==32 for k in ("extra_sha256","adapted_sha256")),"map")
        stable(lock,("map",name),q["extra_sha256"],"map input")
    else:
        check("extra_sha256" not in q and "adapted_sha256" not in q,"unexpected map")
    if name!="wide":
        stable(lock,("selection",name),(m["plan"],m["opened"],m["selected_wide"]),"selector")
    return q


def layout(block):
    for action in b5.ACTIONS:
        r=b5.routes(action)
        base,value,peak=[block[r[s]] for s in ("base","value","peak")]
        opened=base["meta"]["opened"]
        check(opened==[base["meta"]["plan"]["cells"][k] for k in ("primary",action)]
              and value["idx"]==base["idx"] and value["extra_sha256"]==base["extra_sha256"]
              and base["meta"]["selected_wide"]==value["meta"]["selected_wide"],"content intervention")
        raw=sorted(i for c in opened for i in b5.CELLS[c])
        check(len(set(raw))==8 and sum(len(g)==4 for g in base["sources"])==62
              and all(x["meta"]["opened"]==opened and x["meta"]["plan"]==base["meta"]["plan"]
                      and x["meta"]["protected"]==raw and x["sources"]==[[p] for p in x["meta"]["peaks"]]
                      for x in (value,peak)),"opened cells")
        for i,g,s in zip(value["idx"],base["sources"],value["sources"],strict=True):
            check(i==g[0] and s[0] in g and (g==[i] if i in raw else g==b5.CELLS[b5.cell(i)]),
                  "unmatched value donor")
        check(peak["idx"]==peak["meta"]["peaks"],"peak coordinates")
        b5.rerank(value,peak)
        def per_source(x):
            return sorted(zip(x["meta"]["peaks"],x["meta"]["selected_wide"],strict=True))
        check(per_source(value)==per_source(peak),"score assignment")


def tune(root,train):
    streams={key:read(root/"runs"/t["run"]/"stream.json") for key,t in train.items()}
    check(all(len(s)==384 for s in streams.values()),"stream length")
    groups=set()
    with ExitStack() as stack:
        files={key:stack.enter_context(gzip.open(root/"runs"/t["run"]/"inputs.jsonl.gz")) for key,t in train.items()}
        for i in range(384):
            lock,block={},{}
            for (mode,route),f in files.items():
                record=json.loads(next(f),object_pairs_hook=unique_keys)
                step=streams[mode,route][i]
                check(all(record[k]==v for k,v in step.items()) and record["step"]==i//8 and step["epoch"]==0
                      and step["i"]==i and step["route"]==route and step["k"]==70
                      and len(step["qids"])==3 and len(step["supports"])==1,"training order")
                stable(lock,"same",(step["view_id"],step["qids"],step["supports"],record["lengths"]),
                       "tune cohort")
                q=slot(lock,mode,route,record["slots"])
                if mode=="map":
                    block[route]=q
            groups.add(lock["same"][0])
            layout(block)
        check(len(groups)==384 and all(not f.read() for f in files.values()),"training coverage")


def baseline(root,stack):
    path=root/"scores"/AUDIT/"summary.json"
    check(digest(path)==AUDIT_SHA,"B5c audit digest")
    audit=read(path)
    check(audit["replay_exact"],"B5c overlap")
    refs=[]
    for rec in audit["runs"]:
        if rec["label"].startswith("B5c-e1_map-"):
            d=root/"runs"/rec["run"]
            check(rec["files"]["layouts.jsonl.gz"]==digest(d/"layouts.jsonl.gz")
                  and rec["config"]==digest(d/"config.json"),"B5c layouts")
            refs.append((read(d/"config.json")["routes"],stack.enter_context(gzip.open(d/"layouts.jsonl.gz"))))
    check(len(refs)==4,"B5c reference coverage")
    return refs


def base_row(refs,vid,lock):
    block={}
    for routes,f in refs:
        for route in routes:
            t=json.loads(next(f),object_pairs_hook=unique_keys)
            check(t["view_id"]==vid and t["route"]==route,"B5c identity")
            if route in DEPLOY:
                block[route]=slot(lock,"map",route,t["slots"],t["positions"])
    check(block.keys()==set(DEPLOY),"B5c routes")
    layout(block)


def observe(row,ps):
    x=b5.observe(row,ps)
    if row["visibility"]=="visible":
        unique=True
        for p in ps[1:]:
            concrete=[v for s,v in zip(p["option_order"],p["logits"]) if s!=NONE]
            unique &= concrete.count(max(concrete))==1
        x["untied"]=int(unique)
    return x


def collect(root,paths):
    train,runs=jobs(root,paths)
    tune(root,train)
    files=[]
    panels=load_panels(root/"manifests",b5.DEVS,1,files)
    token=digest(b5.TOKENIZER)
    check(token==read(root/"provenance/model.json")["files"][str(b5.TOKENIZER)][0],"tokenizer")
    tok=Tokenizer.from_file(str(b5.TOKENIZER))
    rows=[]
    with ExitStack() as stack:
        refs=baseline(root,stack)
        streams={d:(stack.enter_context(gzip.open(d/"layouts.jsonl.gz")),
                    stack.enter_context((d/"pred.jsonl").open("rb"))) for d in runs}
        for dev in b5.DEVS:
            for r in panels[dev]:
                lock,values={},{}
                base_row(refs,r["view_id"],lock)
                for d,(c,(mode,route),_) in runs.items():
                    results={}
                    b5.stream_row(r,len(rows),d,c,False,*streams[d],tok,results)
                    for (_,name,_),(t,ps) in results.items():
                        if name=="policy_image":
                            continue
                        slot(lock,mode,name,t["slots"],t["positions"])
                        key=(mode,route,name)
                        check(key not in values,"duplicate cell")
                        values[key]=observe(r,ps)
                check(len(values)==74,"deployment coverage")
                rows.append((dev,r,values))
        check(all(not f.read() for _,f in refs) and all(not f.read() for pair in streams.values() for f in pair),
              "extra requests or layouts")
    check(len({r["group_id"] for _,r,_ in rows})==384,"reused workpiece")
    return rows,dict(training=list(train.values()),evaluations=[p for c,k,p in runs.values()],
                     tokenizer=token,manifests=files,b5c=dict(directory=AUDIT,summary=AUDIT_SHA))


def components(x):
    """Last dimension holds XX, XY, YX, YY. First letter = training, second = deployment."""
    a,b,c,d=np.moveaxis(x,-1,0)
    return dict(xx=a,xy=b,yx=c,yy=d,deploy_x=b-a,deploy_y=d-c,train_x=c-a,train_y=d-b,
                interaction=(d-c)-(b-a),joint=d-a)


def summarize(center,samples,values=None):
    # [metric,cell], [draw,metric,cell], optionally [item,metric,cell].
    output=[{} for _ in center]
    for k,cols in components(center).items():
        reps=None if samples is None else components(samples)[k]
        bounds=np.percentile(reps,[2.5,97.5],axis=0) if reps is not None else [[None]*len(center)]*2
        for j,(p,lo,hi) in enumerate(zip(cols,*bounds,strict=True)):
            output[j][k]=p
            if k in ("xx","xy","yx","yy"):
                continue
            output[j].update({k+"_lo":lo,k+"_hi":hi})
            if values is not None and k in ("deploy_x","deploy_y","joint"):
                delta=components(values)[k][:,j]
                output[j].update({k+"_up":int((delta>0).sum()),k+"_down":int((delta<0).sum())})
    return output


def measurements(part,keys,subset,draws,seed):
    groups=[r["category"] for _,r,_ in part]
    def pack(metric):
        return np.array([[v[k][metric] for k in keys] for _,_,v in part],dtype=float)
    if subset.startswith("auc_"):
        label=[r["visibility"]=="visible" for _,r,_ in part]
        m,s=auc_replicates(pack("margin"),label,groups,draws,seed)
        yield "auroc",groups,summarize(m[None],None if s is None else s[:,None])[0]
        return
    names=["alarm","margin","type_gate","loc_gate"]
    if subset=="visible":
        names+=["singles","first_both","forced_both","strict_both","share_both","type_margin","loc_margin",
                "strict_type","strict_loc","untied"]
    matrix=np.stack([pack(k) for k in names],axis=1)
    samples=bootstrap(matrix.reshape(len(part),-1),groups,draws,seed)
    shaped=None if samples is None else samples.reshape(draws,len(names),4)
    for metric,stats in zip(names,summarize(matrix.mean(0),shaped,matrix),strict=True):
        yield metric,groups,stats
    if subset=="visible":
        clean=pack("untied").all(1)
        if clean.any():
            ids=np.asarray(groups)[clean].tolist()
            data=pack("strict_both")[clean]
            samples=bootstrap(data,ids,draws,seed)
            yield "joint_clean",ids,summarize(data.mean(0)[None],None if samples is None else
                                               samples[:,None],data[:,None])[0]


def tables(rows,draws,seed):
    for panel in (*b5.DEVS,"pooled"):
        group=[v for v in rows if v[0]==panel or panel=="pooled"]
        for subset in ("visible","normal","invisible","auc_both","auc_normal","auc_invisible"):
            if panel!="pooled" and subset in ("auc_normal","auc_invisible"):
                continue
            if subset.startswith("auc_"):
                part=[a for a in group if subset=="auc_both" or a[1]["visibility"] in ("visible",subset[4:])]
            else:
                part=[a for a in group if a[1]["visibility"]==subset]
            for mode in MODES:
                for action,effect,x,y in squares():
                    keys=[(mode,r,s) for r in (x,y) for s in (x,y)]
                    for metric,g,stats in measurements(part,keys,subset,draws,seed):
                        yield dict(panel=panel,update=mode,action=action,effect=effect,x=x,y=y,
                                   subset=subset,metric=metric,n=len(g),products=len(set(g)),**stats)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs="+",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a=cli.parse_args(argv)
    root=Path(os.environ["LT_ROOT"]).resolve()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4
          and a.bootstrap>0 and a.seed>=0,"CPU only with <=4 cores")
    check(a.out.parent.resolve()==root/"scores" and not a.out.exists(),"new output under scores/")
    rows,meta=collect(root,a.runs)
    report=list(tables(rows,a.bootstrap,a.seed))
    a.out.mkdir()
    path=a.out/"squares.csv"
    with path.open("x",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in report for k in r)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    summary=dict(**meta,plans=PLANS,outputs={path.name:digest(path)},groups=len(rows),
                 seed=a.seed,bootstrap=a.bootstrap,numpy=np.__version__,python=sys.version,
                 code={k:digest(EXP/"lt"/(k+".py")) for k in ("remainder_train_audit","remainder_audit",
                       "action_ceiling","swap_brief","field_order","control_score","score_io","score_compare","score")},
                 command=[sys.executable,"-m","lt.remainder_train_audit",*(sys.argv[1:] if argv is None else argv)])
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(a.out,digest(a.out/"summary.json"))


if __name__=="__main__":
    main()
