"""W3. Freeze the 384 training gaps, then audit changes to one local coefficient."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from . import reliability_cross as x, reliability_audit as w
from .control_score import digest,read,stable
from .score_io import check,unique_keys

ROOT=Path(os.environ["LT_ROOT"])
EXP=w.EXP
W2X="reliability-cross-20261228T045524Z-gpu41-c6627b00-bfc9-41f6-8074-0b13a4b0cf8c"
RECEIPT="124093d04ffc73696c214162bd2eca553ca2627147ef8d0ca33abe6fd1c117a2"
VERSION="w3-1"
MODES=("mean","reverse")
PLAN=EXP/"configs/w3.json"
STATS=EXP/"configs/w3-stats.json"
TRAIN=("unit","gap")


def anchored():
    f=ROOT/"scores"/W2X/"summary.json"
    check(digest(f)==RECEIPT and digest(x.CONFIG)==x.PLAN_SHA,"W2x receipt")
    info=read(f)
    check(info["recipe"]==x.PLAN_SHA and info["history_sha256"]==x.ANCHOR,"W2x parent")
    return info


def training_distribution(k,entry,rows):
    """Only the recorded image-side gap is used; no CE, answer or evaluation inputs."""
    d=ROOT/"runs"/entry["run"]
    c,ledger,e=w.receipt(d,"train")
    t=c["w2"]["mode"]
    name="inputs.jsonl.gz"
    h=digest(d/name)
    check(t in TRAIN and entry["label"]==c["label"]==f"W2-{k}-{t}" and c["k"]==k
          and all(entry[f]==v for f,v in e.items()) and c["init_sha256"]==w.A2
          and c["panels"]==["tune"] and c["manifests"]=={str(ROOT/"manifests/tune.jsonl"):w.TUNE}
          and ledger[name]["sha256"]==entry["hashes"][name]==h
          and digest(d/"step-00048.pt")==ledger["step-00048.pt"]["sha256"]==entry["hashes"]["step-00048.pt"],
          "training anchors")
    slots=[]
    with gzip.open(d/name) as f:
        for i,(line,vid) in enumerate(zip(f,rows,strict=True)):
            event=json.loads(line,object_pairs_hook=unique_keys)
            check(event["i"]==i and event["step"]==i//8 and event["epoch"]==0 and event["k"]==k
                  and event["route"]=="wide" and event["view_id"]==vid,"tune exposure")
            slots.append(event["slots"][-1])
    w.verify_signals(slots,t,k,True)
    return [s["meta"]["w2"]["gap"] for s in slots],dict(run=d.name,sha256=h)


def calibration(info):
    manifest=ROOT/"manifests/tune.jsonl"
    check(digest(manifest)==w.TUNE,"tune identity")
    ids=[json.loads(line)["view_id"] for line in manifest.read_bytes().splitlines()]
    check(len(ids)==len(set(ids))==384,"unique tune images")
    records={e["label"]:e for e in info["training"]}
    stats={}
    for k in (16,64):
        values,refs={},{}
        for t in TRAIN:
            values[t],refs[t]=training_distribution(k,records[f"W2-{k}-{t}"],ids)
        check(values["unit"]==values["gap"],"different calibration scores")
        sample=values["gap"]
        stats[str(k)]=dict(mean=math.fsum(sample)/len(sample),n=len(sample),ordered=sorted(sample),inputs=refs,
                           raw_sha256=sha256(np.asarray(sample,dtype="<f8").tobytes()).hexdigest())
    return dict(version=VERSION,tune=w.TUNE,by_k=stats)


def recipe(info,stats,signature):
    w2=read(x.CONFIG)
    anchors={(r["k"],r["train"]):r["receipt"]["run"] for r in info["runs"] if r["deploy"]=="gap"}
    parent={r["label"]:r["run"] for r in info["training"]}
    jobs=[]
    for k in (16,64):
        source,=[j for j in w2["jobs"] if j["label"]==f"W2x-{k}-unit-gap"]
        for t in TRAIN:
            init=ROOT/"runs"/parent[f"W2-{k}-{t}"]/"step-00048.pt"
            for mode in MODES:
                config=dict(version=VERSION,mode=mode,k=k,n=384,stats_sha256=signature,
                            train_sha256=stats["by_k"][str(k)]["raw_sha256"],mean=stats["by_k"][str(k)]["mean"])
                jobs.append(dict(source,init=str(init),adapter=f"w3_{k}_{t}_{mode}",label=f"W3-{k}-{t}-{mode}",
                                 uniform_gate=config,parents=[anchors[k,t]]))
    return dict(batch="W3",common=w2["common"],jobs=jobs)


def serialize(obj):
    return (json.dumps(obj,indent=2,sort_keys=True)+"\n").encode()


def build(write=False):
    info=anchored()
    stats=calibration(info)
    payload=serialize(stats)
    jobs=recipe(info,stats,sha256(payload).hexdigest())
    for file,data in ((STATS,payload),(PLAN,serialize(jobs))):
        if write and not file.exists():
            with file.open("xb") as f:
                f.write(data)
        check(file.read_bytes()==data,"calibration or configuration drift")
    return jobs,stats

PLAN_SHA="b6d3a3510d34930559c60a7b1a75a5e180951d1dfa62a337f622f69f5e276f3e"
CODE="df93a48e053008d5643f937985e2a5211454f07699ca8221ebb9fa2e2a4dcff5"
DEPLOY=("unit","gap","off","mean","reverse")
CELLS=tuple((t,d) for t in TRAIN for d in DEPLOY)
SYMBOL=dict(unit="U",gap="G",off="O",mean="M",reverse="R")
NAMES=tuple(SYMBOL[t]+SYMBOL[d] for t,d in CELLS)
DIRECT={f"{t}_{a}_minus_{b}":((t,b),(t,a)) for t in TRAIN
        for a,b in (("gap","mean"),("gap","reverse"),("reverse","mean"),("mean","unit"),
                    ("gap","unit"),("mean","off"))}
INTERACTIONS={key:("unit_"+key,"gap_"+key) for key in ("gap_minus_mean","gap_minus_reverse")}


def reverse(s,g):
    """Independent NumPy midrank implementation. Indices represent probability centers."""
    left=np.count_nonzero(s<g)
    right=np.count_nonzero(s<=g)
    return float(np.interp(len(s)-(left+right)*.5,np.arange(len(s))+.5,s))


def clean_slot(q,old,cfg,s):
    meta=q["meta"]
    ref=old["meta"]["w2"]
    policy=cfg["uniform_gate"]
    applied=policy["mean"] if policy["mode"]=="mean" else reverse(s,ref["gap"])
    check(meta==dict(old["meta"],uniform_gate=policy,w2=dict(ref,applied=applied)),
          "gate, scores, provenance or preference changed")
    variable={"meta","extra_sha256","signal_sha256","adapted_sha256"}
    check(set(q)==set(old) and all(q[key]==old[key] for key in set(old)-variable)
          and all(len(bytes.fromhex(q[name]))==32 for name in variable-{"meta"})
          and q["signal_sha256"]==w.follow.signal_hash(q["idx"],meta["preference"],applied),
          "map, geometry, query or signal")
    same=q["signal_sha256"]==old["signal_sha256"]
    check(same==(q["extra_sha256"]==old["extra_sha256"])
          and (not same or q["adapted_sha256"]==old["adapted_sha256"]),"gate replacement did not propagate")
    return float(np.float32(applied))


def grid(dirs,jobs):
    records={}
    for d in dirs:
        check(d==ROOT/"runs"/d.name and not d.is_symlink(),"untrusted W3 path")
        card=read(EXP/"results/runs"/(d.name+".json"))
        name=card["label"]
        check(card["status"]=="passed" and card["action"]=="eval" and card["artifact_uri"]==str(d)
              and card["acceptance"]["complete"] and card["acceptance"]["rc"]==0
              and name in jobs and name not in records,"unregistered or duplicate W3")
        records[name]=d
    check(records.keys()==jobs.keys(),"missing W3 deployments")
    return records


def verify_job(path,proposal,anchor):
    from .network_rank import definitions
    from .reliability_gate import validate
    c,ledger,ev=w.receipt(path,"eval")
    old=read(ROOT/"runs"/anchor["receipt"]["run"]/"config.json")
    check(c["label"]==ev["label"]==proposal["label"] and all(c[key]==v for key,v in proposal.items()
          if key!="parents") and c["parents"]==[anchor["receipt"]["run"],Path(c["init"]).parent.name],
          "W3 parents or spec")
    remove=dict(c)
    remove.pop("uniform_gate")
    x.scope(remove,None,old,None,"gap")
    validate(c,"wide",c["k"])
    src=Path(c["source_dir"])
    source=read(src/"sha256.json")
    check(digest(src/"sha256.json")==c["source_hash"] and definitions(c,True)==definitions(old,True)
          and digest(src/"lt/learn.py")==source["lt/learn.py"],"host, adapter or launch code")
    for name in ("configs/w3.json","configs/w3-stats.json","lt/uniform_gate.py","lt/reliability_gate.py",
                 "lt/evidence.py","lt/host.py","lt/spatial_readout.py","lt/spatial_reliability.py",
                 "lt/quadrant_signal.py"):
        check(source[name]==digest(src/name)==digest(EXP/name),"snapshot drift "+name)
    result=read(path/"result.json")
    check(result["complete"] and result["cache_hits"]==768 and result["cache_writes"]==0
          and result["processed"]==384 and result["weights"]==anchor["record"]["protocol"]["weights"],
          "cache or deployment identity")
    return c,ledger,ev,source["lt/learn.py"]


def load(dirs):
    from tokenizers import Tokenizer
    plan,stats=build()
    check(digest(PLAN)==PLAN_SHA and digest(EXP/"lt/uniform_gate.py")==CODE,"W3 implementation")
    jobs={j["label"]:dict(plan["common"],**j) for j in plan["jobs"]}
    paths=grid(dirs,jobs)
    history=anchored()
    historical=[ROOT/"runs"/e["receipt"]["run"] for e in history["runs"]
                if e["receipt"]["label"].startswith("W2x-")]
    samples,prior=x.load(ROOT,historical)
    check(len(samples)==768 and prior["runs"]==history["runs"] and prior["training"]==history["training"],
          "W2x replay changed")
    refs={(r["k"],r["train"]):r for r in history["runs"] if r["deploy"]=="gap"}
    records={(v["k"],v["group"]):v for v in samples}
    check(len(records)==768,"W2x sample identity")
    files=[]
    panels=w.load_panels(ROOT/"manifests",("dev1","dev2"),1,files)
    rows=sum(panels.values(),[])
    tok=Tokenizer.from_file(str(w.fo.TOKENIZER))
    locks=defaultdict(lambda:defaultdict(dict))
    preds=defaultdict(dict)
    runs=[]
    fixed={}
    for (k,t),anchor in refs.items():
        d=ROOT/"runs"/anchor["receipt"]["run"]
        arm=read(d/"config.json")["adapter"]+"/wide"
        # Pin the entire UG/GG trace, not only its previously reported aggregates.
        check(w.fo.collect(d,panels,1,tok,locks[k],preds,files)==anchor["record"],"gap endpoint drift")
        for r in rows:
            old=locks[k]["image"][arm,r["view_id"]][0]
            v=records[k,r["group_id"]]
            v["gates"]={"gap":v["g"],"unit":1.,"off":0.}
            stable(fixed,(k,v["group"],"base"),old["meta"]["w2"],"UG/GG coefficient")
            a=w.follow.answer(r,preds[arm])
            check(x.outcome(v,a,r,preds[arm])==v["answers"][t,"gap"] and
                  float(np.float32(old["meta"]["w2"]["gap"]))==v["g"],"UG/GG response")
    for label,job in jobs.items():
        path=paths[label]
        _,raw,t,mode=label.split("-")
        k=int(raw)
        anchor=refs[k,t]
        c,ledger,ev,h=verify_job(path,job,anchor)
        run=w.fo.collect(path,panels,1,tok,locks[k],preds,files)
        check(run["protocol"]==anchor["record"]["protocol"] and run["batches"]==[4]
              and all(ledger[f]["sha256"]==z for f,z in run["hashes"].items()),"B4 deployment drift")
        old_arm=read(ROOT/"runs"/anchor["receipt"]["run"]/"config.json")["adapter"]+"/wide"
        arm=c["adapter"]+"/wide"
        s=np.asarray(stats["by_k"][raw]["ordered"])
        for r in rows:
            v=records[k,r["group_id"]]
            old=locks[k]["image"][old_arm,r["view_id"]][0]
            q=locks[k]["image"][arm,r["view_id"]][0]
            value=clean_slot(q,old,c,s)
            stable(v["gates"],mode,value,"different gains across training")
            stable(fixed,(k,v["group"],mode),q["extra_sha256"],"changed cross-weight input")
            stable(fixed,(k,v["group"],t,q["extra_sha256"]),q["adapted_sha256"],"nondeterministic update")
            v["adapted"][t,mode]=q["adapted_sha256"]
            v["answers"][t,mode]=x.outcome(v,w.follow.answer(r,preds[arm]),r,preds[arm])
        runs.append(dict(k=k,train=t,deploy=mode,receipt=ev,record=run,learn=h))
        print(label,"verified",flush=True)
    check(all(set(v["answers"])==set(CELLS)==set(v["adapted"]) for v in samples),"missing cell")
    return samples,dict(files=files,runs=runs,prior=prior,history=W2X,history_sha256=RECEIPT,
                        recipe=PLAN_SHA,stats=digest(STATS),operator=CODE)

def subsets(samples):
    cells=defaultdict(list)
    for v in samples:
        k=v["k"]
        cells[k,"all"].append(v)
        cells[k,v["subset"]].append(v)
        if v["truth"]>=0 and not v["tie"]:
            cells[k,"old_true" if v["truth"]==v["cue"] else "old_wrong"].append(v)
    return cells


def direct(values):
    out={name:(values[a],values[b]) for name,(a,b) in DIRECT.items()}
    diffs={name:y-x for name,(x,y) in out.items()}
    out.update({name+"_interaction":(diffs[a],diffs[b]) for name,(a,b) in INTERACTIONS.items()})
    return out


def distribution(data,k,sub):
    def describe(a):
        return np.quantile(a,[.05,.5,.95])
    g=np.asarray([v["gates"]["gap"] for v in data])
    for mode in ("gap","mean","reverse"):
        y=np.asarray([v["gates"][mode] for v in data])
        check(np.isfinite(y).all() and 0<=y.min()<=y.max()<=1,"unsafe coefficient")
        p,q,r=describe(y)
        yield dict(k=k,subset=sub,mode=mode,n=len(y),mean=y.mean(),sd=y.std(),q05=p,median=q,q95=r,
                   unique=len(np.unique(y)),mean_minus_gap=(y-g).mean(),
                   mean_abs_shift=np.abs(y-g).mean(),wasserstein_gap=np.abs(np.sort(y)-np.sort(g)).mean(),
                   unchanged=int((y==g).sum()))


def partition(data,key,t,left,right):
    """For right-minus-left, separate changes of mean, assignment and line residual."""
    u,o,a,b=[np.array([v["answers"][t,s][key] for v in data],float) for s in ("unit","off",left,right)]
    d=np.array([v["gates"][right]-v["gates"][left] for v in data])
    z=u-o
    return np.column_stack((d,z,d*z,b-a))


def parts(x):
    gain,response,linear,observed=np.moveaxis(x,-1,0)
    return dict(mean_shift=gain*response,assignment=linear-gain*response,
                residual=observed-linear,observed=observed)


def summarize(samples,draws,seed):
    tables=dict(levels=[],effects=[],primary=[],gates=[],transitions=[],line=[],adapted=[])
    for (k,sub),data in sorted(subsets(samples).items()):
        tables["gates"].extend(distribution(data,k,sub))
        for name,(a,b) in DIRECT.items():
            tables["adapted"].append(dict(k=k,subset=sub,contrast=name,n=len(data),
                unchanged=sum(v["adapted"][a]==v["adapted"][b] for v in data)))
        for key in sorted(set().union(*(v["answers"][CELLS[0]] for v in data))):
            if key.endswith("_state") or (sub=="all" and key not in ("singles","yes","named","vis_score",
                                                                      "vs_blank","tied")):
                continue
            eligible=[v for v in data if key in v["answers"][CELLS[0]]]
            products=[v["product"] for v in eligible]
            matrix=np.array([[v["answers"][c][key] for c in CELLS] for v in eligible],float)
            info=dict(k=k,subset=sub,metric=key,n=len(eligible),products=len(set(products)))
            point=matrix.mean(0)
            tables["levels"].append(dict(**info,**dict(zip(NAMES,point))))
            def gaps(x):
                return direct(dict(zip(CELLS,x.T)))
            observed=gaps(matrix)
            rep=w.fo.bootstrap(matrix,products,draws,seed)
            boot=gaps(rep) if rep is not None else {}
            for name,(a,b) in gaps(point).items():
                delta=observed[name][1]-observed[name][0]
                ci=w.fo.interval(boot[name][1]-boot[name][0] if boot else None)
                row=dict(**info,contrast=name,before=a,after=b,value=b-a,**ci,
                         up=int((delta>0).sum()),down=int((delta<0).sum()))
                tables["effects"].append(row)
                if k==64 and sub=="old_wrong" and key in ("cue_vs_truth","cue_strict","cue_actual",
                         "truth_strict","truth_actual","named") and name in {
                         t+"_gap_minus_"+other for t in TRAIN for other in MODES}:
                    tables["primary"].append(row)
            if key in ("cue_vs_truth","truth_margin","vis_score","vs_blank"):
                for t in TRAIN:
                    for other in MODES:
                        z=partition(eligible,key,t,other,"gap")
                        bs=w.fo.bootstrap(z,products,draws,seed)
                        total=z.mean(0,keepdims=True)
                        estimates=parts(total if bs is None else np.vstack((total,bs)))
                        for term,val in estimates.items():
                            tables["line"].append(dict(**info,contrast=t+"_gap_minus_"+other,term=term,
                                                       **x.estimate(val)))
        if sub=="old_wrong":
            for name,(a,b) in DIRECT.items():
                for mode in ("actual","forced"):
                    key=mode+"_state"
                    count=Counter((v["answers"][a][key],v["answers"][b][key]) for v in data)
                    for (old,new),n in sorted(count.items()):
                        tables["transitions"].append(dict(k=k,subset=sub,contrast=name,mode=mode,
                                                          before=old,after=new,n=n))
    return tables


def recheck(tables):
    import csv
    old=anchored()
    prior=ROOT/"scores"/W2X
    lookup={(v["k"],v["subset"],v["metric"]):v for v in tables["levels"] if v["subset"]!="all"}
    check(digest(prior/"levels.csv")==old["outputs"]["levels.csv"],"W2x levels drift")
    count=0
    with (prior/"levels.csv").open() as f:
        for row in csv.DictReader(f):
            entry=lookup.pop((int(row["k"]),row["subset"],row["metric"]))
            check(all(math.isclose(float(row[n]),entry[n],abs_tol=1e-12,rel_tol=0.) for n in x.NAMES)
                  and int(row["n"])==entry["n"],"failed W2x level replay")
            count+=1
    check(count>0 and not lookup,"W2x metrics missing")
    return count


def main():
    from .pixel_audit import save
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs=8,required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a=cli.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(8,12))
          and a.out.parent.resolve()==(ROOT/"scores").resolve() and not a.out.exists() and not a.out.is_symlink()
          and a.bootstrap>0 and a.seed>=0,"CPU or output boundary")
    samples,meta=load(a.runs)
    tables=summarize(samples,a.bootstrap,a.seed)
    replay=recheck(tables)
    modules=("uniform_gate_audit","uniform_gate","reliability_cross","reliability_audit","quadrant_follow",
             "network_rank","swap_brief","field_order","control_score","score","score_compare","score_io",
             "reliability_gate","quadrant_signal","spatial_readout","spatial_reliability","pixel_audit")
    meta.update(command=[sys.executable,"-B","-m","lt.uniform_gate_audit",*sys.argv[1:]],
                source={m:digest(EXP/"lt"/(m+".py")) for m in modules},seed=a.seed,bootstrap=a.bootstrap,
                groups=384,panel=dict(groups=384,names=["dev1","dev2"]),replayed_levels=replay,
                direct=DIRECT,interactions=INTERACTIONS,cells=dict(zip(NAMES,CELLS)),
                arms=[dict(kq=k,kr=[16],arm=name,greedy_conflicts=0) for k in (16,64) for name in NAMES])
    save(a.out,tables,meta)
    print(a.out,digest(a.out/"summary.json"),replay,flush=True)


if __name__=="__main__":
    main()
