"""A5. Audit two-pass within-image budget switches and compare matched deployments."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from . import condition_audit as ca, mixed_exposure as mix, specialization as spec
from .control_score import digest,read,run_predictions,stable,load_panels
from .host import tensor_hash
from .pixel_audit import save
from .score_io import check,FIELDS,unique_keys,load_manifest
from .swap_brief import EXP,receipt

ROOT=Path(os.environ["LT_ROOT"])
PLAN="657308e7a03a035002d3076ea8c140db2bf382f1348094a60386d7a851002eae"
OPERATOR="a81045f164dde556e5e8117de470960e0057a78cd057852cfbe173a425bf54c5"
PANEL="a2_stratified_1536"
LOCK="d319160c528386da6b5e22552e5e4e5986cad53c44e1fc2f5ebf04de94405355"
POLICIES=("ll","hh","lh","hl","aa","bb","ab","ba")
K=(16,64)
ROUTES=("wide","div")
DEVS=("dev1","dev2")
STEPS=(0,96,192,288,384)
BASE={"new16":16,"new64":64}
OLD={(16,"new16"):"20261228T010821Z-gpu41-2819df14e0784576b598e30b921b679b",
     (16,"new64"):"20261228T010821Z-gpu41-8f1587e998214b04b95280c00085f57a",
     (64,"new16"):"20261228T005111Z-gpu41-7dbf7a17018949e9a5e046ea8f4a780c",
     (64,"new64"):"20261228T005111Z-gpu41-f39fd0feb4e649469da6096d5e070410"}
NAMES=(*POLICIES,*BASE)
JOBS={f"A5-dev-{k}-{p}":(k,p) for k in K for p in POLICIES}


def manifest(files):
    full,schedule=mix.manifest(files)
    path=ROOT/"manifests"/(PANEL+".jsonl")
    check(digest(path)==LOCK,"A5 cohort")
    rows,qs,info=load_manifest(path,FIELDS[:3],files,1)
    check(rows==full[:1536] and len(rows)==info["groups"]==1536 and len(qs)==4608
          and info["role"]=="train" and len({r["group_id"] for r in full})==3072,
          "A5 is not the literal A2 prefix")
    check(digest(spec.fo.TOKENIZER)==read(ROOT/"provenance/model.json")["files"][str(spec.fo.TOKENIZER)][0],
          "tokenizer")
    return full,schedule,Tokenizer.from_file(str(spec.fo.TOKENIZER))


def allocation(rows):
    """Independent implementation: rank the seeded view IDs within each stratum and step."""
    check(len(rows)==1536 and len({r["view_id"] for r in rows})==1536,"training exposure")
    a=np.full(1536,64,dtype=int)
    for start in range(0,len(rows),8):
        buckets=defaultdict(list)
        for i in range(start,start+8):
            h=sha256(("a5/20261228/"+rows[i]["view_id"]).encode()).hexdigest()
            buckets[rows[i]["visibility"]].append((h,i))
        check({k:len(v) for k,v in buckets.items()}==dict(visible=4,normal=2,invisible=2),"batch balance")
        for b in buckets.values():
            for _,i in sorted(b)[:len(b)//2]:
                a[i]=16
    one=dict(a=a,b=80-a,l=np.full_like(a,16),h=np.full_like(a,64))
    return {p:np.concatenate([one[q] for q in p]) for p in POLICIES}


def resolve(c,src,ledger,p):
    if p in BASE:
        name=("a2-controls" if c["action"]=="train" else ("a2-low" if c["k"]==16 else "a2-cross"))
    else:
        name="a5" if c["action"]=="train" else f"a5-dev-{c['k']}"
    rel=f"configs/{name}.json"
    h=digest(src/rel)
    check(h==ledger[rel]==digest(EXP/rel) and (name not in spec.PLANS or h==spec.PLANS[name])
          and (name!="a5" or h==PLAN),"source plan "+name)
    f=read(src/rel)
    job,=[j for j in f["jobs"] if j["label"]==c["label"]]
    expected={**f["common"],**job}
    parents=list(expected.get("parents",[]))
    if "init" in expected and Path(expected["init"]).parent.name not in parents:
        parents.append(Path(expected["init"]).parent.name)
    check(c["parents"]==parents and all(c[k]==v for k,v in expected.items() if k!="parents"),
          "plan versus resolved configuration")
    return dict(file=rel,sha256=h)


def registered(path,action,label,p,locks):
    card=ca.registration(path,action)
    c,ledger,ev=receipt(path,action)
    src=Path(c["source_dir"])
    check(c["label"]==label==ev["label"] and c["action"]==action and c["panels"]==card["split"]
          and card["parent_run_ids"]==c["parents"] and str(src)==card["snapshot_uri"]
          and c["source_hash"]==digest(src/"sha256.json")==card["working_tree_hash"]
          and read(path/"request.json")["config_sha256"]==ev["config"],"registration")
    for f in ("result.json","config.json","exit.json","request.json"):
        check(ledger[f]["sha256"]==digest(path/f),"artifact drift "+f)
    snap=read(src/"sha256.json")
    for f in ("lt/worker.py","lt/learn.py","lt/host.py","lt/routes.py","lt/routes_map.py"):
        check(snap[f]==digest(src/f),"source drift "+f)
    if p not in BASE:
        if action=="train":
            check(snap["lt/budget_crossover.py"]==digest(src/"lt/budget_crossover.py")==OPERATOR,
                  "crossover implementation")
        stable(locks,("learn",action),snap["lt/learn.py"],"A5 learning code")
    check(not {"resume","auxiliary","contrast","feature","control","menu","conditioning",
               "train_mass","budgets","math_lm","key_access","pool","binding_signal","readout",
               "mass_base","receiver","core_context","scan_order","bridge"}.intersection(c),
          "unplanned intervention")
    # Only the A2 cohort and the two pass policy may differ within the training protocol.
    ignored={"crossover","epochs","panels","manifests"} if action=="train" else set()
    spec.shared({k:v for k,v in c.items() if k not in ignored},locks)
    ev.update(plan=resolve(c,src,snap,p),source=c["source_hash"],learn=snap["lt/learn.py"],
              result=ledger["result.json"]["sha256"])
    return c,ledger,ev,read(path/"result.json"),card["acceptance"]


def checkpoint(state,step,stream,locks):
    w=state["weights"]
    check(state["step"]==step and state["arch"]=="m512" and state["stream"]==stream
          and list(w)==["down.weight","down.bias","up.weight","up.bias"]
          and [tuple(x.shape) for x in w.values()]==[(512,3584),(512,),(3584,512),(3584,)],"checkpoint")
    model=ca.weight_hash(w)
    check(step or model==spec.INITIAL,"m512 initialization")
    g,=state["opt"]["param_groups"]
    sched=state["scheduler"]
    stable(locks,("optimizer",step),(g,sched),"optimizer settings")
    moments=state["opt"]["state"]
    check(g["params"]==list(range(4)) and g["lr"]==g["initial_lr"]==1e-4 and g["weight_decay"]==0
          and g["betas"]==(.9,.999) and sched["last_epoch"]==step and sched["_step_count"]==step+1
          and sched["_last_lr"]==[1e-4] and set(moments)==(set(range(4)) if step else set()),"AdamW")
    h=sha256()
    for i in sorted(moments):
        z=moments[i]
        check(set(z)=={"step","exp_avg","exp_avg_sq"} and float(z["step"])==step,"Adam step")
        for key in ("exp_avg","exp_avg_sq"):
            y=z[key]
            check(y.shape==list(w.values())[i].shape and y.dtype==torch.float32 and torch.isfinite(y).all()
                  and (key=="exp_avg" or y.min()>=0),"Adam moments")
            h.update(bytes.fromhex(tensor_hash(y)))
    return dict(weights=model,moments=h.hexdigest())


def training(path,p,rows,ks,tok,locks):
    old=p in BASE
    panel=spec.PANEL if old else PANEL
    label="A2-"+spec.A2[BASE[p],"wide"] if old else "A5-"+p
    c,ledger,ev,res,accept=registered(path,"train",label,p,locks)
    check(c["manifests"]=={str(ROOT/"manifests"/(panel+".jsonl")):spec.LOCKS[spec.PANEL] if old else LOCK}
          and c["panels"]==[panel] and c["k"]==BASE.get(p,64) and c["routes"]==["wide"]
          and c["fields"]==list(FIELDS[:3]) and c["save_steps"]==list(STEPS[1:])
          and c["lr"]==1e-4 and c["objects_per_step"]==8 and c["epochs"]==(1 if old else 2)
          and not {"init","resume","adapter"}.intersection(c),"training recipe")
    if not old:
        check(c["crossover"]==dict(seed=20261228,version="budget-crossover-v1",policy=p,manifest=LOCK)
              and c["parents"]==locks["parents"],"assignment or parents")
    check(res["complete"] and res["step"]==res["total_steps"]==384 and res["arch"]=="m512"
          and res["initial_step"]==res["teacher_calls"]==res["cache_writes"]==0 and res["trainable"]==3674112
          and res["items"]==len(rows) and res["cache_hits"]==6144 and res["training_routes"]=={"wide":3072},
          "training exposure")
    names=("stream.json","inputs.jsonl.gz","updates.jsonl",*(f"step-{i:05}.pt" for i in STEPS))
    hashes={n:digest(path/n) for n in names}
    check(all(ledger[n]["sha256"]==h for n,h in hashes.items()) and
          hashes["stream.json"]==res["stream"]==accept["stream"],"training evidence")
    states={}
    for i in STEPS:
        state=torch.load(path/f"step-{i:05}.pt",map_location="cpu",weights_only=False)
        states[i]=checkpoint(state,i,res["stream"],locks)
        del state
    check(len({v["weights"] for v in states.values()})==5 and
          res["model_hash"]==states[384]["weights"]==accept["model_hash"],"model progression")
    signatures=[]
    packed=np.empty(3072,int)
    ce=np.empty((3072,3))
    with gzip.open(path/"inputs.jsonl.gz") as f:
        for j,(line,item,k) in enumerate(zip(f,read(path/"stream.json"),ks,strict=True)):
            epoch,i=divmod(j,len(rows))
            row=rows[i]
            qs=[row["questions"][field] for field in FIELDS[:3]]
            expected=dict(i=i,epoch=epoch,view_id=row["view_id"],route="wide",k=int(k),
                          supports=row["support_view_ids"],qids=[q["question_id"] for q in qs])
            x=json.loads(line,object_pairs_hook=unique_keys)
            check(item==expected and all(x[n]==v for n,v in item.items()) and x["step"]==j//8
                  and x["lengths"]==[spec.fo.tokens(tok,q["prompt"],1)[-1]+14+k for q in qs]
                  and len(x["ce"])==3,"stream, lengths or questions")
            ref,q=x["slots"]
            spec.slot(ref,"pool",16)
            spec.slot(q,"wide",k)
            # Second pass and other policies must use identical full slots at the same ID and budget.
            stable(locks,("train_ref",old,expected["supports"][0]),ref,"support contents")
            if not old:
                stable(locks,("q",i,int(k)),q,"A5 visual features")
            signatures.append(mix.signature(x))
            packed[j]=sum(x["lengths"])
            ce[j]=x["ce"]
    updates=[]
    for j,line in enumerate((path/"updates.jsonl").read_bytes().splitlines()):
        u=json.loads(line,object_pairs_hook=unique_keys)
        check(u["step"]==j+1 and u["lr"]==1e-4 and u["grad"]>0 and u["up"]>0
              and (u["down"]>0 if j else u["down"]==0),"step or gradient")
        updates.append([u[k] for k in ("ce","lr","grad","up","down")])
    updates=np.array(updates,float)
    check(updates.shape==(384,5) and len(signatures)==3072 and np.isfinite(updates).all()
          and np.isfinite(ce).all() and ce.min()>=0
          and np.allclose(ce.reshape(384,8,3).mean((1,2)),updates[:,0],atol=1e-6,rtol=0)
          and abs(ce.mean()-res["mean_ce"])<1e-6,"update CE")
    ev.update(states=states,hashes=hashes,policy=p,trainable=3674112,weights=res["model_hash"],items=len(rows),
              optimizer_s=res["optimizer_s"],wall_s=res["wall_s"],prefix_sha256=sha256(
                  "".join(signatures[:1536]).encode()).hexdigest())
    return dict(record=ev,signatures=np.asarray(signatures),packed=packed,ce=ce,updates=updates,ks=ks)


def mismatch(left,right):
    hits=np.flatnonzero(left!=right)
    return len(hits),int(hits[0]) if len(hits) else None


def prefix_check(table):
    rows=[]
    pairs=[("ll","lh"),("hh","hl"),("aa","ab"),("bb","ba"),
           ("new16","ll"),("new16","lh"),("new64","hh"),("new64","hl")]
    for a,b in pairs:
        x,y=table[a],table[b]
        count,first=mismatch(x["signatures"][:1536],y["signatures"][:1536])
        ce=np.abs(x["ce"][:1536]-y["ce"][:1536])
        updates=np.abs(x["updates"][:192]-y["updates"][:192])
        q=np.flatnonzero(ce.any(1))
        u=np.flatnonzero(updates.any(1))
        matching={f"{what}_{i}":x["record"]["states"][i][what]==y["record"]["states"][i][what]
                  for i in STEPS[:3] for what in ("weights","moments")}
        rows.append(dict(a=a,b=b,historical=a in BASE,n=1536,input_diff=count,first_input_index=first,
                         ce_diff=int(np.count_nonzero(ce)),ce_max=ce.max(),
                         first_ce_index=int(q[0]) if q.size else None,updates_diff=len(u),
                         first_update=int(u[0])+1 if u.size else None,grad_norm_max=updates[:,2:].max(),
                         **matching,exact=not(count or q.size or u.size) and all(matching.values())))
    return rows


def training_tables(table):
    quarters=[]
    for p,t in table.items():
        ks=t["ks"]
        for j in range(4):
            s=slice(j*768,(j+1)*768)
            lo=int((ks[s]==16).sum())
            ce=t["ce"][s].mean(0)
            quarters.append(dict(policy=p,through=(j+1)*96,k16=lo,k64=768-lo,
                                 packed=int(t["packed"][s].sum()),query_visual=int(ks[s].sum()*3),
                                 reference_visual=16*3*768,vis=ce[0],type=ce[1],loc=ce[2],
                                 grad=t["updates"][j*96:(j+1)*96,2].mean()))
    for p in POLICIES:
        v=table[p]
        # Find each first-pass observation in the original matching-budget run, even for mixed steps.
        ref=np.where(v["ks"][:1536]==16,table["new16"]["signatures"][:1536],table["new64"]["signatures"][:1536])
        n,first=mismatch(ref,v["signatures"][:1536])
        v["record"].update(a2_input_mismatch=n,a2_first_difference=first)
        check(np.all(np.isin(v["ks"],K)) and len(v["ks"])==3072,"unknown allocation")
        same=(v["ks"][:1536]==v["ks"][1536:])
        check(np.all(same==(p[0]==p[1])),"within-image allocation")
        if p[0] in "ab":
            check(np.all((v["ks"].reshape(-1,8)==16).sum(1)==4),"mixed-step imbalance")
    q={p:int(t["packed"].sum()) for p,t in table.items()}
    check(len({q[p] for p in POLICIES[2:]})==1 and q["hl"]*2==q["hh"]+q["ll"],
          "packed exposure mismatch")
    return quarters


def grid(dirs):
    out={}
    for d in dirs:
        name=ca.registration(d,"eval")["label"]
        check(name in JOBS and JOBS[name] not in out,"unexpected or repeated deployment")
        out[JOBS[name]]=d
    check(len(out)==len(JOBS),"missing A5 deployment")
    out.update({key:ROOT/"runs"/name for key,name in OLD.items()})
    return out


def bases(rows,tok,locks):
    a2=mix.trials()
    locks["parents"]=[a2[k,"wide"][0].name for k in K]
    out={}
    for p,k in BASE.items():
        d,index=a2[k,"wide"]
        v=training(d,p,rows,np.full(3072,k),tok,locks)
        check(v["record"]["weights"]==index["model"] and int(v["packed"].sum())==int(index["raw_input_tokens"])
              and v["record"]["hashes"]["stream.json"]==index["stream_sha256"],"historical training index")
        out[p]=v
    return out


def deployments(dirs,files):
    paths=grid(dirs)
    locks={}
    full,schedule,tok=manifest(files)
    table=bases(full,tok,locks)
    rows=full[:1536]
    ks=allocation(rows)
    for p in POLICIES:
        def init(k):
            d=paths[k,p]
            check(receipt(d,"eval")[0]["label"]==f"A5-dev-{k}-{p}","deployment ID")
            return Path(read(d/"config.json")["init"])
        check(init(16)==init(64) and init(16).name=="step-00384.pt","shared train endpoint")
        table[p]=training(init(16).parent,p,rows,ks[p],tok,locks)
        print("training",p,table[p]["record"]["weights"],flush=True)
    prefix=prefix_check(table)
    for x in prefix:
        if not x["exact"]:
            print("prefix mismatch",json.dumps(x),flush=True)
    check(all(x["exact"] or x["historical"] for x in prefix),"different A5 common trajectories")
    check(len({table[p]["record"]["states"][192]["weights"] for p in POLICIES})==4 and
          len({table[p]["record"]["weights"] for p in POLICIES})==8,"budget policies collapsed")
    tr=training_tables(table)
    panels=load_panels(ROOT/"manifests",DEVS,1,files)
    dev=sum(panels.values(),[])
    check(len(dev)==384 and len({r["group_id"] for r in full+dev})==3456
          and {r["support_group_ids"][0] for r in full}.isdisjoint(r["support_group_ids"][0] for r in dev),
          "split leakage")
    data={}
    runs=[]
    for k,p in sorted(paths):
        label=(f"A2-{'low' if k==16 else 'dev'}-{spec.A2[BASE[p],'wide']}-384" if p in BASE
               else f"A5-dev-{k}-{p}")
        d=paths[k,p]
        c,ledger,ev,res,accepted=registered(d,"eval",label,p,locks)
        parent=table[p]["record"]
        init=Path(c["init"])
        check(c["k"]==k and c["fields"]==list(FIELDS) and c["micro_eval"]==4 and c["panels"]==list(DEVS)
              and list(c["manifests"])==[str(ROOT/"manifests"/(s+".jsonl")) for s in DEVS]
              and "crossover" not in c and set(ROUTES)<=set(c["routes"])
              and (p in BASE or (c["adapter"]==f"a5_{k}_{p}" and c["routes"]==list(ROUTES)))
              and init==ROOT/"runs"/parent["run"]/"step-00384.pt" and parent["run"] in c["parents"]
              and c["init_sha256"]==parent["hashes"][init.name]
              and res["weights"]==parent["weights"]==accepted["weights"] and res["cache_writes"]==0
              and res["items"]==res["processed"]==384 and res["cache_hits"]==768,"deployment settings")
        run=run_predictions(d,panels,1,set(),{},{},files)
        check(run["batches"]==[4] and all(ledger[n]["sha256"]==h for n,h in run["hashes"].items()),
              "deployment ledger")
        stable(locks,"template",run["protocol"]["template_sha256"],"prompt template")
        invalid=Counter()
        with gzip.open(d/"layouts.jsonl.gz") as layout,(d/"pred.jsonl").open() as stream:
            for i,row in enumerate(dev):
                for j,name in enumerate(c["routes"]):
                    z=json.loads(next(layout),object_pairs_hook=unique_keys)
                    ref,query=z["slots"]
                    stable(locks,("support",row["support_view_ids"][0]),spec.slot(ref,"pool",16),"support")
                    budget=256 if name=="full" else k
                    stable(locks,("dev",i,budget,name),spec.slot(query,name,budget),"fixed visual contents")
                    if name in ROUTES and p not in BASE:
                        stable(locks,("layout",i,k,name),z["slots"],"A5 layout or metadata")
                    pred={}
                    for f,pos in zip(FIELDS,z["positions"],strict=True):
                        q=row["questions"][f]
                        y=json.loads(next(stream),object_pairs_hook=unique_keys)
                        check(y["question_id"]==q["question_id"] and y["adapter"]==c["adapter"]
                              and y["route"]==name and y["layout_id"]==i*len(c["routes"])+j
                              and tok.decode([y["first_id"]],skip_special_tokens=False)==y["pred"]
                              and spec.fo.positions(spec.fo.tokens(tok,q["prompt"],1),z["slots"],16)==(pos,y["length"]),
                              "positions, length, request or first symbol")
                        invalid[name]+=y["pred"] not in q["letters"]
                        pred[y["question_id"]]=y
                    if name in ROUTES:
                        data.setdefault((name,k,p),[]).append(ca.outcome(row,pred))
            check(not layout.read() and not stream.read(),"unexpected tail")
        runs.append(dict(receipt=ev,k=k,policy=p,adapter=c["adapter"],record=run,invalid=invalid))
        print("eval",label,flush=True)
    return panels,data,prefix,tr,dict(files=files,runs=runs,schedule=schedule,
                    historical_prefix_exact=all(x["exact"] for x in prefix if x["historical"]),
                    training=[v["record"] for v in table.values()])


# Left and right are each averages over complete endpoints. Compute AUROC before this operation.
PAIRS={
    "paired":(("aa","bb"),("ab","ba")),
    "blocked":(("ll","hh"),("lh","hl")),
    "order":(("hl",),("lh",)),
    "constant":(("ll",),("hh",)),
    "mixed_switch_vs_blocked":(("lh","hl"),("ab","ba")),
    "mixed_repeat_vs_blocked":(("ll","hh"),("aa","bb")),
    "after_a":(("aa",),("ab",)),
    "after_b":(("bb",),("ba",)),
    "after_l":(("ll",),("lh",)),
    "after_h":(("hh",),("hl",)),
    "fresh16":(("ll",),("new16",)),
    "fresh64":(("hh",),("new64",)),
}
PRIMARY={("visible","singles"),("visible","loc_hit"),("visible","joint_strict"),
         ("normal","vis_alarm"),("invisible","vis_alarm"),("visible_vs_both","AUROC")}


def contrast(x):
    """Final axes are deployment budget and training policy. Interactions are 64 minus 16."""
    check(x.shape[-2:]==(2,len(NAMES)),"contrast grid")
    v=dict(zip(NAMES,np.moveaxis(x,-1,0),strict=True))
    def avg(names):
        return sum(v[q] for q in names)/len(names)
    base={n:(avg(a),avg(b)) for n,(a,b) in PAIRS.items()}
    def delta(name):
        a,b=base[name]
        return b-a
    base["paired_minus_blocked"]=delta("blocked"),delta("paired")
    for name,(a,b) in base.items():
        for j,k in enumerate(K):
            yield (str(k),name),(a[...,j],b[...,j])
        yield ("64-16",name),((b-a)[...,0],(b-a)[...,1])


def estimates(tables,head,names,means,products,objects,items=None):
    for j,metric in enumerate(names):
        tables["levels"].append(dict(**head,metric=metric,**{
            f"{p}_{k}":means[j,i,h] for i,k in enumerate(K) for h,p in enumerate(NAMES)}))
    bp,bo=dict(contrast(products)),dict(contrast(objects))
    raw=dict(contrast(items)) if items is not None else {}
    for key,(a,b) in contrast(means):
        k,effect=key
        delta=bp[key][1]-bp[key][0]
        lo,hi=np.quantile(delta,[.025,.975],axis=0)
        l,h=np.quantile(bo[key][1]-bo[key][0],[.025,.975],axis=0)
        shift=raw[key][1]-raw[key][0] if raw else None
        for j,metric in enumerate(names):
            entry=dict(**head,k=k,effect=effect,metric=metric,before=a[j],after=b[j],delta=b[j]-a[j],
                       lo=lo[j],hi=hi[j],item_lo=l[j],item_hi=h[j],
                       up=int((shift[:,j]>0).sum()) if raw else None,
                       down=int((shift[:,j]<0).sum()) if raw else None,
                       product_draws=len(products),item_draws=len(objects))
            tables["effects"].append(entry)
            focus=(head["panel"]=="pooled" and head["route"]=="wide" and
                   (head["subset"],metric) in PRIMARY)
            if focus and k!="64-16" and effect=="paired":
                alpha=.025/(len(PRIMARY)*len(K))
                left,right=np.quantile(delta[:,j],[alpha,1-alpha])
                tables["primary"].append(dict(**entry,family_lo=left,family_hi=right))
            if focus and effect in ("paired","blocked","order","paired_minus_blocked","fresh16","fresh64"):
                tables["brief"].append(entry)


def summarize(panels,data,draws,seed):
    check(list(panels)==list(DEVS) and set(data)=={(r,k,p) for r in ROUTES for k in K for p in NAMES},
          "deployment grid")
    rows=sum(panels.values(),[])
    ids=[n for n,part in panels.items() for _ in part]
    check(len({r["group_id"] for r in rows})==len(rows) and all(len(v)==len(rows) for v in data.values()),
          "unpaired images")
    tables=dict(levels=[],effects=[],primary=[],brief=[],flows=[])
    for route in ROUTES:
        by=[data[route,k,p] for k in K for p in NAMES]
        for panel in (*DEVS,"pooled"):
            indices=[i for i,x in enumerate(ids) if panel=="pooled" or x==panel]
            def meta(ii,sub):
                cats=[rows[i]["category"] for i in ii]
                groups=[rows[i]["group_id"] for i in ii]
                return dict(panel=panel,route=route,subset=sub,n=len(ii),products=len(set(cats))),cats,groups
            for sub in ("all","visible","normal","invisible"):
                ii=[i for i in indices if sub=="all" or rows[i]["visibility"]==sub]
                head,prod,groups=meta(ii,sub)
                keys=["singles","vis_alarm","type_alarm","loc_alarm","vis_score","type_score","loc_score"]
                if sub=="visible":
                    keys+=["loc_hit","type_hit","joint_actual","loc_strict","type_strict","joint_strict",
                           "joint_concrete","joint_fractional","type_margin","loc_margin","type_loc_ce",
                           "binding_hit","complete"]
                    for k in K:
                        for name,(a,b) in PAIRS.items():
                            if len(a)==len(b)==1:
                                pair=[[data[route,k,p][i] for i in ii] for p in (a[0],b[0])]
                                tables["flows"].append(dict(**head,k=k,effect=name,**ca.flow(*pair)))
                x=np.asarray([[[arm[i][field] for arm in by] for field in keys] for i in ii],float)
                x=x.reshape(len(ii),len(keys),2,len(NAMES))
                def reps(labels):
                    obs=spec.bootstrap(x.reshape(len(ii),-1),labels,draws,seed)
                    check(obs is not None,"empty bootstrap")
                    return obs.reshape(draws,*x.shape[1:])
                estimates(tables,head,keys,x.mean(0),reps(prod),reps(groups),x)
            for neg in ("both","normal","invisible"):
                ii=[i for i in indices if neg=="both" or rows[i]["visibility"] in ("visible",neg)]
                head,prod,groups=meta(ii,"visible_vs_"+neg)
                x=[[arm[i]["vis_score"] for arm in by] for i in ii]
                y=[rows[i]["visibility"]=="visible" for i in ii]
                mean,bp=spec.auc_replicates(x,y,prod,draws,seed)
                _,bo=spec.auc_replicates(x,y,groups,draws,seed)
                check(bp is not None and bo is not None,"AUROC resampling")
                shape=(1,2,len(NAMES))
                estimates(tables,head,["AUROC"],mean.reshape(shape),bp.reshape(-1,*shape),bo.reshape(-1,*shape))
    check(len(tables["primary"])==12,"primary family")
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs=16,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a=parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(8,12))
          and a.out.parent.resolve()==(ROOT/"scores").resolve() and not a.out.exists() and not a.out.is_symlink()
          and a.bootstrap>0 and a.seed>=0,"CPU or output boundary")
    panels,data,prefix,tr,meta=deployments(a.runs,[])
    tables=summarize(panels,data,a.bootstrap,a.seed)
    tables.update(prefix=prefix,training=tr)
    modules=("crossover_audit","budget_crossover","condition_audit","mixed_exposure","specialization",
             "key_access_audit","score_io","score_compare","exposure_audit","train_extension","pixel_audit",
             "swap_brief","reference_score","field_order","host","score","control_score")
    meta.update(command=[sys.executable,"-B","-m","lt.crossover_audit",*sys.argv[1:]],
                source={m:digest(EXP/"lt"/(m+".py")) for m in modules},bootstrap=a.bootstrap,seed=a.seed,
                groups=384,panel=dict(groups=384,names=list(DEVS)),plan=PLAN,operator=OPERATOR,cohort=LOCK,
                initial=spec.INITIAL,comparisons=PAIRS,primary=sorted(PRIMARY),
                arms=[dict(kq=k,kr=[16],arm=f"{p}_{k}/{r}",greedy_conflicts=0)
                      for k in K for p in NAMES for r in ROUTES])
    save(a.out,tables,meta)
    print(a.out,digest(a.out/"summary.json"),flush=True)


if __name__=="__main__":
    main()

