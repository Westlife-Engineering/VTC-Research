"""I1. Validate the deployed receivers, then estimate paired transfer and interactions."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import adaptation_factor as af, key_access_audit as k1
from . import receiver_audit as train, selector_audit as vs
from .control_score import digest, load_panels, read, run_predictions, stable
from .locks import ROOT
from .score_io import FIELDS, check

EXP = Path(__file__).resolve().parents[1]
SMOKE = ROOT/"scores/receiver-audit-smoke-20261228T050456Z-gpu41-adcd0d2d-2aae-4656-9952-319e0f186a4f"
SMOKE_SHA = "1153e37bbfd91fc04da93981be34a4a7e243e28f7e3a3bd39bba294726940643"
RAW = {16:"20261228T023019Z-gpu41-a72fd586b063448293a4fbb462ce0083",
       64:"20261228T023019Z-gpu41-b38b809fb62e4aa8842b9890b18065b2"}
ROUTES = {16:["wide","global","div"],64:["wide","global","div","full"]}
ARMS = tuple(m+"_"+t for m,t in sorted(train.TRAIN))
DEPLOY = {r+str(256 if r=="full" else k):(k,r) for k in ROUTES for r in ROUTES[k]}
RECORD = "cf987fd576d5c57b4fa16e9600221fcc3514ccbb4bb613c83712916d74444b40"


def source(src):
    train.check_source(src)
    check(digest(src/"lt/routes_map.py")=="06a2c45338a4f7bf539732b92121b0e608e515f033e77b6600850454f37445b0",
          "wide source")
    raw = (src/"lt/learn.py").read_text()
    tree = ast.parse(raw)
    functions = {n.name:ast.get_source_segment(raw,n) for n in tree.body
                 if isinstance(n,ast.FunctionDef) and n.name in ("question_record","evaluate")}
    body = functions["evaluate"]
    check(sha256(functions["question_record"].encode()).hexdigest()==RECORD and all(x in body for x in
          ("m = receiver_model","not receiver_model.training","weights = model_hash(m)",
           "slots = inputs(routes, actual, c['k'], c, m)","host.pack(slots,q,m)",
           "host.logits(packed[j:j+bs],mass=spec)","ids = logits.argmax(-1).tolist()",
           "route=name, slots=slot_info(slots)")),"deployment functions")
    check("from .receiver_worker import run as fn" in (src/"lt/worker.py").read_text(),"worker path")


def config(c):
    m,t,k = c["arch"],c["objective"],c["k"]
    check((m,t) in train.TRAIN and k in ROUTES,"unexpected receiver")
    required = dict(action="eval",receiver=train.VERSION,side=448,taps=[16],slots=[0],ref_k=[16],
                    panels=list(k1.DEVS),fields=list(FIELDS),micro_eval=4,seed=42,start=0,stop=None,
                    stride=1,require_cache=True,deterministic=True,adapter=f"i1_{m}_{t}",
                    label=f"I1-dev-{k}-{m}-{t}",routes=ROUTES[k],
                    manifests={str(ROOT/"manifests"/(p+".jsonl")):k1.rs.LOCKS[p] for p in k1.DEVS})
    misc = {"source_dir","source_hash","commit","env_hash","parents","arch","objective","k","init",
            "init_sha256","precision","attention","dataset_revision","model_revision","soft_limit","timeout_seconds"}
    check(set(c)==set(required)|misc and all(c[key]==v for key,v in required.items()),"I1 deployment")
    ck = Path(c["init"])
    check(ck.parent.parent==ROOT/"runs" and ck.name=="step-00096.pt" and ck.parent.name in c["parents"],
          "incorrect training link")
    return (m,t),k,ck.parent


def inventory(paths):
    jobs,links = {},{}
    for path in paths:
        rec = read(EXP/"results/runs"/(path.name+".json"))
        check(rec["label"].startswith("I1-dev-") and rec["status"]=="passed","unregistered deployment")
        c,res,proof = vs.registered(path,ROOT,EXP)
        arm,k,d = config(c)
        source(Path(c["source_dir"]))
        check(c["parents"]==rec["parent_run_ids"] and c["env_hash"]==rec["environment"]==
              digest(ROOT/"provenance/pip.freeze") and rec["hardware"]["host"]=="gpu41"
              and "3090" in rec["hardware"]["device"] and res["frozen"] and res["trainable"]==0
              and res["active_parameters"]==train.SIZE[arm[0]] and (arm,k) not in jobs,"deployment identity")
        stable(links,arm,d,"same model across budgets")
        jobs[arm,k] = (path,c,res,proof)
    if paths:
        check(len(jobs)==16 and set(links)==train.TRAIN and len(set(links.values()))==8,"incomplete grid")
    return jobs,links


@torch.no_grad()
def nonzero(m,family):
    """Norm of the effective residual. Q/V uses Gram matrices without materializing BA."""
    check(sum(p.numel() for p in m.parameters())==train.SIZE[family] and
          not m.training and not any(p.requires_grad for p in m.parameters()),"unfrozen receiver")
    if family=="mlp":
        x = torch.randn(16,3584,generator=torch.Generator().manual_seed(20261228))
        values = [(m(x)-x).double().norm().item()]
    else:
        check(len(m.branches)==28 and all(len(b)==2 for b in m.branches),"hook count")
        values = []
        for pair in m.branches:
            for branch in pair:
                a,b = branch.down.weight.double(),branch.up.weight.double()
                values.append(2*float(((a@a.T)*(b.T@b)).sum().sqrt()))
    check(np.isfinite(values).all() and min(values)>0,"inactive adapter")
    return dict(branches=len(values),min_residual=min(values),max_residual=max(values))


def weights(links,rows,order,tok):
    check(digest(SMOKE/"summary.json")==SMOKE_SHA,"smoke receipt")
    lock = read(SMOKE/"summary.json")
    check(lock["stage"]=="smoke" and lock["audit"]==digest(Path(train.__file__))
          and all(digest(SMOKE/file)==v for file,v in lock["outputs"].items()),"smoke drift")
    smoke = train.grid([ROOT/"runs"/a["run"] for a in lock["arms"]],"smoke")
    todo = train.grid(links.values(),"train") if links else {}
    shared,views,refs,proof = {},{},{},[]
    for batch in (smoke,todo):
        for (m,t),job in sorted(batch.items()):
            if batch is todo:
                check(links[m,t]==job["path"] and job["c"]["parents"]==[smoke[m,"kl"]["path"].name],
                      "incorrect member, objective or smoke family")
            record = train.inspect_arm(job,rows,order,tok,views,refs,lock["host"],shared)
            if batch is smoke:
                old, = [a for a in lock["arms"] if a["arch"]==m]
                # Torch CPU reductions can differ in their final bit with another thread count.
                for prev,new in zip(old["snapshots"],record["snapshots"],strict=True):
                    for field in ("up_moment","down_moment"):
                        check(np.isclose(prev[field],new[field],rtol=1e-12,atol=0),"moment reduction")
                        prev[field] = new[field]
                check(record==old,"changed smoke trace")
            last = record["snapshots"][-1]
            state = torch.load(job["path"]/f"step-{last['step']:05d}.pt",map_location="cpu",weights_only=False)
            model = train.worker.build(m,"cpu").eval().requires_grad_(False)
            model.load_state_dict(state["weights"],strict=True)
            check(train.model_hash(model)==record["final"]==last["model"],"checkpoint hash")
            proof.append(dict(**record,**nonzero(model,m)))
            print("verified",record["label"],flush=True)
    check(len({x["final"] for x in proof})==len(proof),"identical final weights")
    return proof


def ingest(path,c,res,proof,routes,panels,files,tok,trace):
    check(res["items"]==res["processed"]==384 and res["cache_hits"]==768 and res["cache_writes"]==0
          and c["panels"]==list(k1.DEVS) and c["start"]==0 and c["stop"] is None and c["stride"]==1
          and c["require_cache"] and c["micro_eval"]==4 and c["fields"]==list(FIELDS),"eval panel")
    run = run_predictions(path,panels,1,set(),{},{},files)
    for f in ("env_hash","template_sha256","model_revision","dataset_revision","side","precision","attention"):
        stable(trace["protocol"],f,run["protocol"][f],"host")
    check(run["batches"]==[4],"B4")
    answers = {s:{} for s in routes}
    match = defaultdict(Counter)
    vocab = tok.get_vocab_size()
    k = c["k"]
    with gzip.open(path/"layouts.jsonl.gz") as layouts, (path/"pred.jsonl").open("rb") as stream:
        for r in sum(panels.values(),[]):
            vid = r["view_id"]
            for route in c["routes"]:
                t = k1.rs.parse(next(layouts))
                if route in answers:
                    ref,q = t["slots"]
                    vs.validate_slot(ref,"pool",16,vid,None,None)
                    stable(trace["support"],r["support_view_ids"][0],ref,"support")
                    n = 256 if route=="full" else k
                    idx = q["idx"]
                    check(set(t)=={"view_id","slots","route","positions","id"} and
                          set(q)=={"meta","idx","sources","feature_sha256"} and
                          q["meta"]==dict(name=route,hw=[16,16],k=n) and len(idx)==n and
                          all(type(i) is int and 0<=i<256 for i in idx) and idx==sorted(set(idx)) and
                          q["sources"]==[[i] for i in idx],"query layout")
                    stable(trace["query"],(k,route,vid),q,"same selected query")
                for f,pos in zip(FIELDS,t["positions"],strict=True):
                    p = k1.rs.parse(next(stream))
                    q = r["questions"][f]
                    qid = q["question_id"]
                    check((p["question_id"],p["route"],p["layout_id"])==(qid,route,t["id"]) and
                          type(p["first_id"]) is int and 0<=p["first_id"]<vocab and
                          tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],"first ID or order")
                    match[route][f] += int(p["pred"]==q["answer"])
                    if route not in answers:
                        continue
                    key = k,route,qid
                    if key not in trace["pos"]:
                        trace["pos"][key] = k1.fo.positions(k1.fo.tokens(tok,q["prompt"],1),t["slots"],16)
                    check(trace["pos"][key]==(pos,p["length"]),"position or length")
                    answers[route][qid] = {key:p[key] for key in ("first_id","pred","logits","option_order")}
    check(match==res["correct"] and all(len(v)==1536 for v in answers.values()),"answer recount")
    return answers,dict(**proof,**run,label=c["label"],included=routes)


def cache(rows,trace):
    refs,checked = set(),[]
    for r in rows:
        for role,vid,sha in (("query",r["view_id"],r["image_sha256"]),
                             ("support",r["support_view_ids"][0],r["support_sha256s"][0])):
            if role=="support":
                if vid in refs:
                    continue
                refs.add(vid)
                slots = [trace["support"][vid]]
            else:
                slots = [trace["query"][k,name,vid] for k,name in DEPLOY.values()
                         if (k,name,vid) in trace["query"]]
                for name in ROUTES[16]:
                    if (16,name,vid) in trace["query"]:
                        a,b = [trace["query"][k,name,vid]["idx"] for k in (16,64)]
                        check(set(a)<=set(b),"non-nested budget")
            single,_,s = vs.cached(ROOT,vid,sha,[16])
            many,_,h = vs.cached(ROOT,vid,sha,vs.TAPS)
            check(all(torch.equal(single[t],many[t]) for t in ("h16","z")),"taps")
            check(all(vs.slot_hash(single["z"],x)==x["feature_sha256"] for x in slots),"visual bytes")
            checked.append(dict(role=role,view=vid,sha256=sha,single=s,multiple=h,slots=len(slots)))
    return checked


def collect(paths):
    source(EXP)
    jobs,links = inventory(paths)
    warm,order,tok = train.panel()
    proof = weights(links,warm,order,tok)
    models = {(r["arch"],r["objective"]):r for r in proof if r["steps"]==96}
    files,runs,trace,answers = [],[],defaultdict(dict),{}
    panels = load_panels(ROOT/"manifests",k1.DEVS,1,files)
    rows = sum(panels.values(),[])
    check(len(rows)==len({r["group_id"] for r in rows})==384 and
          all(r["role"]=="design" and r["support_role"]=="bank" for r in rows),"dev panel")
    sizes = af.independent(warm,rows)
    for k,run in RAW.items():
        d = ROOT/"runs"/run
        c,res,reg = vs.registered(d,ROOT,EXP)
        check(c["label"]==f"VS1-{k}-none" and c["adapter"]==res["weights"]=="none"
              and c["taps"]==vs.TAPS and c["k"]==k,"bare anchor")
        jobs[None,k] = (d,c,res,reg)
    for (arm,k),(path,c,res,reg) in jobs.items():
        if arm:
            parent = models[arm]
            check(c["init_sha256"]==parent["snapshots"][-1]["file"] and
                  res["weights"]==parent["final"],"inactive weights")
            train.worker.check(c)
        routes = [r for r in ROUTES[k] if arm or r!="global"]
        by,receipt = ingest(path,c,res,reg,routes,panels,files,tok,trace)
        runs.append(receipt)
        for r,pred in by.items():
            site = r+str(k if r!="full" else 256)
            answers[site,"_".join(arm) if arm else "none"] = pred
        print("matched",c["label"],flush=True)
    check(len(answers)==(61 if paths else 5) and len(trace["query"])==(7 if paths else 5)*384,"coverage")
    checked = cache(rows,trace)
    return panels,answers,checked,dict(runs=runs,files=files,models=proof,independent_sizes=sizes)


def movement(pred):
    """Same-route answers must respond to the deployed weights. No bare Global in VS1."""
    entries = []
    for site in DEPLOY:
        base = "none" if (site,"none") in pred else "mlp_task"
        signatures = set()
        for name in (base,*[n for n in ARMS if n!=base]):
            left,right = pred[site,base],pred[site,name]
            check(left.keys()==right.keys() and len(left)>0,"response coverage")
            sig = train.signature({q:p["logits"] for q,p in right.items()})
            check(sig not in signatures,"indistinguishable adapter scores")
            signatures.add(sig)
            if name==base:
                continue
            diff = np.array([max(abs(x-y) for x,y in zip(p["logits"],right[q]["logits"],strict=True))
                             for q,p in left.items()])
            entries.append(dict(site=site,base=base,adapter=name,n=len(left),scores=sig,
                                first_changed=sum(p["first_id"]!=right[q]["first_id"] for q,p in left.items()),
                                logits_changed=int((diff>0).sum()),max_abs=float(diff.max())))
    return entries


def design(keys):
    """Yield (comparison, kind, left, right, reference-left, reference-right) in arm indices."""
    contrasts = [("mlp_"+t,"qv12v11_"+t) for t in ("kl","task","joint")]
    contrasts += [(m+"_"+t,"qv16_"+t) for m in ("mlp","qv12v11") for t in ("kl","task")]
    contrasts += [(m+"_task",m+"_kl") for m in train.SIZE]
    contrasts += [(m+"_"+t,m+"_joint") for m in ("qv12v11","mlp") for t in ("task","kl")]
    contrasts += [("none",m) for m in ARMS]
    sites = [("full256",s) for s in ("wide64","global64","div64")]
    sites += [(m+"64",m+"16") for m in ("wide","global","div")]
    sites += [(r+str(k),"wide"+str(k)) for k in (16,64) for r in ("global","div")]
    index = {key:i for i,key in enumerate(keys)}
    for a,b in contrasts:
        for site in DEPLOY:
            if (site,a) in index and (site,b) in index:
                yield "weights",index[site,a],index[site,b],None,None
        for ref,target in sites:
            if all((s,m) in index for s in (ref,target) for m in (a,b)):
                yield "interaction",index[target,a],index[target,b],index[ref,a],index[ref,b]
    for site in DEPLOY:
        for objective in ("kl","joint"):
            quartet = ("mlp_"+objective,"qv12v11_"+objective,"mlp_task","qv12v11_task")
            if all((site,m) in index for m in quartet):
                yield ("objective_interaction",*(index[site,m] for m in quartet))
    for ref,target in sites:
        for name in (*ARMS,"none"):
            if (ref,name) in index and (target,name) in index:
                yield "deployment",index[ref,name],index[target,name],None,None


def contrasts(x,keys,metrics,rows,draws,seed,info,positive=None):
    check(x.shape==(len(rows),len(metrics),len(keys)) and np.isfinite(x).all(),"response shape")
    n = len(rows)
    terms = list(design(keys))
    def name(i):
        return "/".join(keys[i]) if i is not None else None
    products = len({r["category"] for r in rows})
    for cluster,by in (("group","group_id"),("product","category")):
        labels = [r[by] for r in rows]
        if positive is None:
            point = x.mean(0)
            reps = k1.bootstrap(x.reshape(n,-1),labels,draws,seed)
        else:
            point,reps = k1.auc_replicates(x[:,0,:],positive,labels,draws,seed)
            point = point[None,:]
        if reps is not None:
            reps = reps.reshape(-1,len(metrics),len(keys))
        for kind,a,b,c,d in terms:
            def parts(values):
                first = values[...,a] if c is None else values[...,d]-values[...,c]
                second = values[...,b] if c is None else values[...,b]-values[...,a]
                return first,second
            start,end = parts(point)
            lo,hi = ([None]*len(metrics),)*2
            if reps is not None:
                left,right = parts(reps)
                lo,hi = np.percentile(right-left,[2.5,97.5],axis=0)
            if positive is None:
                v,w = parts(x)
            for i,metric in enumerate(metrics):
                yield dict(**info,n=n,products=products,cluster=cluster,kind=kind,metric=metric,
                           before=name(a),after=name(b),reference_before=name(c),reference_after=name(d),
                           start=start[i],end=end[i],delta=end[i]-start[i],lo=lo[i],hi=hi[i],
                           reps=0 if reps is None else len(reps),
                           up=int((w[:,i]>v[:,i]).sum()) if positive is None else None,
                           down=int((w[:,i]<v[:,i]).sum()) if positive is None else None)


def performance(panels,pred,draws,seed):
    keys = sorted(pred)
    pooled = sum(panels.values(),[])
    data = {row["view_id"]:[af.outcome(row,pred[key]) for key in keys] for row in pooled}
    effects = []
    names = dict(all=["singles","three_mean","binding_hit"],
                 visible=["singles","joint_strict","vis_alarm","loc_hit","type_hit","loc_strict",
                          "type_strict","joint_actual","joint_fractional","loc_margin","type_margin"],
                 tiny=["joint_strict","vis_alarm","loc_hit","type_hit"],
                 normal=["vis_alarm","loc_alarm","type_alarm"],
                 invisible=["vis_alarm","loc_alarm","type_alarm"])
    for panel,rows in {**panels,"pooled":pooled}.items():
        for cut,fields in names.items():
            part = [r for r in rows if cut in k1.slices(r)]
            if not part:
                continue
            values = np.array([[[m[f] for m in data[r["view_id"]]] for f in fields] for r in part],float)
            effects.extend(contrasts(values,keys,fields,part,draws,seed,dict(panel=panel,subset=cut)))
        for negative in ("both","normal","invisible"):
            part = [r for r in rows if negative=="both" or r["visibility"] in ("visible",negative)]
            pos = [r["visibility"]=="visible" for r in part]
            values = np.array([[[m["vis_score"] for m in data[r["view_id"]]]] for r in part])
            effects.extend(contrasts(values,keys,["AUROC"],part,draws,seed,
                                     dict(panel=panel,subset="visible_vs_"+negative),pos))
    return effects


def run(paths,out,draws=2000,seed=20261228):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(paths) in (0,16)
          and not out.exists() and draws>=1 and seed>=0,"CPU only, 0/16 runs, new folder")
    panels,pred,checked,meta = collect(paths)
    tables = dict(cache=checked)
    if paths:
        tables["responses"] = movement(pred)
        tables["effects"] = performance(panels,pred,draws,seed)
    meta.update(command=[sys.executable,*sys.argv],bootstrap=draws if paths else 0,seed=seed,
                preflight=not paths,panel=dict(names=list(panels),groups=384,shot=1),parameters=train.SIZE,
                smoke_summary=str(SMOKE/"summary.json"),smoke_sha256=SMOKE_SHA,audit=digest(Path(__file__)),
                clusters=["group","product"],training_audit=digest(Path(train.__file__)))
    k1.save(out,tables,meta)
    print("passed",out,digest(out/"summary.json"),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs",nargs=16,type=Path)
    mode.add_argument("--preflight",action="store_true",help="smoke and registered bare anchors only")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    args = p.parse_args()
    run(args.runs or [],args.out,args.bootstrap,args.seed)


if __name__=="__main__":
    main()
