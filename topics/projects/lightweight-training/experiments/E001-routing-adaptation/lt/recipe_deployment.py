"""A11. Deploy fixed and independently selected recipes on dev1/dev2 only."""
import argparse
from collections import defaultdict
import csv
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_deployment as fd, rate_grid as rg, rate_probe as rp, schedule_choice as sc
from .control_score import read, stable
from .dispatch import EXP, new
from .fit_deployment import fc, fp, fit_read, nr, nt, vs
from .locks import ROOT, digest
from .score_io import check, FIELDS

A6C = ROOT/"scores/a6c-deployment-20261228T073541Z-gpu41-d7f1a675-ef09-4aa8-a8a0-ab4e1bc34bbb"
RECEIPT = "8d68e1d0cca90a20ce7063601ccdf9ce56e312c0601ba1cf462375269fe7400b"
PLAN = "c360ed55ed2400e63cdeb077324e2fde7975037041bff8ed2b2de67a146847eb"
NETS = sc.NETS
PARTS = {"rate":("slow","fast"),"fork":("tail_cosine",),"warm":("warm_constant","warm_cosine")}
FIXED = ("base", *sum(PARTS.values(), ()))
POLICIES = (*FIXED,"nine","winner")
PRIMARY = ("fast","tail_cosine","nine","winner")


def historical():
    check(digest(EXP/"records/RECIPE-DEPLOYMENT.md")==PLAN,"A11 preregistration")
    check(digest(A6C/"summary.json")==RECEIPT,"A6c receipt")
    old = read(A6C/"summary.json")
    check((old["seed"],old["bootstrap"])==(fc.SEED,fc.DRAWS)
          and all(digest(entry["path"])==entry["sha256"] for entry in old["files"][:2])
          and [Path(f["path"]) for f in old["files"][:2]]==
              [ROOT/"manifests"/(name+".jsonl") for name in nr.PANELS],"development lock")
    path = Path(old["fit_selection"])
    check(digest(path)==old["fit_selection_sha256"],"A6 choice changed")
    return old


def decision_map(rate,schedule):
    """Map each policy to a physical trajectory and require its locked checkpoint."""
    refs,chosen = {},{}
    for policy,c in (("nine",rate),("winner",schedule)):
        weights = {(a,m,t):h for a,m,t,h in c["selected_weights"]}
        check(len(weights)==len(c["selected_weights"]) and
              set(weights)=={tuple(x) for x in c["required"] if x[2]},"checkpoint coverage")
        for a in NETS:
            if policy=="nine":
                row, = [r for r in c["decisions"] if r["policy"]==policy and r["arch"]==a]
                m,t = row["mode"],row["step"]
                check((m,t) in rg.ALL and row["lr"]==rp.RATES[m],"rate choice")
                key = a,m,t
            else:
                row, = [r for r in c["decisions"] if r["method"]==policy and r["arch"]==a]
                key = sc.endpoints(c["decisions"])[a,policy,"chosen"]
                check(row["owner"]==key[1],"schedule origin")
                m,t = ("base" if key[1]=="historic" else key[1]),key[2]
            check(type(t) is int and key in weights and len(bytes.fromhex(weights[key]))==32,
                  "unlocked choice")
            chosen[a,policy] = a,m,t
            stable(refs,(a,m,t),weights[key],"shared selection")
    return chosen,refs


def choices(rate,schedule,old):
    a6 = Path(old["fit_selection"]).parent
    locks = {}
    for tag,path in (("rate",rate),("schedule",schedule)):
        check(path.parent.parent==ROOT/"scores" and path.resolve()==path
              and path.name==tag+"_choices.json","choice location")
        receipt = path.parent/"summary.json"
        s = read(receipt)
        check(s["stage"]=="select" and (s["draws"],s["seed"])==(fc.DRAWS,fc.SEED)
              and s["a6"]==old["fit_selection_sha256"] and s["outputs"][path.name]==digest(path)
              and set(s["outputs"])=={path.name,"decisions.csv","grid.csv","training.csv",
                                        "metrics.csv","sources.csv"},"frozen selection")
        locks[tag] = dict(path=str(path),sha256=digest(path),receipt=digest(receipt))
    a7 = rg.verify_choices(rate,a6)
    a8 = sc.audit_receipt(schedule,a6)
    check(a7["training_grid"]==rp.TRAIN_SHA,"A7 training grid")
    chosen,refs = decision_map(a7,a8)
    # The schedule receipt includes all four final checkpoints. A7 always includes base.
    for c in (a7,a8):
        for a,m,t,h in c["selected_weights"]:
            if a in NETS and t==384:
                stable(refs,(a,"base" if m=="historic" else m,t),h,"fixed checkpoint")
    return chosen,refs,locks


def owner(a,mode,t):
    check(a in NETS and type(t) is int,"network or step")
    if mode=="base":
        check(t in sc.STEPS,"original step")
        return fp.source(*rg.old_key(a,t))
    if mode in ("slow","fast"):
        return rp.owner(a,mode,t)
    check(mode in sc.SCHEDULES[1:],"schedule")
    return rp.schedule_owner("recheck",a,mode,t)


def reused(cell):
    a,m,t,k = cell
    if m=="base":
        name = fd.label(*rg.old_key(a,t),k)
        if t==384 or name in fd.REUSED:
            return name


def label(a,m,t,k):
    return reused((a,m,t,k)) or f"A11-{k}-{m}-{a}-{t}"


def recipes(part=None):
    names = ("base",*PARTS[part]) if part else FIXED
    return {(a,p):(a,p,384) for a in NETS for p in names}


def cells(mapping):
    return sorted({(*key,k) for key in mapping.values() for k in nt.KS})


def sources(mapping,refs,old):
    """Metadata and CPU checkpoints only. Do not open protected replay panels."""
    rp.policy("fast")
    rp.policy("tail_cosine")
    keys = sorted(set(mapping.values()))
    names = {owner(*key) for key in keys}
    names.update(f"A8-constant-{a}" for a in NETS)
    ids = fd.registrations(dict.fromkeys(names))
    parents = {}
    stream = {}
    for key in keys:
        a,m,t = key
        name = owner(*key)
        d = ROOT/"runs"/ids[name]
        ckpt = d/f"step-{t:05d}.pt"
        c,r,proof = vs.registered(d,ROOT,EXP,"train")
        panel = "warm" if (m,t)==("base",96) else "a2_original_3072"
        length,h = fp.DATA[panel]
        check(c["label"]==name and c["arch"]==r["arch"]==a and c["lr"]==rp.RATES.get(m,.0001)
              and c["panels"]==[panel] and c["manifests"]=={str(ROOT/"manifests"/(panel+".jsonl")):h}
              and c["fields"]==list(FIELDS[:3]) and c["routes"]==list(fp.ROUTES) and c["k"]==64
              and c["objects_per_step"]==8 and c.get("epochs",1)==1 and c["taps"]==[16]
              and not any(c.get(f) for f in ("init","resume","conditioning"))
              and (c["start"],c["stop"],c["stride"])==(0,None,1)
              and r["step"]==r["total_steps"]==length//8 and r["items"]==length
              and r["trainable"]==nr.PARAMS[a] and not r["teacher_calls"]
              and c["env_hash"]==old["runs"][0]["protocol"]["env_hash"],"training "+name)
        stable(stream,panel,r["stream"],"training stream")
        if m!="base":
            file = "a7-train" if m in rp.RATES else "a8-warm" if m.startswith("warm") else "a8-fork"
            expected = rp.TRAIN_SHA if file=="a7-train" else rp.SCHEDULE_HASHES[file[3:]]
            check(nt.planned(EXP,c,file)==expected,"training plan")
        model,sha = fit_read.weight(ckpt,name,a,t)
        check((key not in refs or refs[key]==sha) and (t!=r["step"] or model==r["model_hash"]),
              "selection vs weight "+name)
        parents[key] = dict(owner=name,init=str(ckpt),init_sha256=sha,model=model,stream=r["stream"],**proof)
    replay = {}
    for a in NETS:
        shared = parents[a,"base",384]
        name = f"A8-constant-{a}"
        d = ROOT/"runs"/ids[name]
        c,r,proof = vs.registered(d,ROOT,EXP,"train")
        check(nt.planned(EXP,c,"a8-fork")==rp.SCHEDULE_HASHES["fork"] and r["replay_exact"] is True
              and c["label"]==name and c["arch"]==a and r["step"]==384
              and r["model_hash"]==shared["model"] and r["stream"]==shared["stream"]
              and Path(c["schedule_fork"]).parent==Path(shared["init"]).parent,"constant replay")
        replay[a] = dict(run_id=d.name,**proof)
    return parents,replay


def historical_jobs(mapping,old):
    prior = {r["label"]:r for r in old["runs"]}
    jobs = {}
    for cell in cells(mapping):
        name = reused(cell)
        if not name:
            continue
        a,_,t,k = cell
        saved = prior.get(name)
        check(saved or name in fd.REUSED,"unregistered historical endpoint")
        d = ROOT/"runs"/(saved["run_id"] if saved else fd.REUSED[name])
        c,res,proof = vs.registered(d,ROOT,EXP)
        if saved:
            check(all(saved[key]==v for key,v in proof.items())
                  and saved["protocol"]["weights"]==res["weights"],"changed A6c endpoint")
        else:
            check(a=="m512" and t in (192,288),"unexpected historical step")
            fd.deployment_job((a,"original",t,k),d,{},None,None,old["definitions"],{})
        jobs[cell] = (d,c,proof)
    return jobs


def configurations(mapping,parents,locks):
    """Separate fixed and selected shards. Only selection-dependent jobs carry choice IDs."""
    specs = {}
    for a,m,t,k in cells(mapping):
        if reused((a,m,t,k)):
            continue
        group = next(p for p,v in PARTS.items() if m in v) if t==384 else "selected"
        file = f"a11-{k}-{group}"
        common = dict(action="eval",deterministic=True,require_cache=True,fields=list(FIELDS),
                      k=k,micro_eval=4,panels=list(nr.PANELS),routes=list(nt.ROUTES))
        spec = specs.setdefault(file,dict(batch=f"A11.{k}.{group}",common=common,jobs=[]))
        parent = parents[a,m,t]
        job = dict(label=label(a,m,t,k),adapter=f"a11_{m}_{a}_{t}",arch=a,
                   init=parent["init"],init_sha256=parent["init_sha256"],recipe_preregistration=PLAN)
        if group=="selected":
            check(set(locks)=={"rate","schedule"},"missing selection locks")
            job["recipe_choices"] = locks
        spec["jobs"].append(job)
    return specs


def validate_job(cell,job,parents,old):
    a,_,_,k = cell
    d,c,proof = job
    result = read(d/"result.json")
    source = parents[cell[:3]]
    card = read(EXP/"results/runs"/(d.name+".json"))
    check(c["label"]==label(*cell) and c["arch"]==a and c["k"]==k and c["fields"]==list(FIELDS)
          and c["panels"]==list(nr.PANELS) and set(nt.ROUTES)<=set(c["routes"])
          and c["manifests"]=={f["path"]:f["sha256"] for f in old["files"][:2]}
          and c["micro_eval"]==4 and (c["start"],c["stop"],c["stride"])==(0,None,1)
          and nr.definitions(c,True)==old["definitions"] and c["init"]==source["init"]
          and c["init_sha256"]==source["init_sha256"] and card["parent_run_ids"]==c["parents"]
          and Path(c["init"]).parent.name in c["parents"] and c["require_cache"]
          and (result["processed"],result["cache_hits"],result["cache_writes"])==(384,768,0)
          and result["weights"]==source["model"]==card["acceptance"]["weights"]
          and c["env_hash"]==old["runs"][0]["protocol"]["env_hash"],"deployment "+c["label"])
    return d,c,proof,c["adapter"],list(nt.ROUTES)


def prepare(part=None,rate=None,schedule=None):
    check((rate is None)==(schedule is None) and (not part or not rate),"provide both choices together")
    old = historical()
    mapping = recipes(part)
    locks,refs = {},{}
    if rate:
        chosen,refs,locks = choices(rate,schedule,old)
        mapping.update(chosen)
    parents,replay = sources(mapping,refs,old)
    jobs = historical_jobs(mapping,old)
    for key,job in jobs.items():
        validate_job(key,job,parents,old)
    specs = configurations(mapping,parents,locks)
    check(sum(len(s["jobs"]) for s in specs.values())+len(jobs)==len(cells(mapping)),"plan coverage")
    check(len({(a,parents[a,m,t]["model"],k) for a,m,t,k in cells(mapping)})==len(cells(mapping)),
          "unresolved duplicate model")
    return old,mapping,parents,replay,jobs,specs,locks


def collect(old,mapping,parents,replay,jobs,specs,locks):
    """Read only registered deployment outputs, after all policies are bound."""
    files,runs,configs,observed,trace = [],[],{},{},defaultdict(dict)
    panels,rows,_ = fd.development(files)
    check(files[:2]==old["files"][:2],"development manifest mismatch")
    plans = {j["label"]:file for file,spec in specs.items() for j in spec["jobs"]}
    ids = fd.registrations(plans)
    allowed = (fp.COMMON-{"fit_choice","fit_choice_sha256"}) | set((
        "init init_sha256 routes arch adapter require_cache micro_eval recipe_choices recipe_preregistration").split())
    for file,spec in specs.items():
        check(read(EXP/"configs"/(file+".json"))==spec,"plan differs "+file)
    tok = fit_read.tokenizer()
    for cell in cells(mapping):
        name = label(*cell)
        if cell not in jobs:
            file = plans[name]
            d = ROOT/"runs"/ids[name]
            c,_,proof = vs.registered(d,ROOT,EXP)
            stable(configs,file,nt.planned(EXP,c,file),"configuration")
            check(set(c)<=allowed and c["taps"]==[16] and c["routes"]==list(nt.ROUTES)
                  and ("recipe_choices" in c)==file.endswith("-selected"),"unexpected settings "+name)
            jobs[cell] = d,c,proof
        job = validate_job(cell,jobs[cell],parents,old)
        raw,run = vs.ingest(job,ROOT,panels,files,tok,trace,None)
        a,m,t,k = cell
        source = parents[a,m,t]
        check(run["protocol"]["weights"]==source["model"] and run["batches"]==[4],"weight or B4")
        for route,pred in raw.items():
            observed[(*cell,route)] = [fd.observe(row,pred) for row in rows]
        runs.append(dict(**run,arch=a,mode=m,step=t,owner=source["owner"],
                         parent=Path(source["init"]).parent.name))
        print(name,run["run_id"],"verified",flush=True)
    layout = {key:nr.trace_hash(trace[key]) for key in ("query","position","support")}
    check(layout==old["trace"],"changed layout")
    endpoints = []
    for (a,policy),key in mapping.items():
        _,mode,t = key
        source = parents[key]
        for k in nt.KS:
            cell = (*key,k)
            endpoints.append(dict(arch=a,policy=policy,mode=mode,step=t,k=k,label=label(*cell),
                run=jobs[cell][0].name,parent=Path(source["init"]).parent.name,
                checkpoint_sha256=source["init_sha256"],weights=source["model"]))
    meta = dict(files=files,runs=runs,configuration=configs,trace=layout,tokenizer=vs.rs.TOKENIZER,
                training=list(parents.values()),constant_replay=replay,definitions=old["definitions"],
                preregistration=PLAN,a6c=str(A6C),a6c_sha256=RECEIPT,choices=locks)
    return panels,observed,endpoints,meta


def contrasts(x,mapping):
    """Paired estimands on the same columns of points, product draws and individual cases."""
    for k in nt.KS:
        for policy in POLICIES:
            deltas = {}
            for a in NETS:
                base = mapping[a,"base"]
                key = mapping[a,policy]
                left,right = x[(*key,k,"div")],x[(*key,k,"wide")]
                pairs = {"gap":(left,right)}
                if policy!="base":
                    pairs["change"] = x[(*base,k,"wide")]-x[(*base,k,"div")],right-left
                    for route in nt.ROUTES:
                        pairs[route] = x[(*base,k,route)],x[(*key,k,route)]
                for effect,(before,after) in pairs.items():
                    deltas[a,effect] = after-before
                    yield (a,policy,k,effect,""),(before,after)
            for effect in pairs:
                yield ("t320",policy,k,effect,"m512"),(deltas["m512",effect],deltas["t320",effect])


def measures(status,ids):
    yield "ce","all",ids
    yield "singles","all",ids
    for state,names in nr.OUTCOMES.items():
        ii = ids[status[ids]==state]
        for metric in names:
            yield metric,state,ii
    for neg in ("both","normal","invisible"):
        ii = ids if neg=="both" else ids[np.isin(status[ids],["visible",neg])]
        yield "auc","visible_vs_"+neg,ii


def analyze(panels,obs,mapping,draws=fc.DRAWS,seed=fc.SEED):
    check(set(mapping)=={(a,p) for a in NETS for p in POLICIES} and
          set(obs)=={(*key,r) for key in cells(mapping) for r in nt.ROUTES},"deployment coverage")
    rows = panels["dev1"]+panels["dev2"]
    check(all(len(items)==len(rows) for items in obs.values()),"unpaired observations")
    status = np.array([r["visibility"] for r in rows])
    products = np.array([r["category"] for r in rows])
    idx,cut = np.arange(len(rows)),len(panels["dev1"])
    counts,effects = [],[]
    for panel,ids in (("pooled",idx),("dev1",idx[:cut]),("dev2",idx[cut:])):
        for metric,subset,ii in measures(status,ids):
            field = "vis_score" if metric=="auc" else metric
            binary = metric not in ("auc","ce")
            x = np.array([[items[i][field] for items in obs.values()] for i in ii],float)
            check(np.isfinite(x).all() and (not binary or np.isin(x,[0,1]).all()),"invalid data")
            if metric=="auc":
                point,reps = nr.auc_replicates(x,status[ii]=="visible",products[ii],draws,seed)
            else:
                point,reps = x.mean(axis=0),nr.bootstrap(x,products[ii],draws,seed)
            check(reps is not None and reps.shape==(draws,len(obs)),"product resampling")
            meta = dict(panel=panel,metric=metric,subset=subset,n=len(ii),
                        products=len(set(products[ii])),draws=draws)
            for j,(a,m,t,k,r) in enumerate(obs):
                counts.append(dict(**meta,arch=a,mode=m,step=t,k=k,route=r,
                                   count=int(x[:,j].sum()) if binary else None,value=point[j]))
            matrix = np.vstack([point,reps]+([x] if binary else []))
            data = dict(zip(obs,matrix.T,strict=True))
            for (a,p,k,name,ref),(before,after) in contrasts(data,mapping):
                change = after-before
                lo,hi = fc.ci(change[1:1+draws])
                _,m,t = mapping[a,p]
                _,rm,rt = mapping[ref,p] if ref else (None,None,None)
                effects.append(dict(**meta,arch=a,policy=p,mode=m,step=t,k=k,effect=name,reference=ref,
                    ref_mode=rm,ref_step=rt,before=before[0],after=after[0],delta=change[0],lo=lo,hi=hi,
                    up=int((change[1+draws:]>0).sum()) if binary else None,
                    down=int((change[1+draws:]<0).sum()) if binary else None))
    primary = [r for r in effects if r["panel"]=="pooled" and r["metric"]=="singles"
               and r["subset"]=="visible" and r["effect"]=="change" and r["policy"] in PRIMARY]
    return dict(counts=counts,effects=effects,primary=primary)


def baseline_replay(effects,old):
    fields = ("panel","metric","subset","arch","k","reference")
    def key(row):
        return tuple(str(row[f]) for f in fields)
    current = {key(r):r for r in effects if r["policy"]=="base" and r["effect"]=="gap"}
    path = A6C/"effects.csv"
    check(digest(path)==old["outputs"][path.name],"A6c effects")
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["phase"]=="original" and r["arch"] in NETS and r["effect"]=="384":
                row = current.pop(key(r))
                for field in ("before","after","delta","lo","hi","up","down","n","products","draws"):
                    check((not r[field] and row[field] is None) or
                          math.isclose(float(r[field]),row[field],rel_tol=0,abs_tol=1e-12),
                          "A6c replay "+str(key(r))+" "+field)
    check(not current,"incomplete A6c baseline")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--write-configs",action="store_true")
    mode.add_argument("--out",type=Path)
    cli.add_argument("--part",choices=PARTS)
    cli.add_argument("--rate",type=Path)
    cli.add_argument("--schedule",type=Path)
    args = cli.parse_args()
    start = time.monotonic()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(52,56)),
          "CPU allocation")
    if args.out:
        check(args.rate and args.schedule and not args.part and args.out.parent==ROOT/"scores"
              and args.out.resolve()==args.out and not args.out.exists() and not args.out.is_symlink(),
              "both choice files and a fresh score directory required")
    plan = prepare(args.part,args.rate,args.schedule)
    old,mapping,_,_,jobs,specs,_ = plan
    print("physical",len(cells(mapping)),"historical",len(jobs),"planned",
          {file:len(s["jobs"]) for file,s in specs.items()},flush=True)
    if args.preflight:
        return
    if args.write_configs:
        for file,spec in specs.items():
            if args.rate and not file.endswith("-selected"):
                continue
            path = EXP/"configs"/(file+".json")
            if path.exists():
                check(read(path)==spec,"existing plan differs "+file)
                print("unchanged",path,digest(path))
            else:
                new(path,spec)
                print("created",path,digest(path))
        return
    panels,obs,endpoints,meta = collect(*plan)
    tables = analyze(panels,obs,mapping)
    baseline_replay(tables["effects"],old)
    check(len(tables["primary"])==24 and all(r["products"]==24 and r["n"]==192
          for r in tables["primary"]),"primary coverage")
    tables["endpoints"] = endpoints
    modules = {n:digest(Path(__file__).with_name(n+".py")) for n in (
        *old["source"],"recipe_deployment","rate_probe","rate_grid","schedule_choice","locks","dispatch")}
    arms = [dict(arch=a,mode=m,step=t,k=k,kq=k,kr=[16],route=r,label=label(a,m,t,k),
                 invalid=sum(item["invalid"] for item in items),greedy_conflicts=0)
            for (a,m,t,k,r),items in obs.items()]
    vs.save(args.out,tables,dict(**meta,source=modules,groups=384,panel=dict(groups=384),arms=arms,
            command=[sys.executable,"-B","-m","lt.recipe_deployment",*sys.argv[1:]],numpy=np.__version__,
            bootstrap=fc.DRAWS,seed=fc.SEED,elapsed=time.monotonic()-start))
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
