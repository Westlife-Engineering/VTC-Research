"""A13. Cross each accepted specialist with both K16 deployments on dev1/dev2."""
import argparse
from collections import defaultdict
import csv
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import recipe_deployment as rd, specialist_train as st
from .control_score import LOCK, read, stable
from .dispatch import EXP, new
from .fit_deployment import fc, fit_read, nr, nt, vs
from .locks import ROOT, digest
from .score_io import check, FIELDS

NETS, ROUTES = st.ARCHES, st.ROUTES
POLICIES = ("base", "slow", "chosen")
EXTRA = ("vis_ce","type_ce","loc_ce","loc_hit","type_hit","binding_hit")
MANIFESTS = {str(st.manifest(p)):LOCK[p] for p in nr.PANELS}


def label(key):
    a,r,m,t = key
    return rd.label(a,"base",384,16) if m=="start" else f"A13-dev-{a}-{r}-{m}-{t}"


def bind(parents, choice=None):
    """One start per architecture. A selected final shares its fixed deployment."""
    mapping, sources = {}, {}
    for a in NETS:
        for r in ROUTES:
            start = a,"shared","start",0
            stable(sources,start,parents[a,r,"start",0],"warm checkpoint")
            mapping[a,r,"start"] = start
            for m in st.RATES:
                mapping[a,r,m] = a,r,m,192
    if choice is not None:
        from .specialist_choice import endpoints
        release = endpoints(choice["decisions"])
        refs = {tuple(v[:4]):v[4] for v in choice["selected_weights"]}
        check(len(refs)==len(choice["selected_weights"]) and set(refs)==set(release.values())
              and all(parents[key]["sha256"]==sha for key,sha in refs.items()),"selection vs training")
        mapping.update({k:v for k,v in release.items() if k[2]=="chosen"})
    for key in sorted(set(mapping.values())):
        if key[2]!="start":
            sources[key] = parents[key]
    check(len({p["weights"] for p in sources.values()})==len(sources),"duplicate model")
    return mapping,sources


def configurations(sources, lock=None):
    specs = {}
    for key,parent in sorted(sources.items()):
        a,r,m,t = key
        if m=="start":
            continue
        part = "fixed" if t==192 else "selected"
        common = dict(action="eval",deterministic=True,require_cache=True,fields=list(FIELDS),
                      k=16,micro_eval=4,panels=list(nr.PANELS),routes=list(ROUTES))
        spec = specs.setdefault("a13-dev-"+part,dict(batch="A13.dev."+part,common=common,jobs=[]))
        job = dict(label=label(key),arch=a,adapter=f"a13_{a}_{r}_{m}_{t}",
                   init=parent["init"],init_sha256=parent["sha256"],specialist_plan=st.PLAN_SHA)
        if part=="selected":
            check(lock,"missing specialist choice")
            job["specialist_choice"] = lock
        spec["jobs"].append(job)
    check(len(specs["a13-dev-fixed"]["jobs"])==8 and
          len(specs.get("a13-dev-selected",{}).get("jobs",[]))<=4,"deployment count")
    return specs


def prepare(path):
    check(digest(EXP/"records/SPECIALIST-EVAL.md")==st.PLAN_SHA and
          all(digest(f)==h for f,h in MANIFESTS.items()),"preregistration or development manifests")
    lock = choice = None
    if path:
        from .specialist_choice import audit_receipt
        choice = audit_receipt(path)
        lock = dict(path=str(path),sha256=digest(path),receipt=digest(path.parent/"summary.json"))
    mapping,sources = bind(st.accepted(st.TRAIN_DIR),choice)
    return mapping,sources,configurations(sources,lock),lock


def deployment(key,parent,old,plan,configs):
    a,_,m,_ = key
    name = label(key)
    if m=="start":
        saved, = [v for v in old["runs"] if v["label"]==name]
        d = ROOT/"runs"/saved["run_id"]
        c,res,proof = vs.registered(d,ROOT,EXP)
        check(all(saved[f]==v for f,v in proof.items()) and
              saved["protocol"]["weights"]==res["weights"],"A6c run changed")
        p = dict(init=parent["init"],init_sha256=parent["sha256"],model=parent["weights"])
        return rd.validate_job((a,"base",384,16),(d,c,proof),{(a,"base",384):p},old)
    run,file,settings = plan[name]
    d = ROOT/"runs"/run
    c,res,proof = vs.registered(d,ROOT,EXP)
    stable(configs,file,nt.planned(EXP,c,file),"configuration")
    st.exact(c,dict(st.COMMON,**settings,seed=42,parents=[parent["run"]],manifests=MANIFESTS))
    card = read(EXP/"results/runs"/(run+".json"))
    check(nr.definitions(c,True)==old["definitions"] and c["env_hash"]==old["runs"][0]["protocol"]["env_hash"]
          and card["parent_run_ids"]==c["parents"] and card["acceptance"]["weights"]==res["weights"]==parent["weights"]
          and (res["processed"],res["cache_hits"],res["cache_writes"])==(384,768,0),"deployment "+name)
    return d,c,proof,c["adapter"],list(ROUTES)


def observe(row,pred):
    obs = nr.observation(row,pred)
    for field in FIELDS:
        q = row["questions"][field]
        p = pred[q["question_id"]]
        check(p["target"]==q["target"] and p["option_order"]==[q["option_ids"][l] for l in q["letters"]],
              "question alignment")
        if field=="binding":
            obs["binding_hit"] = int(p["pred"]==q["answer"])
        else:
            z = np.asarray(p["logits"],dtype=float)
            obs[field+"_ce"] = float(np.logaddexp.reduce(z-z[q["target"]]))
    obs["ce"] = float(np.mean([obs[f+"_ce"] for f in FIELDS[:3]]))
    return obs


def collect(mapping,sources,specs,lock):
    check(digest(rd.A6C/"summary.json")==rd.RECEIPT,"A6c receipt")
    old = read(rd.A6C/"summary.json")
    files,runs,configs,obs,trace = [],[],{},{},defaultdict(dict)
    panels,rows,_ = rd.fd.development(files)
    check(files==old["files"][:2],"development panel identity")
    tune = st.sl.training(st.PANEL)
    check(len(tune)==1536,"specialist manifest")
    for key,ref in (("group_id","support_group_ids"),("view_id","support_view_ids"),
                    ("image_sha256","support_sha256s")):
        dev = {v for r in rows for v in (r[key],r[ref][0])}
        check(dev.isdisjoint(v for r in tune for v in (r[key],r[ref][0])),"development overlap "+key)
    plan = {}
    for file,spec in specs.items():
        check(read(EXP/"configs"/(file+".json"))==spec,"plan differs "+file)
        for job in spec["jobs"]:
            plan[job["label"]] = file,dict(spec["common"],**job)
    ids = rd.fd.registrations(plan)
    plan = {name:(ids[name],*v) for name,v in plan.items()}
    tok = fit_read.tokenizer()
    for key,parent in sources.items():
        job = deployment(key,parent,old,plan,configs)
        raw,run = vs.ingest(job,ROOT,panels,files,tok,trace,None)
        check(run["protocol"]["weights"]==parent["weights"] and run["batches"]==[4],"weight or B4")
        for route,pred in raw.items():
            obs[(*key,route)] = [observe(row,pred) for row in rows]
        runs.append(dict(**run,arch=key[0],train=key[1],mode=key[2],step=key[3],parent=parent["run"]))
        ids[label(key)] = run["run_id"]
        print(label(key),run["run_id"],"verified",flush=True)
    layout = {k:nr.trace_hash(trace[k]) for k in ("query","position","support")}
    check(len(trace["query"])==768 and len(trace["position"])==3072 and
          layout["support"]==old["trace"]["support"],"layout coverage")
    endpoints = [dict(arch=a,train=r,policy=p,mode=key[2],step=key[3],k=16,label=label(key),
                      run=ids[label(key)],parent=sources[key]["run"],weights=sources[key]["weights"],
                      checkpoint_sha256=sources[key]["sha256"]) for (a,r,p),key in mapping.items()]
    meta = dict(files=files,runs=runs,configuration=configs,trace=layout,tokenizer=vs.rs.TOKENIZER,
                training=list(sources.values()),training_receipt=digest(st.TRAIN_DIR/"summary.json"),
                definitions=old["definitions"],preregistration=st.PLAN_SHA,a6c=str(rd.A6C),
                a6c_sha256=rd.RECEIPT,choice=lock)
    return panels,obs,endpoints,meta,old


def contrasts(data,mapping):
    """Both axes are wide minus DIV. The first index denotes training."""
    for policy in ("start",*POLICIES):
        base = {}
        for arch in NETS:
            def cell(train,route):
                return data[(*mapping[arch,train,policy],route)]
            d,w = (data[(*mapping[arch,r,"start"],r)] for r in ("div","wide"))
            if policy=="start":
                pairs = dict(gap=(d,w))
            else:
                dd,dw = cell("div","div"),cell("div","wide")
                wd,ww = cell("wide","div"),cell("wide","wide")
                pairs = dict(diagonal=(dd,ww),diagonal_change=(w-d,ww-dd),
                             gain_div=(d,dd),gain_wide=(w,ww),
                             fixed_wide=(wd,ww),fixed_div=(dd,dw),
                             train_at_div=(dd,wd),train_at_wide=(dw,ww),
                             interaction=(dw-dd,ww-wd))
            for name,(left,right) in pairs.items():
                yield (arch,policy,name,""),(left,right)
                if arch=="m512":
                    base[name] = right-left
                else:
                    yield (arch,policy,name,"m512"),(base[name],right-left)


def measures(status,ids):
    yield from rd.measures(status,ids)
    for metric in EXTRA:
        yield metric,"all",ids
    yield "binding_hit","visible",ids[status[ids]=="visible"]


def analyze(panels,obs,mapping,draws=fc.DRAWS,seed=fc.SEED):
    rows = panels["dev1"]+panels["dev2"]
    check(set(mapping)=={(a,r,p) for a in NETS for r in ROUTES for p in ("start",*POLICIES)}
          and set(obs)=={(*key,r) for key in mapping.values() for r in ROUTES}
          and all(len(v)==len(rows) for v in obs.values()),"deployment coverage")
    status = np.array([r["visibility"] for r in rows])
    products = np.array([r["category"] for r in rows])
    counts,effects = [],[]
    idx,cut = np.arange(len(rows)),len(panels["dev1"])
    for panel,ids in (("pooled",idx),("dev1",idx[:cut]),("dev2",idx[cut:])):
        for metric,subset,ii in measures(status,ids):
            field = "vis_score" if metric=="auc" else metric
            binary = metric not in ("auc","ce") and not metric.endswith("_ce")
            x = np.array([[items[i][field] for items in obs.values()] for i in ii],float)
            check(np.isfinite(x).all() and (not binary or np.isin(x,[0,1]).all()),"invalid metric")
            if metric=="auc":
                point,reps = nr.auc_replicates(x,status[ii]=="visible",products[ii],draws,seed)
            else:
                point,reps = x.mean(axis=0),nr.bootstrap(x,products[ii],draws,seed)
            check(reps is not None and reps.shape==(draws,len(obs)),"product resampling")
            meta = dict(panel=panel,metric=metric,subset=subset,n=len(ii),k=16,
                        products=len(set(products[ii])),draws=draws)
            low,high = np.quantile(reps,[.025,.975],axis=0)
            for j,(a,r,m,t,route) in enumerate(obs):
                counts.append(dict(**meta,arch=a,train=r,mode=m,step=t,route=route,value=point[j],
                                   lo=low[j],hi=high[j],
                                   count=int(x[:,j].sum()) if binary else None))
            matrix = np.vstack([point,reps]+([x] if binary else []))
            data = dict(zip(obs,matrix.T,strict=True))
            for (a,p,name,ref),(before,after) in contrasts(data,mapping):
                delta = after-before
                lo,hi = fc.ci(delta[1:1+draws])
                effects.append(dict(**meta,arch=a,policy=p,effect=name,reference=ref,
                    before=before[0],after=after[0],delta=delta[0],lo=lo,hi=hi,
                    up=int((delta[1+draws:]>0).sum()) if binary else None,
                    down=int((delta[1+draws:]<0).sum()) if binary else None))
    primary = [r for r in effects if r["panel"]=="pooled" and r["effect"]=="diagonal_change"
               and (r["metric"],r["subset"]) in (("ce","all"),("singles","visible"))]
    return dict(counts=counts,effects=effects,primary=primary)


def baseline_replay(effects,old):
    """A6c pooled both budgets in its layout hashes. Check only its K16 estimands."""
    def key(r):
        return tuple(r[f] for f in ("panel","metric","subset","arch","reference"))
    current = {key(r):r for r in effects if r["policy"]=="start" and r["metric"]!="binding_hit"
               and not (r["subset"]=="all" and r["metric"] in EXTRA)}
    path = rd.A6C/"effects.csv"
    check(digest(path)==old["outputs"][path.name],"A6c effects")
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["phase"]=="original" and r["k"]=="16" and r["arch"] in NETS and r["effect"]=="384":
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
    cli.add_argument("--choice",type=Path)
    args = cli.parse_args()
    start = time.monotonic()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(52,56)),
          "CPU allocation")
    if args.out:
        check(args.choice and args.out.parent==ROOT/"scores" and args.out.resolve()==args.out
              and not args.out.exists() and not args.out.is_symlink(),"choice and fresh scores directory")
    plan = prepare(args.choice)
    mapping,sources,specs,_ = plan
    print("physical",len(sources),"historical",2,"planned",
          {name:len(spec["jobs"]) for name,spec in specs.items()},flush=True)
    if args.preflight:
        return
    if args.write_configs:
        for name,spec in specs.items():
            path = EXP/"configs"/(name+".json")
            if path.exists() or path.is_symlink():
                check(not path.is_symlink() and read(path)==spec,"existing plan differs "+name)
                print("unchanged",path,digest(path))
            else:
                check(not args.choice or name.endswith("-selected"),"generate fixed plan first")
                new(path,spec)
                print("created",path,digest(path))
        return
    panels,obs,endpoints,meta,old = collect(*plan)
    tables = analyze(panels,obs,mapping)
    baseline_replay(tables["effects"],old)
    check(len(tables["primary"])==18 and all(r["products"]==24 and
          r["n"]==(384 if r["metric"]=="ce" else 192) for r in tables["primary"]),"primary coverage")
    tables["endpoints"] = endpoints
    modules = {n:digest(Path(__file__).with_name(n+".py")) for n in (
        *old["source"],"recipe_deployment","specialist_train","specialist_choice","specialist_probe",
        "specialist_routes","locks","dispatch")}
    arms = [dict(arch=a,train=r,mode=m,step=t,k=16,kq=16,kr=[16],route=route,label=label((a,r,m,t)),
                 invalid=sum(item["invalid"] for item in items),greedy_conflicts=0)
            for (a,r,m,t,route),items in obs.items()]
    vs.save(args.out,tables,dict(**meta,source=modules,groups=384,panel=dict(groups=384),arms=arms,
            command=[sys.executable,"-B","-m","lt.specialist_routes",*sys.argv[1:]],numpy=np.__version__,
            bootstrap=fc.DRAWS,seed=fc.SEED,elapsed=time.monotonic()-start))
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
