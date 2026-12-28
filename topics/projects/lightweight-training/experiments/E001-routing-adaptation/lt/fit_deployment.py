"""A6c. Compare wide to DIV at frozen training-domain minima on dev1/dev2 only."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read, network_rank as nr, network_tune as nt
from .control_score import read, stable
from .dispatch import EXP
from .locks import ROOT, digest
from .score_io import check, FIELDS

vs = nr.vs
LATE = {
    ("original",192,16):"20261228T010821Z-gpu41-cbb20eb2c6c24d9d8e1bfa13ddd4a365",
    ("original",384,16):"20261228T010821Z-gpu41-42624161478043c2baf0cb9582f1c117",
    ("original",192,64):"20261228T000842Z-gpu41-a826b1cefeda40678519f39c593335fe",
    ("original",288,64):"20261228T000842Z-gpu41-e0810b57468b4fbea9758d070b5f8298",
    ("original",384,64):"20261228T000842Z-gpu41-9998d261324642ab84758a6a47335d56",
    ("repeat",384,64):"20261228T005111Z-gpu41-d54b29f61f2c4fa99bf52b09c3bf19b9",
}


def label(arch,phase,step,k):
    check(type(step) is int and k in nt.KS and phase in (*fc.PHASES,"shared"),"deployment budget or phase")
    arch,phase,step = fc.key(arch,phase,step)
    fp.source(arch,phase,step)
    if step==96:
        return f"{'VS1' if arch=='m512' else 'VS3'}-{k}-{arch}"
    if arch=="m512" and (phase,step,k) in LATE:
        return f"A2-{'low' if k==16 else 'dev'}-{phase}-{step}"
    return f"A6c-{k}-{arch}-{phase}-{step}"


REUSED = {**nt.BASE, **{label("m512",*key):v for key,v in LATE.items()}}


def endpoints(chosen):
    check(set(chosen)=={(a,p) for a in fp.ARCHES for p in fc.PHASES} and
          all(type(s) is int and s in fc.GRID for s in chosen.values()),"selection coverage")
    cells = {(*fc.key(a,p,s),k) for (a,p),best in chosen.items() for s in (96,384,best) for k in nt.KS}
    return sorted(cells,key=lambda v:(v[3],v[1],v[0],v[2]))


def choice(path):
    check(path.name=="choices.json" and path.parent.parent==ROOT/"scores" and path.resolve()==path,
          "choice location")
    receipt,c = read(path.parent/"summary.json"),read(path)
    h = digest(path)
    check(receipt["stage"]=="select" and receipt["outputs"]["choices.json"]==h
          and receipt["version"]==c["version"]==fp.VERSION
          and (receipt["seed"],receipt["draws"])==(fc.SEED,fc.DRAWS)
          and c["select"]==fp.LOCK["a6_select"] and c["recheck"]==fp.LOCK["a6_recheck"],
          "frozen selection receipt")
    chosen = {(r["arch"],r["phase"]):r["minimum"] for r in c["decisions"]}
    check(len(chosen)==len(c["decisions"]),"duplicate choice")
    keys = {v[:3] for v in endpoints(chosen)} | set(fc.unique_keys((0,)))
    refs = {key:c["evaluations"][fp.plan("recheck",*key)["label"]] for key in keys}
    check(sorted(keys)==sorted(map(tuple,c["needed"])) and len(c["evaluations"])==len(refs)
          and all(len(bytes.fromhex(v))==32 for v in refs.values()),
          "checkpoint coverage")
    return chosen,refs,h


def scheduled(cells):
    """Map each new label to its frozen configuration shard."""
    plans = {}
    for k in nt.KS:
        names = [name for cell in cells if cell[-1]==k and (name:=label(*cell)) not in REUSED]
        for i,name in enumerate(names):
            plans[name] = f"a6c-{k}-{1+i//8}"
    return plans


def registrations(plans):
    # Read only the label from the lightweight registry before opening a matching record.
    found = {}
    if plans:
        for card in (EXP/"results/runs").glob("*.json"):
            with card.open() as f:
                line = next((x for x in f if x.startswith('  "label": "')),"")
            name = line.split('"')[3] if line else None
            if name in plans and read(card)["status"]=="passed":
                check(name not in found,"ambiguous registration "+name)
                found[name] = card.stem
    check(plans.keys()==found.keys(),"missing registrations "+str(plans.keys()-found.keys()))
    return found


def observe(row,preds):
    obs = nr.observation(row,preds)
    ce = []
    obs["invalid"] = 0
    for f in FIELDS[:3]:
        q = row["questions"][f]
        p = preds[q["question_id"]]
        obs["invalid"] += int(p["pred"] not in q["letters"])
        z = np.asarray(p["logits"],dtype=np.float64)
        check(p["target"]==q["target"] and q["letters"][q["target"]]==q["answer"]
              and p["option_order"]==[q["option_ids"][letter] for letter in q["letters"]]
              and len(z)==len(q["letters"]) and np.isfinite(z).all(),"menu CE alignment")
        ce.append(np.logaddexp.reduce(z-z[q["target"]]))
    obs["ce"] = float(np.mean(ce))
    return obs


def development(files):
    panels = nr.load_panels(ROOT/"manifests",nr.PANELS,1,files)
    rows = panels["dev1"]+panels["dev2"]
    check(all(Counter(r["visibility"] for r in part)==dict(visible=96,normal=48,invisible=48)
              for part in panels.values()) and all(r["role"]=="design" for r in rows),"development split")
    train,h = fit_read.manifest("a2_original_3072")
    check((len(train),h)==fp.DATA["a2_original_3072"],"training manifest")
    warm = nr.warm_manifest(ROOT)
    check([r["view_id"] for r in warm]==[r["view_id"] for r in train[:len(warm)]],"training prefix")
    for key,ref in (("group_id","support_group_ids"),("view_id","support_view_ids"),
                    ("image_sha256","support_sha256s")):
        ids = {r[key] for r in train+rows}
        check(len(ids)==len(train+rows) and ids.isdisjoint(r[ref][0] for r in train+rows)
              and {r[ref][0] for r in train}.isdisjoint(r[ref][0] for r in rows),"overlap "+key)
    return panels,rows,warm


def deployment_job(cell,d,plans,path,h,defs,configs):
    a,p,s,k = cell
    name = label(*cell)
    c,res,proof = vs.registered(d,ROOT,EXP)
    card = read(EXP/"results/runs"/(d.name+".json"))
    if name in plans:
        file = plans[name]
        adapter = f"a6c_{a}_{p}_{s}"
        allow = (fp.COMMON - {"fit_choice","fit_choice_sha256"}) | set(("routes arch adapter init init_sha256 require_cache micro_eval "
                                 "fit_selection fit_selection_sha256").split())
        check(c["routes"]==list(nt.ROUTES) and c["fit_selection"]==str(path)
              and c["fit_selection_sha256"]==h and set(c)<=allow,
              "new deployment settings "+name)
    else:
        file = "a2-low" if k==16 else "a2-curve" if p=="original" else "a2-cross"
        adapter = f"{'a2low' if k==16 else 'a2'}_{p}_{s}"
    stable(configs,file,nt.planned(EXP,c,file),"configuration")
    check(c["label"]==name and c["arch"]==a and c["adapter"]==adapter and c["k"]==k
          and set(nt.ROUTES)<=set(c["routes"]) and c["panels"]==list(nr.PANELS)
          and c["fields"]==list(FIELDS) and c["taps"]==[16] and c["require_cache"]
          and (c["start"],c["stop"],c["stride"],c["micro_eval"])==(0,None,1,4)
          and (res["processed"],res["cache_hits"],res["cache_writes"])==(384,768,0)
          and nr.definitions(c,True)==defs and card["acceptance"]["weights"]==res["weights"]
          and card["parent_run_ids"]==c["parents"] and Path(c["init"]).parent.name in c["parents"],
          "deployment protocol "+name)
    return d,c,proof,adapter,list(nt.ROUTES)


def collect(path=None):
    """Preflight replays the fourteen reusable endpoints. Final scoring uses only required cells."""
    chosen,refs,h = choice(path) if path else (None,{},None)
    files,trace,observed,runs = [],defaultdict(dict),{},[]
    panels,rows,warm = development(files)
    base = [ROOT/"runs"/d for d in nt.BASE.values()]
    jobs,parents,configs,_,gate = nr.jobs(ROOT,EXP,base,warm,nt.ARCH)
    nr.check_training(parents)
    defs = nr.definitions(jobs[0][1],True)
    prior = {(job[3],"shared",96,job[1]["k"]):job for job in jobs}
    cells = endpoints(chosen) if path else [*prior,*(("m512",*key) for key in LATE)]
    plans = scheduled(cells)
    ids = {**REUSED,**registrations(plans)}
    tok = fit_read.tokenizer()
    for cell in cells:
        a,p,s,k = cell
        name = label(*cell)
        d = ROOT/"runs"/ids[name]
        job = prior.get(cell) or deployment_job(cell,d,plans,path,h,defs,configs)
        check(job[0]==d and job[1]["label"]==name,"endpoint "+name)
        _,c,proof,adapter,_ = job
        ckpt = Path(c["init"])
        owner = fp.source(a,p,s)
        check(ckpt.parent.parent==ROOT/"runs" and ckpt.name==f"step-{s:05d}.pt","weight path")
        weights,checkpoint = fit_read.weight(ckpt,owner,a,s)
        check(checkpoint==c["init_sha256"] and (not path or checkpoint==refs[a,p,s]),"choice vs weight")
        raw,run = vs.ingest((d,c,proof,adapter,list(nt.ROUTES)),ROOT,panels,files,tok,trace,gate)
        check(run["protocol"]["weights"]==weights and run["batches"]==[4],"loaded weight or batch")
        stable(trace["host"],"env_hash",c["env_hash"],"environment")
        for route,pred in raw.items():
            observed[(*cell,route)] = [observe(row,pred) for row in rows]
        runs.append(dict(**run,arch=a,phase=p,step=s,owner=owner,parent=ckpt.parent.name))
        print(name,d.name,"verified",flush=True)
    check(len(cells)==len(set(cells))==len(observed)//2,"grid coverage")
    layout = {key:nr.trace_hash(trace[key]) for key in ("query","position","support")}
    check(all(h==nt.TRACE[key] for key,h in layout.items()),"VS4 historical layout hashes")
    meta = dict(files=files,runs=runs,configuration=configs,training=parents,trace=layout,
                tokenizer=vs.rs.TOKENIZER,definitions=defs,fit_selection=str(path) if path else None,
                fit_selection_sha256=h,interaction_sha256=nt.TABLE)
    return panels,observed,meta,chosen


def contrasts(x,chosen):
    """Each pair (before, after) operates on the same point, bootstrap or item vectors."""
    for k in nt.KS:
        for p in fc.PHASES:
            differences = {}
            for a in nt.ARCH:
                pairs = {}
                for name,step in (("96",96),("selected",chosen[a,p]),("384",384)):
                    key = (*fc.key(a,p,step),k)
                    pairs[name] = x[(*key,"div")],x[(*key,"wide")]
                gap = {name:r-l for name,(l,r) in pairs.items()}
                pairs.update(change_selected=(gap["96"],gap["selected"]),
                             change_384=(gap["96"],gap["384"]),
                             selected_vs_384=(gap["384"],gap["selected"]))
                for name,(left,right) in pairs.items():
                    differences[a,name] = right-left
                    yield (a,p,k,name,""),(left,right)
            for (a,name),diff in differences.items():
                if a!="m512":
                    yield (a,p,k,name,"m512"),(differences["m512",name],diff)


def analyze(panels,obs,chosen,draws=fc.DRAWS,seed=fc.SEED):
    """Resample whole products jointly across routes, checkpoints and networks."""
    cells = list(obs)
    rows = panels["dev1"]+panels["dev2"]
    check(all(len(v)==len(rows) for v in obs.values()),"unpaired rows")
    if chosen is not None:
        check(set(obs)=={(*cell,r) for cell in endpoints(chosen) for r in nt.ROUTES},"incomplete deployment")
    status = np.array([row["visibility"] for row in rows])
    products = np.array([row["category"] for row in rows])
    counts,effects,history = [],[],[]
    idx = np.arange(len(rows))
    cut = len(panels["dev1"])
    for panel,ids in (("pooled",idx),("dev1",idx[:cut]),("dev2",idx[cut:])):
        def measure(metric,subset,ii):
            auc = metric=="auc"
            field = "vis_score" if auc else metric
            binary = metric not in ("auc","ce")
            x = np.array([[obs[key][i][field] for key in cells] for i in ii],dtype=float)
            if auc:
                point,reps = nr.auc_replicates(x,status[ii]=="visible",products[ii],draws,seed)
            else:
                point,reps = x.mean(axis=0),nr.bootstrap(x,products[ii],draws,seed)
            check(reps is not None and reps.shape==(draws,len(cells)),"product resampling")
            meta = dict(panel=panel,metric=metric,subset=subset,n=len(ii),
                        products=len(set(products[ii])),draws=draws)
            for j,(a,p,s,k,r) in enumerate(cells):
                counts.append(dict(**meta,arch=a,phase=p,step=s,k=k,route=r,
                                   count=int(x[:,j].sum()) if binary else None,value=point[j]))
            matrix = np.vstack([point,reps]+([x] if binary else []))
            data = dict(zip(cells,matrix.T,strict=True))

            def summary(before,after):
                delta = after-before
                lo,hi = fc.ci(delta[1:1+draws])
                return dict(**meta,before=before[0],after=after[0],delta=delta[0],lo=lo,hi=hi,
                            up=int((delta[1+draws:]>0).sum()) if binary else None,
                            down=int((delta[1+draws:]<0).sum()) if binary else None)

            if metric!="ce" and subset!="all":
                warm = {(k,a,"warm",r):v for (a,p,s,k,r),v in data.items() if s==96}
                for (a,ref,k,name),pair in nt.contrasts(warm,warm=True):
                    if a=="t320" and ref=="m512":
                        history.append(dict(**summary(*pair),adapter=a,reference=ref,k=k,effect=name))
            if chosen is not None:
                for (a,p,k,name,ref),pair in contrasts(data,chosen):
                    effects.append(dict(**summary(*pair),k=k,arch=a,phase=p,effect=name,reference=ref,
                                        selected=chosen[a,p],ref_selected=chosen[ref,p] if ref else None))

        for m in ("ce","singles"):
            measure(m,"all",ids)
        for state,names in nr.OUTCOMES.items():
            ii = ids[status[ids]==state]
            for m in names:
                measure(m,state,ii)
        for neg in ("both","normal","invisible"):
            ii = ids if neg=="both" else ids[np.isin(status[ids],["visible",neg])]
            measure("auc","visible_vs_"+neg,ii)
    primary = [r for r in effects if r["panel"]=="pooled" and r["effect"]=="change_selected"
               and (not r["reference"] or r["arch"]=="t320")]
    return dict(counts=counts,effects=effects,primary=primary),history


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--choice",type=Path)
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    start = time.monotonic()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(20,24)),
          "CPU allocation")
    if args.preflight:
        check(args.out is None,"read-only preflight")
    else:
        check(args.out and args.out.parent.resolve()==ROOT/"scores" and not args.out.exists()
              and not args.out.is_symlink(),"fresh scores directory required")
    panels,obs,meta,chosen = collect(args.choice)
    tables,history = analyze(panels,obs,chosen)
    nt.historical(EXP,history,fc.DRAWS,fc.SEED)
    print("VS3 interactions matched",len(history),"endpoints",len(meta["runs"]),flush=True)
    if args.preflight:
        return
    modules = {n:digest(Path(__file__).with_name(n+".py")) for n in (
        "fit_deployment","fit_choice","fit_probe","fit_read","network_tune","network_rank",
        "selector_audit","reference_score","control_score","field_order","score_io","score","score_compare")}
    arms = [dict(arch=a,phase=p,step=s,k=k,kq=k,kr=[16],route=r,label=label(a,p,s,k),
                 invalid=sum(item["invalid"] for item in items),greedy_conflicts=0)
            for (a,p,s,k,r),items in obs.items()]
    vs.save(args.out,tables,dict(**meta,source=modules,groups=384,panel=dict(groups=384),arms=arms,
            command=[sys.executable,"-B","-m","lt.fit_deployment",*sys.argv[1:]],numpy=np.__version__,
            bootstrap=fc.DRAWS,seed=fc.SEED,elapsed=time.monotonic()-start))
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
