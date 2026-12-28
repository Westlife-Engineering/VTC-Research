"""A14b. Deploy only the fixed A9/A14 final pair, anchored by A11 at seed 42."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import recipe_deployment as rd, tail_probe as tp, tail_seeds as ts
from .control_score import read, stable
from .dispatch import EXP, new
from .exposure_audit import expect
from .fit_deployment import fc, fit_read, nr, nt, vs
from .locks import ROOT, digest
from .recipe_budget import A11, A11_SHA
from .score_io import FIELDS, check

PLAN = "c1b483b3853f0b007236038705391312795d0acd04d91fc7a1df357b142e5bef"
TRAIN = ROOT/"scores/a14-training"
SEEDS = (42,17,2026)
MODES = ("base","tail_cosine")
BUDGETS = {"16":(16,), "64":(64,), "both":(16,64)}


def historical():
    check(digest(EXP/"records/TAIL-DEPLOYMENT.md")==PLAN and digest(A11/"summary.json")==A11_SHA,
          "A14b plan or A11 acceptance")
    old = read(A11/"summary.json")
    expect(old,groups=384,bootstrap=fc.DRAWS,seed=fc.SEED,tokenizer=vs.rs.TOKENIZER)
    core = ("fit_deployment","fit_read","network_rank","network_tune","selector_audit","field_order",
            "control_score","reference_score","score_io","score","fit_choice","recipe_deployment")
    expect(old["source"],**tp.modules(core))
    check(digest(A11/"effects.csv")==old["outputs"]["effects.csv"],"A11 effects changed")
    for p,f in zip(nr.PANELS,old["files"][:2],strict=True):
        path = ROOT/"manifests"/(p+".jsonl")
        expect(f,path=str(path),sha256=digest(path),rows=192)
    return old


def endpoint(a,s,owner,point):
    d = ts.run_dir(point["run"])
    path = d/"step-00384.pt"
    c,_ = fit_read.receipt(d,"train")
    expect(c,label=owner,arch=a,seed=s,panels=[ts.PANEL],k=64,env_hash=ts.ft.ENV)
    expect(read(d/"result.json"),step=384,total_steps=384,stream=ts.rt.STREAM,model_hash=point["model"])
    check(path.resolve()==path and digest(path)==point["file"] and
          fit_read.weight(path,owner,a,384)==(point["model"],point["file"]),"final checkpoint "+owner)
    return dict(owner=owner,init=str(path),init_sha256=point["file"],model=point["model"])


def parents(old,training):
    """The training-only validator binds A14 to A9, including step 288 and both step-384 hashes."""
    controls = read(Path(training["a9"])/"summary.json")["runs"]
    sources = {}
    for a,m in product(rd.NETS,MODES):
        owner = rd.owner(a,m,384)
        ref, = [r for r in old["training"] if r["owner"]==owner]
        path = Path(ref["init"])
        d = ts.run_dir(path.parent.name)
        expect(ref,registration=digest(ts.REGISTER/(d.name+".json")),evidence=digest(d/"evidence.json"),
               config=digest(d/"config.json"),stream=ts.rt.STREAM)
        point = dict(run=d.name,model=ref["model"],file=ref["init_sha256"])
        if m=="base":
            expect(controls[owner]["saved"]["384"],run=d.name,file=point["file"],weights=point["model"])
        else:
            check((d.name,ref["evidence"])==ts.A8[a],"A11 vs A14 seed-42 anchor")
        src = endpoint(a,42,owner,point)
        expect(ref,**src)
        sources[a,42,m] = src
    for a,s in ts.CELLS:
        tail = f"A14-tail-{a}-{s}"
        report = training["reports"][tail]
        control = ts.seed.owner(a,"original",s)
        prefix = report["prefix"]
        fork = ts.run_dir(prefix["run"])/"step-00288.pt"
        check(fork.resolve()==fork and digest(fork)==prefix["file"],"changed shared prefix")
        for m,name,point in (("base",control,report["control"]),("tail_cosine",tail,report["saved"]["384"])):
            expect(point,label=name)
            parts = controls[name]["runs"] if m=="base" else report["runs"]
            check([ts.run_dir(p["run"]) for p in parts]==ts.ft.chain(ts.run_dir(point["run"])),
                  "training chain "+name)
            for p in parts:
                d = ts.run_dir(p["run"])
                expect(p,register=digest(ts.REGISTER/(d.name+".json")),evidence=digest(d/"evidence.json"))
            sources[a,s,m] = endpoint(a,s,name,point)
    check(len({v["full_exposure"]["input_trace"] for v in training["reports"].values()})==1,
          "A14 input drift")
    check(len(sources)==12 and all(len({r[k] for r in sources.values()})==12
          for k in ("init","init_sha256","model")),"duplicate endpoint")
    return sources


def label(a,s,m,k):
    return rd.label(a,m,384,k) if s==42 else f"A14b-{k}-{m}-{a}-{s}"


def configuration(k,sources,training_hash):
    check(k in nt.KS,"budget")
    common = dict(action="eval",seed=42,deterministic=True,require_cache=True,fields=list(FIELDS),
                  k=k,micro_eval=4,panels=list(nr.PANELS),routes=list(nt.ROUTES),a14b_plan=PLAN,
                  a11_sha256=A11_SHA,tail_training=str(TRAIN),tail_training_sha256=training_hash)
    jobs = []
    for (a,s),m in product(ts.CELLS,MODES):
        src = sources[a,s,m]
        jobs.append(dict(label=label(a,s,m,k),adapter=f"a14b_{m}_{a}_{s}",arch=a,training_seed=s,
                         training_owner=src["owner"],init=src["init"],init_sha256=src["init_sha256"],
                         parents=[Path(src["init"]).parent.name]))
    return dict(batch=f"A14b.{k}",common=common,jobs=jobs)


def validate(c,spec,manifests):
    job, = [j for j in spec["jobs"] if j["label"]==c["label"]]
    expected = {**ts.HOST,**spec["common"],**job,"manifests":manifests}
    check(set(c)==expected.keys()|ts.META and tp.identical({k:c[k] for k in expected},expected)
          and 0<c["soft_limit"]<=1580,"unexpected A14b settings")


def collect(old,sources,specs):
    files,trace,runs,configs = [],defaultdict(dict),[],{}
    panels = nr.load_panels(ROOT/"manifests",nr.PANELS,1,files)
    rows = panels["dev1"]+panels["dev2"]
    check(files==old["files"][:2] and len({r["object_id"] for r in rows})==384
          and all(r["role"]=="design" and r["support_role"]=="bank" for r in rows)
          and all(Counter(r["visibility"] for r in p)==dict(visible=96,normal=48,invisible=48)
                  for p in panels.values()),"A11 design panels")
    for key,ref in (("group_id","support_group_ids"),("view_id","support_view_ids"),
                    ("image_sha256","support_sha256s")):
        ids = {r[key] for r in rows}
        check(len(ids)==384 and ids.isdisjoint(r[ref][0] for r in rows),"overlap "+key)
    manifests = {f["path"]:f["sha256"] for f in files}
    for k,spec in specs.items():
        check(tp.identical(read(EXP/f"configs/a14b-{k}.json"),spec),"plan changed")
    ids = rd.fd.registrations({j["label"]:k for k,spec in specs.items() for j in spec["jobs"]})
    prior = {r["label"]:r for r in old["runs"]}
    tok,obs = fit_read.tokenizer(),{}
    for k,s,a,m in product(specs,SEEDS,rd.NETS,MODES):
        name = label(a,s,m,k)
        src = sources[a,s,m]
        d = ts.run_dir(prior[name]["run_id"] if s==42 else ids[name])
        c,result,proof = vs.registered(d,ROOT,EXP)
        expect(c,label=name,k=k,arch=a,init=src["init"],init_sha256=src["init_sha256"],
               panels=list(nr.PANELS),manifests=manifests,env_hash=ts.ft.ENV)
        if s!=42:
            validate(c,specs[k],manifests)
            stable(configs,k,nt.planned(EXP,c,f"a14b-{k}"),"config")
            index = read(Path(c["source_dir"])/"sha256.json")
            expect(index,**{f:ts.CODE[f] for f in ("lt/host.py","lt/learn.py","lt/routes.py","lt/data.py")})
        parent = Path(src["init"]).parent.name
        card = read(ts.REGISTER/(d.name+".json"))
        expect(card,parent_run_ids=c["parents"],command=read(d/"request.json")["command"])
        expect(card["acceptance"],weights=src["model"])
        expect(result,processed=384,cache_hits=768,cache_writes=0,weights=src["model"])
        check(parent in c["parents"] and nr.definitions(c,True)==old["definitions"],"parent or adapter")
        job = d,c,proof,c["adapter"],list(nt.ROUTES)
        raw,run = vs.ingest(job,ROOT,panels,files,tok,trace,None)
        expect(run,batches=[4])
        expect(run["protocol"],weights=src["model"])
        run.update(arch=a,mode=m,step=384,owner=src["owner"],parent=parent)
        if s==42:
            check(run==prior[name],"changed A11 endpoint "+name)
        runs.append(dict(run,training_seed=s))
        for route,pred in raw.items():
            obs[k,s,a,m,route] = [rd.fd.observe(row,pred) for row in rows]
        print(name,d.name,"verified",flush=True)
    layout = {key:nr.trace_hash(trace[key]) for key in ("support","query","position")}
    check(layout["support"]==old["trace"]["support"] and (len(specs)==1 or layout==old["trace"]),
          "A11 layout mismatch")
    return panels,obs,dict(files=files,runs=runs,configuration=configs,trace=layout)


def comparisons(x,budgets):
    """Keep the same case order through every contrast, including the seed average."""
    cells = {}
    for k in budgets:
        for a in rd.NETS:
            for r in nt.ROUTES:
                cells[k,a,r] = np.array([[x[k,s,a,m,r] for s in SEEDS] for m in MODES])
            cells[k,a,"change"] = cells[k,a,"wide"]-cells[k,a,"div"]
        for e in (*nt.ROUTES,"change"):
            cells[k,"t320-m512",e] = cells[k,"t320",e]-cells[k,"m512",e]
    if len(budgets)==2:
        for a,e in product((*rd.NETS,"t320-m512"),(*nt.ROUTES,"change")):
            cells["16-64",a,e] = cells[16,a,e]-cells[64,a,e]
    for (k,a,e),pair in cells.items():
        for s,(before,after) in zip(SEEDS,pair.transpose(1,0,2),strict=True):
            yield (k,a,e,s),before,after
        yield (k,a,e,"mean"),*pair.mean(axis=1)


def analyze(panels,obs,budgets,draws=fc.DRAWS):
    rows = panels["dev1"]+panels["dev2"]
    check(set(obs)==set(product(budgets,SEEDS,rd.NETS,MODES,nt.ROUTES))
          and all(len(seq)==len(rows) for seq in obs.values()),"incomplete or unpaired arms")
    status = np.array([r["visibility"] for r in rows])
    products = np.array([r["category"] for r in rows])
    idx,cut = np.arange(len(rows)),len(panels["dev1"])
    effects = []
    for panel,ids in (("pooled",idx),("dev1",idx[:cut]),("dev2",idx[cut:])):
        for subset,metrics in nr.OUTCOMES.items():
            ii = ids[status[ids]==subset]
            for metric in metrics:
                x = {key:np.array([seq[i][metric] for i in ii],float) for key,seq in obs.items()}
                check(np.isin(list(x.values()),[0,1]).all(),"invalid binary outcome")
                pairs = list(comparisons(x,budgets))
                delta = np.column_stack([right-left for _,left,right in pairs])
                reps = nr.bootstrap(delta,products[ii],draws,fc.SEED)
                check(reps is not None and reps.shape==(draws,len(pairs)),"product resampling")
                for ((k,a,e,s),left,right),d,boot in zip(pairs,delta.T,reps.T,strict=True):
                    binary = k in budgets and a in rd.NETS and e in nt.ROUTES and s in SEEDS
                    lo,hi = fc.ci(boot)
                    effects.append(dict(panel=panel,metric=metric,subset=subset,k=k,arch=a,effect=e,seed=s,
                        n=len(ii),products=len(set(products[ii])),draws=draws,before=float(left.mean()),
                        after=float(right.mean()),delta=float(d.mean()),lo=lo,hi=hi,
                        before_count=int(left.sum()) if binary else None,
                        after_count=int(right.sum()) if binary else None,
                        up=int((d>0).sum()) if binary else None,down=int((d<0).sum()) if binary else None))
    primary = [r for r in effects if r["panel"]=="pooled" and r["subset"]=="visible" and r["metric"]=="singles"]
    return dict(primary=primary,effects=effects)


def replay(effects,old):
    def key(r):
        return tuple(str(r[f]) for f in ("panel","metric","subset","arch","k","effect"))
    current = {key(r):r for r in effects if r["seed"]==42 and r["arch"] in rd.NETS and r["k"] in nt.KS}
    for row in old:
        if row["policy"]!="tail_cosine" or row["reference"] or key(row) not in current:
            continue
        result = current.pop(key(row))
        for f in ("before","after","delta","lo","hi","n","products","draws","up","down"):
            if result[f] is not None:
                check(abs(float(row[f])-result[f])<1e-12,"A11 mismatch "+str(key(row))+" "+f)
    check(not current,"missing A11 comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-configs",action="store_true")
    mode.add_argument("--out",type=Path)
    parser.add_argument("--budget",choices=BUDGETS)
    args = parser.parse_args()
    start = time.monotonic()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="" and
          set(os.sched_getaffinity(0))<=set(range(52,56)),"CPU allocation")
    if args.out:
        check(args.out.parent==ROOT/"scores" and args.out.resolve()==args.out and not args.out.exists()
              and not args.out.is_symlink(),"fresh scores directory required")
    budgets = BUDGETS[args.budget or ("both" if args.write_configs else "16")]
    old = historical()
    check(digest(ROOT/"provenance/model.json")==ts.ft.HOST and digest(ROOT/"provenance/pip.freeze")==ts.ft.ENV,
          "model or environment")
    h = digest(TRAIN/"summary.json")
    training = tp.training(TRAIN)
    sources = parents(old,training)
    check(digest(TRAIN/"summary.json")==h and digest(Path(training["a9"])/"summary.json")==training["a9_sha256"],
          "training receipt changed")
    specs = {k:configuration(k,sources,h) for k in budgets}
    if args.write_configs:
        for k,spec in specs.items():
            path = EXP/f"configs/a14b-{k}.json"
            if not path.exists():
                new(path,spec)
            check(path.resolve()==path and tp.identical(read(path),spec),"existing plan differs")
            print(path,digest(path),len(spec["jobs"]))
        return
    panels,obs,meta = collect(old,sources,specs)
    tables = analyze(panels,obs,budgets)
    with (A11/"effects.csv").open() as f:
        replay(tables["effects"],csv.DictReader(f))
    check(all(r["n"]==192 and r["products"]==24 for r in tables["primary"]),"visible denominator")
    modules = tp.modules((*old["source"],"tail_deployment","tail_probe","tail_seeds","recipe_budget"))
    arms = [dict(k=k,kq=k,kr=[16],arch=a,mode=m,route=r,training_seed=s,label=label(a,s,m,k),
                 invalid=sum(v["invalid"] for v in seq),greedy_conflicts=0)
            for (k,s,a,m,r),seq in obs.items()]
    vs.save(args.out,tables,dict(**meta,source=modules,groups=384,panel=dict(groups=384),arms=arms,
        bootstrap=fc.DRAWS,seed=fc.SEED,budgets=budgets,training_seeds=SEEDS,preregistration=PLAN,
        a11=str(A11),a11_sha256=A11_SHA,a9=training["a9"],a9_sha256=training["a9_sha256"],
        a14=str(TRAIN),a14_sha256=h,tokenizer=old["tokenizer"],definitions=old["definitions"],
        command=[sys.executable,"-B","-m","lt.tail_deployment",*sys.argv[1:]],
        numpy=np.__version__,elapsed=time.monotonic()-start))
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
