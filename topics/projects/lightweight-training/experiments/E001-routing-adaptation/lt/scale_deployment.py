"""DScale6. Fixed final checkpoints on the reused A6c design objects only."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_deployment as fd, recipe_deployment as rd
from . import scale_fork as sf, view_fork as vf, large_fork as lf
from .control_score import read, stable
from .dispatch import EXP, new
from .fit_deployment import fc, fp, fit_read, nr, nt, vs
from .locks import ROOT, digest
from .score_io import FIELDS, check

PLAN = "a451ea280032fbf903992334722d2009f1fa642133be238bfe66a8376ff4e3a7"
RECEIPT = "8d68e1d0cca90a20ce7063601ccdf9ce56e312c0601ba1cf462375269fe7400b"
NETS = ("m512","t320")
PARTS = {"dscale3":("new","replay","camera"), "dscale4":vf.ARMS, "dscale5":lf.ARMS}
FORKS = {"dscale3":sf, "dscale4":vf, "dscale5":lf}
MODES = {part+"_"+arm:(part,arm) for part,arms in PARTS.items() for arm in arms}
SHORT, LONG = "dscale3_replay", "dscale5_replay"


def policies(part=None,score=False):
    check(part is None or part in PARTS,"unknown training group")
    controls = (SHORT,) if score and part=="dscale4" else ()
    return ("base",*controls,*(m for m,(p,_) in MODES.items() if not part or p==part))


def step(m):
    return 384 if m=="base" else FORKS[MODES[m][0]].END


def mapping(modes):
    return {(a,m):(a,m,step(m)) for a in NETS for m in modes}


def owner(a,m):
    if m=="base":
        return fp.source(a,"original",384)
    part,arm = MODES[m]
    return f"DScale{part[-1]}-{arm}-{a}"


def label(a,m,t,k):
    check(a in NETS and k in nt.KS and type(t) is int and t==step(m),"fixed endpoint")
    return fd.label(a,"original",t,k) if m=="base" else f"DScale6-{k}-{m}-{a}-{t}"


def historical():
    check(digest(EXP/"records/SCALE-DEPLOYMENT.md")==PLAN and rd.RECEIPT==RECEIPT
          and digest(rd.A6C/"summary.json")==RECEIPT,"DScale6 or A6c lock")
    old = read(rd.A6C/"summary.json")
    check((old["seed"],old["bootstrap"])==(fc.SEED,fc.DRAWS)==(20261228,2000)
          and old["groups"]==384 and tuple(nt.ROUTES)==("wide","div") and nt.KS==(16,64)
          and len(MODES)==10 and (sf.END,vf.END,lf.END)==(672,672,1152),"deployment lock")
    return old


def isolated(book,rows):
    for field,support,queries,refs in (("group_id","support_group_ids","objects","ref_objects"),
                                      ("view_id","support_view_ids","images","refs")):
        dev = {r[field] for r in rows} | {r[support][0] for r in rows}
        check(dev.isdisjoint(book.keys[queries] | book.keys[refs]),"training/development overlap "+field)


def sources(modes,rows):
    """Audit all linked segments without consulting any choice or training-domain predictions."""
    parents,links,traces = {},{},{}
    names = {owner(a,m) for a,m in mapping(modes)}
    ids = fd.registrations(dict.fromkeys(names))
    for a,m,t in mapping(modes).values():
        name = owner(a,m)
        d = ROOT/"runs"/ids[name]
        path = d/f"step-{t:05d}.pt"
        model,h = fit_read.weight(path,name,a,t)
        stable(links,(a,m),(d.name,h,model),"training link")
        parent = parents[a,m,t] = dict(arch=a,mode=m,step=t,owner=name,init=str(path),
                                      init_sha256=h,model=model,runs=[d.name])
        if m=="base":
            base,c,_ = sf.locked_parent(a)
            check(base==d and c["label"]==name and read(d/"result.json")["model_hash"]==model,
                  "A6c training parent")
            continue
        fork = FORKS[MODES[m][0]]
        summary,evidence,_,book,_ = fork.audit(d)
        isolated(book,rows)
        sf.fit.expect(summary,label=name,arch=a,steps=t-fork.FORK,full_steps=t,
                      nonzero_lr=t-fork.FORK,measured_changes=t-fork.FORK,full_nonzero_lr=t)
        sf.fit.expect(evidence["checkpoints"][t],candidate=True,run=d.name,file=h,model=model)
        sf.fit.expect(evidence["full_exposure"],events=t*8,questions=t*24)
        stable(traces,m,evidence["full_exposure"]["input_trace"],"cross-network input trace")
        prefix = evidence["prefix"]
        runs = []
        if fork is lf:
            stable(links,(a,"dscale3_new"),(prefix["parent"],prefix["checkpoint"],prefix["weights"]),
                   "DScale3-new ancestor")
            runs = [s["run"] for s in prefix["segments"]]
            prefix = prefix["prefix"]
        stable(links,(a,"base"),(prefix["parent"],prefix["checkpoint"],prefix["weights"]),"384 ancestor")
        parent.update(summary=summary,exposure=evidence["full_exposure"],stream=evidence["stream"],
                      runs=[prefix["parent"],*runs,*[s["run"] for s in evidence["segments"]]])
        print(name,d.name,"training verified",flush=True)
    return parents


def configurations(modes,parents):
    specs = {}
    for a,m,t,k in rd.cells(mapping(modes)):
        if m=="base":
            continue
        part = MODES[m][0]
        file = f"dscale6-{k}-{part}"
        common = dict(action="eval",deterministic=True,require_cache=True,fields=list(FIELDS),
                      k=k,micro_eval=4,panels=list(nr.PANELS),routes=list(nt.ROUTES),
                      taps=[16],slots=[0],ref_k=[16],scale_deployment=PLAN)
        spec = specs.setdefault(file,dict(batch=f"DScale6.{k}.{part}",common=common,jobs=[]))
        parent = parents[a,m,t]
        spec["jobs"].append(dict(label=label(a,m,t,k),adapter=f"dscale6_{m}_{a}_{t}",arch=a,
                                init=parent["init"],init_sha256=parent["init_sha256"]))
    return specs


def prepare(part,score=False):
    old = historical()
    files = []
    panels,rows,_ = fd.development(files)
    check(files[:2]==old["files"][:2],"development manifest mismatch")
    modes = policies(part,score)
    parents = sources(modes,rows)
    jobs = rd.historical_jobs(mapping(("base",)),old)
    check(len(jobs)==4,"A6c baseline coverage")
    for cell,job in jobs.items():
        rd.validate_job(cell,job,parents,old)
    specs = configurations(modes,parents)
    return old,files,panels,modes,parents,jobs,specs


def planned(specs):
    """DScale4-only scoring needs just the replay rows from each frozen DScale3 shard."""
    plans = {}
    for file,spec in specs.items():
        saved = read(EXP/"configs"/(file+".json"))
        extra = file.endswith("-dscale3") and len(spec["jobs"])==len(NETS)
        check(saved==spec or (extra and saved["batch"]==spec["batch"] and saved["common"]==spec["common"]
              and len(saved["jobs"])==6 and all(j in saved["jobs"] for j in spec["jobs"])),
              "plan differs "+file)
        for j in spec["jobs"]:
            plans[j["label"]] = file
    return plans


def evaluation(cell,d,file,parents,old,configs):
    a,m,t,k = cell
    c,res,proof = vs.registered(d,ROOT,EXP)
    stable(configs,file,nt.planned(EXP,c,file),"configuration")
    allowed = (fp.COMMON-{"fit_choice","fit_choice_sha256"}) | set((
        "init init_sha256 routes arch adapter require_cache micro_eval scale_deployment").split())
    parent = parents[a,m,t]
    card = read(EXP/"results/runs"/(d.name+".json"))
    check(set(c)<=allowed and c["label"]==label(*cell) and c["scale_deployment"]==PLAN
          and c["manifests"]=={f["path"]:f["sha256"] for f in old["files"][:2]}
          and c["init"]==parent["init"] and c["init_sha256"]==parent["init_sha256"]
          and card["parent_run_ids"]==c["parents"]==[Path(parent["init"]).parent.name]
          and (c["start"],c["stop"],c["stride"])==(0,None,1) and nr.definitions(c,True)==old["definitions"]
          and c["env_hash"]==old["runs"][0]["protocol"]["env_hash"]
          and res["weights"]==parent["model"]==card["acceptance"]["weights"]
          and (res["processed"],res["cache_hits"],res["cache_writes"],res["predictions"])==(384,768,0,3072),
          "deployment "+c["label"])
    return d,c,proof


def cost(run,action):
    d = ROOT/"runs"/run
    c,res,exit_info = (read(d/f) for f in ("config.json","result.json","exit.json"))
    card = read(EXP/"results/runs"/(run+".json"))
    check(c["action"]==action and digest(d/"evidence.json")==card["evidence"][0]["sha256"]
          and exit_info["status"]==card["status"] and 0<res["wall_s"]<=exit_info["seconds"],"run cost")
    return dict(run=run,label=c["label"],action=action,status=card["status"],arch=c["arch"],k=c["k"],
                routes=",".join(c["routes"]),new_eval=int(c["label"].startswith("DScale6-")),
                process_s=exit_info["seconds"],wall_s=res["wall_s"],optimizer_s=res.get("optimizer_s"),
                predictions=res.get("predictions"),peak_bytes=res["peak_bytes"],cache_hits=res["cache_hits"],
                cache_writes=res["cache_writes"],evidence=card["evidence"][0]["sha256"])


def collect(old,files,panels,modes,parents,jobs,specs):
    plans = planned(specs)
    ids = fd.registrations(plans)
    tok = fit_read.tokenizer()
    rows = panels["dev1"]+panels["dev2"]
    runs,configs,obs,trace,ends = [],{},{},defaultdict(dict),[]
    costs = [cost(r,"train") for r in sorted({r for p in parents.values() for r in p["runs"]})]
    for cell in rd.cells(mapping(modes)):
        a,m,t,k = cell
        name = label(*cell)
        if m=="base":
            job = rd.validate_job(cell,jobs[cell],parents,old)
        else:
            d,c,proof = evaluation(cell,ROOT/"runs"/ids[name],plans[name],parents,old,configs)
            job = d,c,proof,c["adapter"],list(nt.ROUTES)
        raw,run = vs.ingest(job,ROOT,panels,files,tok,trace,None)
        source = parents[a,m,t]
        check(run["protocol"]["weights"]==source["model"] and run["batches"]==[4],"weight or B4")
        for route,pred in raw.items():
            obs[(*cell,route)] = [fd.observe(row,pred) for row in rows]
        ends.append(dict(arch=a,mode=m,step=t,k=k,label=name,run=job[0].name,
                         parent=Path(source["init"]).parent.name,checkpoint_sha256=source["init_sha256"],
                         weights=source["model"]))
        costs.append(cost(job[0].name,"eval"))
        runs.append(run)
        print(name,job[0].name,"verified",flush=True)
    layout = {key:nr.trace_hash(trace[key]) for key in ("query","position","support")}
    check(layout==old["trace"] and len(costs)==len({r["run"] for r in costs}),"layout or duplicated cost")
    meta = dict(files=files,runs=runs,configuration=configs,trace=layout,tokenizer=vs.rs.TOKENIZER,
                training=list(parents.values()),definitions=old["definitions"],preregistration=PLAN,
                a6c=str(rd.A6C),a6c_sha256=RECEIPT)
    return obs,ends,costs,meta


def controls(m):
    if m=="base":
        return ()
    replay = LONG if MODES[m][0]=="dscale5" else SHORT
    return ("base",) + ((replay,) if replay!=m else ()) + (
        ("dscale5_camera",) if m=="dscale5_newnormal" else ())


def contrasts(data,modes):
    """Same ordered objects and product draws for both routes and all checkpoints."""
    for k in nt.KS:
        for m in modes:
            for control in ("",*controls(m)):
                changes = {}
                for a in NETS:
                    def routes(mode):
                        return tuple(data[a,mode,step(mode),k,r] for r in ("div","wide"))
                    div,wide = routes(m)
                    if control:
                        d0,w0 = routes(control)
                        pairs = dict(change=(w0-d0,wide-div),wide=(w0,wide),div=(d0,div))
                    else:
                        pairs = dict(gap=(div,wide))
                    for name,(left,right) in pairs.items():
                        changes[a,name] = right-left
                        yield (a,m,k,name,control,""),(left,right)
                for name in pairs:
                    yield ("t320",m,k,name,control,"m512"),(changes["m512",name],changes["t320",name])


def cases(panels,obs,modes):
    for cell in rd.cells(mapping(modes)):
        a,m,t,k = cell
        for i,row in enumerate(panels["dev1"]+panels["dev2"]):
            info = dict(arch=a,mode=m,step=t,k=k,panel="dev1" if i<len(panels["dev1"]) else "dev2",
                        product=row["category"],group_id=row["group_id"],visibility=row["visibility"])
            for field in ("singles","vis_alarm","joint_strict"):
                for r in nt.ROUTES:
                    info[r+"_"+field] = obs[(*cell,r)][i].get(field)
            yield info


def products(panel,metric,subset,x,groups,visible,cells):
    index = {key:i for i,key in enumerate(cells)}
    for name in np.unique(groups):
        mask = groups==name
        values = x[mask]
        if metric=="auc":
            means = [fc.auroc(visible[mask],v) for v in values.T]
        else:
            means = values.mean(0)
        for a,m,t,k,r in cells:
            if r!="wide":
                continue
            i,j = index[a,m,t,k,"div"],index[a,m,t,k,"wide"]
            delta = values[:,j]-values[:,i]
            binary = metric not in ("ce","auc")
            yield dict(panel=panel,product=name,metric=metric,subset=subset,n=len(values),
                       arch=a,mode=m,step=t,k=k,div=means[i],wide=means[j],
                       gap=None if means[i] is None else means[j]-means[i],
                       up=int((delta>0).sum()) if binary else None,down=int((delta<0).sum()) if binary else None)


def analyze(panels,obs,modes,draws=fc.DRAWS,seed=fc.SEED):
    check(set(obs)=={(*cell,r) for cell in rd.cells(mapping(modes)) for r in nt.ROUTES}
          and all(set(controls(m))<=set(modes) for m in modes),"deployment coverage")
    rows = panels["dev1"]+panels["dev2"]
    check(len(rows)==len({r["group_id"] for r in rows}) and all(len(items)==len(rows) for items in obs.values()),
          "physical object pairing")
    status = np.array([r["visibility"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    idx,cut = np.arange(len(rows)),len(panels["dev1"])
    counts,effects,by_product = [],[],[]
    for panel,ids in (("pooled",idx),("dev1",idx[:cut]),("dev2",idx[cut:])):
        for metric,subset,ii in rd.measures(status,ids):
            field = "vis_score" if metric=="auc" else metric
            binary = metric not in ("auc","ce")
            x = np.array([[items[i][field] for items in obs.values()] for i in ii],float)
            check(np.isfinite(x).all() and (not binary or np.isin(x,[0,1]).all()),"invalid data")
            visible = status[ii]=="visible"
            if metric=="auc":
                point,reps = nr.auc_replicates(x,visible,groups[ii],draws,seed)
            else:
                point,reps = x.mean(axis=0),nr.bootstrap(x,groups[ii],draws,seed)
            check(reps is not None and reps.shape==(draws,len(obs)),"product resampling")
            by_product.extend(products(panel,metric,subset,x,groups[ii],visible,obs))
            meta = dict(panel=panel,metric=metric,subset=subset,n=len(ii),
                        products=len(set(groups[ii])),draws=draws)
            for j,(a,m,t,k,r) in enumerate(obs):
                counts.append(dict(**meta,arch=a,mode=m,step=t,k=k,route=r,
                                   count=int(x[:,j].sum()) if binary else None,value=point[j]))
            data = dict(zip(obs,np.vstack([point,reps]+([x] if binary else [])).T,strict=True))
            for (a,m,k,name,control,ref),(before,after) in contrasts(data,modes):
                change = after-before
                lo,hi = fc.ci(change[1:1+draws])
                effects.append(dict(**meta,arch=a,policy=m,step=step(m),k=k,effect=name,control=control,
                    reference=ref,before=before[0],after=after[0],delta=change[0],lo=lo,hi=hi,
                    up=int((change[1+draws:]>0).sum()) if binary else None,
                    down=int((change[1+draws:]<0).sum()) if binary else None))
    primary = [r for r in effects if r["panel"]=="pooled" and r["metric"]=="singles"
               and r["subset"]=="visible" and r["effect"]=="change" and r["control"] in (SHORT,LONG)]
    return dict(counts=counts,effects=effects,primary=primary,products=by_product,cases=list(cases(panels,obs,modes)))


def write_configs(specs):
    paths = {file:EXP/"configs"/(file+".json") for file in specs}
    for file,path in paths.items():
        check(not path.is_symlink() and (not path.exists() or read(path)==specs[file]),"existing plan differs "+file)
    for file,path in paths.items():
        if not path.exists():
            new(path,specs[file])
        print(path,digest(path))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--write-configs",action="store_true")
    mode.add_argument("--out",type=Path)
    cli.add_argument("--part",choices=PARTS)
    args = cli.parse_args()
    start = time.monotonic()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and
          set(os.sched_getaffinity(0))<=set(range(32,36)),"CPU allocation")
    if args.out:
        check(args.out.parent==ROOT/"scores" and args.out.resolve()==args.out and not args.out.exists()
              and not args.out.is_symlink(),"fresh score directory required")
    plan = prepare(args.part,score=bool(args.out))
    old,_,panels,modes,_,_,specs = plan
    print("A6c",4,"planned",{file:len(s["jobs"]) for file,s in specs.items()},flush=True)
    if args.preflight:
        return
    if args.write_configs:
        write_configs(specs)
        return
    obs,ends,costs,meta = collect(*plan)
    tables = analyze(panels,obs,modes)
    rd.baseline_replay(tables["effects"],old)
    expected = sum(m not in ("base",SHORT,LONG) for m in modes)*6
    check(len(tables["primary"])==expected and all(r["products"]==24 and r["n"]==192
          for r in tables["primary"]),"primary coverage")
    tables.update(endpoints=ends,cost=costs)
    modules = {n:digest(Path(__file__).with_name(n+".py")) for n in (
        *old["source"],"recipe_deployment","scale_deployment","scale_fork","view_fork","large_fork",
        "view_diversity","supervision_ledger","fit_training","schedule_train","continuation","locks","dispatch")}
    arms = [dict(arch=a,mode=m,step=t,k=k,kq=k,kr=[16],route=r,label=label(a,m,t,k),
                 invalid=sum(item["invalid"] for item in items),greedy_conflicts=0)
            for (a,m,t,k,r),items in obs.items()]
    vs.save(args.out,tables,dict(**meta,source=modules,part=args.part,groups=384,panel=dict(groups=384),arms=arms,
            command=[sys.executable,"-B","-m","lt.scale_deployment",*sys.argv[1:]],numpy=np.__version__,
            bootstrap=fc.DRAWS,seed=fc.SEED,elapsed=time.monotonic()-start))
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
