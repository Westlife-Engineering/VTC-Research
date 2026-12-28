"""A14. Reuse the A8 cosine suffix on the original, fully audited A9 trajectories."""
import argparse
import ast
from contextlib import ExitStack, contextmanager
import gzip
import importlib.util
from itertools import chain
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from . import continuation, data, fit_training as ft, rate_training as rt, schedule_train as st
from . import seed_training as seed, supervision_ledger as sl
from .exposure_audit import expect, read
from .fit_choice import save
from .locks import ROOT, digest
from .records import EXP, REGISTER, RUNS, new
from .score_io import check

SPEC = "configs/a14-train.json"
PANEL = "a2_original_3072"
MANIFEST = ROOT/"manifests"/(PANEL+".jsonl")
ARCHES = ("m512", "t320")
CELLS = [(a,s) for s in (17,2026) for a in ARCHES]
A8 = {
    "m512": ("20261228T071917Z-gpu41-9ae20e58023c4c2aa28f047ebce4c9e0",
             "a3344f82c5180e968fcd372b96688e086a0097ae94dceacae1bc40d0b5bafee9"),
    "t320": ("20261228T071917Z-gpu41-2be718f0a3fd42639162582d5b8c4846",
             "673b5664b3aa2ae9a9403bb29eb5e4820d7f36d96bada5eacb9f332c2ed16ce6"),
}
CODE = {
    "lt/schedule_train.py":"f627d54b2d7d35bb2a17cd6282253992663f7336d4be23ea5d791eac6cc8c45f",
    "lt/learn.py":"518fda65dc1d9a1c582ecda6d65587835ca7bbaefc401f87a4c8e64429088010",
    "lt/host.py":"89a41af7800ed88d7cbb5b14749cf7c77fe789ee1c4259fbce7be88e56e6de8f",
    "lt/routes.py":"05f7808baaa505f78ea4ec4decd38b4466290203917dca4603a479ceb0c59ded",
    "lt/data.py":"d503b9a0240d22c9b5fcced89e6bc750b06b20c4f0260076d71742a84eecf7a1",
    "lt/continuation.py":"f115fc038ca3d877a3e7db2ff8d9209ab6d4df4fd48c3eb266eaaffed3f8df38",
    "configs/a8-fork.json":"cf51e87eacca049fe3988c831f5517775d6fe71f21d41783f08875fdbbfbc65f",
}
META = {"source_hash","source_dir","commit","soft_limit"}
COMMON = dict(action="train", fields=["vis","type","loc"], k=64, routes=ft.ROUTES,
              deterministic=True, epochs=1, objects_per_step=8, require_cache=True, panels=[PANEL],
              lr=1e-4, schedule="tail_cosine", tail_steps=96, warmup_steps=0,
              save_steps=[336,384], tail_seeds=True)
HOST = dict(precision="BF16 host / FP32 adapter", attention="sdpa", start=0, stop=None, stride=1,
            side=448, taps=[16], slots=[0], ref_k=[16], timeout_seconds=1740, env_hash=ft.ENV,
            model_revision=ft.REVISION, dataset_revision=ft.REAL, manifests={str(MANIFEST):ft.LOCKS[PANEL]})


def run_dir(rid):
    d = RUNS/rid
    check(re.fullmatch(r"\d{8}T\d{6}Z-gpu41-[0-9a-f]{32}",rid) and d.resolve()==d, "run URI")
    return d


def worker_api(src):
    names = {"snapshot","restore","optimizer","task_ce","seed_all","put","dump","note"}
    tree = ast.parse((src/"lt/worker.py").read_bytes())
    out = {n.name:ast.dump(n) for n in tree.body if getattr(n,"name",None) in names}
    check(names==out.keys(),"worker API")
    return out


def code(src, index, extra):
    for path,h in {**CODE,**extra}.items():
        check(digest(src/path)==h and (index is None or index[path]==h),"training code "+path)
    reference = Path(read(RUNS/A8["m512"][0]/"config.json")["source_dir"])
    check(digest(reference/"lt/worker.py")=="41d2468d5d3328bea3e13d857a284d932af3e83c79b950e8c5b43f65b75ea25e"
          and worker_api(src)==worker_api(reference),"A8 state or Task CE implementation")
    rt.check_training_code(src)


def source(c, extra):
    src = Path(c["source_dir"])
    check(src.resolve()==src and src.parent==ROOT/"provenance" and
          digest(src/"sha256.json")==c["source_hash"], "source index")
    index = read(src/"sha256.json")
    check(digest(src/"lt/worker.py")==index["lt/worker.py"], "worker snapshot")
    code(src,index,extra)


def rates(c):
    plan = sl.schedule_rates(c,384)
    check(st.identical(plan,st.rates(c,384)) and plan[:288]==[1e-4]*288 and
          plan[335]==5e-5 and plan[-1]==0 and all(a>b for a,b in zip(plan[287:],plan[288:])),
          "A8 schedule")
    return plan


def anchor(arch):
    rid,h = A8[arch]
    d = run_dir(rid)
    c = read(d/"config.json")
    check(digest(d/"evidence.json")==h,"A8 evidence")
    spec = read(EXP/"configs/a8-fork.json")
    job, = [j for j in spec["jobs"] if j["label"]=="A8-tail_cosine-"+arch]
    expected = {**HOST,**spec["common"],**job}
    check(st.identical({k:v for k,v in c.items() if k not in META},expected), "A8 config")
    source(c,{})
    reg = {n:read(REGISTER/(n+".json")) for n in [rid,*c["parents"]]}
    summary,proof,history,_,_ = sl.audit(d,reg)
    expect(summary,steps=96,nonzero_lr=95,measured_changes=95,events=768,questions=2304)
    check(proof["stream"]==rt.STREAM and [v["lr"] for v in history]==rates(c),"A8 training stream")
    # A9's receipt uses the full slot and source-group fingerprint, in addition
    # to the SL1 exposure trace. Recompute it from the registered A8 inputs.
    old = training_inputs([RUNS/c["parents"][0]])
    new = training_inputs([d])
    summary["reference_inputs"] = ft.state_hash([ft.state_hash([item[k] for k in
        ("slots","lengths","qids","supports")]) for item in chain((next(old) for _ in range(288*8)),new)])
    old.close()
    return summary,proof,history


def load_a9(path):
    check(path.parent==ROOT/"scores" and path.resolve()==path and
          (path/"summary.json").resolve()==path/"summary.json","A9 training receipt URI")
    s = read(path/"summary.json")
    check(s["preflight"] is False,"A9 training acceptance required")
    expect(s,preregistration=seed.PLAN,configs=seed.CONFIGS,modules=seed.modules(),
           manifests={p:ft.LOCKS[p] for p in ft.TRAIN},model=ft.HOST,env=ft.ENV)
    check(set(s["outputs"])=={"steps.csv","segments.csv","costs.csv"} and
          all(digest(path/k)==v for k,v in s["outputs"].items()),"A9 training tables")
    parents,jobs = seed.roster()
    reports = s["runs"]
    check(reports.keys()==parents.keys() | jobs.keys() | {"A1-"+a for a in seed.NETS},"A9 coverage")
    seed.compare({k:dict(v,saved={int(t):r for t,r in v["saved"].items()}) for k,v in reports.items()})
    return reports


def grid(path, reports):
    common = dict(COMMON,a9_training=str(path),a9_training_sha256=digest(path/"summary.json"))
    jobs = []
    for a,s in CELLS:
        name = seed.owner(a,"original",s)
        r = reports[name]
        expect(r,arch=a,seed=s,mode="original",panel=PANEL,steps=384,stream=rt.STREAM,
               unique=3072,presentations=3072,unique_labels=9216,labels=9216)
        snap = r["saved"]["288"]
        ids = [v["run"] for v in r["runs"]]
        check(len(ids)==len(set(ids)) and snap["run"] in ids and
              r["saved"]["384"]["run"]==ids[-1],"A9 fork lineage")
        run_dir(ids[-1])
        p = run_dir(snap["run"])/"step-00288.pt"
        jobs.append(dict(label=f"A14-tail-{a}-{s}",arch=a,seed=s,parents=list(dict.fromkeys([p.parent.name,ids[-1]])),
                         schedule_fork=str(p),schedule_fork_sha256=snap["file"]))
    return dict(batch="A14.train",common=common,jobs=jobs)


def recipes(spec):
    return {j["label"]:{**HOST,**spec["common"],**j} for j in spec["jobs"]}


def exact(c, job):
    expected = dict(job)
    if "resume" in c:
        path = Path(c["resume"])
        d = run_dir(path.parent.name)
        check(path.parent==d and path.resolve()==path and d.name not in job["parents"],"resume URI")
        old = read(d/"config.json")
        check(st.identical(continuation.protocol(old),continuation.protocol(c)),"resume protocol")
        expect(read(d/"exit.json"),status="incomplete",rc=75)
        result = read(d/"result.json")
        check(not result["complete"] and 288<result["step"]<384 and
              path.name==f"step-{result['step']:05d}.pt","resume interval")
        expected.update(parents=[*job["parents"],d.name],resume=str(path),resume_sha256=digest(path))
    check(c.keys()==expected.keys()|META and st.identical({k:c[k] for k in expected},expected)
          and type(c["soft_limit"]) in (float,int) and 0<c["soft_limit"]<=1580,"A14 recipe")


def parent_parts(report, job):
    parts = []
    for rec in report["runs"]:
        d = run_dir(rec["run"])
        c = read(d/"config.json")
        seed.validate(c,job)
        config = f"a9-train-{c['seed']}.json"
        source(c,{"configs/"+config:seed.CONFIGS[config]})
        info,files,_ = ft.receipt(d,c,rec==report["runs"][-1])
        expect(rec,**info)
        expect(files["stream.json"],sha256=rt.STREAM)
        parts.append(d)
    check(ft.chain(parts[-1])==parts,"A9 chain")
    for t in (288,384):
        ref = report["saved"][str(t)]
        d = run_dir(ref["run"])
        key = f"step-{t:05d}.pt"
        check(d in parts and digest(d/key)==read(d/"evidence.json")[key]["sha256"]==ref["file"],
              "A9 checkpoint")
    return parts


def precheck(c):
    check(__debug__ and c.get("tail_seeds") is True and c.get("action")=="train","A14 training")
    check(digest(MANIFEST)==ft.LOCKS[PANEL] and digest(ROOT/"provenance/model.json")==ft.HOST and
          digest(ROOT/"provenance/pip.freeze")==ft.ENV,"host or training manifest")
    src = Path(c["source_dir"])
    source(c,{SPEC:digest(EXP/SPEC),"lt/tail_seeds.py":digest(__file__)})
    spec = read(src/SPEC)
    path = Path(spec["common"]["a9_training"])
    reports = load_a9(path)
    check(st.identical(grid(path,reports),spec),"A14 grid")
    jobs = recipes(spec)
    check(c["label"] in jobs,"A14 label")
    exact(c,jobs[c["label"]])
    rates(c)
    name = seed.owner(c["arch"],"original",c["seed"])
    return parent_parts(reports[name],seed.roster()[1][name])


def private(module):
    """Parameterize a private module instance, keeping every public module unchanged."""
    spec = importlib.util.spec_from_file_location("lt._tail_"+module.__name__.split(".")[-1],module.__file__)
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    return instance


@contextmanager
def originals(parts):
    with ExitStack() as stack:
        yield chain.from_iterable(stack.enter_context(gzip.open(d/"inputs.jsonl.gz","rt")) for d in parts)


def scheduled(c, parts):
    """Only the parent binding changes. A8 itself checks every item against the A9 log."""
    parent = Path(c["schedule_fork"]).parent
    check(parent in parts and digest(c["schedule_fork"])==c["schedule_fork_sha256"],"fork file")
    m = private(st)
    m.ORIGINAL = {c["arch"]:(parent.name,digest(parent/"evidence.json"))}
    original = m.original

    def bind(config,order):
        if len(parts)==1:
            return original({k:v for k,v in config.items() if k not in
                             ("tail_seeds","a9_training","a9_training_sha256")},order)
        # A9 may have advanced across worker time limits. Keep its real 288 owner,
        # but expose all training input shards, in order, to the A8 reader.
        lo = 0
        for d in parts:
            result = read(d/"result.json")
            check(read(d/"stream.json")==order and result["initial_step"]==lo,"A9 order")
            actual = continuation.inputs(d,config,order,lo,result["step"])
            expect(result,training_routes=actual["routes"])
            lo = result["step"]
        check(lo==384,"A9 coverage")
        return parent,read(parent/"evidence.json")

    def open_log(path, mode, **kwargs):
        if path==parent/"inputs.jsonl.gz" and mode=="rt":
            return originals(parts)
        return gzip.open(path,mode,**kwargs)

    m.original = bind
    if len(parts)>1:
        m.gzip = SimpleNamespace(open=open_log)
    return m


def train(host, rows, c, out, start):
    parts = precheck(c)
    check(out.name not in c["parents"] and st.identical(rows,data.load_rows(MANIFEST)),
          "new run and locked training rows required")
    return scheduled(c,parts).train(host,rows,c,out,start)


def verify_update_times(updates, result):
    prev,peak = 0.,0
    for u in updates:
        check(0<u["seconds"]<=u["elapsed"]-prev+1e-6 and prev<u["elapsed"]<=result["wall_s"]
              and 0<u["peak"]<=result["peak_bytes"] and u["peak"]>=peak,"update time or peak memory")
        prev,peak = u["elapsed"],u["peak"]
    check(math.fsum(u["seconds"] for u in updates)<=result["optimizer_s"] and
          math.isclose(fmean(u["ce"] for u in updates),result["mean_ce"]),"step totals")


def displacement(origin, weights):
    check(list(origin)==list(weights),"parameter order")
    delta = {k:float((p.double()-origin[k].double()).norm()) for k,p in weights.items()}
    norm = lambda w: math.hypot(*(float(p.double().norm()) for p in w.values()))
    return dict(displacement=delta,norm=math.hypot(*delta.values()),parent_norm=norm(origin),
                parameter_norm=norm(weights))


def verify_movement(history, saved, state, control, fork):
    """Compare direct FP64 displacement and logged FP32 movement. Check RNG at both saves."""
    prefix = state["weights"]
    rng = ("random","numpy","torch","gpu")
    check(st.identical({k:state[k] for k in rng},{k:control[k] for k in rng}),"A9 RNG drift")
    suffix = history[288:]
    check(len(suffix)==96 and all(u["down"]>0 for u in suffix) and
          sum(u["update_norm"]>0 for u in suffix)==95,"suffix coverage")
    for u,v in zip(suffix,suffix[1:]):
        check(abs(v["param_norm"]-u["param_norm"])<=u["update_norm"]+1e-6*u["param_norm"],
              "inconsistent adjacent parameter norms")
    motion = {}
    for t,row in sorted(saved.items()):
        d = run_dir(row["run"])
        snap = torch.load(d/f"step-{t:05d}.pt",map_location="cpu",weights_only=False)
        check(all(st.identical(snap[k],state[k]) for k in rng),"suffix RNG drift")
        g, = snap["opt"]["param_groups"]
        ref, = state["opt"]["param_groups"]
        check(st.identical(g,dict(ref,lr=history[t-1]["lr"])) and
              st.identical(snap["scheduler"],dict(state["scheduler"],last_epoch=t,
                          _step_count=t+1,_last_lr=[g["lr"]])),"optimizer or scheduler changed")
        for i,p in enumerate(snap["weights"].values()):
            v = snap["opt"]["state"][i]
            check(p.dtype==v["exp_avg"].dtype==v["exp_avg_sq"].dtype==torch.float32
                  and torch.isfinite(p).all() and v["exp_avg_sq"].min()>=0,"FP32 state")
        m = displacement(prefix,snap["weights"])
        path = math.fsum(u["update_norm"] for u in history[288:t])
        check(0<m["norm"]<=path*(1+1e-6) and
              math.isclose(m["parent_norm"],suffix[0]["param_norm"],rel_tol=1e-6)
              and math.isclose(m["parameter_norm"],history[min(t,383)]["param_norm"],rel_tol=1e-6),
              "checkpoint displacement")
        if t==384:
            m["distance_to_constant"] = displacement(control["weights"],snap["weights"])["norm"]
            check(m["distance_to_constant"]>0,"unchanged control")
        if t==read(d/"result.json")["step"]:
            log = read(d/"fork_delta.json")
            expect(log,step=t,initial_step=288,checkpoint=fork["file"],parent=fork["run"])
            for k in ("norm","parent_norm"):
                check(math.isclose(log[k],m[k],rel_tol=1e-10),"logged displacement")
            check(log["displacement"].keys()==m["displacement"].keys() and
                  all(math.isclose(x,log["displacement"][k],rel_tol=1e-10)
                      for k,x in m["displacement"].items()),"logged per-parameter displacement")
        motion[t] = dict(m,path=path)
    return motion


def training_inputs(parts):
    with originals(parts) as rows:
        for raw in rows:
            yield json.loads(raw,object_pairs_hook=sl.unique_keys)


def verify_inputs(parent, suffix, first, other):
    """Match even the source groups and question lengths, before any adapter computation."""
    check(st.identical({k:first[k] for k in ("ce","grad","up","down")},
                       {k:other[k] for k in ("ce","grad","up","down")}),"first suffix gradient")
    control = training_inputs(parent)
    for _ in range(288*8):
        next(control)
    count = 0
    for old,new_item in zip(control,training_inputs(suffix),strict=True):
        a,b = old.pop("ce"),new_item.pop("ce")
        check(old==new_item and (count>=8 or st.identical(a,b)),"changed A9 input or first-batch CE")
        count += 1
    check(count==768,"suffix length")


def prefix(parts, history, book, plan):
    for d in parts:
        old = read(d/"config.json")
        stop = min(288,read(d/"result.json")["step"])
        sl.process(d,old,read(d/"stream.json"),len(history),stop,plan,history,book,None,inherited=True)
        if stop==288:
            return
    raise ValueError("missing prefix")


def audit(d, recipe, parent, a8):
    parts = ft.chain(d)
    reg = {v.name:read(REGISTER/(v.name+".json")) for v in parts}
    name = seed.owner(recipe["arch"],"original",recipe["seed"])
    parents = parent_parts(parent,seed.roster()[1][name])
    fork = parent["saved"]["288"]
    ref = parent["saved"]["384"]
    root = run_dir(fork["run"])
    origin = st.checkpoint(root,read(root/"evidence.json"),288)
    end = run_dir(ref["run"])
    control = st.checkpoint(end,read(end/"evidence.json"),384)
    plan = rates(recipe)
    history, runs, saved = [], [], {}
    book, own = sl.Exposure(),sl.Exposure()
    prefix(parents,history,book,plan)
    ledger = private(sl)

    def validate(c):
        exact(c,recipe)
        source(c,{SPEC:digest(EXP/SPEC),"lt/tail_seeds.py":digest(__file__)})
        return PANEL

    ledger.validate = validate
    initial = fork["weights"]
    for part in parts:
        c,r,info,files,log,stream = ledger.inspect(part,reg)
        lo,hi = r["initial_step"],r["step"]
        check(lo==len(history)<hi<=384 and (hi==384)==(part==d)==r["complete"],"A14 coverage")
        expect(r,trainable=ft.PARAMS[c["arch"]],arch=c["arch"],total_steps=384,stream=rt.STREAM,
               cache_hits=16*(hi-lo),cache_writes=0,frozen=True,schedule="tail_cosine",replay_exact=None)
        for key in ("schedule.json","fork_delta.json"):
            expect(files[key],sha256=digest(part/key))
            info["files"][key] = files[key]["sha256"]
        meta = read(part/"schedule.json")
        expect(meta,parent=root.name,evidence_sha256=digest(root/"evidence.json"),initial=initial,
               initial_step=lo,stream=rt.STREAM,schedule="tail_cosine",rates=plan)
        sl.verify_state_checks(meta["checks"],c,lo)
        if runs:
            expect(read(part/"continuation.json"),parent=runs[-1]["run"],step=lo,model=initial,
                   checkpoint=saved[lo]["file"],checks=dict.fromkeys(
                       ("weights","opt","scheduler","random","numpy","torch","gpu"),True))
            check(c["resume_sha256"]==saved[lo]["file"],"resume state")
        routes = sl.process(part,c,stream,lo,hi,plan,history,book,own)
        expect(r,training_routes=dict(routes))
        verify_update_times(history[lo:hi],r)
        current = sl.saved(part,files,r,log,history,plan,None)
        check(set(current)=={t for t in (336,384,hi) if lo<t<=hi},"A14 saves")
        for t,record in current.items():
            saved[t] = dict(record,run=part.name,label=c["label"])
        initial = saved[hi]["model"]
        runs.append(info)
    summary,proof,_ = a8
    check(book.summary()==proof["full_exposure"] and own.summary()["input_trace"]==summary["input_trace"],
          "A8 input alignment")
    expect(own.summary(),events=768,objects=768,qids=2304,questions=2304,query_tokens=147456,ref_tokens=36864)
    old = [json.loads(v) for p in parents for v in (p/"updates.jsonl").read_bytes().splitlines()]
    verify_inputs(parents,parts,history[288],old[288])
    motion = verify_movement(history,saved,origin,control,fork)
    costs = {k:sum(v[k] for v in runs) for k in ("gpu_s","wall_s","optimizer_s","cache_hits","cache_writes")}
    costs.update(step_s=math.fsum(u["seconds"] for u in history[288:]),peak_bytes=max(v["peak_bytes"] for v in runs),
                 gpu_hours=costs["gpu_s"]/3600)
    out = dict(arch=c["arch"],seed=c["seed"],label=c["label"],runs=runs,saved=saved,prefix=fork,
               candidate_step=384,constant_motion=displacement(origin["weights"],control["weights"]),
               control=dict(label=name,run=ref["run"],file=ref["file"],model=ref["weights"]),
               full_exposure=book.summary(),suffix=own.summary(),prefixes=book.prefixes,motion=motion,costs=costs)
    return out,history,old


def steps(report, history, old):
    elapsed = 0.
    check(len(history)==len(old)==384,"coverage")
    for i,(u,v) in enumerate(zip(history,old,strict=True),1):
        inherited = i<=288
        check(i==u["step"]==v["step"] and (not inherited or
              st.identical({k:u[k] for k in v},v)),"A9 shared prefix")
        elapsed += u["seconds"]
        yield dict(label=report["label"],run=u["run"],inherited=int(inherited),
                   **{k:u.get(k) for k in sl.BASE+sl.MOVEMENT},
                   **{"constant_"+k:v[k] for k in ("lr","ce","grad","up","down","seconds")},
                   objects=8*i,questions=24*i,query_tokens=24*64*i,ref_tokens=24*16*i,
                   added_objects=8*max(0,i-288),added_questions=24*max(0,i-288),cumulative_step_s=elapsed)


def prepare(path):
    code(EXP,None,{})
    check(digest(ROOT/"provenance/model.json")==ft.HOST and digest(ROOT/"provenance/pip.freeze")==ft.ENV,
          "model or environment")
    reports = load_a9(path)
    spec = grid(path,reports)
    jobs = seed.roster()[1]
    panels = ft.training()
    anchors = {a:anchor(a) for a in ARCHES}
    for (a,s),recipe in zip(CELLS,recipes(spec).values(),strict=True):
        name = seed.owner(a,"original",s)
        parent = reports[name]
        parts = parent_parts(parent,jobs[name])
        regenerated,_,_ = seed.inspect(name,parts[-1].name,panels,jobs[name])
        check(st.identical(json.loads(json.dumps(regenerated)),parent),"A9 receipt changed")
        check(parent["inputs"]==reports[seed.owner(a,"original",42)]["inputs"]==
              anchors[a][0]["reference_inputs"],"A9 original inputs")
        check(rates(recipe)==[u["lr"] for u in anchors[a][2]],"A8 learning rate plan")
        order = st.learn.stream(panels[PANEL],recipe)
        base = read(parts[-1]/"config.json")
        c = {**{k:base[k] for k in META},**recipe}
        exact(c,recipe)
        m = scheduled(c,parts)
        d,files = m.original(c,order)
        state = m.checkpoint(d,files,288)
        check(state["arch"]==a and state["stream"]==rt.STREAM,"fork checkpoint")
        print("verified",name,parts[-1].name,flush=True)
    return spec,reports,anchors


def finish(out,spec,parents,anchors):
    jobs = recipes(spec)
    reports,updates,costs = {},[],[]
    for (label,recipe),d in zip(jobs.items(),ft.registered(jobs),strict=True):
        a,s = recipe["arch"],recipe["seed"]
        parent = parents[seed.owner(a,"original",s)]
        report,history,old = audit(d,recipe,parent,anchors[a])
        reports[label] = report
        updates.extend(steps(report,history,old))
        costs.append(dict(label=label,arch=a,seed=s,**report["costs"],**report["suffix"],
                          inherited_updates=288,added_updates=96,added_nonzero=95,
                          cumulative_nonzero=383,constant_gpu_hours=parent["cost"]["gpu_hours"],
                          path=report["motion"][384]["path"],displacement=report["motion"][384]["norm"],
                          constant_displacement=report["constant_motion"]["norm"],
                          distance_to_constant=report["motion"][384]["distance_to_constant"]))
        print("verified",label,d.name,flush=True)
    check(len(reports)==4 and len({r["saved"][384]["model"] for r in reports.values()})==4,
          "missing or duplicate endpoint")
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        dest = Path(tmp)/"ledger"
        dest.mkdir()
        save(dest,"steps",updates)
        save(dest,"costs",costs)
        new(dest/"summary.json",dict(argv=sys.argv,config=digest(EXP/SPEC),reports=reports,a8=A8,
            a9=spec["common"]["a9_training"],a9_sha256=spec["common"]["a9_training_sha256"],
            script=digest(__file__),model=ft.HOST,env=ft.ENV,manifest=ft.LOCKS[PANEL],
            modules={**seed.modules(),"supervision_ledger":digest(sl.__file__)},
            gpu_hours=sum(v["gpu_hours"] for v in costs),outputs={p.name:digest(p) for p in dest.iterdir()}))
        check(not out.exists(),"new output required")
        dest.rename(out)
    print(out,digest(out/"summary.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-configs",action="store_true")
    group.add_argument("--out",type=Path)
    parser.add_argument("--a9",type=Path)
    args = parser.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU only")
    path = EXP/SPEC
    if args.write_configs:
        check(args.a9 is not None and not path.exists(),"--a9 training directory and new config required")
        spec,_,_ = prepare(args.a9)
        new(path,spec)
        print(path,digest(path))
    else:
        out = args.out
        check(args.a9 is None and out.parent==ROOT/"scores" and out.resolve()==out and
              not out.exists(),"new output directory required")
        spec = read(path)
        locked,parents,anchors = prepare(Path(spec["common"]["a9_training"]))
        check(st.identical(spec,locked),"training config changed")
        finish(out,spec,parents,anchors)


if __name__=="__main__":
    main()
