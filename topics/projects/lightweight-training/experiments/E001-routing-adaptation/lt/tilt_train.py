"""DScale10. Change only the object weights on DScale3-new updates 577–672."""
import argparse
from collections import Counter
import gzip
import json
import math
import os
import socket
import sys
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import time

import torch

from . import fit_training as ft, learn, scale_fork as sf, schedule_train as st
from . import supervision_ledger as sl, tail_seeds as ts
from .exposure_audit import expect, read
from .fit_choice import save
from .host import slot_info
from .locks import ROOT, digest
from .records import EXP, new
from .score_io import check, unique_keys
from .worker import SINGLES, dump, note, optimizer, put, restore, snapshot, task_ce

PLAN = "db24062fe248cfc8e063d300a05d89dfbb39d759fc36b50900872bca5c2ec8c9"
BRANCHES = (ROOT/"scores/dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c"
            /"branches.json")
LOCK = "af3a60d183837f73170dbc6b012b0bf7d8a69cb11d5e9ab0fbc712aa7603703e"
SPEC = "configs/tilt-train.json"
PANEL = "scale_new_2304"
MANIFEST = ROOT/"manifests"/(PANEL+".jsonl")
MODES, ARCHES = ("soften","sharpen"), ("m512","t320")
FIRST, END, N = 576, 672, 8
OFFSET, COUNT = (FIRST-sf.FORK)*N, (END-FIRST)*N
RNG = ("random","numpy","torch","gpu")
BASE = ("learn","host","routes","data","scale_fork","schedule_train","fit_training","continuation")
MODULES = BASE + ("tilt_train","tilt_weights","product_direction","supervision_ledger","tail_seeds")
COMMON = dict(action="train", fields=list(SINGLES), k=64, routes=ft.ROUTES, deterministic=True,
              epochs=1, objects_per_step=N, require_cache=True, panels=[PANEL], lr=ft.LR,
              save_steps=[END], tilt_train=True, tilt_plan=PLAN, branches_sha256=LOCK)
HOST = dict(precision="BF16 host / FP32 adapter", attention="sdpa", start=0, stop=None, stride=1,
            side=448, taps=[16], slots=[0], ref_k=[16], seed=42, timeout_seconds=1740, env_hash=ft.ENV,
            model_revision=ft.REVISION, dataset_revision=ft.REAL, manifests={str(MANIFEST):sf.SUFFIX[PANEL]})


def modules():
    return {f"lt/{name}.py":digest(Path(__file__).with_name(name+".py")) for name in MODULES}


def anchors():
    check(__debug__ and BRANCHES.resolve()==BRANCHES and digest(BRANCHES)==LOCK and
          digest(EXP/"records/TILT-EVAL.md")==PLAN and digest(ROOT/"provenance/model.json")==ft.HOST
          and digest(ROOT/"provenance/pip.freeze")==ft.ENV and MANIFEST.resolve()==MANIFEST
          and digest(MANIFEST)==sf.SUFFIX[PANEL], "training provenance")
    branches = read(BRANCHES)
    data = {}
    for a in ARCHES:
        label = "DScale3-new-"+a
        e = branches[label]["evidence"]
        expect(branches[label]["summary"], label=label, arch=a, panel=PANEL, full_steps=END,
               full_nonzero_lr=END, lr=ft.LR, steps=288, measured_changes=288)
        expect(e, manifest=sf.SUFFIX[PANEL])
        expect(e["full_exposure"], events=5376, images=5376, objects=5376, questions=16128, qids=16128)
        segment, = e["segments"]
        expect(segment, first=385, last=END)
        for t in (FIRST,END):
            expect(e["checkpoints"][str(t)], run=segment["run"], candidate=True)
        data[a] = e
    return data


def validate_weights(values):
    check(type(values) is tuple and len(values)==COUNT and set(values)=={.25,1.,1.75}
          and all(type(w) is float for w in values), "object weights")
    for i in range(0, COUNT, N):
        check(sum(values[i:i+N])==N, "batch weight")
    return dict(sha256=ft.state_hash(values), changed=sum(w!=1. for w in values),
                effective_objects=sum(values)**2 / sum(w*w for w in values))


def plans():
    from .tilt_weights import weights
    plans = {m:weights(m) for m in MODES}
    for values in plans.values():
        validate_weights(values)
    check(all(x+y==2 for x,y in zip(*plans.values(),strict=True)), "opposite object weights")
    return plans


def grid(parents, weights):
    jobs = []
    for mode in MODES:
        for arch in ARCHES:
            parent = parents[arch]["checkpoints"][str(FIRST)]
            d = ts.run_dir(parent["run"])
            jobs.append(dict(label=f"DScale10-{mode}-{arch}", arch=arch, tilt_mode=mode,
                             tilt_weights_sha256=validate_weights(weights[mode])["sha256"],
                             parents=[d.name], tilt_fork=str(d/"step-00576.pt"),
                             tilt_fork_sha256=parent["file"]))
    return dict(batch="DScale10.train", common=COMMON, jobs=jobs)


def recipes(spec):
    return {j["label"]:{**HOST,**spec["common"],**j} for j in spec["jobs"]}


def exact(c, recipe):
    check(c.keys()==recipe.keys()|ts.META and st.identical({k:c[k] for k in recipe},recipe)
          and type(c["soft_limit"]) in (float,int) and 0<c["soft_limit"]<=1580, "DScale10 config")


def source(c, child):
    src = Path(c["source_dir"])
    check(src.resolve()==src and src.parent==ROOT/"provenance" and digest(src/"sha256.json")==c["source_hash"],
          "training source index")
    index = read(src/"sha256.json")
    paths = {**modules(), SPEC:digest(EXP/SPEC)} if child else {
        f"lt/{name}.py":digest(Path(__file__).with_name(name+".py")) for name in BASE}
    for name,sha in paths.items():
        check(index[name]==sha==digest(src/name), "training code "+name)
    check(digest(src/"lt/worker.py")==index["lt/worker.py"]
          and ts.worker_api(src)==ts.worker_api(Path(__file__).parents[1]), "state or Task CE code")


def precheck(c):
    check(__debug__ and c.get("tilt_train") is True and c["action"]=="train", "DScale10 worker")
    parents = anchors()
    weights = plans()
    spec = grid(parents,weights)
    check(st.identical(read(EXP/SPEC),spec), "DScale10 grid")
    check(c.get("label") in recipes(spec), "DScale10 label")
    exact(c,recipes(spec)[c["label"]])
    source(c,True)
    p = Path(c["tilt_fork"])
    check(p.resolve()==p and digest(p)==c["tilt_fork_sha256"], "576 checkpoint")
    return parents[c["arch"]], weights[c["tilt_mode"]]


def receipt(d, c):
    info, files, log = ft.receipt(d,c,True)
    for name,entry in files.items():
        p = d/name
        check(p.resolve()==p and p.parent==d and p.stat().st_size==entry["size"]
              and digest(p)==entry["sha256"], "training artifact "+name)
        info["files"][name] = entry["sha256"]
    return info,files,log


def verified_state(d, files, arch, step, stream, history, model):
    state = st.checkpoint(d,files,step)
    with torch.device("meta"):
        shapes = {k:v.shape for k,v in learn.Adapter(arch).state_dict().items()}
    check(len(history)==step and all(u["step"]==i and u["lr"]==ft.LR
          for i,u in enumerate(history,1)), "optimizer history")
    info = ft.snapshot(state,arch,step,stream,shapes)
    check(info["weights"]==model and set(RNG)<=state.keys(), "training checkpoint")
    info["relative_errors"] = ft.verify_norms(info["second"],history)
    return state,info


def movement(state, end, steps):
    check(len(steps)==END-FIRST and all(st.identical(state[k],end[k]) for k in RNG)
          and st.identical(state["opt"]["param_groups"],end["opt"]["param_groups"])
          and st.identical(end["scheduler"],dict(state["scheduler"],last_epoch=END,_step_count=END+1)),
          "RNG, AdamW or scheduler drift")
    move = ts.displacement(state["weights"],end["weights"])
    path = math.fsum(u["update_norm"] for u in steps)
    norms = [u["param_norm"] for u in steps]+[move["parameter_norm"]]
    check(math.isclose(norms[0],move["parent_norm"],rel_tol=1e-6) and 0<move["norm"]<=path*(1+1e-6)
          and all(0<u["update_norm"] and abs(norms[i+1]-norms[i])<=u["update_norm"]+1e-6*norms[i]
                  for i,u in enumerate(steps)), "parameter displacement")
    return dict(move, path=path)


def parent(arch,e,rows):
    """No evaluation panels. Bind the DScale3 training receipt and the source 384-step history."""
    segment, = e["segments"]
    d = ts.run_dir(segment["run"])
    check(digest(d/"evidence.json")==segment["evidence"] and digest(d/"config.json")==segment["config"],
          "DScale3 parent lock")
    old = read(d/"config.json")
    expect(old, label="DScale3-new-"+arch, arch=arch, panels=[PANEL])
    root,_,_ = sf.precheck(old)
    source(old,False)
    info,files,_ = receipt(d,old)
    expect(info["files"], **segment["files"])
    expect(segment, **{k:v for k,v in info.items() if k!="files"})
    order = read(d/"stream.json")
    ids = read(d/"fork.json")["token_ids"]
    check(len(order)==END*N and st.identical(order[sf.FORK*N:],learn.stream(rows,old))
          and e["stream"]==info["files"]["stream.json"] and len(set(ids))==len(ids)==9, "DScale3 order")
    history = [json.loads(v,object_pairs_hook=unique_keys) for p in (root,d)
               for v in (p/"updates.jsonl").read_bytes().splitlines()]
    states = []
    for t in (FIRST, END):
        ref = e["checkpoints"][str(t)]
        check(ref["file"]==info["files"][f"step-{t:05d}.pt"], "DScale3 checkpoint")
        state,_ = verified_state(d,files,arch,t,e["stream"],history[:t],ref["model"])
        states.append(state)
    motion = movement(*states,history[FIRST:])
    return dict(path=d,stream=e["stream"],order=order,ids=ids,history=history,initial=states[0],
                control=states[1],motion=motion,proof=e)


def pairs(d,skip=0):
    with gzip.open(d/"inputs.jsonl.gz","rt") as inputs, gzip.open(d/"candidates.jsonl.gz","rt") as menus:
        for i,(line,menu) in enumerate(zip(inputs,menus,strict=True)):
            if i>=skip:
                yield json.loads(line,object_pairs_hook=unique_keys), json.loads(menu,object_pairs_hook=unique_keys)


def match(event,menu,reference,unchanged):
    old, candidates = reference
    check(st.identical(menu,candidates) and st.identical(event,dict(old,ce=event["ce"])),
          "routed input, question or candidate drift")
    check(not unchanged or st.identical(event["ce"],old["ce"]), "CE before changed update")


def contribution(ce, weight):
    check(ce.shape==(3,) and weight in (.25,1.,1.75), "three single-question losses per object")
    return ce.mean()*weight/N


def intervention(values):
    return FIRST+1+next(i for i,w in enumerate(values) if w!=1.)//N


def provenance(ref,values):
    return dict(parent=ref["path"].name, initial_step=FIRST, stream=ref["stream"], token_ids=ref["ids"],
                checkpoint=ref["proof"]["checkpoints"][str(FIRST)]["file"],
                initial=ref["proof"]["checkpoints"][str(FIRST)]["model"],
                checks=dict.fromkeys(ref["initial"],True), weights=validate_weights(values),
                first_change=intervention(values))


def train(host, rows, c, out, start):
    e,values = precheck(c)
    check(torch.are_deterministic_algorithms_enabled(), "deterministic algorithms required")
    check(out.parent==ROOT/"runs" and out.resolve()==out and out.name not in c["parents"]
          and not (out/"stream.json").exists(), "fresh DScale10 run")
    check(not host.model.training and all(not p.requires_grad for p in host.model.parameters()), "frozen host")
    check(st.identical(rows,sf.manifest(MANIFEST,sf.SUFFIX[PANEL],2304)), "training panel")
    ref = parent(c["arch"],e,rows)
    put(out,"stream.json",ref["order"])
    check(digest(out/"stream.json")==ref["stream"], "original stream bytes")
    meta = provenance(ref,values)
    check([host.text.tok.encode(letter,add_special_tokens=False) for letter in "ABCDEFGHI"]
          == [[i] for i in ref["ids"]], "candidate tokenizer")
    m = learn.frozen_init(c,host).train()
    trainable = sum(p.numel() for p in m.parameters())
    check(trainable==ft.PARAMS[c["arch"]] and all(p.requires_grad and p.dtype==torch.float32
          for p in m.parameters()), "FP32 adapter")
    opt,sched = optimizer(m,ft.LR)
    state = ref["initial"]
    restore(state,m,opt,sched)
    loaded = snapshot(m,opt,sched,FIRST,ref["stream"])
    meta["checks"] = {k:st.identical(loaded[k],v) for k,v in state.items()}
    sl.verify_state_checks(meta["checks"],c,FIRST)
    check(loaded.keys()==state.keys() and sched.last_epoch==FIRST and
          opt.param_groups[0]["lr"]==sched.get_last_lr()[0]==ft.LR and
          learn.model_hash(m)==meta["initial"], "full 576 restore")
    del loaded
    put(out,"fork.json",meta)
    note(arch=m.name, trainable=trainable, initial=meta["initial"], initial_step=FIRST, total=END,
         stream=ref["stream"], lr=ft.LR, mode=c["tilt_mode"])
    versions = [p._version for p in host.model.parameters()]
    history,seen = [],Counter()
    control = pairs(ref["path"],OFFSET)
    begin = time.monotonic()
    with (out/"updates.jsonl").open("x") as log, gzip.open(out/"inputs.jsonl.gz","xt",compresslevel=1) as audit, \
            gzip.open(out/"candidates.jsonl.gz","xt",compresslevel=1) as menus:
        for step in range(FIRST+1,END+1):
            t0 = time.monotonic()
            check(t0-start<c["soft_limit"]-30, "interrupted suffix, restart from registered 576")
            opt.zero_grad(set_to_none=True)
            raw,weighted = [],[]
            for j in range((step-1)*N,step*N):
                item = ref["order"][j]
                w = values[j-FIRST*N]
                row = rows[item["i"]]
                routes = host.images(row,c["slots"],must_hit=True)
                slots = learn.inputs(routes,item["route"],item["k"],c,m)
                examples = [(host.pack(slots,q,m),q) for q in (row["questions"][f] for f in SINGLES)]
                menu = sf.candidate_record(item,row,ref["ids"])
                check([p[2] for p,q in examples]==[v["ids"] for v in menu["candidates"]], "packed candidates")
                logits = host.logits([p for p,q in examples])
                ce = task_ce(logits,examples)
                loss = contribution(ce,w)
                loss.backward()
                raw.append(float(ce.detach().mean()))
                weighted.append(float(loss.detach())*N)
                event = dict(**item, step=step-1, lengths=[len(p[0]) for p,q in examples],
                             ce=ce.detach().tolist(), slots=slot_info(slots))
                match(event,menu,next(control),step<=meta["first_change"])
                dump(audit,dict(event,weight=w))
                dump(menus,menu)
                seen[item["route"]] += 1
                del loss,ce,logits,examples
            check(all(p.grad is None for p in host.model.parameters()) and
                  opt.param_groups[0]["lr"]==ft.LR, "host gradient or rate drift")
            update = st.apply_update(m,opt,sched,step,ft.LR)
            torch.cuda.synchronize()
            stats = dict(step=step,ce=fmean(raw),objective=fmean(weighted),**update,
                         seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated(),
                         elapsed=time.monotonic()-start)
            dump(log,stats)
            history.append(stats)
            if step==FIRST+1 or step%4==0:
                note(**stats)
                log.flush()
    elapsed = time.monotonic()-begin
    check(next(control,None) is None and seen==dict.fromkeys(ft.ROUTES,256), "training coverage")
    check(versions==[p._version for p in host.model.parameters()] and not host.writes
          and host.hits==2*COUNT and all(torch.isfinite(p).all() for p in m.parameters()),
          "host mutation, cache or nonfinite weights")
    st.save(out,m,opt,sched,END,ref["stream"])
    delta = sf.displacement(m,state["weights"])
    put(out,"fork_delta.json",delta)
    return dict(complete=True, step=END, initial_step=FIRST, total_steps=END, suffix_events=COUNT,
                trainable=trainable, arch=m.name, model_hash=learn.model_hash(m), stream=ref["stream"],
                optimizer_s=elapsed, training_routes=dict(seen), frozen=True, teacher_calls=0,
                mean_ce=fmean(v["ce"] for v in history), mean_objective=fmean(v["objective"] for v in history))


def verify_step(u,step,raw,weighted,control,change):
    sl.update({k:v for k,v in u.items() if k!="objective"},step,ft.LR,raw,True)
    check(len(weighted)==N and math.isclose(fmean(weighted),u["objective"],rel_tol=1e-5,abs_tol=1e-6),
          "weighted objective")
    if step<=change:
        check(st.identical(u["ce"],control["ce"]), "pre-intervention CE")
        same = all(st.identical(u[k],control[k]) for k in ("grad","up","down"))
        check(same==(step<change), "first gradient change")


def trace(events,rows,ref,values,updates):
    change = intervention(values)
    own = sl.Exposure()
    raw,weighted = [],[]
    control = pairs(ref["path"],OFFSET)

    for j,(record,prior) in enumerate(zip(events,control,strict=True)):
        event,menu = record
        step = FIRST+1+j//N
        row = rows[OFFSET+j]
        item = ft.presentation(row,OFFSET+j,0,ft.ROUTES[j%3])
        check(item==ref["order"][FIRST*N+j] and menu==sf.candidate_record(item,row,ref["ids"]),
              "absolute row or menu")
        check(st.identical(event.pop("weight"),values[j]), "applied weight")
        _,ce = ft.observed(event,item,step-1)
        match(event,menu,prior,step<=change)
        own.observe(row,event)
        raw.append(fmean(ce))
        weighted.append(fmean(ce)*values[j])
        if len(raw)==N:
            verify_step(updates[j//N],step,raw,weighted,ref["history"][step-1],change)
            raw,weighted = [],[]
    summary = own.summary()
    expect(summary, events=COUNT,objects=COUNT,images=COUNT,qids=COUNT*3,questions=COUNT*3,
           query_tokens=147456,ref_tokens=36864)
    return summary


def recorded(d,recipe):
    """Bind a completed job to its registered evidence before reading any of its tensors."""
    c = read(d/"config.json")
    exact(c,recipe)
    source(c,True)
    info,files,log = receipt(d,c)
    r = read(d/"result.json")
    expect(r, complete=True, arch=c["arch"], trainable=ft.PARAMS[c["arch"]], initial_step=FIRST, step=END,
           total_steps=END, suffix_events=COUNT, items=2304, cache_hits=COUNT*2, cache_writes=0,
           teacher_calls=0,frozen=True,training_routes=dict.fromkeys(ft.ROUTES,256),
           stream=info["files"]["stream.json"])
    event, = [json.loads(v) for v in log if v.startswith('{"saved"')]
    key = "step-00672.pt"
    expect(event,saved=key,model=r["model_hash"],sha256=info["files"][key])
    check({p for p in files if p.endswith(".pt")}=={key}, "endpoint coverage")
    saved = dict(run=d.name,file=info["files"][key],model=r["model_hash"])
    return info,files,r,saved


def audit(d,recipe,rows,ref,values):
    info,files,r,saved = recorded(d,recipe)
    check(r["stream"]==ref["stream"] and st.identical(read(d/"fork.json"),provenance(ref,values)),
          "576 state or stream")
    updates = [json.loads(v,object_pairs_hook=unique_keys) for v in (d/"updates.jsonl").read_bytes().splitlines()]
    check(len(updates)==END-FIRST, "96 added updates")
    suffix = trace(pairs(d),rows,ref,values,updates)
    ts.verify_update_times(updates,r)
    check(math.isclose(fmean(u["objective"] for u in updates),r["mean_objective"]), "mean objective")
    gpu_s = read(d/"exit.json")["seconds"]
    check(0<r["optimizer_s"]<r["wall_s"]<gpu_s<1740, "process time")
    state,snapshot_info = verified_state(d,files,recipe["arch"],END,ref["stream"],
                                        ref["history"][:FIRST]+updates,saved["model"])
    move = movement(ref["initial"],state,updates)
    delta = read(d/"fork_delta.json")
    for k in ("norm","parent_norm"):
        check(math.isclose(delta[k],move[k],rel_tol=1e-10), "logged movement")
    check(delta["displacement"].keys()==move["displacement"].keys() and all(
        math.isclose(v,delta["displacement"][k],rel_tol=1e-10) for k,v in move["displacement"].items()),
        "per-parameter displacement")
    distance = ts.displacement(ref["control"]["weights"],state["weights"])["norm"]
    check(distance>0, "unchanged historical control")
    costs = dict(gpu_s=gpu_s, gpu_hours=gpu_s/3600, step_s=math.fsum(u["seconds"] for u in updates),
                 **{k:r[k] for k in ("wall_s","peak_bytes","cache_hits","cache_writes","optimizer_s")})
    proof = ref["proof"]
    report = dict(label=recipe["label"],arch=recipe["arch"],mode=recipe["tilt_mode"],stream=r["stream"],
                  saved=saved,receipt=info,prefix=proof["checkpoints"][str(FIRST)],
                  control=proof["checkpoints"][str(END)],weights=validate_weights(values),
                  suffix=suffix,full_exposure=proof["full_exposure"],steps=len(updates),
                  first_change=intervention(values),mean_ce=r["mean_ce"],mean_objective=r["mean_objective"],
                  state=snapshot_info,motion=move,control_motion=ref["motion"],distance_to_control=distance,
                  costs=costs)
    return report,updates


def prepare():
    """Rehearse with immutable training inputs and the two historical controls."""
    from .tilt_weights import ORDER_SHA256
    parents,weights = anchors(),plans()
    spec = grid(parents,weights)
    rows = sf.manifest(MANIFEST,sf.SUFFIX[PANEL],2304)
    refs = {a:parent(a,parents[a],rows) for a in ARCHES}
    traces = []
    for a,ref in refs.items():
        check(ft.state_hash(ref["order"][-COUNT:])==ORDER_SHA256, "weight assignment order")
        own = sl.Exposure()
        for j,(item,menu) in zip(range(COUNT),pairs(ref["path"],OFFSET),strict=True):
            row = rows[OFFSET+j]
            planned = ft.presentation(row,OFFSET+j,0,ft.ROUTES[j%3])
            ft.observed(item,planned,FIRST+j//N)
            check(menu==sf.candidate_record(planned,row,ref["ids"]), "historical candidates")
            own.observe(row,item)
        ref["suffix"] = own.summary()
        traces.append(ref["suffix"])
        print("verified DScale3-new",a,ref["path"].name,flush=True)
    check(traces[0]==traces[1], "architecture input alignment")
    return spec,rows,refs,weights


def compare(reports,parents,weights,spec):
    jobs = recipes(spec)
    check(reports.keys()==jobs.keys() and len(jobs)==4, "DScale10 coverage")
    traces,runs,models = set(),set(),set()
    for label,recipe in jobs.items():
        a,mode = recipe["arch"],recipe["tilt_mode"]
        parent = parents[a]
        r = reports[label]
        expect(r,label=label,arch=a,mode=mode,weights=validate_weights(weights[mode]),steps=96,
               first_change=intervention(weights[mode]),stream=parent["stream"],
               full_exposure=parent["full_exposure"],prefix=parent["checkpoints"][str(FIRST)],
               control=parent["checkpoints"][str(END)])
        expect(r["suffix"],events=768,objects=768,images=768,qids=2304,questions=2304)
        expect(r["state"],weights=r["saved"]["model"])
        check(r["saved"]["model"] not in {r["control"]["model"],r["prefix"]["model"]} and
              r["distance_to_control"]>0, "unchanged endpoint")
        runs.add(r["saved"]["run"])
        models.add(r["saved"]["model"])
        traces.add(r["suffix"]["input_trace"])
    check(len(traces)==1 and len(models)==len(runs)==4, "cross-arm inputs or duplicate run")


def header():
    return dict(plan=PLAN, branches=LOCK, manifest=sf.SUFFIX[PANEL], model=ft.HOST,
                environment=ft.ENV, config=digest(EXP/SPEC), modules=modules())


def finish(out,spec,rows,refs,weights):
    check(st.identical(read(EXP/SPEC),spec), "training spec")
    jobs = recipes(spec)
    reports,steps,costs = {},[],[]
    for (label,recipe),d in zip(jobs.items(),ft.registered(jobs),strict=True):
        ref = refs[recipe["arch"]]
        values = weights[recipe["tilt_mode"]]
        r,updates = audit(d,recipe,rows,ref,values)
        check(r["suffix"]==ref["suffix"], "historical suffix")
        reports[label] = r
        costs.append(dict(label=label,run=d.name,**r["costs"],added_objects=COUNT,added_questions=COUNT*3,
                          updates=END-FIRST,changed=r["weights"]["changed"],
                          effective_objects=r["weights"]["effective_objects"],
                          displacement=r["motion"]["norm"],path=r["motion"]["path"],
                          control_displacement=r["control_motion"]["norm"],
                          distance_to_control=r["distance_to_control"]))
        for i,(u,v) in enumerate(zip(updates,ref["history"][FIRST:],strict=True)):
            steps.append(dict(label=label,run=d.name,**u,changed=sum(w!=1. for w in values[i*N:i*N+N]),
                              **{"control_"+k:v[k] for k in ("ce","grad","up","down","update_norm")}))
        print("verified",label,d.name,flush=True)
    compare(reports,{a:r["proof"] for a,r in refs.items()},weights,spec)
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        dest = Path(tmp)/"training"
        dest.mkdir()
        save(dest,"steps",steps)
        save(dest,"costs",costs)
        new(dest/"summary.json",dict(**header(),reports=reports,argv=sys.argv,host=socket.gethostname(),
                                     affinity=sorted(os.sched_getaffinity(0)),python=sys.version,
                                     gpu_hours=math.fsum(r["gpu_hours"] for r in costs),
                                     outputs={p.name:digest(p) for p in dest.iterdir()}))
        check(not out.exists(), "new output required")
        dest.rename(out)
    print(out,digest(out/"summary.json"))


def accepted(path=ROOT/"scores/dscale10-training"):
    """Rebind all four accepted endpoints to the current training registrations and file hashes."""
    path = Path(path)
    check(path.resolve()==path and path.parent==ROOT/"scores" and not (path/"summary.json").is_symlink(),
          "training acceptance path")
    parents,weights = anchors(),plans()
    spec = grid(parents,weights)
    check(st.identical(read(EXP/SPEC),spec), "training grid changed")
    s = read(path/"summary.json")
    expect(s,**header(),host="gpu41")
    check(s["outputs"].keys()=={"steps.csv","costs.csv"} and all((path/k).resolve()==path/k and
          digest(path/k)==v for k,v in s["outputs"].items()), "training tables")
    reports = s["reports"]
    compare(reports,parents,weights,spec)
    jobs = recipes(spec)
    for (label,recipe),d in zip(jobs.items(),ft.registered(jobs),strict=True):
        info,_,r,saved = recorded(d,recipe)
        report = reports[label]
        expect(report,receipt=info,saved=saved,stream=r["stream"],mean_ce=r["mean_ce"],
               mean_objective=r["mean_objective"])
        expect(report["costs"],gpu_s=read(d/"exit.json")["seconds"],wall_s=r["wall_s"],
               peak_bytes=r["peak_bytes"],optimizer_s=r["optimizer_s"])
        for key,step in (("prefix",FIRST),("control",END)):
            v = report[key]
            p = ts.run_dir(v["run"])
            check(digest(p/f"step-{step:05d}.pt")==v["file"] and digest(p/"evidence.json")==
                  parents[recipe["arch"]]["segments"][0]["evidence"], "DScale3 training provenance")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-configs",action="store_true")
    group.add_argument("--out",type=Path)
    args = parser.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="" and socket.gethostname()=="gpu41", "CPU only")
    if args.write_configs:
        path = EXP/SPEC
        check(not path.exists(), "new training spec required")
        spec,_,_,_ = prepare()
        new(path,spec)
        print(path,digest(path))
    else:
        out = args.out
        check(out.parent==ROOT/"scores" and out.resolve()==out and not out.exists(), "new scores directory")
        finish(out,*prepare())


if __name__=="__main__":
    main()
