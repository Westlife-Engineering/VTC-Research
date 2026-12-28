"""V6. Replay the last 48 V3-mixed updates, varying the two projection rates."""
import ast
from collections import Counter
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import continuation, fit_training as fit, learn, schedule_train as st
from .exposure_audit import expect, read
from .host import slot_info
from .locks import ROOT, digest
from .score_io import check, load_manifest, unique_keys
from .tune_exchange import BASE, CONTENT, MAP
from .tune_prefix import state_hash
from .worker import SINGLES, dump, note, optimizer, put, restore, snapshot, task_ce

PARENTS = {
    "v_peak": ("20261228T042332Z-gpu41-1e5ddc72844c48b4946a8f99efc511d5",
               "ef392acef692d46f78e57a6d837e76c146804bedd91363a87e5898e91906d47a"),
    "v_delta": ("20261228T042332Z-gpu41-27969829a7984a418bbb88113ed257a6",
                "197a9a717747e2cda74582b7d2d9b5c15d885e90176459d8e58b51f4a33192f8"),
}
FORK, END, N, LR = 144, 192, 8, .001
CELLS = ("KK", "DK", "KD", "DD")
GROUPS = {"M": MAP, "C": CONTENT}
RNG = ("random", "numpy", "torch", "gpu")
PANEL = ROOT/"manifests/tune_mixed_1536.jsonl"
LEARN = "518fda65dc1d9a1c582ecda6d65587835ca7bbaefc401f87a4c8e64429088010"


def precheck(c):
    """Reject changes to training protocol before any worker loads a manifest."""
    feature, cell = c["feature"], c["projection_decay"]
    check(__debug__ and feature in PARENTS and cell in CELLS, "V6 arm")
    name, lock = PARENTS[feature]
    parent = ROOT/"runs"/name
    check(parent.resolve() == parent and digest(parent/"evidence.json") == lock, "V3 evidence")
    files = read(parent/"evidence.json")
    check(digest(parent/"config.json") == files["config.json"]["sha256"], "V3 config")
    old = read(parent/"config.json")
    expected = dict(old, label=f"V6-{feature}-{cell}", projection_decay=cell, save_steps=[END],
                    projection_fork=str(parent/"step-00144.pt"),
                    projection_fork_sha256=files["step-00144.pt"]["sha256"])
    for key in ("commit", "source_dir", "source_hash", "parents", "soft_limit"):
        expected[key] = c[key]
    check(st.identical(expected, c), "V6 training protocol")
    check(type(c["parents"]) is list and {name, Path(old["init"]).parent.name} <= set(c["parents"])
          and 0 < c["soft_limit"] <= 1580 and c["timeout_seconds"] == 1740, "parents or time")
    check(PANEL.resolve() == PANEL and c["manifests"] == {str(PANEL):digest(PANEL)}, "manifest")
    check(digest(c["init"]) == old["init_sha256"] and digest(c["projection_fork"]) ==
          c["projection_fork_sha256"], "A1 or V3 checkpoint")
    return parent, old, files


def source(old, src):
    """V3 and V6 have different dispatchers. Compare the shared executed helpers."""
    prior = Path(old["source_dir"])
    before = read(prior/"sha256.json")
    for name in ("host", "routes", "data", "evidence", "quadrants", "locks"):
        key = f"lt/{name}.py"
        check(digest(prior/key) == before[key] == digest(src/key), "changed source "+key)
    check(digest(src/"lt/learn.py") == LEARN, "unreviewed learn.py")

    def helpers(root):
        tree = ast.parse((root/"lt/worker.py").read_text())
        return {n.name:ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}

    a, b = helpers(prior), helpers(src)
    for symbol in ("seed_all", "snapshot", "restore", "optimizer", "task_ce", "put", "dump"):
        check(a[symbol] == b[symbol], "worker drift "+symbol)


def rates(cell, step):
    check(cell in CELLS and FORK < step <= END, "cell or step")
    factor = .5*(1+math.cos(math.pi*(step-FORK)/(END-FORK)))
    return {k:LR*(factor if v == "D" else 1.) for k,v in zip(GROUPS,cell,strict=True)}


def params(m):
    trainable = {k:p for k,p in m.named_parameters() if p.requires_grad}
    check(tuple(trainable) == MAP+CONTENT and all(p.dtype == torch.float32 for p in trainable.values()),
          "unexpected projection parameters")
    return trainable


def bind(m, opt, sched, cell):
    """First restore the single historical group exactly, then split only the treated arms."""
    p = params(m)
    group, = opt.param_groups
    check(cell in CELLS and all(v is w for v,w in zip(group["params"],p.values(),strict=True))
          and group["lr"] == LR and sched.last_epoch == FORK, "Adam order or fork")
    if cell != "KK":
        group["params"] = [p[k] for k in MAP]
        opt.add_param_group(dict(group, params=[p[k] for k in CONTENT]))
        sched.base_lrs = [LR, LR]
        sched.lr_lambdas = [lambda step, arm=v: .5*(1+math.cos(math.pi*(step-FORK)/(END-FORK)))
                            if arm == "D" else 1. for v in cell]
    check(all(opt.state[v]["step"].item() == FORK for v in p.values()), "lost Adam state")


def update(m, opt, sched, cell, step):
    p = params(m)
    grad = float(torch.nn.utils.clip_grad_norm_(m.parameters(), float("inf"), error_if_nonfinite=True))
    check(grad > 0 and all(w.grad is None for w in m.base.parameters()), "base gradient")
    before = {k:w.detach().clone() for k,w in p.items()}
    current = rates(cell, step)
    check(sched.last_epoch == step-1, "scheduler step")
    groups = {}
    for block, keys in GROUPS.items():
        group = opt.param_groups[0 if block == "M" else -1]
        check(all(any(v is p[k] for v in group["params"]) for k in keys), "Adam assignment")
        group["lr"] = current[block]
        groups[block] = dict(lr=group["lr"], grad=math.hypot(*(float(p[k].grad.norm()) for k in keys)))
    opt.step()
    sched.step()
    check(sched.last_epoch == step and sched.get_last_lr() ==
          ([LR] if cell == "KK" else list(current.values())), "consumed rates")
    for block, keys in GROUPS.items():
        change = math.hypot(*(float((p[k].detach()-before[k]).norm()) for k in keys))
        check(math.isfinite(change) and (change > 0) == (current[block] > 0), "weight movement")
        groups[block]["update_norm"] = change
    return dict(grad=grad, up=float(m.up.weight.grad.norm()), down=float(m.down.weight.grad.norm()),
                lr=current["M"], groups=groups)


def checkpoint(d, step, files, log, model, sid, cell="KK"):
    name = f"step-{step:05d}.pt"
    path = d/name
    check(path.resolve() == path and digest(path) == files[name]["sha256"], "checkpoint lock")
    state = torch.load(path, map_location="cpu", weights_only=False)
    expect(state, arch=model.name, stream=sid, step=step)
    check(tuple(state["weights"]) == BASE+MAP+CONTENT, "weight order")
    weights = state["weights"]
    for k,p in model.state_dict().items():
        v = weights[k]
        check(v.dtype == p.dtype == torch.float32 and v.shape == p.shape and torch.isfinite(v).all(),
              "projection tensor "+k)
        if k in BASE:
            check(st.identical(v,p), "A1 mismatch")
    model.load_state_dict(weights, strict=True)
    model_id = learn.model_hash(model)
    events = [json.loads(line) for line in log if line.startswith('{"saved"')]
    saved = [e for e in events if e["saved"] == name]
    check(saved and all(e["model"] == model_id and e["sha256"] == files[name]["sha256"]
                        for e in saved), "model receipt")
    opt = state["opt"]
    lrs = [LR] if cell == "KK" else list(rates(cell, step).values())
    expect(state["scheduler"], last_epoch=step, _step_count=step+1, base_lrs=[LR]*len(lrs),
           _last_lr=lrs, lr_lambdas=[None]*len(lrs))
    indices = list(range(len(MAP+CONTENT)))
    partitions = [indices] if cell == "KK" else [indices[:len(MAP)],indices[len(MAP):]]
    for group, ids, lr in zip(opt["param_groups"], partitions, lrs, strict=True):
        expect(group, params=ids, lr=lr, initial_lr=LR, weight_decay=0., betas=(.9,.999),
               eps=1e-8, amsgrad=False, maximize=False)
    check(set(opt["state"]) == set(indices), "Adam state missing")
    for i,k in enumerate(MAP+CONTENT):
        moment = opt["state"][i]
        check(moment["step"].item() == step and moment["exp_avg_sq"].min() >= 0, "Adam steps")
        for key in ("exp_avg", "exp_avg_sq"):
            t = moment[key]
            check(t.shape == weights[k].shape and t.dtype == torch.float32 and torch.isfinite(t).all(),
                  "Adam moment")
    return state, model_id


def prepare(c, rows=None):
    parent, old, files = precheck(c)
    info, _, log = fit.receipt(parent, old, True)
    source(old, Path(__file__).resolve().parents[1])
    locked, _, meta = load_manifest(PANEL, SINGLES, [], shot=2)
    expect(meta, role="train", groups=N*END, views=N*END, objects=N*END, questions=3*N*END)
    check(rows is None or st.identical(rows,locked), "worker rows")
    order = learn.stream(locked, old)
    sid = files["stream.json"]["sha256"]
    check(order == read(parent/"stream.json"), "V3 stream")
    actual = continuation.inputs(parent,old,order,0,END)
    with torch.random.fork_rng(devices=[]):
        model = learn.frozen_init(c, _CPU)
    check(sum(v.numel() for v in params(model).values()) == 774848, "trainable count")
    state, initial = checkpoint(parent,FORK,files,log,model,sid)
    final, target = checkpoint(parent,END,files,log,model,sid)
    check(all(st.identical(state[k],final[k]) for k in RNG), "V3 RNG drift")
    expect(read(parent/"result.json"), initial_step=0, step=END, complete=True, stream=sid,
           training_routes=actual["routes"], trainable=774848, model_hash=target, teacher_calls=0,
           items=N*END, cache_hits=2*N*END, cache_writes=0)
    origin = dict(parent=info["run"], evidence=info["evidence"], stream=sid,
                  checkpoint=c["projection_fork_sha256"], initial=initial, reference=target,
                  reference_sha256=files["step-00192.pt"]["sha256"], actual=actual,
                  opt=state_hash(state["opt"]), scheduler=state_hash(state["scheduler"]))
    return state, final, order, origin


class _CPU:
    device = "cpu"


def compare(d, parent, cell, order, initial, final, actual):
    """Recompute replay checks from saved evidence, both in the worker and after registration."""
    hi = actual["step"]
    rows = continuation.inputs(d,read(d/"config.json"),order,FORK,hi)
    check(rows["routes"] == {"quad":(hi-FORK)*N}, "training exposure")
    expected = [json.loads(v) for v in (parent/"updates.jsonl").read_bytes().splitlines()]
    history = [json.loads(v,object_pairs_hook=unique_keys) for v in (d/"updates.jsonl").read_bytes().splitlines()]
    diffs = Counter()
    with gzip.open(parent/"inputs.jsonl.gz","rt") as old, gzip.open(d/"inputs.jsonl.gz","rt") as new:
        for _ in range(FORK*N):
            next(old)
        for u in history:
            step = u["step"]
            control = cell == "KK" or step == FORK+1
            for _ in range(N):
                a,b = (json.loads(next(f),object_pairs_hook=unique_keys) for f in (old,new))
                a_ce, b_ce = a.pop("ce"), b.pop("ce")
                if not control:
                    # Later projected outputs depend on the intervention. Keep both in the raw logs.
                    for record in (a,b):
                        check(len(record["slots"][-1].pop("adapted_sha256")) == 64, "adapter output hash")
                check(a == b, f"V3 input mismatch at {step}")
                if control and not st.identical(a_ce,b_ce):
                    diffs["object_ce"] += 1
            if control:
                for key in fit.METRICS:
                    if key == "lr" and cell != "KK":
                        continue
                    if not st.identical(u[key],expected[step-1][key]):
                        diffs[key] += 1
            check(u["lr"] == u["groups"]["M"]["lr"] and u["up"] > 0 and
                  math.isclose(u["grad"],math.hypot(*(v["grad"] for v in u["groups"].values())),
                               rel_tol=1e-5), "gradient total")
    groups = {}
    for block, keys in GROUPS.items():
        measured = [u["groups"][block] for u in history]
        for u,v in zip(history,measured,strict=True):
            check(v["lr"] == rates(cell,u["step"])[block] and math.isfinite(v["update_norm"])
                  and (v["update_norm"] > 0) == (v["lr"] > 0) and math.isfinite(v["grad"]),
                  "logged group update")
        def energy(state):
            return sum(float(state["opt"]["state"][(MAP+CONTENT).index(k)]["exp_avg_sq"].double().sum())
                       for k in keys)
        target = energy(initial)
        for v in measured:
            target = .999*target + .001*v["grad"]**2
        check(math.isclose(target,energy(actual),rel_tol=1e-4), "Adam gradient energy "+block)
        delta = {k:float((actual["weights"][k].double()-initial["weights"][k].double()).norm())
                 for k in keys}
        groups[block] = dict(nonzero_lr=sum(v["lr"] > 0 for v in measured),
                             changes=sum(v["update_norm"] > 0 for v in measured),
                             sum_lr=math.fsum(v["lr"] for v in measured),
                             path=math.fsum(v["update_norm"] for v in measured),
                             displacement=math.hypot(*delta.values()), by_tensor=delta)
    checks = {k:st.identical(actual[k],v) for k,v in final.items()} if hi == END else {}
    replay = (all(checks.values()) and not diffs) if cell == "KK" and hi == END else None
    return dict(actual=rows, groups=groups, differences=dict(diffs), state=checks,
                replay_exact=replay, mean_ce=float(np.mean([u["ce"] for u in history])))


def validate(report):
    check(not report["differences"] and report["replay_exact"] is not False, "V3 replay mismatch")
    if report["state"]:
        check(all(report["state"][k] for k in (*RNG,"stream","arch","step")), "state drift")


def train(host, rows, c, out, start):
    check(out.resolve() == out and out.parent == ROOT/"runs" and out.name not in c["parents"]
          and not (out/"stream.json").exists(), "new worker only")
    check(not host.model.training and all(not p.requires_grad for p in host.model.parameters()),
          "frozen host")
    state, final, order, origin = prepare(c,rows)
    put(out,"stream.json",order)
    sid, cell = origin["stream"], c["projection_decay"]
    check(digest(out/"stream.json") == sid, "stream bytes")
    m = learn.frozen_init(c,host).train()
    opt,sched = optimizer(m,LR)
    # AdamW can alias CPU moments or step counters during load_state_dict.
    restore(deepcopy(state),m,opt,sched)
    loaded = snapshot(m,opt,sched,FORK,sid)
    checks = {k:st.identical(loaded[k],v) for k,v in state.items()}
    check(all(checks.values()) and learn.model_hash(m) == origin["initial"], "incomplete restore")
    bind(m,opt,sched,cell)
    put(out,"fork.json",dict(**origin,checks=checks,cell=cell))
    note(initial=origin["initial"],initial_step=FORK,total=END,cell=cell,stream=sid)
    versions = [p._version for p in host.model.parameters()]
    begin = time.monotonic()
    with (out/"updates.jsonl").open("x") as log, gzip.open(out/"inputs.jsonl.gz","xt",compresslevel=1) as audit:
        for step in range(FORK+1,END+1):
            t0 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            losses = []
            for item in order[(step-1)*N:step*N]:
                row = rows[item["i"]]
                routes = host.images(row,c["slots"],must_hit=True)
                slots = learn.inputs(routes,item["route"],item["k"],c,m)
                examples = [(host.pack(slots,q,m),q) for q in (row["questions"][f] for f in SINGLES)]
                logits = host.logits([packed for packed,q in examples])
                ce = task_ce(logits,examples)
                (ce.mean()/N).backward()
                losses.append(float(ce.detach().mean()))
                dump(audit,dict(**item,step=step-1,lengths=[len(a[0]) for a,q in examples],
                                ce=ce.detach().tolist(),slots=slot_info(slots)))
                del ce, logits, examples
            check(all(p.grad is None for p in host.model.parameters()), "host gradient")
            stats = update(m,opt,sched,cell,step)
            torch.cuda.synchronize()
            stats.update(step=step,ce=float(np.mean(losses)),seconds=time.monotonic()-t0,
                         elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
            dump(log,stats)
            if step == FORK+1 or step % 4 == 0:
                note(**stats)
                log.flush()
            if time.monotonic()-start >= c["soft_limit"]-30:
                break
    optimizer_s = time.monotonic()-begin
    st.save(out,m,opt,sched,step,sid)
    check(versions == [p._version for p in host.model.parameters()] and not host.writes
          and host.hits == 2*N*(step-FORK), "host or cache")
    actual = torch.load(out/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)
    check(all(torch.isfinite(v).all() for v in actual["weights"].values())
          and all(st.identical(actual["weights"][k],state["weights"][k]) for k in BASE), "weights")
    report = compare(out,ROOT/"runs"/origin["parent"],cell,order,state,final,actual)
    put(out,"replay.json",report)
    validate(report)
    return dict(complete=step == END, step=step, initial_step=FORK, total_steps=END, frozen=True,
                stream=sid, arch=m.name, trainable=774848, model_hash=learn.model_hash(m),
                projection_decay=cell, training_routes=report["actual"]["routes"], teacher_calls=0,
                suffix_events=report["actual"]["events"], optimizer_s=optimizer_s,
                mean_ce=report["mean_ce"], replay_exact=report["replay_exact"])


def audit(job):
    """Revalidate one registered and complete V6 training Run on CPU."""
    d = ROOT/"runs"/job
    check(d.resolve() == d and d.parent == ROOT/"runs", "run path")
    c = read(d/"config.json")
    state, final, order, origin = prepare(c)
    info,files,log = fit.receipt(d,c,True)
    cell = c["projection_decay"]
    src = Path(c["source_dir"])
    index = read(src/"sha256.json")
    source(read(ROOT/"runs"/origin["parent"]/"config.json"),src)
    for name in ("projection_decay","schedule_train","continuation","tune_exchange","fit_training"):
        key = f"lt/{name}.py"
        check(index[key] == digest(src/key), "source hash "+key)
    for name in ("fork.json","replay.json","step-00192.pt"):
        check(files[name]["sha256"] == digest(d/name), "evidence "+name)
        info["files"][name] = files[name]["sha256"]
    check(files["stream.json"]["sha256"] == origin["stream"], "stream digest")
    expect(read(d/"fork.json"),**origin,checks=dict.fromkeys(state,True),cell=cell)
    model = learn.frozen_init(c,_CPU)
    actual, model_id = checkpoint(d,END,files,log,model,origin["stream"],cell)
    report = compare(d,ROOT/"runs"/origin["parent"],cell,order,state,final,actual)
    validate(report)
    saved = read(d/"replay.json")
    for block in GROUPS:
        # CPU reductions may use different thread counts than the GPU worker.
        new, prior = report["groups"][block], saved["groups"][block]
        for k in GROUPS[block]:
            check(math.isclose(new["by_tensor"][k],prior["by_tensor"][k]),"drift "+k)
        check(math.isclose(new["displacement"],prior["displacement"]),"group drift")
        new.update(by_tensor=prior["by_tensor"],displacement=prior["displacement"])
    check(st.identical(saved,report), "replay report")
    result = read(d/"result.json")
    expect(result, complete=True, frozen=True, step=END, initial_step=FORK, total_steps=END,
           trainable=774848, items=N*END, teacher_calls=0, suffix_events=N*(END-FORK),
           projection_decay=cell, cache_hits=2*N*(END-FORK), cache_writes=0, model_hash=model_id,
           stream=origin["stream"], arch=model.name, training_routes=report["actual"]["routes"],
           mean_ce=report["mean_ce"], replay_exact=report["replay_exact"])
    seconds = read(d/"exit.json")["seconds"]
    check(0 < result["optimizer_s"] < result["wall_s"] < seconds < 1740, "time")
    return dict(label=c["label"], feature=c["feature"], cell=cell, run=d.name, model_hash=model_id,
                gpu_s=seconds, peak_bytes=result["peak_bytes"], origin=origin, receipt=info, **report)
