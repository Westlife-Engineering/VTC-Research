"""I1 CPU audit. Accept only the complete registered smoke or uninterrupted training grid."""
import argparse
import ast
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from . import field_order as fo, receiver_worker as worker, reference_score as rs
from .control_score import read, stable
from .host import tensor_hash
from .learn import model_hash
from .locks import ROOT, REVISION, REAL, digest
from .pixel_mirror import _checked_data
from .resolution import pool_groups
from .routes_map_extract import load
from .score_io import check, load_manifest
from .worker import SINGLES

EXP = Path(os.environ["LT_EXP"])
WARM = "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632"
SIZE = {"qv16":5046272,"qv12v11":3670016,"mlp":3674112}
SMOKE = {(a,"kl") for a in SIZE}
TRAIN = SMOKE | {(a,"task") for a in SIZE} | {("mlp","joint"),("qv12v11","joint")}
STEPS = {"smoke":(0,1,2),"train":(0,24,48,96)}
MANIFEST = ROOT/"manifests/warm.jsonl"
VERSION = "receiver-v1"
LR = 2e-5
STATIC = dict(receiver="d746c86037ab0bc6266c49097f3e1ec3846bd33c844f11be3df3aab3a23a43b7",
              receiver_worker="13d9f689c5d3a6c2d05acb0815e2ee2087580e5a4cff0b4e92606d9811707c72",
              host="89a41af7800ed88d7cbb5b14749cf7c77fe789ee1c4259fbce7be88e56e6de8f",
              routes="05f7808baaa505f78ea4ec4decd38b4466290203917dca4603a479ceb0c59ded")
SHARED = {
    "learn": (("model_hash","save"),"ff155adb192ee1a496e25f7f4b151edcce52ccb6d3079d80cc018b988c0ea917"),
    "worker": (("snapshot","restore","task_ce","seed_all"),"0d4c4f01019a61ae71f1b7e78b37e807b722e7d4898e1cbadb9fe07caeff73e2"),
    "continuation": (("same",),"3eb199691409de0eb223aefae631b1bbb1b2739a98007ac059dac61e143f5925"),
}


def check_source(src):
    for module,h in STATIC.items():
        check(digest(src/"lt"/(module+".py"))==h,"reviewed operator changed "+module)
    for module,(names,h) in SHARED.items():
        raw = (src/"lt"/(module+".py")).read_text()
        txt = "".join(ast.get_source_segment(raw,n) for n in ast.parse(raw).body if
                      isinstance(n,ast.FunctionDef) and n.name in names)
        check(sha256(txt.encode()).hexdigest()==h,"shared functions changed "+module)


def signature(x):
    return sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def valid_hash(x):
    return isinstance(x,str) and len(x)==64 and not set(x)-set("0123456789abcdef")


def config(c,stage):
    arch,obj = c["arch"],c["objective"]
    prefix = "I1-smoke-" if stage=="smoke" else "I1-"
    expected = dict(action=stage,receiver=VERSION,side=448,taps=[16],slots=[0],ref_k=[16],panels=["warm"],
        start=0,stride=1,stop=16 if stage=="smoke" else None,seed=42,deterministic=True,k=256,
        manifests={str(MANIFEST):WARM},require_cache=True,fields=list(SINGLES),objects_per_step=8,
        routes=["grid","random","fps","full"],lr=LR,schedule_steps=96,precision="BF16 host / FP32 adapter",
        attention="sdpa",label=prefix+arch+"-"+obj,model_revision=REVISION,dataset_revision=REAL,
        soft_limit=1580,timeout_seconds=1740)
    misc = {"source_dir","source_hash","commit","env_hash","parents","arch","objective"}
    check((arch,obj) in (SMOKE if stage=="smoke" else TRAIN) and set(c)==set(expected)|misc
          and all(c[k]==v for k,v in expected.items()),"unexpected I1 configuration")
    worker.check(c)
    return arch,obj


def registered(path,stage):
    rec = read(EXP/"results/runs"/(path.name+".json"))
    check(rec["run_id"]==path.name and rec["label"].startswith("I1-") and rec["status"]=="passed"
          and rec["action"]==stage and rec["split"]==["warm"] and rec["acceptance"]["complete"]
          and rec["acceptance"]["frozen"] and rec["acceptance"]["rc"]==0 and
          path.resolve()==(ROOT/"runs"/path.name).resolve() and rec["artifact_uri"]==str(path)
          and rec["evidence"][0]["sha256"]==digest(path/"evidence.json"),"unregistered I1")
    c = read(path/"config.json")
    key = config(c,stage)
    check(rec["config_hash"]==digest(path/"config.json") and rec["working_tree_hash"]==c["source_hash"]
          and rec["parent_run_ids"]==c["parents"] and rec["label"]==c["label"]
          and rec["environment"]==c["env_hash"]==digest(ROOT/"provenance/pip.freeze")
          and rec["hardware"]["host"]=="gpu41" and "3090" in rec["hardware"]["device"],"run lock")
    src = Path(c["source_dir"])
    check(src.is_relative_to(ROOT/"provenance") and str(src)==rec["snapshot_uri"] and
          digest(src/"sha256.json")==c["source_hash"],"source receipt")
    manifest = read(src/"sha256.json")
    modules = (*STATIC,*SHARED)
    check_source(src)
    pinned = {m:manifest["lt/"+m+".py"] for m in modules}
    for m,h in pinned.items():
        check(digest(src/"lt"/(m+".py"))==h,"snapshot "+m)
    check(pinned["worker"]==rec["evaluator_revision"],"worker hash")
    ledger = read(path/"evidence.json")
    files = {"request.json","config.json","exit.json","result.json","stream.json","updates.jsonl",
             "inputs.jsonl.gz",*(f"step-{s:05d}.pt" for s in STEPS[stage])}
    if stage=="smoke":
        files.add("identity.json")
    check(files<=ledger.keys() and {k for k in ledger if k.endswith(".pt")}=={k for k in files if k.endswith(".pt")}
          and all(ledger[k]["sha256"]==digest(path/k) for k in files),"artifact lock")
    check(read(path/"request.json")["config_sha256"]==rec["config_hash"] and
          read(path/"exit.json")["status"]=="passed","completion")
    return key,dict(path=path,c=c,record=rec,source=pinned,ledger=ledger)


def grid(paths,stage):
    todo,locks = {},{}
    for p in paths:
        key,job = registered(p,stage)
        check(key not in todo,"duplicate family and objective")
        todo[key] = job
        stable(locks,"source",job["source"],"source within grid")
    check(todo.keys()==(SMOKE if stage=="smoke" else TRAIN),"incomplete I1 grid")
    return todo


def draw(i,row):
    s = sha256(f"{VERSION}/768/42/{i}".encode()).digest()
    rng = random.Random(s[:16])
    x = rng.random()
    mode = "grid" if x<.5 else "random" if x<.7 else "fps" if x<.85 else "full"
    lo = .5-.4*(i//8)/95
    ratio = math.exp(rng.uniform(math.log(lo),0.))
    k = 256 if mode=="full" else max(1,math.floor(ratio*256))
    return dict(i=i,route=mode,k=k,floor=lo,ratio=ratio,draw_seed=s[16:].hex(),
                view_id=row["view_id"],group=row["group_id"],supports=row["support_view_ids"][:1],
                qids=[row["questions"][f]["question_id"] for f in SINGLES])


def panel():
    check(digest(MANIFEST)==WARM and digest(fo.TOKENIZER)==rs.TOKENIZER,"warm or tokenizer drift")
    rows,_,meta = load_manifest(MANIFEST,SINGLES,[],shot=1)
    check(len(rows)==meta["groups"]==meta["objects"]==768 and meta["questions"]==2304
          and all(r["role"]==r["support_role"]=="train" for r in rows),"warm exposure")
    check({r["image_sha256"] for r in rows}.isdisjoint(r["support_sha256s"][0] for r in rows),
          "query/reference collision")
    order = [draw(i,r) for i,r in enumerate(rows)]
    check(order==worker.sim_stream(rows) and Counter(x["route"] for x in order)==
          dict(grid=390,random=154,fps=114,full=110),"view simulator")
    return rows,order,Tokenizer.from_file(str(fo.TOKENIZER))


def indices(z,item):
    mode,k = item["route"],item["k"]
    rng = random.Random(bytes.fromhex(item["draw_seed"]))
    if mode=="full":
        return list(range(256))
    if mode=="random":
        return sorted(rng.sample(range(256),k))
    if mode=="grid":
        n = math.isqrt(k-1)+1
        w = 16//n
        return sorted(16*(j//n*w+rng.randrange(w))+j%n*w+rng.randrange(w) for j in range(k))
    check(mode=="fps","unknown route")
    x = z.float()
    norm = x.square().sum(1)
    dist = (norm[:,None]+norm[None,:]-2*(x@x.T)).clamp_min(0)
    nxt = rng.randrange(256)
    nearest = torch.full((256,),torch.inf)
    chosen = []
    for j in range(k):
        chosen.append(nxt)
        torch.minimum(nearest,dist[nxt],out=nearest)
        nearest[nxt] = -torch.inf
        nxt = int(nearest.argmax())
    return sorted(chosen)


def cached(vid,sha):
    data,ident,h = load(vid,sha)
    z = _checked_data(data)["z"]
    return z,dict(id=ident,file=h,z=tensor_hash(z))


def reference(z):
    groups = pool_groups(448,16)
    pooled = z[torch.tensor(groups)].float().mean(1).bfloat16()
    slot = dict(idx=[g[0] for g in groups],sources=groups,feature_sha256=tensor_hash(pooled),
                meta=dict(name="pool",hw=[16,16],k=16,grid=[4,4]))
    return slot


def features(row,item,slots,refs,tok):
    vid,sid = row["view_id"],row["support_view_ids"][0]
    if sid not in refs:
        ref,rinfo = cached(sid,row["support_sha256s"][0])
        refs[sid] = reference(ref),rinfo
    expected,rinfo = refs[sid]
    q,info = cached(vid,row["image_sha256"])
    idx = indices(q,item)
    query = dict(idx=idx,sources=[[j] for j in idx],feature_sha256=tensor_hash(q[idx]),
                 meta=dict(name=item["route"],k=item["k"],hw=[16,16],simulator=VERSION))
    check(slots[0]==expected,"reference features "+sid)
    check(slots[1]["idx"]==idx,"CPU selected indices "+item["route"]+" "+vid+
          " differing grid cells "+str(sorted(set(idx)^set(slots[1]["idx"]))))
    check(slots==[expected,query],"query features "+vid)
    qs = [row["questions"][f] for f in SINGLES]
    hashed = [fo.positions(fo.tokens(tok,question["prompt"],1),slots,16) for question in qs]
    return dict(i=item["i"],view_id=vid,reference=sid,route=item["route"],k=item["k"],query=info,
                support=rinfo,layout=signature(slots),positions=[a for a,b in hashed],lengths=[b for a,b in hashed],
                questions=signature(qs))


def host_digest():
    """Stream the native BF16 safetensors in the same parameter order without loading a model."""
    import struct
    from .locks import MODEL, RECEIPT
    receipt = read(RECEIPT)
    check(receipt["revision"]==REVISION,"host revision")
    index = MODEL/"model.safetensors.index.json"
    check(digest(index)==receipt["files"][str(index)][0],"host index")
    mapping = read(index)["weight_map"]
    check(len(mapping)==729 and len(set(mapping.values()))==5,"native weights")
    result = sha256()
    with ExitStack() as ctx:
        readers = {}
        for shard in set(mapping.values()):
            p = MODEL/shard
            check([p.stat().st_size,p.stat().st_mtime_ns]==receipt["files"][str(p)][1:],"host file")
            f = ctx.enter_context(p.open("rb"))
            length, = struct.unpack("<Q",f.read(8))
            readers[shard] = f,8+length,rs.parse(f.read(length))
        for key in sorted(mapping):
            f,start,header = readers[mapping[key]]
            entry = header[key]
            a,b = entry["data_offsets"]
            check(entry["dtype"]=="BF16" and b-a==2*math.prod(entry["shape"]),"host shape")
            result.update(json.dumps((key,"torch.bfloat16",entry["shape"])).encode())
            f.seek(start+a)
            for chunk in range(0,b-a,8<<20):
                n = min(8<<20,b-a-chunk)
                data = f.read(n)
                check(len(data)==n,"short read")
                result.update(data)
    return result.hexdigest()


def lr(step):
    return LR*((step+1)/3 if step<3 else .5*(1+math.cos(math.pi*(step-3)/93)))


def gradient_trace(updates):
    """AdamW's second moment sums are computable from logged L2 norms without gradients."""
    out = [{k:0. for k in ("up","down")}]
    for i,u in enumerate(updates):
        check(u["step"]==i+1 and abs(u["lr"]-lr(i))<1e-15 and u["seconds"]>0 and u["peak"]>0
              and u["up"]>0 and ((i==0 and u["down"]==0) or (i>0 and u["down"]>0))
              and all(math.isfinite(x) for x in u.values()) and
              math.isclose(math.hypot(u["up"],u["down"]),u["grad"],rel_tol=1e-5),"gradient or schedule")
        out.append({k:.999*v+.001*u[k]**2 for k,v in out[-1].items()})
    return out


def verify_adam(state,expected,previous=None):
    step = state["step"]
    g, = state["opt"]["param_groups"]
    sched = state["scheduler"]
    moments = state["opt"]["state"]
    weights = state["weights"]
    ids = list(range(len(weights)))
    check(g["params"]==ids and g["betas"]==(.9,.999) and g["eps"]==1e-8 and
          g["initial_lr"]==LR and g["weight_decay"]==0 and not (g["amsgrad"] or g["maximize"])
          and g["lr"]==lr(step) and sched["base_lrs"]==[LR] and sched["last_epoch"]==step
          and sched["_step_count"]==step+1 and sched["_last_lr"]==[lr(step)] and
          set(moments)==(set(ids) if step else set()),"AdamW parameters/state")
    totals = dict(up=0.,down=0.)
    delta = 0.
    for i,(name,w) in enumerate(weights.items()):
        bucket = "up" if "up." in name else "down"
        check(bucket+"." in name and torch.isfinite(w).all() and w.dtype==torch.float32,"weight tensor")
        if not step:
            check(bucket!="up" or not torch.count_nonzero(w),"nonzero initial residual")
            continue
        st = moments[i]
        m,v = st["exp_avg"],st["exp_avg_sq"]
        check(set(st)=={"exp_avg","exp_avg_sq","step"} and st["step"].item()==step and
              m.shape==v.shape==w.shape and m.dtype==v.dtype==w.dtype and
              torch.isfinite(m).all() and torch.isfinite(v).all() and v.min()>=0,"AdamW moments")
        totals[bucket] += float(v.sum(dtype=torch.float64))
        if previous is not None:
            # The saved first and second moments imply the complete AdamW increment, no weight decay.
            target = previous[name].addcdiv(m,v.sqrt()/math.sqrt(1-.999**step)+1e-8,
                                            value=-lr(step-1)/(1-.9**step))
            delta = max(delta,float((target-w).abs().max()))
            check(delta<1e-7,"AdamW parameter displacement")
    for k,v in totals.items():
        check(math.isclose(expected[k],v,rel_tol=5e-5,abs_tol=1e-18),"second moment vs logged gradient "+k)
    return dict(step=step,max_update_error=delta if previous is not None else None,
                up_moment=totals["up"],down_moment=totals["down"])


def checkpoints(job,updates,result,locks):
    c,d = job["c"],job["path"]
    family,stage = c["arch"],c["action"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        m = worker.build(family,"cpu")
        initial = model_hash(m)
    check(initial==result["initial_model"] and sum(p.numel() for p in m.parameters())==SIZE[family]
          and len(list(m.parameters()))==(4 if family=="mlp" else 112),"initialization or capacity")
    stable(locks,("initial",family),initial,"initial weights")
    trace = gradient_trace(updates)
    previous = None
    baseline = m.state_dict()
    old = {n:t.clone() for n,t in baseline.items()}
    summaries = []
    for step in STEPS[stage]:
        name = f"step-{step:05d}.pt"
        # Only deserialize after registration, source, artifact and hash gates.
        state = torch.load(d/name,map_location="cpu",weights_only=False)
        w = state["weights"]
        check(state["step"]==step and state["stream"]==result["stream"] and state["arch"]==m.name and
              list(w)==list(baseline) and set(state)=={"step","arch","weights","stream","opt","scheduler",
              "torch","gpu","random","numpy"},"snapshot identity")
        info = verify_adam(state,trace[step],previous if stage=="smoke" else None)
        m.load_state_dict(w,strict=True)
        current = model_hash(m)
        check((step==0)==(current==initial),"inactive or non-identity start")
        if step:
            for block in ("up","down"):
                changed = any(not torch.equal(t,old[n]) for n,t in w.items() if block+"." in n)
                check(changed==(block=="up" or step>1),"wrong projection update")
        check(state["torch"].dtype==state["gpu"].dtype==torch.uint8,"random state")
        rng = (tensor_hash(state["torch"]),tensor_hash(state["gpu"]))
        stable(locks,("rng",family,step),rng,"dropout stream across objectives")
        if summaries:
            check(rng[0]==summaries[-1]["cpu_rng"] and
                  (rng[1]!=summaries[-1]["cuda_rng"])==(family!="mlp"),"unexpected RNG use")
        summaries.append(dict(**info,model=current,file=job["ledger"][name]["sha256"],
                              cpu_rng=rng[0],cuda_rng=rng[1]))
        previous = w
    check(current==result["model_hash"],"final weights")
    return summaries


def losses(x,objective):
    ce = np.array(x["ce"],dtype=np.float32)
    check(ce.shape==(3,) and np.isfinite(ce).all() and ce.min()>=0,"invalid task")
    target = ce
    if objective!="task":
        kl = np.array(x["kl"],dtype=np.float32)
        check(kl.shape==(3,) and np.isfinite(kl).all() and kl.min()>-1e-4,"invalid KL")
        target = kl if objective=="kl" else ce+kl
    check(target.tolist()==x["objective"],"loss mismatch")
    return ce.mean(dtype=np.float64),target.mean(dtype=np.float64)


def verify_step(u,group):
    for label,v in zip(("ce","objective"),np.mean(group,axis=0),strict=True):
        check(math.isclose(u[label],v,rel_tol=1e-6,abs_tol=1e-7),"step average "+label)


def identity(a,host,teacher,locks):
    check(a["host_before"]==host==a["host_after"] and a["teacher"]==teacher and a["step_replay"] is True
          and a["frozen"] is True and a["initial"]==a["bare"]!=a["final"]==a["reload"]
          and 0<a["changed"]<math.inf and all(valid_hash(a[k]) for k in ("initial","final","teacher")),
          "smoke identity, reload or freeze")
    stable(locks,"bare",a["bare"],"bare host across families")


def inspect_arm(job,rows,order,tok,views,refs,host,locks):
    c,d,record = job["c"],job["path"],job["record"]
    arch,obj,stage = c["arch"],c["objective"],c["action"]
    smoke = stage=="smoke"
    n = 16 if smoke else 768
    result = read(d/"result.json")
    check(result["complete"] and result["frozen"] and result["step"]==result["total_steps"]==n//8
          and result["initial_step"]==0 and result["training_questions"]==3*n and result["items"]==n
          and result["teacher_calls"]==(0 if obj=="task" else n)
          and result["training_routes"]==dict(Counter(x["route"] for x in order[:n]))
          and result["arch"]==VERSION+"-"+arch and result["trainable"]==SIZE[arch]
          and result["cache_hits"]==(50 if smoke else 1536) and not result["cache_writes"]
          and 0<result["wall_s"]<1740,"training accounting")
    check(result["stream"]==digest(d/"stream.json") and read(d/"stream.json")==order[:n]
          and all(result[k]==record["acceptance"][k] for k in ("model_hash","teacher_calls","stream")),
          "stream or accepted result")
    with (d/"updates.jsonl").open() as f:
        updates = [rs.parse(line) for line in f]
    check(len(updates)==n//8 and result["peak_bytes"]>=max(x["peak"] for x in updates)
          and all(math.isclose(result["mean_"+k],sum(x[k] for x in updates)/len(updates))
                  for k in ("ce","objective")),"training trace")
    kl_sum = 0.
    with gzip.open(d/"inputs.jsonl.gz") as f:
        for i,(line,item) in enumerate(zip(f,order[:n],strict=True)):
            x = rs.parse(line)
            common = {"step","lengths","positions","slots","ce","objective"}
            aux = set() if obj=="task" else {"teacher","teacher_lengths","teacher_query","kl"}
            check(set(x)==set(item)|common|aux and x["step"]==i//8 and all(x[k]==v for k,v in item.items()),
                  "example or objective drift")
            if i not in views:
                views[i] = features(rows[i],item,x["slots"],refs,tok)
            v = views[i]
            check(v["layout"]==signature(x["slots"]) and v["lengths"]==x["lengths"]
                  and v["positions"]==x["positions"],"layout, M-RoPE or token count drift")
            if obj!="task":
                check(valid_hash(x["teacher"]) and x["teacher_query"]==v["query"]["z"] and
                      x["teacher_lengths"]==[length+256-item["k"] for length in v["lengths"]],
                      "teacher input")
                stable(v,"teacher",x["teacher"],"Full teacher across jobs")
                kl_sum += sum(x["kl"])
            if i<8:
                stable(locks,("ce",i),x["ce"],"first-step answers")
                if obj!="task":
                    stable(locks,("kl",i),x["kl"],"first-step KL")
                    if item["route"]=="full":
                        check(max(map(abs,x["kl"]))<1e-6,"nonzero identity KL")
            if i<16 and obj=="kl":
                stable(locks,("prefix",arch,i),signature(x),"smoke-to-training prefix")
            if i%8==0:
                group = []
            group.append(losses(x,obj))
            if i%8==7:
                verify_step(updates[i//8],group)
    state = checkpoints(job,updates,result,locks)
    if smoke:
        identity(read(d/"identity.json"),host,views[0]["teacher"],locks)
    return dict(label=c["label"],run=d.name,arch=arch,objective=obj,parameters=SIZE[arch],
                steps=len(updates),questions=3*n,teacher_calls=result["teacher_calls"],
                first_ce=updates[0]["ce"],last_ce=updates[-1]["ce"],mean_ce=result["mean_ce"],
                mean_kl=kl_sum/(3*n) if obj!="task" else None,mean_loss=result["mean_objective"],
                first_grad=updates[0]["grad"],last_grad=updates[-1]["grad"],
                max_grad=max(x["grad"] for x in updates),wall_s=result["wall_s"],peak=result["peak_bytes"],
                initial=result["initial_model"],final=result["model_hash"],stream=result["stream"],
                evidence=record["evidence"][0]["sha256"],config=record["config_hash"],source=c["source_hash"],
                snapshots=state)


def parents(todo):
    paths = {}
    for (arch,_),job in todo.items():
        ids = job["c"]["parents"]
        check(len(ids)==1 and Path(ids[0]).name==ids[0],"expected one smoke per family")
        stable(paths,arch,ROOT/"runs"/ids[0],"same smoke")
    smoke = grid(paths.values(),"smoke")
    for (arch,_),job in smoke.items():
        check(job["path"]==paths[arch],"wrong smoke family")
    return smoke


def run(paths,stage,out):
    check_source(EXP)
    todo = grid(paths,stage)
    smoke = todo if stage=="smoke" else parents(todo)
    print("registered snapshots checked",stage,flush=True)
    rows,order,tok = panel()
    host = host_digest()
    check(host=="6cdde93965ac34d3f2b603e5e2dbe8850329f60a84902909a426cdabdfa647c7","local host changed")
    refs,views,locks = {},{},{}
    bundles = [smoke] if stage=="smoke" else [smoke,todo]
    evidence = []
    for batch in bundles:
        for key in sorted(batch):
            arm = inspect_arm(batch[key],rows,order,tok,views,refs,host,locks)
            print(arm["label"],arm["steps"],arm["mean_ce"],arm["mean_kl"],flush=True)
            evidence.append(arm)
        check(len({a["final"] for a in evidence})==len(evidence),"identical trained checkpoints")
    n = len(views)
    budgets = [v["k"] for v in order[:n]]
    check(all("teacher" in v for v in views.values()),"incomplete teacher coverage")
    report = dict(command=sys.argv,stage=stage,warm=WARM,host=host,groups=n,questions=3*n,
                  support_views=len(refs),routes=dict(Counter(v["route"] for v in order[:n])),
                  k_min=min(budgets),k_max=max(budgets),k_mean=sum(budgets)/n,ref_k=16,
                  all_cpu_indices_exact=True,tokenizer=rs.TOKENIZER,
                  smoke_sources=next(iter(smoke.values()))["source"],
                  sources=next(iter(todo.values()))["source"],audit=digest(__file__),
                  arms=evidence[-len(todo):],parents=evidence[:-len(todo)],outputs={})
    out.mkdir(exist_ok=True)
    with (out/"views.jsonl").open("x") as f:
        for i in range(n):
            f.write(json.dumps(views[i],sort_keys=True,allow_nan=False)+"\n")
    with (out/"arms.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,[k for k in evidence[0] if k!="snapshots"],extrasaction="ignore")
        writer.writeheader()
        writer.writerows(evidence)
    for name in ("views.jsonl","arms.csv"):
        report["outputs"][name] = digest(out/name)
    with (out/"summary.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print("summary",digest(out/"summary.json"),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke",type=Path,nargs=3)
    group.add_argument("--train",type=Path,nargs=8)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and __debug__ and
          args.out.resolve().parent==(ROOT/"scores").resolve() and not args.out.is_symlink()
          and (not args.out.exists() or not any(args.out.iterdir())),"CPU and fresh scores directory required")
    run(args.smoke or args.train,"smoke" if args.smoke else "train",args.out)


if __name__=="__main__":
    main()
