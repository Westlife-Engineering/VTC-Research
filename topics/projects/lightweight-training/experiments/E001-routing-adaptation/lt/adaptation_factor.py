"""Registered E001 A2 matching and adaptation-by-compression paired analysis on dev1/dev2."""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from . import continuation, exposure_audit as exposure, key_access_audit as k1, selector_audit as vs
from .control_score import digest, load_panels, read, stable
from .locks import ROOT
from .score_io import FIELDS, check

EXP = Path(__file__).resolve().parents[1]
PANEL = "a2_stratified_3072"
FULL_PREFIX = "20261228T001635Z-gpu41-1ab93eff0fdc464db42e5df4a7e4f8d8"
# Registered eval, K, training condition, included test routes. Full always retains 256.
JOBS = (
    ("20261228T023019Z-gpu41-b38b809fb62e4aa8842b9890b18065b2",64,"none",("wide","div","full")),
    ("20261228T023019Z-gpu41-a72fd586b063448293a4fbb462ce0083",16,"none",("wide",)),
    ("20261228T005111Z-gpu41-0f71580989ff4d409a87bcf2a5e86529",64,"full",("wide","div","full")),
    ("20261228T010821Z-gpu41-708ebe7ff10442a0b5f25a6a8af9f157",16,"full",("wide",)),
    ("20261228T005111Z-gpu41-f39fd0feb4e649469da6096d5e070410",64,"wide",("wide","full")),
    ("20261228T005111Z-gpu41-df7a785352e84d5e81ab1e3be1ba1919",64,"div",("div","full")),
    ("20261228T010821Z-gpu41-2819df14e0784576b598e30b921b679b",16,"wide16",("wide",)),
    ("20261228T005111Z-gpu41-7dbf7a17018949e9a5e046ea8f4a780c",64,"wide16",("full",)),
)
BUDGET = {"wide":64,"div":64,"full":256,"wide16":16}
ROUTE = {name:("wide" if name=="wide16" else name) for name in BUDGET}


def source(c,locks):
    """Compare executable host and objective bodies, not filenames or branch names."""
    src = Path(c["source_dir"])
    wanted = {"host":("Adapter","Host","Text","make_slots","template","freeze_key")}
    if c["action"]=="train":
        wanted.update(worker=("task_ce","optimizer"), learn=("model_hash",))
    for module,symbols in wanted.items():
        path = src/f"lt/{module}.py"
        text = path.read_text()
        check(digest(path)==read(src/"sha256.json")[f"lt/{module}.py"],"source bytes")
        tree = ast.parse(text)
        for symbol in symbols:
            node, = [n for n in tree.body if getattr(n,"name",None)==symbol]
            stable(locks["functions"],module+"."+symbol,sha256(ast.dump(node).encode()).hexdigest(),
                   f"executable drift {symbol}")
    stable(locks["env"],"environment",c["env_hash"],"environment drift")


def evaluations(tok):
    files, proof, answers, train = [], [], {}, {}
    panels = load_panels(ROOT/"manifests",k1.DEVS,1,files)
    rows = [r for v in panels.values() for r in v]
    check(len(rows)==len({r["group_id"] for r in rows})==384 and
          all(r["role"]=="design" and r["support_role"]=="bank" for r in rows),"evaluation panel")
    locks = defaultdict(dict)
    for run,k,tag,routes in JOBS:
        d = ROOT/"runs"/run
        c,res,card = vs.registered(d,ROOT,EXP)
        source(c,locks)
        raw = tag=="none"
        label = f"VS1-{k}-none" if raw else f"A2-{'low' if k==16 else 'dev'}-{tag}-384"
        check(c["label"]==label and c["k"]==k and c["panels"]==list(k1.DEVS) and
              c["taps"]==(vs.TAPS if raw else [16]) and c["require_cache"] and
              c["micro_eval"]==4 and set(routes)<=set(c["routes"]) and
              res["cache_hits"]==768 and res["cache_writes"]==0,"eval protocol")
        if raw:
            check(c["adapter"]==res["weights"]=="none" and not c.get("init"),"raw weights")
        else:
            ckpt = Path(c["init"])
            check(c["arch"]=="m512" and ckpt.parent.name in c["parents"] and
                  ckpt.name=="step-00384.pt" and ckpt.parent.parent==ROOT/"runs","training link")
            stable(train,tag,(ckpt.parent,c["init_sha256"],res["weights"]),"transfer weights")
        # Validate every request in the source files, retain only the declared comparison.
        by,stats = vs.ingest((d,c,card,tag,routes),ROOT,panels,files,tok,locks,None)
        proof.append(stats)
        for route,p in by.items():
            test = "wide16" if k==16 else route
            check((tag,test) not in answers and len(p)==1536,"arm duplication")
            answers[tag,test] = p
        print(label,"passed",flush=True)
    check(set(train)==set(BUDGET) and len(locks["query"])==4*384,"condition coverage")
    for r in rows:
        q = locks["query"]
        vid = r["view_id"]
        check(set(q[16,"wide",vid]["idx"])<=set(q[64,"wide",vid]["idx"]),"wide nested layout")
    return panels,answers,train,locks,dict(files=files,evaluations=proof)


def independent(train,dev):
    check({r["group_id"] for r in train}.isdisjoint(r["group_id"] for r in dev),"group overlap")
    def roles(rows):
        return {r["image_sha256"] for r in rows},{r["support_sha256s"][0] for r in rows}
    pools = [*roles(train),*roles(dev)]
    if all("support_group_ids" in r for r in [*train,*dev]):
        ids = [{r[key] if key=="group_id" else r[key][0] for r in rows}
               for rows in (train,dev) for key in ("group_id","support_group_ids")]
        check(sum(map(len,ids))==len(set.union(*ids)),"reference object overlap")
    check(sum(map(len,pools))==len(set.union(*pools)),"image overlap")
    check(len(pools[0])==len(train) and len(pools[2])==len(dev),"duplicate image")
    return [len(p) for p in pools]


def segment(d,start,end,stream,rows,tag,lengths,locks):
    log = read(d/"evidence.json")
    cfg = read(d/"config.json")
    res = read(d/"result.json")
    source(cfg,locks)
    n,route = BUDGET[tag],ROUTE[tag]
    stepfile = f"step-{end:05d}.pt"
    paths = ["config.json","request.json","exit.json","result.json","stream.json","updates.jsonl",
             "inputs.jsonl.gz","stdout.log",stepfile]
    paths += ["continuation.json" if start else "step-00000.pt"]
    check(all(digest(d/k)==log[k]["sha256"] for k in paths),"training hashes")
    check(res["initial_step"]==start and res["step"]==end and res["items"]==3072
          and res["total_steps"]==384 and res["complete"]==(end==384) and
          res["training_routes"]=={route:(end-start)*8} and res["teacher_calls"]==0 and
          res["cache_writes"]==0 and res["cache_hits"]==(end-start)*16 and res["trainable"]==3674112
          and res["stream"]==log["stream.json"]["sha256"],"segment boundary")
    saves = [json.loads(s) for s in (d/"stdout.log").read_text().splitlines() if s.startswith('{"saved":')]
    check(any(s["saved"]==stepfile and s["sha256"]==log[stepfile]["sha256"] and
              s["model"]==res["model_hash"] for s in saves),"saved model")
    if start==0:
        initial = saves[0]
        check(initial["saved"]=="step-00000.pt" and initial["sha256"]==log[initial["saved"]]["sha256"],
              "initial model")
        stable(locks["initial"],"model",initial["model"],"initialization mismatch")
    actual = continuation.inputs(d,cfg,stream,start,end)
    updates = [json.loads(line) for line in (d/"updates.jsonl").read_text().splitlines()]
    check(all(u["lr"]==.0001 and u["up"]>0 and np.isfinite(u["grad"]) for u in updates),"optimizer")
    with gzip.open(d/"inputs.jsonl.gz","rt") as f:
        for i,line in zip(range(start*8,end*8),f,strict=True):
            item = json.loads(line)
            row = rows[i]
            vid = row["view_id"]
            check(item["lengths"]==[x+n for x in lengths[i]] and
                  set(item)==set(stream[i])|{"step","lengths","ce","slots"},"training input")
            ref,q = item["slots"]
            vs.validate_slot(ref,"pool",16,vid,None,None)
            vs.validate_slot(q,route,n,vid,None,None)
            stable(locks["train_ref"],row["support_view_ids"][0],ref,"train support")
            check((tag,vid) not in locks["train_q"],"duplicate training observation")
            locks["train_q"][tag,vid] = q
    return dict(run=d.name,registration=digest(EXP/"results/runs"/(d.name+".json")),
                evidence=digest(d/"evidence.json"),source=cfg["source_hash"],
                weights=res["model_hash"],checkpoint=log[stepfile]["sha256"],**actual)


def training(tag,link,rows,lengths,locks):
    d,sha,model = link
    c,res,card = vs.registered(d,ROOT,EXP,"train")
    n,route = BUDGET[tag],ROUTE[tag]
    exposure.expect(c,label="A2-"+tag,arch="m512",panels=[PANEL],fields=list(FIELDS[:3]),epochs=1,
                    k=n,routes=[route],objects_per_step=8,lr=.0001,taps=[16],require_cache=True,
                    start=0,stride=1,stop=None,manifests={str(ROOT/"manifests"/(PANEL+".jsonl")):exposure.LOCKS[PANEL]})
    check(not any(c.get(key) for key in ("init","auxiliary","menu","contrast","budgets","feature"))
          and bool(c.get("resume"))==(tag=="full"),"task CE only")
    stream = read(d/"stream.json")
    for i,(r,s) in enumerate(zip(rows,stream,strict=True)):
        check(s==dict(i=i,epoch=0,view_id=r["view_id"],k=n,route=route,supports=r["support_view_ids"][:1],
                      qids=[r["questions"][f]["question_id"] for f in FIELDS[:3]]),"scheduled exposure")
    cleaned = [{n:v for n,v in s.items() if n not in ("k","route")} for s in stream]
    order = sha256(json.dumps(cleaned,sort_keys=True).encode()).hexdigest()
    stable(locks["exposure"],"matched",order,"schedule differs outside route and k")
    parts = []
    start = 0
    if c.get("resume"):
        p = ROOT/"runs"/FULL_PREFIX
        start = 326
        entry = read(EXP/"results/runs"/(p.name+".json"))
        old,resume = read(p/"config.json"),read(d/"continuation.json")
        check(entry["status"]=="incomplete" and entry["action"]=="train" and entry["run_id"]==p.name
              and entry["config_hash"]==digest(p/"config.json")==read(p/"request.json")["config_sha256"]
              and entry["evidence"][0]["sha256"]==digest(p/"evidence.json")
              and entry["working_tree_hash"]==old["source_hash"]==digest(Path(old["source_dir"])/"sha256.json")
              and read(p/"exit.json")["rc"]==75 and p.name in c["parents"]
              and continuation.protocol(old)==continuation.protocol(c)
              and digest(p/"stream.json")==digest(d/"stream.json")
              and Path(c["resume"])==p/"step-00326.pt","continuation mismatch")
        prefix = segment(p,0,start,stream,rows,tag,lengths,locks)
        check(resume["step"]==start and resume["parent"]==p.name and
              resume["model"]==prefix["weights"] and resume["source_before"]==old["source_hash"] and
              resume["source_after"]==c["source_hash"] and resume["checkpoint"]==c["resume_sha256"]==prefix["checkpoint"]
              and resume["checks"]==dict.fromkeys(("weights","opt","scheduler","random","numpy","torch","gpu"),True)
              and resume["actual"]=={k:prefix[k] for k in ("events","routes","first_step","last_step",
                                                           "updates_sha256","inputs_sha256")},"resume evidence")
        parts.append(prefix)
    parts.append(segment(d,start,384,stream,rows,tag,lengths,locks))
    check(sum(p["events"] for p in parts)==3072 and res["model_hash"]==model
          and parts[-1]["checkpoint"]==sha,"weight chain")
    print("A2-"+tag,"passed",flush=True)
    return dict(tag=tag,k=n,ref=16,stream=res["stream"],matched_order=order,segments=parts,**card)


def training_panel(tok):
    from .score_io import validate_question
    rows = exposure.training(ROOT,PANEL)
    lengths,questions = [],set()
    for r in rows:
        line = []
        for field in FIELDS[:3]:
            q = r["questions"][field]
            validate_question(r,field,q)
            questions.add(q["question_id"])
            # Text includes two placeholder IDs. The first is replaced by 16 support embeddings.
            line.append(k1.fo.tokens(tok,q["prompt"],1)[-1]+14)
        lengths.append(line)
    check(len(rows)==3072 and len(questions)==9216,"training panel")
    return rows,lengths


def check_cache(rows,locks,dev):
    """Compare both tap caches on the development cohort; verify selected bytes on training."""
    seen = set()
    for r in rows:
        for role,vid,sha in (("query",r["view_id"],r["image_sha256"]),
                             ("reference",r["support_view_ids"][0],r["support_sha256s"][0])):
            if (role,vid) in seen:
                continue
            seen.add((role,vid))
            key = vs.LOW.key(vid,sha,[16])
            ident = vs.LOW.ident(vid,sha,[16])
            path = ROOT/"cache/vision-448"/(ident+".pt")
            item = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
            check(item["key"]==key and item["id"]==ident,"cache key")
            z = item["data"]["z"]
            check(z.shape==(256,3584) and z.dtype==torch.bfloat16,"z")
            alt = None
            if dev:
                other,alt,_ = vs.cached(ROOT,vid,sha,vs.TAPS)
                check(all(torch.equal(other[k],item["data"][k]) for k in ("z","h16")),
                      "cross-tap cache mismatch "+vid)
            if role=="reference":
                slots = [locks["support" if dev else "train_ref"][vid]]
            elif dev:
                slots = [locks["query"][64,name,vid] for name in ("wide","div","full")]
                slots.append(locks["query"][16,"wide",vid])
            else:
                slots = [locks["train_q"][name,vid] for name in BUDGET]
            for s in slots:
                check(vs.slot_hash(z,s)==s["feature_sha256"],"selected features "+vid)
            yield dict(panel="design" if dev else "train",role=role,view=vid,slots=len(slots),
                       key=ident,other=alt,z=k1.rs.signature(z),
                       h16=k1.rs.signature(item["data"]["h16"]) if dev else None)


def outcome(row,arm):
    m = k1.metrics(row,arm)
    m["three_mean"] = sum(m[f+"_hit"] for f in FIELDS[:3])/3.
    if row["visibility"]=="visible":
        m["joint_actual"] = m["loc_hit"] and m["type_hit"]
        m["joint_strict"] = m["loc_strict"] and m["type_strict"]
        m["joint_fractional"] = m["loc_fractional"]*m["type_fractional"]
    return m


def components(x,arms,route):
    """The first two pairs isolate training gains on the two deployment inputs."""
    y = dict(zip(arms,np.moveaxis(x,-1,0),strict=True))
    raw,ref = y["none",route],y["none","full"]
    own,base,fixed = y[route,route],y["full","full"],y["full",route]
    result = dict(adapt_compressed=(raw,own),adapt_full=(ref,base),
                  raw_gap=(ref,raw),trained_gap=(base,own),
                  interaction=(raw-ref,own-base),
                  full_fixed=(raw-ref,fixed-base),specialize=(fixed,own))
    if (route,"full") in y:
        back = y[route,"full"]
        result.update(compressed_fixed=(raw-ref,own-back),back_to_full=(base,back),
                      match_training=(back-base,own-fixed))
    return result


def estimate(data,arms,metrics,products,draws,seed,info,positive=None):
    """Reuse one resampling scheme per subset. AUROCs are recomputed inside each draw."""
    n = len(products)
    check(data.shape==(n,len(metrics),len(arms)) and np.isfinite(data).all(),"metric grid")
    if positive is None:
        mean = data.mean(0)
        boot = k1.bootstrap(data.reshape(n,-1),products,draws,seed)
    else:
        mean,boot = k1.auc_replicates(data[:,0],positive,products,draws,seed)
        mean = mean[None,:]
    check(boot is not None,"insufficient clusters")
    boot = boot.reshape(-1,*mean.shape)
    context = dict(**info,n=n,products=len(set(products)),draws=len(boot))
    for route in ("wide","wide16","div"):
        summary = components(mean,arms,route)
        samples = components(boot,arms,route)
        obs = components(data,arms,route) if positive is None else {}
        for effect,(a,b) in summary.items():
            lo,hi = np.percentile(samples[effect][1]-samples[effect][0],[2.5,97.5],axis=0)
            change = obs[effect][1]-obs[effect][0] if obs else None
            for j,metric in enumerate(metrics):
                yield dict(**context,route=route,k=BUDGET[route],metric=metric,effect=effect,
                           start=a[j],end=b[j],delta=b[j]-a[j],lo=lo[j],hi=hi[j],
                           up=int((change[:,j]>0).sum()) if obs else None,
                           down=int((change[:,j]<0).sum()) if obs else None)


def summarize(panels,answers,draws,seed):
    arms = list(answers)
    all_rows = sum(panels.values(),[])
    values = {r["view_id"]:[outcome(r,answers[a]) for a in arms] for r in all_rows}
    for panel,rows in {**panels,"pooled":all_rows}.items():
        for subset in ("all","visible","tiny","normal","invisible"):
            part = [r for r in rows if subset in k1.slices(r)]
            obs = [values[r["view_id"]] for r in part]
            metrics = sorted(set.intersection(*(set(a[0]) for a in obs)))
            data = np.array([[[m[key] for m in rec] for key in metrics] for rec in obs],float)
            groups = [r["category"] for r in part]
            yield from estimate(data,arms,metrics,groups,draws,seed,dict(panel=panel,subset=subset))
        for negative in ("normal","invisible","both"):
            part = [r for r in rows if negative=="both" or r["visibility"] in (negative,"visible")]
            groups = [r["category"] for r in part]
            pos = [r["visibility"]=="visible" for r in part]
            data = np.array([[[v["vis_score"] for v in values[r["view_id"]]]] for r in part])
            yield from estimate(data,arms,["AUROC"],groups,draws,seed,
                                dict(panel=panel,subset="visible_vs_"+negative),pos)


def run(out,draws,seed):
    check(out.resolve().parent==ROOT/"scores" and not out.exists() and draws>0,"new score path required")
    check(digest(k1.fo.TOKENIZER)==k1.rs.TOKENIZER,"tokenizer lock")
    tok = Tokenizer.from_file(str(k1.fo.TOKENIZER))
    panels,answers,train,locks,meta = evaluations(tok)
    dev = sum(panels.values(),[])
    cache = list(check_cache(dev,locks,True))
    print("dev taps, z and h16",len(cache),"passed",flush=True)
    rows,lengths = training_panel(tok)
    pools = independent(rows,dev)
    traces = [training(tag,train[tag],rows,lengths,locks) for tag in BUDGET]
    cache.extend(check_cache(rows,locks,False))
    print("cache identities",pools,flush=True)
    effects = list(summarize(panels,answers,draws,seed))
    meta.update(panel=dict(groups=len(dev),names=list(k1.DEVS),shot=1),training=traces,
                initial=locks["initial"],functions=locks["functions"],exposure=exposure.LOCKS[PANEL],
                pools=pools,bootstrap=draws,seed=seed,cluster="product",audit=digest(Path(__file__)),
                tokenizer=k1.rs.TOKENIZER,command=[sys.executable,*sys.argv],
                arms=[dict(adapter=a,test=b,kq=BUDGET[b],kr=[16],greedy_conflicts=0) for a,b in answers])
    k1.save(out,dict(cache=cache,effects=effects),meta)
    print("passed",out,digest(out/"summary.json"),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a = parser.parse_args()
    run(a.out,a.bootstrap,a.seed)


if __name__=="__main__":
    main()
