"""VS3. Audit the frozen four-network experiment and compare within-view route gaps.

CLI accepts the complete set of VS1 and VS3 registrations in any order. No
model runs, masks, or feature caches are needed. Archived VS1 predictions bind
the layouts to the prior independent cache replay.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import selector_audit as vs
from .control_score import digest, load_panels, read, stable
from .score import bootstrap
from .score_compare import auc_replicates
from .score_io import FIELDS, NONE, check, load_manifest

WARM = "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632"
STREAM = "9a2a321cc1ae72dc2d2f2522d3b9d30ec82cccffea0618fbb2b5d0b9f89c2a75"
HISTORY = "selector-audit-20261228T023949Z-gpu41-83e488ca-6786-4fda-80b4-6f75adbd0a66"
RECEIPT = "9a6cbe90f0913ca67393f7503bd6904ccff40478c98ca4b609d12109831632b1"
ALIGNED = "61d15d2f5b31cba0d85fae3aec72c6a249ad1678141e5d9b5d1bcbb22f076211"
TRACE = dict(support="1f89155c99ddae17138b2afb2df74a9a3e4fcccc56977a3a3bcf6128314dca81",
             query="c6672945ba8a7cc77d0e2eaa82e738778ae232913af11d4ce0828a643e4682cd",
             position="feea5fd646e9b4ca6c8903d5eb5d8240a8aff9ece7d1cc402033e5988c44dbe0",
             scores="260cb8e473cdd9b2f1aba9f017e7ad2ba9aa34fcbe0fed260a0afa0cc1c718e4",
             gate="5a5d183150f936e6a02d206e58ea0f975033cbd654df7eb8d870ee0aff825935",
             cutoff="aed1562ce6069e8fb7d6cb303f2b5c36f86820fee6d830293cca22eadc3df92b")
PARAMS = dict(m512=3674112, t320=3694720, m128=921216, m1536=11015168)
NETWORKS = ("none", *PARAMS)
SHARED = ("global", "div", "pool")
PANELS = ("dev1", "dev2")
ROUTES = {16:("selector","wide","div","r69-1s","pool"),
          64:("selector","wide","div","r69-1s","pool","full")}
OUTCOMES = {"visible":("singles", "loc_hit", "joint_strict", "vis_alarm", "type_hit",
                       "loc_strict", "type_strict"),
            "normal":("vis_alarm",), "invisible":("vis_alarm",)}


def history(root):
    path = root/"scores"/HISTORY
    check(digest(path/"summary.json")==RECEIPT,"VS1 audit receipt")
    old = read(path/"summary.json")
    check(old["groups"]==384 and old["unique_queries"]==4224 and old["positions"]==16896
          and old["changed_first"]==old["changed_scores"]==0 and old["gate"]==vs.GATE
          and digest(path/"cache.csv")==old["outputs"]["cache.csv"], "VS1 cache proof")
    runs = {r["label"]:r for r in old["runs"] if r["label"].startswith("VS1-")}
    check(len(runs)==4,"VS1 baseline coverage")
    return runs,old["outputs"]["cache.csv"]


def definitions(c, deploy=False):
    """Compare code at the actual training/evaluation snapshots without importing them."""
    targets = {"host":["Adapter","Text"], "learn":["model_hash"]}
    if deploy:
        targets["host"].extend(["pack","logits"])
    out = {}
    for module,names in targets.items():
        tree = ast.parse((Path(c["source_dir"])/"lt"/(module+".py")).read_text())
        for name in names:
            node, = [n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef))
                     and n.name==name]
            out[name] = sha256(ast.dump(node).encode()).hexdigest()
    return out


def planned(exp, file, c):
    key = "configs/"+file+".json"
    source = Path(c["source_dir"])
    h = digest(exp/key)
    check(digest(source/key)==read(source/"sha256.json")[key]==h, "config snapshot "+key)
    spec = read(source/key)
    job, = [j for j in spec["jobs"] if j["label"]==c["label"]]
    expected = {**spec["common"],**job}
    parents = list(expected["parents"])
    for field in ("init","gate"):
        if field in expected:
            name = Path(expected[field]).parent.name
            if name not in parents:
                parents.append(name)
    check(c["parents"]==parents and all(c[k]==v for k,v in expected.items() if k!="parents"),
          "resolved settings")
    return h


def warm_manifest(root):
    files = []
    path = root/"manifests/warm.jsonl"
    check(digest(path)==WARM, "A1 warm manifest")
    rows,qs,info = load_manifest(path,FIELDS[:3],files,1)
    check(info["role"]=="train" and len(rows)==info["groups"]==768 and len(qs)==2304,
          "warm scope")
    return rows


def validate_warm_input(item, row, i):
    """Bind a training event to its frozen row, retaining both pre-adapter hashes."""
    route = SHARED[i%3]
    request = dict(i=i, epoch=0, view_id=row["view_id"], route=route, k=64,
                   supports=row["support_view_ids"][:1],
                   qids=[row["questions"][f]["question_id"] for f in FIELDS[:3]])
    check(all(item[k]==v for k,v in request.items()) and item["step"]==i//8
          and item["lengths"]==[136,177,157] and len(item["ce"])==3
          and all(math.isfinite(x) and x>=0 for x in item["ce"]), "A1 training request")
    ref,q = item["slots"]
    vs.validate_slot(ref,"pool",16,row["view_id"],{},None)
    if route=="global":
        idx = q["idx"]
        check(len(idx)==64 and idx==sorted(set(idx)) and 0<=idx[0]<=idx[-1]<256
              and q["sources"]==[[x] for x in idx] and q["meta"]==dict(name="global",hw=[16,16],k=64)
              and len(bytes.fromhex(q["feature_sha256"]))==32,"A1 Global input")
    else:
        vs.validate_slot(q,route,64,row["view_id"],{},None)
    return request


def training(root, exp, network, checkpoint, rows):
    d = checkpoint.parent
    c,res,proof = vs.registered(d,root,exp,"train")
    plan = planned(exp,"a1-b1",c)
    check(c["label"]=="A1-"+network and c["arch"]==res["arch"]==network
          and c["panels"]==["warm"] and c["manifests"]=={str(root/"manifests/warm.jsonl"):WARM}
          and c["fields"]==list(FIELDS[:3]) and c["routes"]==list(SHARED) and c["k"]==64
          and c["taps"]==[16] and c["objects_per_step"]==8 and c["lr"]==.0001 and c["require_cache"]
          and (c["start"],c["stop"],c["stride"])==(0,None,1)
          and not any(c.get(k) for k in ("init","resume","auxiliary","selector","menu","contrast"))
          and res["initial_step"]==0 and res["total_steps"]==res["step"]==96 and res["items"]==768
          and res["teacher_calls"]==res["cache_writes"]==0 and res["cache_hits"]==1536
          and res["trainable"]==PARAMS[network] and res["training_routes"]==dict.fromkeys(SHARED,256)
          and checkpoint.name=="step-00096.pt", "A1 recipe "+network)
    ledger = read(d/"evidence.json")
    hashes = {key:digest(d/key) for key in (checkpoint.name,"stream.json","inputs.jsonl.gz",
                                            "updates.jsonl","stdout.log")}
    check(all(ledger[k]["sha256"]==v for k,v in hashes.items()) and
          hashes["stream.json"]==res["stream"]==STREAM,"A1 artifacts")
    reg = read(exp/"results/runs"/(d.name+".json"))
    check(reg["parent_run_ids"]==c["parents"] and reg["acceptance"]["model_hash"]==res["model_hash"]
          and reg["acceptance"]["stream"]==STREAM, "A1 identity")
    saved = [vs.rs.parse(s) for s in (d/"stdout.log").read_text().splitlines()
              if s.startswith('{"saved"') and checkpoint.name in s]
    check(saved and all(x["sha256"]==hashes[checkpoint.name] and x["model"]==res["model_hash"]
                        for x in saved),
          "A1 checkpoint log")
    order = read(d/"stream.json")
    same = sha256()
    ce = []
    with gzip.open(d/"inputs.jsonl.gz") as f:
        for i,(row,planned_input,line) in enumerate(zip(rows,order,f,strict=True)):
            item = vs.rs.parse(line)
            check(validate_warm_input(item,row,i)==planned_input,"training plan vs actual")
            ce.append(item.pop("ce"))
            same.update(json.dumps(item,sort_keys=True,separators=(",",":")).encode()+b"\n")
    updates = [vs.rs.parse(s) for s in (d/"updates.jsonl").read_bytes().splitlines()]
    check(len(updates)==96 and all(u["step"]==j+1 and u["lr"]==.0001 and math.isfinite(u["grad"])
          for j,u in enumerate(updates)) and np.allclose(np.asarray(ce).reshape(96,8,3).mean((1,2)),
          [u["ce"] for u in updates],rtol=1e-5,atol=1e-6), "A1 updates")
    check(same.hexdigest()==ALIGNED, "A1 input identity")
    return dict(label=c["label"],run_id=d.name,source=c["source_hash"],configuration=plan,
                definitions=definitions(c),
                environment=c["env_hash"],parameters=res["trainable"],steps=96,inputs=same.hexdigest(),
                weights=res["model_hash"],checkpoint=hashes[checkpoint.name],hashes=hashes,**proof)


def check_training(trained):
    check(set(trained)==set(PARAMS) and len({r["weights"] for r in trained.values()})==4,
          "distinct warm checkpoints")
    for key in ("configuration","inputs","environment","source"):
        check(len({r[key] for r in trained.values()})==1, "unmatched warm "+key)
    check(trained["m512"]["checkpoint"]==vs.rs.INIT and trained["m512"]["weights"]==vs.rs.WEIGHTS,
          "m512 baseline drift")


def expected(networks=NETWORKS):
    return {f"{'VS1' if a in ('none','m512') else 'VS3'}-{k}-{a}":(k,a)
            for a in networks for k in ROUTES}


def jobs(root,exp,dirs,warm,networks=NETWORKS):
    """The CLI requires all ten jobs. The smaller subset is for VS1 unit replay."""
    pending = expected(networks)
    check(len(dirs)==len(pending), "job count")
    head,gate,gate_data = vs.release(exp)
    configs, snapshots, trained, todo = {}, {}, {}, []
    deployment = {}
    for d in dirs:
        c,res,proof = vs.registered(d,root,exp)
        label = c["label"]
        check(label in pending,"unexpected or duplicate evaluation "+label)
        k,a = pending.pop(label)
        phase = label[:3].lower()
        stable(configs,phase,planned(exp,phase,c),"plan")
        stable(snapshots,phase,c["source_hash"],"within-phase snapshot")
        stable(deployment,"definitions",definitions(c,True),"VS1/VS3 call paths")
        rec = read(exp/"results/runs"/(d.name+".json"))
        check(c["adapter"]==a and c["k"]==k and c["routes"]==list(ROUTES[k]) and c["fields"]==list(FIELDS)
              and c["selector"]==head and not c.get("selector_check") and c["taps"]==[8,16,24]
              and c["gate"]==gate and c["gate_sha256"]==vs.GATE and c["panels"]==list(PANELS)
              and c["micro_eval"]==4 and (c["start"],c["stop"],c["stride"])==(0,None,1)
              and res["cache_hits"]==768 and res["cache_writes"]==0 and res["processed"]==384
              and rec["acceptance"]["weights"]==res["weights"] and rec["parent_run_ids"]==c["parents"]
              and not any(c.get(key) for key in ("key_access","key_share","key_depth","resolution",
                    "spatial","tile_views","reference_factor","coordinate_edit","prefix_distance",
                    "vision_position","bridge","binding_signal","context_transfer","coordinate_cue")),
              "deployment drift "+label)
        if a=="none":
            check(not c.get("arch") and not c.get("init") and res["weights"]=="none","native weights")
        else:
            path = Path(c["init"])
            if a not in trained:
                trained[a] = training(root,exp,a,path,warm)
            t = trained[a]
            check(all(deployment["definitions"][k]==h for k,h in t["definitions"].items()),
                  "changed network definition "+label)
            check(c["arch"]==a and t["weights"]==res["weights"] and t["environment"]==c["env_hash"]
                  and t["run_id"]==path.parent.name and t["checkpoint"]==c["init_sha256"]
                  and path.name=="step-00096.pt", "loaded network "+label)
        todo.append((d,c,proof,a,list(ROUTES[k])))
    check(not pending,"incomplete grid")
    if networks==NETWORKS:
        check_training(trained)
    return sorted(todo,key=lambda j:j[1]["label"]),trained,configs,head,gate_data


def observation(row,predictions):
    """Use actual first symbols, including invalid answers, for every primary hit."""
    correct, unique, invalid = {}, {}, 0
    for field in FIELDS:
        q = row["questions"][field]
        p = predictions[q["question_id"]]
        meaning = q["option_ids"].get(p["pred"])
        invalid += int(meaning is None)
        correct[field] = p["pred"]==q["answer"]
        scores = dict(zip(p["option_order"],p["logits"],strict=True))
        if field=="vis":
            alarm = int(meaning=="Yes")
            margin = scores["Yes"]-scores["No"]
        elif field in ("loc","type") and row["visibility"]=="visible":
            scores.pop(NONE)
            target = scores.pop(q["option_ids"][q["answer"]])
            unique[field] = int(target>max(scores.values()))
    return dict(singles=int(all(correct[f] for f in FIELDS[:3])),
                loc_hit=int(correct["loc"]),type_hit=int(correct["type"]),vis_alarm=alarm,
                vis_score=margin,invalid=invalid,**(dict(type_strict=unique["type"],loc_strict=unique["loc"],
                joint_strict=unique["loc"]*unique["type"]) if unique else {}))


def trace_hash(entries):
    h = sha256()
    for key in sorted(entries):
        h.update(json.dumps([key,entries[key]],sort_keys=True,separators=(",",":")).encode()+b"\n")
    return h.hexdigest()


def collect(root,exp,dirs,networks=NETWORKS):
    old,cache = history(root)
    files,records,observed = [],[],{}
    trace = defaultdict(dict)
    panels = load_panels(root/"manifests",PANELS,1,files)
    rows = panels["dev1"]+panels["dev2"]
    warm = warm_manifest(root)
    check(len(rows)==384 and len({r["group_id"] for r in rows+warm})==1152 and
          all(r["role"]=="design" for r in rows) and
          all(Counter(r["visibility"] for r in part)==dict(visible=96,normal=48,invisible=48)
              for part in panels.values()), "query coverage")
    for part,other in ((rows,warm),(warm,rows)):
        check({r["group_id"] for r in part}.isdisjoint({r["support_group_ids"][0] for r in other}),
              "query/reference exposure")
    check({r["support_group_ids"][0] for r in warm}.isdisjoint(
          {r["support_group_ids"][0] for r in rows}),"cross-role support")
    todo,trained,configs,head,gate = jobs(root,exp,dirs,warm,networks)
    check(digest(vs.fo.TOKENIZER)==vs.rs.TOKENIZER,"tokenizer")
    tok = Tokenizer.from_file(str(vs.fo.TOKENIZER))
    for job in todo:
        raw,run = vs.ingest(job,root,panels,files,tok,trace,gate)
        label,k,a = run["label"],run["k"],run["match_adapter"]
        if label.startswith("VS1-"):
            check(run==old.pop(label), "VS1 registered control drift "+label)
        stable(trace["host"],"env_hash",run["protocol"]["env_hash"],"environment")
        for route,arm in raw.items():
            observed[k,a,route] = [observation(row,arm) for row in rows]
        records.append(run)
    check(not old and len(observed)==len(networks)*11 and len(trace["query"])==4224
          and len(trace["position"])==16896 and len(trace["support"])==118
          and len(trace["scores"])==len(trace["gate"])==384,"layout or baseline coverage")
    for r in rows:
        for name in ("wide","div"):
            small,large = [trace["query"][k,name,r["view_id"]]["idx"] for k in ROUTES]
            check(set(small)<set(large), "non-nested budget "+name)
    meta = dict(files=files,runs=records,configuration=configs,training=trained,selector=head,gate=vs.GATE,
                definitions=definitions(todo[0][1],True),
                tokenizer=vs.rs.TOKENIZER,history=HISTORY,history_sha256=RECEIPT,cache_receipt=cache,
                trace={key:dict(n=len(trace[key]),sha256=trace_hash(trace[key]))
                       for key in ("support","query","position","scores","gate","cutoff")})
    check({k:v["sha256"] for k,v in meta["trace"].items()}==TRACE, "VS1 source identity")
    return panels, observed, meta


def contrasts(x, networks=NETWORKS):
    """Operate on aligned scalars or arrays indexed by (K, network, route)."""
    for a in networks:
        for route in ROUTES[16]:
            yield ("budget",a,"","16-64",route,""),(x[64,a,route],x[16,a,route])
    for base in ("div","selector","r69-1s","pool","full"):
        budgets = (64,) if base=="full" else (16,64)
        gap = {}
        for a in networks:
            for k in budgets:
                left,right = x[k,a,base],x[k,a,"wide"]
                yield ("route",a,"",str(k),"wide",base),(left,right)
                gap[a,str(k)] = right-left
            if base!="full":
                yield ("route_budget",a,"","16-64","wide",base),(gap[a,"64"],gap[a,"16"])
                gap[a,"16-64"] = gap[a,"16"]-gap[a,"64"]
        for a,ref in [(m,"m512") for m in networks if m not in ("none","m512")] + [
                      (m,"none") for m in networks if m!="none"]:
            for k in (("64",) if base=="full" else ("16","64","16-64")):
                kind = "architecture" if ref=="m512" else "adaptation"
                if k=="16-64":
                    kind += "_budget"
                yield (kind,a,ref,k,"wide",base),(gap[ref,k],gap[a,k])


def summaries(panel,rows,data,draws,seed,networks=NETWORKS):
    """Pair all cells by physical object. Resample whole products within each panel."""
    keys = [(k,a,r) for k in ROUTES for a in networks for r in ROUTES[k]]
    check(set(keys)==data.keys() and all(len(data[k])==len(rows) for k in keys), "incomplete response matrix")
    products = [r["category"] for r in rows]
    states = np.array([r["visibility"] for r in rows])
    n = Counter(states.tolist())
    counts = {key:dict(panel=panel,k=key[0],adapter=key[1],route=key[2],
                 kq=256 if key[2]=="full" else key[0],kr=16,n_visible=n["visible"],n_normal=n["normal"],
                 n_invisible=n["invisible"],invalid=sum(x["invalid"] for x in data[key])) for key in keys}
    effects = []

    def add(metric,subset,ii,point,reps,item=None):
        check(reps is not None and reps.shape==(draws,len(keys)), "empty or missing product draws")
        groups = len({products[i] for i in ii})
        samples = dict(contrasts(dict(zip(keys,reps.T,strict=True)),networks))
        changes = dict(contrasts(dict(zip(keys,item.T,strict=True)),networks)) if item is not None else {}
        for key,(before,after) in contrasts(dict(zip(keys,point,strict=True)),networks):
            kind,a,ref,k,target,base = key
            lo,hi = np.percentile(samples[key][1]-samples[key][0],[2.5,97.5])
            delta = changes[key][1]-changes[key][0] if changes else None
            effects.append(dict(panel=panel,k=k,effect=kind,adapter=a,reference=ref,route=target,base=base,
                metric=metric,subset=subset,n=len(ii),products=groups,before=before,after=after,
                delta=after-before,lo=lo,hi=hi,up=None if delta is None else int((delta>0).sum()),
                down=None if delta is None else int((delta<0).sum()),draws=draws))

    for state,metrics in OUTCOMES.items():
        idx = np.flatnonzero(states==state)
        labels = [products[i] for i in idx]
        for field in metrics:
            x = np.array([[data[key][i][field] for key in keys] for i in idx],dtype=float)
            column = state+"_alarm" if field=="vis_alarm" else field
            for key,val in zip(keys,x.sum(axis=0),strict=True):
                counts[key][column] = int(val)
            add(field,state,idx,x.mean(axis=0),bootstrap(x,labels,draws,seed),x)
    for neg in ("both","normal","invisible"):
        ii = np.flatnonzero(np.isin(states,["visible",neg])) if neg!="both" else np.arange(len(states))
        scores = np.array([[data[key][i]["vis_score"] for key in keys] for i in ii],float)
        point,reps = auc_replicates(scores,states[ii]=="visible",[products[i] for i in ii],draws,seed)
        for key,val in zip(keys,point,strict=True):
            counts[key]["auc_"+neg] = val
        add("auc","visible_vs_"+neg,ii,point,reps)
    return list(counts.values()),effects


def summarize(panels,data,draws,seed,networks=NETWORKS):
    counts,effects = [],[]
    a,b = len(panels["dev1"]),len(panels["dev2"])
    for panel,s in [("dev1",slice(0,a)),("dev2",slice(a,a+b)),("pooled",slice(0,a+b))]:
        rows = (panels["dev1"]+panels["dev2"])[s]
        table,contr = summaries(panel,rows,{k:v[s] for k,v in data.items()},draws,seed,networks)
        counts.extend(table)
        effects.extend(contr)
    primary = [r for r in effects if r["reference"]=="m512" and r["adapter"]=="t320" and r["base"]=="div"]
    return dict(counts=counts,primary=primary,effects=effects)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs=10,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    args = cli.parse_args()
    root,exp = Path(os.environ["LT_ROOT"]),Path(os.environ["LT_EXP"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and args.out.parent.resolve()==(root/"scores").resolve()
          and not args.out.exists() and not args.out.is_symlink() and args.bootstrap>0 and args.seed>=0,
          "CPU or output scope")
    panels,data,meta = collect(root,exp,args.runs)
    tables = summarize(panels,data,args.bootstrap,args.seed)
    sources = {m:digest(Path(__file__).with_name(m+".py")) for m in (
        "network_rank","selector_audit","field_order","control_score","reference_score","score_io",
        "score","score_compare","vision_selector","resolution")}
    summary = dict(**meta,source=sources,bootstrap=args.bootstrap,seed=args.seed,
                   command=[sys.executable,"-B","-m","lt.network_rank",*sys.argv[1:]],
                   panel=dict(groups=384),groups=384,
                   arms=[dict(adapter=a,k=k,kq=k if r!="full" else 256,kr=[16],route=r,
                              greedy_conflicts=0) for k,a,r in data])
    vs.save(args.out,tables,summary)


if __name__=="__main__":
    main()
