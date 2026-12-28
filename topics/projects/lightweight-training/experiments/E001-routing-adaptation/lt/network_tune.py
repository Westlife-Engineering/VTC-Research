"""VS4. Paired wide and DIV response before and after same-budget specialization."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from . import network_rank as nr
from .control_score import digest, read, stable
from .score_io import check,FIELDS,NONE

vs = nr.vs
ARCH = tuple(nr.PARAMS)
ROUTES = ("wide","div")
KS = (16,64)
TABLE = "1fe4c7da217a69d023d092ef7029ef4912e841d6dd7ea994135ae9b79a4ecb1e"
BASE = {
 "VS1-16-m512":"20261228T023019Z-gpu41-0380c57247ab415790d5b59fac189794",
 "VS1-64-m512":"20261228T023019Z-gpu41-2a2a55e97ea242d7a9089adc0ea7a713",
 "VS3-16-m128":"20261228T042331Z-gpu41-fd2b640de9804287b0f410f61cf13954",
 "VS3-16-t320":"20261228T042331Z-gpu41-fac43d9f8cac4232973e94025e653f8b",
 "VS3-16-m1536":"20261228T042331Z-gpu41-78802f73a2574a73a929f32d75a1b997",
 "VS3-64-m128":"20261228T042332Z-gpu41-a7f633d77c9e4f09963f2f57ad3b772b",
 "VS3-64-t320":"20261228T042332Z-gpu41-4ab312b7488341cea82ade99498796e0",
 "VS3-64-m1536":"20261228T042332Z-gpu41-07aa4ca926cd4c4da6e585d3171d72d3",
}
REUSED = {
 "VS2-dev-16-wide":"20261228T025730Z-gpu41-fa57e094913b4b3b8e3805af8ca7ab16",
 "VS2-dev-16-div":"20261228T025730Z-gpu41-e6395f5a28584038ae37e079fe69982a",
 "VS2-dev-64-wide":"20261228T025731Z-gpu41-1cf0e5a42953408b855ed1e15de08b97",
 "VS2-dev-64-div":"20261228T025731Z-gpu41-f9c87d5c9c0b4aebb73a9ac8c53b8605",
}
PLANS = {16:"33d1dfe09b0fb3399d09c7f79f6190f4ffa0ee6eda63a5b8cb0c0f49f137afdd",
         64:"7513a8fb5afbcb951bc954e9821e89173972415bd06a34bb69fb2cc41174b80b"}



TRACE = {"tune":"0bfe7e0f6a4a97806ed899725348f56e8e9f3ea0bcfabead3e41e8b1eb0448a9",
         "ref":"c3014026f0030dd94e0693c6069e6ba480e0d36e5ec74238ebe0a5b67bee8fad",
         "query":"802d740cf91b519bfe88d42e12727469ffba1f4e134d6f6d6f622477071f2f0f",
         "support":nr.TRACE["support"],
         "position":"dd18a1af13dd7a6717300b5b42fbc1d8fd78e301dec369a5f13cbbcd5f888063"}

def expected():
    return {(f"VS2-dev-{k}-{t}" if a=="m512" else f"VS4-dev-{k}-{a}-{t}"):(k,a,t)
            for k in KS for a in ARCH for t in ROUTES}


def planned(exp,c,file):
    # VS4 plans can omit explicit parents; the dispatcher appends the checkpoint run.
    path = "configs/"+file+".json"
    src = Path(c["source_dir"])
    h = digest(exp/path)
    check(h==digest(src/path)==read(src/"sha256.json")[path],"snapshot "+file)
    spec = read(src/path)
    j, = [x for x in spec["jobs"] if x["label"]==c["label"]]
    settings = dict(spec["common"],**j)
    parents = list(settings.pop("parents",[]))
    for key in ("init","gate"):
        if settings.get(key) and Path(settings[key]).parent.name not in parents:
            parents.append(Path(settings[key]).parent.name)
    check(c["parents"]==parents and all(c[k]==v for k,v in settings.items()),"resolved "+file)
    return h


def audit_inputs(d,rows,k,route,locks):
    order = read(d/"stream.json")
    normalized = [{k:v for k,v in r.items() if k not in ("k","route")} for r in order]
    check(sha256(json.dumps(normalized,sort_keys=True).encode()).hexdigest()==vs.STREAM,"tune order")
    ce,matched = [],sha256()
    with gzip.open(d/"inputs.jsonl.gz") as f:
        for i,(row,entry,line) in enumerate(zip(rows,order,f,strict=True)):
            item = vs.rs.parse(line)
            ref,q = item["slots"]
            vid = row["view_id"]
            req = dict(i=i,epoch=0,view_id=vid,k=k,route=route,supports=row["support_view_ids"][:1],
                       qids=[row["questions"][f]["question_id"] for f in FIELDS[:3]])
            check(req==entry and all(item[j]==v for j,v in req.items()) and item["step"]==i//8
                  and item["lengths"]==[72+k,113+k,93+k] and len(item["ce"])==3
                  and all(math.isfinite(v) and v>=0 for v in item["ce"]),"training trace")
            vs.validate_slot(ref,"pool",16,vid,{},None)
            vs.validate_slot(q,route,k,vid,{},None)
            stable(locks["ref"],req["supports"][0],ref,"training support")
            ce.append(item.pop("ce"))
            matched.update(json.dumps(item,sort_keys=True,separators=(",",":")).encode()+b"\n")
    stable(locks["tune"],(k,route),matched.hexdigest(),"actual tune inputs")
    updates = [vs.rs.parse(x) for x in (d/"updates.jsonl").read_bytes().splitlines()]
    check(len(updates)==48 and all(u["step"]==i+1 and u["lr"]==.0001 and math.isfinite(u["grad"])
          and u["grad"]>0 and "objective" not in u for i,u in enumerate(updates)) and np.allclose(
          np.asarray(ce).reshape(48,8,3).mean((1,2)),[u["ce"] for u in updates],rtol=1e-5,atol=1e-6),
          "tune updates")
    return matched.hexdigest()


def tune_job(root,exp,c,res,k,a,t,parent,rows,locks):
    ckpt = Path(c["init"])
    d = ckpt.parent
    cfg,result,proof = vs.registered(d,root,exp,"train")
    if a=="m512":
        label,plan = ((f"VS2-{k}-div","vs2") if t=="div" else
                      ("M2-mlp-wide","m2") if k==16 else ("C1-wide","e1-c1"))
    else:
        label,plan = f"VS4-{k}-{a}-{t}",f"vs4-{k}"
    h = planned(exp,cfg,plan)
    defs = nr.definitions(cfg,True)
    check((a=="m512" or h==PLANS[k]) and cfg["label"]==label and cfg["arch"]==result["arch"]==a
          and cfg["k"]==k and cfg["routes"]==[t] and cfg["panels"]==["tune"] and cfg["taps"]==[16]
          and cfg["fields"]==list(FIELDS[:3]) and cfg["require_cache"] and cfg["lr"]==.0001
          and cfg["objects_per_step"]==8 and (cfg["start"],cfg["stop"],cfg["stride"])==(0,None,1)
          and cfg["manifests"]=={str(root/"manifests/tune.jsonl"):vs.TUNE}
          and not any(cfg.get(j) for j in ("selector","resume","menu","contrast","auxiliary","conditioning",
                         "binding_signal","split_signal","w2","key_share","key_depth","key_access","spatial"))
          and Path(cfg["init"])==root/"runs"/parent["run_id"]/"step-00096.pt"
          and parent["checkpoint"]==cfg["init_sha256"] and parent["environment"]==cfg["env_hash"]==c["env_hash"]
          and all(defs[n]==v for n,v in parent["definitions"].items()),"tune recipe or A1 "+label)
    card = read(exp/"results/runs"/(d.name+".json"))
    keys = ("stream.json","step-00000.pt","step-00048.pt","stdout.log","updates.jsonl","inputs.jsonl.gz")
    hashes = {key:digest(d/key) for key in keys}
    ledger = read(d/"evidence.json")
    check(all(ledger[key]["sha256"]==v for key,v in hashes.items()) and ckpt.name=="step-00048.pt"
          and hashes[ckpt.name]==c["init_sha256"] and card["parent_run_ids"]==cfg["parents"]
          and result["model_hash"]==res["weights"]==card["acceptance"]["model_hash"]
          and hashes["stream.json"]==result["stream"]==card["acceptance"]["stream"]
          and result["total_steps"]==result["step"]==48 and result["initial_step"]==0
          and result["items"]==384 and result["training_routes"]=={t:384}
          and result["teacher_calls"]==result["cache_writes"]==0 and result["cache_hits"]==768
          and result["trainable"]==nr.PARAMS[a],"short tune output "+label)
    log = (d/"stdout.log").read_text().splitlines()
    init, = [vs.rs.parse(x) for x in log if x.startswith('{"arch"')]
    check(init["initial"]==parent["weights"] and init["stream"]==result["stream"] and init["initial_step"]==0,
          "A1 initial hash")
    saved = [vs.rs.parse(x) for x in log if x.startswith('{"saved"')]
    for name,weights in (("step-00000.pt",parent["weights"]),("step-00048.pt",result["model_hash"])):
        items = [r for r in saved if r["saved"]==name]
        check(items and all(r["model"]==weights and r["sha256"]==hashes[name] for r in items),name)
    inputs = audit_inputs(d,rows,k,t,locks)
    return dict(label=label,run_id=d.name,inputs=inputs,stream=vs.STREAM,initial=parent["weights"],
                weights=res["weights"],definitions=defs,source=cfg["source_hash"],hashes=hashes,plan=h,**proof)


def observe(row,preds):
    v = nr.observation(row,preds)
    if row["visibility"]=="visible":
        q = row["questions"]["loc"]
        p = preds[q["question_id"]]
        choice = q["option_ids"].get(p["pred"])
        v.update(loc_blank=int(choice==NONE),unique_blank=int(v["loc_strict"] and choice==NONE),
                 unique_invalid=int(v["loc_strict"] and choice is None),
                 tied_hit=int(v["loc_hit"] and not v["loc_strict"]))
        check(v["loc_hit"]==v["loc_strict"]-v["unique_blank"]-v["unique_invalid"]+v["tied_hit"],
              "location accounting")
    return v

def collect(root,exp,dirs,*,history_only=False):
    check(len(dirs)==(0 if history_only else 12),"VS4 needs 12 new development registrations")
    trace,files = defaultdict(dict),[]
    panels = nr.load_panels(root/"manifests",nr.PANELS,1,files)
    rows = panels["dev1"]+panels["dev2"]
    warm = nr.warm_manifest(root)
    path = root/"manifests/tune.jsonl"
    check(digest(path)==vs.TUNE,"tune manifest")
    tune,questions,info = nr.load_manifest(path,FIELDS[:3],files,1)
    check(info["role"]=="train" and len(tune)==384 and len(questions)==1152 and
          all(Counter(r["visibility"] for r in part)==dict(visible=96,normal=48,invisible=48)
              for part in panels.values()),"panel size")
    merged = warm+tune+rows
    for name,support in (("group_id","support_group_ids"),("view_id","support_view_ids"),
                         ("image_sha256","support_sha256s")):
        ids = {r[name] for r in merged}
        check(len(ids)==len(merged) and ids.isdisjoint(r[support][0] for r in merged)
              and {r[support][0] for r in warm+tune}.isdisjoint(r[support][0] for r in rows),"overlap")
    ends = [root/"runs"/d for d in BASE.values()]
    todo,parents,configs,head,gate = nr.jobs(root,exp,ends,warm,ARCH)
    nr.check_training(parents)
    check(all(BASE[c["label"]]==d.name for d,c,*_ in todo),"baseline id")
    defs = nr.definitions(todo[0][1],True)
    check(digest(vs.fo.TOKENIZER)==vs.rs.TOKENIZER,"tokenizer")
    tok = nr.Tokenizer.from_file(str(vs.fo.TOKENIZER))
    obs,runs,train = {},[],[]
    def record(job,arch,t):
        d,c,proof,adapter,_ = job
        raw,run = vs.ingest((d,c,proof,adapter,list(ROUTES)),root,panels,files,tok,trace,gate)
        stable(trace["host"],"env_hash",run["protocol"]["env_hash"],"host")
        for route,pred in raw.items():
            cell = (c["k"],arch,t,route)
            check(cell not in obs,"duplicate cell")
            obs[cell] = [observe(row,pred) for row in rows]
        runs.append(run)
    for job in todo:
        record(job,job[3],"warm")
    pending = expected()
    if history_only:
        pending = {k:v for k,v in pending.items() if k in REUSED}
    for d in [root/"runs"/r for r in REUSED.values()]+list(dirs):
        c,res,proof = vs.registered(d,root,exp)
        label = c["label"]
        check(label in pending and REUSED.get(label,d.name)==d.name,"duplicate or unknown "+label)
        k,a,t = pending.pop(label)
        reused = a=="m512"
        adapter = f"vs2_{k}_{t}" if reused else f"vs4_{k}_{a}_{t}"
        file = ("vs2" if reused else "vs4")+f"-dev-{k}"
        stable(configs,file,planned(exp,c,file),"frozen deployment")
        card = read(exp/"results/runs"/(d.name+".json"))
        check(c["arch"]==a and c["adapter"]==adapter and c["k"]==k
              and c["routes"]==(list(nr.ROUTES[k]) if reused else list(ROUTES))
              and c["panels"]==list(nr.PANELS) and c["fields"]==list(FIELDS)
              and c["taps"]==(vs.TAPS if reused else [16]) and c["require_cache"]
              and (c["start"],c["stop"],c["stride"],c["micro_eval"])==(0,None,1,4)
              and (res["processed"],res["cache_hits"],res["cache_writes"])==(384,768,0)
              and nr.definitions(c,True)==defs and card["acceptance"]["weights"]==res["weights"]
              and card["parent_run_ids"]==c["parents"] and not any(c.get(key) for key in (
                    "key_access","key_share","key_depth","resolution","spatial","tile_views","reference_factor",
                    "coordinate_edit","prefix_distance","vision_position","bridge","binding_signal",
                    "context_transfer","coordinate_cue")),"deployment "+label)
        train.append(tune_job(root,exp,c,res,k,a,t,parents[a],tune,trace))
        record((d,c,proof,adapter,ROUTES),a,t)
    check(not pending and len(obs)==(24 if history_only else 48) and
          len({r["weights"] for r in train})==len(train),"grid or checkpoint reuse")
    check(len(trace["query"])==1536 and len(trace["position"])==6144 and len(trace["support"])==118,
          "common layouts")
    for r in rows:
        for route in ROUTES:
            small,large = [trace["query"][k,route,r["view_id"]]["idx"] for k in KS]
            check(set(small)<set(large),"nested budget")
    meta = dict(files=files,runs=runs,configuration=configs,warm=parents,training=train,
                definitions=defs,interaction_sha256=TABLE,tokenizer=vs.rs.TOKENIZER,
                trace={k:dict(n=len(trace[k]),sha256=nr.trace_hash(trace[k]))
                       for k in ("tune","ref","query","support","position")})
    check({k:v["sha256"] for k,v in meta["trace"].items()}==TRACE,"historical layout hashes")
    return panels,obs,meta

def contrasts(x,warm=False):
    """Each pair is (before,after). Subtract in that order for every bootstrap sample."""
    edges = {}
    for a in ARCH:
        for k in KS:
            def cell(t,r):
                return x[k,a,t,r]
            old = cell("warm","div"),cell("warm","wide")
            pairs = dict(warm=old)
            if not warm:
                dd,dw = cell("div","div"),cell("div","wide")
                wd,ww = cell("wide","div"),cell("wide","wide")
                pairs.update(fixed_wide=(wd,ww),fixed_div=(dd,dw),diagonal=(dd,ww),
                             train_at_wide=(dw,ww),train_at_div=(dd,wd),
                             interaction=(dw-dd,ww-wd),diagonal_change=(old[1]-old[0],ww-dd))
            for name,(left,right) in pairs.items():
                edges[a,k,name] = right-left
                yield (a,"",str(k),name),(left,right)
        for name in pairs:
            small,large = [edges[a,k,name] for k in KS]
            yield (a,"","16-64",name),(large,small)
            if a!="m512":
                base16,base64 = [edges["m512",k,name] for k in KS]
                yield (a,"m512","16",name),(base16,small)
                yield (a,"m512","64",name),(base64,large)
                yield (a,"m512","16-64",name),(base16-base64,small-large)


def analyze(panels,obs,draws,seed,*,warm=False):
    cells = [(k,a,t,r) for k in KS for a in ARCH for t in (("warm",) if warm else ("warm",*ROUTES))
             for r in ROUTES]
    check(all(key in obs and len(obs[key])==384 for key in cells),"incomplete observation array")
    counts,effects = [],[]
    outcomes = dict(nr.OUTCOMES,visible=(*nr.OUTCOMES["visible"],"loc_blank","unique_blank",
                                         "unique_invalid","tied_hit"))
    rows = panels["dev1"]+panels["dev2"]
    states = np.array([r["visibility"] for r in rows])
    products = np.array([r["category"] for r in rows])
    for panel,idx in (("pooled",np.arange(384)),("dev1",np.arange(192)),("dev2",np.arange(192,384))):
        def add(subset,metric,ix):
            is_auc = metric=="auc"
            key = "vis_score" if is_auc else metric
            x = np.array([[obs[cell][i][key] for cell in cells] for i in ix],float)
            if is_auc:
                point,reps = nr.auc_replicates(x,states[ix]=="visible",products[ix],draws,seed)
            else:
                point,reps = x.mean(0),nr.bootstrap(x,products[ix],draws,seed)
            check(reps.shape==(draws,len(cells)),"resampled product coverage")
            for j,(k,a,t,r) in enumerate(cells):
                counts.append(dict(panel=panel,k=k,adapter=a,train=t,deploy=r,subset=subset,metric=metric,
                    n=len(ix),value=point[j],count=None if is_auc else int(x[:,j].sum())))
            matrix = np.vstack((point,reps)) if is_auc else np.vstack((point,reps,x))
            for (a,ref,k,name),(before,after) in contrasts(dict(zip(cells,matrix.T,strict=True)),warm):
                delta = after-before
                lo,hi = np.percentile(delta[1:draws+1],[2.5,97.5])
                effects.append(dict(panel=panel,k=k,adapter=a,reference=ref,effect=name,metric=metric,
                    subset=subset,n=len(ix),products=len(set(products[ix])),draws=draws,
                    before=before[0],after=after[0],delta=delta[0],lo=lo,hi=hi,
                    up=None if is_auc else int((delta[1+draws:]>0).sum()),
                    down=None if is_auc else int((delta[1+draws:]<0).sum())))
        for state,names in outcomes.items():
            ii = idx[states[idx]==state]
            for m in names:
                add(state,m,ii)
        for neg in ("both","normal","invisible"):
            ii = idx if neg=="both" else idx[np.isin(states[idx],["visible",neg])]
            add("visible_vs_"+neg,"auc",ii)
    primary = [r for r in effects if r["adapter"]=="t320" and r["reference"]=="m512"
               and r["k"]=="16" and r["metric"] in ("loc_hit","loc_strict")]
    return dict(primary=primary,counts=counts,effects=effects)


def historical(exp,effects,draws,seed):
    path = exp/"results/network_interaction.csv"
    check(digest(path)==TABLE,"VS3 table drift")
    def key(r):
        return tuple(r[k] for k in ("panel","metric","subset","k"))
    lookup = {key(r):r for r in effects if r["effect"]=="warm" and r["adapter"]=="t320"
              and r["reference"]=="m512"}
    columns = ["delta","before","after","n","up","down","products"]
    if (draws,seed)==(2000,20261228):
        columns.extend(("lo","hi"))
    with path.open() as f:
        prior = list(csv.DictReader(f))
    check(len(prior)==len({key(r) for r in prior})==108,"history cardinality")
    for r in prior:
        found = lookup[key(r)]
        check(all((r[n]=="" and found[n] is None) or
                  math.isclose(float(r[n]),found[n],rel_tol=0,abs_tol=1e-12) for n in columns),
              "warm interaction replay "+str(key(r)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,nargs=12,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    args = p.parse_args()
    root,exp = (Path(os.environ[k]) for k in ("LT_ROOT","LT_EXP"))
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(24,28))
          and args.out.parent.resolve()==root/"scores" and not args.out.exists() and not args.out.is_symlink()
          and args.bootstrap>0 and args.seed>=0,"CPU, output directory or draws")
    panels,observed,meta = collect(root,exp,args.runs)
    tables = analyze(panels,observed,args.bootstrap,args.seed)
    historical(exp,tables["effects"],args.bootstrap,args.seed)
    arms = [dict(arch=a,train=t,k=k,kq=k,kr=[16],route=r,greedy_conflicts=0,
                 adapter=a if t=="warm" else f"vs2_{k}_{t}" if a=="m512" else f"vs4_{k}_{a}_{t}",
                 invalid=sum(row["invalid"] for row in obs)) for (k,a,t,r),obs in observed.items()]
    source = {n:digest(Path(__file__).with_name(n+".py")) for n in ("network_tune","network_rank",
              "selector_audit","reference_score","field_order","control_score","score_io","score","score_compare")}
    vs.save(args.out,tables,dict(**meta,source=source,groups=384,panel=dict(groups=384),arms=arms,
             command=[sys.executable,"-B","-m","lt.network_tune",*sys.argv[1:]],
             seed=args.seed,bootstrap=args.bootstrap))
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
