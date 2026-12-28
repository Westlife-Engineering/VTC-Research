"""W2. Inspect frozen evidence and gate assignments, then pair responses at a fixed budget."""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import field_order as fo, quadrant_follow as follow
from .control_score import digest, load_panels, read, stable
from .score_compare import auc_replicates
from .score_io import check, load_manifest, unique_keys, NONE
from .swap_brief import EXP, receipt

PLAN = EXP/"configs/w2.json"
TUNE = "05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"
A2 = "d53e7877a51ce3116d6dcaab6c411813f9c10b0649734aa8e9e85f9f8c200ab3"
BUDGETS = (16,64)
MODES = ("unit","gap","angle","permuted_gap")
FIELDS = ("vis","type","loc")


def rule(scores):
    x = np.asarray(scores,dtype=float)
    check(x.shape==(4,) and np.isfinite(x).all(), "four finite scores")
    a,b = sorted(x,reverse=True)[:2]
    v = x-x.mean()
    r = np.linalg.norm(v)
    direction = np.zeros(4,np.float32) if r<1e-9 else (2*v/r).astype(np.float32)
    return dict(gap=float((a-b)/(a-b+.25)),angle=float(min(1,np.sqrt(.75)*(a-b)/max(1e-9,r))),
                cue=int(x.argmax()),preference=direction.tolist())


def donor(i,mode):
    if mode!="permuted_gap":
        return i
    start = i-i%8
    word = sha256(f"w2/20261228/{start//8}".encode()).hexdigest()[:16]
    return start+(i+1+int(word,16)%7)%8


def verify_signals(slots,mode,k,train):
    """Use the coefficient of the actual donor, but the recipient's unpermuted direction."""
    check(mode in MODES and (not train or len(slots)%8==0),"batch size")
    result = []
    for i,q in enumerate(slots):
        m = q["meta"]
        raw = m["w2"]
        spec = m["quadrant_signal"]
        check(m["evidence"]=="w1_shape_q_local" and spec["rule"]=="shape_q" and spec["layout"]=="local"
              and tuple(spec["quad_ids"])==follow.Q and spec["labels"]=="route"
              and spec["head_sha256"]=="7d48de5e037b5c58461236d22ff1edb00e92bde9eb0172afbfd8abd35c233c0a",
              "direction readout")
        check(len(q["idx"])==k and q["idx"]==sorted(set(q["idx"])) and q["sources"]==[[j] for j in q["idx"]] and m["name"]=="wide"
              and m["hw"]==[16,16] and m["k"]==k and m["control"]=="aligned" and m["flip"] is None,
              "query layout")
        own = rule(raw["scores"])
        check(m["preference"]==own["preference"]
              and m["preference"][raw["cue"]]==max(m["preference"]) and raw["cue"]==own["cue"]
              and all(abs(raw[n]-own[n])<1e-12 for n in ("gap","angle")), "direction or coefficient")
        field = "angle" if mode=="angle" else "gap"
        gain = 1. if mode=="unit" else own[field]
        j = donor(i,mode) if train else i
        applied = slots[j]["meta"]["w2"]["own"]
        check(0<=raw["own"]<=1 and abs(raw["own"]-gain)<1e-12 and raw["applied"]==applied
              and raw["donor"]==(j if train else None), "coefficient donor")
        check(q["signal_sha256"]==follow.signal_hash(q["idx"],m["preference"],applied), "gate payload")
        result.append(dict(i=i,donor=raw["donor"],own=raw["own"],applied=applied))
    return result


def weights(state,base):
    from .host import tensor_hash
    w = state["weights"]
    frozen = {key[5:]:v for key,v in w.items() if key.startswith("base.")}
    check(frozen.keys()==base.keys() and all(tensor_hash(v)==tensor_hash(base[key])
          and v.shape==base[key].shape and v.dtype==base[key].dtype for key,v in frozen.items()),"A2 drift")
    active = {key:v for key,v in w.items() if not key.startswith("base.")}
    check(sum(v.numel() for v in active.values())==693120 and
          sum(len(g["params"]) for g in state["opt"]["param_groups"])==len(active), "trainable scope")
    if not state["step"]:
        check(not any(active[k].count_nonzero() for k in ("up.weight","up.bias","content_up.weight")),
              "nonzero residual at initialization")
    h = sha256()
    for key,v in w.items():
        h.update(key.encode())
        h.update(bytes.fromhex(tensor_hash(v)))
    return h.hexdigest()


def training(root,d,job,rows,tok,base,locks):
    import torch
    c,ledger,info = receipt(d,"train")
    check(all(c[n]==value for n,value in job.items()) and c["init_sha256"]==A2
          and c["manifests"]=={str(root/"manifests/tune.jsonl"):TUNE}
          and not c.get("resume") and c.get("epochs",1)==1,"training recipe")
    names = ["result.json","updates.jsonl","stream.json","inputs.jsonl.gz"]
    names += [f"step-{t:05d}.pt" for t in (0,24,48)]
    hashes = {n:digest(d/n) for n in names}
    check(all(ledger[n]["sha256"]==v for n,v in hashes.items()),"training evidence")
    r = read(d/"result.json")
    updates = [json.loads(s) for s in (d/"updates.jsonl").read_text().splitlines()]
    check(r["complete"] and r["initial_step"]==0 and r["step"]==r["total_steps"]==48
          and r["training_routes"]=={"wide":384} and r["teacher_calls"]==0 and r["trainable"]==693120
          and r["stream"]==hashes["stream.json"] and [u["step"] for u in updates]==list(range(1,49))
          and all(u["lr"]==c["lr"] for u in updates),"training steps")
    models = {}
    for t in (0,24,48):
        state = torch.load(d/f"step-{t:05d}.pt",map_location="cpu",weights_only=False)
        check(state["step"]==t and state["stream"]==r["stream"] and state["arch"]==r["arch"],"snapshot")
        models[t] = weights(state,base)
        del state
    stable(locks,"init",models[0],"initial model")
    check(models[48]==r["model_hash"],"final model")
    stream = read(d/"stream.json")
    queries = []
    with gzip.open(d/"inputs.jsonl.gz") as src:
        for i,(row,request,line) in enumerate(zip(rows,stream,src,strict=True)):
            item = json.loads(line,object_pairs_hook=unique_keys)
            qs = [row["questions"][f] for f in FIELDS]
            expected = dict(i=i,epoch=0,view_id=row["view_id"],route="wide",k=c["k"],
                            supports=row["support_view_ids"][:1],qids=[q["question_id"] for q in qs],
                            readout=c["readout"],feature=c["feature"],w2=c["w2"])
            check(expected==request and item["step"]==i//8 and all(item[n]==v for n,v in expected.items())
                  and len(item["ce"])==3 and np.isfinite(item["ce"]).all(),"training identity")
            ref,query = item["slots"]
            stable(locks,("ref",expected["supports"][0]),ref,"normal reference")
            check(len(ref["idx"])==16 and [fo.positions(fo.tokens(tok,q["prompt"],1),item["slots"],16)
                  for q in qs]==list(zip(item["positions"],item["lengths"],strict=True)),"train positions")
            if i<8:
                stable(locks,(c["k"],i),query["adapted_sha256"],"first batch")
            queries.append(query)
    return queries,dict(**info,models=models,hashes=hashes,source=c["source_hash"])


def load(root,dirs):
    import torch
    from tokenizers import Tokenizer
    from .reliability_gate import validate
    plan = read(PLAN)
    jobs = {(j["k"],j["w2"]["mode"]):dict(plan["common"],**j) for j in plan["jobs"]}
    origin = Path(plan["jobs"][0]["init"])
    _,ledger,info = receipt(origin.parent,"train")
    check(origin.parent.parent==root/"runs" and origin.name=="step-00192.pt" and
          info["label"]=="A2-original" and digest(origin)==ledger[origin.name]["sha256"]==A2,"origin")
    a2 = torch.load(origin,map_location="cpu",weights_only=False)
    check(a2["arch"]=="m512" and a2["step"]==192,"A2 checkpoint")
    files = []
    tune,_,_ = load_manifest(root/"manifests/tune.jsonl",FIELDS,files)
    check(files[-1]["sha256"]==TUNE and len(tune)==384,"tune")
    panels = load_panels(root/"manifests",("dev1","dev2"),1,files)
    rows = {"tune":tune,"dev":[dict(row,panel=n) for n in panels for row in panels[n]]}
    check(len(rows["dev"])==384 and len({r["group_id"] for part in rows.values() for r in part})==768,
          "panel separation")
    check(digest(fo.TOKENIZER)==read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    locks,es,items = {},{k:defaultdict(dict) for k in BUDGETS},defaultdict(dict)
    es[16]["reference"] = es[64]["reference"] = {}
    preds,audits,aliases = defaultdict(dict),[],{}
    for d in dirs:
        check(d.resolve()==root/"runs"/d.name,"eval path")
        c,ledger,ev = receipt(d,"eval")
        k = c["k"]
        mode = c["adapter"].removeprefix(f"w2_{k}_")
        validate(c,"wide",k)
        job = jobs[k,mode]
        train = Path(c["init"]).parent
        check((k,mode) not in aliases and c["adapter"]==f"w2_{k}_{mode}"
              and c["label"]==ev["label"]==f"W2-dev-{k}-{mode}" and c["arch"]=="m512"
              and c["w2"]["mode"] in ((mode,"gap") if mode=="permuted_gap" else (mode,))
              and c["panels"]==list(panels) and c.get("micro_eval",4)==4 and c["taps"]==[16]
              and (c["start"],c["stop"],c["stride"])==(0,None,1)
              and train.parent==root/"runs" and train.name in c["parents"]
              and Path(c["init"])==train/"step-00048.pt" and c["deterministic"],"W2 deployment")
        arm = aliases[k,mode] = c["adapter"]+"/wide"
        check(list(c["manifests"])==[str(root/"manifests"/(name+".jsonl")) for name in panels],
              "dev manifests")
        for path in (train,d):
            config = read(path/"config.json")
            validate(config,"wide",k)
            check((config["start"],config["stop"],config["stride"])==(0,None,1)
                  and not any(config.get(n) for n in ("route_k","mass_base","budgets","spatial","pool",
                  "prefix_distance","pixel_mirror","exchange_labels","repeat4")), "unexpected controls")
            stable(locks,"protocol",[config[key] for key in ("seed","model_revision","dataset_revision",
                   "precision","attention","env_hash","taps")],"protocol")
            src = Path(config["source_dir"])
            check(digest(src/"sha256.json")==config["source_hash"],"source")
            for name in ("reliability_gate","spatial_readout","quadrant_signal","spatial_reliability"):
                file = "lt/"+name+".py"
                check(read(src/"sha256.json")[file]==digest(src/file)==digest(EXP/file),"gate code")
        items["tune",k][mode],tr = training(root,train,job,tune,tok,a2["weights"],locks)
        run = fo.collect(d,panels,1,tok,es[k],preds,files)
        check(all(ledger[n]["sha256"]==v for n,v in run["hashes"].items())
              and tr["models"][48]==run["protocol"]["weights"]
              and tr["hashes"]["step-00048.pt"]==c["init_sha256"],"train to eval")
        items["dev",k][mode] = [es[k]["image"][arm,r["view_id"]][0] for r in rows["dev"]]
        audits.append(dict(k=k,mode=mode,train=tr,eval=ev,record=run))
    return rows,items,{key:preds[a] for key,a in aliases.items()},dict(
        runs=audits,files=files,origin=info,checkpoint=A2,recipe=digest(PLAN))


def consistency(slots,k,train):
    records = {m:verify_signals(slots[m],m,k,train) for m in MODES}
    for i,group in enumerate(zip(*(slots[m] for m in MODES),strict=True)):
        common = {}
        for q in group:
            w = q["meta"]["w2"]
            check(len(bytes.fromhex(q["map_sha256"]))==32,"map hash")
            stable(common,"image",[q[n] for n in ("idx","sources","feature_sha256","map_sha256")],
                   "query, position or map")
            stable(common,"cue",[q["meta"][n] for n in ("preference","selected_wide","quadrant_signal")]
                   +[w[n] for n in ("scores","cue","angle","gap")],"frozen cue")
        if not train:
            check(group[1]["extra_sha256"]==group[3]["extra_sha256"],"gap deployment")
    return records


def replay(row,pair,slot,k):
    """Use the actual positions first, then reselect on CPU to separate numerical and routing changes."""
    import torch
    from .host import tensor_hash
    from . import quadrant_signal as qs, spatial_readout as w1
    gpu = slot["meta"]["w2"]
    head = w1.load_head(qs.PATH,qs.SHA,k,"shape_q")
    idx = torch.tensor(slot["idx"],dtype=torch.long)
    check(tensor_hash(pair.z[idx])==slot["feature_sha256"],"cache vs query")
    native = pair.route("wide",k)
    same = torch.equal(idx,native["idx"])
    vals,_ = w1.readout(pair,dict(native,idx=idx),"shape_q",head)
    rerouted = vals if same else w1.readout(pair,native,"shape_q",head)[0]
    cpu = rule(vals)
    def err(a,b):
        return float(np.abs(np.subtract(a,b)).max())
    return dict(k=k,view=row["view_id"],scores=gpu["scores"],cpu=vals.tolist(),cue=gpu["cue"],
                idx=slot["idx"],cpu_idx=native["idx"].tolist(),reselected=rerouted.tolist(),
                score_error=err(vals,gpu["scores"]),gap_error=err(cpu["gap"],gpu["gap"]),
                angle_error=err(cpu["angle"],gpu["angle"]),direction_error=err(cpu["preference"],
                slot["meta"]["preference"]),cue_changed=cpu["cue"]!=gpu["cue"],
                reselect_changed=int(rerouted.argmax())!=gpu["cue"],indices_changed=not same,
                wide_error=err(np.asarray(pair.wide)[slot["idx"]],slot["meta"]["selected_wide"]))


def replay_all(rows,items):
    from .routes import Routes
    from .routes_map_extract import load as cache
    support = lru_cache(maxsize=32)(cache)
    evidence = []
    for part,raw in rows.items():
        for i,row in enumerate(raw):
            q,qid,qsha = cache(row["view_id"],row["image_sha256"])
            r,rid,rsha = support(row["support_view_ids"][0],row["support_sha256s"][0])
            pair = Routes(q,[r])
            for k in BUDGETS:
                out = replay(row,pair,items[part,k]["unit"][i],k)
                evidence.append(dict(panel=part,query=qid,qsha=qsha,reference=rid,rsha=rsha,**out))
    return evidence


def slopes(data,products,draws,seed):
    """Change per +0.1 gate. Also partial out a linear association with the readout maximum."""
    x,z,y = np.asarray(data,dtype=float).T
    moments = np.column_stack([x,z,y,x*x,z*z,x*z,x*y,z*y])
    reps = fo.bootstrap(moments,products,draws,seed)
    m = moments.mean(0,keepdims=True)
    x,z,y,xx,zz,xz,xy,zy = (m if reps is None else np.vstack([m,reps])).T
    xx,zz,xz,xy,zy = xx-x*x,zz-z*z,xz-x*z,xy-x*y,zy-z*y
    def estimate(num,den):
        slope = np.divide(.1*num,den,out=np.full_like(num,np.nan),where=den>1e-12)
        valid = slope[1:][np.isfinite(slope[1:])]
        return dict(value=float(slope[0]) if np.isfinite(slope[0]) else None,
                    valid=len(valid),**fo.interval(valid if len(valid) else None))
    return dict(raw=estimate(xy,xx),adjusted=estimate(xy*zz-zy*xz,xx*zz-xz*xz))


def score(views,draws,seed):
    reliable = [v for v in views if v["truth"]>=0 and not v["tie"]]
    def rank(data,y):
        x = np.array([[r["gap"],r["angle"],r["maximum"]] for r in data])
        mean,bs = auc_replicates(x,np.asarray(y),[r["product"] for r in data],draws,seed)
        return {n:dict(mean=mean[j],**fo.interval(None if bs is None else bs[:,j]))
                for j,n in enumerate(("gap","angle","maximum"))}
    result = dict(ties=sum(v["tie"] for v in views),correct=sum(v["truth"]==v["cue"] for v in reliable),
                  visible=len(reliable),correct_auc=rank(reliable,[v["truth"]==v["cue"] for v in reliable]),
                  visible_auc=rank(views,[v["truth"]>=0 for v in views]))
    for right,left in (("gap","unit"),("gap","permuted_gap"),("angle","unit"),("gap","angle")):
        groups = defaultdict(list)
        for item in views:
            prev,post = (item["responses"][m] for m in (left,right))
            labels,r = follow.contrast(item,item["preference"],prev,post)
            labels = [n for n in labels if not n.startswith("wrong_")]
            labels += [item["panel"]+"_"+item["subset"],item["subset"]+"_yes_"+item["yes_letter"]]
            if item["truth"]>=0:
                labels.append("visible_empty_"+item["empty_letter"])
                labels.append("visible_cue_"+item["cue_letter"])
            for name in labels:
                groups[name].append((item,r))
        tables = {}
        for name,entries in groups.items():
            rows,records = zip(*entries)
            report = follow.summarize(records,draws,seed)
            if name in ("old_true","old_wrong","normal","invisible","visible"):
                report["slope"] = {}
                for metric in ("cue_margin","truth_margin","cue_vs_truth","vs_blank"):
                    if metric in report["rates"]:
                        obs = [(v[right],v["maximum"],rec[2][metric]) for v,rec in entries]
                        report["slope"][metric] = slopes(obs,[v["product"] for v in rows],draws,seed)
            tables[name] = report
        result[right+"_minus_"+left] = tables
    return result


def views(rows,items,pred,k):
    for row,slot in zip(rows,items["dev",k]["gap"],strict=True):
        qs = row["questions"]
        w = slot["meta"]["w2"]
        pref = slot["meta"]["preference"]
        def letter(f,target):
            return next(l for l,x in qs[f]["option_ids"].items() if x==target)
        yield dict(k=k,panel=row["panel"],group=row["group_id"],product=row["category"],
                   subset=row["visibility"],keys=np.bincount(follow.quadrant(slot["idx"]),minlength=4).tolist(),
                   truth=follow.Q.index(row["loc"]) if row["visibility"]=="visible" else -1,
                   cue=w["cue"],preference=pref,maximum=max(w["scores"]),
                   tie=pref.count(max(pref))>1,gap=w["gap"],angle=w["angle"],
                   yes_letter=letter("vis","Yes"),empty_letter=letter("loc",NONE),
                   cue_letter=letter("loc",follow.Q[w["cue"]]),
                   responses={m:follow.answer(row,pred[k,m]) for m in MODES})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs=8,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=3,"CPU audit")
    check(a.out.resolve().parent==root/"scores" and not a.out.exists() and a.bootstrap>0,"fresh output")
    rows,items,pred,meta = load(root,a.runs)
    assignments,obs,tables = [],[],{}
    for k in BUDGETS:
        for part,raw in rows.items():
            grants = consistency(items[part,k],k,part=="tune")
            for mode,entries in grants.items():
                for e in entries:
                    source = raw[e["donor"]]["view_id"] if part=="tune" else None
                    assignments.append(dict(k=k,panel=part,mode=mode,view=raw[e["i"]]["view_id"],
                                            donor_view=source,**e))
        data = list(views(rows["dev"],items,pred,k))
        tables[k] = score(data,a.bootstrap,a.seed)
        obs.extend(data)
    cpu = replay_all(rows,items)
    checks = {}
    for part in rows:
        for k in BUDGETS:
            vals = [v for v in cpu if v["panel"]==part and v["k"]==k]
            checks[f"{part}_{k}"] = dict(n=len(vals),**{n:max(v[n] for v in vals) for n in vals[0]
                                        if n.endswith("_error")},**{n:sum(v[n] for v in vals) for n in vals[0]
                                        if n.endswith("_changed")})
    a.out.mkdir()
    outputs = {}
    for name,values in (("views",obs),("replay",cpu),("assignments",assignments)):
        f = a.out/(name+".jsonl")
        with f.open("x") as stream:
            for row in values:
                print(json.dumps(row,allow_nan=False),file=stream)
        outputs[f.name] = digest(f)
    f = a.out/"summary.json"
    summary = dict(meta,stats=tables,cpu=checks,outputs=outputs,argv=sys.argv[1:],code=digest(Path(__file__)),
                   bootstrap=a.bootstrap,seed=a.seed,dependencies={n:digest(EXP/"lt"/(n+".py")) for n in
                   ("quadrant_follow","field_order","control_score","score_compare","score")})
    f.write_text(json.dumps(summary,allow_nan=False,indent=2)+"\n")
    print(f,digest(f),checks)


if __name__=="__main__":
    main()
