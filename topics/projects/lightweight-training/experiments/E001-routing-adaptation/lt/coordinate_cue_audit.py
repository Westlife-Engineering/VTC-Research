"""Z8. Reconstruct the frozen W1 cue and Z4 edits before any response comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from . import coordinate_cue as cue, coordinate_edit_audit as z4
from . import key_access_audit as k1, reliability_audit as w2
from .control_score import digest, load_panels, read, run_predictions, stable
from .locks import ROOT
from .score_io import FIELDS, NONE, check
from .swap_brief import EXP, receipt

A2 = {16:"20261228T010821Z-gpu41-cbb20eb2c6c24d9d8e1bfa13ddd4a365",
      64:"20261228T000842Z-gpu41-a826b1cefeda40678519f39c593335fe"}
W2 = {16:"20261228T025729Z-gpu41-526f004de9f147aca5e9c6915e3c78cd",
      64:"20261228T025729Z-gpu41-249c4c61266242fe9e5d74801664255c"}
MODES = ("identity","kernel","reverse","random","both","read","matched","grid")
Q = ("upper-left","upper-right","lower-left","lower-right")
SIGNS = np.array([[-1,-1],[1,-1],[-1,1],[1,1]],float)
PAIRS = [(m,"kernel") for m in ("random","reverse","grid")] + [
    ("matched","read"), ("kernel","both")] + [("identity",m) for m in MODES[1:]]


def direction(scores):
    p = w2.rule(scores)["preference"]
    offset = np.array(p) @ SIGNS / np.sqrt(32.)
    proj = SIGNS @ offset
    def best(x):
        return Q[int(np.argmax(x))] if list(x).count(max(x))==1 else None
    return dict(scores=scores, preference=p, offset=offset.tolist(),
                direct=best(scores), axis=best(proj))


def job(d):
    check(d.resolve()==ROOT/"runs"/d.name, "run path")
    card = read(EXP/"results/runs"/(d.name+".json"))
    labels = {f"Z8-{k}-{j}" for k in A2 for j in range(2)}
    if d.name in A2.values():
        labels = {"A2-low-original-192","A2-dev-original-192"}
    elif d.name in W2.values():
        labels = {"W2-dev-16-unit","W2-dev-64-unit"}
    check(card["status"]=="passed" and card["label"] in labels,"unregistered run")
    c,ledger,info = receipt(d,"eval")
    k = c["k"]
    check(k in A2 and info["label"]==c["label"] and card["working_tree_hash"]==c["source_hash"]
          and card["parent_run_ids"]==c["parents"] and c["fields"]==list(FIELDS)
          and c["micro_eval"]==4 and c["taps"]==[16] and c["side"]==448 and c["require_cache"]
          and c["arch"]=="m512" and c["slots"]==[0] and c["ref_k"]==[16]
          and c["panels"]==list(k1.DEVS) and c["deterministic"]
          and c["model_revision"]==k1.rs.MODEL and c["dataset_revision"]==k1.rs.DATA
          and c["manifests"]=={str(ROOT/"manifests"/(p+".jsonl")):k1.rs.LOCKS[p] for p in k1.DEVS}
          and (c["start"],c["stop"],c["stride"])==(0,None,1),"protocol")
    ids = set(c["routes"])
    if d.name!=A2[k]:
        src = Path(c["source_dir"])
        snapshot = read(src/"sha256.json")
        modules = ["quadrant_signal","spatial_readout"]
        if d.name!=W2[k]:
            modules += ["coordinate_cue","coordinate_edit"]
        for module in modules:
            key = "lt/"+module+".py"
            check(snapshot[key]==digest(src/key)==digest(EXP/key),"operator drift")
    if d.name==W2[k]:
        check(c["label"]==f"W2-dev-{k}-unit" and c["feature"]=="w1_shape_q_local"
              and c["w2"]["mode"]=="unit" and ids=={"wide"},"W2 cue source")
        return c,ledger,info,"w2"
    check(c["init_sha256"]==w2.A2 and not c.get("feature"),"wrong A2 checkpoint")
    if d.name==A2[k]:
        check("wide" in ids,"missing wide")
        return c,ledger,info,"a2"
    cue.validate(c)
    j = int(c["label"][-1])
    check(c["label"]==f"Z8-{k}-{j}" and A2[k] in c["parents"] and W2[k] in c["parents"]
          and c["routes"]==["cue_"+m for m in MODES[4*j:4*j+4]],"Z8 job partition")
    return c,ledger,info,"z8"


def collect(paths):
    check(digest(k1.fo.TOKENIZER)==k1.rs.TOKENIZER and digest(cue.w1.PATH)==cue.w1.SHA
          and digest(cue.z4.FILE)==z4.PACKAGE and digest(Path(cue.z4.__file__))==z4.OPERATOR,
          "tokenizer or frozen training head")
    tok = Tokenizer.from_file(str(k1.fo.TOKENIZER))
    files, runs = [], []
    panels = load_panels(ROOT/"manifests",k1.DEVS,1,files)
    rows = [r for p in k1.DEVS for r in panels[p]]
    check(len(rows)==len({r["group_id"] for r in rows})==384,"panel coverage")
    locks, pred, signals, edits = defaultdict(dict), {}, {}, {}
    todo = [ROOT/"runs"/d for source in (A2,W2) for d in source.values()]
    for d in todo+list(paths):
        c,ledger,info,role = job(d)
        k = c["k"]
        use = c["routes"] if role=="z8" else ["wide"]
        run = run_predictions(d,panels,1,{c["adapter"]+"/"+s for s in use},defaultdict(dict),
                              defaultdict(lambda:defaultdict(dict)),files)
        check(all(ledger[f]["sha256"]==v for f,v in run["hashes"].items()),"evidence drift")
        if role!="w2":
            stable(locks["model"],"A2",{n:v for n,v in run["protocol"].items() if n!="k"},
                   "A2 protocol or weights")
        runs.append(dict(**info,record=run))
        for s in use:
            name = role if role!="z8" else s.removeprefix("cue_")
            check((k,name) not in pred,"duplicate condition")
            pred[k,name] = {}
        with gzip.open(d/"layouts.jsonl.gz") as layouts, (d/"pred.jsonl").open("rb") as stream:
            for r in rows:
                vid = r["view_id"]
                for s in c["routes"]:
                    t = k1.rs.parse(next(layouts))
                    pp = [k1.rs.parse(next(stream)) for _ in FIELDS]
                    if s not in use:
                        continue
                    ref,q = t["slots"]
                    meta = q["meta"]
                    name = role if role!="z8" else s.removeprefix("cue_")
                    if role=="a2":
                        k1.layout(r,t,"wide",k,None,locks)
                        locks["base"][k,vid] = t["slots"],t["positions"]
                    else:
                        (oldref,old),pos = locks["base"][k,vid]
                        check(ref==oldref and pos==t["positions"] and q["idx"]==old["idx"]
                              and q["sources"]==old["sources"],"support, wide or M-RoPE drift")
                        if role=="w2":
                            check(q["feature_sha256"]==old["feature_sha256"],"W2 merger")
                            w2.verify_signals([q],"unit",k,False)
                            signals[k,vid] = direction(meta["w2"]["scores"])
                        else:
                            edit = meta["coordinate_cue"]
                            check(edit["original"]==old["feature_sha256"] and edit["mode"]==name
                                  and {**q,"meta":old["meta"],"feature_sha256":edit["original"]}==old
                                  and meta=={**old["meta"],"coordinate_cue":edit},"only z may change")
                            edits[k,vid,name] = edit,q["feature_sha256"]
                    for field,p,pos in zip(FIELDS,pp,t["positions"],strict=True):
                        question = r["questions"][field]
                        qid = question["question_id"]
                        check(p["question_id"]==qid and p["route"]==s and p["layout_id"]==t["id"]
                              and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
                              and (pos,p["length"])==k1.fo.positions(k1.fo.tokens(tok,question["prompt"],1),
                                                                     t["slots"],16),"request drift")
                        pred[k,name][qid] = p
            check(not layouts.read() and not stream.read(),"extra requests")
        print(info["label"],"passed",flush=True)
    replay = []
    if paths:
        check(len(edits)==384*2*8 and len(paths)==4,"incomplete Z8")
        for k in A2:
            def first(m):
                return {q:(p["first_id"],p["logits"]) for q,p in pred[k,m].items()}
            diff = z4.px.compare(first("a2"),first("identity"))
            check(diff["first_changed"]==diff["logits_changed"]==0,"A2 endpoint mismatch")
            replay.append(dict(k=k,**diff))
    return panels,locks["base"],signals,edits,pred,dict(files=files,runs=runs,endpoints=replay)


def expected(z,idx,offset,mode):
    """Independent QR projection. Reverse and grid use the positive kernel chord."""
    xy = torch.tensor(offset,dtype=torch.float64).expand(len(z),-1)
    if mode=="identity" or xy[0].norm()<1e-9:
        mode = "original"
    if mode not in ("grid","reverse"):
        return z4.expected(z,xy,mode)[:2]
    _,m,*_ = z4.expected(z,xy,"kernel")
    w,b,s,basis,_ = z4.axes()
    old = z4.unit(z.double())
    fixed = old@basis@basis.T
    rem = old-fixed
    radius = z4.length(rem)
    n = rem/radius
    grid = torch.stack((idx%16,idx//16),1).double()
    delta = (-xy if mode=="reverse" else (grid+.5)/8-1)@s.T
    tangent = delta-delta@basis@basis.T
    tangent = z4.unit(tangent-(tangent*n).sum(1,keepdim=True)*n)
    theta = 2*torch.asin(torch.from_numpy(m[:,6:7])/(2*radius))
    v = fixed+torch.cos(theta)*rem+torch.sin(theta)*radius*tangent
    check(float(((v-old)@w).abs().max())<1e-10,"kernel direction")
    length = z4.length(z.double())
    out = (length*v).bfloat16()
    m[:,4:6] = (z4.unit(out.float()).double()@w+b).numpy()
    m[:,7] = z4.length(z4.unit(out.double())-old).flatten().numpy()
    m[:,8] = (z4.length(out.double())/length-1).flatten().numpy()
    return out,m


def verify(z,idx,signal,name,record):
    info,sha = record
    check(info["mode"]==name and info["original"]==k1.rs.signature(z)
          and info["scores"]==signal["scores"] and info["preference"]==signal["preference"]
          and np.allclose(info["offset"],signal["offset"],rtol=0,atol=1e-12),"W2 direction mismatch")
    out,m = expected(z,idx,signal["offset"],name)
    obs = np.asarray(info["measurements"])
    check(sha==k1.rs.signature(out) and obs.shape==m.shape==(len(idx),9)
          and np.isfinite(obs).all(),"BF16 or measurement layout mismatch")
    error = np.abs(m-obs)
    residual = np.abs(obs[:,4:6]-obs[:,2:4]-obs[:,:2]).max()
    check(error[:,2:6].max()<1e-5 and error[:,[0,1,6,7,8]].max()<1e-9
          and abs(residual-info["max_error"])<1e-10 and np.abs(obs[:,8]).max()<.005,"dose mismatch")
    return obs,dict(ideal=obs[:,6].mean(),actual=obs[:,7].mean(),max_abs_norm=np.abs(obs[:,8]).max(),
                    target=np.linalg.norm(obs[:,:2],axis=1).mean(),max_probe_error=residual,
                    observed=np.linalg.norm(obs[:,4:6]-obs[:,2:4],axis=1).mean(),
                    max_replay_error=error.max())


@torch.no_grad()
def doses(panels,base,signals,edits):
    """Empty edits activates the isolated CPU check against the prospective operator."""
    for panel,rows in panels.items():
        for r in rows:
            vid = r["view_id"]
            whole = k1.rs.cached(ROOT,vid,r["image_sha256"])
            for k in A2:
                q = base[k,vid][0][-1]
                idx = torch.tensor(q["idx"])
                z = whole[idx]
                check(k1.rs.signature(z)==q["feature_sha256"],"A2 merger")
                signal = signals[k,vid]
                by = {}
                for name in MODES:
                    if edits:
                        rec = edits[k,vid,name]
                    else:
                        out,info = cue.edit(z,idx,signal["preference"],name)
                        rec = {**info,"preference":signal["preference"],"scores":signal["scores"]},k1.rs.signature(out)
                    by[name] = verify(z,idx,signal,name,rec)
                for name,(obs,stats) in by.items():
                    ref = "identity" if name=="identity" else "read" if name in ("matched","read") else "kernel"
                    delta = np.abs(obs[:,6:8]-by[ref][0][:,6:8])
                    check(delta[:,0].max()<1e-9,"unequal ideal dose")
                    yield dict(k=k,panel=panel,product=r["category"],view=vid,mode=name,
                               reference=ref,max_ideal_diff=delta[:,0].max(),max_actual_diff=delta[:,1].max(),
                               offset_x=signal["offset"][0],offset_y=signal["offset"][1],**stats)


def response(r,pred,signal):
    metrics = k1.metrics(r,pred)
    q = r["questions"]["loc"]
    p = pred[q["question_id"]]
    logits = dict(zip(p["option_order"],p["logits"],strict=True))
    logits.pop(NONE)
    truth = q["option_ids"][q["answer"]]
    choice = q["option_ids"].get(p["pred"])
    top = max(logits,key=logits.get)
    tied = list(logits.values()).count(logits[top])>1
    metrics["loc_tied"] = tied
    for key in ("direct","axis"):
        target = signal[key]
        if target is None:
            continue
        metrics[key+"_follow"] = choice==target
        metrics[key+"_forced"] = top==target
        metrics[key+"_strict"] = top==target and not tied
        metrics[key+"_margin"] = logits[target]-max(x for a,x in logits.items() if a!=target)
        if truth in Q:
            metrics[key+"_vs_truth"] = logits[target]-logits[truth]
    return metrics


def estimates(info,names,arms,pairs,products,x,draws,seed,positive=None):
    """Shared cluster draws across all arms; no interval for a single product."""
    n = len(products)
    check(np.isfinite(x).all(),"non-finite metric")
    if positive is None:
        means = x.mean(0)
        reps = k1.bootstrap(x.reshape(n,-1),products,draws,seed)
    else:
        means,reps = k1.auc_replicates(x[:,0],positive,products,draws,seed)
        means = means[None,:]
    if reps is not None:
        reps = reps.reshape(-1,len(names),len(arms))
    for left,right in pairs:
        a,b = arms.index(left),arms.index(right)
        lo,hi = ([None]*len(names),)*2 if reps is None else np.percentile(
            reps[:,:,b]-reps[:,:,a],[2.5,97.5],axis=0)
        for j,metric in enumerate(names):
            delta = x[:,j,b]-x[:,j,a] if positive is None else None
            yield dict(**info,n=n,products=len(set(products)),metric=metric,before=left,after=right,
                       start=means[j,a],end=means[j,b],delta=means[j,b]-means[j,a],
                       up=int((delta>0).sum()) if delta is not None else None,
                       down=int((delta<0).sum()) if delta is not None else None,
                       lo=lo[j],hi=hi[j],reps=len(reps) if reps is not None else 0)


def truth(r):
    q = r["questions"]["loc"]
    return q["option_ids"][q["answer"]]


def strata(r,s):
    yield from k1.slices(r)
    if r["visibility"]=="visible":
        for key in ("direct","axis"):
            if s[key] is not None:
                yield key+("_right" if s[key]==truth(r) else "_wrong")
        if s["axis"] and s["direct"] and s["axis"]!=s["direct"]:
            yield "disagree"


def performance(panels,signals,pred,draws,seed,preflight=False):
    # The parent-only preflight never represents A2 as an observed Z8 prediction.
    modes = ("a2",) if preflight else MODES
    groups = {**panels,"pooled":sum(panels.values(),[])}
    effects = []
    for k in A2:
        def sig(r):
            return signals[k,r["view_id"]]
        data = {r["view_id"]:[response(r,pred[k,m],sig(r)) for m in modes] for r in groups["pooled"]}
        for panel,rows in groups.items():
            cuts = defaultdict(list)
            for r in rows:
                for key in strata(r,sig(r)):
                    cuts[key].append(r)
            for key,part in cuts.items():
                info = dict(k=k,panel=panel,subset=key)
                labels = [r["category"] for r in part]
                values = [data[r["view_id"]] for r in part]
                if not preflight:
                    names = sorted(set.intersection(*(set(v[0]) for v in values)))
                    x = np.array([[[m[n] for m in v] for n in names] for v in values],float)
                    effects.extend(estimates(info,names,modes,PAIRS,labels,x,draws,seed))
                if key in ("visible","tiny","disagree"):
                    # Direct predictions have no empty option. Compare only strict forced location.
                    arms = ("direct","axis",*modes)
                    pairs = [("direct","axis")]+[(a,m) for a in arms[:2] for m in modes]
                    x = np.array([[[sig(r)["direct"]==truth(r),sig(r)["axis"]==truth(r),
                                   *(m["loc_strict"] for m in v)]] for r,v in zip(part,values)],float)
                    effects.extend(estimates(info,["forced_unique"],arms,pairs,labels,x,draws,seed))
            if preflight:
                continue
            for neg in ("both","normal","invisible"):
                part = [r for r in rows if neg=="both" or r["visibility"] in ("visible",neg)]
                labels = [r["category"] for r in part]
                pos = [r["visibility"]=="visible" for r in part]
                info = dict(k=k,panel=panel,subset="visible_vs_"+neg)
                x = np.array([[[max(sig(r)["scores"]),*(m["vis_score"] for m in data[r["view_id"]])]]
                              for r in part])
                effects.extend(estimates(info,["AUROC"],("direct",*modes),PAIRS+
                               [("direct",m) for m in modes],labels,x,draws,seed,pos))
    return effects


def run(paths,out,draws=2000,seed=20261228):
    check(not out.exists() and draws>0 and len(paths) in (0,4),"new folder, positive draws, 0/4 runs")
    panels,base,signals,edits,pred,meta = collect(paths)
    measured = list(doses(panels,base,signals,edits))
    check(len(measured)==6144,"dose coverage")
    cues = []
    for k in A2:
        for p,rows in panels.items():
            for r in rows:
                s = signals[k,r["view_id"]]
                cues.append(dict(k=k,panel=p,product=r["category"],view=r["view_id"],visibility=r["visibility"],
                                 truth=truth(r),**s))
    effects = performance(panels,signals,pred,draws,seed,not paths)
    meta.update(preflight=not paths,panel=dict(groups=384,names=list(panels),shot=1),
                modes=MODES,bootstrap=draws,seed=seed,cluster="product",command=[sys.executable,*sys.argv],
                heads=cue.config(),audit=digest(Path(__file__)),operator=digest(Path(cue.__file__)))
    k1.save(out,dict(cues=cues,doses=measured,effects=effects),meta)
    print("passed",out,digest(out/"summary.json"),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs",nargs=4,type=Path)
    mode.add_argument("--preflight",action="store_true",help="only registered parents and CPU edits")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    args = parser.parse_args()
    run(args.runs or [],args.out,args.bootstrap,args.seed)


if __name__=="__main__":
    main()
