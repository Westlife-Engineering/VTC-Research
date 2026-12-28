"""B5c. Audit a 2×2 remainder intervention and replay the three B5 endpoints on CPU."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from . import action_ceiling as old
from .control_score import digest, load_panels, read, model_lock, stable
from .field_order import TOKENIZER, positions, tokens
from .score import bootstrap, interval
from .score_compare import auc_replicates
from .score_io import NONE, check, unique_keys

PLAN = old.EXP/"configs/b5c.json"
SHA = "5d1aaff151766f3e9f38364e5de0becaff89848a8dc69e33b429c2f1621123f2"
OP = "11fb188464e66f5c5b5cd902224968fc8ad3b7e2f982fb2833a422871da11f79"
DEVS = old.DEVS
ADS = tuple(old.RUNS)
FIELDS = ("vis","type","loc")
ACTIONS = ("near","second")
HISTORY = ("wide","action_near","action_second")
CELLS = np.arange(256).reshape(8,2,8,2).transpose(0,2,1,3).reshape(64,4).tolist()


def jobs(root,paths):
    check(digest(PLAN)==SHA,"B5c grid changed")
    spec = read(PLAN)
    wanted = {j["label"]:{**spec["common"],**j} for j in spec["jobs"]}
    prior,runs,proofs,workers,weights = [],[],[],{},{}
    for ad,run in old.RUNS.items():
        d = root/"runs"/run
        proof = old.receipt(d,["score/summary.json"])
        check(proof["label"]=="SC-B5b-"+ad,"parent B5 score")
        proofs.append(proof)
        prior.extend(root/"runs"/name for name in read(d/"config.json")["parents"][:2])
    for d in [*prior,*paths]:
        historical = d in prior
        proof = old.receipt(d,["result.json","layouts.jsonl.gz","panel-dev1.jsonl","panel-dev2.jsonl"]
                            + ([] if historical else ["pred.jsonl"]))
        c,res = read(d/"config.json"),read(d/"result.json")
        label,ad = c["label"],c["adapter"]
        panels = [*DEVS,"route"] if historical else list(DEVS)
        check(proof["label"]==label and ad in ADS and c["action"]=="eval" and c["slots"]==[0]
              and c["ref_k"]==[16] and c["taps"]==[16] and c["side"]==448 and c["k"]==70
              and c.get("micro_eval",3)==3 and c["fields"]==list(FIELDS)
              and c.get("feature")==("map" if ad=="e1_map" else None)
              and list(c["manifests"].items())==[(str(root/"manifests"/(p+".jsonl")),old.ac.LOCK[p])
                                                for p in panels]
              and (c["start"],c["stop"],c["stride"])==(0,None,1)
              and res["complete"] and res["processed"]==sum(old.ac.SIZES[p] for p in panels)
              and res["predictions"]==res["processed"]*len(c["routes"])*3,"protocol")
        if historical:
            check(tuple(c["routes"]) in old.ac.BATCHES[:2]
                  and all(c["route_k"][r]==70 for r in c["routes"] if r in HISTORY),"old endpoints")
        else:
            job = wanted.pop(label)
            check(all(c[k]==v for k,v in job.items() if k!="parents")
                  and (d/"pred.jsonl").read_bytes()==b"".join((d/f"panel-{p}.jsonl").read_bytes()
                  for p in DEVS),"grid or redundant panel drift")
            src = Path(c["source_dir"])
            source = read(src/"sha256.json")
            check(source["lt/routes_remainder.py"]==OP,"operator lock")
            for f in ("lt/learn.py","lt/routes.py","lt/routes_action.py","lt/routes_remainder.py",
                      "lt/host.py","lt/evidence.py","lt/routes_map.py"):
                check(digest(src/f)==source[f],"worker changed")
                stable(workers,f,source[f],"B5c source")
        protocol = model_lock(c,res)
        stable(weights,ad,protocol,"checkpoint or host across B5/B5c")
        proof.update(batch=c.get("micro_eval",3),fields=c["fields"],source=c["source_hash"],protocol=protocol)
        proofs.append(proof)
        runs.append((d,c,historical))
    check(not wanted,"missing B5c workers")
    return runs,proofs


def stream_row(row,number,d,c,historical,layouts,preds,tok,arms):
    vid = row["view_id"]
    for j,route in enumerate(c["routes"]):
        t = json.loads(next(layouts),object_pairs_hook=unique_keys)
        ps = [json.loads(next(preds),object_pairs_hook=unique_keys) for _ in FIELDS]
        check(t["id"]==number*len(c["routes"])+j and t["view_id"]==vid and t["route"]==route,"order")
        if historical and route not in HISTORY:
            continue
        key = c["adapter"],route,historical
        check(key not in arms and [len(s["idx"]) for s in t["slots"]]==[16,70],"arm or budget")
        for field,p,sig in zip(FIELDS,ps,t["positions"],strict=True):
            q = row["questions"][field]
            expected = positions(tokens(tok,q["prompt"],1),t["slots"],16)
            z = p["logits"]
            check(p["field"]==field and p["question_id"]==q["question_id"] and p["target"]==q["target"]
                  and p["prompt_sha256"]==sha256(q["prompt"].encode()).hexdigest()
                  and p["option_order"]==[q["option_ids"][a] for a in q["letters"]]
                  and p["run_id"]==d.name and p["layout_id"]==t["id"] and p["route"]==route
                  and p["adapter"]==c["adapter"] and (p["kq"],p["kr"],p["kextra"])==(70,[16],0)
                  and all(p[k]==row[k] for k in ("view_id","group_id","object_id","support_view_ids"))
                  and (sig,p["length"])==expected and type(p["first_id"]) is int
                  and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
                  and len(z)==len(q["letters"]) and np.isfinite(z).all()
                  and (p["pred"] not in q["letters"] or z[q["letters"].index(p["pred"])]==max(z)),
                  f"prediction {vid} {field} {route}")
        arms[key] = t,ps


def replay(row,arms,stats,mismatch):
    for ad in ADS:
        for route in HISTORY:
            (a,x),(b,y) = [arms[ad,route,old_run] for old_run in (True,False)]
            check(a["slots"]==b["slots"] and a["positions"]==b["positions"],"B5 replay input")
            for field,p,q in zip(FIELDS,x,y,strict=True):
                key = ad,route,field
                diff = max(abs(i-j) for i,j in zip(p["logits"],q["logits"],strict=True))
                change = p["first_id"]!=q["first_id"]
                hit = row["questions"][field]["answer"]
                s = stats[key]
                s["requests"]+=1
                s["first_changes"]+=int(change)
                s["correct_changes"]+=int((p["pred"]==hit)!=(q["pred"]==hit))
                s["logits_changed"]+=int(diff>0)
                s["max_abs"]=max(s["max_abs"],diff)
                if diff or change:
                    mismatch.append(dict(adapter=ad,route=route,question_id=p["question_id"],
                        old_first=p["first_id"],new_first=q["first_id"],old=p["logits"],new=q["logits"]))


def fingerprint(x):
    return sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def values(z,sources):
    # Reconstruct from the independent raw merger cache, never from reported aggregated vectors.
    out = z[[s[0] for s in sources]]
    for k in (4,16):
        which = [i for i,s in enumerate(sources) if len(s)==k]
        if which:
            out[which] = z[[sources[i] for i in which],:].float().mean(1).to(z.dtype)
    return fingerprint(out)


def cell(i):
    return i//32*8+(i%16)//2


def expected(d,opened,mode):
    protected = [i for j in opened for i in CELLS[j]]
    layout = [(i,[i],i) for i in protected]
    if mode=="sparse":
        ranked = sorted((i for i in range(256) if i not in protected),key=d.__getitem__,reverse=True)
        layout.extend((i,[i],i) for i in ranked[:62])
    else:
        for j,g in enumerate(CELLS):
            if j in opened:
                continue
            peak = max(g,key=d.__getitem__)
            idx = g[0] if mode in ("base","value") else peak
            src = g if mode in ("base","anchor") else [peak]
            layout.append((idx,src,peak))
    idx,sources,peaks = zip(*sorted(layout),strict=True)
    return list(idx),list(sources),list(peaks)


def rerank(x,y):
    """Count actual changed coordinates and pair reversals at fixed underlying sources."""
    idx = {tuple(g):j for j,g in enumerate(y["sources"])}
    order = np.array([idx[tuple(g)] for g in x["sources"]])
    check(sorted(order)==list(range(70)),"different underlying values")
    moved = sum(i!=y["idx"][j] for i,j in zip(x["idx"],order))
    return dict(moved=moved,changed_order=int((order!=np.arange(70)).sum()),
                inversions=int(np.triu(order[:,None]>order,1).sum()))


def routes(action):
    return dict(base="action_"+action,**{m:f"rest_{action}_{m}" for m in ("value","anchor","peak","sparse")})


def scores_for_row(q,r,slots):
    """Use observed GPU ranks. Certify all unreported alternatives against a CPU recomputation."""
    x,y = [torch.nn.functional.normalize(z["h16"].float().flatten(0,1),dim=-1) for z in (q,r)]
    cpu = (1-(x@y.T).amax(1)).reshape(256,4).amax(1).numpy()
    known = {}
    for slot in slots.values():
        meta = slot["meta"]
        for i,g,v in zip(slot["idx"],slot["sources"],meta["selected_wide"],strict=True):
            if len(g)==1:
                stable(known,g[0],v,"selected wide")
    d = [known.get(i,-np.inf) for i in range(256)]
    error = max(abs(cpu[i]-v) for i,v in known.items())
    check(error<=5e-6 and all(max(d[i] for i in g)>=max(cpu[g])-5e-6 for g in CELLS),
          "cache mismatch or missing cell peak")
    order = sorted(known,key=lambda i:(-d[i],i))
    rank = {i:j for g in CELLS for j,i in enumerate(sorted(g,key=d.__getitem__,reverse=True))}
    wide = order[:70]
    partition = sorted(order,key=rank.get)[:70]
    unseen = [i for i in range(256) if i not in known]
    limit = max(cpu[unseen],default=-np.inf)
    check(len(partition)==70 and min(d[i] for i in partition if rank[i])>=limit-5e-6
          and d[wide[-1]]>=limit-5e-6,"missing wide or spatial runner-up")
    for name,selection in (("wide",wide),("wide_partition",partition)):
        t = slots[name]
        check(t["idx"]==sorted(selection) and t["sources"]==[[i] for i in t["idx"]],"wide selection")
    return d,cpu,error,limit


def audit_row(arms,q,r):
    slots,all_raw = {},{}
    refs = np.arange(256).reshape(4,4,4,4).transpose(0,2,1,3).reshape(16,16).tolist()
    ref_hash = values(r["z"],refs)
    for (ad,name,historical),(t,_) in arms.items():
        if historical:
            continue
        ref,v = t["slots"]
        check(ref["sources"]==refs and ref["idx"]==[g[0] for g in refs]
              and ref["feature_sha256"]==ref_hash,"reference input")
        meta = v["meta"]
        check(meta["name"]==name and meta["k"]==70 and meta["hw"]==[16,16],"actual route")
        stable(all_raw,name,(v["idx"],v["sources"],v["feature_sha256"],t["positions"],
               meta.get("plan"),meta.get("opened"),meta.get("peaks"),meta.get("protected"),
               None if name.startswith("wide") else meta["selected_wide"]),"adapter layout")
        if ad=="e1_map":
            check(meta["evidence"]=="map" and meta["control"]=="aligned" and
                  all(len(bytes.fromhex(v[k]))==32 for k in ("extra_sha256","adapted_sha256"))
                  and values(q["z"],v["sources"])==v["feature_sha256"],"map or raw cached values")
            slots[name]=v
        else:
            check("extra_sha256" not in v and "adapted_sha256" not in v,"unexpected map")
    check(len(slots)==12 and len(all_raw)==12,"missing grid")
    d,cpu,error,limit = scores_for_row(q,r,slots)
    strength = np.asarray(d)[CELLS].max(axis=1)
    primary = int(strength.argmax())
    dist = np.maximum(abs(np.arange(64)//8-primary//8),abs(np.arange(64)%8-primary%8))
    plan = slots["action_near"]["meta"]["plan"]
    result = []
    for action in ACTIONS:
        region = dist==1 if action=="near" else dist>1
        other = int(np.where(region,strength,-np.inf).argmax())
        opened = [primary,other]
        check([plan["cells"][k] for k in ("primary",action)]==opened,"opened choice")
        protected = sorted(i for j in opened for i in CELLS[j])
        block = {m:slots[n] for m,n in routes(action).items()}
        for mode,v in block.items():
            meta = v["meta"]
            idx,sources,peaks = expected(d,opened,mode)
            check(v["idx"]==idx and v["sources"]==sources and meta["opened"]==opened
                  and meta["plan"]==plan and meta["selected_wide"]==[d[i] for i in peaks],"remainder")
            if mode!="base":
                check(meta["protected"]==protected and meta["peaks"]==peaks
                      and meta["raw_common_wide"]==len(set(peaks)&set(slots["wide"]["idx"])),"metadata")
            if mode=="sparse":
                check(min(d[i] for i in idx if i not in protected)>=limit-5e-6,"outside selection")
        for left,right in (("base","value"),("anchor","peak")):
            check(block[left]["extra_sha256"]==block[right]["extra_sha256"],"map changed with values")
        order = rerank(block["base"],block["anchor"])
        check(order==rerank(block["value"],block["peak"]),"different coordinate treatment")
        result.append(dict(action=action,primary=primary,opened=other,**order,wide_max_error=error,
            common_peak=len(set(block["peak"]["idx"])&set(slots["wide"]["idx"])),
            common_partition=len(set(block["peak"]["idx"])&set(slots["wide_partition"]["idx"])),
            common_sparse=len(set(block["sparse"]["idx"])&set(slots["wide"]["idx"])),
            close_boundaries=sum(abs(cpu[i]-max(cpu[j] for j in CELLS[cell(i)]))<=5e-6
                                 for i in range(256))-64))
    return result


def observe(row,preds):
    hits = []
    out = {}
    for f,p in zip(FIELDS,preds,strict=True):
        q = row["questions"][f]
        z = p["logits"]
        hits.append(int(p["pred"]==q["answer"]))
        if f=="vis":
            score = dict(zip(p["option_order"],z))
            out.update(margin=score["Yes"]-score["No"],alarm=int(q["option_ids"].get(p["pred"])=="Yes"))
            continue
        none = p["option_order"].index(NONE)
        out[f+"_gate"] = max(z[i] for i in range(len(z)) if i!=none)-z[none]
        if row["visibility"]=="visible":
            t = q["target"]
            out[f+"_margin"] = z[t]-max(z[i] for i in range(len(z)) if i not in (t,none))
            for mode,v in zip(("forced","strict","share"),old.concrete(q,z)):
                out[mode+"_"+f]=v
    out.update(first_type=hits[1],first_loc=hits[2],first_both=hits[1]*hits[2],singles=int(all(hits)))
    if row["visibility"]=="visible":
        for mode in ("forced","strict","share"):
            out[mode+"_both"]=out[mode+"_type"]*out[mode+"_loc"]
    return out


def collect(root,paths):
    from .routes_map_extract import load
    support = lru_cache(maxsize=32)(load)
    files = []
    runs,proofs = jobs(root,paths)
    panels = load_panels(root/"manifests",DEVS,1,files)
    check(len({r["group_id"] for v in panels.values() for r in v})==384,"duplicate group")
    token_hash = digest(TOKENIZER)
    check(read(root/"provenance/model.json")["files"][str(TOKENIZER)][0]==token_hash,"tokenizer lock")
    tok = Tokenizer.from_file(str(TOKENIZER))
    stats,report,rows = defaultdict(lambda:defaultdict(int)),defaultdict(list),[]
    with ExitStack() as ctx:
        traces = [ctx.enter_context(gzip.open(d/"layouts.jsonl.gz")) for d,c,h in runs]
        for dev in DEVS:
            streams = [ctx.enter_context((d/f"panel-{dev}.jsonl").open("rb")) for d,c,h in runs]
            for row in panels[dev]:
                arms = {}
                for (d,c,h),layouts,preds in zip(runs,traces,streams,strict=True):
                    stream_row(row,len(rows),d,c,h,layouts,preds,tok,arms)
                check(len(arms)==30,"paired job count")
                replay(row,arms,stats,report["mismatch"])
                q,qid,qsha = load(row["view_id"],row["image_sha256"])
                r,rid,rsha = support(row["support_view_ids"][0],row["support_sha256s"][0])
                changes = audit_row(arms,q,r)
                for record in changes:
                    report["layout"].append(dict(panel=dev,group=row["group_id"],**record,
                        query=qid,query_sha256=qsha,support=rid,support_sha256=rsha))
                outcomes = {(ad,name):observe(row,ps) for (ad,name,h),(t,ps) in arms.items() if not h}
                rows.append((dev,row,outcomes))
            check(all(not f.read() for f in streams),"trailing predictions")
        check(all(not f.read() for f,(_,_,h) in zip(traces,runs) if not h),"trailing layouts")
    for (ad,route,field),s in stats.items():
        check(s["requests"]==384,"replay request count")
        report["replay"].append(dict(adapter=ad,route=route,field=field,**s))
    return rows,report,dict(runs=proofs,manifests=files,tokenizer=token_hash)


def contrasts(action):
    keys = routes(action)
    return (("content_first",keys["base"],keys["value"]),
            ("content_moved",keys["anchor"],keys["peak"]),
            ("move_mean",keys["base"],keys["anchor"]),
            ("move_value",keys["value"],keys["peak"]),
            ("joint",keys["base"],keys["peak"]),
            ("drop_grid",keys["peak"],keys["sparse"]),
            ("partition_to_peak","wide_partition",keys["peak"]),
            ("wide_to_base","wide",keys["base"]),
            ("wide_to_peak","wide",keys["peak"]),
            ("wide_to_sparse","wide",keys["sparse"]))


def factorial(x,action):
    a = routes(action)
    first,moved = x[a["value"]]-x[a["base"]],x[a["peak"]]-x[a["anchor"]]
    return moved-first


def estimates(part,ad,subset,names,draws,seed):
    ids = [row["group_id"] for _,row,_ in part]
    if subset.startswith("auc_"):
        positive = [r["visibility"]=="visible" for _,r,_ in part]
        scores = np.array([[v[ad,k]["margin"] for k in names] for _,_,v in part])
        center,rep = auc_replicates(scores,positive,ids,draws,seed)
        yield "auroc",None,dict(zip(names,center)),dict(zip(names,rep.T))
    else:
        fields = list(part[0][-1][ad,names[0]])
        x = np.array([[[v[ad,k][f] for k in names] for f in fields] for _,_,v in part],float)
        samples = bootstrap(x.reshape(len(ids),-1),ids,draws,seed).reshape(draws,len(fields),-1)
        for j,field in enumerate(fields):
            vals = dict(zip(names,x[:,j,:].T))
            yield field,vals,dict(zip(names,x[:,j,:].mean(0))),dict(zip(names,samples[:,j,:].T))


def tables(rows,report,draws,seed):
    names = ["wide","wide_partition",*(n for act in ACTIONS for n in routes(act).values())]
    for panel in (*DEVS,"pooled"):
        group = [v for v in rows if v[0]==panel or panel=="pooled"]
        for subset in ("visible","tiny","normal","invisible","auc_normal","auc_invisible","auc_both"):
            def keep(r):
                if subset.startswith("auc_"):
                    return subset=="auc_both" or r["visibility"] in ("visible",subset[4:])
                if subset=="tiny":
                    return r["visibility"]=="visible" and r["mask_pixels"]*400<1024**2
                return r["visibility"]==subset
            part = [x for x in group if keep(x[1])]
            for ad in ADS:
                for metric,vals,point,reps in estimates(part,ad,subset,names,draws,seed):
                    meta = dict(panel=panel,adapter=ad,subset=subset,metric=metric,n=len(part))
                    for name in names:
                        report["arm"].append(dict(**meta,route=name,value=point[name],**interval(reps[name])))
                    for act in ACTIONS:
                        for family,left,right in contrasts(act):
                            diff = None if vals is None else vals[right]-vals[left]
                            report["paired"].append(dict(**meta,action=act,effect=family,
                                left=left,right=right,before=point[left],after=point[right],
                                up=None if diff is None else int((diff>0).sum()),
                                down=None if diff is None else int((diff<0).sum()),
                                delta=point[right]-point[left],**interval(reps[right]-reps[left])))
                        diff = None if vals is None else factorial(vals,act)
                        report["interaction"].append(dict(**meta,action=act,delta=factorial(point,act),
                            up=None if diff is None else int((diff>0).sum()),
                            down=None if diff is None else int((diff<0).sum()),
                            **interval(factorial(reps,act))))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs=8,type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.bootstrap>0 and a.seed>=0 and os.environ["CUDA_VISIBLE_DEVICES"]=="" and
          a.out.resolve().parent==(root/"scores").resolve() and a.out.name.startswith("remainder-audit-")
          and all(d.resolve().parent==(root/"runs").resolve() for d in a.runs),"audit settings")
    rows,report,meta = collect(root,a.runs)
    tables(rows,report,a.bootstrap,a.seed)
    a.out.mkdir(exist_ok=True)
    hashes = {}
    for name,records in report.items():
        if records:
            path = a.out/(name+".csv")
            old.output(path,records)
            hashes[path.name] = digest(path)
    files = ("remainder_audit","action_ceiling","action_score","budget_curve","control_score",
             "field_order","score","score_compare","score_io","routes_map_extract","host","locks")
    summary = dict(**meta,argv=sys.argv,seed=a.seed,bootstrap=a.bootstrap,config=SHA,outputs=hashes,
                   code={k:digest(Path(__file__).with_name(k+".py")) for k in files},
                   replay_exact=not report["mismatch"],groups=len(rows))
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary,f,allow_nan=False,indent=2)
    print(digest(a.out/"summary.json"),a.out/"summary.json")
    check(summary["replay_exact"],"replay differences. See mismatch.csv")


if __name__=="__main__":
    main()
