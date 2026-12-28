"""Z6. Registered TW replay and independent reference-context reconstruction on CPU."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
import torch

from . import context_transfer as transfer, coordinate_probe_replay as cache
from . import tile_factor_audit as z3, tile_audit as z2, field_order as fo
from .control_score import digest, load_panels, read, stable
from .key_access_audit import metrics, bootstrap, save
from .locks import ROOT
from .score_io import check, NONE, QUADS
from .swap_brief import EXP, receipt

PLAN = "037b8939fb63a54f5e64dc9b309aba475a4b902c3720c9437c373e5abb144d98"
OPERATOR = "d43be61ffc433689cc47387cf56f85b1c6968eff4b8868952dc6722019587cd7"
PROBE = ROOT/"scores/context-probe-9f5418d6-6b20-447f-9b41-3ed9b111764b"
PROBESHA = "0308399e1bbcca4ebc1dffe2d40afa8ad8f635f721cba31bb559c9e82bc0e4c4"
FOLD = ROOT/"scores/folded-location-ef028476-90fc-4d98-86d7-8ff6176ec116"
FOLDSHA = "e77086575b97faf17ead6c8b597c583d7d18f91193a3244c7548b315bd14f03f"
MODES = ("identity","aligned","reverse","quadrant","within","mean","spatial","random")
ARMS = (*MODES,"whole_content","WW")
END = {"m512":"tile_100","e1_map":"tile_101"}
Q = tuple(QUADS)


def certified_csv(path,sha,name):
    check(digest(path/"summary.json")==sha and
          digest(path/name)==read(path/"summary.json")["outputs"][name],"historical audit drift")
    with (path/name).open() as f:
        return list(csv.DictReader(f))


def probe(rows,records,data,history_only):
    # Fail immediately on a CPU/GPU hash mismatch before loading the image caches.
    views = certified_csv(PROBE,PROBESHA,"by_view.csv")
    src = read(PROBE/"summary.json")
    check(src["operator"]==OPERATOR and src["audit"]==cache.SUMMARY and src["random_seed"]==601228
          and src["source"]["context_probe"]==digest(EXP/"lt/context_probe.py")
          and src["groups"]==384 and src["layouts"]=={r["run"]:r["hashes"]["layouts.jsonl.gz"]
                     for r in records if r["label"].startswith("Z2-TW-")},"offline probe protocol")
    check(all(digest(PROBE/name)==v for name,v in src["outputs"].items()),"probe output SHA")
    lookup = {r["view_id"]:r for r in rows}
    expected = {(v,m) for v in lookup for m in (*MODES,"whole")}
    out = {}
    for x in views:
        if x["scope"]!="TW64":
            continue
        v,m = x["view"],x["mode"]
        r = lookup[v]
        check((v,m) in expected and (v,m) not in out and x["group"]==r["group_id"]
              and x["reference"]==r["support_view_ids"][0] and x["product"]==r["category"]
              and x["state"]==r["visibility"],"offline probe pairing")
        if m in ("identity","whole") or not history_only:
            k = "whole_content" if m=="whole" else "TW" if m=="identity" else m
            check(x["signature"]==data["raw"][v,k],f"offline signature mismatch {v} {m}")
        out[v,m] = x
    check(set(out)==expected,"offline coverage")
    return out


def geometry(rows):
    labels = certified_csv(FOLD,FOLDSHA,"geometry.csv")
    visible = [r for r in rows if r["visibility"]=="visible"]
    local = {}
    for r,t in zip(visible,labels,strict=True):
        q = r["questions"]["loc"]
        check(r["view_id"]==t["view_id"] and r["category"]==t["product"] and r["camera"]==t["camera"]
              and r["mask_sha256"]==t["mask_sha256"] and t["prompt"]==q["prompt"]
              and r["loc"]==q["semantic_answer"]==t["g"] and t["local"] in Q,"folded geometry")
        local[t["view_id"]] = t["local"]
    check(len(local)==192 and Counter(distance(r["loc"],local[r["view_id"]]) for r in visible)
          =={"same":3,"adjacent":83,"diagonal":106},"Z3b groups")
    return local


def distance(g,l):
    return ("same","adjacent","adjacent","diagonal")[Q.index(g)^Q.index(l)]


def layouts(data,r,ad,mode,t):
    v = r["view_id"]
    ref,q = t["slots"]
    z2.geometry(q,ad,"wide")
    stable(data["ref"],v,ref,"reference")
    stable(data["layout"],(v,mode=="WW"),(q["idx"],t["positions"]),"selection or positions")
    meta = q["meta"]
    sha = q["feature_sha256"]
    stable(data["raw"],(v,mode),sha,"different raw features across weights")
    if mode=="whole_content":
        fact = meta.pop("tile_factor")
        check((fact["selection"],fact["merger"],fact["map"])==
              (1,0,1 if ad=="e1_map" else None),"Z3 role")
        stable(data["scores"],v,fact["selection_scores"],"Z3 selection scores")
        if ad=="e1_map":
            field = fact["map_field"]
            check(sorted(sorted(range(256),key=lambda j:-field[j])[:64])==q["idx"]
                  and [field[j] for j in q["idx"]]==meta["selected_wide"]==fact["selection_scores"]
                  and z3.rs.signature(z3.profile(torch.tensor(field),q["idx"]))==q["extra_sha256"],"map")
    if mode in MODES:
        edit = meta.pop("context_transfer")
        obs = np.asarray([edit["cos"],edit["norm_ratio"]])
        check(mode==edit["mode"] and obs.shape==(2,64) and np.isfinite(obs).all()
              and np.abs(obs[1]-1).max()<.005,"logged dose")
        data["obs"][v,mode,ad] = obs
    if mode!="WW":
        if mode in ("TW","identity"):
            stable(data["identity"],(v,ad),q,"identity differs from Z2 TW")
        q = {k:v for k,v in q.items() if k not in ("feature_sha256","adapted_sha256")}
        stable(data["base"],(v,ad),q,"selection, sources or profile changed")


def collect(paths,*,history_only=False):
    config = EXP/"configs/z6.json"
    check(digest(config)==PLAN and digest(Path(transfer.__file__))==OPERATOR and
          digest(fo.TOKENIZER)==z3.rs.TOKENIZER and digest(EXP/"configs/z3.json")==z3.CONFIG,"audit lock")
    spec = read(config)
    jobs = {j["label"]:dict(spec["common"],**j) for j in spec["jobs"]}
    prev = read(EXP/"configs/z3.json")
    factors = {j["label"]:dict(prev["common"],**j) for j in prev["jobs"]}
    parents = {ROOT/"runs"/p for j in spec["jobs"] for p in j["parents"]}
    check(len(parents)==8 and len(paths)==len(set(paths))==(0 if history_only else 8),"run count")
    files,records = [],[]
    panels = load_panels(ROOT/"manifests",z2.DEVS,1,files)
    rows = panels["dev1"]+panels["dev2"]
    check(len(rows)==len({r["group_id"] for r in rows})==384,"dev coverage")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    fake = SimpleNamespace(side=448,n=256,taps=(16,))
    traces = {p:[z2.tv.TileHost(fake,p).trace(r) for r in rows] for p in ("WW","TW","TT")}
    traces["factor"] = [z3.saved_trace(z3.z3.TileFactorHost(fake).trace(r)) for r in rows]
    traces["transfer"] = [transfer.ContextHost(fake).trace(r) for r in rows]
    data,pred,seen = defaultdict(dict),defaultdict(dict),set()
    for d in [*sorted(parents),*paths]:
        check(d.resolve()==ROOT/"runs"/d.name,"run location")
        c,ledger,record = receipt(d,"eval")
        label = record["label"]
        check(c["label"]==label and label not in seen,"label")
        seen.add(label)
        if d in parents and label.startswith("Z2-"):
            _,ad,kind,_ = z2.job(ROOT,d,False)
            targets = {"wide":kind} if kind!="TT" else {}
        elif d in parents:
            z3.validate(ROOT,d,factors)
            ad,kind = c["adapter"][3:],"factor"
            targets = {END[ad]:"whole_content"}
        else:
            transfer.validate(c)
            ad,kind = c["adapter"][3:],"transfer"
            targets = {n:n.removeprefix("transfer_") for n in c["routes"]}
            j = jobs[label]
            src = Path(c["source_dir"])
            result = read(d/"result.json")
            check(all(c[k]==v for k,v in j.items() if k!="parents") and set(j["parents"])<=set(c["parents"])
                  and result["cache_hits"]==1152 and result["tile_calls"]==result["cache_writes"]==0
                  and digest(src/"lt/context_transfer.py")==OPERATOR and digest(src/"configs/z6.json")==PLAN
                  and digest(src/"lt/tile_views.py")==z2.OPERATOR,"Z6 scope or code")
            for n in ("worker","learn","host","routes","routes_map","evidence"):
                check(digest(src/f"lt/{n}.py")==read(src/"sha256.json")[f"lt/{n}.py"],"source drift")
        check(set(targets)<=set(c["routes"]) and read(d/"preprocess.json")==traces[kind]
              and digest(d/"preprocess.json")==ledger["preprocess.json"]["sha256"]
              and c["manifests"]=={str(ROOT/"manifests"/(p+".jsonl")):z3.rs.LOCKS[p] for p in z2.DEVS},
              "pixel trace or panel")
        records.append(record)
        if not targets:
            continue
        block = defaultdict(dict)
        run = fo.collect(d,panels,1,tok,defaultdict(dict),block,files)
        stable(data["protocol"],ad,run["protocol"],"weights or inference drift")
        record.update(protocol=run["protocol"],hashes=run["hashes"],source=c["source_hash"])
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for r in rows:
                for name in c["routes"]:
                    t = z3.rs.parse(next(stream))
                    check((t["view_id"],t["route"])==(r["view_id"],name),"request order")
                    if name in targets:
                        layouts(data,r,ad,targets[name],t)
            check(not stream.read(),"layout tail")
        for name,key in targets.items():
            check(key not in pred[ad],"duplicate arm")
            pred[ad][key] = block[c["adapter"]+"/"+name]
    replay = {}
    for ad in END:
        check(set(pred[ad])==({"TW","WW","whole_content"} if history_only else {*ARMS,"TW"}),"coverage")
        if not history_only:
            identity,tw = pred[ad]["identity"],pred[ad]["TW"]
            check(len(tw)==1536 and tw.keys()==identity.keys() and all(
                  tw[q][k]==identity[q][k] for q in tw for k in ("first_id","pred","logits","option_order")),
                  "TW identity answer replay")
            replay[ad] = len(tw)
    data["probe"] = probe(rows,records,data,history_only)
    return rows,pred,data,dict(files=files,runs=records,exact_questions=replay,plan=PLAN,operator=OPERATOR,probe=PROBESHA,
                               geometry=FOLDSHA,cache=cache.SUMMARY)


def length(x):
    return x.norm(dim=-1,keepdim=True)


def unit(x):
    return x/length(x).clamp_min(1e-12)


@lru_cache(maxsize=2)
def noise(width):
    return torch.randn((256,width),generator=torch.Generator().manual_seed(601228),dtype=torch.float32).double()


def reconstruct(q,whole,tile,idx):
    """Form controls independently, including cyclic offsets at two different grid scales."""
    u = unit(q[idx].double())
    scale = length(q[idx].double())
    d = unit(whole.double())-unit(tile.double())
    mean = d.mean(0,keepdim=True)
    aligned = unit(u+d[idx])
    cosine = (u*aligned).sum(-1,keepdim=True)
    sine = length(aligned-cosine*u)
    grid = torch.arange(256).reshape(2,8,2,8)
    sources = dict(reverse=-d[idx],quadrant=d[grid.roll((1,1),(0,2)).flatten()[idx]],
                   within=d[grid.roll((4,4),(1,3)).flatten()[idx]],mean=mean,spatial=d[idx]-mean,
                   random=noise(d.size(1))[idx])
    for mode in MODES:
        if mode=="identity":
            z = q[idx]
        elif mode=="aligned":
            z = (scale*aligned).float().bfloat16()
        else:
            v = sources[mode]
            tangent = v-(u*v).sum(-1,keepdim=True)*u
            check(((length(tangent)>1e-6)|(sine<1e-6)).all(),"undefined direction")
            z = (scale*(cosine*u+sine*unit(tangent))).float().bfloat16()
        after = z.double()
        obs = torch.cat([(unit(after)*u).sum(-1,keepdim=True),length(after)/scale],dim=1)
        yield mode,z,obs.T.numpy(),cosine[:,0].numpy()


def verify(mode,z,obs,sha,reported):
    check(sha==z3.rs.signature(z),f"{mode} BF16 signature")
    err = np.max(np.abs(obs-reported))
    check(np.isfinite(err) and err<5e-6,f"{mode} dose")
    return float(err)


@torch.no_grad()
def doses(rows,data,*,preflight=False):
    index = {(x["role"],x["view_id"]):x for x in certified_csv(cache.AUDIT,cache.SUMMARY,"cache.csv")}
    @lru_cache(maxsize=12)
    def grids(role,vid,sha):
        r = dict(view_id=vid,image_sha256=sha)
        return tuple(cache.features(r,mode,index[role,vid])["z"] for mode in ("whole","tile"))
    for row in rows:
        vid = row["view_id"]
        w,t = grids("query",vid,row["image_sha256"])
        a,b = grids("reference",row["support_view_ids"][0],row["support_sha256s"][0])
        idx,ww = (torch.tensor(data["layout"][vid,j][0]) for j in (False,True))
        check(z3.rs.signature(z2.pooled(a,16))==data["ref"][vid]["feature_sha256"]
              and all(z3.rs.signature(x)==data["raw"][vid,k] for k,x in
                      (("WW",w[ww]),("TW",t[idx]),("whole_content",w[idx]))),"historical endpoint")
        for mode,z,obs,goal in reconstruct(t,a,b,idx):
            offline = data["probe"][vid,mode]
            degrees = np.rad2deg(np.arccos(obs[0].clip(-1.,1.))).mean()
            check(offline["signature"]==z3.rs.signature(z) and abs(degrees-float(offline["edit_degrees"]))<5e-6
                  and abs(np.abs(obs[1]-1).max()-float(offline["max_norm_error"]))<1e-9,"offline dose")
            if preflight:
                check(torch.equal(z,transfer.edit(t,a,b,mode)[idx]),"operator mismatch")
                error = None
            else:
                error = max(verify(mode,z,obs,data["raw"][vid,mode],data["obs"][vid,mode,ad]) for ad in END)
            if mode=="aligned":
                actual = obs[0]
            target = np.ones_like(goal) if mode=="identity" else goal
            yield dict(view=vid,mode=mode,sha=z3.rs.signature(z),cosine=obs[0].mean(),degrees=degrees,
                       intended=target.mean(),max_rounding=np.max(np.abs(target-obs[0])),
                       max_norm_error=np.max(np.abs(obs[1]-1)),max_log_error=error,
                       max_vs_aligned=None if mode=="identity" else np.abs(obs[0]-actual).max())


def folded(q,p,g,l):
    """Use semantics for scores, the original menu for tied forced choices."""
    x = dict(zip(p["option_order"],p["logits"],strict=True))
    forced = max((a for a in x if a!=NONE),key=x.get)
    raw = q["option_ids"].get(p["pred"])
    result = dict(loc_blank=raw==NONE)
    if g==l:
        return result
    others = [x[k] for k in Q if k not in (g,l)]
    result.update(g_minus_l=x[g]-x[l],local_minus_others=x[l]-np.mean(others),
                  local_strict=x[l]>max(x[k] for k in Q if k!=l),
                  local_forced=forced==l,local_actual=raw==l)
    if distance(g,l)=="adjacent":
        result["local_minus_peer"] = x[l]-x[Q[3-Q.index(l)]]
    return result


def responses(rows,arms,local):
    values = defaultdict(list)
    for r in rows:
        v = r["visibility"]
        groups = [v]
        obs = []
        for name in ARMS:
            p = arms[name]
            result = metrics(r,p)
            if v=="visible":
                g,l = r["loc"],local[r["view_id"]]
                q = r["questions"]["loc"]
                result.update(folded(q,p[q["question_id"]],g,l))
                result["joint_strict"] = result["type_strict"] and result["loc_strict"]
            obs.append(result)
        if v=="visible" and g!=l:
            groups += ["conflict",distance(g,l)]
        for group in groups:
            if group=="visible":
                keys = ("vis_alarm","vis_score","loc_hit","loc_blank","loc_concrete","loc_strict","loc_margin",
                        "loc_fractional","type_hit","type_strict","type_margin","joint_strict","singles","binding_hit")
            elif group in ("normal","invisible"):
                keys = ("vis_alarm","vis_score","type_alarm","loc_alarm","singles")
            else:
                keys = ("loc_hit","loc_blank","loc_concrete","loc_strict","loc_margin","g_minus_l",
                        "local_minus_others","local_actual","local_forced","local_strict")
                if group=="adjacent":
                    keys += ("local_minus_peer",)
            values[group].append((r["category"],r["view_id"],keys,
                                  [[float(m[k]) for m in obs] for k in keys]))
    return values


def interactions(ad,groups,draws,seed):
    # Equal product weight on common support. Within product, each image has equal weight by stratum.
    strata = {}
    metrics = ("loc_hit","loc_strict","g_minus_l","local_minus_others","local_forced")
    for group in ("diagonal","adjacent"):
        strata[group] = defaultdict(list)
        for cat,_,keys,x in groups[group]:
            strata[group][cat].append([x[keys.index(k)] for k in metrics])
    d,a = strata.values()
    products = sorted(d.keys() & a.keys())
    if not products:
        return
    x = np.asarray([np.mean(d[p],0)-np.mean(a[p],0) for p in products])
    for j in (0,3,4,8):
        y = x[:,:,1]-x[:,:,j]
        b = bootstrap(y,products,draws,seed)
        for i,m in enumerate(metrics):
            ci = (None,None) if b is None else np.percentile(b[:,i],[2.5,97.5])
            yield dict(adapter=ad,metric=m,contrast="aligned_minus_"+ARMS[j],products=len(products),
                       n_diagonal=sum(len(d[p]) for p in products),n_adjacent=sum(len(a[p]) for p in products),
                       diagonal_minus_adjacent=y[:,i].mean(),lo=ci[0],hi=ci[1])


def summarize(rows,by,local,draws,seed):
    effects,changes,interaction = [],[],[]
    for ad,arms in by.items():
        groups = responses(rows,arms,local)
        interaction.extend(interactions(ad,groups,draws,seed))
        for group,items in groups.items():
            categories,vids,keys,x = zip(*items)
            x = np.asarray(x)
            means = x.mean(0)
            b = bootstrap(x.reshape(len(items),-1),categories,draws,seed)
            if b is not None:
                b = b.reshape(-1,*means.shape)
            for i,k in enumerate(keys[0]):
                binary = k.endswith(("_strict","_alarm","_hit","_concrete","_forced","_actual","_blank")) or k=="singles"
                for j,arm in enumerate(ARMS):
                    for compare in (False,True):
                        if compare and arm=="aligned":
                            continue
                        base = means[i,j]
                        diff = means[i,1]-base if compare else base
                        if b is None:
                            ci = (None,None)
                        else:
                            boot = b[:,i,1]-b[:,i,j] if compare else b[:,i,j]
                            ci = np.percentile(boot,[2.5,97.5])
                        up = down = None
                        if compare and binary:
                            delta = x[:,i,1]-x[:,i,j]
                            up,down = int((delta>0).sum()),int((delta<0).sum())
                            if arm=="identity" and group=="visible":
                                changes.extend(dict(adapter=ad,view=vids[h],metric=k,delta=int(delta[h]))
                                               for h in np.flatnonzero(delta))
                        effects.append(dict(adapter=ad,group=group,n=len(items),products=len(set(categories)),metric=k,
                                            term="aligned_minus_"+arm if compare else arm,
                                            estimate=diff,lo=ci[0],hi=ci[1],up=up,down=down))
    return dict(effects=effects,interaction=interaction,**(dict(changes=changes) if changes else {}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,nargs=8,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    a = p.parse_args()
    allowed = set(os.sched_getaffinity(0))
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and (allowed<=set(range(24,28)) or allowed<=set(range(4,8)))
          and a.bootstrap>0 and a.seed>=0 and not a.out.exists() and a.out.resolve().parent==ROOT/"scores"
          and a.out.name.startswith("context-audit-"),"CPU or output scope")
    rows,by,data,meta = collect(a.runs)
    dose = list(doses(rows,data))
    local = geometry(rows)
    tables = summarize(rows,by,local,a.bootstrap,a.seed)
    save(a.out,dict(**tables,dose=dose),dict(**meta,script=digest(Path(__file__)),command=sys.argv,
         seed=a.seed,draws=a.bootstrap,panel=dict(groups=384,k=64,ref_k=16,shot=1),
         max_logged_error=max(r["max_log_error"] for r in dose)))


if __name__=="__main__":
    main()
