"""Z10. Independent CPU replay and paired contrasts with frozen A2 and Z8 endpoints."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from . import coordinate_cue_audit as z8, coordinate_edit_audit as z4
from . import grid_amplify as grid, key_access_audit as k1
from .control_score import digest, read, run_predictions
from .locks import ROOT
from .score_io import FIELDS, check
from .swap_brief import EXP, receipt

Z8 = ROOT/"scores/coordinate-cue-audit-20261228T045343Z-gpu41-27eefd7d-82ef-4a9e-a32c-c738b2f3fcff"
ANCHOR = "124e734ce3dbfd3c754e9696f0bd7708c5360174a63b25df1b1aa1498d95f585"
CONFIG = "6974dddb28f7036c1025a0ca6903a7eae390fb7da7e94ddbab5443ee773582fd"
MODES = ("identity","native","permute","random","center","mean","turn","reverse")
PAIRS = [("permute","native"),("identity","native"),("center","native"),("mean","native"),
         ("turn","native"),("reverse","native"),("random","native"),("z8_grid","native"),
         ("mean","permute"),("center","permute")]+[("identity",m) for m in (*MODES[2:],"z8_grid")]


def specifications():
    config = EXP/"configs/z10.json"
    check(digest(config)==CONFIG and digest(Z8/"summary.json")==ANCHOR,"Z10 or Z8 lock")
    lock, prior = read(config),read(Z8/"summary.json")
    check(not prior["preflight"] and digest(Path(z8.__file__))==prior["audit"]
          and digest(Path(z8.cue.__file__))==prior["operator"] and
          all(digest(Z8/f)==sha for f,sha in prior["outputs"].items()),"Z8 audit drift")
    refs = {r["label"]:r["run"] for r in prior["runs"] if r["label"].startswith("Z8-")}
    specs = {}
    for job in lock["jobs"]:
        c = {**lock["common"],**job}
        k,j = c["k"],int(c["label"][-1])
        check(j in (0,1) and c["label"]==f"Z10-{k}-{j}" and c["adapter"]==f"z10_{k}"
              and c["grid_amplify"]==grid.config() and c["parents"]==[refs[f"Z8-{k}-{i}"] for i in (0,1)]
              and c["routes"]==["grid_"+m for m in MODES[4*j:4*j+4]],"wrong deployment")
        specs[c["label"]] = dict(c,parents=c["parents"]+[Path(c["init"]).parent.name])
    check(set(specs)=={f"Z10-{k}-{j}" for k in (16,64) for j in (0,1)},"incomplete design")
    return specs,prior,refs


def job(d,specs):
    check(d.resolve()==ROOT/"runs"/d.name,"unrecognized path")
    card = read(EXP/"results/runs"/(d.name+".json"))
    check(card["status"]=="passed" and card["label"] in specs,"unregistered or repeated Z10")
    c,ledger,info = receipt(d,"eval")
    spec = specs.pop(info["label"])
    check(all(c[key]==v for key,v in spec.items()) and card["working_tree_hash"]==c["source_hash"]
          and card["parent_run_ids"]==c["parents"] and c["init_sha256"]==z8.w2.A2
          and c["manifests"]=={str(ROOT/"manifests"/(p+".jsonl")):k1.rs.LOCKS[p] for p in k1.DEVS},
          "Z10 protocol")
    grid.validate(c)
    src = Path(c["source_dir"])
    snapshot = read(src/"sha256.json")
    for m in ("grid_amplify","coordinate_edit","coordinate_probe_heads","learn","worker","host","routes"):
        key = f"lt/{m}.py"
        check(snapshot[key]==digest(src/key),"source archive")
        if m in ("grid_amplify","coordinate_edit","coordinate_probe_heads"):
            check(snapshot[key]==digest(EXP/key),"operator drift")
    return c,ledger,info


def layout(t,base,mode):
    (reference,old),positions = base
    ref,q = t["slots"]
    info = q["meta"]["grid_amplify"]
    check(ref==reference and positions==t["positions"] and info["mode"]==mode and
          info["original"]==old["feature_sha256"] and
          q=={**old,"feature_sha256":q["feature_sha256"],"meta":{**old["meta"],"grid_amplify":info}},
          "support, M-RoPE, selected indices or original features")
    return info,q["feature_sha256"]


def collect(paths):
    specs,prior,refs = specifications()
    panels,base,_,old_edits,old,meta = z8.collect([ROOT/"runs"/d for d in refs.values()])
    check(meta["runs"]==prior["runs"] and meta["endpoints"]==prior["endpoints"],"Z8 replay")
    anchors = {r["record"]["protocol"]["k"]:r["record"]["protocol"] for r in prior["runs"]
               if r["label"].startswith("A2-")}
    pred = {(k,"z8_grid"):old[k,"grid"] for k in anchors}
    z8_dose = {(k,v):np.asarray(info["measurements"])[:,6:8]
               for (k,v,m),(info,_) in old_edits.items() if m=="grid"}
    check(len(z8_dose)==768,"grid dose coverage")
    edits = {}
    tok = Tokenizer.from_file(str(k1.fo.TOKENIZER))
    for d in paths:
        c,ledger,info = job(d,specs)
        k = c["k"]
        run = run_predictions(d,panels,1,{c["adapter"]+"/"+s for s in c["routes"]},defaultdict(dict),
                              defaultdict(lambda:defaultdict(dict)),meta["files"])
        check(all(ledger[f]["sha256"]==v for f,v in run["hashes"].items()) and
              run["protocol"]==anchors[k] and run["batches"]==[4],"A2 environment or input drift")
        meta["runs"].append(dict(**info,record=run))
        for route in c["routes"]:
            pred[k,route.removeprefix("grid_")] = {}
        with gzip.open(d/"layouts.jsonl.gz") as layouts, (d/"pred.jsonl").open("rb") as stream:
            for r in sum(panels.values(),[]):
                vid = r["view_id"]
                for route in c["routes"]:
                    mode = route.removeprefix("grid_")
                    t = k1.rs.parse(next(layouts))
                    edits[k,vid,mode] = layout(t,base[k,vid],mode)
                    for field,pos in zip(FIELDS,t["positions"],strict=True):
                        p = k1.rs.parse(next(stream))
                        qid = r["questions"][field]["question_id"]
                        check((p["question_id"],p["route"],p["layout_id"])==(qid,route,t["id"])
                              and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
                              and p["length"]==old[k,"a2"][qid]["length"],"request drift")
                        pred[k,mode][qid] = p
            check(not layouts.read() and not stream.read(),"extra records")
        print(info["label"],"passed",flush=True)
    meta["z8_endpoints"] = meta.pop("endpoints")
    meta["endpoints"] = []
    if paths:
        check(not specs and len(edits)==6144,"incomplete deployment")
        def first(arm):
            return {q:(p["first_id"],p["logits"]) for q,p in arm.items()}
        for k in anchors:
            diff = z4.px.compare(first(old[k,"a2"]),first(pred[k,"identity"]))
            check(diff["n"]==1536 and diff["first_changed"]==diff["logits_changed"]==0,"A2 mismatch")
            meta["endpoints"].append(dict(k=k,**diff))
    return panels,base,z8_dose,edits,pred,meta


def coordinates(idx,mode):
    """Reconstruct donor assignment without calling the operator."""
    n = len(idx)
    check(mode in MODES and n in (16,64) and idx.dtype==torch.long and idx.ndim==1
          and (idx.diff()>0).all() and 0<=idx[0]<=idx[-1]<256,"grid coordinates")
    xy = (torch.stack((idx%16,idx//16),1).double()+.5)/8-1
    if mode=="permute":
        cycle = np.random.default_rng(20261228+n).permutation(n).tolist()
        mapping = dict(zip(cycle,cycle[1:]+cycle[:1],strict=True))
        return xy[[mapping[i] for i in range(n)]]
    if mode=="turn":
        return xy@xy.new_tensor([[0,1],[-1,0]])
    if mode=="mean":
        return xy.sum(0).expand_as(xy)/n
    if mode=="center":
        return xy-xy.sum(0)/n
    return xy*{"identity":0,"native":1,"reverse":-1,"random":1}[mode]


def expected(z,idx,mode):
    """Independent QR and half-angle construction. Probe residuals are FP64 here."""
    w,_,s,basis,noise = z4.axes()
    chord = float(torch.sqrt(s.square().sum())*.5)
    xy = coordinates(idx,mode)
    n = z4.length(z.double())
    u = z.double()/n
    keep = (u@basis)@basis.T
    residual = u-keep
    radius = z4.length(residual)
    unit = residual/radius
    v = xy@(noise if mode=="random" else s).T
    ker = v-(v@basis)@basis.T
    tangent = ker-(ker*unit).sum(1,keepdim=True)*unit
    active = z4.length(tangent)>1e-12
    theta = 2*torch.asin(active.double()*chord/(2*radius))
    delta = (theta.cos()-1)*residual+theta.sin()*radius*z4.unit(tangent)
    check((delta@w).abs().max()<1e-10 and (z4.length(u+delta)-1).abs().max()<1e-10
          and (z4.length(delta)-active.double()*chord).abs().max()<1e-10,"ideal rotation")
    out = ((u+delta)*n).bfloat16()
    actual = z4.unit(out.double())-u
    m = torch.cat((xy,z4.length(delta),z4.length(actual),z4.length(out.double())/n-1,actual@w),1)
    return out,m.numpy(),actual,chord


def verify(z,idx,mode,record=None):
    if record is None:
        observed,info = grid.edit(z,idx,mode)
        sha = k1.rs.signature(observed)
    else:
        info,sha = record
    out,m,delta,chord = expected(z,idx,mode)
    obs = np.asarray(info["measurements"])
    held = int((m[:,2]==0).sum())
    check(info["mode"]==mode and info["original"]==k1.rs.signature(z)
          and abs(info["chord"]-chord)<1e-10 and sha==k1.rs.signature(out)
          and info["held"]==held and obs.shape==m.shape==(len(idx),7)
          and np.isfinite(obs).all() and np.array_equal(obs[:,:2],m[:,:2])
          and np.abs(m-obs).max()<1e-9 and np.abs(obs[:,4]).max()<.005,
          "wrong Z10 edit, feature hash or BF16 dose")
    return delta,dict(held=held,chord=chord,ideal=obs[:,2].mean(),actual=obs[:,3].mean(),
                      max_chord_error=np.abs(obs[:,2]-obs[:,3]).max(),
                      max_abs_norm=np.abs(obs[:,4]).max(),max_abs_probe=np.abs(obs[:,5:]).max(),
                      max_replay_error=np.abs(m-obs).max(),
                      mean_shift=delta.mean(0).norm().item())


def geometry(idx):
    xy = coordinates(idx,"native")
    perm = coordinates(idx,"permute")
    check(torch.equal(perm.mean(0),xy.mean(0)) and torch.all((xy!=perm).any(1)),"donor grid")
    x,y = xy.mean(0).tolist()
    return dict(x=x,y=y,mean_length=float(np.hypot(x,y)),
                quadrant=z8.Q[2*int(y>0)+int(x>0)] if x and y else None,
                same_quadrant=float(((xy*perm)>0).all(1).double().mean()),
                donor_cosine=float((z4.unit(xy)*z4.unit(perm)).sum(1).mean()))


@torch.no_grad()
def doses(panels,base,z8_dose,edits):
    geometries,measured = {},[]
    for panel,rows in panels.items():
        for r in rows:
            vid = r["view_id"]
            whole = k1.rs.cached(ROOT,vid,r["image_sha256"])
            for k in (16,64):
                q = base[k,vid][0][-1]
                idx = torch.tensor(q["idx"])
                z = whole[idx]
                check(k1.rs.signature(z)==q["feature_sha256"],"A2 merger")
                geo = geometries[k,vid] = geometry(idx)
                old = z8_dose[k,vid]
                native = None
                for m in ("native",*(name for name in MODES if name!="native")):
                    record = edits[k,vid,m] if edits else None
                    change,stats = verify(z,idx,m,record)
                    if m=="native":
                        native = change
                    active = (z4.length(change)>1e-12).flatten()
                    cos = (z4.unit(change)*z4.unit(native)).sum(1)
                    measured.append(dict(k=k,panel=panel,view=vid,product=r["category"],mode=m,
                                         visibility=r["visibility"],truth=z8.truth(r),**geo,**stats,
                                         z8_ideal=old[:,0].mean(),z8_actual=old[:,1].mean(),
                                         native_cosine=float(cos[active].mean()) if active.any() else None,
                                         mean_gap=float((change-native).mean(0).norm())))
    return measured,geometries


def metrics(row,pred,geo):
    """The native grid centroid is computed before editing. It is not an anomaly label."""
    m = k1.metrics(row,pred)
    loc = row["questions"]["loc"]
    p = pred[loc["question_id"]]
    scores = dict(zip(p["option_order"],p["logits"],strict=True))
    scores.pop(z8.NONE)
    top = max(scores.values())
    m["loc_tied"] = list(scores.values()).count(top)>1
    if row["visibility"]=="visible":
        m["joint_strict"] = m["type_strict"] and m["loc_strict"]
    q = geo["quadrant"]
    if q is not None:
        m["follow_mean"] = loc["option_ids"].get(p["pred"])==q
        m["follow_mean_strict"] = scores[q]==top and not m["loc_tied"]
        m["mean_margin"] = scores[q]-max(v for key,v in scores.items() if key!=q)
    return m


def subsets(r,geo):
    yield from k1.slices(r)
    if r["visibility"]=="visible":
        if geo["quadrant"] is None:
            yield "mean_axis_tie"
        else:
            yield "mean_right" if geo["quadrant"]==z8.truth(r) else "mean_wrong"
    else:
        yield "negative"


def paired(info,part,names,x,draws,seed):
    arms = (*MODES,"z8_grid")
    for cluster,key in (("group","group_id"),("product","category")):
        labels = [r[key] for r in part]
        for result in z8.estimates(dict(info,cluster=cluster),names,arms,PAIRS,labels,x,draws,seed):
            result["products"] = len({r["category"] for r in part})
            yield result


def performance(panels,pred,geometries,draws,seed):
    groups = {**panels,"pooled":sum(panels.values(),[])}
    effects = []
    for k in (16,64):
        data = {r["view_id"]:[metrics(r,pred[k,m],geometries[k,r["view_id"]])
                             for m in (*MODES,"z8_grid")] for r in groups["pooled"]}
        for panel,rows in groups.items():
            cuts = defaultdict(list)
            for r in rows:
                for key in subsets(r,geometries[k,r["view_id"]]):
                    cuts[key].append(r)
            for subset,part in cuts.items():
                values = [data[r["view_id"]] for r in part]
                names = sorted(set.intersection(*(set(v[0]) for v in values)))
                x = np.array([[[m[n] for m in v] for n in names] for v in values],float)
                effects.extend(paired(dict(k=k,panel=panel,subset=subset),part,names,x,draws,seed))
    return effects


def run(paths,out,draws=2000,seed=20261228):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not out.exists() and draws>0 and seed>=0
          and len(paths) in (0,4),"CPU only, new folder, positive draws, 0/4 runs")
    panels,base,z8_dose,edits,pred,meta = collect(paths)
    measured,geometries = doses(panels,base,z8_dose,edits)
    check(len(measured)==6144 and len(geometries)==768,"dose coverage")
    tables = dict(doses=measured)
    if paths:
        tables["effects"] = performance(panels,pred,geometries,draws,seed)
    meta.update(preflight=not paths,panel=dict(groups=384,names=list(panels),shot=1),modes=MODES,
                bootstrap=draws if paths else 0,seed=seed,cluster=["group","product"],
                command=[sys.executable,*sys.argv],z8_summary=str(Z8/"summary.json"),
                z8_sha256=ANCHOR,config=CONFIG,head=grid.config(),
                audit=digest(Path(__file__)),operator=digest(Path(grid.__file__)))
    k1.save(out,tables,meta)
    print("passed",out,digest(out/"summary.json"),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs",nargs=4,type=Path)
    mode.add_argument("--preflight",action="store_true",help="registered Z8 parents and CPU edits only")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    args = p.parse_args()
    run(args.runs or [],args.out,args.bootstrap,args.seed)


if __name__=="__main__":
    main()
