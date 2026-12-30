"""N6. Fixed corners before and after Qwen's first global vision block.

The only roles of a defect mask are to define a non-contact subset and a
separate position-matched sensitivity check. It never reaches the network.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from .cohort import view_key
from .config import EXP,QWEN_DIR,digest
from .features import TAPS
from .inc_account import table
from .inc_context import context_rows
from .inc_direct import at,summarize
from .inc_natural import obtain
from .inc_search import signal
from .inc_stats import bootstrap
from .runlog import write_json

LAYER=(7,8,16,24)
NAMES=tuple("h"+str(z) for z in LAYER)+("g16",)
METRICS=tuple(f"{k}_{agg}" for k in NAMES for agg in ("mean","top4"))
SCORES=("m28","f28","mfull","ffull","m88","f88","g16","contrast")
KEYS=METRICS+SCORES
Y,X=np.indices((24,24))
WINDOW=((Y//4)*6+(X//4)).ravel()
CORNERS=np.isin(WINDOW,(0,5,30,35))
QUADS=np.eye(36,dtype=bool)[WINDOW].reshape(24,24,36)


def guarded(coverage):
    mask=np.asarray(coverage,dtype=float)
    assert mask.shape==(24,24) and np.isfinite(mask).all() and np.all(mask>=0) and mask.max()>0
    raw=mask>0
    big=np.lib.stride_tricks.sliding_window_view(np.pad(raw,1),(3,3)).any(axis=(2,3))
    used=QUADS[big].any(axis=0)
    safe=~used[WINDOW]
    assert not (safe.reshape(24,24)&raw).any()
    return safe,raw.ravel()


def features(path,expected,z,role,items,by,manifest):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==expected
    feat=torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
    view=z["view_"+role]
    assert feat["view_id"]==view and feat["support"]==z["support"]
    assert feat["support_view_id"]==by[z["pair_id"]]["support"][z["support"]]
    assert feat["manifest"]==manifest and feat["image"]==items[view]["image_sha256"]
    assert tuple(feat["taps"])==TAPS
    g=at(signal(feat,"g16"))
    v,_,pos=summarize(g,4)
    assert v==z["scores"]["g16"][int(role=="n")]
    core=context_rows("core12",feat,None).tolist()
    stacked=np.stack([at(feat["dev"][TAPS.index(k)]) for k in LAYER]+[g])
    assert stacked.shape==(len(NAMES),576) and np.isfinite(stacked).all()
    return stacked,dict(core=core,g4=pos.tolist(),core_n=int(CORNERS[core].sum()),g4_n=int(CORNERS[pos].sum()))


def describe(arr,sel):
    values=arr[...,sel]
    assert values.shape[-2]==len(NAMES) and values.shape[-1]>=4
    return np.stack([values.mean(-1),np.partition(values,-4,axis=-1)[...,-4:].mean(-1)],axis=-1).reshape(*arr.shape[:-2],-1)


def match(visible,normals,region):
    positive=describe(visible,region)
    negative=describe(normals,region)
    diff=positive-negative
    return positive,negative.mean(0),(.5+.5*np.sign(diff)).mean(0)


def collect(rows,root,proof):
    data=root/"dataset/data"
    by={z["pair_id"]:z for z in map(json.loads,(data/"pairs.jsonl").open())}
    items={z["view_id"]:z for z in map(json.loads,(data/"items.jsonl").open())}
    manifest=proof[str(data/"MANIFEST.sha256")]
    hashes={}
    for s,folder in (("R1","direct"),("R2","direct2")):
        meta=root/"summary"/folder/"audit.json"
        proof[str(meta)]=digest(meta)
        info=json.loads(meta.read_bytes())
        assert info["support"]==s and info["manifest"]==manifest
        hashes.update(info["hashes"])
    groups=defaultdict(list)
    for z in rows:
        groups[z["support"],z["product"],z["camera"]].append(z)
    assert len(groups)==180 and CORNERS.sum()==64
    for (s,p,c),block in sorted(groups.items()):
        block.sort(key=lambda z:z["pair_id"])
        loc=root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"
        packed=[]
        for z in block:
            current=[]
            for role in "vn":
                path=loc/(view_key(z["view_"+role])+".pt")
                current.append(features(path,hashes.pop(str(path)),z,role,items,by,manifest))
            packed.append(current)
        normals=np.stack([t[1][0] for t in packed])
        standard=np.array([[z["scores"][k][1] for k in SCORES] for z in block])
        for z,((visible,vi),(normal,ni)) in zip(block,packed,strict=True):
            safe,raw=guarded(items[z["view_v"]]["coverage"])
            vals=np.asarray([z["scores"][k][0] for k in SCORES])
            wins=(.5+.5*np.sign(vals-standard)).mean(0)
            for region,sel in (("corner",CORNERS),("clear_windows",safe)):
                if not sel.any():
                    assert region=="clear_windows"
                    continue
                pos,neg,hit=match(visible,normals,sel)
                result={k:z[k] for k in ("support","product","camera","pair_id","code","bin","batch")}
                result.update(region=region,selected=int(sel.sum()),controls=len(normals),
                              marked=int(raw[CORNERS].sum()),clear=int(safe[CORNERS].all()))
                for side,d in (("v",vi),("n",ni)):
                    for k,value in d.items():
                        result[side+"_"+k]=value
                for k,a,b,h in zip(METRICS,pos,neg,hit,strict=True):
                    result["v_"+k],result["mean_n_"+k],result["auc_"+k]=a,b,h
                for k,h in zip(SCORES,wins,strict=True):
                    result["auc_"+k]=h
                yield result
    assert not hashes


def include(z,subset):
    if subset=="all":
        return True
    if z["region"]=="corner" and not z["clear"]:
        return False
    return {"clear":True,"tiny":z["bin"]=="tiny","no_qs":z["code"]!="QS",
            "no_phone":z["product"]!="phone_battery"}[subset]


def analyze(cases):
    main,product,camera=[],[],[]
    mapping=defaultdict(list)
    for z in cases:
        mapping[z["support"],z["region"],z["product"],z["camera"]].append(z)
    products=sorted({key[2] for key in mapping})
    assert len(products)==18
    fields=["auc_"+k for k in KEYS]+["selected","v_core_n","n_core_n","v_g4_n","n_g4_n"]
    draws=bootstrap(18,4000,42)
    for s in ("R1","R2"):
        for region in ("corner","clear_windows"):
            for subset in ("all","clear","no_phone","tiny","no_qs"):
                if subset=="clear" and region!="corner":
                    continue
                key=dict(support=s,region=region,subset=subset)
                values=[]
                for (support,part,p,c),block in sorted(mapping.items()):
                    if (s,region)!=(support,part):
                        continue
                    valid=[z for z in block if include(z,subset)]
                    if not valid:
                        continue
                    source=mapping[s,"corner",p,c]
                    assert len(source)==valid[0]["controls"]
                    n=len(source)
                    means={k:np.mean([z[k] for z in (source if k.startswith("n_") else valid)]) for k in fields}
                    z=dict(**key,product=p,camera=c,v=len(valid),n=n,crosses=len(valid)*n,**means)
                    camera.append(z)
                    values.append(z)
                assert values
                indices=[[z for z in values if z["product"]==p] for p in products]
                totals=np.array([[sum(z[k] for z in group) for k in fields] for group in indices])
                weights=draws@np.array([len(group) for group in indices])
                sample=(draws@totals)[weights>0]/weights[weights>0,None]
                lo,hi=np.quantile(sample[1:],[.025,.975],axis=0)
                for j,k in enumerate(fields):
                    for i,group in enumerate(indices):
                        if not group:
                            continue
                        product.append(dict(**key,product=products[i],metric=k,cameras=len(group),
                            v=sum(z["v"] for z in group),n=sum(z["n"] for z in group),
                            crosses=sum(z["crosses"] for z in group),value=totals[i,j]/len(group)))
                    main.append(dict(**key,metric=k,cameras=len(values),products=sum(bool(g) for g in indices),
                        v=sum(z["v"] for z in values),n=sum(z["n"] for z in values),
                        crosses=sum(z["crosses"] for z in values),draws=len(sample)-1,
                        value=sample[0,j],lo=lo[j],hi=hi[j]))
    return dict(main=main,product=product,camera=camera)


def run(root,x,out):
    assert not out.exists() and out.parent.is_dir()
    cfg=QWEN_DIR/"config.json"
    vision=json.loads(cfg.read_bytes())["vision_config"]
    assert vision["window_size"]==112 and vision["patch_size"]==14 and vision["spatial_merge_size"]==2
    assert vision["fullatt_block_indexes"]==[7,15,23,31]
    rows,_,proof=obtain(root,x)
    proof[str(cfg)]=digest(cfg)
    cases=list(collect(rows,root,proof))
    assert sum(z["region"]=="corner" for z in cases)==len(rows)
    tables=dict(cases=cases,**analyze(cases))
    out.mkdir()
    for k,v in tables.items():
        table(out/(k+".csv"),v)
    write_json(out/"audit.json",dict(module=digest(__file__),pairs=len(rows)//2,
        command=shlex.join(sys.orig_argv),inputs=proof,cache_files=2*len(rows),
        helpers={n:digest(EXP/"e002"/(n+".py")) for n in ("inc_natural","inc_search","inc_context",
                 "inc_direct","inc_rank","inc_stats","signals","features","qwen","extract","vision")},
        sha={k+".csv":digest(out/(k+".csv")) for k in tables},seed=42,draws=4000,
        notes="Local deviation before first global attention (H7) and after. Fixed corners are windows "
        "0,5,30,35. Clear requires one extra cell around all corners. Clear_windows instead uses every "
        "window with that guard, same positions for all controls of each V. 'all' includes every eligible V. "
        "Raw counts of selectors always refer to corners, even for clear_windows. AUC is V x all N within "
        "camera, half for ties, equal camera weight. s0, timestamp, paired N and mask never enter selectors."))
    print(out,len(cases),len(tables["main"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","x","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.x.resolve(),a.out.resolve())
