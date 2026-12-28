"""Z11: out-of-fold prediction of whole-minus-tile directions on Z7 training supports."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import context_field as field
from .control_score import read,digest
from .score_io import check

ROOT=Path(os.environ["LT_ROOT"])
Z7=ROOT/"scores/context-field-fc6767f2-a311-486d-ad20-649ad2c7cfd1"
SOURCE="7f1ea508063124943162e86b87089a582cacf4d2ab1d49c6172bc0271e2bfb25"
PLAN="9e1af77c893bfa364bc4b3e2b62e5cf1e6e80eff5f06d721d37a2c13173ae741"
VERSION="z11-residual-1"
SEED=20261228
NAMES=("image","block","cell")
FOLDS=("product","camera","joint")
RUN="20261228T034217Z-gpu41-b7ac86abb0424049878d745da2b3757e"


def replay():
    """Use only the committed list of normal support IDs and their two caches."""
    from . import tile_views as tv
    meta=read(Z7/"summary.json")
    card=Path(__file__).resolve().parents[1]/"results/runs"/(RUN+".json")
    reg=read(card)
    check(digest(Z7/"summary.json")==SOURCE and meta["run"]["run"]==RUN and
          reg["status"]=="passed" and reg["label"]=="Z7-cache" and meta["manifest"]==field.SHA and
          digest(card)==meta["run"]["registration"] and digest(Path(field.__file__))==meta["source"]
          and meta["selected"]==field.SELECTED_SHA and
          digest(ROOT/"runs"/RUN/"evidence.json")==meta["run"]["evidence"]==reg["evidence"][0]["sha256"]
          and digest(Z7/"x.pt")==meta["outputs"]["x.pt"],"Z7 provenance")
    entries=meta["inputs"]
    tags=[(r["product"],r["camera"]) for r in entries]
    products=sorted({p for p,c in tags})
    check(len(products)==24 and tags==[(p,c) for p in products for c in field.CAMERAS]
          and len(entries)==len({r["support"] for r in entries})==120 and
          len({r["group"] for r in entries})==24,"Z7 identity grid")
    tile=torch.empty((120,256,3584),dtype=torch.bfloat16)
    d=torch.empty_like(tile,dtype=torch.float32)
    for i,entry in enumerate(entries):
        sid=entry["support"]
        check(entry["group"].startswith(entry["product"]+"/OK/") and sid.startswith(entry["group"]+"/")
              and "_OK_"+entry["camera"]+"_" in sid,"unexpected training support")
        for name in ("whole","tile"):
            key=tv.cache_key(sid,entry["sha256"],name)
            h=tv._ident(key)
            base=ROOT/"cache/vision-448"
            path=(base if name=="whole" else base/tv.VERSION)/(h+".pt")
            check(h==entry[name+"_key"],"unlocked cache")
            item=tv._read(path,key,h)
            z=item["data"]["z"]
            check(field.signature(z)==entry[name+"_z"],"cache identity")
            if name=="whole":
                y=field.unit(z)
            else:
                check(item["rgb_sha256"]==item["native_rgb_sha256"]==entry["rgb"],"RGB mismatch")
                tile[i]=z
                d[i]=y-field.unit(z)
    return tags,tile,d,torch.load(Z7/"x.pt",weights_only=True,map_location="cpu")["template"]


def folds(kind):
    """Each test set consists of disjoint products, cameras, or their intersection."""
    check(kind in FOLDS,"unknown folds")
    p,c=np.divmod(np.arange(120),5)
    a,b=(24,1) if kind=="product" else ((1,5) if kind=="camera" else (4,5))
    for i in range(a):
        for j in range(b):
            test=(p%a==i)&(c%b==j)
            train=~test if min(a,b)==1 else (p%a!=i)&(c%b!=j)
            yield np.flatnonzero(train).tolist(),np.flatnonzero(test).tolist()


def block_index(device):
    i=torch.arange(256,device=device)
    return i//128*2+i%16//8


def parts(x):
    """Spatially orthogonal image, centered block and within-block means/residuals."""
    n,l,d=x.shape
    check(l==256,"16 by 16 grid")
    mean=x.mean(1,keepdim=True)
    b=x.reshape(n,2,8,2,8,d).mean((2,4)).reshape(n,4,d)
    return mean,b-mean,x-b[:,block_index(x.device)]


def merge(v):
    g,b,l=v
    return g+b[:,block_index(l.device)]+l


def projection(width,rank=128):
    gen=torch.Generator(device="cpu").manual_seed(SEED)
    return (torch.randint(2,(width,rank),generator=gen).float()*2-1)/math.sqrt(rank)


def layer(x,d,index,project=None):
    x=x[index]
    d=d[index]
    x0=x.mean(0,keepdim=True)
    x.sub_(x0)
    d.sub_(d.mean(0,keepdim=True))
    x,d=x.flatten(0,1),d.flatten(0,1)
    xx=torch.linalg.vector_norm(x).square()
    alpha=torch.sum(x*d)/xx.clamp_min(1e-12)
    d.add_(x,alpha=-alpha.item())
    if project is None:
        gram=x@x.T
        left=x.T.contiguous()
        rhs=d
    else:
        sketch=x@project
        gram=sketch.T@sketch
        rhs=sketch.T@d
        left=project
    penalty=(.25*gram.diagonal().mean()).clamp_min(1e-8)
    gram.diagonal().add_(penalty)
    right=torch.linalg.solve(gram.double(),rhs.double()).float()
    check(torch.isfinite(right).all() and torch.isfinite(alpha),"ridge failed")
    return dict(x0=x0,alpha=alpha,left=left,right=right,penalty=penalty)


def fit(xs,ds,index,project):
    """Only these training indices contribute to any fitted parameter or intercept."""
    check(len(index)>0 and len(set(index))==len(index),"fit indices")
    layers=[layer(x,d,index,project if i==2 else None) for i,(x,d) in enumerate(zip(xs,ds,strict=True))]
    base=merge([d[index].mean(0,keepdim=True) for d in ds])
    return dict(version=VERSION,base=base,layers=layers)


def components(x,state):
    check(state["version"]==VERSION,"model version")
    scalar=[]
    ridge=[]
    for value,w in zip(parts(x),state["layers"],strict=True):
        z=value-w["x0"]
        p=z*w["alpha"]
        scalar.append(p)
        ridge.append(p+(z@w["left"])@w["right"])
    return scalar,ridge


def expand(x,i):
    if i==0:
        return x.expand(-1,256,-1)
    if i==1:
        return x[:,block_index(x.device)]
    return x


def changes(x,state):
    """No test targets here. Wrong-image controls rotate only held-out inputs in this fold."""
    scalar,ridge=components(x,state)
    yield "tile",None
    yield "template",0.
    for i,name in enumerate(NAMES):
        yield "only_"+name,expand(scalar[i],i)
    s=merge(scalar)
    for i,name in enumerate(NAMES):
        yield "ridge_"+name,s+expand(ridge[i]-scalar[i],i)
    for key,delta in (("scalar",s),("ridge",merge(ridge))):
        yield key,delta
        yield key+"_swap",delta.roll(1,0)
        yield key+"_misplace",delta[:,torch.arange(256,device=x.device)^68]


def edit(x,n,d):
    return (F.normalize(x+d,dim=-1)*n).to(torch.bfloat16)


def matched(x,n,base,delta):
    goal=F.normalize(x+base+delta,dim=-1)
    cos=(x*goal).sum(-1,keepdim=True)
    sin=torch.linalg.vector_norm(goal-cos*x,dim=-1,keepdim=True)
    direction=base-(x*base).sum(-1,keepdim=True)*x
    check(torch.all(direction.norm(dim=-1)>1e-7),"no angular control")
    return (n*(x*cos+sin*F.normalize(direction,dim=-1))).to(torch.bfloat16)


@torch.no_grad()
def correct(tile,state,mode):
    """One held-out product's BF16 merger grid. No target, donor, text or label."""
    check(tile.dtype==torch.bfloat16 and tile.ndim==2 and len(tile)==256,"one native grid")
    n=tile.float().norm(dim=1,keepdim=True)[None]
    check(torch.isfinite(n).all() and n.min()>0,"invalid tile")
    x=tile.float()[None]/n
    if mode=="tile":
        return tile
    base=state["base"]
    if mode=="template":
        return edit(x,n,base)[0]
    check(mode in ("scalar","ridge","scalar_angle","ridge_angle","scalar_misplace","ridge_misplace"),
          "unknown recovery")
    local=parts(x)
    shifts=[]
    for value,w in zip(local,state["layers"],strict=True):
        z=value-w["x0"]
        y=w["alpha"]*z
        if mode.startswith("ridge"):
            y=y+(z@w["left"])@w["right"]
        shifts.append(y)
    delta=merge(shifts)
    if mode.endswith("_angle"):
        return matched(x,n,base,delta)[0]
    if mode.endswith("_misplace"):
        delta=delta[:,torch.arange(256,device=x.device)^68]
    return edit(x,n,base+delta)[0]


def sq(x):
    return x.square().sum(-1).mean(-1)


def dot(x,y):
    return (x*y).sum(-1)


def angle(x,y):
    return torch.rad2deg(torch.acos(dot(x,y).clamp(-1,1))).mean(1)


def scores(x,n,target,base,edited,raw=None):
    """Angular and mean errors are measured after the actual BF16 round-trip."""
    z=edited.float()
    y=F.normalize(z,dim=-1)
    e=y-target
    means=e.mean(1,keepdim=True)
    diff=target-x-base
    t=F.normalize(x+base,dim=-1)
    out=dict(cos=dot(y,target).mean(1),angle=angle(y,target),dose=angle(x,y),
             norm_rel=(z.norm(dim=-1)/n.squeeze(-1)-1).abs().mean(1),
             norm_max=(z.norm(dim=-1)/n.squeeze(-1)-1).abs().amax(1),
             mean_sq=sq(means),centered_sq=sq(e-means),target_sq=sq(diff))
    if raw is not None:
        r=x+raw-target
        radial=dot(r,t).square().mean(-1)
        err=sq(r)
        out.update(raw_sq=err,radial_sq=radial,tangent_sq=err-radial,
                   raw_norm=raw.norm(dim=-1).mean(1),
                   dir_cos=F.cosine_similarity(raw,target-x,dim=-1).mean(1))
    return out


def assess(tile,target_diff,state):
    n=tile.float().norm(dim=-1,keepdim=True)
    x=tile.float()/n
    target=F.normalize(x+target_diff,dim=-1)
    base=state["base"]
    for name,delta in changes(x,state):
        raw=(base+delta).expand_as(x) if delta is not None else torch.zeros_like(x)
        actual=edit(x,n,raw) if name!="tile" else tile
        yield name,scores(x,n,target,base,actual,raw)
        if name in ("scalar","ridge"):
            yield name+"_angle",scores(x,n,target,base,matched(x,n,base,delta))


def normalized(z):
    return F.normalize(z.float(),dim=-1)


def trace_pack(tile,d,templates,tags,dest):
    xs=parts(normalized(tile))
    ds=parts(d)
    P=projection(tile.shape[-1])
    manifest,records,estimates=[],[],[]
    for kind in FOLDS:
        for idx,(train,test) in enumerate(folds(kind)):
            state=fit(xs,ds,train,P)
            item=dict(kind=kind,index=idx,train=train,test=test)
            if kind=="product":
                p=tags[test[0]][0]
                error=(templates[p]-state["base"][0]).abs().max().item()
                check(error<1e-6,"training-fold template discrepancy")
                file=dest/f"product-{idx:02}.pt"
                with file.open("xb") as f:
                    torch.save(state,f)
                item.update(max_error=error,product=p,file=file.name,sha256=digest(file))
                check(sum(t.stat().st_size for t in dest.iterdir())<1800*2**20,"output growth")
            manifest.append(item)
            estimates.append(dict(kind=kind,index=idx,n=len(train),**{
                f"{n}_{key}":w[key].item() for n,w in zip(NAMES,state["layers"]) for key in ("alpha","penalty")}))
            for mode,obs in assess(tile[test],d[test],state):
                check(all(torch.isfinite(v).all() for v in obs.values()),"nonfinite metrics")
                for j,i in enumerate(test):
                    p,c=tags[i]
                    records.append(dict(kind=kind,index=idx,mode=mode,product=p,camera=c,
                                        **{k:v[j].item() for k,v in obs.items()}))
            print(kind,idx,round(time.monotonic()-START,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    return manifest,records,estimates


def summaries(data):
    totals,pairs,bycam,byproduct=[],[],[],[]
    for kind in FOLDS:
        subset=[r for r in data if r["kind"]==kind]
        products=sorted({r["product"] for r in subset})
        tags=[(p,c) for p in products for c in field.CAMERAS]
        check(len(tags)==120,"product-camera grid")
        groups={}
        for r in subset:
            key=r["product"],r["camera"]
            m=groups.setdefault(r["mode"],{})
            check(key not in m,"repeat prediction")
            m[key]=r
        arrays={}
        for mode,group in groups.items():
            check(set(group)==set(tags),"incomplete held-out predictions")
            entry={key:np.array([group[k][key] for k in tags],float).reshape(24,5)
                   for key in next(iter(group.values())) if key not in ("kind","mode","index","product","camera")}
            arrays[mode]=entry
        def mean(key,mode):
            return arrays[mode][key].mean()
        for mode,entry in arrays.items():
            m={k:z.mean() for k,z in entry.items()}
            for key in ("raw_sq","radial_sq","tangent_sq","mean_sq","centered_sq"):
                if key in m:
                    m["r2_"+key]=1-m[key]/mean(key,"template")
            totals.append(dict(kind=kind,mode=mode,**m))
            if mode in ("template","tile"):
                continue
            references=["template"]
            if mode in ("scalar","ridge"):
                references.extend(mode+"_"+s for s in ("swap","misplace","angle"))
            if mode.startswith("ridge"):
                references.append("scalar")
            for ref in references:
                chg=entry["cos"]-arrays[ref]["cos"]
                products_delta=chg.mean(1)
                cameras_delta=chg.mean(0)
                g=np.random.default_rng(SEED)
                lo,hi=np.percentile(g.choice(products_delta,(2000,24)).mean(1),[2.5,97.5])
                head=dict(kind=kind,mode=mode,reference=ref)
                pairs.append(dict(**head,delta=chg.mean(),lo=lo,hi=hi,up=int((chg>0).sum()),
                                  pos_products=int((products_delta>0).sum()),pos_cameras=int((cameras_delta>0).sum()),
                                  min_product=products_delta.min(),min_camera=cameras_delta.min()))
                bycam.extend(dict(**head,camera=c,delta=z) for c,z in zip(field.CAMERAS,cameras_delta))
                byproduct.extend(dict(**head,product=p,delta=z) for p,z in zip(products,products_delta))
    return dict(totals=totals,pairs=pairs,cameras=bycam,products=byproduct)


def export(out,name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    path=out/(name+".csv")
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path.name,digest(path)


@torch.inference_mode()
def main():
    global START
    START=time.monotonic()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    path=cli.parse_args().out
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(16,20))
          and torch.get_num_threads()<=2 and path.parent.resolve()==ROOT/"scores"
          and path.name.startswith("context-residual-") and not path.exists(),"CPU or new directory required")
    plan=Path(__file__).resolve().parents[1]/"records/CONTEXT-RESIDUAL.md"
    raw=plan.read_bytes().split(b"\n## CPU",1)[0]
    check(sha256(raw).hexdigest()==PLAN,"protocol drift")
    path.mkdir()
    (path/"plan.md").write_bytes(raw)
    tags,tile,d,templates=replay()
    print("verified cache",round(time.monotonic()-START,2),flush=True)
    manifests,data,coefs=trace_pack(tile,d,templates,tags,path)
    tables=dict(folds=coefs,observations=data,**summaries(data))
    outputs=dict(export(path,name,rows) for name,rows in tables.items())
    modules=("context_residual","context_field","tile_views","pixel_mirror","control_score","score_io",
             "host","resolution","locks")
    meta=dict(version=VERSION,plan=PLAN,tags=tags,source_package=str(Z7),source_summary=SOURCE,
              source={m:digest(Path(__file__).with_name(m+".py")) for m in modules},run=RUN,
              seed=SEED,split=manifests,outputs=outputs,torch=torch.__version__,numpy=np.__version__,
              seconds=time.monotonic()-START,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              command=[sys.executable,"-B","-m","lt.context_residual",*sys.argv[1:]])
    with (path/"summary.json").open("x") as f:
        json.dump(meta,f,indent=2,allow_nan=False)
    print(path,digest(path/"summary.json"),meta["seconds"],flush=True)


if __name__=="__main__":
    main()

