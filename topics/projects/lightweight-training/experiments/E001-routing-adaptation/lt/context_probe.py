"""Z6: frozen TW merger features and route-only coordinate heads, no answer data."""
import argparse
from collections import defaultdict
import csv
import gzip
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from . import coordinate_probe as probe, coordinate_probe_replay as replay
from . import tile_audit as z2
from .coordinate_probe_heads import load_head
from .control_score import read, digest, stable
from .locks import ROOT
from .score import bootstrap
from .score_io import check

TRAIN=ROOT/"scores/coordinate-probe-f8f9ee3b-045b-4292-8fa3-01811ec38cd2"
PACKAGE="a8c3d4b379ea47d86195f7448bfffad4972c3844b6a618d16f3ea1b33dc4777a"
TRAIN_SHA="27f5344f7da7c5a9312bc4eede75bb58d50ee12c5e97b5b424e3e0bb22a64e64"
PLAN="568ee6b324a74ffd2343ea1b06f3707cbe03b01de2dfd5a0001ebc6049f2d2ba"
OPERATOR="d43be61ffc433689cc47387cf56f85b1c6968eff4b8868952dc6722019587cd7"
MODES=("identity","aligned","reverse","quadrant","within","mean","spatial","random")
GRID=probe.coordinates(16)


def registered():
    rows,cache,jobs=replay.registered()
    with (replay.AUDIT/"cache.csv").open() as f:
        refs={r["view_id"]:r for r in csv.DictReader(f) if r["role"]=="reference"}
    check(len(refs)==118 and set(refs)=={r["support_view_ids"][0] for r in rows},"Z2 support")
    check(digest(TRAIN/"train.json")==TRAIN_SHA,"training lock")
    training=read(TRAIN/"train.json")
    check(training["source"]==digest(Path(probe.__file__)) and training["manifest"]==probe.SHA
          and training["train"]==digest(TRAIN/"train.jsonl"),"probe provenance")
    with (TRAIN/"train.jsonl").open() as f:
        sample=[z2.rs.parse(line) for line in f]
    groups={s["group"] for s in sample}
    check(len(groups)==768 and groups.isdisjoint({r["group_id"] for r in rows})
          and groups.isdisjoint({r["support_group_ids"][0] for r in rows}),"train overlap")
    check({r["category"]:int(f) for r,f in zip(rows,replay.folds(rows),strict=True)}
          ==training["folds"],"product fold mismatch")
    locks=defaultdict(dict)
    layouts={}
    for run in read(replay.AUDIT/"summary.json")["runs"]:
        if not run["label"].startswith("Z2-TW-"):
            continue
        d=ROOT/"runs"/run["run_id"]
        _,ad,view,routes=z2.job(ROOT,d,False)
        path=d/"layouts.jsonl.gz"
        check(view=="TW" and digest(path)==run["hashes"][path.name],"TW layouts")
        layouts[d.name]=digest(path)
        with gzip.open(path) as stream:
            for r in rows:
                vid=r["view_id"]
                for route in routes:
                    t=z2.rs.parse(next(stream))
                    check(t["view_id"]==vid and t["route"]==route,"layout identity")
                    ref,q=t["slots"]
                    z2.geometry(q,ad,route)
                    stable(locks["reference"],r["support_view_ids"][0],ref,"fixed reference")
                    stable(locks["query"],(vid,route),(q["idx"],q["feature_sha256"],t["positions"]),
                           "adapter inputs or positions")
                    if ad=="e1_map":
                        locks["wide"][vid,route]=q["meta"]["selected_wide"]
            check(not stream.read(),"extra layouts")
    check(len(layouts)==2 and len(locks["wide"])==768,"incomplete TW layouts")
    return rows,cache,refs,training["folds"],locks,dict(jobs=jobs,layouts=layouts,train=TRAIN_SHA,
            package=PACKAGE,audit=replay.SUMMARY,plan=PLAN)


def angle(cosine):
    return torch.rad2deg(torch.acos(cosine.clamp(-1.,1.)))


def vectors(x):
    raw=x.double()
    n=raw.norm(dim=-1)
    check(bool((n>0).all()),"degenerate vector")
    return raw/n[:,None],n


def decode(z,head):
    # Exact input convention of the frozen coordinate probe.
    return normalize(z.float(),dim=-1).double().numpy()@head["weight"]+head["bias"]


def coords(x,y):
    result={}
    for key in ("G","L"):
        grid=GRID[key]
        result[key+"_mse"]=((x-grid)**2).mean(1)
        result[key+"_quad"]=((x*grid)>0).all(1).astype(float)
    result["prefer_G"]=result["L_mse"]-result["G_mse"]
    result["whole_mse"]=((x-y)**2).mean(1)
    return result


def distance(z,base,whole,ref,aligned_angle):
    v,n=vectors(z)
    t,nt=base
    w,nw=whole
    cosine=(v*w).sum(-1)
    support=(v*ref).sum(-1)
    edit_angle=angle((v*t).sum(-1))
    rel=(n/nt-1).abs()
    chord=(v-t).norm(dim=-1)
    gap=(w-t).norm(dim=-1)
    direction=((v-t)*(w-t)).sum(-1)/(chord*gap).clamp_min(1e-12)
    rel_to_target=(v*(n/nw)[:,None]-w).norm(dim=-1)
    out=dict(cos_whole=cosine,cos_ref=support,advantage=cosine-support,
             degrees_whole=angle(cosine),relative_error=rel_to_target,edit_degrees=edit_angle,
             chord=chord,move_cos=direction,norm_error=rel,
             angle_mismatch=(edit_angle-aligned_angle).abs())
    return {k:x.numpy() for k,x in out.items()}


def run_case(row,fold,idx,tile,rw,rt,whole,edit):
    """Only the first three feature arguments and the policy enter edit()."""
    check(tile.shape==rw.shape==rt.shape==whole.shape==(256,3584) and
          all(v.dtype==torch.bfloat16 and v.device.type=="cpu" for v in (tile,rw,rt,whole)),"feature schema")
    before=[z2.rs.signature(x) for x in (tile,rw,rt)]
    variants={m:edit(tile,rw,rt,m) for m in MODES}
    check(before==[z2.rs.signature(x) for x in (tile,rw,rt)] and
          torch.equal(variants["identity"],tile),"mutation or identity")
    base=vectors(tile)
    ref=vectors(rw)[0]
    d=ref-vectors(rt)[0]
    expected=normalize(base[0]+d,dim=-1)
    check(torch.equal((base[1][:,None]*expected).float().bfloat16(),variants["aligned"]),
          "aligned replay")
    aligned_angle=angle((vectors(variants["aligned"])[0]*base[0]).sum(-1))
    target=vectors(whole)
    heads={k:load_head(TRAIN/"coordinate_heads.npz",PACKAGE,fold=f) for k,f in (("held",fold),("all",None))}
    truth={k:decode(whole,h) for k,h in heads.items()}
    summaries=[]
    for mode,z in {**variants,"whole":whole}.items():
        check(z.shape==tile.shape and z.dtype==tile.dtype,"output type")
        obs=distance(z,base,target,ref,aligned_angle)
        for name,head in heads.items():
            obs.update({name+"_"+k:v for k,v in coords(decode(z,head),truth[name]).items()})
        check(all(np.isfinite(v).all() for v in obs.values()),"nonfinite measurement")
        for scope,use in (("TW64",idx),("grid256",slice(None))):
            summ=dict(group=row["group_id"],product=row["category"],state=row["visibility"],fold=fold,
                      view=row["view_id"],reference=row["support_view_ids"][0],scope=scope,mode=mode,
                      signature=z2.rs.signature(z[use]))
            summ.update({k:float(v[use].mean()) for k,v in obs.items()})
            summ.update(max_norm_error=float(obs["norm_error"][use].max()),
                        max_angle_mismatch=float(obs["angle_mismatch"][use].max()))
            summaries.append(summ)
    return summaries


@torch.no_grad()
def collect(edit):
    rows,cache,refs,folds,locks,meta=registered()
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        groups[row["support_view_ids"][0]].append((i,row))
    points=[]
    checks=[]
    for number,(sid,entries) in enumerate(groups.items()):
        r=dict(view_id=sid,image_sha256=entries[0][1]["support_sha256s"][0])
        rw,rt=[replay.features(r,mode,refs[sid]) for mode in ("whole","tile")]
        check(z2.rs.signature(z2.pooled(rw["z"],16))==locks["reference"][sid]["feature_sha256"],"ref geometry")
        for i,row in entries:
            vid=row["view_id"]
            check(row["support_sha256s"][0]==r["image_sha256"],"reference drift")
            t=replay.features(row,"tile",cache[vid])
            idx,sig,_=locks["query"][vid,"wide"]
            check(z2.rs.signature(t["z"][idx])==sig,"TW input")
            check(z2.rs.signature(z2.pooled(t["z"],64))==locks["query"][vid,"pool"][1],"pool input")
            diag=z2.match(t,rw,idx,locks["wide"][vid,"wide"],locks["wide"][vid,"pool"])
            checks.append(dict(view=vid,idx=idx,**diag))
            w=replay.features(row,"whole",cache[vid])
            part=run_case(row,folds[row["category"]],idx,t["z"],rw["z"],rt["z"],w["z"],edit)
            points.extend(dict(panel="dev1" if i<192 else "dev2",**v) for v in part)
        if number%15==0:
            print("references",number+1,"cases",len(checks),flush=True)
    return points,checks,meta


def tables(points,draws,seed):
    """Pair contrasts before resampling. Products carry all queries and repeated references."""
    effects=[]
    products=[]
    keys=list(points[0])[list(points[0]).index("signature")+1:]
    for scope in ("TW64","grid256"):
        sel=[r for r in points if r["scope"]==scope]
        modes=(*MODES,"whole")
        ordered={m:[r for r in sel if r["mode"]==m] for m in modes}
        anchor=ordered["identity"]
        check(len({r["group"] for r in anchor})==len(anchor)==384,"coverage")
        for parts in ordered.values():
            check([r["group"] for r in parts]==[r["group"] for r in anchor],"pair order")
        x=np.array([[[r[k] for k in keys] for r in ordered[m]] for m in modes])
        groups=np.array([r["product"] for r in anchor])
        comp=[("identity",b) for b in modes[1:]]+[(b,"aligned") for b in modes[2:]]
        subsets={"all":np.ones(len(anchor),bool)}
        for field in ("panel","state","product"):
            for v in sorted({r[field] for r in anchor}):
                subsets[field+"="+v]=np.array([r[field]==v for r in anchor])
        for name,mask in subsets.items():
            vals=x[:,mask]
            cat=groups[mask]
            meta=dict(scope=scope,subset=name,n=len(cat),products=len(set(cat)))
            avg=vals.mean(1)
            if name.startswith("product="):
                for m,obs in zip(modes,avg,strict=True):
                    products.append(dict(**meta,mode=m,**dict(zip(keys,obs,strict=True))))
                continue
            dist=bootstrap(vals.transpose(1,0,2).reshape(len(cat),-1),cat,draws,seed)
            check(dist is not None,"insufficient product clusters")
            dist=dist.reshape(-1,len(modes),len(keys))
            for a,b in comp:
                i,j=modes.index(a),modes.index(b)
                diff=vals[j]-vals[i]
                lo,hi=np.percentile(dist[:,j]-dist[:,i],[2.5,97.5],axis=0)
                per_cat=np.array([diff[cat==k].mean(0) for k in sorted(set(cat))])
                for k,key in enumerate(keys):
                    effects.append(dict(**meta,a=a,b=b,metric=key,before=avg[i,k],after=avg[j,k],
                        delta=avg[j,k]-avg[i,k],low=lo[k],high=hi[k],
                        up=int((diff[:,k]>0).sum()),down=int((diff[:,k]<0).sum()),
                        products_up=int((per_cat[:,k]>0).sum()),products_down=int((per_cat[:,k]<0).sum())))
    return effects,products


def main():
    from . import context_transfer as transfer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261228)
    parser.add_argument("--bootstrap",type=int,default=2000)
    args=parser.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and
          args.out.resolve().parent==ROOT/"scores" and args.out.name.startswith("context-probe-")
          and not args.out.exists() and args.bootstrap>0,"CPU, assertions and new output required")
    check(digest(Path(transfer.__file__))==OPERATOR and transfer.MODES==MODES,"Z6 implementation drift")
    points,checks,meta=collect(transfer.edit)
    effects,products=tables(points,args.bootstrap,args.seed)
    files=("context_probe","coordinate_probe","coordinate_probe_heads","coordinate_probe_replay",
           "reference_score","score","pixel_audit","tile_views","tile_audit","context_transfer")
    source={m:digest(z2.EXP/"lt"/(m+".py")) for m in files}
    check(source["context_transfer"]==OPERATOR,"edit source changed")
    meta.update(groups=384,seed=args.seed,bootstrap=args.bootstrap,source=source,command=sys.argv,
                random_seed=601228,operator=OPERATOR,cluster="category",threads=torch.get_num_threads())
    z2.px.save(args.out,dict(by_view=points,geometry=checks,effects=effects,by_product=products),meta)
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
