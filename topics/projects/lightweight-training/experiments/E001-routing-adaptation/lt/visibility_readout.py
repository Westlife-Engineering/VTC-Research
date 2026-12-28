"""N2. Three fixed image-level visibility heads, one normal reference, no routing changes."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

VERSION="visibility-h16-v1"
SEED=20261228
FOLDS=(SEED,42)
SHAPE=("peak","median","p90","peak_contrast","robust_peak","drop","neighbor",
       "concentration","quad_mass","quad_gap")
MATCH=("z_peak","z_aligned","z_rank","rarity","excess","nn_margin","reuse","reciprocal")
HEADS={"peak":SHAPE[:1],"shape":SHAPE,"match":SHAPE+MATCH}
SCORES=("peak","contrast","ratio","shape","match","shift")
PAIRS=(("peak","contrast"),("peak","ratio"),("peak","shape"),("peak","match"),
       ("shape","match"),("shift","match"))


def require(condition,label):
    if not condition:
        raise ValueError(label)


def shape(d):
    """Row-major parent positions. Summaries contain no absolute orientation or product index."""
    d=np.asarray(d,np.float64)
    require(d.shape==(256,) and np.isfinite(d).all(),"256 finite parent deviations")
    s=np.sort(d)
    peak=(s[-1]+s[-2])/2
    med,p90=s[127],s[230]
    mad=max(np.sort(abs(d-med))[127],1.e-4)*1.4826
    w=np.exp(32.*(d-s[-1]))
    w/=w.sum()
    def quads(v):
        return v.reshape(2,8,2,8).transpose(0,2,1,3).reshape(4,64)
    q=np.sort(quads(d).max(1))
    a=np.pad(d.reshape(16,16),1,constant_values=-np.inf)
    close=np.maximum.reduce([a[i:i+16,j:j+16] for i in range(3) for j in range(3)
                             if (i,j)!=(1,1)]).ravel()
    x=[peak,med,p90,peak-p90,(peak-med)/mad,s[-1]-s[-3],np.max(d+close)/2,
       w@w,quads(w).sum(1).max(),q[-1]-q[-2]]
    return np.asarray(x),w


def extensions(maps,w):
    """One vector per cell, aggregated at scores from the same or deliberately wrong cell."""
    z=maps[:,0]
    # Mid-rank of the merger score, scaled to [0,1].
    delta=z[:,None]-z[None,:]
    rank=((delta>0).sum(1)+.5*(delta==0).sum(1))/256.
    return np.r_[np.sort(z)[-2:].mean(),w@z,w@rank,w@maps[:,1:]]


@torch.no_grad()
def features(pair,mode="match",*,control=False):
    """No image identity or labels. Only single-reference h16 and merger z on the native grid."""
    require(mode in HEADS and len(pair.refs)==1 and tuple(pair.hw)==(16,16),"single reference required")
    if mode!="match":
        x,_=shape(pair.wide)
        return x[:len(HEADS[mode])]
    q,r=(F.normalize(t["h16"].flatten(0,1).float(),dim=1) for t in (pair.q,pair.refs[0]))
    require(q.shape==r.shape and len(q)==1024,"H16 shape")
    sim=q@r.T
    best,match=sim.max(1)
    reverse,rev=sim.max(0)
    d,child=(1-best).reshape(256,4).max(1)
    ids=torch.arange(256,device=d.device)*4+child
    target=match[ids]
    self_sim=q[ids]@q.T
    own=torch.arange(1024,device=d.device)[None,:]//4==ids[:,None]//4
    rarity=1-self_sim.masked_fill(own,-torch.inf).amax(1)
    # Excess over the same key's best reverse explanation.
    excess=reverse[target]-best[ids]
    top=sim[ids].topk(2,dim=1).values
    reuse=torch.log((match[None,:]==target[:,None]).sum(1).float())
    mutual=(rev[target]==ids).float()
    a,b=(F.normalize(t["z"].float(),dim=1) for t in (pair.q,pair.refs[0]))
    dz=1-(a@b.T).amax(1)
    fields=torch.stack((d,dz,rarity,excess,top[:,0]-top[:,1],reuse,mutual),dim=1).cpu().numpy()
    require(np.isfinite(fields).all(),"nonfinite matches")
    x,w=shape(fields[:,0])
    maps=fields[:,1:].astype(np.float64)
    aligned=np.r_[x,extensions(maps,w)]
    if control:
        shifted=np.roll(w.reshape(16,16),(8,8),axis=(0,1)).ravel()
        return aligned,np.r_[x,extensions(maps,shifted)]
    return aligned


def logits(x,head):
    require(tuple(head["names"])==HEADS[head["mode"]],"readout feature contract")
    z=np.clip((np.asarray(x)-head["mean"])/head["scale"],-6.,6.)
    return z@np.asarray(head["beta"])+head["intercept"]


def sigmoid(value):
    return np.exp(-np.logaddexp(0.,-np.asarray(value)))


def fit(x,y,mode):
    """Fixed ridge logistic fit, no class weights, training products alone determine scaling."""
    names=HEADS[mode]
    x=np.asarray(x,dtype=np.float64)[:,:len(names)]
    y=np.asarray(y,dtype=np.float64)
    require(x.shape==(len(y),len(names)) and set(y)=={0.,1.} and np.isfinite(x).all(),"invalid training data")
    mean=x.mean(0)
    scale=x.std(0).clip(min=1e-6)
    design=np.column_stack((np.ones(len(x)),np.clip((x-mean)/scale,-6.,6.)))
    reg=np.diag([0.]+[8.]*len(names))
    weights=np.zeros(1+len(names))
    for _ in range(40):
        p=sigmoid(design@weights)
        grad=design.T@(p-y)+reg@weights
        if np.abs(grad).max()<1.e-8:
            break
        h=design.T@((p*(1-p))[:,None]*design)+reg
        weights-=np.linalg.solve(h,grad)
    else:
        raise ValueError("logistic convergence")
    return dict(mode=mode,names=list(names),mean=mean.tolist(),scale=scale.tolist(),
                beta=weights[1:].tolist(),intercept=float(weights[0]))


def load_head(path,sha,mode):
    raw=Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==sha,"artifact hash")
    obj=json.loads(raw)
    require(obj["version"]==VERSION and obj["taps"]==[16] and obj["shot"]==1,"readout version")
    head=obj["heads"][mode]
    require(head["mode"]==mode and tuple(head["names"])==HEADS[mode],"readout identity")
    return head


def readout(pair,head):
    """Return Python floats (log odds, probability) for a Routes object. No slot mutation."""
    value=float(logits(features(pair,head["mode"]),head))
    return value,float(sigmoid(value))


def folds(products,seed):
    names=sorted(set(products),key=lambda x:hashlib.sha256(f"n2/{seed}/{x}".encode()).hexdigest())
    require(len(names)==24,"expected 24 products")
    index={c:i%6 for i,c in enumerate(names)}
    return np.array([index[c] for c in products])


def crossfit(x,shift,y,products,seed):
    owner=folds(products,seed)
    pred=np.full((len(y),len(SCORES)),np.nan)
    fitted=[]
    for i in range(6):
        test=owner==i
        heads={name:fit(x[~test],y[~test],name) for name in HEADS}
        fitted.append(heads)
        for key,head in heads.items():
            pred[test,SCORES.index(key)]=logits(x[test,:len(HEADS[key])],head)
        pred[test,SCORES.index("shift")]=logits(shift[test],heads["match"])
    pred[:,1]=x[:,0]-x[:,2]
    pred[:,2]=x[:,0]/(x[:,2]+1e-6)
    require(np.isfinite(pred).all() and all(h["peak"]["beta"][0]>0 for h in fitted),
            "peak baseline must preserve raw score order")
    return owner,pred,fitted


def write(path,item):
    with path.open("x") as stream:
        json.dump(item,stream,sort_keys=True,allow_nan=False,indent=2)
        stream.write("\n")


def extract(out,rows):
    from .routes import Routes
    from .routes_map_extract import load
    from .locks import digest,disk
    disk(1<<30)
    support=lru_cache(maxsize=120)(load)
    start=time.monotonic()
    records=[]
    with (out/"inputs.jsonl").open("x") as stream:
        for i,row in enumerate(rows):
            q,qid,qsha=load(row["view_id"],row["image_sha256"])
            ref,rid,rsha=support(row["support_view_ids"][0],row["support_sha256s"][0])
            require(q["z"].shape==ref["z"].shape==(256,3584) and
                    q["z"].dtype==ref["z"].dtype==torch.bfloat16,"merger cache")
            pair=Routes(q,[ref])
            z,shift=features(pair,control=True)
            if i%32==0:
                np.testing.assert_array_equal(z[:len(SHAPE)],features(pair,"shape"))
            records.append((z,shift))
            print(json.dumps(dict(group=row["group_id"],query=qid,qsha=qsha,reference=rid,rsha=rsha)),file=stream)
            if (i+1)%96==0:
                print("extracted",i+1,round(time.monotonic()-start,2),flush=True)
    require(support.cache_info().misses==120,"support coverage")
    with (out/"features.npy").open("xb") as stream:
        np.save(stream,np.asarray(records))
    write(out/"features.json",{n:digest(out/n) for n in ("inputs.jsonl","features.npy")})


def paired_auc(scores,pos,neg,owner,product,cell,scope,weights):
    """Matched pairs share one product multiplicity. Across products reweight both margins."""
    i,j=np.nonzero(pos[:,None]&neg[None,:])
    if scope!="pooled":
        index={"fold":owner,"product":product,"cell":cell}[scope]
        keep=index[i]==index[j]
        i,j=i[keep],j[keep]
    require(len(i)>0,"empty AUROC panel")
    m=weights.shape[1]
    linked=scope in ("cell","product")
    size=m if linked else m*m
    ix=product[i] if linked else product[i]*m+product[j]
    def tally(value=None):
        return np.bincount(ix,weights=value,minlength=size)
    diff=scores[i]-scores[j]
    wins=np.stack([tally((d>0)+.5*(d==0)) for d in diff.T],axis=1)
    mult=weights if linked else (weights[:,:,None]*weights[:,None,:]).reshape(len(weights),-1)
    denom=mult@tally()
    ok=denom>0
    meta=dict(pairs=len(i),pos=len(set(i)),neg=len(set(j)),products=len(set(product[i])|set(product[j])),
              cells=len(set(cell[i])) if scope=="cell" else None)
    return (mult[ok]@wins)/denom[ok,None],meta


def estimate(v):
    lo,hi=np.percentile(v[1:],[2.5,97.5])
    return dict(value=float(v[0]),lo=float(lo),hi=float(hi),draws=len(v)-1)


def summarize(rows,owner,pred,seed,tables,draws):
    labels=np.array([r["visibility"] for r in rows])
    pos=labels=="visible"
    _,products=np.unique([r["category"] for r in rows],return_inverse=True)
    _,cells=np.unique([r["support_view_ids"][0] for r in rows],return_inverse=True)
    require(len(set(cells))==120 and all(len({(rows[i]["category"],rows[i]["camera"])
            for i in np.flatnonzero(cells==c)})==1 for c in set(cells)),"support / camera identity")
    rng=np.random.default_rng(SEED)
    weights=np.vstack((np.ones(24),rng.multinomial(24,np.full(24,1/24),draws)))
    for name in ("normal","invisible","both"):
        neg=~pos if name=="both" else labels==name
        for scope in ("cell","product","fold","pooled"):
            result,meta=paired_auc(pred,pos,neg,owner,products,cells,scope,weights)
            meta=dict(seed=seed,negative=name,scope=scope,**meta)
            for key,a in zip(SCORES,result.T,strict=True):
                tables["auc"].append(dict(**meta,head=key,**estimate(a)))
            for a,b in PAIRS:
                change=result[:,SCORES.index(b)]-result[:,SCORES.index(a)]
                tables["delta"].append(dict(**meta,left=a,right=b,**estimate(change)))
        for fold in range(6):
            test=owner==fold
            for scope in ("cell","pooled"):
                result,meta=paired_auc(pred,pos&test,neg&test,owner,products,cells,scope,weights[:1])
                tables["folds"].append(dict(seed=seed,fold=fold,negative=name,scope=scope,
                    held_out="|".join(sorted({r["category"] for r,t in zip(rows,test) if t})),
                    **meta,**dict(zip(SCORES,result[0],strict=True))))
    probs=sigmoid(pred)
    for key in (*HEADS,"shift"):
        col=SCORES.index(key)
        p=probs[:,col]
        lp=pred[:,col]
        h=np.minimum((10*p).astype(int),9)
        ece=0.
        for j in range(10):
            choose=h==j
            n=int(choose.sum())
            ece+=abs((p[choose]-pos[choose]).sum())/len(p)
            tables["bins"].append(dict(seed=seed,head=key,bin=j,n=n,
                 mean=p[choose].mean() if n else None,actual=pos[choose].mean() if n else None))
        for name,values in (("brier",(p-pos)**2),("logloss",np.logaddexp(0.,lp)-pos*lp),
                            ("mean_probability",p),("alarm_at_half",p>.5)):
            for subset in (("all",) if name in ("brier","logloss") else ("all","normal","invisible","visible")):
                idx=np.ones(len(pos),bool) if subset=="all" else labels==subset
                w=weights[:,products[idx]]
                result=(w@values[idx])/w.sum(1)
                tables["probability"].append(dict(seed=seed,head=key,metric=name,subset=subset,
                    n=int(idx.sum()),ece10=ece if name=="brier" else None,**estimate(result)))
    for row,f,s in zip(rows,owner,pred,strict=True):
        tables["oof"].append(dict(seed=seed,fold=f,group=row["group_id"],category=row["category"],
            camera=row["camera"],support=row["support_view_ids"][0],state=row["visibility"],
            **dict(zip(SCORES,s,strict=True))))


def train(out,rows):
    from .locks import digest,REVISION,REAL
    from .routes_map_extract import SHA
    files=json.loads((out/"features.json").read_text())
    require(all(digest(out/name)==sha for name,sha in files.items()),"features drift")
    index=[json.loads(t) for t in (out/"inputs.jsonl").read_text().splitlines()]
    require([r["group"] for r in index]==[r["group_id"] for r in rows],"sample identity")
    x,shift=np.moveaxis(np.load(out/"features.npy",allow_pickle=False),1,0)
    require(x.shape==(768,len(HEADS["match"])) and np.isfinite(x).all() and
            np.array_equal(x[:,:len(SHAPE)],shift[:,:len(SHAPE)]),"input dimensions")
    # The only supervised target is the vis question in the frozen route manifest.
    y=np.array([r["questions"]["vis"]["semantic_answer"]=="Yes" for r in rows])
    products=[r["category"] for r in rows]
    require(set(Counter(products).values())=={32} and y.sum()==384,"panel balance")
    heads={name:fit(x,y,name) for name in HEADS}
    bundle=dict(version=VERSION,model=REVISION,dataset=REAL,shot=1,side=448,taps=[16],
                manifest=SHA,feature_hash=files["features.npy"],groups=768,heads=heads)
    write(out/"heads.json",bundle)
    print("heads",digest(out/"heads.json"),flush=True)
    for seed in FOLDS:
        owner,pred,fitted=crossfit(x,shift,y,products,seed)
        groups={}
        for r,f in zip(rows,owner,strict=True):
            for key in (r["group_id"],r["support_group_ids"][0]):
                require(groups.setdefault(key,f)==f,"support across folds")
        write(out/f"cuts-{seed}.json",fitted)
        with (out/f"scores-{seed}.npz").open("xb") as stream:
            np.savez(stream,owner=owner,pred=pred)
    write(out/"fit.json",{p.name:digest(p) for p in out.iterdir()
                           if p.suffix in (".npz",".json",".npy",".jsonl")})


def score(out,rows):
    from .locks import digest
    prior=json.loads((out/"fit.json").read_text())
    require(all(digest(out/name)==sha for name,sha in prior.items()),"input or fits drift")
    require(all((r["visibility"]=="visible")==(r["questions"]["vis"]["semantic_answer"]=="Yes")
                for r in rows),"visibility disagreement")
    tables={name:[] for name in ("auc","delta","folds","oof","bins","probability")}
    for seed in FOLDS:
        with np.load(out/f"scores-{seed}.npz") as f:
            summarize(rows,f["owner"],f["pred"],seed,tables,2000)
    outputs={}
    for name,records in tables.items():
        path=out/(name+".csv")
        with path.open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        outputs[path.name]=digest(path)
    modules=("visibility_readout","routes_map_extract","routes","routes_map","data","host","locks")
    write(out/"summary.json",dict(version=VERSION,inputs=prior,outputs=outputs,
          source={k:digest(Path(__file__).with_name(k+".py")) for k in modules},
          numpy=np.__version__,torch=torch.__version__,groups=768,folds=FOLDS,command=sys.argv,draws=2000))
    print("summary",digest(out/"summary.json"))


def main():
    from .locks import ROOT,disk
    from .routes_map_extract import panel
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("extract","train","score"))
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and torch.get_num_threads()<=3 and
            set(os.sched_getaffinity(0))<=set(range(16,19)),"CPU 16-18 only")
    out=args.out
    require(out.resolve().parent==(ROOT/"scores").resolve() and out.name.startswith("visibility-readout-"),
            "output must be an isolated visibility-readout directory")
    disk(1<<30)
    if args.stage=="extract":
        out.mkdir()
    {"extract":extract,"train":train,"score":score}[args.stage](out,panel())


if __name__=="__main__":
    main()
