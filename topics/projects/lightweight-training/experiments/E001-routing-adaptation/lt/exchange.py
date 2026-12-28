"""Y1. Deterministic, disjoint one-for-one challenges to the eight weakest wide anchors."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

ROUTE_SHA = "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a"
FAMILIES = ("threshold","coverage","novel","uniform")
N = 8
ARMS = ("wide", *(f"exchange_{j}" for j in range(N)))
FIELDS = ("vis","type","loc")
TRAITS = ("wide","local","merger","rank","norm","ring_mean","ring_max",
          "same_tile","nearby","quadrant","min_xy","dist_peak",
          "cos_peak","max_cos","mean_cos","mean_cos3","x","y")
SHARED = ("top","cut","median","dispersion","mean_dist","top_gap")
PAIR = ("xy","cos","same_quad","position_jump","prefix_changes")
FEATURES = (*SHARED, *("in_"+a for a in TRAITS), *("out_"+a for a in TRAITS),
            *("diff_"+a for a in TRAITS), *PAIR, *FAMILIES)


def both_menus(row, c):
    from .menu_train import second
    if (c["action"]!="eval" or c["panels"]!=["route"] or list(c["manifests"].values())!=[ROUTE_SHA]
            or c["fields"]!=list(FIELDS) or c["routes"]!=list(ARMS) or c["micro_eval"]!=3
            or not c["require_cache"] or c["slots"]!=[0] or c["ref_k"]!=[16]
            or row["role"]!=row["support_role"] or row["role"]!="train"):
        raise ValueError("Y1 only estimates exchange gains on the route train fold")
    questions = [row["questions"][key] for key in FIELDS]
    return [*FIELDS,*[a+"_shift" for a in FIELDS]], [
        *questions, *(second(q, f) for q,f in zip(questions,FIELDS,strict=True))]


@lru_cache(maxsize=1)
def chart():
    i=np.arange(256)
    y,x=divmod(i,16)
    xy=np.stack((y,x),axis=1)
    dist=np.abs(xy[:,None]-xy[None]).max(-1)
    return xy,dist,4*(y//4)+x//4,2*(y//8)+x//8


@dataclass(frozen=True)
class Plan:
    k: int
    parent: tuple
    drop: tuple
    take: tuple
    features: np.ndarray

    def select(self, which):
        chosen=tuple(which)
        if len(set(chosen))!=len(chosen) or any(type(i) is not int or not 0<=i<N for i in chosen):
            raise ValueError("invalid exchanges")
        source=set(self.parent)
        source.difference_update(self.drop[j] for j in chosen)
        source.update(self.take[j] for j in chosen)
        if len(source)!=self.k or len(source.difference(self.parent))!=len(chosen):
            raise ValueError("non-disjoint exchange")
        return sorted(source)


def propose(k,wide,local,merger,norm,sim):
    if k not in (16,64):
        raise ValueError("Y1 is locked at 16 and 64")
    w,l,m,h=(np.asarray(a,dtype=np.float64) for a in (wide,local,merger,norm))
    s=np.asarray(sim,dtype=np.float64)
    if s.shape!=(256,256) or not np.isfinite(s).all() or any(
            a.shape!=(256,) or not np.isfinite(a).all() for a in (w,l,m,h)):
        raise ValueError("invalid exchange fields")
    order=np.argsort(-w,kind="stable")
    parent=order[:k]
    # A reproducible permutation uses the anchor set, never an identifier, text or a truth field.
    seed=hashlib.sha256(b"Y1-wide-v1/"+bytes(parent.tolist())).digest()
    rng=np.random.Generator(np.random.PCG64(int.from_bytes(seed[:8],"little")))
    drop=rng.permutation(parent[-N:])
    taken=order[k:k+2].tolist()
    xy,dist,tile,quad=chart()
    # A distant point, or a dissimilar point, must compete on measured discrepancy.
    gap=dist[:,parent].min(1)
    novelty=(1-s[:,parent].max(1)).clip(0,2)
    available=np.ones(256,dtype=bool)
    available[parent]=False
    available[taken]=False
    for weights in (np.sqrt(gap), np.sqrt(novelty)):
        priorities=w.clip(min=0)*weights
        top=np.argsort(-np.where(available,priorities,-np.inf),kind="stable")[:2]
        taken.extend(top.tolist())
        available[top]=False
    taken.extend(rng.choice(np.flatnonzero(available),size=2,replace=False).tolist())
    take=np.array(taken)
    rank=np.argsort(order)
    peak=parent[0]
    ring=dist==1
    shared=np.array([w[peak],w[parent[-1]],np.median(w),w.std(),dist[np.ix_(parent,parent)].mean()/15,
                     w[peak]-w[parent[1]]])
    ring_mean=(w[None,:]*ring).sum(1)/ring.sum(1)
    ring_max=np.where(ring,w[None,:],-np.inf).max(1)
    scale=max(float(h.mean()),1e-6)
    features=[]
    for j,(a,b) in enumerate(zip(drop,take,strict=True)):
        fixed=parent[parent!=a]
        def traits(i):
            c=s[i,fixed]
            d=dist[i,fixed]
            return np.array([w[i],l[i],m[i],rank[i]/255,h[i]/scale,ring_mean[i],ring_max[i],
                             (tile[i]==tile[fixed]).mean(),(d==1).mean(),(quad[i]==quad[fixed]).mean(),
                             d.min()/15,dist[i,peak]/15,s[i,peak],c.max(),c.mean(),np.sort(c)[-3:].mean(),
                             xy[i,1]/15,xy[i,0]/15])
        incoming,outgoing=traits(b),traits(a)
        jump=int((fixed<b).sum())-int((fixed<a).sum())
        pair=[dist[a,b]/15,s[a,b],float(quad[a]==quad[b]),jump/(k-1),abs(jump)/(k-1)]
        features.append(np.concatenate((shared,incoming,outgoing,incoming-outgoing,pair,np.eye(4)[j//2])))
    x=np.asarray(features,dtype=np.float32)
    assert x.shape==(N,len(FEATURES)) and np.isfinite(x).all()
    p=Plan(k,tuple(sorted(parent.tolist())),tuple(drop.tolist()),tuple(taken),x)
    assert p.select(range(N))==sorted(order[:k-N].tolist()+taken)
    return p


@torch.no_grad()
def plan(routes,k):
    if routes.hw!=(16,16) or len(routes.refs)!=1:
        raise ValueError("expected one 448 reference")
    key=("exchange",k)
    if key not in routes._layouts:
        with torch.autocast(device_type=routes.z.device.type,enabled=False):
            z=routes.z.float()
            u=F.normalize(z,dim=-1)
            p=propose(k,routes.wide,routes.deviation,routes.merger_scores,
                      z.norm(dim=1).cpu().numpy(),(u@u.T).cpu().numpy())
            assert routes.route("wide",k)["idx"].tolist()==list(p.parent)
            routes._layouts[key]=p
    return routes._layouts[key]


def slot(routes,k,name,which,details=None,*,log_features=False):
    p=plan(routes,k)
    idx=p.select(which)
    index=torch.tensor(idx,device=routes.z.device,dtype=torch.long)
    meta=dict(name=name,hw=[16,16],k=k,drop=p.drop,take=p.take,chosen=list(which),
              feature_hash=hashlib.sha256(p.features.tobytes()).hexdigest())
    if log_features:
        meta["exchange_features"]=p.features.tolist()
    if details is not None:
        meta["selection"]=details
    return dict(idx=index,z=routes.z.index_select(0,index),sources=[[i] for i in idx],meta=meta)


def challenge(routes,k,name):
    if name not in ARMS[1:]:
        raise ValueError("unknown one-for-one challenge")
    j=ARMS.index(name)-1
    return slot(routes,k,name,[j],log_features=j==0)

