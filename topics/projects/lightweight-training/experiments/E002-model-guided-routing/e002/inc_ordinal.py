"""K4. Do the two defect labels actually trade ranks against third classes?

A per-image strictly increasing remapping leaves all signs invariant.
Each edge fixes its two real labels. Reassign the four image identities
within that camera and product. Every one of the 12 directed image pairs
occurs twice among 24 permutations. Permute V and N and both menus in sync.
"""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_label_stats import CODES, MENU, MODELS, ROLE, get_weights, load
from .inc_stats import bootstrap
from .inc_strength import rows, stratum, weighted
from .runlog import write_json

LEVELS = (0.,.125)
SUB = ("all","both_m_opposite","both_g_opposite","no_QS")
COLS = ("net_min","net_mean","both","wrong","direct","direct_wrong","common")


def arrays(data,items,by,cases,model):
    out = []
    for z in cases:
        a,b = z["left"],z["right"]
        codes = (items[a]["code"],items[b]["code"])
        assert codes[0]<codes[1] and "-".join(codes)==z["labels"]
        labelorder = [CODES.index(k) for k in codes+tuple(k for k in CODES if k not in codes)]
        ids = by[z["product"],z["camera"]]
        seq = [(a,b)]+[t for t in permutations(ids,2) if t!=(a,b)]
        assert len(seq)==12
        obs = np.array([[[data[model,"SS",m,i,role]["p"][labelorder] for i in ids]
                         for m in MENU] for role in ROLE])
        assert obs.shape==(2,2,4,8)
        index = np.array([[ids.index(i) for i in t] for t in seq])
        out.append(obs.transpose(2,0,1,3)[index].transpose(0,2,3,1,4))
    return np.stack(out)


def flips(score,eps):
    # [..., image(A,B), label(A,B,others)]
    assert score.shape[-2:]==(2,8)
    dif = score[...,:,:2,None]-score[...,None,2:]
    own = np.stack([dif[...,i,i,:] for i in (0,1)],axis=-2)
    other = np.stack([dif[...,1-i,i,:] for i in (0,1)],axis=-2)
    win = (own>eps)&(other<-eps)
    lose = (own<-eps)&(other>eps)
    direct = score[...,0]-score[...,1]
    dpos = (direct[...,0]>eps)&(direct[...,1]<-eps)
    dneg = (direct[...,0]<-eps)&(direct[...,1]>eps)
    counts = dict(gain=win.sum(axis=-1),loss=lose.sum(axis=-1),
                  unresolved=((np.abs(own)<=eps)|(np.abs(other)<=eps)).sum(axis=-1))
    return win,dpos,dneg,counts


def edge_score(scores,eps):
    # [edge,permutation,V/N,menu,target,competitor]
    win,dpos,dneg,t = flips(scores,eps)
    net = t["gain"]-t["loss"]
    common = win.all(axis=3)
    out = dict(net_min=net.min(axis=(3,4)),net_mean=net.mean(axis=(3,4)),
               both=(net>0).all(axis=(3,4)),wrong=(net<0).all(axis=(3,4)),
               direct=dpos.all(3),direct_wrong=dneg.all(3),common=common.any(-1).all(-1))
    assert tuple(out)==COLS and (out["both"]+out["wrong"]<=1).all()
    return np.stack(list(out.values()),axis=-1),common,t


def aggregate(edge_values, common, matches):
    # Exact expectation over independent product assignments. For a shared
    # competitor, require at least one for A and at least one for B across
    # the two products *and* two menus. The A and B competitors can differ.
    out = np.empty((len(matches),2,2,len(COLS)),dtype=np.float64)
    for start in range(0,len(matches),80):
        batch = matches[start:start+80]
        a,b = [np.array([int(z[col]) for z in batch]) for col in ("left","right")]
        both = np.minimum(edge_values[a,:,None],edge_values[b,None,:])
        both[...,1] = (edge_values[a,:,None,:,1]+edge_values[b,None,:,:,1])/2
        both[...,-1] = (common[a,:,None]&common[b,None,:]).any(-1).all(-1)
        out[start:start+len(batch),0] = both[:,0,0]
        out[start:start+len(batch),1] = both.mean((1,2))
    return out


def estimates(v,desc):
    # values [draws,original/permutation,V/N,measure]
    for base in ("ad","qwen","ad-qwen"):
        arr = v[base] if base in MODELS else v["ad"]-v["qwen"]
        for name,x in zip(("observed","shuffled","excess"),(arr[:,0],arr[:,1],arr[:,0]-arr[:,1])):
            for role,y in zip(("V","N","V-N"),(x[:,0],x[:,1],x[:,0]-x[:,1])):
                lo,hi = np.quantile(y[1:],(.025,.975),axis=0)
                for j,k in enumerate(COLS):
                    yield dict(**desc,model=base,role=role,method=name,metric=k,
                               value=y[0,j],lo=lo[j],hi=hi[j])


def run(root,out):
    assert not out.exists()
    data,items,by,hashes = load(root)
    f = root/"summary/strength"
    cases = rows(f,"edges",hashes)
    records = rows(f,"matches",hashes)
    products,inv,w = get_weights(cases)
    assert len(cases)==355 and len(records)==5434 and len(products)==18
    for j,e in enumerate(cases):
        assert int(e["edge"])==j
    for z in records:
        a,b = (cases[int(z[k])] for k in ("left","right"))
        assert {z["p"],z["q"]}=={a["product"],b["product"]} and z["labels"]==a["labels"]==b["labels"]
        for k in SUB:
            z[k]=int(z[k])
    multi = bootstrap(18,4000,42)
    designs = {s:stratum(records,s,products,multi) for s in SUB}
    scores = {m:arrays(data,items,by,cases,m) for m in MODELS}
    assert all(x.shape==(355,12,2,2,2,8) for x in scores.values())
    output,edge_summary,detail,counts = [],[],[],[]
    for eps in LEVELS:
        singles,pairs = {},{}
        for m in MODELS:
            values,same,t = edge_score(scores[m],eps)
            edge = np.stack((values[:,0],values.mean(1)),axis=1)
            pair = aggregate(values,same,records)
            for i,role in enumerate(ROLE):
                for scope,mat in (("edge",edge),("match",pair)):
                    z = mat[:,0,i,:]
                    counts.append(dict(model=m,role=role,scope=scope,epsilon=eps,n=len(z),
                                       **dict(zip(COLS,z.sum(0)))))
                for j,e in enumerate(cases):
                    detail.append(dict(model=m,role=role,epsilon=eps,**{k:e[k] for k in
                                  ("edge","product","camera","left","right","labels","equal_bin")},
                                  **dict(zip(COLS,edge[j,0,i])),
                                  **{f"{menu}_{target}_{k}":raw[j,0,i,u,v]
                                     for k,raw in t.items() for u,menu in enumerate(MENU)
                                     for v,target in enumerate(("A","B"))}))
            parts = np.stack([np.bincount(inv,w*col) for col in edge.reshape(355,-1).T],axis=1)
            singles[m] = ((multi/18)@parts).reshape(len(multi),*edge.shape[1:])
            pairs[m] = pair
        edge_summary.extend(estimates(singles,dict(epsilon=eps,n=len(cases))))
        for sub,design in designs.items():
            est = {m:weighted(x.reshape(len(x),-1),design).reshape(-1,*x.shape[1:]) for m,x in pairs.items()}
            output.extend(estimates(est,dict(epsilon=eps,**design[5])))
    out.mkdir()
    for name,obs in (("main",output),("single",edge_summary),("cases",detail),("counts",counts)):
        table(out/(name+".csv"),obs)
    write_json(out/"audit.json",dict(source=str(root),inputs=hashes,code=digest(__file__),
        sha={p.name:digest(p) for p in out.glob("*.csv")},subsets=SUB,eps=LEVELS,seed=42,draws=4000,
        note="True-label competitors exclude both A and B. Strict reversals only. "
             "Same product-camera assignment of images across both menus and thresholds. "
             "Unweighted counts sum raw observations including net_min and net_mean. "
             "Bootstrap conditions on each stratum, not a randomization p-value."))
    print(len(output),len(edge_summary),len(detail),len(counts))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    run(**vars(ap.parse_args()))
