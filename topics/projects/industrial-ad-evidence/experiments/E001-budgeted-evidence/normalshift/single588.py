"""DINO14d. Test single-scale fixed 588 views separately from the 280+588 comparator."""
from math import comb

import numpy as np

from common import EXPAND, OUT, expired, parent_file, save, auc
from evidence.verify import groups
from normalshift.regroup import LABELS, FIELDS, NMC, contrast, dist
from normalshift.routing import ARMS, MAIN, ROUTES, aggregate, normalize, delta
from scale.score import alerts
from scorecard import parents, read, table
from stability.repeat import P, original

COMP = {"single588.b12": (6,), "single588.b11_12": (5,6)}


def metrics(z,idx,g,arm,call=None):
    n,dev,pos,neg,tiny = (g[k] for k in ("n","dev","pos","neg","tidx"))
    cut = float(z[idx].max())
    flag = z>cut
    if call is None:
        call = np.zeros_like(flag)
    match = z[g["ix"]]-z[n:-16]
    scores = z[tiny,None]-z[neg]
    diff = dict(n=len(dev),n_tiny=len(tiny),n_neg=len(neg),micro=int(flag[tiny].sum()),
       fp=int(flag[neg].sum()),tp=int(flag[pos].sum()),calls=int(call[dev].sum()),
       normal_calls=int(call[neg].sum()),tiny_calls=int(call[tiny].sum()),expensive=int(call[dev].sum()),
       patch_queries=int(len(dev)*(1764 if arm in COMP else 400)+3136*call[dev].sum()),
       win=int((match>0).sum()),tie=int((match==0).sum()),
       m14=float(alerts(scores>0,14).mean()),auc_all=auc(z[dev],np.isin(dev,pos)),
       tiny_auc=float(((scores>0)+.5*(scores==0)).mean()))
    return diff,dict(flag=flag,call=call,score=z,cut=cut,top=int(idx[z[idx].argmax()]))


def fixed_draws(raw,ids,g):
    block = np.take(raw,np.r_[ids["T"],ids["F"],g["dev"]],axis=1)
    neg,pos,tiny = (g[k]+16 for k in ("neg","pos","tidx"))
    n = len(neg)
    prob = np.array([comb(i,14)/comb(n,14) for i in range(n+1)])
    def one(order):
        a,b = np.split(order,2,axis=1)
        buf = np.empty((4,len(COMP),len(FIELDS),len(order)))
        for j,ix in enumerate((a,b)):
            train = np.take(block,ix,axis=1)
            m = train.mean(-1,keepdims=True)
            sd = train.std(-1,keepdims=True)
            assert sd.min()>1.e-8
            z = (block[:,None]-m)/sd
            for k,cols in enumerate(COMP.values()):
                score = z[list(cols)].mean(0)
                w = prob[(score[:,tiny,None]>score[:,None,neg]).sum(-1)].mean(1)
                for l,cut_ids in enumerate((a,b)):
                    flag = score>np.take_along_axis(score,cut_ids,axis=1).max(-1,keepdims=True)
                    buf[2*j+l,k] = np.stack([flag[:,tiny].sum(1),flag[:,neg].sum(1),
                                             flag[:,pos].sum(1),np.zeros(len(order)),w])
        return buf
    return one


def main():
    route,regroup,fixed = parents()
    assert read(regroup)["source"]==route and read(route)["parents"][-1]==fixed
    products,paired,mc = [],[],[]
    arrays = []
    for p in P:
        expired()
        rows,h,g,refs = groups(p)
        fit = original(p)
        prior = read(fixed,p+".json")
        metadata = read(route,p+".json")
        assert prior["ids"]==[r["id"] for r in rows+h]
        assert metadata["ids"]==prior["ids"]+[r["id"] for r in fit]
        assert metadata["views"][5:]==["588.11","588.12"]
        g.update(tidx=g["pos"][g["tiny"][g["pos"]]],dev=np.arange(16,len(rows)),n=len(rows))
        full = len(prior["ids"])
        idx = dict(T=np.arange(16), F=np.arange(full,full+16))
        new = {}
        with np.load(parent_file(route,p+".npz"),allow_pickle=False) as data:
            raw = data["raw"]
            for cfg in MAIN:
                x = normalize(raw,idx[cfg[0]],idx[cfg[1]])[0]
                scores = {k:x[list(v)].mean(0) for k,v in COMP.items()}
                results = {a:metrics(scores[a],idx[cfg[-1]],g,a) for a in COMP}
                for arm,z in scores.items():
                    if cfg=="TTT":
                        assert np.array_equal(z[:full],prior["scores"][arm.replace("single","s")])
                    new[cfg+"."+arm] = z
                for name in ROUTES:
                    key = cfg+"."+name
                    results[name] = metrics(data[key+".score"],idx[cfg[-1]],g,name,data[key+".call"])
                    assert np.array_equal(results[name][1]["flag"],data[key+".flag"])
                for arm,(r,v) in results.items():
                    products.append(dict(product=p,config=cfg,arm=arm,**r,cut=v["cut"],top_id=metadata["ids"][v["top"]]))
                for a in COMP:
                    for b in ROUTES:
                        paired.append(dict(product=p,first=a,second=b,config=cfg,**delta(results[a],results[b],g)))
        if p in EXPAND:
            with np.load(parent_file(regroup,p+".npz"),allow_pickle=False) as draws:
                order = draws["order"].astype(int)
                got = draws["draws"]
            fn = fixed_draws(raw,idx,g)
            truth = fn(np.arange(32)[None])
            for j,config in enumerate(MAIN):
                for k,arm in enumerate(COMP):
                    row, = [r for r in products if r["product"]==p and r["config"]==config and r["arm"]==arm]
                    np.testing.assert_allclose(truth[j,k,:,0],[row[x] for x in FIELDS],atol=1.e-12,rtol=0)
            assert len(order)==NMC
            d = np.concatenate([fn(order[i:i+256]) for i in range(0,NMC,256)],axis=-1)
            assert np.ptp(d[:,:,4],axis=0)[0].max()<1.e-12
            new["draws"] = d
            arrays.append(np.stack([got[:,list(ARMS).index(b)]-d[:,i]
                                    for i in range(len(COMP)) for b in ROUTES]))
        np.savez_compressed(OUT/(p+".npz"),**new)
        print(p,flush=True)
    grouped = sum(arrays)
    grouped[:,:,4] /= len(EXPAND)
    pairs = [(a,b) for a in COMP for b in ROUTES]
    for p,current in zip((*EXPAND,"P1"),arrays+[grouped],strict=True):
        for j,(a,b) in enumerate(pairs):
            for k,name in enumerate(FIELDS):
                for m,label in enumerate(("cut","standard","joint"),1):
                    x,y = current[j,0,k],current[j,m,k]
                    mc.append(dict(product=p,first=a,second=b,metric=name,change=label,
                                   source=LABELS[0],dest=LABELS[m],**dist(x),**contrast(x,y),
                                   positive=(x>1.e-12).mean(),negative=(x< -1.e-12).mean()))
    table("single-products.csv",products)
    table("single-macro.csv",aggregate(products,["arm","config"]))
    table("single-pairs.csv",paired)
    table("single-effect.csv",aggregate(paired,["first","second","config"]))
    table("single-split.csv",mc)
    save("summary.json",dict(parents=parents(),single=list(COMP),comparators=ROUTES,replicates=NMC,
         source="Exact P1 partitions from DINO14c. Six-product original TT views matched DINO11."))


if __name__=="__main__":
    main()
