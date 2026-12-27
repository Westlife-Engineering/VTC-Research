"""DINO14c. P1 only. Recompute normal statistics on paired random complementary halves."""
import csv
from math import comb

import numpy as np

from common import OUT, EXPAND, expired, save, parent_file
from evidence.verify import groups
from normalshift.routing import ARMS, MAIN, ROUTES, PAIRS
from scorecard import parents, read, table
from smalltower.pairs import formula, gate
from stability.repeat import original

SEED = 143912
NMC = 16384
LABELS = ("AA","AB","BA","BB")
FIELDS = ("micro","fp","tp","calls","m14")


def simulate(raw,perm,g):
    """raw is read by workpiece with all 32 normals before the development set."""
    pos,neg,tiny = (g[k]+16 for k in ("pos","neg","tidx"))
    dev = np.arange(32,raw.shape[1])
    assert len(pos)+len(neg)==len(dev)
    weights = np.array([comb(i,14)/comb(len(neg),14) for i in range(len(neg)+1)])
    out = np.empty((len(LABELS),len(ARMS),len(FIELDS),len(perm)))
    a,b = np.split(perm,2,axis=1)
    for j,ids in enumerate((a,b)):
        s = np.take(raw,ids,axis=1)
        sd = s.std(-1,keepdims=True)
        assert sd.min()>1.e-8
        z = (raw[:,None,:]-s.mean(-1,keepdims=True))/sd
        for k,(arm,cols) in enumerate(ARMS.items()):
            if arm in ROUTES:
                score = formula(z[0],z[cols[1]],"r15")
            else:
                score = z[list(cols)].mean(0)
            beats = (score[:,tiny,None]>score[:,None,neg]).sum(-1)
            prob = weights[beats].mean(1)
            for l,cut_indices in enumerate((a,b)):
                cut = np.take_along_axis(score,cut_indices,axis=1).max(-1,keepdims=True)
                flag = score>cut
                calls = (gate(z[0][:,dev],cut,"r15").sum(1) if arm in ROUTES else
                         np.full(len(perm),len(dev) if arm.startswith("pair") else 0))
                out[2*j+l,k] = np.stack([flag[:,tiny].sum(1),flag[:,neg].sum(1),
                                          flag[:,pos].sum(1),calls,prob])
    return out


def dist(x):
    lo,mid,hi = np.percentile(x,[5,50,95])
    return dict(mean=x.mean(),sd=x.std(),q05=lo,q50=mid,q95=hi,lo=x.min(),hi=x.max())


def contrast(x,y):
    signed = y-x
    return dict(mean_delta=signed.mean(),mad=np.abs(signed).mean(),
        p95_abs=np.percentile(np.abs(signed),95),different=np.mean(np.abs(signed)>1.e-12),
        reverse=np.mean(((x>1.e-12)&(y< -1.e-12))|((y>1.e-12)&(x< -1.e-12))))


def draw(job,p,rng,old):
    rows,h,g,refs = groups(p)
    cohort = original(p)
    cfg = read(job,p+".json")
    ids = [r["id"] for r in rows+h+cohort]
    assert cfg["ids"]==ids and all(r["official_pool"]=="train" for r in rows[:16]+cohort)
    with np.load(parent_file(job,p+".npz"),allow_pickle=False) as file:
        ix = np.r_[0:16,len(ids)-16:len(ids),16:len(rows)]
        raw = np.take(file["raw"],ix,axis=1)
    g["tidx"] = g["pos"][g["tiny"][g["pos"]]]
    control = simulate(raw,np.arange(32)[None],g)
    for j,cfg in enumerate(MAIN):
        for k,arm in enumerate(ARMS):
            for b,field in enumerate(FIELDS):
                assert abs(control[j,k,b,0]-float(old[p,cfg,arm][field]))<1.e-12
    order = rng.random((NMC,32)).argsort(axis=1,kind="stable")
    perm = np.hstack([np.sort(x,axis=1) for x in np.split(order,2,axis=1)])
    assert np.all(np.sort(perm,axis=1)==np.arange(32)[None])
    blocks = []
    for j in range(0,NMC,256):
        expired()
        blocks.append(simulate(raw,perm[j:j+256],g))
    v = np.concatenate(blocks,axis=-1)
    assert np.array_equal(v[0,:,4],v[1,:,4]) and np.array_equal(v[2,:,4],v[3,:,4])
    np.savez_compressed(OUT/(p+".npz"),order=perm.astype(np.uint8),draws=v)
    return v,perm,[ids[i] for i in ix[:32]]


def leverage(p,v,perm,ids):
    inc = np.zeros_like(perm,dtype=float)
    np.put_along_axis(inc,perm[:,:16],1.,axis=1)
    sign = inc/inc.sum(0)-(1-inc)/(1-inc).sum(0)
    answers = []
    for j,arm in enumerate(ARMS):
        for k,name in enumerate(LABELS):
            diff = v[k,j]@sign
            for i in range(32):
                answers.append(dict(product=p,arm=arm,configuration=name,source="T" if i<16 else "F",
                        idx=i%16,id=ids[i],n_in=int(inc[:,i].sum()),**dict(zip(FIELDS,diff[:,i]))))
    return answers


def main():
    job, = parents()
    old = {(r["product"],r["config"],r["arm"]):r for r in csv.DictReader(parent_file(job,"products.csv").open())}
    rng = np.random.default_rng(SEED)
    ident,agg,paired,effects,distances = [],[],[],[],[]
    for p in EXPAND:
        v,perm,ids = draw(job,p,rng,old)
        ident.extend(leverage(p,v,perm,ids))
        agg.append(v)
        print(p,flush=True)
    total = sum(agg)
    total[:,:,4] /= len(EXPAND)
    for p,v in zip((*EXPAND,"P1"),agg+[total],strict=True):
        for j,arm in enumerate(ARMS):
            for k,field in enumerate(FIELDS):
                for a,name in enumerate(LABELS):
                    distances.append(dict(product=p,arm=arm,configuration=name,metric=field,**dist(v[a,j,k])))
                for b,name in enumerate(("cut","standard","joint"),1):
                    effects.append(dict(product=p,arm=arm,change=name,metric=field,
                                        **contrast(v[0,j,k],v[b,j,k])))
        for left,right in PAIRS:
            d = v[:,list(ARMS).index(right)]-v[:,list(ARMS).index(left)]
            for k,field in enumerate(FIELDS):
                for a,b,name in ((0,1,"cut"),(0,2,"standard"),(0,3,"joint"),(1,2,"opposite")):
                    x,y = d[a,k],d[b,k]
                    row = dict(product=p,first=left,second=right,metric=field,change=name,
                               source=LABELS[a],dest=LABELS[b],**dist(x),**contrast(x,y),
                               positive=(x>1.e-12).mean(),negative=(x< -1.e-12).mean(),
                               both_positive=((x>1.e-12)&(y>1.e-12)).mean(),
                               both_negative=((x< -1.e-12)&(y< -1.e-12)).mean(),
                               dest_positive=(y>1.e-12).mean(),dest_negative=(y< -1.e-12).mean())
                    paired.append(row)
    table("allocation.csv",ident)
    table("intervals.csv",distances)
    table("changes.csv",effects)
    table("contrasts.csv",paired)
    save("summary.json",dict(source=job,replicates=NMC,seed=SEED,arms=list(ARMS),configurations=LABELS,
         products=EXPAND,metrics=FIELDS,control_checks=len(EXPAND)*len(MAIN)*len(ARMS)*len(FIELDS),
         pairing="Same workpiece split for all methods. Per-product independent random balanced assignment.",
         stored="N unconditioned partitions. Draws organized by normalization/threshold, method, measure, replicate.",
         attribution="Difference of means when a given normal enters A versus B, observational conditional on split."))


if __name__=="__main__":
    main()
