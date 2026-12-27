"""W13. Exact paired decisions using all size-14 normal subsets via a joint CDF."""
from itertools import combinations
from math import comb
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from decision.sequence import decisions,reference,BLOCKS
from pools.replay import ALL,ARMS,ARMS4,SPECS,aggregate,scale,source
from scale.score import alerts
from scorecard import dump_metrics,metric,parents,read,table

COMPARISONS=dict(tri12=["full12_20","clip12_100","only8","only12","only16","only20"],
                 clip12_100=["full12_20","only12","only16","only20"],
                 clip16_50=["full16_23","only16","only23"],
                 four_wide=["full16_23","clip16_50","only12","only16","tri12"])


def probability(a,b,omit):
    """P(row i maximizes a, column j maximizes b). Stable normal ID breaks ties."""
    n=len(a)
    assert len(b)==n and n>=15 and len(omit)==n+1
    ix=np.zeros((n,n),np.int64)
    cols=b.argsort()[a]
    ix[np.arange(n),cols]=1
    # omit[0] is no omission. The remaining n cases omit one normal, in normal ID order.
    table=np.broadcast_to(ix,(n+1,n,n)).copy()
    table[a+1,np.arange(n),cols]=0
    counts=table.cumsum(1).cumsum(2)
    cdf=np.array([comb(k,14) for k in range(n+1)],np.int64)[counts]
    mass=np.diff(np.diff(cdf,axis=1,prepend=0),axis=2,prepend=0)
    assert np.all(mass>=0)
    assert np.array_equal(mass.sum((1,2)),np.array([comb(k,14) for k in omit]))
    if n<=16:
        # Exhaustive independent regression in both small P0 groups.
        subsets=np.asarray(list(combinations(range(n),14)))
        r=a.argsort()[subsets].max(1)
        c=b.argsort()[subsets].max(1)
        for i in range(n+1):
            mask=np.all(subsets!=i-1,axis=1)
            identity=np.bincount(n*r[mask]+c[mask],minlength=n*n).reshape(n,n)
            assert np.array_equal(identity,mass[i])
    return mass/cdf[:,-1:,-1:]


def arrays(z,arm,dev,neg,ix):
    pair,guards=SPECS[arm]
    y=reference(z,pair,guards)
    order=np.argsort(y[neg],kind="stable")
    threshold=y[neg[order]]
    flag,d,r=decisions({j:u[dev,None] for j,u in z.items()},threshold[None],pair,guards)
    assert np.array_equal(flag,y[dev,None]>threshold)
    return dict(order=order,flag=flag,depth=d,reads=r,scores=y,beat=y[ix["tiny"],None]>y[neg])


def first_order(t,q,omitted,positions):
    n=len(omitted)-1
    marg=probability(q["order"],q["order"],omitted).sum(2)
    def ev(v):
        return np.sum(v*marg[positions],axis=1)
    decision=ev(q["flag"])
    depth=ev(q["depth"])
    readout=ev(q["reads"])
    tiny=t["tiny"]-16
    pos=t["pos"]-16
    neg=t["neg"]-16
    assert np.max(abs(decision[tiny]-alerts(q["beat"],14)))<1e-12
    assert abs(decision[neg].mean()-1/15)<1e-12
    r=dict(n=len(positions),n_pos=len(pos),n_neg=n,n_tiny=len(tiny),m14=decision[tiny].mean(),
           micro=decision[tiny].sum(),fp=decision[neg].sum(),tp=decision[pos].sum(),
           blocks=depth.sum(),reads=readout.sum(),exp14_blocks_pos=depth[pos].sum(),
           exp14_blocks_neg=depth[neg].sum(),exp14_reads_pos=readout[pos].sum(),
           exp14_reads_neg=readout[neg].sum())
    for d in BLOCKS:
        r["exit"+str(d)]=ev(q["depth"]==d).sum()
    return r


def paired(t,a,b,omitted,positions):
    mass=probability(a["order"],b["order"],omitted)[positions]
    def ev(v):
        return np.sum(v*mass,axis=(1,2))
    depth=b["depth"][:,None,:]-a["depth"][:,:,None]
    reads=b["reads"][:,None,:]-a["reads"][:,:,None]
    x=a["flag"][:,:,None]
    y=b["flag"][:,None,:]
    gain=ev(~x&y);loss=ev(x&~y)
    tiny=t["tiny"]-16
    neg=t["neg"]-16
    both=alerts(a["beat"]&b["beat"],14)
    assert np.max(abs(gain[tiny]-(alerts(b["beat"],14)-both)))<1e-12
    assert np.max(abs(loss[tiny]-(alerts(a["beat"],14)-both)))<1e-12
    assert abs((gain[neg]-loss[neg]).sum())<1e-12
    return dict(n=len(positions),n_tiny=len(tiny),n_neg=len(neg),micro_up=gain[tiny].sum(),
                micro_down=loss[tiny].sum(),fp_up=gain[neg].sum(),fp_down=loss[neg].sum(),
                earlier=ev(depth<0).sum(),later=ev(depth>0).sum(),fewer=ev(reads<0).sum(),
                more=ev(reads>0).sum(),blocks=ev(depth).sum(),reads=ev(reads).sum(),
                same_depth_changed_alarm=ev((depth==0)&(x!=y)).sum(),switch_alarm=ev(x!=y).sum(),
                identical_choice=ev((depth==0)&(x==y)).sum(),
                m14_diff=(gain[tiny]-loss[tiny]).mean())


def main():
    w12,w11,u22=parents()
    assert read(w12)["u22"]==u22 and read(w12)["w11"]==w11
    with parent_file(u22,"product.csv").open() as f:
        baseline={(v["product"],v["arm"]):v for v in csv.DictReader(f) if v["model"]=="7B"}
    levels=[];moves=[];verified=0
    for p in P:
        expired()
        rows,g,raw,index,_=source(w11,p)
        # Dev starts immediately after the 16 trainfit controls. Fit controls never enter the random cut.
        dev=np.arange(16,len(rows))
        pos,neg=g["pos"],g["neg"]
        t=dict(pos=pos,neg=neg,tiny=pos[g["tiny"][pos]])
        n=len(neg)
        omitted=[n]+[n-1]*n
        positions=np.zeros(len(dev),int)
        positions[neg-16]=np.arange(n)+1
        records=read(w12,p+".json")
        assert records["ids"]==[r["id"] for r in rows]
        groups={};meta={}
        for pool in "TF":
            z=scale(raw,index[pool])
            for arm in ALL:
                q=arrays(z,arm,dev,neg,t)
                assert q["scores"][:len(rows)].tolist()==records["report"][arm+"."+pool+pool]["y"]
                groups[pool,arm]=q
                row=first_order(t,q,omitted,positions)
                if pool=="T" and arm in ARMS:
                    for k in ("m14","exp14_blocks_pos","exp14_blocks_neg","exp14_reads_pos","exp14_reads_neg"):
                        assert abs(row[k]-float(baseline[p,arm][k]))<1e-8
                    verified+=1
                meta[pool,arm]=row
                levels.append(dict(product=p,pool=pool,arm=arm,**row))
        pairs=[(("T",arm),("F",arm)) for arm in ALL]
        pairs.extend(((pool,k),(pool,arm)) for pool in "TF" for arm in ARMS4 for k in COMPARISONS[arm])
        for a,b in pairs:
            stats=paired(t,groups[a],groups[b],omitted,positions)
            for field in ("blocks","reads"):
                assert abs(stats[field]-(meta[b][field]-meta[a][field]))<1e-8
            assert abs(stats["m14_diff"]-(meta[b]["m14"]-meta[a]["m14"]))<1e-12
            moves.append(dict(product=p,left=".".join(a),right=".".join(b),**stats))
    macro=list(aggregate(levels,["pool","arm"],("m14",)))
    shifts=list(aggregate(moves,["left","right"],("m14_diff",)))
    for name,items in [("levels",levels),("summary",macro),("moves",moves),("changes",shifts)]:
        table("w13-"+name+".csv",items)
    assert verified==54
    dump_metrics([metric("W13","six-dev",r["arm"]+"."+r["pool"],"m14_blocks",r["blocks_mean"],"blocks","w13-summary.csv")
                  for r in macro if r["cohort"]=="six"])
    save("summary.json",dict(w12=w12,checked=verified,n=506,pairs=len(moves),comparisons=COMPARISONS,
                             method="Joint maxima via mixed finite differences of hypergeometric CDF.",
                             exhaustive="all joint maxima and omitted normal cases for both P0 groups"))


if __name__=="__main__":
    main()
