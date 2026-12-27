"""W02. Measure sensitivity using already-seen development normals and H02 readouts only."""
import csv
import itertools
from math import comb
import numpy as np
from common import PRODUCTS,EXPAND,expired,save,parent_file
from evidence.verify import groups
from scorecard import read,parents,table

H02="20261226T205602Z-gpu39-eea37d2464d843599c43beb9758a8290"
FIX=("stop","only672")
ARMS=FIX+("always","band")


def probability(v,normal,m=14,same=False):
    n=len(normal)-int(same)
    assert n>=m
    if same:
        assert np.array_equal(v,normal)
    # A same-pool query is not eligible for its own threshold.
    # Strict comparison removes the query from the favorable count even with ties.
    return np.array([comb(int((normal<z).sum()),m)/comb(n,m) for z in v])


def ranks(p,arm,x,neg,pos,tiny):
    low=x[:16]
    high=x[neg]
    d=high[:,None]-low
    out=dict(product=p,arm=arm,n_normal=len(neg),n_all=len(pos),n_tiny=len(tiny),
             dev_over_fit=float(((d>0)+.5*(d==0)).mean()),ties=int((d==0).sum()),
             dev_z_mean=float(high.mean()),dev_z_sd=float(high.std()),
             fit_top=float(low.max()),dev_top=float(high.max()),dev_above_fit_top=int((high>low.max()).sum()))
    for name,idx in (("fp",neg),("tp",pos),("micro",tiny)):
        fit=probability(x[idx],low)
        own=probability(x[idx],high,same=name=="fp")
        out.update({name+"_from_train":float(fit.sum()),name+"_from_test":float(own.sum()),
                    name+"_from_train_rate":float(fit.mean()),name+"_from_test_rate":float(own.mean())})
        if name=="fp" and len(set(high))==len(high):
            assert abs(own.mean()-1/15)<1e-12
    return out


def refit(first,last,keep):
    def z(x):
        m=x[keep]
        assert (m.std(axis=1)>1e-8).all()
        return (x[None,:]-m.mean(axis=1,keepdims=True))/m.std(axis=1,keepdims=True)
    a=z(first)
    b=z(last)
    joint=(a+b)/2
    bound=np.take_along_axis(a,keep,axis=1).max(axis=1,keepdims=True)
    action=np.abs(a-bound)<=1
    off=np.zeros_like(action)
    return dict(stop=(a,off),only672=(b,~off),always=(joint,~off),band=(np.where(action,joint,a),action))


def run_product(p,expected):
    rows,h,g,_=groups(p)
    prev=read(H02,p+".json")
    assert prev["ids"]==[r["id"] for r in rows+h]
    n=len(rows)
    assert all(r["role"]=="trainfit" and r["official_pool"]=="train" for r in rows[:16])
    assert all(r["role"]=="dev" and r["official_pool"]=="test" for r in rows[16:])
    neg,pos=g["neg"],g["pos"]
    tiny=pos[g["tiny"][pos]]
    raw={arm:np.array(prev["scores"]["b20/"+arm])[:n] for arm in ARMS}
    first,last=raw["stop"],raw["only672"]
    assert all(abs(x[:16].mean())<1e-9 and abs(x[:16].std()-1)<1e-9 for x in (first,last))
    order=[ranks(p,arm,raw[arm],neg,pos,tiny) for arm in FIX]
    all16=refit(first,last,np.arange(16)[None])
    keep=np.array(list(itertools.combinations(range(16),14)))
    assert keep.shape==(120,14)
    reduced=refit(first,last,keep)
    sensitivity=[]
    for arm in ARMS:
        init=raw[arm]
        key="b20/"+arm
        go=np.isin(np.arange(n),prev["calls"][key])
        assert np.array_equal(go,all16[arm][1][0])
        assert np.max(abs(all16[arm][0][0]-init))<1e-10
        prior=init>init[:16].max()
        assert np.array_equal(prior,all16[arm][0][0]>all16[arm][0][0,:16].max())
        z,take=reduced[arm]
        cut=np.take_along_axis(z,keep,axis=1).max(axis=1,keepdims=True)
        flag=z>cut
        row=dict(product=p,arm=arm,n_dev=n-16,n_normal=len(neg),n_all=len(pos),n_tiny=len(tiny))
        for label,ix in (("fp",neg),("tp",pos),("micro",tiny),("calls",np.arange(16,n))):
            baseline,act=(go,take) if label=="calls" else (prior,flag)
            origin=baseline[ix]
            values=act[:,ix]
            num=values.sum(axis=1)
            assert int(origin.sum())==int(expected[p,key][label])
            up=(values&~origin).sum(axis=1)
            down=(~values&origin).sum(axis=1)
            assert np.array_equal(num,origin.sum()+up-down)
            row.update({label+"_16":int(origin.sum()),label+"_14":float(num.mean()),
                        label+"_min":int(num.min()),label+"_max":int(num.max()),
                        label+"_up":float(up.mean()),label+"_down":float(down.mean()),
                        label+"_unstable":int((values!=origin).any(axis=0).sum())})
            if arm in FIX and label!="calls":
                old=order[FIX.index(arm)][label+"_from_train"]
                assert abs(old-num.mean())<1e-10 and down.max()==0
        sensitivity.append(row)
    return order,sensitivity


def combine(data,which):
    out=[]
    for arm in sorted({r["arm"] for r in data}):
        sub=[r for r in data if r["arm"]==arm]
        assert len(sub)==6
        q=dict(arm=arm)
        for k,v in sub[0].items():
            if k in ("product","arm"):
                continue
            if which=="shift":
                if k in ("fit_top","dev_top","dev_z_mean","dev_z_sd"):
                    continue
                mean=k=="dev_over_fit" or k.endswith("_rate")
            else:
                if k.endswith(("_min","_max")):
                    continue
                mean=False
            q[k]=float(np.mean([r[k] for r in sub])) if mean else sum(r[k] for r in sub)
        assert (q["n_tiny"],q["n_normal"],q["n_all"])==(213,231,275)
        out.append(q)
    return out


def main():
    assert parents()[0]==H02
    with parent_file(H02,"product.csv").open() as f:
        expected={(r["product"],r["arm"]):r for r in csv.DictReader(f)}
    shift=[]
    delete=[]
    for p in PRODUCTS+EXPAND:
        expired()
        rank,sensitivity=run_product(p,expected)
        shift.extend(rank)
        delete.extend(sensitivity)
    table("source.csv",shift)
    table("delete.csv",delete)
    total=combine(shift,"shift")
    sensitivity=combine(delete,"delete")
    table("source-total.csv",total)
    table("delete-total.csv",sensitivity)
    save("summary.json",dict(source=total,refits=sensitivity,cohort="six-product development only",
         scope="H02 development score exports. No independent calibration, no holdout, no hidden scoring.",
         methods="all 120 within-product delete-two fits; exact expectation over hypothetical 14 normal thresholds"))


if __name__=="__main__":
    main()
