"""D36e. Exchange decision layer and returned pixels while preserving thresholds."""
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from depthbudget.design import Arm,data,derive
from evidence.verify import groups
from scorecard import parents,read,table
from semanticpair.fair_score import joint


def outcomes(a,raw,tiny,neg,values):
    cut,mass,x,z,flag,req=derive(a,raw,neg)
    early=values[a.first]
    late=values[a.last]
    cover=np.where(req[:,tiny],late,early)
    good=flag[:,tiny]&(cover>=.5)
    return dict(cut=cut,mass=mass,x=x,z=z,flag=flag,req=req,good=good,cover=cover)


def swap(a,d,values,neg,tiny,r):
    k=f"{a.side}.{a.key}.{r}"
    f=d["flag"];m=d["mass"]
    yes=f[:,tiny];pos=values[k]
    before=d["good"];after=yes&(pos>=.5)
    call=f&(r!=a.depth)
    # Querying an earlier layer after a deeper decision needs a second search,
    # but no second pass if that single intermediate activation is kept.
    h=call.mean(1)*max(0,r-a.depth)+a.depth
    return dict(side=a.side,key=a.key,judge=a.depth,report=r,
        micro=yes[0].sum(),fp=f[0,neg].sum(),calls=call[0].sum(),normal=call[0,neg].sum(),
        half=after[0].sum(),hit=(yes[0]&(pos>0)).sum(),up=(after[0]&~before[0]).sum(),
        down=(before[0]&~after[0]).sum(),raw_half=(pos>=.5).sum(),m14=m@yes[1:].mean(1),
        m14_calls=m@call[1:].mean(1),m14_blocks=m@h[1:],m14_half=m@after[1:].mean(1),
        m14_up=m@(after[1:]&~before[1:]).mean(1),m14_down=m@(before[1:]&~after[1:]).mean(1))


def comparative(a,d,deep,values,neg,tiny):
    m=d["mass"]
    mass=joint(d["z"][neg],deep["z"][neg])
    np.testing.assert_allclose(mass.sum(0),m)
    np.testing.assert_allclose(mass.sum(1),m)
    new=d["good"]
    base=deep["good"]
    common=np.einsum("ab,ai,bi->",mass,new[1:].astype(float),base[1:].astype(float),optimize=True)/len(tiny)
    h=d["x"]>d["cut"]
    f=d["flag"];q=d["req"]
    share=q.mean(1)
    # Uniformly sample a subset of the same per-product size as required.
    # Marginal probability of each item is that common share, even at ties.
    def toss(v,w):
        return (1-share)*v.mean(1)+share*w.mean(1)
    sham=toss(h[:,tiny]&(values[a.first]>=.5),f[:,tiny]&(values[a.last]>=.5))
    expected=toss(h[:,tiny],f[:,tiny])
    # At a replayed threshold, expected FP on all dev negatives is descriptive
    # only because the same negatives supplied the shadow threshold.
    return dict(arm=a.name,half=new[0].sum(),up=(new[0]&~base[0]).sum(),down=(base[0]&~new[0]).sum(),
        shuffled_half=sham[0]*len(tiny),shuffled_micro=expected[0]*len(tiny),
        shuffled_fp=toss(h[:,neg],f[:,neg])[0]*len(neg),m14=m@f[1:,tiny].mean(1),
        m14_half=m@new[1:].mean(1),m14_up=m@new[1:].mean(1)-common,
        m14_down=m@base[1:].mean(1)-common,m14_shuffled=m@sham[1:],m14_micro_shuffled=m@expected[1:],
        m14_calls=m@share[1:],m14_blocks=a.depth+(12-a.depth)*(m@share[1:]))


def pool(rows,fields):
    out=[]
    for key in dict.fromkeys(tuple(r[k] for k in fields) for r in rows):
        d=[r for r in rows if tuple(r[k] for k in fields)==key]
        assert len(d)==6
        x=dict(zip(fields,key,strict=True))
        for k in d[0]:
            if k not in x and k!="product":
                x[k]=(np.mean if k.startswith("m14") else np.sum)([r[k] for r in d])
        out.append(x)
    return out


def main():
    prior,job=parents()[:2]
    assert read(prior)["source"]==job
    with parent_file(prior,"by.csv").open() as f:
        old={(v["product"],v["arm"]):v for v in csv.DictReader(f)}
    pairs=[];actions=[]
    for p in P:
        expired()
        ids,raw,_,where=data(p,job)
        dev=groups(p)[0][16:]
        assert ids[16:]==[r["id"] for r in dev]
        neg=np.array([i for i,r in enumerate(dev) if not r["label"]])
        with np.load(parent_file(prior,p+".npz")) as f:
            tiny=f["tiny"]
            values={k:f[k][:,1] for k in where}
        for s in (588,784):
            for key in ("far32","g2"):
                deep=outcomes(Arm(s,12,key),raw,tiny,neg,values)
                for j in (6,9,11,12):
                    a=Arm(s,j,key)
                    one=outcomes(a,raw,tiny,neg,values)
                    for r in (6,9,11,12):
                        pair=swap(a,one,values,neg,tiny,r)
                        if j==r:
                            verify(pair,old[p,a.name])
                        pairs.append(dict(product=p,**pair))
                    if j==12:
                        continue
                    for mode in ("r05","r15","veto","rescue"):
                        b=Arm(s,j,key,mode,"need")
                        data_b=outcomes(b,raw,tiny,neg,values)
                        x=comparative(b,data_b,deep,values,neg,tiny)
                        verify(x,old[p,b.name])
                        actions.append(dict(product=p,**x))
    table("swaps_by.csv",pairs)
    table("swaps.csv",pool(pairs,("side","key","judge","report")))
    table("choice_by.csv",actions)
    table("choice.csv",pool(actions,("arm",)))
    save("summary.json",dict(source=prior,job=job,pairs=len(pairs),actions=len(actions)))


def verify(x,prev):
    for k in ("half","m14","m14_half"):
        assert np.isclose(x[k],float(prev[k]))

if __name__=="__main__":
    main()
