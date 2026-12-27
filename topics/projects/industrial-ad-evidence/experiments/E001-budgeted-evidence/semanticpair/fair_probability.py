"""C17e. Distribute matched operating points across six products, without sampling."""
import csv
import math
from collections import defaultdict
import numpy as np
from common import OUT,expired,save,parent_file
from evidence.verify import groups
from semanticpair.fair_score import joint,P,FIX
from scorecard import parents,read,table

MIX="need.mix.early"
RAY="588b12f.ray.all"
BASE="588b12f.old.all"
PAIRS=((RAY,MIX),(BASE,MIX),("784b12f.old.all",MIX),("wide.old.early",MIX),(RAY,BASE))


def mass(d,weights):
    scale=d.min()
    v=np.bincount((d-scale).ravel(),weights=weights.ravel())
    assert np.isclose(v.sum(),1.)
    return {int(i+scale):v[i] for i in np.flatnonzero(v)}


def merge(parts,steps):
    out={0:1.}
    for part,step in zip(parts,steps,strict=True):
        tmp=defaultdict(float)
        for j,w in part.items():
            for k,z in out.items():
                tmp[j*step+k]+=w*z
        out=dict(tmp)
    assert abs(sum(out.values())-1.)<1.e-12
    return out


def summarize(d,scale):
    i=np.array(sorted(d))
    prob=np.array([d[k] for k in i])
    z=i/scale
    lo,med,hi=z[np.searchsorted(prob.cumsum(),[.025,.5,.975])]
    return dict(win=prob[i>0].sum(),tie=prob[i==0].sum(),loss=prob[i<0].sum(),
                mean=prob@z,lo=lo,med=med,hi=hi)


def product(p,score,job,check):
    rows=groups(p)[0]
    neg=np.flatnonzero([not r["label"] for r in rows[16:]])
    t=np.flatnonzero([r["label"] and r["tiny"] for r in rows[16:]])
    with np.load(parent_file(score,p+".npz")) as a:
        assert np.array_equal(t,a["tiny"])
        quality={k:a[k][1:,:,1]>=.5 for pair in PAIRS for k in pair}
    with np.load(parent_file(read(job)["fixed"],p+".npz")) as base:
        scores={k:base[k+".score"][16:len(rows)] for k in (*FIX,"mean")}
    def fetch(key):
        src=key.split(".")[0]
        z=scores[src if src in FIX else "mean"]
        cuts=np.sort(z[neg])[13:,None]
        return z[neg],(z[t]>cuts).astype(int),quality[key].astype(int)
    result={}
    for a,b in PAIRS:
        x,alarm,u=fetch(a)
        y,other,v=fetch(b)
        pmf=joint(x,y)
        delta=u.sum(1)[:,None]-v.sum(1)
        common=u@other.T-alarm@v.T
        split={"total":delta,"shared":common,"solo":delta-common}
        assert np.all(u<=alarm) and np.all(v<=other)
        baseline=check[p,a,b]
        for key,z in split.items():
            result[a,b,key]=mass(z,pmf)
            goal={"total":float(baseline["m14_delta"]),"shared":float(baseline["m14_shared_delta"]),
                  "solo":float(baseline["m14_solo"])-float(baseline["m14_ref_solo"])}[key]
            assert abs(summarize(result[a,b,key],len(t))["mean"]-goal)<1.e-12
    return len(t),result


def main():
    score,job=parents()[:2]
    assert read(score)["source"]==job
    with parent_file(score,"paired.csv").open() as f:
        check={(r["product"],r["arm"],r["ref"]):r for r in csv.DictReader(f)}
    loads=[product(p,score,read(job)["job"],check) for p in P]
    sizes=[i for i,_ in loads]
    common=math.lcm(*sizes)
    steps=[common//n for n in sizes]
    summary=[];source=[];by=[]
    for key in loads[0][1]:
        expired()
        a,b,mode=key
        marg=[v[key] for i,v in loads]
        for p,n,m in zip(P,sizes,marg,strict=True):
            by.append(dict(product=p,arm=a,ref=b,part=mode,n=n,**summarize(m,1)))
        for label,scale,weights in (("count",1,[1]*len(P)),("macro",common*len(P),steps)):
            d=merge(marg,weights)
            summary.append(dict(arm=a,ref=b,part=mode,kind=label,**summarize(d,scale)))
            for k,v in sorted(d.items()):
                source.append(dict(arm=a,ref=b,part=mode,kind=label,k=k,scale=scale,mass=v))
            print(a,b,mode,label,summary[-1]["mean"],summary[-1]["win"],flush=True)
    table("summary.csv",summary)
    table("by.csv",by)
    table("law.csv",source)
    save("summary.json",dict(score=score,job=job,sizes=sizes,common=common,pairs=PAIRS,n=len(summary)))

if __name__=="__main__":
    main()
