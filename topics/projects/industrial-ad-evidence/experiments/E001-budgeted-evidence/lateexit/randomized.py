"""DINO69d. Separate threshold mismatch from the value of selecting queries."""
from itertools import combinations,product
from functools import lru_cache
from math import comb
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from lateexit.collect import OPTIONS,FEATURES,standard,law
from reexpand.cutoffs import values
from scorecard import parents,read,table

SELECT=[i for i,(pair,scale,r,mode,cut) in enumerate(OPTIONS)
        if scale=="max" and cut=="refit" and (pair[1]=="map.11.12" or r==1)]
KEYS=("half","fp","micro")
GROUPS=("chosen","original","tickets_old","tickets_same","tickets_refit","uniform_refit","shuffle","shuffle_old")
NAMES=tuple(g+"_"+k for g in GROUPS for k in KEYS)+("calls","original_calls","uniform_calls")


@lru_cache(512)
def binomial(n,p):
    return np.array([comb(n,i)*p**i*(1-p)**(n-i) for i in range(n+1)])


def chance(scores,a,b,p,n=30,r=2):
    # A donor beating or tying the focal query under exactly one route is
    # Bernoulli(1-p) or Bernoulli(p). The 30 donors are drawn independently
    # of those assignments, without replacement from the 56.
    def counts(d):
        low=d[:,None]>=scores.ravel()
        return low
    x,y=counts(a),counts(b)
    z=np.column_stack(((x&y).sum(0),(x&~y).sum(0),(y&~x).sum(0)))
    levels,index=np.unique(z,axis=0,return_inverse=True)
    ranks=np.array(values(len(a),n,r))
    answer=[]
    for always,left,right in levels:
        weights=np.convolve(binomial(int(left),1-p),binomial(int(right),p))
        assert abs(weights.sum()-1)<1.e-12
        answer.append(weights@ranks[always:always+len(weights)])
    return np.asarray(answer)[index].reshape(scores.shape)


def verify():
    a=np.array([1,3,5,4,1,2])
    b=np.array([1,2,2,5,1,6])
    s=np.arange(8)
    for p in (0.,.1,.5,.8,1.):
        expected=np.zeros(len(s))
        for h in product((False,True),repeat=len(a)):
            m=np.where(h,b,a)
            w=p**sum(h)*(1-p)**(len(h)-sum(h))
            for c in combinations(m,4):
                expected+=w*(s>sorted(c)[-2])/comb(len(a),4)
        np.testing.assert_allclose(chance(s,a,b,p,4,2),expected,rtol=0,atol=1.e-13)


def prop(job):
    rates=[]
    for p in P:
        with np.load(parent_file(job,p+".npz")) as f:
            rates.append(f["panel"][:,:,0,:,FEATURES.index("calls")][:,SELECT].sum(-1))
    return np.sum(rates,axis=0)/506


def evaluate(item,original,data,idx,uniform,tiny,y):
    (early,late),_,r,mode,_=OPTIONS[idx]
    x,qx=data[early]
    z,qz=data[late]
    capped=np.minimum(x+r,z)
    if mode=="band":
        capped=np.maximum(capped,x-r)
    end=16+len(tiny)
    scores=np.vstack((x[16:end],z[16:end]))
    def given(m):
        c,w=law(m,"R30")
        return (scores[:,:,None]>c)@w
    p=item[:,FEATURES.index("calls")].mean()
    def trial(v,rates):
        a,b=rates
        alert=(1-v)*a+v*b
        return (1-v)*a*qx+v*b*qz,alert*~y,alert*tiny
    def measured(v,keys):
        return tuple(v[:,FEATURES.index(k)] for k in keys)
    def reroll(v):
        return trial(v,chance(scores,x[-56:],z[-56:],float(v)))
    old=given(z)
    matched=given(capped)
    # Validate the two extremes of the independent policy panel on the actual data.
    if idx==SELECT[0]:
        for j,(raw,v) in enumerate(((x,0.),(z,1.))):
            np.testing.assert_allclose(chance(scores,x[-56:],z[-56:],v),given(raw),atol=1.e-12,rtol=0)
    shufkeys=("shuffled","shuf_fp","shuf_micro")
    values=(*measured(item,KEYS),*measured(original,KEYS),*trial(p,old),*trial(p,matched),*reroll(p),*reroll(uniform),
            *measured(item,shufkeys),*measured(original,shufkeys),item[:,FEATURES.index("calls")],
            original[:,FEATURES.index("calls")],np.full(len(y),uniform))
    assert len(values)==len(NAMES)
    return np.column_stack(values)


def main():
    verify()
    job=parents()[0]
    cfg=read(job)
    uniform=prop(job)
    groups_values=[];rows=[]
    for p in P:
        dev=groups(p)[0][16:]
        ids=[v["id"] for v in dev]
        rows+=dev
        tiny=np.array([v["tiny"] for v in dev],bool)
        y=np.array([v["label"] for v in dev],bool)
        assert read(job,p+".json")["ids"]==ids
        with np.load(parent_file(job,p+".npz")) as f:
            saved=f["panel"][:,:,0]
        per=[]
        with np.load(parent_file(cfg["same"],p+".npz")) as aux:
            for fold,source in enumerate(cfg["jobs"]):
                expired()
                data={}
                with np.load(parent_file(source,p+".npz")) as raw:
                    for arm in ("b10","b11","map.10.11","map.11.12","image.11.12"):
                        f,stem=(aux,f"f{fold}.{arm}") if arm.startswith("image") else (raw,arm)
                        data[arm]=standard(f[stem+".s"],"max"),f[stem+".q"][:,1,1]
                part=[]
                for j,i in enumerate(SELECT):
                    assert OPTIONS[i-1]==(*OPTIONS[i][:-1],"original")
                    part.append(evaluate(saved[fold,i],saved[fold,i-1],data,i,uniform[fold,j],tiny,y))
                per.append(np.stack(part))
        a=np.stack(per)
        np.save(OUT/(p+".npy"),a)
        groups_values.append(a)
        print(p,len(dev),flush=True)
    panel=np.concatenate(groups_values,axis=2)
    np.testing.assert_allclose(panel[:,:,:,NAMES.index("calls")].sum(2),uniform*506,atol=1.e-9,rtol=0)
    observations=panel.mean(0)
    weights=bootstrap(rows).astype(float)
    summary=[];paired=[]
    for i,idx in enumerate(SELECT):
        (first,last),_,r,mode,_=OPTIONS[idx]
        tag=dict(first=first,last=last,r=r,policy=mode)
        m={k:observations[i,:,j] for j,k in enumerate(NAMES)}
        summary.append(dict(**tag,**{k:v.sum() for k,v in m.items()}))
        for alt in GROUPS[1:]:
            base="original" if alt=="shuffle_old" else "chosen"
            diff=np.column_stack([m[base+"_"+k]-m[alt+"_"+k] for k in KEYS])
            ci=np.percentile(weights@diff,[2.5,97.5],axis=0)
            row=dict(**tag,base=base,baseline=alt)
            for j,k in enumerate(KEYS):
                row[k]=diff[:,j].sum()
                row[k+"_lo"],row[k+"_hi"]=ci[:,j]
            paired.append(row)
    table("tickets.csv",summary)
    table("tickets_paired.csv",paired)
    save("summary.json",dict(job=job,keys=NAMES,options=SELECT,
        note="R30, conditional expectations. p equals the product-fold average on development. Diagnostic only. Independent tickets for donor and query."))


if __name__=="__main__":
    main()
