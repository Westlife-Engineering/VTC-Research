"""DINO23d. Equal original-pixel review cost with the same alarm.

Paired controls retain the threshold-dependent binary decision. Extra
high reads can only change positions. Shuffle the same number of extra
inspections uniformly within product among the early stops, analytically.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_pixels
from mapfusion.area import covered
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import gate,cutoff_law

BUDGET=(512,1024,2048,4096,8192)
HIGH=("high","shape25","shape50")
POLICY=("never","need","positive","uniform","all")


def calls(x,cuts,dev,kind):
    need=gate(x,cuts[:,None],"r15")
    yes=x-1.5>cuts[:,None]
    assert not (need&yes).any()
    if kind=="never":
        return np.zeros_like(need,float),need
    if kind=="all":
        use=np.ones_like(need)
    if kind=="positive":
        use=need|yes
    if kind=="need":
        use=need
    if kind=="uniform":
        num=yes[:,dev].sum(1)
        denom=(~need[:,dev]).sum(1)
        rate=np.divide(num,denom,out=np.zeros(len(num)),where=denom>0)
        use=np.where(need,1.,rate[:,None])
        assert np.allclose(use[:,dev].sum(1),(need|yes)[:,dev].sum(1))
    return use.astype(float),use.astype(float)


def evaluate(job,p,low,high):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(job,p+".json")["ids"]
    with np.load(parent_file(job,p+".npz")) as data:
        x=data["x"]
        s=data["mean.bound.s"]
        flag=data["mean.bound.alarm"]
        tiny=data["tiny"]
        loc={k:data[k+".pos"][tiny] for k in HIGH}
        loc["first"]=data["first"][tiny]
        assert np.array_equal(tiny,g["pos"][g["tiny"][g["pos"]]])
        assert np.array_equal(flag,s>max(s[:16]))
        assert np.array_equal(data["mean.bound.call"],gate(x,max(s[:16]),"r15"))
    dev=np.arange(16,len(rows))
    neg=g["neg"]
    raw={}
    for i,j in enumerate(tiny):
        expired()
        r=rows[j]
        y,xx=mask_pixels(r["mask_path"],r["mask_sha256"])
        mask=1024*y+xx
        assert 0<len(mask)==r["mask_pixels"]
        raw.setdefault("pixels",[]).append(len(mask))
        for k,ix in loc.items():
            n=(low if k=="first" else high)//14
            raw.setdefault(k,[]).append(covered(ix[i],n,mask,BUDGET))
    raw={k:np.array(v) for k,v in raw.items()}
    np.savez_compressed(OUT/(p+".npz"),tiny=tiny,**raw)
    save(p+".json",dict(ids=ids,tiny=tiny.tolist(),budget=BUDGET))
    counts=raw.pop("pixels")
    assert all((np.diff(v,axis=1)>=0).all() and (v<=counts[:,None]).all() for v in raw.values())
    v,mass=cutoff_law(s[neg])
    # Row zero is the fixed fitted threshold. Rows 1: are the exact m14 integration.
    cuts=np.r_[max(s[:16]),v]
    pos=(s[tiny]>cuts[:,None])
    assert np.array_equal(pos[0],flag[tiny])
    use={mode:calls(x,cuts,dev,mode) for mode in POLICY}
    pairs=[]
    for idx,cost in enumerate(BUDGET):
        fractions={k:v[:,idx]/counts for k,v in raw.items()}
        truth={k:(val>0).astype(float) for k,val in fractions.items()}
        major={k:(val>=.5).astype(float) for k,val in fractions.items()}
        def value(which,mode,k):
            u=use[mode][0][:,tiny]
            return u*which[k]+(1-u)*which["first"]
        def prob(y):
            return (mass@y[1:]).mean()
        ref=value(truth,"need","high")
        for k in HIGH:
            for mode in POLICY:
                if mode=="never" and k!="high":
                    continue
                hit=value(truth,mode,k)
                capture=value(fractions,mode,k)
                maj=value(major,mode,k)
                n=use[mode][1]
                assert n.shape==(len(cuts),len(x))
                if mode=="positive":
                    assert np.array_equal(pos*hit,pos*value(truth,"all",k))
                if mode=="uniform":
                    # On positive stops, the reference is always first-only.
                    # On requested cases use is deterministic. Thus positive and
                    # negative parts give exact expected gains and losses.
                    np.testing.assert_allclose(n[:,dev].sum(1),use["positive"][1][:,dev].sum(1))
                delta=hit-ref
                gain=np.maximum(delta,0.)*pos
                loss=np.maximum(-delta,0.)*pos
                joint=hit*pos
                arm=f"{k}.{mode}.a{cost}"
                pairs.append(dict(arm=arm,product=p,report=k,mode=mode,area=cost,
                    tiny=len(tiny),micro=pos[0].sum(),fp=flag[neg].sum(),calls=n[0,dev].sum(),
                    normal_calls=n[0,neg].sum(),hit=hit[0].sum(),joint=joint[0].sum(),
                    up=gain[0].sum(),down=loss[0].sum(),half=(maj[0]*pos[0]).sum(),
                    m14=prob(pos),m14_joint=prob(joint),m14_gain=prob(gain),m14_loss=prob(loss),
                    m14_capture=prob(pos*capture),m14_major=prob(pos*maj),
                    m14_ncall=(mass@n[1:,dev]).sum(),m14_neg=(mass@n[1:,neg]).sum()))
    return pairs


def aggregate(by):
    out=[]
    keys=("arm","report","mode","area")
    for arm in dict.fromkeys(a["arm"] for a in by):
        rows=[a for a in by if a["arm"]==arm]
        assert [a["product"] for a in rows]==list(P)
        d={k:rows[0][k] for k in keys}
        for k in rows[0]:
            if k in (*keys,"product"):
                continue
            v=np.array([r[k] for r in rows])
            d[k]=np.mean(v) if k.startswith("m14") and not k.startswith("m14_n") else v.sum()
        z=np.array([r["m14_gain"]-r["m14_loss"] for r in rows])
        d.update(better=(z>1.e-12).sum(),worse=(z< -1.e-12).sum(),
                 loo_min=(z.sum()-z.max())/5,loo_max=(z.sum()-z.min())/5)
        out.append(d)
    return out


def main():
    job=parents()[0]
    info=read(job)
    by=[r for p in P for r in evaluate(job,p,info["low"],info["high"])]
    macro=aggregate(by)
    table("by.csv",by)
    table("macro.csv",macro)
    table("fixed.csv",[r for r in by if r["area"]==2048])
    dump_metrics([metric("DINO23d","six-dev",r["arm"],"m14_joint",r["m14_joint"],"ratio","macro.csv") for r in macro])
    save("summary.json",dict(source=job,low=info["low"],high=info["high"],arms=len(macro),areas=BUDGET,
          scope="Fixed mean.bound decision. Report high or aligned peak centers on requested images.",
          rule="First A distinct original pixels nearest either center. Ties to smallest raster index.",
          policy="never reports low even if high required. positive also calls on positive stops. all on every image.",
          uniform="Keep original requests. Randomly add same number of calls as positive among same-product stops.",
          m14="New gate at every negative cut. ncall and neg are expected totals. Gain and loss vs need-high."))


if __name__=="__main__":
    main()
