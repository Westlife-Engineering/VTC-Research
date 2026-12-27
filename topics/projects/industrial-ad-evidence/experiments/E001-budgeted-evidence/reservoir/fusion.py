"""DINO29d1. Swap reference sets across the two scales independently.

Retain the precise observations required by an already frozen local head.
All maps and candidate sites are built without accessing any mask.
"""
from itertools import product
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from frontier.quality import median
from mapfusion.pair import resize
from peakspace.peaks import select
from reservoir.screen import panel,field
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import formula,gate,summarize
from subpatch.online import neighborhoods

BLOCKS={f"{n}x{i}":"block"+str(n)+"."+str(i) for n in (8,16,32,64) for i in range(64//n)}


def design():
    small=[k for k in BLOCKS if k.startswith("8x")]
    big="64x0"
    return list(dict.fromkeys([*product(small,small),*((k,k) for k in BLOCKS),
          *((k,big) for k in BLOCKS),*((big,k) for k in BLOCKS)]))


def get_maps(run,p,prefix):
    cfg=read(run)
    side=cfg["side"]
    n=side//14
    rows,h,g,info,cube=panel(cfg["job"],p)
    assert info["side"]==side
    names=read(run,p+".json")
    assert names["ids"]==info["ids"] and names["refs"]==info["refs"]
    mode="g2" if prefix=="lo" else "far32"
    z={}
    data={}
    with np.load(parent_file(run,p+".npz")) as a:
        for k,tag in BLOCKS.items():
            d=field(cube[64:],a[tag+".sel"])
            peak=select(d,n,mode)
            x=peak.score
            np.testing.assert_array_equal(x,a[tag+".raw"])
            np.testing.assert_array_equal(peak.positions,a[tag+".ix"])
            data[k+".score"]=standard(x)
            np.testing.assert_array_equal(data[k+".score"],a[tag+".score"])
            z[k]=((d.astype(float)-x[:16].mean())/x[:16].std()).reshape(len(x),n,n)
            sel=peak.positions
            data[k+".ix"]=sel
            data[k+".center"]=a[tag+".center"]
            data[k+".z"]=neighborhood(z[k],sel)
    return rows,h,g,info,z,data


def neighborhood(z,ix):
    n=z.shape[1]
    return z.reshape(len(ix),-1)[np.arange(len(ix))[:,None,None],neighborhoods(n)[ix]]


def compare(p,low,high,fixed):
    rows,h,g,cfg,coarse,a=get_maps(low,p,"lo")
    _,_,_,cfh,fine,b=get_maps(high,p,"hi")
    m,n=cfg["side"]//14,cfh["side"]//14
    assert cfg["ids"]==cfh["ids"]==read(fixed,p+".json")["ids"] and cfg["refs"]==cfh["refs"]
    data={"lo."+k:v for k,v in a.items()}
    data.update({"hi."+k:v for k,v in b.items()})
    scores=[]
    dev=np.arange(16,len(rows))
    tiny=g["pos"][g["tiny"][g["pos"]]]
    ref={}
    for key,j in design():
        expired()
        name=key+"_"+j
        x,y=a[key+".score"],b[j+".score"]
        s=formula(x,y,"r15")
        field=.5*(resize(coarse[key],n,"near")+fine[j])
        pk=select(field.reshape(len(x),-1),n,"far32")
        ix=pk.positions
        loc=median(field,ix,n)
        data[name+".ix"]=ix
        data[name+".z"]=neighborhood(field,ix)
        data[name+".center"]=loc
        data[name+".score"]=s
        data[name+".shape"]=pk.score
        if name=="8x0_8x0" and (m,n)==(20,56):
            with np.load(parent_file(fixed,p+".npz")) as f:
                np.testing.assert_array_equal(loc,f["shape50.median.ix"])
                np.testing.assert_allclose(s,f["mean.score"],rtol=0,atol=1.e-12)
        perf,flag,_,_=summarize(s,g,rows)
        if j not in ref:
            ref[j]=summarize(y,g,rows)
        ctrl=ref[j][0]
        baseline=ref[j][1]
        t=max(s[:16])
        call=gate(x,t,"r15")
        assert np.array_equal(flag,np.where(call,s>t,x>t))
        early=x-1.5>t
        assert not (early&call).any()
        v=a[key+".ix"]
        r,c=np.divmod(v,m)
        d2=(r[:,0]-r[:,1])**2+(c[:,0]-c[:,1])**2
        wide=d2*1024**2>(m*100)**2
        u=dict(arm=name,low=key,high=j,product=p,first=14*m,last=14*n,**perf)
        u.update(need=call[dev].sum(),early=early[dev].sum(),wide=(early&wide)[dev].sum(),
                 near=(early&~wide)[dev].sum(),need_tiny=call[tiny].sum(),wide_tiny=(early&wide)[tiny].sum(),
                 extra=call[g["neg"]].sum(),wide_fp=(early&wide)[g["neg"]].sum(),
                 up=(flag[tiny]&~baseline[tiny]).sum(),down=(~flag[tiny]&baseline[tiny]).sum(),
                 fp_up=(flag[g["neg"]]&~baseline[g["neg"]]).sum(),fp_down=(~flag[g["neg"]]&baseline[g["neg"]]).sum())
        for k in ("m14","micro","fp","roc05","roc05_all","win","tp"):
            u["vs_high_"+k]=u[k]-ctrl[k]
        scores.append(u)
    np.savez_compressed(OUT/(p+".npz"),**data)
    save(p+".json",dict(ids=cfg["ids"],refs=cfg["refs"],low=m*14,high=n*14))
    print(p,len(scores),flush=True)
    return scores


def summarize_all(rows):
    result=[]
    for a,b in design():
        items=[r for r in rows if r["low"]==a and r["high"]==b]
        assert [r["product"] for r in items]==list(P)
        fixed=("arm","low","high","first","last")
        d={k:items[0][k] for k in fixed}
        for k in items[0]:
            if k in (*fixed,"product","cut"):
                continue
            x=np.array([r[k] for r in items])
            d[k]=x.mean() if k.removeprefix("vs_high_").startswith(("m14","auc","roc")) else x.sum()
            if k in ("vs_high_m14","vs_high_roc05"):
                d[k+"_min5"]=(x.sum()-x.max())/5
                d[k+"_positive"]=(x>1.e-10).sum()
        result.append(d)
    return result


def main():
    low,high,fixed=parents()[:3]
    rows=[v for p in P for v in compare(p,low,high,fixed)]
    macro=summarize_all(rows)
    focus=[r for r in macro if r["low"]==r["high"] or r["low"]=="64x0" or r["high"]=="64x0"]
    table("by.csv",rows)
    table("macro.csv",macro)
    table("focus.csv",focus)
    dump_metrics([metric("DINO29d1","six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv")
                  for r in macro if r["low"]==r["high"]])
    save("summary.json",dict(low=low,high=high,fixed=fixed,first=read(low)["side"],last=read(high)["side"],
         blocks=BLOCKS,design=design(),arms=len(macro),
         note="Paired against last image with the corresponding support. Original T16 for normalization and threshold. Wide counts are additional."))


if __name__=="__main__":
    main()
