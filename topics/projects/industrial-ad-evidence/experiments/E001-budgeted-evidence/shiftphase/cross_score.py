"""D71b. Reference template changes separately from rebuilding the final lookup."""
import numpy as np
from common import parent_file,expired,save,OUT
from reexpand.dense import centers,head
from reexpand.split_cross import draw,BOOT
from scorecard import parents,read,table
from shiftphase.design import sources
from shiftphase.geometry import Ordered
from shiftphase.pairs import package,pair,merge,describe,total,coords
from shiftphase.score import labels

SEED=7103
REPORT=("flip","half","pure_flip","pure","fp","fp_flip","micro","micro_flip","miss32","region","rank_flip","rank_half")
ARM=("early","late","both","added_early","added_late","opposed","late_vs_early")

def readout(f,prior,engine,model,tiny,neg,mt,e,j,rule):
    def field(k):
        return f[f"{e}.{j}."+k]
    s=field("s")
    tr=s[:16] if rule=="fit" else f["0.0.s"][:16]
    pts=centers((field("near").astype(float)-tr.mean())/tr.std(),field("ix"),field("third"),56,model)
    if rule=="fit":
        np.testing.assert_array_equal(pts,field("point"))
    pt=pts[16:][tiny]
    flag=s[16:]>tr.max()
    a=np.stack([engine(where,784,"mirror",0,0) for where in pt])
    frac=np.array([np.isin(u,v,assume_unique=True).sum()/len(v) for u,v in zip(a,mt,strict=True)])
    h=np.zeros(len(tiny),bool)
    h[tiny]=frac>=.5
    if e==j:
        k=str(e)+(".R." if e else ".base.")+rule+"."
        for name,now in (("point",pts[16:]),("score",s[16:]),("pure",h),("half",flag&h),
                         ("micro",tiny&flag),("fp",neg&flag)):
            np.testing.assert_array_equal(now,prior[k+name])
    return package(s[16:],neg,h,flag,coords(pt,784,0,0),a)


def product(p,dev,f,prior,engine,model):
    tiny,pos,truth=labels(dev)
    gt=[truth[i][-1] for i in np.flatnonzero(tiny)]
    summaries=[];raw={}
    for ruler in ("fit","lock"):
        expired()
        cache={(e,j):readout(f,prior,engine,model,tiny,~pos,gt,e,j,ruler) for e in range(3) for j in range(3)}
        base=cache[0,0]
        for e in (1,2):
            early,late,both,other=cache[e,0],cache[0,e],cache[e,e],cache[e,3-e]
            settings=((early,base),(late,base),(both,base),(both,late),(both,early),(other,base),(late,early))
            live=pair(both,base,tiny,~pos,None)
            for slot,(a,b) in zip(ARM,settings,strict=True):
                x=pair(a,b,tiny,~pos,None)
                x["shared"]=live["flip"]*x["flip"]
                x["shared_pos"]=live["pure_flip"]*x["pure_flip"]
                x["shared_alert"]=live["micro_flip"]*x["micro_flip"]
                raw[slot,ruler,e]=x
        for slot in ARM:
            v=merge([raw[slot,ruler,i] for i in (1,2)])
            full=[]
            for k in REPORT:
                if len(v[k])==tiny.sum():
                    col=np.zeros(len(tiny))
                    col[tiny]=v[k]
                else:
                    col=v[k]
                full.append(col)
            raw[slot,ruler]=np.stack(full,1)
            summaries.append(dict(product=p,arm=slot,ruler=ruler,tiny=tiny.sum(),**describe(v,tiny.sum())))
    return summaries,{k:v for k,v in raw.items() if len(k)==2}

def main():
    first,_,_,job,prior=parents()[:5]
    info=read(job)
    assert info["first"]==first and info["source"]==read(prior)["source"] and info["verified"]==1806
    engine=Ordered()
    assert engine.meta["source"]==read(prior)["engine"]["source"]
    rng=np.random.default_rng(SEED)
    stats=[];weights=[];out=[]
    for p,(rows,refs) in sources(first).items():
        dev=rows[16:]
        assert [r["id"] for r in dev]==read(prior,p+".json")["ids"]
        assert [r["id"] for r in rows]==read(job,p+".json")["ids"]
        with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(prior,p+".npz")) as old:
            a,b=product(p,dev,f,old,engine,head(info["fit"],p))
        out.extend(a)
        stats.append(b)
        weights.append(draw(rng,dev))
        print(p,len(out),flush=True)
    table("by.csv",out)
    summary=total(out,("arm","ruler"))
    table("all.csv",summary)
    W=np.concatenate(weights,axis=1).astype(float)
    deltas=[]
    for ruler in ("fit","lock"):
        for first,second in (("late","early"),("added_late","added_early"),("both","late"),("both","early")):
            v=np.concatenate([b[first,ruler]-b[second,ruler] for b in stats])
            lo,hi=np.percentile(W@v,[2.5,97.5],axis=0)
            row=dict(ruler=ruler,first=first,second=second)
            for j,k in enumerate(REPORT):
                row.update({k:v[:,j].sum(),k+"_lo":lo[j],k+"_hi":hi[j]})
            deltas.append(row)
    table("paired.csv",deltas)
    save("summary.json",dict(source=job,previous=prior,draws=BOOT,seed=SEED,engine=engine.meta,
        scope="All queries stationary. Early uses shifted reference only to choose query groups; late changes bank including reference-side grouping."))
if __name__=="__main__":
    main()
